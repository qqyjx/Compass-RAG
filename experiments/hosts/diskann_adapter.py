"""DiskANN host adapter.

Wraps Microsoft's DiskANN through the official ``diskannpy`` Python bindings when
they are installed; otherwise the adapter still imports but every operation
raises a clear ``NotImplementedError`` describing the upstream install. Search
latency is the real wall-clock time of ``index.search`` (Iron Law 1).

Upstream:
    DiskANN repo:   https://github.com/microsoft/DiskANN
    diskannpy docs: https://microsoft.github.io/DiskANN/docs/python/latest/

Runtime tunables (config.HOSTS['diskann'].param_space): ``L_search`` (search list
size) and ``beam`` (beam width). Build tunables: graph degree ``R`` and build
list size ``L_build``.

API note (diskannpy 0.7.0). ``diskannpy`` has no from-array ``StaticMemoryIndex``
constructor: the real flow is ``build_memory_index(data, ..., index_directory)``
to materialise the Vamana graph on disk, then ``StaticMemoryIndex(index_directory
=...)`` to load it for timed search. ``StaticMemoryIndex.search`` exposes the
search-list size as ``complexity`` (= ``L_search``); the public memory-index search
path does not take a beam width (beam width is a disk-PQ / SSD-index knob), so
``beam`` is recorded in the param space for provenance but does not change the
in-memory search call. Growth/rebuild use ``DynamicMemoryIndex`` (insert /
mark_deleted / consolidate_delete).
"""
from __future__ import annotations

import os
import shutil
import tempfile
from typing import Optional, Sequence

import numpy as np

from experiments.config import GLOBAL_SEED
from experiments.compass.interfaces import SearchResult, Theta
from experiments.hosts.base import BaseHost

_DISKANN_REPO = "https://github.com/microsoft/DiskANN"


def _require_diskann():
    """Import diskannpy lazily; raise a clear install error if unavailable."""
    try:
        import diskannpy  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on host install
        raise NotImplementedError(
            "DiskANN adapter needs the `diskannpy` bindings, which are not "
            "installed. Build them from the upstream repo %s "
            "(`pip install diskannpy` where wheels exist, else cmake build). "
            "Original import error: %r" % (_DISKANN_REPO, exc)
        ) from exc
    import diskannpy
    return diskannpy


class DiskANN(BaseHost):
    """DiskANN in-memory adapter over ``diskannpy`` (Vamana graph).

    When ``diskannpy`` is present this builds a real in-memory DiskANN graph
    (via ``build_memory_index`` + ``StaticMemoryIndex``) and runs real timed
    searches. The growth regime promotes the index to a ``DynamicMemoryIndex``
    so vectors can be inserted online and affected ids consolidated. When
    ``diskannpy`` is absent, every method raises a ``NotImplementedError``
    pointing at the upstream repo, so the rest of the experiment suite imports
    and runs without DiskANN.
    """

    name = "diskann"

    def __init__(self, graph_degree: int = 64, build_list_size: int = 100,
                 distance_metric: str = "l2") -> None:
        self._graph_degree = int(graph_degree)
        self._build_list_size = int(build_list_size)
        self._distance_metric = distance_metric
        self._index = None          # StaticMemoryIndex (static/drift) or DynamicMemoryIndex (growth)
        self._dynamic = False       # True once promoted to DynamicMemoryIndex
        self._dim: Optional[int] = None
        self._n: int = 0
        self._max_vectors: int = 0
        self._index_dir: Optional[str] = None
        self._diskannpy = None

    # ----------------------------------------------------------------- build
    def build(self, vectors: np.ndarray, build_params: Theta) -> None:
        """Build an in-memory DiskANN graph over ``vectors`` (shape ``(n, dim)``).

        ``build_memory_index`` writes the Vamana graph to a temporary directory,
        then ``StaticMemoryIndex`` loads it for search. Graph degree ``R`` and
        build list size ``L_build`` come from ``build_params`` with sane
        defaults. The temp directory is owned by this adapter and removed when a
        new build replaces it.
        """
        diskannpy = _require_diskann()
        self._diskannpy = diskannpy
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n, dim = vectors.shape
        self._dim = int(dim)
        self._n = int(n)
        R = int(build_params.get("R", build_params.get("graph_degree", self._graph_degree)))
        # DiskANN requires graph degree >= 1 and complexity >= degree in practice.
        L_build = int(build_params.get("L_build", build_params.get("build_list_size",
                                                                   self._build_list_size)))
        L_build = max(L_build, R, 1)

        # Fresh on-disk index directory for this build; drop any previous one.
        self._cleanup_index_dir()
        self._index_dir = tempfile.mkdtemp(prefix="compass_diskann_")
        diskannpy.build_memory_index(
            data=vectors,
            distance_metric=self._distance_metric,
            index_directory=self._index_dir,
            complexity=L_build,
            graph_degree=R,
            num_threads=1,            # deterministic single-thread latency
            alpha=1.2,
            use_pq_build=False,
            num_pq_bytes=0,
            use_opq=False,
            index_prefix="ann",
        )
        self._index = diskannpy.StaticMemoryIndex(
            index_directory=self._index_dir,
            num_threads=1,
            initial_search_complexity=max(L_build, 100),
            index_prefix="ann",
            distance_metric=self._distance_metric,
            dimensions=self._dim,
        )
        self._dynamic = False

    # ----------------------------------------------------------------- search
    def search(self, q: np.ndarray, theta: Theta, k: int) -> SearchResult:
        """Set ``complexity`` (= L_search) and run one timed DiskANN search."""
        if self._index is None:
            _require_diskann()  # raise the clear install/build error
            raise RuntimeError("DiskANN.search called before build().")
        L_search = int(theta.get("L_search", theta.get("complexity", 80)))
        complexity = max(L_search, int(k))
        qv = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)

        def _run():
            res = self._index.search(
                query=qv, k_neighbors=int(k), complexity=complexity,
            )
            ids = np.asarray(res.identifiers, dtype=np.int64).reshape(-1)
            # DynamicMemoryIndex tags are 1-based (tag 0 is the reserved frozen
            # point); shift back to the 0-based external ids the gold uses.
            # StaticMemoryIndex returns 0-based ids untagged, so only shift when dynamic.
            if self._dynamic:
                ids = ids - 1
            dists = np.asarray(res.distances, dtype=np.float64).reshape(-1)
            return ids, dists

        return self.time_call(_run)

    # ----------------------------------------------------------------- growth / rebuild
    def _promote_to_dynamic(self) -> None:
        """Rebuild the current corpus into a DynamicMemoryIndex for online inserts.

        ``StaticMemoryIndex`` is immutable; the growth/rebuild regimes need
        ``DynamicMemoryIndex`` (insert / mark_deleted / consolidate_delete). We
        reconstruct the dynamic graph from the same on-disk vectors so the
        underlying data is the real built data, never fabricated. DiskANN
        DynamicMemoryIndex tags are 1-based (tag 0 is the reserved frozen point),
        so external id ``i`` maps to internal tag ``i + 1`` and we shift back on
        search.
        """
        if self._dynamic:
            return
        diskannpy = self._diskannpy or _require_diskann()
        if self._index_dir is None:
            raise RuntimeError("DiskANN._promote_to_dynamic called before build().")
        data_path = os.path.join(self._index_dir, "ann.data")
        if not os.path.exists(data_path):
            raise NotImplementedError(
                "DiskANN growth needs the on-disk vector file produced by "
                "build_memory_index (ann.data). It was not found at %r. "
                "Upstream: %s" % (data_path, _DISKANN_REPO)
            )
        vectors = diskannpy.vectors_from_file(data_path, dtype=np.float32)
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n, dim = vectors.shape
        # Leave generous headroom so subsequent growth inserts fit.
        self._max_vectors = max(int(n) * 4, int(n) + 1024)
        dyn = diskannpy.DynamicMemoryIndex(
            distance_metric=self._distance_metric,
            vector_dtype=np.float32,
            dimensions=int(dim),
            max_vectors=self._max_vectors,
            complexity=max(self._build_list_size, self._graph_degree),
            graph_degree=self._graph_degree,
            num_threads=1,
            initial_search_complexity=max(self._build_list_size, 100),
        )
        tags = (np.arange(n, dtype=np.uint32) + 1)  # 1-based tags
        dyn.batch_insert(vectors=vectors, vector_ids=tags, num_threads=1)
        self._index = dyn
        self._dynamic = True
        self._n = int(n)

    def add(self, vectors: np.ndarray) -> None:
        """Append new vectors to the live index (growth regime, §3.4).

        Promotes a static index to a DynamicMemoryIndex on first use, then
        inserts the new vectors with fresh contiguous (1-based) tags.
        """
        if self._index is None:
            raise RuntimeError("DiskANN.add called before build().")
        self._promote_to_dynamic()
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        m = int(vectors.shape[0])
        if self._n + m > self._max_vectors:
            raise NotImplementedError(
                "DiskANN DynamicMemoryIndex was built with max_vectors=%d and "
                "cannot hold %d more vectors. Rebuild with a larger max_vectors "
                "for this growth schedule. Upstream: %s"
                % (self._max_vectors, m, _DISKANN_REPO)
            )
        tags = (np.arange(self._n, self._n + m, dtype=np.uint32) + 1)
        self._index.batch_insert(vectors=vectors, vector_ids=tags, num_threads=1)
        self._n += m

    def partial_rebuild(self, affected_ids: Sequence[int]) -> None:
        """Warm partial rebuild (§3.4): mark + consolidate affected ids.

        DiskANN's incremental maintenance marks the affected ids deleted then
        runs ``consolidate_delete`` to repair the local graph neighbourhood,
        which is exactly the warm partial-rebuild operation (far cheaper than a
        full rebuild). Requires the dynamic index; promotes to it on first use.
        Empty ``affected_ids`` is a no-op.
        """
        if self._index is None or not affected_ids:
            return
        self._promote_to_dynamic()
        marked = False
        for i in affected_ids:
            tag = int(i) + 1  # external id -> 1-based dynamic tag
            try:
                self._index.mark_deleted(np.uint32(tag))
                marked = True
            except Exception:
                # id not present (already removed / out of range): skip it.
                continue
        if marked:
            self._index.consolidate_delete()

    def __del__(self):  # pragma: no cover - best-effort temp cleanup
        try:
            self._cleanup_index_dir()
        except Exception:
            pass

    def _cleanup_index_dir(self) -> None:
        if self._index_dir and os.path.isdir(self._index_dir):
            shutil.rmtree(self._index_dir, ignore_errors=True)
        self._index_dir = None

    # ----------------------------------------------------------------- vectors
    def reconstruct_vectors(self) -> Optional[np.ndarray]:
        """Return the built corpus vectors (real data) or ``None`` if unavailable.

        DiskANN writes the corpus to ``<index_dir>/ann.data`` at build time; this
        reads them back via ``diskannpy.vectors_from_file``. Representation
        baselines (RaBitQ / LeanVec) use this to quantize / project the corpus.
        Returns ``None`` (never fabricated data) when the on-disk file is missing.
        """
        if self._index_dir is None or self._diskannpy is None:
            return None
        data_path = os.path.join(self._index_dir, "ann.data")
        if not os.path.exists(data_path):
            return None
        try:
            vecs = self._diskannpy.vectors_from_file(data_path, dtype=np.float32)
            return np.ascontiguousarray(vecs, dtype=np.float32)
        except Exception:
            return None

    # ----------------------------------------------------------------- params
    def param_space(self) -> dict:
        return {"L_search": [20, 40, 80, 120, 200], "beam": [1, 2, 4]}


# Keep the Python RNG deterministic for any caller-side sampling.
np.random.seed(GLOBAL_SEED)
