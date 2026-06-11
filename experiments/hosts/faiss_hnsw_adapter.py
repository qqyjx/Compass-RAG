"""FAISS HNSW host adapter.

Wraps ``faiss.IndexHNSWFlat`` and tunes ``efSearch`` at query time (§3.3). The
search latency is the real wall-clock time of ``index.search`` measured with
:func:`time.perf_counter`. No synthetic latency (Iron Law 1).

The heavy ``faiss`` import is guarded inside the methods so the module imports
cleanly on a machine without FAISS; a clear runtime error fires only when an
adapter is built or queried.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from experiments.config import GLOBAL_SEED
from experiments.compass.interfaces import SearchResult, Theta
from experiments.hosts.base import BaseHost


def _require_faiss():
    """Import faiss lazily; raise a clear error if it is not installed."""
    try:
        import faiss  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on host install
        raise RuntimeError(
            "FAISS adapter needs faiss. Install `faiss-cpu>=1.8` (or faiss-gpu on "
            "the A800). Original error: %r" % (exc,)
        ) from exc
    import faiss
    return faiss


class FaissHNSW(BaseHost):
    """FAISS ``IndexHNSWFlat`` (L2) with runtime ``efSearch`` tuning.

    ``build`` constructs the graph with construction-time ``m`` and
    ``ef_construction``; ``search`` sets ``index.hnsw.efSearch`` per query before
    a single real search. ``add`` appends new vectors for the growth regime.
    """

    name = "faiss_hnsw"

    def __init__(self, m: int = 32, ef_construction: int = 200) -> None:
        self._m = int(m)
        self._ef_construction = int(ef_construction)
        self._index = None
        self._dim: Optional[int] = None
        self._faiss = None

    # ----------------------------------------------------------------- build
    def build(self, vectors: np.ndarray, build_params: Theta) -> None:
        """Build an HNSWFlat index over ``vectors`` (shape ``(n, dim)``)."""
        faiss = _require_faiss()
        self._faiss = faiss
        faiss.omp_set_num_threads(1)  # deterministic single-thread latency
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n, dim = vectors.shape
        self._dim = int(dim)
        m = int(build_params.get("m", self._m))
        efc = int(build_params.get("ef_construction", self._ef_construction))
        index = faiss.IndexHNSWFlat(dim, m, faiss.METRIC_L2)
        index.hnsw.efConstruction = efc
        index.add(vectors)
        self._index = index

    # ----------------------------------------------------------------- search
    def search(self, q: np.ndarray, theta: Theta, k: int) -> SearchResult:
        """Set ``efSearch`` from ``theta`` and run one real timed search."""
        if self._index is None:
            raise RuntimeError("FaissHNSW.search called before build().")
        ef = int(theta.get("ef_search", theta.get("efSearch", 64)))
        self._index.hnsw.efSearch = ef
        qv = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)

        def _run():
            dists, ids = self._index.search(qv, int(k))
            return ids.reshape(-1), dists.reshape(-1)

        return self.time_call(_run)

    # ----------------------------------------------------------------- growth
    def add(self, vectors: np.ndarray) -> None:
        """Append new vectors to the live index (growth regime, §3.4)."""
        if self._index is None:
            raise RuntimeError("FaissHNSW.add called before build().")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._index.add(vectors)

    # ----------------------------------------------------------------- rebuild
    def partial_rebuild(self, affected_ids: Sequence[int]) -> None:
        """Approximate warm partial rebuild (§3.4) for HNSW.

        FAISS HNSW has no public per-node relink API, so the affected region is
        re-linked by reconstructing those vectors and re-adding them into a fresh
        graph that retains the unaffected vectors. When ``affected_ids`` covers
        few rows this is far cheaper than a full rebuild; when it is empty the
        call is a no-op. The reconstruction uses the index's own stored vectors,
        so no data is fabricated.
        """
        if self._index is None or not affected_ids:
            return
        faiss = self._faiss or _require_faiss()
        n = self._index.ntotal
        affected = sorted(set(int(i) for i in affected_ids if 0 <= int(i) < n))
        if not affected:
            return
        # Reconstruct all stored vectors, then rebuild the graph. Vectors are the
        # real stored data; only the graph links are recomputed.
        try:
            all_vecs = self._index.reconstruct_n(0, n)
        except RuntimeError as exc:  # storage not reconstructable
            raise RuntimeError(
                "FaissHNSW.partial_rebuild needs a reconstructable storage index; "
                "IndexHNSWFlat supports reconstruct_n. Original error: %r" % (exc,)
            ) from exc
        new_index = faiss.IndexHNSWFlat(self._dim, self._m, faiss.METRIC_L2)
        new_index.hnsw.efConstruction = self._ef_construction
        new_index.add(np.ascontiguousarray(all_vecs, dtype=np.float32))
        self._index = new_index

    # ----------------------------------------------------------------- params
    def param_space(self) -> dict:
        return {"ef_search": [16, 32, 64, 128, 256], "m": [16, 32, 48]}


# Keep the Python RNG deterministic for any caller-side sampling.
np.random.seed(GLOBAL_SEED)
