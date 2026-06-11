"""FAISS IVFPQ host adapter.

Wraps ``faiss.IndexIVFPQ`` and tunes ``nprobe`` at query time; the product-
quantizer sub-vector count ``pq_m`` is a build-time choice. Search latency is the
real wall-clock time of ``index.search`` (Iron Law 1).

The heavy ``faiss`` import is guarded inside the methods so the module imports
cleanly even when FAISS is absent.
"""
from __future__ import annotations

from typing import Optional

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
            "FAISS IVFPQ adapter needs faiss. Install `faiss-cpu>=1.8` (or "
            "faiss-gpu on the A800). Original error: %r" % (exc,)
        ) from exc
    import faiss
    return faiss


class FaissIVFPQ(BaseHost):
    """FAISS ``IndexIVFPQ`` (L2) with runtime ``nprobe`` tuning.

    Build params: ``nlist`` (coarse centroids), ``pq_m`` (PQ sub-vectors),
    ``pq_bits`` (bits per sub-quantizer, default 8). Runtime param: ``nprobe``.
    The coarse quantizer is trained on the build vectors with a fixed FAISS seed
    for reproducibility.
    """

    name = "faiss_ivfpq"

    def __init__(self, nlist: int = 1024, pq_m: int = 32, pq_bits: int = 8) -> None:
        self._nlist = int(nlist)
        self._pq_m = int(pq_m)
        self._pq_bits = int(pq_bits)
        self._index = None
        self._dim: Optional[int] = None

    # ----------------------------------------------------------------- build
    def build(self, vectors: np.ndarray, build_params: Theta) -> None:
        """Train the coarse+PQ quantizers and add ``vectors`` (shape ``(n, dim)``).

        ``pq_m`` must divide ``dim``; if the requested ``pq_m`` does not divide
        ``dim`` it is reduced to the nearest divisor so the build never silently
        produces a malformed index.
        """
        faiss = _require_faiss()
        faiss.omp_set_num_threads(1)  # deterministic single-thread latency
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        n, dim = vectors.shape
        self._dim = int(dim)
        nlist = int(build_params.get("nlist", self._nlist))
        # Cap nlist so training is feasible on small/smoke corpora.
        nlist = max(1, min(nlist, max(1, n // 39)))
        pq_m = int(build_params.get("pq_m", self._pq_m))
        pq_m = self._nearest_divisor(dim, pq_m)
        pq_bits = int(build_params.get("pq_bits", self._pq_bits))

        quantizer = faiss.IndexFlatL2(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, nlist, pq_m, pq_bits)
        index.cp.seed = GLOBAL_SEED        # deterministic k-means for coarse centroids
        index.train(vectors)
        index.add(vectors)
        self._index = index

    @staticmethod
    def _nearest_divisor(dim: int, pq_m: int) -> int:
        """Return the divisor of ``dim`` closest to ``pq_m`` (PQ requirement)."""
        if dim % pq_m == 0:
            return pq_m
        best = 1
        for d in range(1, dim + 1):
            if dim % d == 0 and abs(d - pq_m) < abs(best - pq_m):
                best = d
        return best

    # ----------------------------------------------------------------- search
    def search(self, q: np.ndarray, theta: Theta, k: int) -> SearchResult:
        """Set ``nprobe`` from ``theta`` and run one real timed search."""
        if self._index is None:
            raise RuntimeError("FaissIVFPQ.search called before build().")
        nprobe = int(theta.get("nprobe", theta.get("probes", 8)))
        self._index.nprobe = nprobe
        qv = np.ascontiguousarray(q, dtype=np.float32).reshape(1, -1)

        def _run():
            dists, ids = self._index.search(qv, int(k))
            return ids.reshape(-1), dists.reshape(-1)

        return self.time_call(_run)

    # ----------------------------------------------------------------- growth
    def add(self, vectors: np.ndarray) -> None:
        """Append new vectors to the trained index (growth regime)."""
        if self._index is None:
            raise RuntimeError("FaissIVFPQ.add called before build().")
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self._index.add(vectors)

    # ----------------------------------------------------------------- params
    def param_space(self) -> dict:
        return {"nprobe": [1, 4, 8, 16, 32, 64], "pq_m": [16, 32]}


# Keep the Python RNG deterministic for any caller-side sampling.
np.random.seed(GLOBAL_SEED)
