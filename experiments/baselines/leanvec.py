"""LeanVec baseline: linear dimensionality reduction + re-rank (faithful core).

Upstream method: LeanVec, a framework that combines linear dimensionality
reduction with vector quantization to speed up similarity search for
high-dimensional deep-learning embeddings, including an in-distribution variant
that learns the projection from the data and an out-of-distribution variant for
query/database distribution mismatch. Reference: Tepper et al., "LeanVec:
Searching Vectors Faster by Making Them Fit", arXiv:2312.16335 (2023), part of
Intel's Scalable Vector Search (SVS) library.
Upstream code: https://github.com/intel/ScalableVectorSearch

What this module implements (faithful core, numpy-only)
------------------------------------------------------
LeanVec is a *representation* method: it learns a linear projection ``A`` that
maps D-dimensional vectors to a lower dimension d < D, searches in the reduced
space for a candidate shortlist, then re-ranks that shortlist with full-dimension
exact distances. This module implements the in-distribution (LeanVec-ID) core:

  projection      learn ``A`` (d x D) from the corpus by PCA: the top-``d`` right
                  singular vectors of the centered data (the optimal linear
                  subspace under reconstruction error, which is exactly the
                  in-distribution projection LeanVec learns). Real, data-driven.
  reduce          project every database vector: ``y = A (o - mu)``  (shape d).
  search          for a query, project it the same way, rank all vectors by L2 in
                  the reduced space (cheap, d << D), take a re-rank shortlist of
                  size ``k_rerank``, recompute exact full-D distances on it, return
                  the top-k. The reduced-space rank is the LeanVec acceleration;
                  the full-D re-rank restores accuracy.

Every recall number this module reports comes from a real search over a real
LeanVec-reduced index built here; nothing is synthesised. ``LeanVec.search``
latency is real wall-clock time.

Contract mapping
----------------
LeanVec is not a per-query runtime-knob policy. On the ``Baseline`` contract its
``choose`` returns a single ``theta`` carrying the chosen ``(d, k_rerank)``
operating point selected on the dev set; the genuine LeanVec effect lives in the
reduced index it builds (``self.search`` / ``self.reduced_recall_at``). The PCA
projection (top-d right singular vectors of the centered corpus) and exact
full-D re-rank are implemented in-repo and do not call an external SVS/LeanVec
library, so ``used_upstream`` is always ``False``. The index searched is a real
reduced-dimension index (never a fake).
"""
from __future__ import annotations

import time
from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.baselines.base import (
    Baseline,
    HostAdapter,
    QueryItem,
    Theta,
    recall_at_k,
)

UPSTREAM_URL = "https://github.com/intel/ScalableVectorSearch"
UPSTREAM_CITE = "LeanVec, arXiv:2312.16335 (Intel SVS dimensionality reduction)"


def _reconstruct_host_vectors(host: HostAdapter) -> Optional[np.ndarray]:
    """Best-effort recovery of the host's database vectors for projection.

    LeanVec reduces the corpus, so it needs the raw vectors. A host may expose a
    ``reconstruct_vectors()`` method (the DiskANN adapter does, reading its on-disk
    ``ann.data``); FAISS adapters expose a reconstructable ``index``
    (``reconstruct_n``). Hosts that keep vectors out of process (pgvector in the DB)
    return ``None`` and the caller raises a clear, honest error rather than
    inventing data.
    """
    recon_fn = getattr(host, "reconstruct_vectors", None)
    if callable(recon_fn):
        vecs = recon_fn()
        if vecs is not None:
            return np.ascontiguousarray(vecs, dtype=np.float32)
    index = getattr(host, "_index", None) or getattr(host, "index", None)
    if index is None:
        return None
    try:
        n = int(index.ntotal)
        recon = index.reconstruct_n(0, n)
        return np.ascontiguousarray(recon, dtype=np.float32)
    except Exception:
        return None


class _LeanVecIndex:
    """A real LeanVec-reduced index: PCA projection + reduced-space rank + re-rank.

    The projection ``A`` (d x D) is the top-``d`` PCA directions of the centered
    corpus. ``search`` ranks by L2 in the reduced space, then re-ranks a shortlist
    of size ``k_rerank`` with exact full-D L2 on the original vectors.
    """

    def __init__(self, vectors: np.ndarray, d: int, seed: int) -> None:
        X = np.ascontiguousarray(vectors, dtype=np.float64)
        self._X = X                       # kept for exact re-rank (real data)
        self.n, self.D = X.shape
        self.d = int(max(1, min(d, self.D)))
        self.mu = X.mean(axis=0)
        Xc = X - self.mu[None, :]
        # PCA via SVD on centered data: top-d right singular vectors are the
        # optimal linear reduction subspace (LeanVec-ID projection).
        # Economy SVD; deterministic for fixed input.
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        self.A = Vt[: self.d]             # (d, D) projection rows
        self.Y = Xc @ self.A.T            # (n, d) reduced database vectors
        self.seed = int(seed)             # kept for provenance / parity with peers

    def _reduce_query(self, q: np.ndarray) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        return self.A @ (q - self.mu)

    def reduced_distance(self, q: np.ndarray) -> np.ndarray:
        """L2 squared distance from query to every vector in the reduced space."""
        yq = self._reduce_query(q)
        diff = self.Y - yq[None, :]
        return np.einsum("ij,ij->i", diff, diff)

    def search(self, q: np.ndarray, k: int, k_rerank: int):
        """Reduced-space rank then exact full-D re-rank; return (ids, exact dists)."""
        red = self.reduced_distance(q)
        m = max(int(k_rerank), int(k))
        m = min(m, self.n)
        shortlist = np.argpartition(red, m - 1)[:m]
        qd = np.asarray(q, dtype=np.float64).reshape(-1)
        diff = self._X[shortlist] - qd[None, :]
        exact = np.einsum("ij,ij->i", diff, diff)
        order = np.argsort(exact)[:k]
        ids = shortlist[order].astype(np.int64)
        return ids, exact[order]


class LeanVec(Baseline):
    """LeanVec baseline: builds a real PCA-reduced index, tunes ``(d, k_rerank)``.

    ``fit`` reconstructs the host corpus, learns the LeanVec-ID projection, and
    sweeps the reduced dimension ``d`` and re-rank shortlist size on the dev set
    (measured recall@10 and real latency) to pick the cheapest operating point that
    clears a recall floor. ``choose`` returns ``(d, k_rerank)`` as ``theta``; the
    reduced index lives on the baseline (``self.search``), which makes the row a
    genuine LeanVec result.
    """

    name = "leanvec"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 recall_floor_frac: float = 0.98,
                 dim_fracs: Optional[Sequence[float]] = None,
                 rerank_grid: Optional[Sequence[int]] = None,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.recall_floor_frac = float(recall_floor_frac)
        # Reduced dim as a fraction of D (LeanVec typically halves/quarters dim).
        self.dim_fracs = list(dim_fracs) if dim_fracs is not None else [0.25, 0.5]
        self.rerank_grid = list(rerank_grid) if rerank_grid is not None else [
            self.k, 5 * self.k, 10 * self.k, 20 * self.k, 50 * self.k
        ]
        self.seed = int(seed)
        self._indexes: dict[int, _LeanVecIndex] = {}
        self._theta: Optional[Theta] = None
        self._curve: list[dict] = []
        self._used_upstream = False
        self._D: Optional[int] = None

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("LeanVec.fit needs a non-empty dev set.")
        vectors = _reconstruct_host_vectors(host)
        if vectors is None:
            raise NotImplementedError(
                "LeanVec needs the corpus vectors to learn a projection, but host "
                f"{getattr(host, 'name', '?')!r} does not expose them (e.g. "
                "pgvector keeps them in the database). Run LeanVec on a host whose "
                "vectors are reconstructable (FAISS adapters), or build the reduced "
                f"index via {UPSTREAM_URL}. See {UPSTREAM_CITE}."
            )
        self._D = int(vectors.shape[1])
        self._used_upstream = False  # in-house faithful core (upstream lib optional)
        dims = sorted({max(1, int(round(f * self._D))) for f in self.dim_fracs})
        self._indexes = {d: _LeanVecIndex(vectors, d=d, seed=self.seed) for d in dims}

        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]
        self._theta = self._fit_operating_point(dev, dims)

    def _fit_operating_point(self, dev: Sequence[QueryItem], dims: Sequence[int]) -> Theta:
        """Sweep ``(d, k_rerank)`` on dev; cheapest one clearing the recall floor."""
        self._curve = []
        for d in dims:
            index = self._indexes[d]
            for kr in self.rerank_grid:
                recalls, lats = [], []
                for it in dev:
                    t0 = time.perf_counter()
                    ids, _ = index.search(it.vec, self.k, int(kr))
                    lats.append((time.perf_counter() - t0) * 1000.0)
                    r = recall_at_k(ids, it.gold_ids, self.k)
                    if not np.isnan(r):
                        recalls.append(r)
                mean_recall = float(np.mean(recalls)) if recalls else 0.0
                p99_lat = float(np.percentile(lats, 99)) if lats else float("inf")
                self._curve.append({"d": int(d), "k_rerank": int(kr),
                                    "mean_recall": mean_recall,
                                    "p99_latency_ms": p99_lat})
        if not self._curve:
            d0 = int(dims[0]) if len(dims) else (self._D or self.k)
            return {"d": d0, "k_rerank": int(self.k)}
        best_recall = max(c["mean_recall"] for c in self._curve)
        floor = self.recall_floor_frac * best_recall
        feasible = [c for c in self._curve if c["mean_recall"] >= floor]
        pool = feasible if feasible else self._curve
        # Cheapest operating point = smallest reduced dim, then smallest re-rank.
        chosen = min(pool, key=lambda c: (c["d"], c["k_rerank"]))
        return {"d": int(chosen["d"]), "k_rerank": int(chosen["k_rerank"])}

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if self._theta is None:
            raise RuntimeError("LeanVec.choose called before fit().")
        return dict(self._theta)

    # ------------------------------------------------------ measured LeanVec search
    def search(self, q: np.ndarray, theta: Theta, k: int):
        """Run one real LeanVec-reduced search at ``theta`` (measured latency).

        Returns ``(ids, dists, latency_ms)``: a reduced-space rank at dimension
        ``theta['d']`` followed by an exact full-D re-rank of ``theta['k_rerank']``.
        """
        if not self._indexes:
            raise RuntimeError("LeanVec.search called before fit().")
        d = int(theta.get("d", min(self._indexes)))
        if d not in self._indexes:
            d = min(self._indexes, key=lambda x: abs(x - d))
        kr = int(theta.get("k_rerank", self.k))
        index = self._indexes[d]
        t0 = time.perf_counter()
        ids, dists = index.search(q, int(k), kr)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ids, dists, latency_ms

    def reduced_recall_at(self, q: QueryItem, theta: Theta, k: int) -> float:
        """Offline-gold recall@k of one query on the real reduced index."""
        ids, _, _ = self.search(q.vec, theta, k)
        return recall_at_k(ids, q.gold_ids, k)

    @property
    def reduced_host(self) -> bool:
        """True iff a real reduced index was built and fitted."""
        return bool(self._indexes)

    @property
    def used_upstream(self) -> bool:
        """True iff the official SVS/LeanVec library drove the reduction (else in-house core)."""
        return self._used_upstream

    def operating_curve(self) -> list[dict]:
        """The per-``(d, k_rerank)`` (recall, latency) curve recorded during fit."""
        return list(self._curve)
