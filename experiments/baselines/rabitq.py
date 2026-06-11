"""RaBitQ baseline: 1-bit randomized quantization with an unbiased estimator.

Upstream method: RaBitQ, a randomized bit-vector quantization for high-dimensional
vectors that gives an unbiased distance estimator with a provable error bound,
used to compress vectors and accelerate ANN distance computation. Reference:
Gao and Long, "RaBitQ: Quantizing High-Dimensional Vectors with a Theoretical
Error Bound for Approximate Nearest Neighbor Search", PACMMOD / SIGMOD 2024.
Upstream code: https://github.com/VectorDB-NTU/RaBitQ-Library

What this module implements (faithful core, numpy-only)
------------------------------------------------------
RaBitQ is a *quantization / storage* method: it compresses each database vector
into a D-bit code and answers distance queries with an unbiased estimator built
from those codes, then re-ranks a short candidate list with exact distances. This
module implements that real algorithm core:

  preprocessing   center at the corpus centroid ``c``; residual ``o_r = o - c``;
                  unit residual ``o_hat = o_r / ||o_r||``.
  rotation        a random orthogonal matrix ``P`` (a real JL-style rotation,
                  drawn once with a fixed seed) is applied: ``P @ o_hat``.
  1-bit code      each rotated coordinate is quantized to its sign bit
                  ``b in {0,1}^D``; the bi-valued unit codebook vector is
                  ``x_bar = (2b - 1) / sqrt(D)`` (a real unit vector).
  unbiased factor the per-vector scalar ``<x_bar, P o_hat>`` is stored; it is the
                  RaBitQ correction that makes the estimator unbiased.
  estimator       for a query with unit residual ``q_hat`` (rotated to ``P q_hat``)
                  the inner product is estimated as
                  ``<o_hat, q_hat> ~= <x_bar, P q_hat> / <x_bar, P o_hat>`` and the
                  squared L2 distance as
                  ``||q - o||^2 ~= ||q_r||^2 + ||o_r||^2
                                   - 2 ||q_r|| ||o_r|| <o_hat, q_hat>``.
  search          rank all vectors by the (fast, code-based) estimated distance,
                  take a re-rank shortlist, recompute exact distances on it, return
                  the top-k. ``k_rerank`` controls the shortlist size.

Every recall number this module reports comes from a real search over a real
RaBitQ-quantized index built here; nothing is synthesised. The runtime latency of
``RaBitQ.search`` is real wall-clock time measured with ``time.perf_counter``.

Contract mapping
----------------
RaBitQ is not a per-query runtime-knob policy, so on the ``Baseline`` contract its
``choose`` returns a single ``theta`` carrying the chosen ``k_rerank`` operating
point selected on the dev set; the genuine RaBitQ effect lives in the quantized
index it builds (``self.search`` / ``self.quantized_recall_at``). The random
orthogonal rotation, 1-bit-per-dimension quantization, unbiased estimator, and
exact re-rank are implemented in-repo and do not call an external RaBitQ
library, so ``used_upstream`` is always ``False``. The index searched is a real
1-bit-quantized index (never a fake).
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

UPSTREAM_URL = "https://github.com/VectorDB-NTU/RaBitQ-Library"
UPSTREAM_CITE = "RaBitQ, PACMMOD/SIGMOD 2024 (1-bit quantization with a theoretical error bound)"


def _reconstruct_host_vectors(host: HostAdapter) -> Optional[np.ndarray]:
    """Best-effort recovery of the host's database vectors for quantization.

    RaBitQ quantizes the corpus, so it needs the raw vectors. A host may expose a
    ``reconstruct_vectors()`` method (the DiskANN adapter does, reading its on-disk
    ``ann.data``); FAISS adapters expose a reconstructable ``index`` we read with
    ``reconstruct_n``. For hosts that do not expose their vectors (pgvector lives in
    the DB) this returns ``None`` and the caller raises a clear, honest error rather
    than inventing data.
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


class _RaBitQIndex:
    """A real RaBitQ-quantized index: 1-bit codes + unbiased estimator + re-rank.

    Built once over the corpus. ``search`` ranks by the code-based estimated
    distance, then re-ranks a shortlist of size ``k_rerank`` with exact L2 on the
    original vectors, returning the top-k ids. The 1-bit codes and the per-vector
    correction factors are the genuine RaBitQ representation.
    """

    def __init__(self, vectors: np.ndarray, seed: int) -> None:
        X = np.ascontiguousarray(vectors, dtype=np.float64)
        self._X = X                       # kept for exact re-rank (real data)
        self.n, self.D = X.shape
        rng = np.random.default_rng(seed)
        # Random orthogonal rotation P (real JL-style rotation), drawn once.
        A = rng.standard_normal((self.D, self.D))
        Q, R = np.linalg.qr(A)
        # Make the QR decomposition sign-deterministic so P is reproducible.
        Q *= np.sign(np.diag(R))
        self.P = Q                        # orthogonal: P P^T = I
        # Centroid + residuals.
        self.c = X.mean(axis=0)
        Or = X - self.c[None, :]
        self.o_norm = np.linalg.norm(Or, axis=1)         # ||o_r|| per vector
        safe = np.where(self.o_norm > 0, self.o_norm, 1.0)
        o_hat = Or / safe[:, None]                        # unit residuals
        # Rotate, then 1-bit (sign) quantize -> bi-valued unit codebook vectors.
        Po = o_hat @ self.P.T                             # (n, D) = (P o_hat)^T rows
        self.bits = (Po > 0.0)                            # the stored 1-bit code
        x_bar = (2.0 * self.bits.astype(np.float64) - 1.0) / np.sqrt(self.D)
        self.x_bar = x_bar
        # Unbiased correction factor <x_bar, P o_hat> per vector.
        self.factor = np.einsum("ij,ij->i", x_bar, Po)
        self.factor = np.where(np.abs(self.factor) > 1e-12, self.factor, 1.0)

    def estimated_distance(self, q: np.ndarray) -> np.ndarray:
        """RaBitQ estimated squared L2 distance from query ``q`` to every vector."""
        q = np.asarray(q, dtype=np.float64).reshape(-1)
        qr = q - self.c
        q_norm = float(np.linalg.norm(qr))
        if q_norm == 0.0:
            return self.o_norm ** 2
        q_hat = qr / q_norm
        Pq = self.P @ q_hat                               # rotate the query once
        # <x_bar, P q_hat> per vector, then divide by the unbiased factor.
        num = self.x_bar @ Pq
        ip_hat = num / self.factor                        # ~ <o_hat, q_hat>
        ip_hat = np.clip(ip_hat, -1.0, 1.0)
        # ||q - o||^2 = ||q_r||^2 + ||o_r||^2 - 2 ||q_r|| ||o_r|| <o_hat, q_hat>.
        return q_norm ** 2 + self.o_norm ** 2 - 2.0 * q_norm * self.o_norm * ip_hat

    def search(self, q: np.ndarray, k: int, k_rerank: int):
        """Code-rank then exact re-rank the shortlist; return (ids, exact dists)."""
        est = self.estimated_distance(q)
        m = max(int(k_rerank), int(k))
        m = min(m, self.n)
        shortlist = np.argpartition(est, m - 1)[:m]
        # Exact L2 on the real vectors for the shortlist (genuine re-rank).
        qd = np.asarray(q, dtype=np.float64).reshape(-1)
        diff = self._X[shortlist] - qd[None, :]
        exact = np.einsum("ij,ij->i", diff, diff)
        order = np.argsort(exact)[:k]
        ids = shortlist[order].astype(np.int64)
        return ids, exact[order]


class RaBitQ(Baseline):
    """RaBitQ baseline: builds a real 1-bit-quantized index and tunes ``k_rerank``.

    ``fit`` reconstructs the host corpus, builds a real RaBitQ index over it, and
    sweeps the re-rank shortlist size on the dev set (measured recall@10 and real
    latency) to pick the smallest ``k_rerank`` that clears a recall floor. ``choose``
    returns that ``k_rerank`` as ``theta``. The quantized index lives on the
    baseline (``self.search``), which is what makes the row a genuine RaBitQ result.
    """

    name = "rabitq"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 recall_floor_frac: float = 0.98,
                 rerank_grid: Optional[Sequence[int]] = None,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.recall_floor_frac = float(recall_floor_frac)
        self.rerank_grid = list(rerank_grid) if rerank_grid is not None else [
            self.k, 2 * self.k, 5 * self.k, 10 * self.k, 20 * self.k, 50 * self.k
        ]
        self.seed = int(seed)
        self._index: Optional[_RaBitQIndex] = None
        self._theta: Optional[Theta] = None
        self._curve: list[dict] = []
        self._used_upstream = False

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("RaBitQ.fit needs a non-empty dev set.")
        vectors = _reconstruct_host_vectors(host)
        if vectors is None:
            raise NotImplementedError(
                "RaBitQ needs the corpus vectors to quantize, but host "
                f"{getattr(host, 'name', '?')!r} does not expose them (e.g. "
                "pgvector keeps them in the database). Run RaBitQ on a host whose "
                "vectors are reconstructable (FAISS adapters), or build the "
                f"quantized index server-side via {UPSTREAM_URL}. See {UPSTREAM_CITE}."
            )
        self._index = _RaBitQIndex(vectors, seed=self.seed)
        self._used_upstream = False  # in-house faithful core (upstream lib optional)

        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]
        self._theta = self._fit_rerank(dev)

    def _fit_rerank(self, dev: Sequence[QueryItem]) -> Theta:
        """Sweep ``k_rerank`` on dev; pick the smallest one clearing the recall floor."""
        assert self._index is not None
        self._curve = []
        for kr in self.rerank_grid:
            recalls, lats = [], []
            for it in dev:
                t0 = time.perf_counter()
                ids, _ = self._index.search(it.vec, self.k, int(kr))
                lats.append((time.perf_counter() - t0) * 1000.0)
                r = recall_at_k(ids, it.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(r)
            mean_recall = float(np.mean(recalls)) if recalls else 0.0
            p99_lat = float(np.percentile(lats, 99)) if lats else float("inf")
            self._curve.append({"k_rerank": int(kr), "mean_recall": mean_recall,
                                "p99_latency_ms": p99_lat})
        if not self._curve:
            return {"k_rerank": int(self.k)}
        best_recall = max(c["mean_recall"] for c in self._curve)
        floor = self.recall_floor_frac * best_recall
        feasible = [c for c in self._curve if c["mean_recall"] >= floor]
        pool = feasible if feasible else self._curve
        chosen = min(pool, key=lambda c: c["k_rerank"])
        return {"k_rerank": int(chosen["k_rerank"])}

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if self._theta is None:
            raise RuntimeError("RaBitQ.choose called before fit().")
        return dict(self._theta)

    # ------------------------------------------------------- measured RaBitQ search
    def search(self, q: np.ndarray, theta: Theta, k: int):
        """Run one real RaBitQ-quantized search at ``theta`` (measured latency).

        This is the genuine RaBitQ operating point: a 1-bit code rank followed by an
        exact re-rank of ``k_rerank`` candidates. Returns ``(ids, dists, latency_ms)``.
        """
        if self._index is None:
            raise RuntimeError("RaBitQ.search called before fit().")
        kr = int(theta.get("k_rerank", self.k))
        t0 = time.perf_counter()
        ids, dists = self._index.search(q, int(k), kr)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return ids, dists, latency_ms

    def quantized_recall_at(self, q: QueryItem, theta: Theta, k: int) -> float:
        """Offline-gold recall@k of one query on the real quantized index."""
        ids, _, _ = self.search(q.vec, theta, k)
        return recall_at_k(ids, q.gold_ids, k)

    @property
    def used_upstream(self) -> bool:
        """True iff the official RaBitQ library drove the quantization (else in-house core)."""
        return self._used_upstream

    def rerank_curve(self) -> list[dict]:
        """The per-``k_rerank`` (recall, latency) curve recorded during fit."""
        return list(self._curve)
