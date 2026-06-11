"""Shared workload machinery for Compass regimes (DESIGN_BRIEF S5.1).

A *workload* is a deterministic query stream that realises one of the four
regimes from ``config.REGIMES`` (static / drift / growth / multiclass). Every
regime samples queries from a fixed pool of pre-embedded query vectors, mixing
them across semantic *clusters* with a regime-specific schedule. The clusters
here are an over-clustering of the query pool used only to drive the mixing
schedule; they are not Compass's online clusters and never leak into the
wrapper.

This module provides:

  * :func:`make_clustered_queries` , partition a query-embedding matrix into
    ``K`` clusters and draw a length-``n`` stream whose per-step cluster is
    chosen from a (possibly time-varying) mixture, returning ``QueryItem`` s in
    stream order.
  * :class:`BaseWorkload` , a concrete :class:`Workload` base that owns the
    query pool, the optional gold-id table, the cluster partition, the RNG, and
    the streaming loop. Subclasses only supply a ``mix(t)`` schedule and, for
    growth, a ``growth_events`` generator.

Every numeric value a workload yields is either a real pre-embedded query
vector or a real gold-id list loaded from a dataset. Nothing is a measured
experimental outcome; the workload only *orders* real inputs. All randomness is
seeded from ``config.GLOBAL_SEED`` (overridable per instance) so a regime is
byte-for-byte reproducible.

Only numpy is imported at the top level. scikit-learn is used for the
``make_clustered_queries`` k-means partition and is imported lazily with a clear
error if it is missing.
"""
from __future__ import annotations

from typing import Iterator, Optional, Sequence

import numpy as np

from experiments import config
from experiments.compass.interfaces import QueryItem, Workload


# --------------------------------------------------------------------------- utils
def _rng(seed: Optional[int]) -> np.random.Generator:
    """Seeded numpy Generator; defaults to ``config.GLOBAL_SEED``."""
    return np.random.default_rng(config.GLOBAL_SEED if seed is None else int(seed))


def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalisation (single vector or ``(n, dim)`` batch).

    Query embeddings live under cosine geometry, so normalising once keeps the
    cluster partition consistent with how the host adapters and the online
    clusterer treat distances.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        n = float(np.sqrt(np.dot(x, x)))
        return x / (n + eps)
    norms = np.sqrt(np.einsum("ij,ij->i", x, x))
    return x / (norms[:, None] + eps)


def _require_sklearn():
    """Import scikit-learn lazily; raise a clear error if it is unavailable."""
    try:
        import sklearn  # noqa: F401
    except Exception as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "make_clustered_queries needs scikit-learn (KMeans) to partition the "
            "query pool. Install scikit-learn>=1.4 on the experiment host."
        ) from exc


def _normalize_mix(mix: Sequence[float], k: int) -> np.ndarray:
    """Coerce a mixture weight vector to a length-``k`` probability simplex.

    Missing / short vectors are padded with zeros, negatives are clipped, and a
    degenerate all-zero vector falls back to the uniform mixture so the stream
    sampler always has a valid categorical distribution.
    """
    w = np.zeros(k, dtype=np.float64)
    m = np.asarray(list(mix), dtype=np.float64).ravel() if mix is not None else np.array([])
    take = min(k, m.shape[0])
    if take:
        w[:take] = m[:take]
    np.clip(w, 0.0, None, out=w)
    s = float(w.sum())
    if s <= 0.0:
        return np.full(k, 1.0 / k, dtype=np.float64)
    return w / s


def cluster_query_pool(query_emb: np.ndarray, k: int,
                       seed: Optional[int] = None) -> tuple[np.ndarray, list[np.ndarray]]:
    """Partition a query-embedding matrix into ``k`` clusters.

    Returns ``(labels, members)`` where ``labels`` is a length-``n`` array of
    cluster ids and ``members[c]`` is the array of row indices assigned to
    cluster ``c``. The partition is a seeded k-means over the L2-normalised
    embeddings, so it is deterministic for a fixed seed. Empty clusters (if any)
    yield empty member arrays; the stream sampler treats them as unusable.
    """
    X = _l2_normalize(np.asarray(query_emb, dtype=np.float64))
    n = X.shape[0]
    k = int(max(1, min(k, n)))
    if k == 1 or n <= 1:
        labels = np.zeros(n, dtype=np.int64)
        return labels, [np.arange(n, dtype=np.int64)]
    _require_sklearn()
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, n_init=4, random_state=config.GLOBAL_SEED if seed is None else int(seed))
    labels = km.fit_predict(X).astype(np.int64)
    members = [np.where(labels == c)[0].astype(np.int64) for c in range(k)]
    return labels, members


def _draw_from_cluster(members: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one row index uniformly from a cluster's member pool."""
    if members.shape[0] == 0:
        return -1
    return int(members[int(rng.integers(members.shape[0]))])


def make_clustered_queries(
    embeddings: np.ndarray,
    K: int,
    mix,
    n: Optional[int] = None,
    gold_ids: Optional[Sequence[Optional[np.ndarray]]] = None,
    qids: Optional[Sequence[str]] = None,
    seed: Optional[int] = None,
    members: Optional[list[np.ndarray]] = None,
) -> list[QueryItem]:
    """Draw a clustered query stream from a pool of pre-embedded queries.

    The pool ``embeddings`` (shape ``(N, dim)``) is partitioned into ``K``
    clusters. A length-``n`` stream is then sampled: at each step a source
    cluster is drawn from a mixture and one query is drawn uniformly from that
    cluster. Each emitted :class:`QueryItem` carries the real pooled embedding,
    its real gold ids when ``gold_ids`` is supplied, and a ``meta`` record with
    the source cluster (for diagnostics, not consumed by Compass).

    Parameters
    ----------
    embeddings:
        Query-embedding matrix ``(N, dim)`` from ``loaders.load_embeddings``.
    K:
        Number of mixing clusters to partition the pool into.
    mix:
        Either a static mixture weight vector of length ``K`` (IID stream) or a
        callable ``mix(t) -> weights`` returning a length-``K`` weight vector
        for stream position ``t`` (time-varying regimes). Weights are
        normalised to a simplex; a zero / missing vector becomes uniform.
    n:
        Stream length. Defaults to the pool size ``N``.
    gold_ids:
        Optional per-pool-row ground-truth id arrays, aligned with
        ``embeddings`` rows. ``None`` entries (or a ``None`` table) yield items
        without gold ids, which the gold-mode recall counter skips.
    qids:
        Optional per-pool-row string ids. Synthesised as ``q{row}`` otherwise.
    seed:
        RNG seed; defaults to ``config.GLOBAL_SEED``.
    members:
        Optional precomputed cluster member index lists (from
        :func:`cluster_query_pool`); recomputed when omitted.

    Returns
    -------
    list[QueryItem]
        The stream in order. The query at step ``t`` has
        ``meta["src_cluster"]`` set to the cluster it was drawn from and
        ``meta["t"]`` set to ``t``.
    """
    emb = _l2_normalize(np.asarray(embeddings, dtype=np.float64))
    N = emb.shape[0]
    if N == 0:
        return []
    K = int(max(1, min(K, N)))
    n = int(N if n is None else n)
    rng = _rng(seed)

    if members is None:
        _labels, members = cluster_query_pool(emb, K, seed=seed)
    usable = [c for c in range(len(members)) if members[c].shape[0] > 0]
    if not usable:
        usable = [0]
        members = [np.arange(N, dtype=np.int64)]

    callable_mix = callable(mix)
    static_w = None
    if not callable_mix:
        static_w = _normalize_mix(mix, len(members))

    items: list[QueryItem] = []
    for t in range(n):
        w = _normalize_mix(mix(t), len(members)) if callable_mix else static_w
        # Zero out unusable (empty) clusters then renormalise over usable ones.
        wm = w.copy()
        mask = np.zeros_like(wm)
        mask[usable] = 1.0
        wm = wm * mask
        s = float(wm.sum())
        if s <= 0.0:
            c = int(usable[int(rng.integers(len(usable)))])
        else:
            c = int(rng.choice(len(members), p=wm / s))
        row = _draw_from_cluster(members[c], rng)
        if row < 0:
            row = int(rng.integers(N))
            c = -1
        gid = None
        if gold_ids is not None and row < len(gold_ids):
            g = gold_ids[row]
            if g is not None:
                gid = np.asarray(g).ravel()
        qid = str(qids[row]) if (qids is not None and row < len(qids)) else f"q{row}"
        items.append(
            QueryItem(
                qid=qid,
                vec=emb[row].astype(np.float32),
                gold_ids=gid,
                meta={"src_cluster": int(c), "pool_row": int(row), "t": int(t)},
            )
        )
    return items


# --------------------------------------------------------------------------- base
class BaseWorkload(Workload):
    """Concrete :class:`Workload` base shared by every regime.

    A subclass supplies a mixing schedule through :meth:`mix` (a length-``K``
    weight vector for a given stream position). The base owns the query pool,
    the cluster partition, the optional gold table, the RNG, and the streaming
    loop, and implements :meth:`__iter__`. Regimes that ingest data (growth)
    override :meth:`growth_events`; the default yields nothing.

    Parameters
    ----------
    query_emb:
        Pool of pre-embedded query vectors ``(N, dim)``.
    n_queries:
        Length of the emitted stream. Defaults to the pool size.
    K:
        Number of mixing clusters (defaults to ``config.K_DEFAULT``).
    gold_ids:
        Optional per-pool-row gold id arrays aligned with ``query_emb`` rows.
    qids:
        Optional per-pool-row string ids.
    seed:
        RNG seed; defaults to ``config.GLOBAL_SEED``.
    """

    name = "base"

    def __init__(
        self,
        query_emb: np.ndarray,
        n_queries: Optional[int] = None,
        K: int = config.K_DEFAULT,
        gold_ids: Optional[Sequence[Optional[np.ndarray]]] = None,
        qids: Optional[Sequence[str]] = None,
        seed: int = config.GLOBAL_SEED,
    ) -> None:
        self.query_emb = _l2_normalize(np.asarray(query_emb, dtype=np.float64))
        self.N = int(self.query_emb.shape[0])
        if self.N == 0:
            raise ValueError(f"{type(self).__name__} needs a non-empty query pool.")
        self.dim = int(self.query_emb.shape[1])
        self.n_queries = int(self.N if n_queries is None else n_queries)
        self.K = int(max(1, min(K, self.N)))
        self.gold_ids = list(gold_ids) if gold_ids is not None else None
        self.qids = list(qids) if qids is not None else None
        self.seed = int(seed)
        self._labels, self._members = cluster_query_pool(self.query_emb, self.K, seed=self.seed)

    # ------------------------------------------------------------- schedule hook
    def mix(self, t: int) -> np.ndarray:
        """Cluster mixture weights at stream position ``t``.

        The default is a uniform IID mixture. Regimes override this to ramp,
        grow, or rotate the mixture over the stream.
        """
        return np.full(len(self._members), 1.0 / max(1, len(self._members)), dtype=np.float64)

    # ------------------------------------------------------------- Workload API
    def __iter__(self) -> Iterator[QueryItem]:
        """Yield the regime's query stream in order.

        Delegates to :func:`make_clustered_queries` with this regime's
        ``mix`` schedule so every regime shares one reproducible sampler.
        """
        stream = make_clustered_queries(
            self.query_emb,
            self.K,
            self.mix,
            n=self.n_queries,
            gold_ids=self.gold_ids,
            qids=self.qids,
            seed=self.seed,
            members=self._members,
        )
        for item in stream:
            yield item

    def growth_events(self) -> Iterator[np.ndarray]:
        """Default: no data ingestion (only the growth regime overrides this)."""
        return iter(())

    # ------------------------------------------------------------- manifest
    def manifest(self) -> dict:
        """Static description of the workload (no results)."""
        return {
            "regime": self.name,
            "n_queries": self.n_queries,
            "pool_size": self.N,
            "dim": self.dim,
            "K": self.K,
            "has_gold": self.gold_ids is not None,
            "seed": self.seed,
            "cluster_sizes": [int(m.shape[0]) for m in self._members],
        }


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid."""
    if x >= 0:
        z = np.exp(-x)
        return float(1.0 / (1.0 + z))
    z = np.exp(x)
    return float(z / (1.0 + z))
