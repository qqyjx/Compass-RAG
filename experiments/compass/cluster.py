"""Online query semantic clustering for Compass (DESIGN_BRIEF section 3.1).

``OnlineClusterer`` maintains K streaming centroids over the query-embedding
stream with zero supervision and a per-query budget small enough to sit inside
the wrapper-overhead envelope. It implements the ``Clusterer`` contract from
``experiments.compass.interfaces``:

  - ``assign(e)``  : nearest-centroid lookup, O(K) cosine distance.
  - ``update(e)``  : coreset-weighted online centroid move toward ``e``.
  - ``calibrate``  : silhouette sweep over ``config.K_SWEEP`` to auto-pick K
                     during the first calibration window.
  - ``maybe_spawn``: when the pending bucket of far-away queries fills, run a
                     local k-means over it and promote one tight sub-cluster to
                     a brand-new centroid (dynamic-K growth).
  - ``stats()``    : intra-cluster variance, inter-cluster separation, and the
                     dynamic-K adjustment count.

New-cluster detection uses a distance threshold ``tau_new`` that tracks the
``config.TAU_NEW_PERCENTILE`` quantile of recent assignment distances, so the
threshold adapts to the embedding geometry instead of a hard-coded radius.

The module imports only numpy at top level. scikit-learn is used for the
silhouette score and the local k-means; both imports are guarded so the module
stays importable when sklearn is absent, raising a clear error only if the
sklearn-backed paths are actually exercised. All randomness is seeded from
``config.GLOBAL_SEED`` for determinism.
"""
from __future__ import annotations

import argparse
import collections
from typing import Optional

import numpy as np

try:  # package-relative import when run as experiments.compass.cluster
    from .interfaces import Clusterer
    from .. import config
except ImportError:  # pragma: no cover - direct-script / flat-path execution
    from interfaces import Clusterer  # type: ignore
    import config  # type: ignore


# --------------------------------------------------------------------------- utils
def _l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Row-wise L2 normalisation. Works for a single vector or a (n, dim) batch.

    Query embeddings (BGE / E5) are used under cosine geometry, so we normalise
    once on ingest and then treat squared Euclidean distance as 2(1 - cos).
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
            "OnlineClusterer.calibrate / maybe_spawn need scikit-learn "
            "(silhouette_score, KMeans). Install scikit-learn>=1.4 on the "
            "experiment host."
        ) from exc


# --------------------------------------------------------------------------- main
class OnlineClusterer(Clusterer):
    """Streaming coreset online k-means over query embeddings.

    Parameters
    ----------
    dim:
        Embedding dimensionality (e.g. 1024 for BGE-large).
    k:
        Initial number of clusters. Defaults to ``config.K_DEFAULT``; may be
        overwritten by :meth:`calibrate`.
    tau_new_percentile:
        Quantile of recent assignment distances above which a query is treated
        as far from every centroid and stashed into the pending bucket.
        Defaults to ``config.TAU_NEW_PERCENTILE``.
    pending_capacity:
        Number of stashed queries that triggers a spawn attempt (section 3.1
        fixes this at 100).
    seed:
        RNG seed; defaults to ``config.GLOBAL_SEED`` for reproducibility.
    """

    PENDING_CAPACITY_DEFAULT = 100
    #: Sliding window of recent assignment distances feeding the adaptive tau.
    _DIST_HISTORY = 2000

    def __init__(
        self,
        dim: int,
        k: int = config.K_DEFAULT,
        tau_new_percentile: float = config.TAU_NEW_PERCENTILE,
        pending_capacity: int = PENDING_CAPACITY_DEFAULT,
        seed: int = config.GLOBAL_SEED,
    ) -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        if k <= 0:
            raise ValueError("k must be positive")
        self.dim = int(dim)
        self.k = int(k)
        self.tau_new_percentile = float(tau_new_percentile)
        self.pending_capacity = int(pending_capacity)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)

        # Centroids and the coreset weight (running mass) behind each centroid.
        self.centroids: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.counts: np.ndarray = np.zeros((0,), dtype=np.float64)

        # Pending bucket of far-from-everything queries awaiting a spawn.
        self._pending: list[np.ndarray] = []

        # Adaptive tau: running window of nearest-centroid distances.
        self._dist_window: collections.deque[float] = collections.deque(
            maxlen=self._DIST_HISTORY
        )
        self._tau_new: float = float("inf")

        # Bookkeeping.
        self._n_seen: int = 0
        self._dynamic_k_adjusts: int = 0          # spawns + calibration re-fits
        self._calibrated: bool = False

    # ------------------------------------------------------------- seeding helper
    def _seed_centroid(self, e: np.ndarray) -> int:
        """Append ``e`` as a fresh unit-mass centroid; return its id."""
        e = _l2_normalize(e).reshape(1, -1)
        self.centroids = np.vstack([self.centroids, e]) if self.centroids.size else e.copy()
        self.counts = np.append(self.counts, 1.0)
        self.k = self.centroids.shape[0]
        return self.centroids.shape[0] - 1

    def _nearest(self, e: np.ndarray) -> tuple[int, float]:
        """Return (centroid_id, squared-cosine-distance) for the nearest centroid."""
        if self.centroids.shape[0] == 0:
            return -1, float("inf")
        diff = self.centroids - e[None, :]
        d2 = np.einsum("ij,ij->i", diff, diff)
        j = int(np.argmin(d2))
        return j, float(d2[j])

    # ------------------------------------------------------------- Clusterer API
    def assign(self, e: np.ndarray) -> int:
        """Return the id of the nearest centroid to query embedding ``e``.

        If no centroid exists yet (cold start) the first query seeds cluster 0.
        Distance is squared Euclidean on the L2-normalised embedding, i.e.
        monotone in cosine distance. The nearest distance is folded into the
        sliding window that drives the adaptive ``tau_new`` threshold.
        """
        e = _l2_normalize(e)
        if self.centroids.shape[0] == 0:
            return self._seed_centroid(e)
        j, d2 = self._nearest(e)
        # Only accepted (near) distances anchor tau_new, so a genuine outlier
        # cluster does not inflate its own spawn threshold.
        if not (np.isfinite(self._tau_new) and d2 > self._tau_new):
            self._dist_window.append(d2)
            self._refresh_tau()
        return j

    def update(self, e: np.ndarray) -> None:
        """Online coreset move of the nearest centroid toward ``e``.

        Far-from-everything queries (nearest distance above ``tau_new``) are
        stashed into the pending bucket instead of dragging an existing centroid,
        which keeps clusters tight and feeds :meth:`maybe_spawn`. The accepted
        update is a count-weighted streaming mean, equivalent to a coreset move
        with a decaying learning rate ``1 / count``.
        """
        e = _l2_normalize(e)
        self._n_seen += 1

        if self.centroids.shape[0] == 0:
            self._seed_centroid(e)
            return

        j, d2 = self._nearest(e)

        if np.isfinite(self._tau_new) and d2 > self._tau_new:
            # Far from every centroid: stash for a possible new cluster. Its
            # distance is excluded from the window so the threshold stays
            # anchored to the in-cluster geometry.
            self._pending.append(e.copy())
            return

        # Accepted (near) query: fold its distance into the adaptive threshold.
        self._dist_window.append(d2)
        self._refresh_tau()

        # Count-weighted streaming centroid move (coreset mean).
        self.counts[j] += 1.0
        lr = 1.0 / self.counts[j]
        self.centroids[j] = (1.0 - lr) * self.centroids[j] + lr * e
        # Re-normalise so cosine geometry is preserved after the move.
        self.centroids[j] = _l2_normalize(self.centroids[j])

    def maybe_spawn(self) -> Optional[int]:
        """Spawn a new cluster from the pending bucket when it is full.

        Runs a small local k-means over the stashed far-away queries, keeps the
        tightest sub-group as a new centroid, and returns its id. Queries in the
        retained sub-group are consumed; the remainder stay pending. Returns
        ``None`` when the bucket has not reached ``pending_capacity``.
        """
        if len(self._pending) < self.pending_capacity:
            return None

        _require_sklearn()
        from sklearn.cluster import KMeans

        pts = _l2_normalize(np.asarray(self._pending, dtype=np.float64))
        # Split the pending mass into a few candidate groups; pick the densest.
        n_sub = int(min(4, max(2, pts.shape[0] // 25)))
        km = KMeans(n_clusters=n_sub, n_init=4, random_state=self.seed)
        labels = km.fit_predict(pts)

        best_lbl, best_inertia = -1, float("inf")
        for lbl in range(n_sub):
            grp = pts[labels == lbl]
            if grp.shape[0] < 2:
                continue
            c = grp.mean(axis=0)
            inertia = float(np.mean(np.einsum("ij,ij->i", grp - c, grp - c)))
            if inertia < best_inertia:
                best_inertia, best_lbl = inertia, lbl

        if best_lbl < 0:
            # No coherent sub-group yet; drop the oldest to bound memory.
            self._pending = self._pending[self.pending_capacity // 2:]
            return None

        grp = pts[labels == best_lbl]
        centroid = _l2_normalize(grp.mean(axis=0)).reshape(1, -1)
        self.centroids = np.vstack([self.centroids, centroid])
        self.counts = np.append(self.counts, float(grp.shape[0]))
        self.k = self.centroids.shape[0]
        new_id = self.centroids.shape[0] - 1
        self._dynamic_k_adjusts += 1

        # Consume the promoted sub-group; keep the rest pending.
        keep = [self._pending[i] for i in range(len(self._pending))
                if labels[i] != best_lbl]
        self._pending = keep
        return new_id

    def calibrate(self, embeddings: np.ndarray) -> int:
        """Auto-pick K by sweeping silhouette score over ``config.K_SWEEP``.

        Called once on the calibration window (first ~``config.CALIBRATION_QUERIES``
        queries). Fits k-means for each candidate K, scores each fit by mean
        silhouette on a deterministic subsample, and re-seeds the centroids at
        the best K. Returns the chosen K. If only one cluster is feasible (too
        few points) it leaves K unchanged.
        """
        _require_sklearn()
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        X = _l2_normalize(np.asarray(embeddings, dtype=np.float64))
        n = X.shape[0]
        if n < 4:
            self._calibrated = True
            return self.k

        # Deterministic subsample to keep the silhouette O(s^2) cost bounded.
        sample_cap = 1000
        if n > sample_cap:
            idx = self._rng.choice(n, size=sample_cap, replace=False)
            Xs = X[idx]
        else:
            Xs = X

        best_k, best_score, best_centroids = self.k, -1.0, None
        for cand in config.K_SWEEP:
            if cand >= Xs.shape[0]:
                continue
            km = KMeans(n_clusters=cand, n_init=4, random_state=self.seed)
            labels = km.fit_predict(Xs)
            if len(np.unique(labels)) < 2:
                continue
            score = float(silhouette_score(Xs, labels, metric="euclidean"))
            if score > best_score:
                best_score, best_k = score, cand
                best_centroids = km.cluster_centers_.copy()

        if best_centroids is not None and best_k != self.k:
            self._dynamic_k_adjusts += 1
        if best_centroids is not None:
            self.centroids = _l2_normalize(best_centroids)
            # Approximate the coreset mass behind each re-seeded centroid.
            _, counts = np.unique(
                np.argmin(
                    ((Xs[:, None, :] - self.centroids[None, :, :]) ** 2).sum(-1),
                    axis=1,
                ),
                return_counts=True,
            )
            mass = np.ones(self.centroids.shape[0], dtype=np.float64)
            mass[: counts.shape[0]] = counts.astype(np.float64)
            self.counts = mass
            self.k = self.centroids.shape[0]
            # Seed the distance window so tau_new is meaningful immediately.
            d2 = ((Xs[:, None, :] - self.centroids[None, :, :]) ** 2).sum(-1).min(1)
            self._dist_window.clear()
            self._dist_window.extend(float(v) for v in d2[-self._DIST_HISTORY:])
            self._refresh_tau()

        self._calibrated = True
        return self.k

    def stats(self) -> dict:
        """Return clustering health metrics (section 3.1 reporting contract).

        Keys:
          - ``k``: current cluster count.
          - ``intra_variance``: coreset-mass-weighted mean squared radius proxy,
            estimated from recent assignment distances (intra-cluster variance).
          - ``inter_separation``: mean pairwise centroid distance (inter-cluster
            separation); 0.0 when fewer than two clusters exist.
          - ``dynamic_k_adjusts``: count of calibration re-fits plus spawns.
          - ``n_pending`` / ``n_seen`` / ``tau_new`` / ``calibrated``: state.
        """
        intra = float(np.mean(self._dist_window)) if self._dist_window else 0.0
        if self.centroids.shape[0] >= 2:
            C = self.centroids
            diff = C[:, None, :] - C[None, :, :]
            d2 = np.einsum("ijk,ijk->ij", diff, diff)
            iu = np.triu_indices(C.shape[0], k=1)
            inter = float(np.mean(np.sqrt(np.maximum(d2[iu], 0.0))))
        else:
            inter = 0.0
        return {
            "k": int(self.centroids.shape[0]),
            "intra_variance": intra,
            "inter_separation": inter,
            "dynamic_k_adjusts": int(self._dynamic_k_adjusts),
            "n_pending": int(len(self._pending)),
            "n_seen": int(self._n_seen),
            "tau_new": self._tau_new,
            "calibrated": bool(self._calibrated),
        }

    # ------------------------------------------------------------- internals
    def _refresh_tau(self) -> None:
        """Recompute the adaptive new-cluster distance threshold.

        ``tau_new`` is the ``tau_new_percentile`` quantile of the recent
        nearest-centroid distance window. It stays ``inf`` until enough history
        accumulates so that early queries never spuriously spawn clusters.
        """
        if len(self._dist_window) < 50:
            self._tau_new = float("inf")
            return
        self._tau_new = float(
            np.quantile(np.fromiter(self._dist_window, dtype=np.float64),
                        self.tau_new_percentile)
        )


# --------------------------------------------------------------------------- manifest
def manifest() -> dict:
    """Self-describing manifest for the orchestrator / runbook.

    Reports the module contract, the design constants it honours, and its
    dependency posture (numpy hard, sklearn guarded). Contains no results.
    """
    return {
        "module": "experiments.compass.cluster",
        "implements": "experiments.compass.interfaces.Clusterer",
        "class": "OnlineClusterer",
        "section": "DESIGN_BRIEF 3.1 (Zero-Supervision Query Semantic Clustering)",
        "methods": ["assign", "update", "maybe_spawn", "calibrate", "stats"],
        "design_constants": {
            "K_SWEEP": config.K_SWEEP,
            "K_DEFAULT": config.K_DEFAULT,
            "TAU_NEW_PERCENTILE": config.TAU_NEW_PERCENTILE,
            "CALIBRATION_QUERIES": config.CALIBRATION_QUERIES,
            "pending_capacity": OnlineClusterer.PENDING_CAPACITY_DEFAULT,
        },
        "deterministic_seed": config.GLOBAL_SEED,
        "hard_deps": ["numpy"],
        "guarded_deps": ["scikit-learn"],
        "produces_results": False,
    }


# --------------------------------------------------------------------------- self-test
def _self_test(seed: int = config.GLOBAL_SEED) -> dict:
    """Deterministic smoke test on synthetic Gaussian-mixture embeddings.

    Builds a few well-separated query blobs, calibrates K, streams the points
    through assign/update, injects a far-away blob to exercise the pending
    bucket and ``maybe_spawn``, and returns the final ``stats()``. No latency or
    recall numbers are produced; this only checks the clustering machinery.
    """
    rng = np.random.default_rng(seed)
    dim = 32
    n_true = 4
    # Tight, well-separated unit-direction blobs so the silhouette sweep has a
    # clean optimum and clusters stay coherent under streaming updates.
    dirs = _l2_normalize(rng.normal(size=(n_true, dim)))
    blobs = []
    for d in dirs:
        pts = d[None, :] + rng.normal(size=(250, dim)) * 0.08
        blobs.append(_l2_normalize(pts))
    X = _l2_normalize(np.vstack(blobs))
    rng.shuffle(X)

    clu = OnlineClusterer(dim=dim, seed=seed)
    chosen_k = clu.calibrate(X[: config.CALIBRATION_QUERIES])
    for e in X:
        clu.assign(e)
        clu.update(e)

    # A genuinely distant outlier cluster (a held-out unit direction far from
    # every calibrated centroid) larger than the pending capacity, so the
    # pending bucket fills and maybe_spawn promotes a new centroid.
    outlier_dir = _l2_normalize(rng.normal(size=(dim,)))
    far = _l2_normalize(outlier_dir[None, :] + rng.normal(size=(300, dim)) * 0.05)
    spawned = None
    for e in far:
        clu.assign(e)
        clu.update(e)
        s = clu.maybe_spawn()
        if s is not None:
            spawned = s

    st = clu.stats()
    st["chosen_k"] = int(chosen_k)
    st["spawned_id"] = spawned
    return st


def main() -> None:
    parser = argparse.ArgumentParser(description="OnlineClusterer self-test / manifest.")
    parser.add_argument("--manifest", action="store_true", help="print manifest and exit")
    parser.add_argument("--seed", type=int, default=config.GLOBAL_SEED)
    args = parser.parse_args()

    import json

    if args.manifest:
        print(json.dumps(manifest(), indent=2))
        return

    result = _self_test(seed=args.seed)
    print(json.dumps({"manifest": manifest(), "self_test": result}, indent=2, default=str))


if __name__ == "__main__":
    main()
