"""Cluster-Oracle baseline: post-hoc per-cluster best ANN parameters.

This is the upper bound that proves cluster discovery is necessary. It uses
Compass's own ``OnlineClusterer`` to label queries into semantic clusters, then
grants each cluster its post-hoc optimal ``theta``: the grid setting that
maximises that cluster's mean recall@10 under the latency SLO, chosen with full
knowledge of every dev query in the cluster. No online learning, no exploration
cost. A real online method cannot exceed this within-cluster oracle, so the gap
between Compass and Cluster-Oracle bounds how much per-query adaptivity is left
on the table, while the gap between Static-best and Cluster-Oracle is the prize
that cluster-conditioned tuning unlocks.

Real, reproducible: per-cluster recall and latency come from the real host. The
clusterer is imported lazily so this module stays importable even before the
``compass.cluster`` module is present in a given checkout.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.baselines.base import (
    Baseline,
    HostAdapter,
    QueryItem,
    Theta,
    grid_iter,
    recall_at_k,
)


class ClusterOracle(Baseline):
    """Per-cluster post-hoc optimal ``theta`` under the SLO (upper bound).

    ``fit`` clusters the dev queries with ``OnlineClusterer``, then for each
    cluster keeps the SLO-feasible recall-max grid setting computed over that
    cluster's dev queries. ``choose`` returns the setting for the query's
    cluster: it reuses a cluster id passed in ``ctx['cluster']`` when the caller
    already assigned one (the Compass wrapper does), else assigns on the fly with
    the same fitted clusterer. Clusters never seen at fit time fall back to the
    global SLO-feasible best.
    """

    name = "cluster_oracle"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 K: int = config.K_DEFAULT, seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.K = int(K)
        self.seed = int(seed)
        self._clusterer = None
        self._per_cluster_theta: dict[int, Theta] = {}
        self._global_theta: Theta = {}

    def _make_clusterer(self, dim: int):
        """Lazily construct the OnlineClusterer (guarded: it may not exist yet)."""
        try:
            from experiments.compass.cluster import OnlineClusterer
        except Exception as exc:  # pragma: no cover - depends on sibling module
            raise NotImplementedError(
                "ClusterOracle needs experiments.compass.cluster.OnlineClusterer. "
                "That Compass component is authored separately; install/checkout it "
                "before running this upper-bound baseline."
            ) from exc
        return OnlineClusterer(dim=int(dim), k=self.K, seed=self.seed)

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("ClusterOracle.fit needs a non-empty dev set.")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]

        # Calibrate K if the clusterer supports it, then warm the centroids.
        embs = np.stack([np.asarray(it.vec, dtype=np.float32) for it in dev])
        self._clusterer = self._make_clusterer(dim=int(embs.shape[1]))
        calibrate = getattr(self._clusterer, "calibrate", None)
        if callable(calibrate):
            calibrate(embs)
        labels: list[int] = []
        for it in dev:
            e = np.asarray(it.vec, dtype=np.float32)
            c = int(self._clusterer.assign(e))
            self._clusterer.update(e)
            labels.append(c)

        # Group dev queries by cluster, grid-search each group post-hoc.
        groups: dict[int, list[QueryItem]] = {}
        for c, it in zip(labels, dev):
            groups.setdefault(c, []).append(it)

        self._per_cluster_theta = {}
        for c, items in groups.items():
            self._per_cluster_theta[c] = self._best_theta(host, items)
        # Global fallback over all dev queries for unseen clusters at runtime.
        self._global_theta = self._best_theta(host, dev)

    def _best_theta(self, host: HostAdapter, items: Sequence[QueryItem]) -> Theta:
        """SLO-feasible recall-max grid setting over ``items`` (lowest-latency if none feasible).

        Feasibility is on MEAN latency, matching the Compass selector and the
        time-varying schedule so the oracle is judged on the identical statistic.
        """
        best_feasible: Optional[tuple[float, Theta]] = None
        lowest_latency: Optional[tuple[float, Theta]] = None
        for theta in grid_iter(host.param_space()):
            recalls, lats = [], []
            for it in items:
                res = host.search(it.vec, theta, self.k)
                lats.append(res.latency_ms)
                r = recall_at_k(res.ids, it.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(r)
            mean_recall = float(np.mean(recalls)) if recalls else float("nan")
            mean_lat = float(np.mean(lats)) if lats else float("inf")
            if lowest_latency is None or mean_lat < lowest_latency[0]:
                lowest_latency = (mean_lat, dict(theta))
            if mean_lat <= self.slo_ms and not np.isnan(mean_recall):
                if best_feasible is None or mean_recall > best_feasible[0]:
                    best_feasible = (mean_recall, dict(theta))
        if best_feasible is not None:
            return best_feasible[1]
        return lowest_latency[1] if lowest_latency is not None else {}

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if not self._per_cluster_theta and not self._global_theta:
            raise RuntimeError("ClusterOracle.choose called before fit().")
        c: Optional[int] = None
        if ctx is not None and "cluster" in ctx:
            c = int(ctx["cluster"])
        elif self._clusterer is not None:
            c = int(self._clusterer.assign(np.asarray(q.vec, dtype=np.float32)))
        if c is not None and c in self._per_cluster_theta:
            return dict(self._per_cluster_theta[c])
        return dict(self._global_theta)

    def per_cluster_theta(self) -> dict[int, Theta]:
        """The fitted per-cluster optimal settings (for §5.3 oracle reporting)."""
        return {c: dict(t) for c, t in self._per_cluster_theta.items()}
