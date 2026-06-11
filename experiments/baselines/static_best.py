"""Static-best baseline: one global ANN parameter setting for the whole workload.

This is the primary baseline Compass must beat. It mirrors how vector indexes
are tuned in practice today: an operator grid-searches the runtime knobs on a
held-out dev set, picks the single setting that maximises mean recall@10 subject
to the latency SLO, and freezes it for every query regardless of workload
structure. ``choose`` therefore ignores the query and returns the same global
``theta`` always.

Real, reproducible: ``fit`` runs the candidate settings through the real
``HostAdapter.search`` on real dev queries, measures real latency, and scores
real recall against gold ids. No latency or recall is synthesised.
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


class StaticBest(Baseline):
    """Grid-search a single global ``theta`` on the dev set under the SLO.

    Selection rule (§5 Static-best): among all grid settings whose measured MEAN
    dev latency is within ``slo_ms``, keep the one with the highest mean dev
    recall@10. If no setting meets the SLO, fall back to the lowest-latency
    setting so the index still answers within the tightest budget it can. The SLO
    governs MEAN latency (matching the Compass selector and the time-varying
    schedule), so every method is judged on the identical latency statistic.
    """

    name = "static_best"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.seed = int(seed)
        self._theta: Optional[Theta] = None
        self._grid_report: list[dict] = []

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        """Score every grid setting on ``dev``; store the SLO-feasible recall-max one."""
        rng = np.random.default_rng(self.seed)
        dev = list(dev)
        if not dev:
            raise ValueError("StaticBest.fit needs a non-empty dev set to grid-search.")
        # Deterministic dev order independent of caller iteration order.
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]

        best_feasible: Optional[tuple[float, Theta]] = None
        lowest_latency: Optional[tuple[float, Theta]] = None
        self._grid_report = []

        for theta in grid_iter(host.param_space()):
            recalls: list[float] = []
            lats: list[float] = []
            for item in dev:
                res = host.search(item.vec, theta, self.k)
                lats.append(res.latency_ms)
                r = recall_at_k(res.ids, item.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(r)
            mean_recall = float(np.mean(recalls)) if recalls else float("nan")
            mean_lat = float(np.mean(lats)) if lats else float("inf")
            p99_lat = float(np.percentile(lats, 99)) if lats else float("inf")
            self._grid_report.append(
                {"theta": dict(theta), "mean_recall": mean_recall,
                 "mean_latency_ms": mean_lat, "p99_latency_ms": p99_lat}
            )

            if lowest_latency is None or mean_lat < lowest_latency[0]:
                lowest_latency = (mean_lat, dict(theta))
            if mean_lat <= self.slo_ms and not np.isnan(mean_recall):
                if best_feasible is None or mean_recall > best_feasible[0]:
                    best_feasible = (mean_recall, dict(theta))

        if best_feasible is not None:
            self._theta = best_feasible[1]
        elif lowest_latency is not None:
            self._theta = lowest_latency[1]
        else:
            self._theta = {}

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        """Return the frozen global ``theta`` (query-independent by design)."""
        if self._theta is None:
            raise RuntimeError("StaticBest.choose called before fit().")
        return dict(self._theta)

    def grid_report(self) -> list[dict]:
        """Per-setting dev scores recorded during fit (for the §5.1 dev sweep log)."""
        return list(self._grid_report)
