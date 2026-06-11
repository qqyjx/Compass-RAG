"""Temporal-Oracle baseline: the per-timestep SLO-optimal arm (upper bound).

This is the upper bound for the *time-varying operating point* (DESIGN_BRIEF
S3.3 / S5.1). Where Static-best freezes one global arm and Cluster-Oracle freezes
one arm per cluster, the Temporal-Oracle is allowed to switch arms at every
timestep with full, offline knowledge of (a) the SLO schedule ``slo(t)`` and
(b) each arm's dev-measured (recall, mean-latency). At timestep ``t`` it returns
``argmax_theta recall(theta) s.t. mean_latency(theta) <= slo(t)``.

No online method can exceed this within-frontier oracle, so the gap between
Compass and Temporal-Oracle bounds the adaptivity Compass leaves on the table,
while the gap between Static-best / Cluster-Oracle and Temporal-Oracle is exactly
the prize that *temporal* tracking unlocks -- the prize a fixed-arm method
forfeits because it cannot follow the moving operating point. The schedule is
supplied per query through ``ctx['slo']`` by the run driver, which uses the same
``slo(t)`` for Compass's selector and the windowed SLO-attainment metric, so the
comparison is judged against the identical operating point at every ``t``.

Real, reproducible: the per-arm (recall, latency) table comes from the real host
on real dev queries; only the *selection* is an oracle (it sees the schedule).
The SLO governs MEAN latency, matching every other method here.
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


class TemporalOracle(Baseline):
    """Per-timestep SLO-optimal arm under a known schedule (offline upper bound).

    ``fit`` measures every grid arm's mean recall@k and mean latency on the dev
    set. ``choose`` reads the current SLO from ``ctx['slo']`` (the run driver
    passes ``slo(t)``) and returns the recall-max arm whose mean latency fits;
    if none fits, the lowest-mean-latency arm. With no ``ctx['slo']`` it falls
    back to the constructor ``slo_ms`` so the baseline is still well-defined.
    """

    name = "temporal_oracle"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.seed = int(seed)
        # arm table: list of (theta, mean_recall, mean_latency_ms)
        self._table: list[tuple[Theta, float, float]] = []
        self._lowest_lat_theta: Theta = {}

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        rng = np.random.default_rng(self.seed)
        dev = list(dev)
        if not dev:
            raise ValueError("TemporalOracle.fit needs a non-empty dev set.")
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]

        table: list[tuple[Theta, float, float]] = []
        lowest: Optional[tuple[float, Theta]] = None
        for theta in grid_iter(host.param_space()):
            recalls, lats = [], []
            for it in dev:
                res = host.search(it.vec, theta, self.k)
                lats.append(float(res.latency_ms))
                r = recall_at_k(res.ids, it.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(float(r))
            mean_recall = float(np.mean(recalls)) if recalls else float("nan")
            mean_lat = float(np.mean(lats)) if lats else float("inf")
            table.append((dict(theta), mean_recall, mean_lat))
            if lowest is None or mean_lat < lowest[0]:
                lowest = (mean_lat, dict(theta))
        self._table = table
        self._lowest_lat_theta = lowest[1] if lowest is not None else {}

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if not self._table:
            raise RuntimeError("TemporalOracle.choose called before fit().")
        slo = float(ctx["slo"]) if (ctx is not None and "slo" in ctx) else self.slo_ms
        best: Optional[tuple[float, Theta]] = None
        for theta, mean_recall, mean_lat in self._table:
            if mean_lat <= slo and not np.isnan(mean_recall):
                if best is None or mean_recall > best[0]:
                    best = (mean_recall, theta)
        if best is not None:
            return dict(best[1])
        return dict(self._lowest_lat_theta)

    def arm_table(self) -> list[dict]:
        """The fitted per-arm (recall, mean-latency) table (for §5 oracle logging)."""
        return [{"theta": dict(t), "mean_recall": r, "mean_latency_ms": l}
                for (t, r, l) in self._table]
