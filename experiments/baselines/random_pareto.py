"""Random-Pareto baseline: pick a random arm from the dev Pareto frontier.

A naive non-adaptive control. ``fit`` measures every grid setting on the dev set
to get its mean recall@10 and P50 latency, computes the non-dominated frontier
(recall up, latency down), and ``choose`` draws a uniformly random arm from that
frontier for each query using a seeded RNG. This isolates the value of *which*
Pareto arm to pick per cluster: it sits on the same frontier as Compass but
chooses blindly, so any Compass gain over it is attributable to the SLO-projected
per-cluster selection rather than to frontier discovery.

Real, reproducible: the frontier is built from real host measurements; only the
selection among frontier arms is randomised, and that randomness is seeded.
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


def pareto_front(points: Sequence[tuple[float, float]]) -> list[int]:
    """Indices of non-dominated points maximising coord-0, minimising coord-1.

    A point ``i`` is dominated when some other point has recall ≥ and latency ≤
    with at least one strict. Ties (identical recall and latency) are all kept.
    """
    idx: list[int] = []
    for i, (ri, li) in enumerate(points):
        dominated = False
        for j, (rj, lj) in enumerate(points):
            if j == i:
                continue
            if rj >= ri and lj <= li and (rj > ri or lj < li):
                dominated = True
                break
        if not dominated:
            idx.append(i)
    return idx


class RandomPareto(Baseline):
    """Uniformly random arm from the dev-measured Pareto frontier."""

    name = "random_pareto"

    def __init__(self, k: int = config.TOPK, seed: int = config.GLOBAL_SEED) -> None:
        self.k = int(k)
        self.seed = int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._frontier: list[Theta] = []

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("RandomPareto.fit needs a non-empty dev set.")
        thetas: list[Theta] = []
        points: list[tuple[float, float]] = []
        for theta in grid_iter(host.param_space()):
            recalls, lats = [], []
            for it in dev:
                res = host.search(it.vec, theta, self.k)
                lats.append(res.latency_ms)
                r = recall_at_k(res.ids, it.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(r)
            mean_recall = float(np.mean(recalls)) if recalls else 0.0
            p50_lat = float(np.percentile(lats, 50)) if lats else float("inf")
            thetas.append(dict(theta))
            points.append((mean_recall, p50_lat))
        front_idx = pareto_front(points)
        self._frontier = [thetas[i] for i in front_idx] if front_idx else thetas
        # Reset the draw stream so choose() is reproducible from a fitted state.
        self._rng = np.random.default_rng(self.seed)

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if not self._frontier:
            raise RuntimeError("RandomPareto.choose called before fit().")
        i = int(self._rng.integers(0, len(self._frontier)))
        return dict(self._frontier[i])

    def frontier(self) -> list[Theta]:
        """The dev-measured Pareto frontier arms."""
        return [dict(t) for t in self._frontier]
