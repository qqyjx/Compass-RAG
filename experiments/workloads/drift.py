"""Temporal-shift workload regime for Compass (DESIGN_BRIEF S5.1).

The drift regime models a query distribution whose semantic focus migrates over
time. Each mixing cluster gets a sigmoid ramp: its mixture weight rises (or
falls) smoothly through a per-cluster midpoint, so early in the stream the mass
sits on one set of clusters and late in the stream it has migrated to another.
This is the regime where Compass must re-find the per-cluster Pareto frontier
after the mix moves, recovering within ``O(sqrt(T))`` queries.

The ramps are deterministic functions of the normalised stream position, so the
whole schedule is reproducible for a fixed seed. Half the clusters ramp up and
half ramp down (rounded), giving a genuine redistribution of mass rather than a
uniform fade. Ramp midpoints and slopes are drawn once from the seeded RNG.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.workloads.base import BaseWorkload, _normalize_mix, _sigmoid


class DriftWorkload(BaseWorkload):
    """Temporal-shift stream: cluster mixture follows per-cluster sigmoid ramps.

    Parameters
    ----------
    query_emb, n_queries, K, gold_ids, qids, seed:
        See :class:`~experiments.workloads.base.BaseWorkload`.
    ramp_width:
        Fraction of the stream over which a ramp completes its transition
        (steepness of the sigmoid in normalised-position units). Smaller values
        give sharper, more abrupt shifts.
    base_weight:
        Floor mass every cluster keeps even at the low end of its ramp, so no
        cluster is ever fully starved (keeps the stream from collapsing onto a
        single cluster). The ramp modulates the mass above this floor.
    """

    name = "drift"

    def __init__(
        self,
        query_emb: np.ndarray,
        n_queries: Optional[int] = None,
        K: int = config.K_DEFAULT,
        gold_ids: Optional[Sequence[Optional[np.ndarray]]] = None,
        qids: Optional[Sequence[str]] = None,
        seed: int = config.GLOBAL_SEED,
        ramp_width: float = 0.20,
        base_weight: float = 0.05,
    ) -> None:
        super().__init__(query_emb, n_queries=n_queries, K=K,
                         gold_ids=gold_ids, qids=qids, seed=seed)
        k = len(self._members)
        rng = np.random.default_rng(self.seed + 101)

        # Per-cluster ramp direction: half rise, half fall (rounded). Direction
        # is shuffled so the rising / falling clusters are not a fixed prefix.
        directions = np.array([1.0 if i < (k + 1) // 2 else -1.0 for i in range(k)])
        rng.shuffle(directions)
        self._dir = directions

        # Midpoints spread across the stream so shifts are staggered, not all at
        # once; slopes are set by ``ramp_width`` (1/width in position units).
        self._mid = rng.uniform(0.25, 0.75, size=k)
        self._slope = 1.0 / max(float(ramp_width), 1e-3)
        self._base = float(base_weight)
        self._n = max(1, self.n_queries)

    def mix(self, t: int) -> np.ndarray:
        """Mixture weights at stream position ``t`` from the per-cluster ramps.

        For a rising cluster the weight is ``base + (1-base)*sigmoid(...)``; for a
        falling cluster it is ``base + (1-base)*(1 - sigmoid(...))``. The result
        is renormalised to a simplex by the base sampler.
        """
        k = len(self._members)
        if k == 0:
            return np.array([1.0])
        pos = float(t) / float(self._n)
        w = np.empty(k, dtype=np.float64)
        for c in range(k):
            s = _sigmoid(self._slope * (pos - self._mid[c]))
            ramp = s if self._dir[c] > 0 else (1.0 - s)
            w[c] = self._base + (1.0 - self._base) * ramp
        return _normalize_mix(w, k)

    def manifest(self) -> dict:
        m = super().manifest()
        m.update({
            "ramp_directions": [int(d) for d in self._dir],
            "ramp_midpoints": [float(x) for x in self._mid],
            "ramp_slope": float(self._slope),
            "base_weight": float(self._base),
        })
        return m
