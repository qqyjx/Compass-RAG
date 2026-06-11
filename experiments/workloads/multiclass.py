"""Multi-class workload regime for Compass (DESIGN_BRIEF S5.1).

The multi-class regime is the hardest: several semantic classes are active at
once (four by default), each with its own optimal ANN parameters, and on top of
the concurrency the class mixture also drifts. This stresses every Compass
component together: the online clusterer must keep four (or more) clusters tight
and well separated, the per-cluster bandits must each track a different Pareto
frontier concurrently, and SLO-projected selection must switch arms as the
active class mass moves. Tail recall is expected to stay above static-best by
the widest margin here, because a single global parameter cannot serve four
co-active classes at once.

Concretely the regime over-partitions the pool into ``n_active`` mixing classes,
keeps all of them simultaneously present (a uniform floor on every class), and
adds a slow rotating drift so the dominant class cycles through the active set
over the stream. The rotation is deterministic for a fixed seed.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.workloads.base import BaseWorkload, _normalize_mix


class MultiClassWorkload(BaseWorkload):
    """Concurrent multi-class stream with a slow rotating drift.

    Parameters
    ----------
    query_emb, n_queries, gold_ids, qids, seed:
        See :class:`~experiments.workloads.base.BaseWorkload`.
    n_active:
        Number of concurrently active classes (S5.1 fixes this at 4). The pool
        is partitioned into this many mixing clusters; ``K`` is set to match so
        the schedule and the partition agree.
    floor_weight:
        Minimum mixture mass every active class holds at all times, which is what
        keeps the classes *concurrent* rather than sequential. The remaining mass
        is steered by the rotating drift.
    n_rotations:
        How many full passes the dominant-class rotation makes over the stream.
    """

    name = "multiclass"

    def __init__(
        self,
        query_emb: np.ndarray,
        n_queries: Optional[int] = None,
        n_active: int = 4,
        gold_ids: Optional[Sequence[Optional[np.ndarray]]] = None,
        qids: Optional[Sequence[str]] = None,
        seed: int = config.GLOBAL_SEED,
        floor_weight: float = 0.15,
        n_rotations: float = 1.0,
    ) -> None:
        super().__init__(query_emb, n_queries=n_queries, K=int(max(1, n_active)),
                         gold_ids=gold_ids, qids=qids, seed=seed)
        self.n_active = len(self._members)
        self._floor = float(floor_weight)
        self._n_rotations = float(max(1e-6, n_rotations))
        self._n = max(1, self.n_queries)
        # Random phase offsets so the rotation does not start aligned on class 0.
        rng = np.random.default_rng(self.seed + 211)
        self._phase = rng.uniform(0.0, 2.0 * np.pi, size=self.n_active)

    def mix(self, t: int) -> np.ndarray:
        """Concurrent mixture with a rotating dominant class.

        Every active class keeps at least ``floor_weight`` mass (concurrency);
        the above-floor mass is distributed by a phase-shifted cosine that cycles
        the dominant class through the active set ``n_rotations`` times over the
        stream. Renormalised to a simplex by the base sampler.
        """
        k = self.n_active
        if k == 0:
            return np.array([1.0])
        if k == 1:
            return np.array([1.0])
        pos = float(t) / float(self._n)
        angle = 2.0 * np.pi * self._n_rotations * pos
        # Cosine bump per class, shifted by its phase; non-negative after the
        # 0.5*(1+cos) transform, then floored for concurrency.
        bumps = 0.5 * (1.0 + np.cos(angle - self._phase))
        floor_total = self._floor * k
        if floor_total >= 1.0:
            # Degenerate floor: fall back to uniform concurrency.
            return np.full(k, 1.0 / k, dtype=np.float64)
        free = 1.0 - floor_total
        s = float(bumps.sum())
        above = (bumps / s) * free if s > 0 else np.full(k, free / k)
        w = self._floor + above
        return _normalize_mix(w, k)

    def manifest(self) -> dict:
        m = super().manifest()
        m.update({
            "n_active": self.n_active,
            "floor_weight": self._floor,
            "n_rotations": self._n_rotations,
        })
        return m
