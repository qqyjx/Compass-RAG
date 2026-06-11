"""Static workload regime for Compass (DESIGN_BRIEF S5.1).

The static regime is the IID baseline: the cluster mixture is fixed for the
whole stream, so each query is an independent draw from the same per-cluster
mixture. This is the regime where Compass is expected to roughly match the
Cluster-Oracle upper bound, since there is no drift, growth, or class rotation
to adapt to. It anchors every harder regime as the no-shift control.

The mixture may be supplied explicitly (a length-``K`` weight vector); when it
is omitted a seeded Dirichlet draw gives a fixed but non-uniform mixture so the
clusters carry different mass, matching a realistic skewed query distribution.
The draw is deterministic for a fixed seed.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.workloads.base import BaseWorkload, _normalize_mix


class StaticWorkload(BaseWorkload):
    """IID stream with a single fixed cluster mixture.

    Parameters
    ----------
    query_emb, n_queries, K, gold_ids, qids, seed:
        See :class:`~experiments.workloads.base.BaseWorkload`.
    mix:
        Optional fixed length-``K`` mixture weight vector. When ``None`` a
        seeded Dirichlet draw produces a fixed skewed mixture, so the static
        regime is non-degenerate without hand-tuned weights.
    dirichlet_alpha:
        Concentration of the fallback Dirichlet draw. Smaller values give a more
        skewed (heavier-tailed) cluster mass distribution.
    """

    name = "static"

    def __init__(
        self,
        query_emb: np.ndarray,
        n_queries: Optional[int] = None,
        K: int = config.K_DEFAULT,
        gold_ids: Optional[Sequence[Optional[np.ndarray]]] = None,
        qids: Optional[Sequence[str]] = None,
        seed: int = config.GLOBAL_SEED,
        mix: Optional[Sequence[float]] = None,
        dirichlet_alpha: float = 1.5,
    ) -> None:
        super().__init__(query_emb, n_queries=n_queries, K=K,
                         gold_ids=gold_ids, qids=qids, seed=seed)
        k = len(self._members)
        if mix is not None:
            self._mix_vec = _normalize_mix(mix, k)
        else:
            rng = np.random.default_rng(self.seed)
            draw = rng.dirichlet(np.full(k, float(dirichlet_alpha)))
            self._mix_vec = _normalize_mix(draw, k)

    def mix(self, t: int) -> np.ndarray:
        """Fixed mixture for every stream position (IID)."""
        return self._mix_vec

    def manifest(self) -> dict:
        m = super().manifest()
        m["mix"] = [float(x) for x in self._mix_vec]
        return m
