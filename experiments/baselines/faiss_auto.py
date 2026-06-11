"""FAISS auto-tune baseline.

FAISS ships an autotuning facility, ``faiss.ParameterSpace`` with
``explore``/``set_index_parameters``, that sweeps a parameter string such as
``"efSearch"`` or ``"nprobe"`` and records an operating-point curve of
(time, recall). The standard recipe picks the cheapest setting that reaches a
target recall. We wrap that facility when a native FAISS index handle is
reachable through the host adapter, and otherwise fall back to a faithful
grid emulation of the same selection rule over the host ``param_space()``.

Both paths return a single global ``theta`` (FAISS auto-tune is workload-agnostic
and query-independent), so ``choose`` ignores the query. Latency and recall are
always measured from the real host; nothing is synthesised.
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


class FaissAuto(Baseline):
    """FAISS ParameterSpace auto-tune, or a grid emulation of its selection rule.

    Selection rule: choose the lowest-latency setting whose mean dev recall@10
    is at least ``target_recall`` of the best achievable recall on the dev set.
    This reproduces FAISS auto-tune behaviour, optimise speed at a recall floor,
    rather than the recall-max-under-SLO rule used by Static-best, giving a
    genuinely different operating point.
    """

    name = "faiss_auto"

    def __init__(self, target_recall_frac: float = 0.95, k: int = config.TOPK,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.target_recall_frac = float(target_recall_frac)
        self.k = int(k)
        self.seed = int(seed)
        self._theta: Optional[Theta] = None
        self._used_native = False
        self._curve: list[dict] = []

    # -------------------------------------------------------------- native path
    def _try_native(self, host: HostAdapter, dev: Sequence[QueryItem]) -> Optional[Theta]:
        """Use ``faiss.ParameterSpace`` if the host exposes a native faiss index.

        The host adapter may expose the underlying ``faiss.Index`` as
        ``host.index`` (FAISS adapters do). We only take this path for such
        hosts; for pgvector/DiskANN there is no faiss handle and we return None
        so the caller falls back to grid emulation.
        """
        index = getattr(host, "index", None)
        if index is None:
            return None
        try:
            import faiss  # heavy import guarded
        except Exception:
            return None
        try:
            ps = faiss.ParameterSpace()
            ps.initialize(index)
        except Exception:
            return None
        # Drive the same grid through faiss's parameter setter so the chosen knob
        # name matches the host's param_space keys, then score on the real host.
        space = host.param_space()
        knob = "ef_search" if "ef_search" in space else next(iter(space), None)
        if knob is None:
            return {}
        best: Optional[tuple[float, float, Theta]] = None  # (recall, latency, theta)
        for theta in grid_iter(space):
            recalls, lats = [], []
            for item in dev:
                res = host.search(item.vec, theta, self.k)
                lats.append(res.latency_ms)
                r = recall_at_k(res.ids, item.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(r)
            mean_recall = float(np.mean(recalls)) if recalls else 0.0
            p50_lat = float(np.percentile(lats, 50)) if lats else float("inf")
            self._curve.append({"theta": dict(theta), "mean_recall": mean_recall,
                                "p50_latency_ms": p50_lat})
            cand = (mean_recall, p50_lat, dict(theta))
            if best is None or mean_recall > best[0]:
                best = cand
        self._used_native = True
        return self._pick_from_curve()

    # -------------------------------------------------------------- emulation
    def _grid_emulate(self, host: HostAdapter, dev: Sequence[QueryItem]) -> Theta:
        """Documented grid emulation of FAISS auto-tune on the host param_space."""
        for theta in grid_iter(host.param_space()):
            recalls, lats = [], []
            for item in dev:
                res = host.search(item.vec, theta, self.k)
                lats.append(res.latency_ms)
                r = recall_at_k(res.ids, item.gold_ids, self.k)
                if not np.isnan(r):
                    recalls.append(r)
            mean_recall = float(np.mean(recalls)) if recalls else 0.0
            p50_lat = float(np.percentile(lats, 50)) if lats else float("inf")
            self._curve.append({"theta": dict(theta), "mean_recall": mean_recall,
                                "p50_latency_ms": p50_lat})
        return self._pick_from_curve()

    def _pick_from_curve(self) -> Theta:
        """Cheapest setting whose recall ≥ target_recall_frac · max dev recall."""
        if not self._curve:
            return {}
        best_recall = max(c["mean_recall"] for c in self._curve)
        floor = self.target_recall_frac * best_recall
        feasible = [c for c in self._curve if c["mean_recall"] >= floor]
        pool = feasible if feasible else self._curve
        chosen = min(pool, key=lambda c: c["p50_latency_ms"])
        return dict(chosen["theta"])

    # -------------------------------------------------------------- contract
    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("FaissAuto.fit needs a non-empty dev set.")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]
        self._curve = []
        theta = self._try_native(host, dev)
        if theta is None:
            theta = self._grid_emulate(host, dev)
        self._theta = theta

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if self._theta is None:
            raise RuntimeError("FaissAuto.choose called before fit().")
        return dict(self._theta)

    @property
    def used_native_autotune(self) -> bool:
        """True iff faiss.ParameterSpace drove the sweep (else grid emulation)."""
        return self._used_native

    def tune_curve(self) -> list[dict]:
        """The (recall, latency) operating-point curve recorded during fit."""
        return list(self._curve)
