"""OtterTune-style global GP knob-tuner baseline (no per-query context).

A DBMS-knob-tuning analogue: model the index runtime knobs with one global
Gaussian-process surrogate and pick the single setting that maximises an
SLO-penalised recall objective. Unlike Compass there is no clustering and no
context, the same global ``theta`` is returned for every query, so this baseline
isolates the value of *per-cluster context* in the bandit formulation: it is the
same surrogate-optimisation machinery applied globally.

The GP is a self-contained numpy RBF surrogate so the baseline runs with numpy
alone. ``fit`` measures real recall and latency on the dev set for a Latin-style
seed sample of the grid, fits the GP on those real measurements, takes a few
posterior-mean-greedy refinement steps over the remaining grid, evaluates the
candidates for real, and freezes the best global setting. No latency or recall
is synthesised; the GP only interpolates between real measurements to decide
which next grid point to evaluate.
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


def _encode(theta: Theta, keys: Sequence[str]) -> np.ndarray:
    """Encode a Theta as a numeric vector in a fixed key order (missing -> 0)."""
    return np.array([float(theta.get(k, 0.0)) for k in keys], dtype=np.float64)


class _RBFGP:
    """Minimal RBF-kernel GP regressor (numpy only) for scalar surrogate fitting.

    Standard zero-mean GP regression with an isotropic RBF kernel and a fixed
    observation-noise jitter. Lengthscale is set from the median pairwise
    distance of the training inputs, a robust default that needs no tuning.
    """

    def __init__(self, noise: float = 1e-3) -> None:
        self.noise = float(noise)
        self._X: Optional[np.ndarray] = None
        self._alpha: Optional[np.ndarray] = None
        self._ell = 1.0
        self._mean = 0.0

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        d2 = (
            np.sum(A * A, axis=1)[:, None]
            + np.sum(B * B, axis=1)[None, :]
            - 2.0 * A @ B.T
        )
        d2 = np.maximum(d2, 0.0)
        return np.exp(-0.5 * d2 / (self._ell ** 2))

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        X = np.atleast_2d(np.asarray(X, dtype=np.float64))
        y = np.asarray(y, dtype=np.float64).ravel()
        # Standardise inputs so the RBF lengthscale is scale-free per knob.
        self._x_mean = X.mean(axis=0)
        self._x_std = X.std(axis=0)
        self._x_std[self._x_std == 0] = 1.0
        Xs = (X - self._x_mean) / self._x_std
        # Median-heuristic lengthscale.
        if len(Xs) > 1:
            diffs = Xs[:, None, :] - Xs[None, :, :]
            dists = np.sqrt(np.maximum(np.sum(diffs ** 2, axis=-1), 0.0))
            med = np.median(dists[dists > 0]) if np.any(dists > 0) else 1.0
            self._ell = float(med) if med > 0 else 1.0
        else:
            self._ell = 1.0
        self._X = Xs
        self._mean = float(np.mean(y))
        Kmat = self._kernel(Xs, Xs) + self.noise * np.eye(len(Xs))
        self._alpha = np.linalg.solve(Kmat, y - self._mean)

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._X is None or self._alpha is None:
            raise RuntimeError("_RBFGP.predict before fit.")
        Xs = (np.atleast_2d(np.asarray(X, dtype=np.float64)) - self._x_mean) / self._x_std
        Kstar = self._kernel(Xs, self._X)
        return self._mean + Kstar @ self._alpha


class OtterTuneGP(Baseline):
    """Single global GP surrogate over index knobs; no per-query context.

    Objective per setting: ``mean_recall - lambda * max(0, p99_latency - slo)``,
    a soft-constrained recall maximiser. ``fit`` evaluates a seed sample of the
    grid, fits the GP, greedily evaluates the GP-predicted-best unevaluated grid
    points for a few rounds, and keeps the real best. ``choose`` returns that one
    global setting for every query.
    """

    name = "ottertune_gp"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 n_seed: int = 8, n_rounds: int = 8, lam: float = 5.0,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.n_seed = int(n_seed)
        self.n_rounds = int(n_rounds)
        self.lam = float(lam)
        self.seed = int(seed)
        self._theta: Optional[Theta] = None
        self._evaluated: dict[tuple, float] = {}

    def _objective(self, host: HostAdapter, theta: Theta,
                   dev: Sequence[QueryItem]) -> float:
        """SLO-penalised mean recall@10 measured on the real host."""
        recalls, lats = [], []
        for it in dev:
            res = host.search(it.vec, theta, self.k)
            lats.append(res.latency_ms)
            r = recall_at_k(res.ids, it.gold_ids, self.k)
            if not np.isnan(r):
                recalls.append(r)
        mean_recall = float(np.mean(recalls)) if recalls else 0.0
        p99_lat = float(np.percentile(lats, 99)) if lats else float("inf")
        penalty = self.lam * max(0.0, p99_lat - self.slo_ms)
        return mean_recall - penalty

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("OtterTuneGP.fit needs a non-empty dev set.")
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]

        space = host.param_space()
        keys = list(space.keys())
        grid = list(grid_iter(space))
        if not grid:
            self._theta = {}
            return
        if len(grid) == 1 or not keys:
            self._theta = dict(grid[0])
            return

        X_all = np.stack([_encode(t, keys) for t in grid])
        self._evaluated = {}

        # Seed sample: evenly spaced indices over the grid for reproducible coverage.
        n_seed = min(self.n_seed, len(grid))
        seed_idx = np.unique(np.linspace(0, len(grid) - 1, n_seed).astype(int))
        for i in seed_idx:
            self._evaluated[tuple(X_all[i])] = self._objective(host, grid[i], dev)

        # GP-guided refinement: fit on real measurements, evaluate predicted best.
        for _ in range(self.n_rounds):
            X_obs = np.stack([np.array(k) for k in self._evaluated.keys()])
            y_obs = np.array(list(self._evaluated.values()))
            gp = _RBFGP()
            gp.fit(X_obs, y_obs)
            mu = gp.predict(X_all)
            cand_order = np.argsort(-mu)
            nxt = None
            for i in cand_order:
                key = tuple(X_all[i])
                if key not in self._evaluated:
                    nxt = i
                    break
            if nxt is None:
                break
            self._evaluated[tuple(X_all[nxt])] = self._objective(host, grid[nxt], dev)

        best_key = max(self._evaluated, key=self._evaluated.get)
        best_idx = int(np.argmin(np.linalg.norm(X_all - np.array(best_key), axis=1)))
        self._theta = dict(grid[best_idx])

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if self._theta is None:
            raise RuntimeError("OtterTuneGP.choose called before fit().")
        return dict(self._theta)
