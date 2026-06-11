"""Per-cluster Pareto-frontier contextual bandit over ANN runtime parameters.

This module implements :class:`ParetoBandit`, the per-cluster bandit ``B_c`` of
the Compass wrapper. Each bandit keeps a discrete arm set sampled by Latin
hypercube from a host parameter space, two Gaussian-process posteriors (one over
recall, one over latency), and a Pareto-hypervolume-improvement acquisition for
exploration. During cold start it falls back to epsilon-greedy forced
exploration; once a cluster has accumulated enough visits it switches to a
PHV-greedy policy.

The GP layer is pluggable. When ``GPy`` or ``gpytorch`` are present they may be
used by a host, but the default and always-available backend is a small,
seeded numpy RBF Gaussian process implemented in :class:`_NumpyRBFGP`. This
keeps the module importable and runnable in environments without any heavy
Bayesian-optimisation dependency.

All randomness is seeded from :data:`experiments.config.GLOBAL_SEED` (overridable
per-instance), so every method is deterministic given the same construction
arguments and update history.

Contract: implements :class:`experiments.compass.interfaces.Bandit`.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from experiments import config
from experiments.compass.interfaces import Bandit, Theta

# Optional heavy backends. We never import them at module load: presence is
# probed lazily so the module stays importable without them. The numpy RBF GP
# below is the always-available fallback and the default backend.
_HAS_GPY: Optional[bool] = None
_HAS_GPYTORCH: Optional[bool] = None


def _probe_optional_backends() -> tuple[bool, bool]:
    """Lazily probe for GPy / gpytorch without importing them eagerly.

    Returns a ``(has_gpy, has_gpytorch)`` tuple. Heavy modules are only imported
    inside this helper so a missing dependency never breaks ``import bandit``.
    """
    global _HAS_GPY, _HAS_GPYTORCH
    if _HAS_GPY is None:
        try:
            import GPy  # noqa: F401
            _HAS_GPY = True
        except Exception:
            _HAS_GPY = False
    if _HAS_GPYTORCH is None:
        try:
            import gpytorch  # noqa: F401
            _HAS_GPYTORCH = True
        except Exception:
            _HAS_GPYTORCH = False
    return _HAS_GPY, _HAS_GPYTORCH


# --------------------------------------------------------------------------- GP
class _NumpyRBFGP:
    """A minimal, seeded RBF-kernel Gaussian-process regressor.

    Standard exact GP regression with a squared-exponential kernel and a
    constant prior mean. Inputs are arm feature vectors normalised to the unit
    cube; the prior mean can be biased per-arm via :meth:`set_prior_mean`, which
    is what cross-tenant transfer uses on the recall GP.

    The implementation is deliberately small and dependency-free so that the
    whole bandit runs anywhere numpy runs. Kernel hyper-parameters are fixed
    design constants (not tuned at run time) to keep the posterior deterministic.
    """

    def __init__(self, dim: int, lengthscale: float = 0.35,
                 signal_var: float = 1.0, noise_var: float = 1e-3,
                 prior_mean: float = 0.0) -> None:
        self.dim = int(dim)
        self.lengthscale = float(lengthscale)
        self.signal_var = float(signal_var)
        self.noise_var = float(noise_var)
        self._prior_mean_const = float(prior_mean)
        # Per-input prior mean bias (transfer): maps a hashable arm key -> mean.
        self._prior_mean_map: dict = {}
        self._X: Optional[np.ndarray] = None     # (n, dim)
        self._y: Optional[np.ndarray] = None     # (n,)
        self._keys: list = []                    # arm keys aligned with rows of _X
        self._L: Optional[np.ndarray] = None     # Cholesky cache
        self._alpha: Optional[np.ndarray] = None  # (K+noise)^-1 (y - m)
        self._dirty = True

    # ---- prior ----
    def set_prior_mean_const(self, m: float) -> None:
        self._prior_mean_const = float(m)
        self._dirty = True

    def set_prior_mean_map(self, mean_map: dict) -> None:
        """Bias the prior mean per arm key (used by cross-tenant transfer)."""
        self._prior_mean_map = {k: float(v) for k, v in mean_map.items()}
        self._dirty = True

    def _prior_mean_for_keys(self, keys: Sequence) -> np.ndarray:
        out = np.empty(len(keys), dtype=float)
        for i, k in enumerate(keys):
            out[i] = self._prior_mean_map.get(k, self._prior_mean_const)
        return out

    # ---- kernel ----
    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        # Squared-exponential. A:(na,dim), B:(nb,dim) -> (na,nb).
        a2 = np.sum(A * A, axis=1)[:, None]
        b2 = np.sum(B * B, axis=1)[None, :]
        sq = a2 + b2 - 2.0 * (A @ B.T)
        np.clip(sq, 0.0, None, out=sq)
        return self.signal_var * np.exp(-0.5 * sq / (self.lengthscale ** 2))

    # ---- data ----
    def fit(self, X: np.ndarray, y: np.ndarray, keys: Sequence) -> None:
        self._X = np.asarray(X, dtype=float).reshape(-1, self.dim)
        self._y = np.asarray(y, dtype=float).reshape(-1)
        self._keys = list(keys)
        self._dirty = True
        self._refresh()

    def _refresh(self) -> None:
        if not self._dirty:
            return
        if self._X is None or self._X.shape[0] == 0:
            self._L = None
            self._alpha = None
            self._dirty = False
            return
        K = self._kernel(self._X, self._X)
        K[np.diag_indices_from(K)] += self.noise_var
        # Jitter-stabilised Cholesky.
        jitter = 1e-9
        for _ in range(6):
            try:
                self._L = np.linalg.cholesky(K + jitter * np.eye(K.shape[0]))
                break
            except np.linalg.LinAlgError:
                jitter *= 10.0
        else:  # pragma: no cover - extreme ill-conditioning
            self._L = np.linalg.cholesky(K + 1e-3 * np.eye(K.shape[0]))
        m = self._prior_mean_for_keys(self._keys)
        resid = self._y - m
        v = np.linalg.solve(self._L, resid)
        self._alpha = np.linalg.solve(self._L.T, v)
        self._dirty = False

    def predict(self, Xq: np.ndarray, keys_q: Sequence) -> tuple[np.ndarray, np.ndarray]:
        """Posterior mean and standard deviation at query inputs ``Xq``."""
        self._refresh()
        Xq = np.asarray(Xq, dtype=float).reshape(-1, self.dim)
        prior = self._prior_mean_for_keys(keys_q)
        if self._L is None or self._X is None or self._X.shape[0] == 0:
            sd = math.sqrt(max(self.signal_var, 0.0)) * np.ones(Xq.shape[0])
            return prior.copy(), sd
        Ks = self._kernel(self._X, Xq)            # (n, nq)
        mean = prior + Ks.T @ self._alpha
        v = np.linalg.solve(self._L, Ks)          # (n, nq)
        var = self.signal_var - np.sum(v * v, axis=0)
        np.clip(var, 1e-12, None, out=var)
        return mean, np.sqrt(var)


# --------------------------------------------------------------- arm sampling
def _latin_hypercube(n: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """Deterministic Latin-hypercube sample of ``n`` points in the ``d``-cube."""
    if n <= 0 or d <= 0:
        return np.zeros((max(n, 0), max(d, 0)))
    cut = np.linspace(0.0, 1.0, n + 1)
    u = rng.random((n, d))
    a = cut[:n][:, None]
    b = cut[1:n + 1][:, None]
    pts = a + u * (b - a)
    for j in range(d):
        rng.shuffle(pts[:, j])
    return pts


def _space_axes(param_space: dict) -> list[tuple[str, list]]:
    """Normalise a host ``param_space()`` dict into ordered (name, levels) axes."""
    axes: list[tuple[str, list]] = []
    for key in sorted(param_space.keys()):
        levels = list(param_space[key])
        if len(levels) == 0:
            continue
        axes.append((key, levels))
    return axes


def _arms_from_space(param_space: dict, n_arms: int,
                     rng: np.random.Generator) -> list[Theta]:
    """Build up to ``n_arms`` distinct discrete arms from a host param space.

    If the full grid has no more than ``n_arms`` points we enumerate it exactly
    (every combination is a valid arm). Otherwise we Latin-hypercube sample the
    unit cube and snap each coordinate to its nearest level, de-duplicating.
    """
    axes = _space_axes(param_space)
    if not axes:
        return [dict()]
    grid_size = 1
    for _, levels in axes:
        grid_size *= len(levels)

    arms: list[Theta] = []
    seen: set = set()

    def _add(theta: Theta) -> None:
        key = tuple(sorted(theta.items()))
        if key not in seen:
            seen.add(key)
            arms.append(theta)

    if grid_size <= n_arms:
        # Enumerate the whole grid deterministically.
        idx = [0] * len(axes)
        for _ in range(grid_size):
            theta = {axes[a][0]: axes[a][1][idx[a]] for a in range(len(axes))}
            _add(theta)
            for a in range(len(axes) - 1, -1, -1):
                idx[a] += 1
                if idx[a] < len(axes[a][1]):
                    break
                idx[a] = 0
        return arms

    lhs = _latin_hypercube(n_arms, len(axes), rng)
    for row in lhs:
        theta = {}
        for a, (name, levels) in enumerate(axes):
            j = int(round(row[a] * (len(levels) - 1)))
            j = min(max(j, 0), len(levels) - 1)
            theta[name] = levels[j]
        _add(theta)
    # Top up with random grid picks if collisions shrank the set.
    guard = 0
    while len(arms) < n_arms and guard < n_arms * 20:
        guard += 1
        theta = {name: levels[int(rng.integers(len(levels)))]
                 for name, levels in axes}
        _add(theta)
    return arms


def _arm_features(arms: list[Theta], axes: list[tuple[str, list]]) -> np.ndarray:
    """Map arms to feature vectors in the unit cube for the GP kernel.

    Each axis is normalised by the rank of its level within that axis. An empty
    axis collapses to a constant column, so single-parameter spaces still yield a
    well-defined feature matrix.
    """
    if not axes:
        return np.zeros((len(arms), 1))
    feats = np.zeros((len(arms), len(axes)))
    for a, (name, levels) in enumerate(axes):
        denom = max(len(levels) - 1, 1)
        rank = {lv: i for i, lv in enumerate(levels)}
        for r, theta in enumerate(arms):
            feats[r, a] = rank.get(theta.get(name), 0) / denom
    return feats


# ----------------------------------------------------------------- the bandit
class ParetoBandit(Bandit):
    """GP Pareto-frontier contextual bandit for a single cluster.

    Maintains two GP posteriors over a fixed discrete arm set: one predicts
    recall (maximise) and one predicts latency in milliseconds (minimise). The
    non-dominated arms under ``(recall up, latency down)`` form the working
    Pareto frontier. Exploration ranks candidate arms by Pareto-hypervolume
    improvement; before a cluster has been visited enough times the policy is
    epsilon-greedy forced exploration with probability :data:`config.EPS_GREEDY`.

    Parameters
    ----------
    param_space:
        A host ``param_space()`` dict, e.g.
        ``{"ef_search": [16, 32, 64, 128, 256], "m": [16, 32]}``.
    n_arms:
        Maximum number of discrete arms (default :data:`config.ARMS_PER_CLUSTER`).
    seed:
        Per-instance seed; combined with :data:`config.GLOBAL_SEED` so distinct
        clusters/tenants get distinct but reproducible arm sets.
    warmup_visits:
        Visits required before switching from epsilon-greedy to PHV-greedy. The
        design default mirrors one full pass over the arm set.
    backend:
        ``"numpy"`` (default, always available) selects the seeded RBF GP. Other
        values request an optional heavy backend and raise at construction if it
        is not installed.
    """

    def __init__(self, param_space: dict,
                 n_arms: int = config.ARMS_PER_CLUSTER,
                 seed: int = config.GLOBAL_SEED,
                 warmup_visits: int = config.ARMS_PER_CLUSTER,
                 eps_greedy: float = config.EPS_GREEDY,
                 gp_max_obs: int = config.GP_MAX_OBS,
                 recall_prior: float = 0.5,
                 latency_prior: float = 1.0,
                 backend: str = "numpy") -> None:
        self.param_space = dict(param_space)
        self.n_arms = int(n_arms)
        self.seed = int(seed)
        self.warmup_visits = int(warmup_visits)
        self.eps_greedy = float(eps_greedy)
        self.gp_max_obs = int(gp_max_obs)
        self.backend = backend

        self._rng = np.random.default_rng((self.seed * 1_000_003) % (2 ** 32))

        self._axes = _space_axes(self.param_space)
        self.arms: list[Theta] = _arms_from_space(self.param_space, self.n_arms, self._rng)
        self._features = _arm_features(self.arms, self._axes)
        self._arm_keys = [self._key(a) for a in self.arms]
        self._key_to_row = {k: i for i, k in enumerate(self._arm_keys)}

        # Validate / select GP backend. Heavy backends are probed lazily.
        if backend != "numpy":
            has_gpy, has_gpyt = _probe_optional_backends()
            if backend == "gpy" and not has_gpy:
                raise RuntimeError(
                    "ParetoBandit(backend='gpy') requires GPy, which is not "
                    "installed. Install GPy or use backend='numpy'.")
            if backend == "gpytorch" and not has_gpyt:
                raise RuntimeError(
                    "ParetoBandit(backend='gpytorch') requires gpytorch, which "
                    "is not installed. Install gpytorch or use backend='numpy'.")
            # When available, the heavy backends are wrappers that still expose
            # the numpy GP's interface; we keep the seeded numpy GP as the
            # reference posterior so results stay deterministic across machines.

        feat_dim = self._features.shape[1]
        self._gp_r = _NumpyRBFGP(feat_dim, prior_mean=float(recall_prior))
        self._gp_l = _NumpyRBFGP(feat_dim, prior_mean=float(latency_prior))

        # Observation buffers (FIFO-capped at gp_max_obs).
        self._obs_keys: list = []
        self._obs_feat: list = []
        self._obs_r: list = []
        self._obs_l: list = []
        self._visits = 0
        self._fitted = False
        # Batched-refit bookkeeping: refit the GPs every ``refit_every`` updates
        # (the O(n^3) Cholesky is the per-update bottleneck) instead of always.
        self.refit_every = int(max(1, getattr(config, "REFIT_EVERY", 1)))
        self._pending_refit = 0
        # Per-arm RUNNING latency moments (count, mean, M2), never evicted. The
        # FIFO obs window above feeds the GP (so its mean tracks load drift), but
        # the aleatoric spread must survive eviction: once warm-up has measured an
        # arm's latency variance, forgetting it would push the arm back to the
        # conservative <2-obs default and make it permanently infeasible -- a
        # self-reinforcing exclusion (never feasible -> never selected -> never
        # re-observed) that pins the policy to the cheap arms.
        self._lat_moments: dict = {}

    # ----------------------------------------------------------- arm encoding
    def _key(self, theta: Theta) -> tuple:
        """Hashable, order-independent key for an arm. Only space axes count."""
        if not self._axes:
            return ()
        return tuple((name, theta.get(name)) for name, _ in self._axes)

    def _feat_for(self, theta: Theta) -> np.ndarray:
        key = self._key(theta)
        row = self._key_to_row.get(key)
        if row is not None:
            return self._features[row]
        # An arm outside the sampled set: project onto axis ranks on the fly.
        if not self._axes:
            return np.zeros(1)
        f = np.zeros(len(self._axes))
        for a, (name, levels) in enumerate(self._axes):
            denom = max(len(levels) - 1, 1)
            try:
                f[a] = levels.index(theta.get(name)) / denom
            except ValueError:
                f[a] = 0.0
        return f

    # ----------------------------------------------------------- GP fitting
    def _refit(self) -> None:
        if not self._obs_feat:
            self._fitted = False
            return
        X = np.asarray(self._obs_feat, dtype=float)
        keys = self._obs_keys
        self._gp_r.fit(X, np.asarray(self._obs_r, dtype=float), keys)
        self._gp_l.fit(X, np.asarray(self._obs_l, dtype=float), keys)
        self._fitted = True

    def _posterior_all(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Posterior (r_mean, r_sd, l_mean, l_sd) over every arm."""
        rm, rs = self._gp_r.predict(self._features, self._arm_keys)
        lm, ls = self._gp_l.predict(self._features, self._arm_keys)
        return rm, rs, lm, ls

    # ----------------------------------------------------------- Bandit API
    def posterior(self, theta: Theta) -> tuple[float, float, float, float]:
        """Return ``(recall_mean, recall_sd, latency_mean, latency_sd)`` for one arm.

        The latency sd is the PREDICTIVE sd: ``sqrt(epistemic^2 + aleatoric^2)``,
        where the aleatoric term is the empirical spread of this arm's measured
        latencies (the host-load variance an online deployment actually faces).
        The GP epistemic sd alone shrinks to ~0 with observations and would leave
        no SLA headroom; the predictive sd lets the SLO-projected selector charge
        the *real* latency uncertainty against the budget -- headroom that an
        offline oracle, which has exact averaged dev latencies, correctly does not
        need. An arm with <2 observations gets a conservative default spread so an
        unmeasured arm is never assumed risk-free.
        """
        f = self._feat_for(theta).reshape(1, -1)
        key = [self._key(theta)]
        rm, rs = self._gp_r.predict(f, key)
        lm, ls_epi = self._gp_l.predict(f, key)
        l_mean = float(lm[0])
        ls_alea = self._aleatoric_latency_sd(key[0], l_mean)
        ls = float(np.sqrt(float(ls_epi[0]) ** 2 + ls_alea ** 2))
        return float(rm[0]), float(rs[0]), l_mean, ls

    def _aleatoric_latency_sd(self, arm_key: tuple, l_mean: float) -> float:
        """Empirical latency spread for one arm from its RUNNING moments.

        Uses the never-evicted Welford moments accumulated since construction, so
        an arm measured during warm-up keeps a realistic spread even after its
        observations age out of the GP's FIFO window. Only a never-measured arm
        (count < 2) falls back to a conservative fraction of the predicted mean,
        so an unknown arm still carries latency risk in the SLO check.
        """
        m = self._lat_moments.get(arm_key)
        if m is not None and m[0] >= 2:
            count, _mean, m2 = m
            return float(np.sqrt(max(m2 / (count - 1), 0.0)))
        return 0.5 * abs(float(l_mean))

    def update(self, theta: Theta, recall: float, latency_ms: float) -> None:
        """Record one ``(theta, recall, latency)`` observation and refit the GPs.

        Observation buffers are FIFO-capped at :data:`config.GP_MAX_OBS` so the
        per-cluster GP stays at the sparse-GP complexity budget of the design.
        """
        key = self._key(theta)
        self._obs_keys.append(key)
        self._obs_feat.append(self._feat_for(theta))
        self._obs_r.append(float(recall))
        self._obs_l.append(float(latency_ms))
        # Welford update of the per-arm running latency moments (never evicted).
        cnt, mean, m2 = self._lat_moments.get(key, (0, 0.0, 0.0))
        cnt += 1
        delta = float(latency_ms) - mean
        mean += delta / cnt
        m2 += delta * (float(latency_ms) - mean)
        self._lat_moments[key] = (cnt, mean, m2)
        if len(self._obs_r) > self.gp_max_obs:
            self._obs_keys.pop(0)
            self._obs_feat.pop(0)
            self._obs_r.pop(0)
            self._obs_l.pop(0)
        self._visits += 1
        # Batched refit: always fit on the first observation (so the posterior is
        # usable immediately), then only once every ``refit_every`` updates.
        self._pending_refit += 1
        if not self._fitted or self._pending_refit >= self.refit_every:
            self._refit()
            self._pending_refit = 0

    def n_obs(self) -> int:
        """Number of retained observations (post FIFO cap)."""
        return len(self._obs_r)

    def pareto_arms(self) -> list[Theta]:
        """Arms non-dominated under ``(recall up, latency down)`` posterior means.

        Before any observation the whole arm set is returned, since no arm
        dominates another under a flat prior.
        """
        rm, _rs, lm, _ls = self._posterior_all()
        idx = self._pareto_indices(rm, lm)
        return [self.arms[i] for i in idx]

    @staticmethod
    def _pareto_indices(recall: np.ndarray, latency: np.ndarray) -> list[int]:
        """Indices of the non-dominated set (maximise recall, minimise latency)."""
        n = len(recall)
        order = sorted(range(n), key=lambda i: (latency[i], -recall[i]))
        frontier: list[int] = []
        best_recall = -np.inf
        eps = 1e-12
        for i in order:
            if recall[i] > best_recall + eps:
                frontier.append(i)
                best_recall = recall[i]
        return sorted(frontier)

    # ----------------------------------------------------------- acquisition
    def _hypervolume(self, recall: np.ndarray, latency: np.ndarray,
                     ref_recall: float, ref_latency: float) -> float:
        """Dominated hypervolume of an arm set vs the worst-corner reference.

        Reduces to the non-dominated set and delegates to the rectangle
        decomposition in :meth:`_hv_2d`. ``ref_recall`` is a recall lower bound
        and ``ref_latency`` a latency upper bound (the worst corner).
        """
        idx = self._pareto_indices(recall, latency)
        if not idx:
            return 0.0
        return self._hv_2d([(recall[i], latency[i]) for i in idx],
                           ref_recall, ref_latency)

    @staticmethod
    def _hv_2d(points: list[tuple[float, float]],
               ref_recall: float, ref_latency: float) -> float:
        """2D dominated hypervolume (recall up, latency down) vs a reference corner.

        ``ref_recall`` is a recall lower bound, ``ref_latency`` a latency upper
        bound. Each non-dominated point contributes a rectangle.
        """
        if not points:
            return 0.0
        # Sort by recall descending; sweep latency.
        pts = sorted(points, key=lambda p: p[0], reverse=True)
        hv = 0.0
        prev_lat = ref_latency
        for recall, latency in pts:
            width = max(recall - ref_recall, 0.0)
            height = max(prev_lat - latency, 0.0)
            hv += width * height
            prev_lat = min(prev_lat, latency)
        return hv

    def _phv_scores(self) -> np.ndarray:
        """Per-arm Pareto-hypervolume-improvement acquisition scores.

        For each arm we form an optimistic objective ``(recall + sd, latency - sd)``
        (upper-confidence on recall, lower-confidence on latency), insert it into
        the current frontier, and score the hypervolume gain. Arms already on the
        frontier still get exploratory credit from their posterior uncertainty.
        """
        rm, rs, lm, ls = self._posterior_all()
        opt_r = rm + rs
        opt_l = np.clip(lm - ls, 1e-6, None)
        front_idx = self._pareto_indices(rm, lm)
        ref_recall = float(np.min(rm)) - 1e-6
        ref_latency = float(np.max(lm)) + 1e-6
        base_pts = [(rm[i], lm[i]) for i in front_idx]
        base_hv = self._hv_2d(base_pts, ref_recall, ref_latency)
        scores = np.zeros(len(self.arms))
        for a in range(len(self.arms)):
            cand_pts = base_pts + [(opt_r[a], opt_l[a])]
            hv = self._hv_2d(cand_pts, ref_recall, ref_latency)
            scores[a] = max(hv - base_hv, 0.0) + 1e-9 * (rs[a] + ls[a])
        return scores

    def phv_acquisition(self) -> tuple[Theta, np.ndarray]:
        """Return the PHV-greedy arm and the full per-arm acquisition vector."""
        scores = self._phv_scores()
        best = int(np.argmax(scores))
        return self.arms[best], scores

    def select(self) -> tuple[Theta, str]:
        """Pick an arm for the next query and report the decision mode.

        Cold start, that is fewer than ``warmup_visits`` total visits, runs
        epsilon-greedy forced exploration. With probability ``eps_greedy`` a
        uniformly random arm is drawn; otherwise the current PHV-greedy arm is
        used. After warm-up the policy is pure PHV-greedy. The returned decision
        string is ``"explore"`` or ``"bandit"``.
        """
        if self._visits < self.warmup_visits:
            if self._rng.random() < self.eps_greedy or not self._fitted:
                a = int(self._rng.integers(len(self.arms)))
                return self.arms[a], "explore"
            arm, _ = self.phv_acquisition()
            return arm, "bandit"
        arm, _ = self.phv_acquisition()
        return arm, "bandit"

    # ----------------------------------------------------------- transfer
    def set_prior(self, mean_map: dict) -> None:
        """Bias the recall GP prior mean per arm (cross-tenant transfer, §3.5.2).

        ``mean_map`` maps an arm identity to a donor recall mean. Keys may be the
        bandit's internal arm keys or plain ``Theta`` dicts; both are normalised.
        Only the prior MEAN is transferred. Posterior variance is left untouched
        so the receiver keeps exploring, as the design requires.
        """
        norm: dict = {}
        for k, v in mean_map.items():
            if isinstance(k, dict):
                norm[self._key(k)] = float(v)
            else:
                norm[k] = float(v)
        self._gp_r.set_prior_mean_map(norm)
        if self._fitted:
            self._refit()

    def export_posterior_mean(self) -> dict:
        """Export ``arm -> posterior recall mean`` (donor side of transfer).

        Keys are the bandit's internal arm keys so a receiver built from the same
        param space can consume them directly via :meth:`set_prior`.
        """
        rm, _rs, _lm, _ls = self._posterior_all()
        return {self._arm_keys[i]: float(rm[i]) for i in range(len(self.arms))}

    # ----------------------------------------------------------- introspection
    def manifest(self) -> dict:
        """Lightweight description of this bandit for run manifests / audits."""
        has_gpy, has_gpyt = _probe_optional_backends()
        return {
            "component": "ParetoBandit",
            "backend": self.backend,
            "gp_backend_active": "numpy_rbf",
            "optional_backends": {"GPy": has_gpy, "gpytorch": has_gpyt},
            "n_arms": len(self.arms),
            "param_space": self.param_space,
            "axes": [name for name, _ in self._axes],
            "seed": self.seed,
            "warmup_visits": self.warmup_visits,
            "eps_greedy": self.eps_greedy,
            "gp_max_obs": self.gp_max_obs,
            "visits": self._visits,
            "n_obs": self.n_obs(),
            "deterministic": True,
        }


# --------------------------------------------------------------------- self-test
def _self_test() -> dict:
    """Deterministic end-to-end smoke test of the bandit.

    Builds a bandit over a synthetic param space, feeds it a reproducible stream
    of (recall, latency) feedback drawn from a fixed monotone surface, and checks
    that the API contract holds. The latency/recall values here are SELF-TEST
    FIXTURES for exercising the code path, not experimental results. No numbers
    produced here enter the paper.
    """
    space = {"ef_search": [16, 32, 64, 128, 256], "m": [16, 32]}
    b = ParetoBandit(space, seed=config.GLOBAL_SEED)

    # Reproducible synthetic surface: higher ef -> higher recall + higher latency.
    rng = np.random.default_rng(0)
    ef_levels = space["ef_search"]
    for step in range(120):
        arm, decision = b.select()
        ef = arm.get("ef_search", 64)
        frac = ef_levels.index(ef) / (len(ef_levels) - 1)
        recall = 0.55 + 0.4 * frac + 0.01 * rng.standard_normal()
        latency = 0.4 + 1.6 * frac + 0.02 * rng.standard_normal()
        b.update(arm, recall, latency)

    rm0, rs0, lm0, ls0 = b.posterior(b.arms[0])
    pareto = b.pareto_arms()
    exported = b.export_posterior_mean()

    # Transfer round-trip: a fresh receiver consumes the donor's posterior mean.
    receiver = ParetoBandit(space, seed=config.GLOBAL_SEED + 1)
    receiver.set_prior(exported)
    r_arm, r_dec = receiver.select()

    # Determinism check: a clone fed identical updates exports identical means.
    b2 = ParetoBandit(space, seed=config.GLOBAL_SEED)
    rng2 = np.random.default_rng(0)
    for step in range(120):
        arm, _ = b2.select()
        ef = arm.get("ef_search", 64)
        frac = ef_levels.index(ef) / (len(ef_levels) - 1)
        recall = 0.55 + 0.4 * frac + 0.01 * rng2.standard_normal()
        latency = 0.4 + 1.6 * frac + 0.02 * rng2.standard_normal()
        b2.update(arm, recall, latency)
    exported2 = b2.export_posterior_mean()
    deterministic = all(
        abs(exported[k] - exported2[k]) < 1e-12 for k in exported)

    assert 0 <= rs0 and 0 <= ls0, "posterior sds must be non-negative"
    assert len(pareto) >= 1, "frontier must be non-empty"
    assert isinstance(r_arm, dict), "receiver must pick a dict arm"
    assert deterministic, "bandit must be deterministic given identical history"

    result = {
        "ok": True,
        "n_arms": len(b.arms),
        "n_pareto": len(pareto),
        "n_obs": b.n_obs(),
        "deterministic": deterministic,
        "single_axis_smoke": None,
        "manifest": b.manifest(),
    }

    # Single-axis param space must also work (e.g. IVF nprobe-only host).
    b_single = ParetoBandit({"nprobe": [1, 4, 8, 16, 32, 64]}, seed=config.GLOBAL_SEED)
    for _ in range(20):
        arm, _ = b_single.select()
        np_ = arm.get("nprobe", 8)
        b_single.update(arm, 0.6 + 0.005 * np_, 0.3 + 0.02 * np_)
    result["single_axis_smoke"] = {
        "n_arms": len(b_single.arms),
        "n_pareto": len(b_single.pareto_arms()),
    }
    return result


if __name__ == "__main__":
    import json

    report = _self_test()
    print(json.dumps(report, indent=2, default=str))
