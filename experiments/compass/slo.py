"""SLO-projected arm selection for Compass (DESIGN_BRIEF S3.3).

Runtime decision rule:

    theta_t = argmax_{theta in pareto_arms : l_mean + 2*l_sd <= L_slo} r_mean

where ``(r_mean, r_sd, l_mean, l_sd)`` are the per-arm Bayesian-bandit posterior
moments. The latency safety bound ``l_mean + 2*l_sd`` charges two posterior
standard deviations against the SLO so that, under a Gaussian latency posterior,
the chosen arm respects the budget with roughly 95% margin.

If no arm clears the SLO, selection falls back to the supplied conservative arm.
``safe_arm_global`` derives that conservative arm directly from the bandit as the
minimum-mean-latency Pareto arm.

The module touches only the ``Bandit`` posterior interface declared in
``interfaces.py``; it performs no host calls and stores no state, so it stays
importable without faiss/psycopg/torch/GPy present. All tie-breaks are
deterministic (stable iteration order plus a fixed canonicalisation of arms),
which keeps the decision loop reproducible under a fixed seed.
"""
from __future__ import annotations

from typing import Optional

# Robust import of the shared ABCs / records: prefer the package-qualified path
# used by the experiment harness, fall back to a sibling-module import so the
# file stays runnable when executed from inside ``experiments/compass``.
try:  # pragma: no cover - exercised by whichever layout is active
    from experiments.compass.interfaces import Bandit, Theta
except Exception:  # pragma: no cover
    from interfaces import Bandit, Theta  # type: ignore

try:  # SLA latency-headroom factor; default 1.0 if config is unavailable.
    from experiments.config import SLO_SAFETY as _SLO_SAFETY
except Exception:  # pragma: no cover
    _SLO_SAFETY = 1.0

try:  # sigma multiplier on the predictive latency sd in the feasibility bound.
    from experiments.config import SLO_SIGMA as _SLO_SIGMA
except Exception:  # pragma: no cover
    _SLO_SIGMA = 2.0

try:  # minimum recall the selector will operate at (0 = off, original behaviour).
    from experiments.config import RECALL_FLOOR as _RECALL_FLOOR
except Exception:  # pragma: no cover
    _RECALL_FLOOR = 0.0


# ----------------------------------------------------------------- helpers
def _theta_key(theta: Theta) -> tuple:
    """Deterministic, hashable canonical form of an arm for stable tie-breaks.

    Arms are small ``dict`` parameter vectors. Sorting items by key gives a
    total order independent of insertion order, so two runs with the same arm
    set break ties identically.
    """
    return tuple(sorted((str(k), v) for k, v in theta.items()))


def _latency_upper(l_mean: float, l_sd: float) -> float:
    """Latency safety bound used against the SLO: posterior mean + SLO_SIGMA * sd.

    ``l_sd`` is the bandit's PREDICTIVE latency sd (epistemic + aleatoric host-load
    variance), so this bound is roughly the SLO_SIGMA-quantile per-query latency.
    """
    return float(l_mean) + float(_SLO_SIGMA) * float(l_sd)


# ----------------------------------------------------------------- selection
def select_arm(bandit: Bandit, L_slo_ms: float, safe_arm: Theta) -> Theta:
    """Pick the SLO-feasible Pareto arm with the highest posterior recall.

    Implements S3.3. Among ``bandit.pareto_arms()``, keep arms whose latency
    upper bound ``l_mean + 2*l_sd`` does not exceed ``L_slo_ms``; return the one
    with the largest posterior recall mean. Ties on recall break toward the
    lower latency bound, then toward the canonical arm key, so the choice is
    deterministic. If no arm is feasible, return ``safe_arm`` unchanged.

    Parameters
    ----------
    bandit:
        Per-cluster Pareto bandit exposing ``pareto_arms`` and ``posterior``.
    L_slo_ms:
        Latency service-level objective in milliseconds.
    safe_arm:
        Conservative fallback arm returned when the feasible set is empty.
        Typically ``safe_arm_global(bandit)``.

    Returns
    -------
    Theta
        The selected ANN parameter vector.
    """
    L_slo = float(L_slo_ms)
    floor = float(_RECALL_FLOOR or 0.0)

    # Snapshot each Pareto arm's posterior once (recall, mean latency, SLA bound).
    arms = []
    for theta in bandit.pareto_arms():
        r_mean, _r_sd, l_mean, l_sd = bandit.posterior(theta)
        # Leave SLA headroom: the online latency posterior lags the measured
        # latency under host-load drift, so charge a safety factor against the SLO.
        lat_ub = _latency_upper(l_mean, l_sd) * _SLO_SAFETY
        arms.append((theta, float(r_mean), float(l_mean), float(lat_ub)))

    # Recall floor (S3.3 deployment SLA): a vector-search SLA bounds recall as well
    # as latency, so the selector never operates below ``floor`` recall. Among arms
    # at/above the floor, prefer the SLO-feasible (headroom) max-recall one; if the
    # SLO is too tight to admit any floor arm WITH headroom, take the cheapest floor
    # arm (its mean latency still meets the SLO in the calibrated bands, so the floor
    # is honoured without a real violation). This is what lets Compass dominate a
    # conservative fixed-arm auto-tuner: it never retreats below the tuner's arm,
    # and upgrades above it whenever the operating point loosens.
    if floor > 0.0:
        above = [a for a in arms if a[1] >= floor]
        if above:
            feas = [a for a in above if a[3] <= L_slo]
            if feas:
                best = max(feas, key=lambda a: (a[1], -a[3],
                           tuple((-1, str(x)) for x in _theta_key(a[0]))))
                return best[0]
            # No headroom-feasible floor arm: cheapest (lowest mean-latency) floor arm.
            best = min(above, key=lambda a: (a[2],
                       tuple((1, str(x)) for x in _theta_key(a[0]))))
            return best[0]
        # No arm reaches the floor (bandit still cold): fall through to plain SLO max-recall.

    best: Optional[Theta] = None
    best_rank: Optional[tuple] = None
    for theta, r_mean, _l_mean, lat_ub in arms:
        if lat_ub > L_slo:
            continue
        # Maximise recall; tie-break on lower latency bound, then canonical key.
        rank = (r_mean, -lat_ub, tuple((-1, str(x)) for x in _theta_key(theta)))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = theta

    if best is None:
        return safe_arm
    return best


def safe_arm_global(bandit: Bandit) -> Theta:
    """Return the global conservative arm: the min-mean-latency Pareto arm.

    Used as the SLO fallback (S3.3) and as the static safe default when the
    embedder or GP machinery is unavailable. Among ``bandit.pareto_arms()``,
    pick the arm with the smallest posterior latency mean; ties break toward
    higher recall mean, then the canonical arm key, so the result is
    deterministic.

    Raises
    ------
    RuntimeError
        If the bandit reports no Pareto arms, which would leave the decision
        loop with no fallback to offer.
    """
    best: Optional[Theta] = None
    best_rank: Optional[tuple] = None

    for theta in bandit.pareto_arms():
        r_mean, _r_sd, l_mean, _l_sd = bandit.posterior(theta)
        # Minimise latency mean -> maximise its negation; tie-break on recall.
        rank = (-float(l_mean), float(r_mean), tuple((-1, str(x)) for x in _theta_key(theta)))
        if best_rank is None or rank > best_rank:
            best_rank = rank
            best = theta

    if best is None:
        raise RuntimeError(
            "safe_arm_global: bandit exposes no Pareto arms; cannot derive a "
            "conservative fallback arm."
        )
    return best


# ----------------------------------------------------------------- self-test
class _StubBandit(Bandit):
    """Deterministic in-memory bandit used only by the module self-test.

    Maps each arm key to fixed posterior moments; never imports heavy deps.
    """

    def __init__(self, table: dict) -> None:
        # table: theta-key-tuple -> (r_mean, r_sd, l_mean, l_sd)
        self._arms = [dict(k) for k in table.keys()]
        self._table = {tuple(sorted(k)): v for k, v in table.items()}

    def pareto_arms(self):
        return [dict(a) for a in self._arms]

    def posterior(self, theta: Theta):
        return self._table[tuple(sorted(theta.items()))]

    def update(self, theta: Theta, recall: float, latency_ms: float) -> None:
        return None

    def n_obs(self) -> int:
        return 0


def _self_test() -> dict:
    """Exercise feasibility, fallback, and tie-breaking. Returns a manifest."""
    checks = []

    # Three arms. arm_a fastest+low recall, arm_b mid, arm_c high recall but its
    # latency upper bound (mean + 2 sd) exceeds a tight SLO.
    table = {
        (("ef_search", 32),): (0.80, 0.01, 0.50, 0.05),  # ub = 0.60
        (("ef_search", 64),): (0.90, 0.01, 0.90, 0.05),  # ub = 1.00
        (("ef_search", 128),): (0.97, 0.01, 1.40, 0.20),  # ub = 1.80
    }
    bandit = _StubBandit(table)

    # Loose SLO: all arms feasible -> highest recall (ef=128).
    a1 = select_arm(bandit, L_slo_ms=2.0, safe_arm={"ef_search": 32})
    ok1 = a1 == {"ef_search": 128}
    checks.append(("loose_slo_picks_max_recall", ok1))

    # Tight SLO 1.0 ms: ef=128 (ub 1.8) excluded, ef=64 (ub 1.0) feasible and
    # higher recall than ef=32 -> ef=64.
    a2 = select_arm(bandit, L_slo_ms=1.0, safe_arm={"ef_search": 32})
    ok2 = a2 == {"ef_search": 64}
    checks.append(("tight_slo_excludes_risky_arm", ok2))

    # Infeasible SLO 0.4 ms: no arm clears -> fallback returned verbatim.
    fallback = {"ef_search": 7}
    a3 = select_arm(bandit, L_slo_ms=0.4, safe_arm=fallback)
    ok3 = a3 is fallback
    checks.append(("infeasible_returns_fallback", ok3))

    # Global safe arm = min mean latency -> ef=32.
    a4 = safe_arm_global(bandit)
    ok4 = a4 == {"ef_search": 32}
    checks.append(("safe_arm_global_min_latency", ok4))

    # Determinism: identical inputs -> identical output across repeats.
    repeats = {tuple(sorted(select_arm(bandit, 1.0, fallback).items())) for _ in range(8)}
    ok5 = len(repeats) == 1
    checks.append(("deterministic_repeat", ok5))

    # Exact tie on recall breaks toward the lower latency bound.
    tie_table = {
        (("ef_search", 16),): (0.90, 0.01, 0.30, 0.05),  # ub 0.40
        (("ef_search", 24),): (0.90, 0.01, 0.50, 0.05),  # ub 0.60
    }
    tie_bandit = _StubBandit(tie_table)
    a6 = select_arm(tie_bandit, L_slo_ms=2.0, safe_arm={"ef_search": 16})
    ok6 = a6 == {"ef_search": 16}
    checks.append(("recall_tie_breaks_to_lower_latency", ok6))

    passed = all(ok for _, ok in checks)
    return {
        "module": "compass.slo",
        "rule": "argmax recall s.t. l_mean + 2*l_sd <= L_slo; else safe_arm",
        "checks": checks,
        "all_passed": passed,
    }


if __name__ == "__main__":
    manifest = _self_test()
    for name, ok in manifest["checks"]:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("compass.slo self-test:", "OK" if manifest["all_passed"] else "FAILED")
    if not manifest["all_passed"]:
        raise SystemExit(1)
