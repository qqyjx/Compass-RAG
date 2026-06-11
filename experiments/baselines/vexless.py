"""Vexless baseline adapter: serverless vector search — not single-machine-tunable.

Upstream method: Vexless, a serverless vector data management system built for
cloud functions. It addresses the cost and elasticity of vector search by
co-designing index sharding across cloud functions, workload-aware function
scheduling, and a communication-efficient layout so that ANN serving scales on
demand without a dedicated cluster, activating only the query-related partitions
to save cost on bursty/sparse workloads. Reference: Su et al., "Vexless: A
Serverless Vector Data Management System Using Cloud Functions", PACMMOD / SIGMOD
2024 (implemented on Azure Functions).
Upstream code: https://github.com/Vexless/Vexless

Why this baseline raises NotImplementedError instead of returning a number
-------------------------------------------------------------------------
Vexless's contribution is a *serving architecture*: where and how the index is
sharded and scheduled across cloud functions, and the dollar-cost / elasticity
benefit that buys on bursty workloads measured against cloud VMs. Its "cost
model" is a cloud-function *billing* model (per-invocation cost, communication
cost, cold-start), not an ANN recall-vs-latency search-parameter tuner. Vexless
does NOT propose a per-query or per-workload algorithm for choosing ANN runtime
knobs (nprobe / ef_search / re-rank depth) to trade recall for latency.

Consequently there is no faithful, single-machine ``choose`` policy to implement:
the headline Vexless results (cost, elasticity, cold-start, cross-function
communication) require the real serverless deployment (Azure Functions, sharded
layout, a bursty workload) and cannot be measured on this single-A800 harness.
A "Vexless cost model picks ANN params" fallback would fabricate behaviour the
paper never claims, and any recall/latency number produced on a non-serverless
host would be indistinguishable from Static-best while being mislabelled as
Vexless — both are forbidden by the no-fabrication rule.

So ``fit`` raises ``NotImplementedError`` with the upstream URL. Re-enable this
baseline only by wiring the real serverless backend through a ``HostAdapter`` that
exposes ``vexless_serverless=True`` and reports measured serverless recall/latency
(and, separately, cost/elasticity), at which point the recall-vs-latency operating
point becomes a genuine measurement rather than a single-machine stand-in.
"""
from __future__ import annotations

from typing import Optional, Sequence

from experiments import config
from experiments.baselines.base import (
    Baseline,
    HostAdapter,
    QueryItem,
    Theta,
)

UPSTREAM_URL = "https://github.com/Vexless/Vexless"
UPSTREAM_CITE = "Vexless, PACMMOD/SIGMOD 2024 (serverless vector data management)"


def _has_upstream() -> bool:
    """True iff an importable Vexless package is present (guarded import)."""
    for mod in ("vexless",):
        try:
            __import__(mod)
            return True
        except Exception:
            continue
    return False


def _host_is_serverless(host: HostAdapter) -> bool:
    """True iff the host advertises a Vexless serverless backend (adapter sets this)."""
    return bool(getattr(host, "vexless_serverless", False))


class Vexless(Baseline):
    """Vexless adapter — serverless serving; no single-machine recall/latency tuner.

    Vexless is a serving-architecture method whose contribution (cost, elasticity)
    lives in a real serverless cloud-function deployment, not in an ANN runtime-knob
    policy. Absent that backend there is no faithful behaviour to run, so ``fit``
    raises ``NotImplementedError``. A real run requires a serverless ``HostAdapter``
    that exposes measured serverless recall/latency and sets ``vexless_serverless``.
    """

    name = "vexless"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        self.seed = int(seed)
        self._theta: Optional[Theta] = None
        self._serverless_host = False

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        """Require a real serverless backend; otherwise refuse to produce a number.

        Vexless's contribution cannot be reproduced on this single-machine harness:
        cost/elasticity need the cloud-function deployment, and the paper proposes
        no ANN runtime-knob tuner to stand in for it. Raising here keeps the run
        honest rather than reporting a Static-best-equivalent row mislabelled as
        Vexless.
        """
        if _host_is_serverless(host):
            # A real serverless host is wired: record its operating point. Building
            # this measurement path is the user's job once the backend exists; we
            # do not invent it here.
            raise NotImplementedError(
                "A Vexless serverless host is advertised (vexless_serverless=True), "
                "but the measured serverless recall/latency path is not yet wired "
                f"here. Implement it against the real backend ({UPSTREAM_URL}) so "
                f"the row reflects genuine serverless measurements. See {UPSTREAM_CITE}."
            )
        raise NotImplementedError(
            "Vexless is a serverless serving-architecture method; its contribution "
            "(cost, elasticity, function scheduling, sharding) requires a real "
            f"cloud-function deployment ({UPSTREAM_URL}) and cannot be measured on "
            "this single-machine harness. The paper proposes no per-query ANN "
            "runtime-knob tuner, so there is no faithful single-machine 'choose' "
            "policy to run; producing a recall/latency number here would either "
            "fabricate behaviour the paper never claims or mislabel a Static-best "
            "row as Vexless. Wire a serverless HostAdapter (set "
            f"host.vexless_serverless=True) reporting measured serverless metrics, "
            f"then re-enable this baseline. See {UPSTREAM_CITE}."
        )

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        if self._theta is None:
            raise RuntimeError(
                "Vexless.choose called before a successful fit(); Vexless requires a "
                "real serverless backend (see fit's NotImplementedError)."
            )
        return dict(self._theta)

    @property
    def serverless_host(self) -> bool:
        """True iff the fitted host was actually a Vexless serverless backend."""
        return self._serverless_host
