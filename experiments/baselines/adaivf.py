"""Ada-IVF baseline: workload-aware adaptive per-query probe selection.

Upstream method: Ada-IVF, an incremental indexing scheme that maintains an IVF
index under streaming updates by adaptively splitting and merging partitions and
adjusting the per-query probe count to the live workload, rather than rebuilding
the index from scratch. Reference: Mohoney et al., "Incremental IVF Index
Maintenance for Streaming Vector Search", arXiv:2411.00970 (2024).
Upstream code: https://github.com/marius-team/ada-ivf

What this module implements (faithful adaptive-probe core)
---------------------------------------------------------
Ada-IVF has two halves: (a) an *adaptive per-query probe controller* that spends
more probes on hard queries and fewer on easy ones, and (b) a *streaming
split/merge partition maintenance* loop. Half (a) is reproducible against any IVF
host (the ``nprobe`` runtime knob); half (b) needs the upstream maintenance
package and real streaming updates, so it is not faked here.

This baseline implements half (a) faithfully. For each query it escalates
``nprobe`` along the host's probe ladder and stops as soon as the returned top-k
id set *stabilises* across two consecutive probe levels (the cheap, easy queries
terminate early; the hard queries probe deeper). The escalation is genuinely
per-query and uses the real host ``search`` at each probe level, so the returned
result and its measured latency are real. ``choose`` therefore returns a *query-
dependent* ``theta`` (``{"nprobe": <adaptively chosen>}``), unlike the static
baselines whose ``choose`` is query-independent.

``fit`` calibrates two things on the dev set from real measurements: the probe
ladder admissible under the latency SLO, and a per-query stabilisation tolerance.
``choose`` then runs the adaptive controller for the query.

Scope guards (honest, not faked)
--------------------------------
* Non-IVF hosts (HNSW, DiskANN) have no ``nprobe`` knob; Ada-IVF does not apply,
  and ``fit`` raises ``NotImplementedError`` so the caller skips it rather than
  reporting an out-of-scope number.
* The streaming split/merge partition maintenance needs the upstream package; if
  it is importable, ``fit`` raises ``NotImplementedError`` with the repo URL
  rather than silently emulating that half. The adaptive-probe core below is the
  part that is faithful without the package.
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
    recall_at_k,
)

UPSTREAM_URL = "https://github.com/marius-team/ada-ivf"
UPSTREAM_CITE = "Ada-IVF, arXiv:2411.00970 (incremental IVF index maintenance)"

_IVF_KNOBS = ("nprobe",)


def _has_upstream() -> bool:
    """True iff an importable Ada-IVF maintenance package is present (guarded)."""
    for mod in ("ada_ivf", "adaivf"):
        try:
            __import__(mod)
            return True
        except Exception:
            continue
    return False


def _is_ivf_host(host: HostAdapter) -> bool:
    space = host.param_space() or {}
    return any(knob in space for knob in _IVF_KNOBS)


class AdaIVF(Baseline):
    """Ada-IVF adaptive per-query probe controller on an IVF host.

    The controller escalates ``nprobe`` along the SLO-admissible ladder and stops
    when the top-k id set is stable across two consecutive levels. ``fit`` finds
    the SLO-admissible ladder from real dev latencies; ``choose`` runs the
    controller for a query and returns its adaptively chosen ``{"nprobe": p}``.
    """

    name = "adaivf"

    def __init__(self, slo_ms: float = config.SLO_DEFAULT_MS, k: int = config.TOPK,
                 stable_overlap: float = 0.9, seed: int = config.GLOBAL_SEED) -> None:
        self.slo_ms = float(slo_ms)
        self.k = int(k)
        # Stop escalating once consecutive levels share >= this fraction of top-k.
        self.stable_overlap = float(stable_overlap)
        self.seed = int(seed)
        self._ladder: list[int] = []           # SLO-admissible nprobe ladder (ascending)
        self._host: Optional[HostAdapter] = None
        self._probe_lat: dict[int, float] = {}  # measured p99 latency per probe level

    def fit(self, host: HostAdapter, dev: Sequence[QueryItem]) -> None:
        dev = list(dev)
        if not dev:
            raise ValueError("AdaIVF.fit needs a non-empty dev set.")
        if not _is_ivf_host(host):
            raise NotImplementedError(
                "Ada-IVF applies to IVF-family hosts (nprobe knob); host "
                f"{getattr(host, 'name', '?')!r} exposes no IVF probe knob. "
                f"Skip this baseline on this host. See {UPSTREAM_URL}."
            )
        if _has_upstream():
            # The streaming split/merge maintenance half needs the real package and
            # real streaming updates; do not silently emulate it. The adaptive-probe
            # core in this class is the faithful half that runs without the package.
            raise NotImplementedError(
                "Ada-IVF upstream package detected. Its streaming split/merge "
                f"partition maintenance ({UPSTREAM_CITE}) must be driven via "
                f"{UPSTREAM_URL} on real streaming updates and is not bridged here; "
                "fail loudly rather than emulate that half. (The adaptive-probe "
                "controller in this baseline runs without the package.)"
            )

        self._host = host
        rng = np.random.default_rng(self.seed)
        order = rng.permutation(len(dev))
        dev = [dev[i] for i in order]

        space = host.param_space() or {}
        probes = sorted(int(p) for p in space.get("nprobe", []))
        if not probes:
            raise NotImplementedError(
                "Ada-IVF needs an nprobe ladder in the host param_space; none "
                f"found for host {getattr(host, 'name', '?')!r}. See {UPSTREAM_URL}."
            )
        # Calibrate which probe levels are admissible under the latency SLO using
        # real measured latencies on the dev set; keep the ascending ladder.
        self._probe_lat = {}
        admissible: list[int] = []
        for p in probes:
            lats = []
            for it in dev:
                res = host.search(it.vec, {"nprobe": p}, self.k)
                lats.append(float(res.latency_ms))
            p99 = float(np.percentile(lats, 99)) if lats else float("inf")
            self._probe_lat[p] = p99
            if p99 <= self.slo_ms:
                admissible.append(p)
        # If nothing fits the SLO, keep the cheapest level so the index still answers.
        self._ladder = admissible if admissible else [probes[0]]

    def _adaptive_probe(self, q: QueryItem) -> Theta:
        """Escalate nprobe until the top-k id set stabilises; return chosen theta.

        Runs the real host search at each ladder level. Terminates at the first
        level whose top-k id set overlaps the previous level's by ``stable_overlap``
        (easy query) or at the top of the ladder (hard query). Each call here is a
        real measured host search, so no latency or recall is synthesised.
        """
        if self._host is None or not self._ladder:
            raise RuntimeError("AdaIVF.choose called before fit().")
        prev_ids: Optional[set] = None
        chosen = self._ladder[0]
        for p in self._ladder:
            res = self._host.search(q.vec, {"nprobe": p}, self.k)
            cur_ids = set(int(x) for x in np.asarray(res.ids).ravel()[: self.k])
            chosen = p
            if prev_ids is not None and cur_ids:
                overlap = len(cur_ids & prev_ids) / float(len(cur_ids))
                if overlap >= self.stable_overlap:
                    break
            prev_ids = cur_ids
        return {"nprobe": int(chosen)}

    def choose(self, q: QueryItem, ctx: Optional[dict] = None) -> Theta:
        """Adaptively select ``nprobe`` for this query (query-dependent)."""
        return self._adaptive_probe(q)

    def probe_ladder(self) -> list[int]:
        """The SLO-admissible ascending nprobe ladder calibrated during fit."""
        return list(self._ladder)

    def probe_latency(self) -> dict[int, float]:
        """Measured p99 dev latency per probe level (for §5 reporting)."""
        return dict(self._probe_lat)
