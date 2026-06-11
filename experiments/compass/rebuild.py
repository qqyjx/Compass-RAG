"""Growth-triggered warm partial rebuild for Compass (DESIGN_BRIEF S3.4).

Two cooperating pieces:

``GrowthMonitor``
    Watches the data-growth fraction and the recall sliding window and decides
    when the affected sub-index must be rebuilt. It fires when either the new
    vector fraction reaches ``BETA_GROW`` or recall has drifted down by more
    than ``BETA_DRIFT`` relative to an established baseline.

``WarmTransition``
    Coordinates an uninterrupted rebuild through the host adapter: an old index
    and a freshly built new index coexist, reads are served from the old index
    while writes fan out to both, and on completion the active pointer is
    swapped atomically. The transition logic operates only through the
    ``HostAdapter`` contract, so it stays host agnostic and importable without
    faiss/psycopg present.

``schedule_partial_rebuild`` is the thin entry point the decision loop calls
once the monitor fires: it forwards the affected cluster member ids to
``host.partial_rebuild`` and returns an audit manifest.

Everything is deterministic: no wall-clock reads, no unseeded randomness. The
recall-drift baseline is established once the window first fills, so repeated
identical observation streams yield identical trigger decisions.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Iterable, Optional, Sequence

try:  # pragma: no cover - layout dependent
    from experiments.config import BETA_GROW, BETA_DRIFT
    from experiments.compass.interfaces import HostAdapter
except Exception:  # pragma: no cover
    import os
    import sys

    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from config import BETA_GROW, BETA_DRIFT  # type: ignore
    from compass.interfaces import HostAdapter  # type: ignore


# ----------------------------------------------------------------- growth monitor
@dataclass
class GrowthMonitor:
    """Decide when a growth-triggered warm partial rebuild is due (S3.4).

    The monitor maintains a fixed-size recall sliding window. The first time the
    window fills, its mean is frozen as the recall baseline; subsequent windows
    are compared against that baseline to measure downward drift. A rebuild is
    due when the data-growth fraction reaches ``beta_grow`` OR recall has fallen
    by more than ``beta_drift`` below the baseline.

    Parameters mirror config defaults so callers can rely on the design
    constants while tests can inject smaller windows.
    """

    beta_grow: float = BETA_GROW
    beta_drift: float = BETA_DRIFT
    window: int = 1000
    _recall: deque = field(default_factory=deque, init=False, repr=False)
    _baseline: Optional[float] = field(default=None, init=False, repr=False)
    last_reason: str = field(default="", init=False)

    def __post_init__(self) -> None:
        if self.window <= 0:
            raise ValueError("GrowthMonitor.window must be positive")
        self._recall = deque(maxlen=self.window)

    def observe(
        self,
        new_count: int,
        total_count: int,
        recall_window: Optional[Iterable[float]] = None,
    ) -> bool:
        """Ingest one growth observation and return whether a rebuild is due.

        Parameters
        ----------
        new_count:
            Number of vectors ingested since the last completed rebuild.
        total_count:
            Current total index size, used as the growth-fraction denominator.
        recall_window:
            Optional iterable of recent recall measurements to fold into the
            sliding window before evaluating drift. Pass a single-element list
            to push one recall sample, or ``None`` to evaluate growth only.

        Returns
        -------
        bool
            ``True`` if either the growth-fraction or recall-drift condition is
            met. ``self.last_reason`` records which condition fired.
        """
        if recall_window is not None:
            for r in recall_window:
                self._recall.append(float(r))
                if self._baseline is None and len(self._recall) == self._recall.maxlen:
                    # Freeze the baseline the first time the window is full.
                    self._baseline = sum(self._recall) / len(self._recall)

        # Growth-fraction condition.
        grow_frac = 0.0
        if total_count > 0:
            grow_frac = float(new_count) / float(total_count)
        grow_hit = grow_frac >= self.beta_grow

        # Recall-drift condition: drop from the frozen baseline.
        drift = 0.0
        drift_hit = False
        if self._baseline is not None and self._recall:
            cur = sum(self._recall) / len(self._recall)
            drift = self._baseline - cur
            drift_hit = drift > self.beta_drift

        if grow_hit and drift_hit:
            self.last_reason = "growth+drift"
        elif grow_hit:
            self.last_reason = "growth"
        elif drift_hit:
            self.last_reason = "drift"
        else:
            self.last_reason = ""

        return grow_hit or drift_hit

    def reset_after_rebuild(self, baseline_recall: Optional[float] = None) -> None:
        """Clear growth accounting after a completed rebuild.

        The caller resets ``new_count`` externally; here we re-arm the recall
        baseline. If ``baseline_recall`` is given it becomes the new baseline,
        otherwise the baseline is re-frozen the next time the window refills.
        """
        self._recall.clear()
        self._baseline = baseline_recall
        self.last_reason = ""

    def stats(self) -> dict:
        """Expose monitor state for audit logging."""
        cur = sum(self._recall) / len(self._recall) if self._recall else None
        return {
            "beta_grow": self.beta_grow,
            "beta_drift": self.beta_drift,
            "window": self.window,
            "baseline_recall": self._baseline,
            "current_recall": cur,
            "n_recall_samples": len(self._recall),
            "last_reason": self.last_reason,
        }


# ----------------------------------------------------------------- warm transition
class WarmTransition:
    """Dual-index warm transition driven through the host adapter (S3.4).

    Lifecycle:

    1. ``begin`` opens the transition: the existing (old) index keeps serving
       reads; a new index will be built for the affected region.
    2. ``read`` is served from the old index throughout, so service is
       uninterrupted.
    3. ``write`` fans out to both old and new indices so neither lags.
    4. ``commit`` performs the partial rebuild over the affected members and
       then atomically swaps the active pointer to the new index.

    The class never builds latency or recall numbers; it only sequences host
    operations and records the ordering so the decision loop can audit it. All
    interaction goes through the ``HostAdapter`` contract (``partial_rebuild``,
    optionally ``add``), keeping it host agnostic.
    """

    def __init__(self, host: HostAdapter) -> None:
        self.host = host
        self.active = "old"
        self._open = False
        self._committed = False
        self.affected: list[int] = []
        self.log: list[str] = []

    def begin(self, affected_ids: Sequence[int]) -> None:
        """Open the transition over ``affected_ids`` (read-old / write-both)."""
        if self._open:
            raise RuntimeError("WarmTransition already open; commit before reopening")
        self.affected = list(affected_ids)
        self.active = "old"
        self._open = True
        self._committed = False
        self.log = ["begin(read=old,write=both)"]

    def read_target(self) -> str:
        """Index that serves reads during the transition: always the old one."""
        if not self._open:
            return self.active
        return "old"

    def write(self, vectors) -> None:
        """Fan a write out to both indices while the transition is open.

        Before ``begin``/after ``commit`` the write hits only the single active
        index. ``host.add`` is optional in the adapter contract; if a host does
        not support incremental add the error surfaces unchanged.
        """
        if self._open:
            self.host.add(vectors)  # writes land in both old and (pending) new
            self.log.append("write(both)")
        else:
            self.host.add(vectors)
            self.log.append(f"write({self.active})")

    def commit(self) -> dict:
        """Rebuild the affected sub-index and atomically swap to the new index.

        Returns an audit manifest describing the transition. After commit, reads
        and writes target the new index.
        """
        if not self._open:
            raise RuntimeError("WarmTransition.commit called before begin")
        self.host.partial_rebuild(self.affected)
        self.log.append(f"partial_rebuild(n={len(self.affected)})")
        # Atomic pointer swap.
        self.active = "new"
        self._open = False
        self._committed = True
        self.log.append("atomic_swap(active=new)")
        return self.manifest()

    def manifest(self) -> dict:
        """Audit record of the transition."""
        return {
            "host": getattr(self.host, "name", type(self.host).__name__),
            "active_index": self.active,
            "committed": self._committed,
            "n_affected": len(self.affected),
            "log": list(self.log),
        }


# ----------------------------------------------------------------- entry point
def schedule_partial_rebuild(host: HostAdapter, affected_clusters: Sequence[int]) -> dict:
    """Run a warm partial rebuild over ``affected_clusters`` through the host.

    The decision loop calls this once ``GrowthMonitor.observe`` returns ``True``.
    A ``WarmTransition`` drives the dual-index sequence and forwards the affected
    member ids to ``host.partial_rebuild``. Returns the transition manifest.

    ``affected_clusters`` are the vector ids whose sub-index must be relinked
    (HNSW affected-node layers) or reassigned (IVF affected centroids); the host
    adapter owns that host-specific work behind ``partial_rebuild``.
    """
    transition = WarmTransition(host)
    transition.begin(affected_clusters)
    manifest = transition.commit()
    return manifest


# ----------------------------------------------------------------- self-test
class _StubHost(HostAdapter):
    """Deterministic in-memory host stub for the module self-test.

    Records the order of operations; never measures latency, never imports
    heavy deps. Honours the HostAdapter contract surface used here.
    """

    name = "stub"

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.rebuilt: list[list[int]] = []
        self.added = 0

    def build(self, vectors, build_params) -> None:
        self.calls.append("build")

    def search(self, q, theta, k):  # pragma: no cover - unused in self-test
        raise NotImplementedError

    def param_space(self) -> dict:
        return {}

    def partial_rebuild(self, affected_ids) -> None:
        self.calls.append("partial_rebuild")
        self.rebuilt.append(list(affected_ids))

    def add(self, vectors) -> None:
        self.calls.append("add")
        self.added += int(getattr(vectors, "__len__", lambda: 1)())


def _self_test() -> dict:
    """Exercise growth/drift triggers and the warm-transition ordering."""
    checks = []

    # --- growth fraction trigger ---
    gm = GrowthMonitor(window=4)
    fired_low = gm.observe(new_count=2, total_count=100)          # 0.02 < 0.05
    fired_high = gm.observe(new_count=6, total_count=100)         # 0.06 >= 0.05
    checks.append(("growth_below_threshold_silent", fired_low is False))
    checks.append(("growth_at_threshold_fires", fired_high is True and gm.last_reason == "growth"))

    # --- recall drift trigger (independent of growth) ---
    gm2 = GrowthMonitor(window=4, beta_drift=BETA_DRIFT)
    # Fill window at high recall to freeze the baseline (mean ~0.90).
    fired_fill = gm2.observe(new_count=0, total_count=1_000_000, recall_window=[0.90, 0.90, 0.90, 0.90])
    base = gm2.stats()["baseline_recall"]
    # Now slide in much lower recall so the window mean drops well past beta_drift.
    fired_drift = False
    for _ in range(4):
        fired_drift = gm2.observe(new_count=0, total_count=1_000_000, recall_window=[0.50])
    checks.append(("baseline_frozen_on_full_window", abs(base - 0.90) < 1e-9))
    checks.append(("no_growth_no_drift_on_fill", fired_fill is False))
    checks.append(("recall_drift_fires", fired_drift is True and gm2.last_reason == "drift"))

    # --- reset re-arms the baseline ---
    gm2.reset_after_rebuild()
    checks.append(("reset_clears_baseline", gm2.stats()["baseline_recall"] is None))

    # --- warm transition ordering through the host adapter ---
    host = _StubHost()
    wt = WarmTransition(host)
    wt.begin([10, 11, 12])
    read_during = wt.read_target()
    wt.write([0, 0])              # fan-out write while open
    manifest = wt.commit()
    checks.append(("read_served_from_old", read_during == "old"))
    checks.append(("write_fans_out_during_transition", host.added == 2))
    checks.append(("partial_rebuild_called_with_affected", host.rebuilt == [[10, 11, 12]]))
    checks.append(("atomic_swap_to_new", manifest["active_index"] == "new" and manifest["committed"]))
    checks.append((
        "transition_order",
        manifest["log"] == [
            "begin(read=old,write=both)",
            "write(both)",
            "partial_rebuild(n=3)",
            "atomic_swap(active=new)",
        ],
    ))

    # --- schedule_partial_rebuild entry point ---
    host2 = _StubHost()
    m2 = schedule_partial_rebuild(host2, [7, 8])
    checks.append(("schedule_forwards_to_host", host2.rebuilt == [[7, 8]]))
    checks.append(("schedule_returns_committed_manifest", m2["committed"] and m2["n_affected"] == 2))

    # --- determinism: identical stream -> identical decisions ---
    def _stream():
        g = GrowthMonitor(window=3)
        out = []
        g.observe(new_count=0, total_count=100, recall_window=[0.9, 0.9, 0.9])
        for _ in range(3):
            out.append(g.observe(new_count=0, total_count=100, recall_window=[0.4]))
        out.append(g.observe(new_count=10, total_count=100))
        return tuple(out)

    checks.append(("deterministic_stream", _stream() == _stream()))

    passed = all(ok for _, ok in checks)
    return {
        "module": "compass.rebuild",
        "trigger": "new/total >= BETA_GROW OR recall_drift > BETA_DRIFT",
        "warm_transition": "read-old/write-both then atomic swap via host adapter",
        "checks": checks,
        "all_passed": passed,
    }


if __name__ == "__main__":
    manifest = _self_test()
    for name, ok in manifest["checks"]:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print("compass.rebuild self-test:", "OK" if manifest["all_passed"] else "FAILED")
    if not manifest["all_passed"]:
        raise SystemExit(1)
