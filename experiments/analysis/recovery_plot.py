"""Render Figure 3 (adaptation: recovery + transfer) from results files.

Two panels (DESIGN_BRIEF section 5.5):

  left  embedding-upgrade recovery: recall@10 versus post-upgrade query index,
        Compass re-reaching its Pareto level while a static baseline stays
        degraded. Source: ``results/recovery.json``.
  right cross-tenant transfer: scatter of no-transfer versus with-transfer
        convergence-query counts across donor-receiver tenant pairs, with the
        ``y = x`` and ``y = x/2`` reference lines. Source:
        ``results/transfer_ablation.json``.

Each panel falls back to a PENDING placeholder independently when its own
results file is still ``_status: pending``. No recovery curve or transfer point
is ever fabricated.

Run as a module::

    python -m experiments.analysis.recovery_plot
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from experiments.analysis import (
    DBLCOL_WIDTH_IN,
    load_results,
    is_pending,
    require_matplotlib,
    render_pending,
    save_figure,
)

FIG_NAME = "fig3_adaptation"
_TITLE = "Figure 3: Adaptation (embedding-upgrade recovery + cross-tenant transfer)"


def _recovery_series(results: dict):
    """Extract per-method ``(query_index, recall)`` recovery curves.

    Expected layout: ``results["curves"]`` maps a method label to a list of
    ``{"q": int, "recall": float}`` points, the recall trajectory after an
    embedding upgrade. Returns a dict label -> (xs, ys) for measured points only,
    or ``None`` if no curve is present.
    """
    curves = results.get("curves")
    if not isinstance(curves, dict) or not curves:
        return None
    out = {}
    for label, pts in curves.items():
        if not isinstance(pts, list):
            continue
        xs, ys = [], []
        for p in pts:
            if not isinstance(p, dict):
                continue
            q = p.get("q", p.get("query_index"))
            r = p.get("recall")
            if isinstance(q, (int, float)) and isinstance(r, (int, float)):
                xs.append(q)
                ys.append(r)
        if xs:
            order = sorted(range(len(xs)), key=lambda i: xs[i])
            out[label] = ([xs[i] for i in order], [ys[i] for i in order])
    return out or None


def _transfer_points(results: dict
                     ) -> Optional[List[Tuple[float, float]]]:
    """Extract ``(no_transfer_conv, with_transfer_conv)`` convergence pairs.

    Expected layout: ``results["pairs"]`` is a list of
    ``{"no_transfer": x, "with_transfer": y}`` records over donor-receiver tenant
    pairs. Returns measured pairs only, or ``None`` when none are present.
    """
    pairs = results.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        return None
    out = []
    for rec in pairs:
        if not isinstance(rec, dict):
            continue
        x = rec.get("no_transfer")
        y = rec.get("with_transfer")
        if isinstance(x, (int, float)) and isinstance(y, (int, float)):
            out.append((float(x), float(y)))
    return out or None


def render(recovery: dict, transfer: dict) -> Tuple[Path, Path]:
    """Render the two-panel adaptation figure from both results objects."""
    recovery_pending = is_pending(recovery)
    transfer_pending = is_pending(transfer)

    if recovery_pending and transfer_pending:
        return render_pending(
            FIG_NAME, _TITLE, DBLCOL_WIDTH_IN, 3.0,
            note="run recovery + transfer experiments then sync_results",
        )

    plt = require_matplotlib()
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(DBLCOL_WIDTH_IN, 3.0))
    fig.suptitle(_TITLE, fontsize=9, fontweight="bold")

    # Left panel: recovery curves.
    series = None if recovery_pending else _recovery_series(recovery)
    if not series:
        axL.text(0.5, 0.5, "PENDING\n(no measured data)", ha="center",
                 va="center", fontsize=9, color="#b00020",
                 transform=axL.transAxes)
        axL.set_xticks([])
        axL.set_yticks([])
    else:
        for label, (xs, ys) in series.items():
            axL.plot(xs, ys, marker="o", markersize=2, linewidth=1.0, label=label)
        axL.set_xlabel("post-upgrade query index", fontsize=7)
        axL.set_ylabel("recall@10", fontsize=7)
        axL.legend(fontsize=6)
        axL.grid(linestyle=":", linewidth=0.5, alpha=0.6)
    axL.set_title("(left) embedding-upgrade recovery", fontsize=8)

    # Right panel: transfer scatter.
    pts = None if transfer_pending else _transfer_points(transfer)
    if not pts:
        axR.text(0.5, 0.5, "PENDING\n(no measured data)", ha="center",
                 va="center", fontsize=9, color="#b00020",
                 transform=axR.transAxes)
        axR.set_xticks([])
        axR.set_yticks([])
    else:
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        axR.scatter(xs, ys, s=12, alpha=0.7)
        hi = max(max(xs), max(ys)) if xs else 1.0
        axR.plot([0, hi], [0, hi], linestyle="--", linewidth=0.8, color="0.5",
                 label="y = x")
        axR.plot([0, hi], [0, hi / 2.0], linestyle=":", linewidth=0.8,
                 color="0.3", label="y = x/2")
        axR.set_xlabel("no-transfer convergence (queries)", fontsize=7)
        axR.set_ylabel("with-transfer convergence (queries)", fontsize=7)
        axR.legend(fontsize=6)
        axR.grid(linestyle=":", linewidth=0.5, alpha=0.6)
    axR.set_title("(right) cross-tenant transfer", fontsize=8)

    return save_figure(fig, FIG_NAME)


def main() -> int:
    pdf, png = render(load_results("recovery"), load_results("transfer_ablation"))
    print(f"recovery_plot -> {pdf} , {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
