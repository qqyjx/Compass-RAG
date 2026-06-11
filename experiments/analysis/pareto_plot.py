"""Render Figure 5 (workload-regime Pareto curves) from ``results/main_results.json``.

Four panels, one per workload regime (static / drift / growth / multiclass),
each plotting the measured recall@10 versus P99 latency operating point of every
method on that regime (DESIGN_BRIEF section 5.3). Compass should sit on the
upper-left frontier (higher recall at equal or lower latency); a static baseline
and the cluster oracle bound it from below and above.

Points come straight from the aggregated main-results entries: each entry's
``(latency_p99_ms.mean, recall_mean.mean)`` is one operating point. When
``results/main_results.json`` is still ``_status: pending`` the module renders a
four-panel PENDING placeholder of the correct double-column footprint. It never
fabricates a Pareto point.

Run as a module::

    python -m experiments.analysis.pareto_plot
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

from experiments import config
from experiments.analysis import (
    DBLCOL_WIDTH_IN,
    load_results,
    is_pending,
    require_matplotlib,
    render_pending,
    save_figure,
)

FIG_NAME = "fig5_regime_pareto"
_TITLE = "Figure 5: Recall-Latency Pareto by Workload Regime"


def _mean(entry: dict, field: str) -> Optional[float]:
    cell = entry.get("metrics", {}).get(field, {})
    v = cell.get("mean") if isinstance(cell, dict) else None
    return float(v) if isinstance(v, (int, float)) else None


def _by_regime(results: dict
               ) -> Dict[str, List[Tuple[str, float, float]]]:
    """Group measured ``(method, latency_p99, recall_mean)`` points per regime."""
    out: Dict[str, List[Tuple[str, float, float]]] = {}
    for key, entry in results.items():
        if str(key).startswith("_") or not isinstance(entry, dict):
            continue
        regime = entry.get("regime", "?")
        lat = _mean(entry, "latency_p99_ms")
        rec = _mean(entry, "recall_mean")
        if lat is None or rec is None:
            continue
        out.setdefault(regime, []).append((entry.get("method", "?"), lat, rec))
    return out


def render(results: dict) -> Tuple[Path, Path]:
    """Render the four-panel regime Pareto figure from a loaded results object."""
    if is_pending(results):
        return render_pending(
            FIG_NAME, _TITLE, DBLCOL_WIDTH_IN, 3.6,
            note="run the regime sweep then sync_results to fill Figure 5",
        )

    grouped = _by_regime(results)
    regimes = config.REGIMES  # fixed panel order, even if some are empty
    plt = require_matplotlib()
    fig, axes = plt.subplots(1, 4, figsize=(DBLCOL_WIDTH_IN, 2.4), sharey=True)
    fig.suptitle(_TITLE, fontsize=9, fontweight="bold")

    for ax, regime in zip(axes.ravel(), regimes):
        pts = grouped.get(regime, [])
        if not pts:
            ax.text(0.5, 0.5, "PENDING\n(no measured\ndata)", ha="center",
                    va="center", fontsize=7, color="#b00020",
                    transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            for method, lat, rec in sorted(pts):
                ax.scatter(lat, rec, s=18)
                ax.annotate(method, (lat, rec), fontsize=5, xytext=(2, 2),
                            textcoords="offset points")
            ax.set_xlabel("P99 latency (ms)", fontsize=6)
            ax.grid(linestyle=":", linewidth=0.5, alpha=0.6)
        ax.set_title(regime, fontsize=7)

    axes.ravel()[0].set_ylabel("recall@10", fontsize=7)
    return save_figure(fig, FIG_NAME)


def main() -> int:
    pdf, png = render(load_results("main_results"))
    print(f"pareto_plot -> {pdf} , {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
