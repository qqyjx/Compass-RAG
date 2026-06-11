"""Render Figure 4 (sensitivity, 4 panels) from ``results/sensitivity.json``.

The four panels track Compass against its design knobs (DESIGN_BRIEF section
5.7):

  (a) number of clusters K in ``config.K_SWEEP``         -> recall
  (b) inducing points m in ``config.INDUCING_POINTS_SWEEP`` -> recall
  (c) latency SLO in ``config.SLO_SWEEP_MS``             -> recall
  (d) embedding model (BGE / E5 / OpenAI) robustness     -> recall

The sensitivity results object stores, per panel, a list of ``(x, recall_mean,
recall_std)`` points produced by real sweep runs. When the file is still
``_status: pending`` the module renders a four-panel PENDING placeholder of the
correct double-column footprint. It never draws a fabricated sweep curve.

Run as a module::

    python -m experiments.analysis.sensitivity
"""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

from experiments import config
from experiments.analysis import (
    DBLCOL_WIDTH_IN,
    FIGURES_DIR,
    load_results,
    is_pending,
    require_matplotlib,
    render_pending,
    save_figure,
)

FIG_NAME = "fig4_sensitivity"
_TITLE = "Figure 4: Sensitivity (K, inducing points, SLO, embedding model)"

# Panel specification: (results-key, x-axis label, fallback x grid from config).
_PANELS = [
    ("sweep_K", "clusters K", config.K_SWEEP),
    ("sweep_inducing", "inducing points m", config.INDUCING_POINTS_SWEEP),
    ("sweep_slo", "SLO (ms)", config.SLO_SWEEP_MS),
    ("sweep_embed", "embedding model", None),
]


def _panel_points(results: dict, key: str
                  ) -> Optional[List[Tuple[object, float, Optional[float]]]]:
    """Extract a panel's measured ``(x, mean, std)`` points, or None if absent.

    Points may be stored directly under ``results[key]`` as a list, or assembled
    from the keyed entries whose ``manifest.sweep`` matches ``key``. Only finite
    measured means are returned; a panel with no measured point yields ``None``
    so the renderer marks it pending rather than drawing nothing.
    """
    raw = results.get(key)
    pts: List[Tuple[object, float, Optional[float]]] = []
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            x = item.get("x")
            mean = item.get("recall_mean", item.get("mean"))
            std = item.get("recall_std", item.get("std"))
            if isinstance(mean, (int, float)):
                pts.append((x, float(mean),
                            float(std) if isinstance(std, (int, float)) else None))
    if pts:
        pts.sort(key=lambda p: (p[0] is None, p[0]))
        return pts
    return None


def render(results: dict) -> Tuple[Path, Path]:
    """Render the four-panel sensitivity figure from a loaded results object."""
    if is_pending(results):
        return render_pending(
            FIG_NAME, _TITLE, DBLCOL_WIDTH_IN, 3.6,
            note="run the K / m / SLO / embedding sweeps then sync_results",
        )

    plt = require_matplotlib()
    fig, axes = plt.subplots(2, 2, figsize=(DBLCOL_WIDTH_IN, 4.4))
    fig.suptitle(_TITLE, fontsize=9, fontweight="bold")
    labels = "abcd"

    for ax, label, (key, xlabel, _grid) in zip(axes.ravel(), labels, _PANELS):
        pts = _panel_points(results, key)
        if not pts:
            ax.text(0.5, 0.5, "PENDING\n(no measured data)", ha="center",
                    va="center", fontsize=8, color="#b00020",
                    transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
        else:
            xs = [str(p[0]) for p in pts]
            ys = [p[1] for p in pts]
            es = [p[2] if p[2] is not None else 0.0 for p in pts]
            ax.errorbar(range(len(xs)), ys, yerr=es, marker="o", capsize=2,
                        linewidth=1.0, markersize=3)
            ax.set_xticks(range(len(xs)))
            ax.set_xticklabels(xs, fontsize=6)
            ax.set_ylabel("recall@10", fontsize=7)
            ax.grid(linestyle=":", linewidth=0.5, alpha=0.6)
        ax.set_xlabel(f"({label}) {xlabel}", fontsize=7)

    return save_figure(fig, FIG_NAME)


def main() -> int:
    pdf, png = render(load_results("sensitivity"))
    print(f"sensitivity -> {pdf} , {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
