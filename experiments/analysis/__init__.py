"""Analysis: render the paper's tables and figures from ``results/*.json``.

Each module in this package reads one measured results file and renders the
corresponding paper artefact into ``paper/figures/`` (a ``.pdf`` plus a ``.png``
companion). The modules NEVER fabricate a curve or a number: when a results file
is still ``_status: pending`` (no measured run has filled it yet), the module
renders a correctly-sized figure that says ``PENDING (no measured data)`` so the
paper layout is right while making the missing data unmistakable.

  * :mod:`experiments.analysis.main_table`     Table 1 main results
  * :mod:`experiments.analysis.ablation`        Table 2 ablation
  * :mod:`experiments.analysis.sensitivity`     Figure 4 sensitivity (4 panels)
  * :mod:`experiments.analysis.recovery_plot`   Figure 3 left, recovery
  * :mod:`experiments.analysis.pareto_plot`     Figure 5 regime Pareto curves

Shared utilities live here: a guarded matplotlib loader, a results-file reader,
a uniform pending-placeholder renderer, and figure-size constants matching the
two-column IEEE layout. matplotlib is the only optional dependency and is
imported lazily so importing this package never requires it.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Tuple

from experiments import config

__all__ = [
    "RESULTS_DIR",
    "FIGURES_DIR",
    "load_results",
    "is_pending",
    "require_matplotlib",
    "new_figure",
    "render_pending",
    "save_figure",
    "COL_WIDTH_IN",
    "DBLCOL_WIDTH_IN",
]

# Two-column IEEE conference geometry (inches). Single-column text width is about
# 3.5 in; the full double-column span is about 7.16 in. Heights are chosen per
# artefact and passed explicitly.
COL_WIDTH_IN = 3.5
DBLCOL_WIDTH_IN = 7.16

RESULTS_DIR = config.REPO_ROOT / "results"
FIGURES_DIR = config.REPO_ROOT / "paper" / "figures"


def load_results(name: str) -> dict:
    """Load ``results/<name>.json``. Returns a pending stub if the file is absent.

    ``name`` is one of the eight result-table names. A missing file is treated as
    pending rather than an error, so a figure can still render its placeholder on
    a fresh checkout before any run exists.
    """
    path = RESULTS_DIR / f"{name}.json"
    if not path.exists():
        return {"_status": "pending", "_table": name, "_missing_file": True}
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception as exc:
        return {"_status": "pending", "_table": name, "_load_error": repr(exc)}


def is_pending(results: dict) -> bool:
    """True when a results object holds no measured data yet.

    A results object is pending if its ``_status`` is not ``"measured"`` or it
    carries no non-underscore (data) keys. This is the guard every analysis
    module uses to decide between a real render and the placeholder.
    """
    if not isinstance(results, dict):
        return True
    if results.get("_status") != "measured":
        return True
    data_keys = [k for k in results.keys() if not str(k).startswith("_")]
    return len(data_keys) == 0


def require_matplotlib():
    """Import matplotlib with the non-interactive Agg backend (guarded).

    Returns the ``matplotlib.pyplot`` module. Raises a clear error if matplotlib
    is not installed, naming the package to install. The Agg backend is forced so
    rendering works headless on the experiment host.
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "the analysis figures need matplotlib. Install `matplotlib>=3.7` on "
            "the machine that renders the paper figures. Original error: "
            f"{exc!r}"
        ) from exc
    return plt


def new_figure(width_in: float, height_in: float):
    """Create a blank figure + axes of an exact size (for layout fidelity)."""
    plt = require_matplotlib()
    fig, ax = plt.subplots(figsize=(width_in, height_in))
    return plt, fig, ax


def render_pending(name: str, title: str, width_in: float, height_in: float,
                   note: str = "") -> Tuple[Path, Path]:
    """Render a correctly-sized PENDING placeholder figure for ``name``.

    The placeholder states plainly that there is no measured data, so it can
    never be mistaken for a result. It occupies the same footprint as the real
    artefact so the paper layout is stable. Returns the written ``(pdf, png)``
    paths.
    """
    plt, fig, ax = new_figure(width_in, height_in)
    ax.set_axis_off()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.add_patch(plt.Rectangle((0.02, 0.02), 0.96, 0.96, fill=False,
                               linestyle="--", linewidth=1.0, edgecolor="0.4"))
    ax.text(0.5, 0.62, title, ha="center", va="center", fontsize=10,
            fontweight="bold")
    ax.text(0.5, 0.45, "PENDING (no measured data)", ha="center", va="center",
            fontsize=11, color="#b00020")
    sub = note or f"results/{name}.json is _status: pending"
    ax.text(0.5, 0.30, sub, ha="center", va="center", fontsize=7, color="0.4")
    ax.text(0.5, 0.16, "fill via: python -m experiments.run_compass ... ; "
                       "python -m experiments.sync_results",
            ha="center", va="center", fontsize=6, color="0.55")
    return save_figure(fig, name)


def save_figure(fig, name: str) -> Tuple[Path, Path]:
    """Save ``fig`` to ``paper/figures/<name>.pdf`` and ``.png``; return paths."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    pdf_path = FIGURES_DIR / f"{name}.pdf"
    png_path = FIGURES_DIR / f"{name}.png"
    fig.tight_layout()
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=200, bbox_inches="tight")
    import matplotlib.pyplot as plt
    plt.close(fig)
    return pdf_path, png_path
