"""Render Table 2 (ablation) from ``results/ablation.json``.

Reads ablation entries (Full Compass and the leave-one-out variants: no cluster
discovery, no GP, no SLO projection, no warm partial rebuild) keyed by
``method|dataset|host|regime`` and renders a grouped bar chart of tail recall@10
(P1) per variant across regimes, plus a small companion table of the numbers.

When ``results/ablation.json`` is still ``_status: pending`` the module renders a
PENDING placeholder of the correct single-to-double-column footprint. It never
draws a fabricated bar.

Run as a module::

    python -m experiments.analysis.ablation
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

from experiments.analysis import (
    DBLCOL_WIDTH_IN,
    load_results,
    is_pending,
    new_figure,
    render_pending,
    save_figure,
)

FIG_NAME = "tab2_ablation"
_TITLE = "Table 2: Ablation (tail recall@10 P1 by variant x regime)"


def _metric_mean(entry: dict, field: str):
    cell = entry.get("metrics", {}).get(field, {})
    v = cell.get("mean") if isinstance(cell, dict) else None
    return v if isinstance(v, (int, float)) else None


def render(results: dict) -> Tuple[Path, Path]:
    """Render the ablation figure from a loaded results object."""
    if is_pending(results):
        return render_pending(
            FIG_NAME, _TITLE, DBLCOL_WIDTH_IN, 3.2,
            note="run ablation variants then sync_results to fill Table 2",
        )

    entries = [(k, v) for k, v in results.items()
               if not str(k).startswith("_") and isinstance(v, dict)]

    # Organise into variant -> regime -> P1 recall.
    variants: List[str] = []
    regimes: List[str] = []
    grid: Dict[str, Dict[str, float]] = {}
    for _key, entry in entries:
        method = entry.get("method", "?")
        regime = entry.get("regime", "?")
        p1 = _metric_mean(entry, "recall_p1")
        if method not in grid:
            grid[method] = {}
            variants.append(method)
        if regime not in regimes:
            regimes.append(regime)
        if p1 is not None:
            grid[method][regime] = p1

    variants.sort()
    regimes.sort()

    plt, fig, ax = new_figure(DBLCOL_WIDTH_IN, 3.0)
    import numpy as np
    n_var = max(1, len(variants))
    x = np.arange(len(regimes)) if regimes else np.arange(1)
    width = 0.8 / n_var
    for i, variant in enumerate(variants):
        ys = [grid[variant].get(r, np.nan) for r in regimes]
        ax.bar(x + i * width, ys, width=width, label=variant)
    ax.set_xticks(x + (n_var - 1) * width / 2)
    ax.set_xticklabels(regimes if regimes else ["(none)"], fontsize=8)
    ax.set_ylabel("recall@10 P1 (tail)", fontsize=8)
    ax.set_title(_TITLE, fontsize=9, fontweight="bold")
    ax.legend(fontsize=6, ncol=min(n_var, 5), loc="lower right")
    ax.grid(axis="y", linestyle=":", linewidth=0.5, alpha=0.6)
    return save_figure(fig, FIG_NAME)


def main() -> int:
    pdf, png = render(load_results("ablation"))
    print(f"ablation -> {pdf} , {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
