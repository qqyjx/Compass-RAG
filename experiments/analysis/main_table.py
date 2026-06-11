"""Render Table 1 (main results) from ``results/main_results.json``.

Reads the aggregated main-results entries keyed by ``method|dataset|host|regime``
and renders a compact table figure of recall@10 mean, recall@10 P1 (tail), and
P99 latency per method, grouped by dataset. The figure doubles as a quick visual
proof that the table is populated; the paper's real LaTeX Table 1 reads the same
JSON.

When ``results/main_results.json`` is still ``_status: pending`` the module
renders a PENDING placeholder of the correct double-column footprint. It never
draws fabricated cell values.

Run as a module::

    python -m experiments.analysis.main_table
"""
from __future__ import annotations

from pathlib import Path
from typing import Tuple

from experiments.analysis import (
    DBLCOL_WIDTH_IN,
    load_results,
    is_pending,
    new_figure,
    render_pending,
    save_figure,
)

FIG_NAME = "tab1_main_results"
_TITLE = "Table 1: Main Results (recall@10 mean / P1, P99 latency ms)"


def _fmt(cell: dict) -> str:
    """Format a ``{mean,std,n}`` metric cell, or a dash when unmeasured."""
    if not isinstance(cell, dict):
        return "-"
    mean = cell.get("mean")
    std = cell.get("std")
    if not isinstance(mean, (int, float)):
        return "-"
    if isinstance(std, (int, float)) and cell.get("n", 0) > 1:
        return f"{mean:.3f}±{std:.3f}"
    return f"{mean:.3f}"


def render(results: dict) -> Tuple[Path, Path]:
    """Render the main-results table figure from a loaded results object."""
    if is_pending(results):
        return render_pending(
            FIG_NAME, _TITLE, DBLCOL_WIDTH_IN, 3.4,
            note="run Tier 1+ units then sync_results to fill Table 1",
        )

    # Collect entries: rows = (method, dataset, host, regime), columns = metrics.
    entries = [(k, v) for k, v in results.items()
               if not str(k).startswith("_") and isinstance(v, dict)]
    entries.sort(key=lambda kv: kv[0])

    headers = ["method", "dataset", "host", "regime",
               "recall@10", "recall P1", "P99 ms"]
    rows = []
    for key, entry in entries:
        metrics = entry.get("metrics", {})
        rows.append([
            entry.get("method", "?"),
            entry.get("dataset", "?"),
            entry.get("host", "?"),
            entry.get("regime", "?"),
            _fmt(metrics.get("recall_mean", {})),
            _fmt(metrics.get("recall_p1", {})),
            _fmt(metrics.get("latency_p99_ms", {})),
        ])

    n_rows = max(1, len(rows))
    height = min(9.5, 0.8 + 0.28 * n_rows)
    plt, fig, ax = new_figure(DBLCOL_WIDTH_IN, height)
    ax.set_axis_off()
    ax.set_title(_TITLE, fontsize=9, fontweight="bold", pad=8)
    table = ax.table(cellText=rows if rows else [["(no rows)"] * len(headers)],
                     colLabels=headers, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.2)
    for c in range(len(headers)):
        table[0, c].set_facecolor("#e8e8e8")
        table[0, c].set_text_props(fontweight="bold")
    return save_figure(fig, FIG_NAME)


def main() -> int:
    pdf, png = render(load_results("main_results"))
    print(f"main_table -> {pdf} , {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
