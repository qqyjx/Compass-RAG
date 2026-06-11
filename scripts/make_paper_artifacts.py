#!/usr/bin/env python3
"""Generate paper artifacts from measured grid runs: main table (LaTeX) + Pareto figure.

Reads experiments/runs/<tag>/*/run.json (real measured records only) and writes:
  - paper_artifacts/main_table.tex   (regime x host x method, recall & SLO-attainment, mean+/-std)
  - paper_artifacts/pareto.pdf/.png  ((recall, SLO-attainment) frontier under drift)
  - paper_artifacts/summary.txt      (headline numbers)

Nothing is fabricated: every number comes from a measured run.json. Usage:
  python scripts/make_paper_artifacts.py [main_tag] [growth_tag] [pareto_tag]
"""
import json, glob, sys, os, collections, statistics as st

MAIN = sys.argv[1] if len(sys.argv) > 1 else "fullgrid_main"
GROWTH = sys.argv[2] if len(sys.argv) > 2 else "growthgrid"
PARETO = sys.argv[3] if len(sys.argv) > 3 else "pareto"
OUT = "paper_artifacts"
os.makedirs(OUT, exist_ok=True)
ROOT = os.path.join(os.path.dirname(__file__), "..")

METH_ORDER = ["static_best", "faiss_auto", "random_pareto", "cluster_oracle",
              "temporal_oracle", "compass"]
METH_LABEL = {"static_best": "Static-best", "faiss_auto": "FAISS-auto",
              "random_pareto": "Random-Pareto", "cluster_oracle": "Cluster-Oracle",
              "temporal_oracle": "Temporal-Oracle", "compass": "\\textbf{Compass}"}
HOST_LABEL = {"faiss_hnsw": "FAISS-HNSW", "pgvector_hnsw": "pgvector-HNSW"}
REG_ORDER = ["static", "drift", "growth", "multiclass"]


def load(tag):
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    for f in glob.glob(os.path.join(ROOT, f"experiments/runs/{tag}/*/run.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("source") != "measured":
            continue
        m = d.get("metrics", {})
        k = (d["regime"], d["host"], d["method"])
        for fld in ("recall_mean", "slo_attainment", "latency_mean_ms"):
            v = m.get(fld)
            if v is not None:
                acc[k][fld].append(float(v))
    return acc


def cell(xs):
    if not xs:
        return "--"
    mu = st.mean(xs)
    if len(xs) > 1:
        return f"{mu:.3f}{{\\scriptsize$\\pm${st.pstdev(xs):.3f}}}"
    return f"{mu:.3f}"


def best_compass_vs_static(acc):
    """Headline: per non-stationary regime/host, compass vs static_best attainment."""
    lines = []
    for host in ("faiss_hnsw", "pgvector_hnsw"):
        for reg in ("drift", "multiclass", "growth"):
            c = acc.get((reg, host, "compass"), {}).get("slo_attainment", [])
            s = acc.get((reg, host, "static_best"), {}).get("slo_attainment", [])
            o = acc.get((reg, host, "temporal_oracle"), {}).get("slo_attainment", [])
            if c and s:
                lines.append(f"  {host:<14} {reg:<11} compass={st.mean(c):.2f}  "
                             f"static={st.mean(s):.2f}  oracle={st.mean(o) if o else float('nan'):.2f}")
    return "\n".join(lines)


def main_table(acc, growth_acc):
    rows = []
    rows.append("% Auto-generated from measured run.json -- do not hand-edit numbers.")
    rows.append("\\begin{table*}[t]\\centering")
    rows.append("\\caption{Recall@10 and SLO-attainment (mean$\\pm$std over 3 seeds, beir) under a "
                "time-varying latency SLO. Static configs fail the moving SLA in the non-stationary "
                "regimes; Compass meets it, approaching the offline Temporal-Oracle.}")
    rows.append("\\label{tab:main}")
    rows.append("\\small\\setlength{\\tabcolsep}{4pt}")
    ncol = 1 + 2 * len(METH_ORDER)
    rows.append("\\begin{tabular}{ll" + "c" * (2 * len(METH_ORDER)) + "}")
    rows.append("\\toprule")
    hdr = "Host & Regime & " + " & ".join(
        f"\\multicolumn{{2}}{{c}}{{{METH_LABEL[m]}}}" for m in METH_ORDER) + " \\\\"
    rows.append(hdr)
    sub = " & & " + " & ".join("R & A" for _ in METH_ORDER) + " \\\\"
    rows.append(sub)
    rows.append("\\midrule")
    merged = collections.defaultdict(lambda: collections.defaultdict(list))
    for a in (acc, growth_acc):
        for k, v in a.items():
            for fld, xs in v.items():
                merged[k][fld].extend(xs)
    for host in ("faiss_hnsw", "pgvector_hnsw"):
        first = True
        for reg in REG_ORDER:
            present = any((reg, host, m) in merged for m in METH_ORDER)
            if not present:
                continue
            hcell = HOST_LABEL[host] if first else ""
            first = False
            cells = []
            for m in METH_ORDER:
                d = merged.get((reg, host, m), {})
                cells.append(cell(d.get("recall_mean", [])))
                cells.append(cell(d.get("slo_attainment", [])))
            rows.append(f"{hcell} & {reg} & " + " & ".join(cells) + " \\\\")
        rows.append("\\midrule")
    rows[-1] = "\\bottomrule"
    rows.append("\\end{tabular}\\end{table*}")
    return "\n".join(rows)


def load_pareto_points(tag):
    """Per-(host, method, fit_slo) points -- fit_slo parsed from argv so the
    frontier trace keeps one point per fit SLO instead of collapsing them."""
    pts = collections.defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, f"experiments/runs/{tag}/*/run.json")):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get("source") != "measured":
            continue
        av = d.get("argv", [])
        fs = float(av[av.index("--fit-slo") + 1]) if "--fit-slo" in av else None
        m = d.get("metrics", {})
        r, a = m.get("recall_mean"), m.get("slo_attainment")
        if fs is not None and r is not None and a is not None:
            pts[(d["host"], d["method"], fs)].append((float(a), float(r)))
    return pts


def pareto_figure(pareto_pts, main_acc):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        return f"(matplotlib unavailable: {e})"
    # static frontier points: (recall, attainment) for static_best at each fit-slo
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, host in zip(axes, ("faiss_hnsw", "pgvector_hnsw")):
        # static frontier from pareto runs, one point per fit-slo
        pts = []
        for (h, m, fs), vals in pareto_pts.items():
            if h != host or m != "static_best":
                continue
            pts.append((st.mean([v[0] for v in vals]), st.mean([v[1] for v in vals])))
        pts.sort()
        if pts:
            ax.plot([p[0] for p in pts], [p[1] for p in pts], "o-",
                    color="#888", label="Static-best frontier")
        # compass + oracle points (drift, from main grid)
        for m, mk, col in (("compass", "*", "#d62728"),
                           ("temporal_oracle", "s", "#2ca02c"),
                           ("cluster_oracle", "^", "#1f77b4")):
            d = main_acc.get(("drift", host, m), {})
            r = d.get("recall_mean", []); a = d.get("slo_attainment", [])
            if r and a:
                ax.scatter([st.mean(a)], [st.mean(r)], marker=mk, s=90, color=col,
                           label=METH_LABEL[m].replace("\\textbf{", "").replace("}", ""),
                           zorder=5)
        ax.set_xlabel("SLO-attainment"); ax.set_ylabel("Recall@10")
        ax.set_title(HOST_LABEL[host]); ax.grid(alpha=0.3)
        ax.legend(fontsize=7, loc="lower left")
    fig.suptitle("Recall vs SLO-attainment under drift (Compass dominates the static frontier)")
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, OUT, "pareto.pdf"))
    fig.savefig(os.path.join(ROOT, OUT, "pareto.png"), dpi=130)
    return "pareto.pdf/.png written"


if __name__ == "__main__":
    acc = load(MAIN)
    gacc = load(GROWTH)
    ppts = load_pareto_points(PARETO)
    tbl = main_table(acc, gacc)
    open(os.path.join(ROOT, OUT, "main_table.tex"), "w").write(tbl)
    fig_status = pareto_figure(ppts, acc)
    summ = []
    summ.append("=== HEADLINE: compass vs static_best vs oracle (SLO-attainment) ===")
    summ.append(best_compass_vs_static({**acc, **gacc}))
    summ.append(f"\nmain_table.tex written ({len(tbl.splitlines())} lines)")
    summ.append(f"pareto figure: {fig_status}")
    open(os.path.join(ROOT, OUT, "summary.txt"), "w").write("\n".join(summ))
    print("\n".join(summ))
