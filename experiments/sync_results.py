"""Aggregate per-run JSON into the paper's ``results/*.json`` tables.

The run driver (:mod:`experiments.run_compass`) writes one ``run.json`` per
measured unit under ``config.RUNS_ROOT/<tag>/``. This module scans those files,
keeps only the ``source == "measured"`` ones (smoke runs live under
``runs/smoke/`` and carry ``source == "smoke"``; both are skipped), and folds
them into the eight result files the analysis modules and the paper read:

    main_results, ablation, transfer_ablation, recovery, system_overhead,
    sensitivity, case_study, cluster_discovery_stats

Each result file maps a ``(method, dataset, host, regime)`` key to a measured
metric record. Iron Law 3 is enforced structurally:

  * only ``source == "measured"`` records are admitted;
  * every written entry carries ``source == "measured"``;
  * no ``preset_*`` key is ever created, and any pre-existing ``preset_*`` key
    in a results file is left untouched but never added to;
  * a run whose metrics are all ``None`` (nothing was measured) is rejected, so
    an empty run can never masquerade as data.

The merge is idempotent: re-running over the same ``runs/`` reproduces the same
``results/*.json`` byte-for-byte (keys are sorted, seeds collapse into a stable
per-key seed map). Existing ``_status: pending`` placeholder blocks are replaced
by measured data once at least one matching run exists; result files with no
matching run keep their pending placeholder.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

from experiments import config

# The eight result tables and which run field routes a run into each one.
RESULT_FILES = [
    "main_results",
    "ablation",
    "transfer_ablation",
    "recovery",
    "system_overhead",
    "sensitivity",
    "case_study",
    "cluster_discovery_stats",
]

# Metric fields carried from a run record into a result entry. Only measured
# numbers (or None when a metric was not produced) ever appear here.
_METRIC_FIELDS = [
    "recall_mean", "recall_p10", "recall_p1",
    "latency_mean_ms", "latency_p50_ms", "latency_p99_ms",
    "slo_mean_ms", "slo_attainment",
    "qps_wall", "qps_at_slo",
    "n_rebuilds", "n_cluster_spawns", "n_clusters",
    "n_queries", "n_sampled_recall", "n_online_recall_samples",
]


# ----------------------------------------------------------------- scan
def _iter_run_files(runs_root: Path):
    """Yield every ``run.json`` under ``runs_root`` except those under ``smoke/``."""
    if not runs_root.exists():
        return
    for path in sorted(runs_root.glob("*/run.json")):
        # Exclude anything under a smoke tag directory.
        rel = path.relative_to(runs_root)
        if rel.parts and rel.parts[0] == "smoke":
            continue
        yield path
    # Also support nested tags (e.g. ablation/<unit>/run.json).
    for path in sorted(runs_root.glob("*/*/run.json")):
        rel = path.relative_to(runs_root)
        if rel.parts and rel.parts[0] == "smoke":
            continue
        yield path


def _load_run(path: Path) -> Optional[dict]:
    """Load one run record; return ``None`` if unreadable or not measured."""
    try:
        with open(path) as fh:
            rec = json.load(fh)
    except Exception:
        return None
    if rec.get("source") != "measured":
        return None
    if rec.get("smoke"):
        return None
    metrics = rec.get("metrics") or {}
    if not _has_any_measured(metrics):
        # A run that produced no measured metric is not admissible data.
        return None
    return rec


def _has_any_measured(metrics: dict) -> bool:
    """True if at least one recall/latency metric is a real (non-None) number."""
    for key in ("recall_mean", "recall_p1", "latency_p50_ms", "latency_p99_ms"):
        v = metrics.get(key)
        if isinstance(v, (int, float)):
            return True
    return False


# ----------------------------------------------------------------- routing
def _target_table(rec: dict) -> str:
    """Route a run record to one of the eight result tables.

    The routing key is the run's ``tier``/``regime``/``method`` plus an optional
    explicit ``table`` field in the manifest. Compass + baselines on a standard
    regime feed ``main_results``; ablation variants (method names prefixed
    ``compass-no``) feed ``ablation``; transfer / recovery / sensitivity / case
    studies declare themselves through the manifest ``table`` field set by their
    specialised driver. The default is ``main_results`` so a plain unit always
    lands somewhere sensible.
    """
    manifest = rec.get("manifest") or {}
    declared = manifest.get("table")
    if declared in RESULT_FILES:
        return declared
    method = (rec.get("method") or "").lower()
    if method.startswith("compass-no") or method.startswith("compass_no") \
            or method.startswith("ablation"):
        return "ablation"
    return "main_results"


def _entry_key(rec: dict) -> str:
    """Stable ``(method, dataset, host, regime)`` key for a result entry."""
    return "{method}|{dataset}|{host}|{regime}".format(
        method=rec.get("method", "?"),
        dataset=rec.get("dataset", "?"),
        host=rec.get("host", "?"),
        regime=rec.get("regime", "?"),
    )


def _entry_from_runs(key: str, runs: List[dict]) -> dict:
    """Build one measured result entry by folding all runs that share ``key``.

    Multiple runs of the same unit differ only by seed; we keep each seed's
    metrics and also expose a per-metric mean/std across seeds (computed only
    from measured numbers). Provenance (git sha, lib versions, seeds) is carried
    so the entry is fully traceable. Every entry is ``source == "measured"``.
    """
    method, dataset, host, regime = key.split("|")
    seeds: Dict[str, dict] = {}
    seed_list: List[int] = []
    git_shas = set()
    for rec in runs:
        seed = int(rec.get("seed", config.GLOBAL_SEED))
        metrics = rec.get("metrics") or {}
        seeds[str(seed)] = {f: metrics.get(f) for f in _METRIC_FIELDS}
        seed_list.append(seed)
        if rec.get("git_sha"):
            git_shas.add(rec["git_sha"])

    agg = _aggregate_over_seeds(seeds)
    lib_versions = runs[0].get("lib_versions") if runs else None
    return {
        "source": "measured",
        "method": method,
        "dataset": dataset,
        "host": host,
        "regime": regime,
        "seeds": sorted(set(seed_list)),
        "git_sha": sorted(git_shas),
        "lib_versions": lib_versions,
        "per_seed": seeds,
        "metrics": agg,
        "n_runs": len(runs),
    }


def _aggregate_over_seeds(seeds: Dict[str, dict]) -> dict:
    """Per-metric mean/std across seeds, from measured numbers only.

    A metric present in no seed stays ``None`` (mean/std both ``None``); we never
    fabricate a value to fill a gap. ``std`` is the population standard deviation
    over the available seeds; with a single seed it is ``0.0``.
    """
    out: dict = {}
    for field in _METRIC_FIELDS:
        vals = [s[field] for s in seeds.values()
                if isinstance(s.get(field), (int, float))]
        if not vals:
            out[field] = {"mean": None, "std": None, "n": 0}
            continue
        n = len(vals)
        mean = sum(vals) / n
        var = sum((v - mean) ** 2 for v in vals) / n
        out[field] = {"mean": float(mean), "std": float(var ** 0.5), "n": n}
    return out


# ----------------------------------------------------------------- write
def _pending_block(table: str, prior: Optional[dict]) -> dict:
    """Return the pending placeholder for a table with no measured runs.

    Preserves any prior ``_status`` metadata block so the existing
    ``results/*.json`` annotations (target table/figure) survive when no run yet
    matches. Never writes a ``preset_*`` key.
    """
    if prior is not None:
        # Preserve annotation metadata (target table/figure labels) but always
        # force the status back to pending when no measured run matches, so a
        # table that previously held data reverts cleanly once its runs are gone.
        keep = {k: v for k, v in prior.items()
                if k.startswith("_") and k != "_status"}
        keep["_status"] = "pending"
        return keep
    return {"_status": "pending", "_table": table}


def _load_existing(path: Path) -> Optional[dict]:
    if not path.exists():
        return None
    try:
        with open(path) as fh:
            return json.load(fh)
    except Exception:
        return None


def _assert_no_preset(obj: dict) -> None:
    """Iron Law 3: refuse to write any ``preset_*`` key into a results file."""
    for k in obj.keys():
        if str(k).startswith("preset_"):
            raise RuntimeError(
                f"refusing to write a preset_* key ({k!r}) into results/; "
                "Iron Law 3 forbids preset data in results."
            )


def sync(runs_root: Optional[Path] = None,
         results_dir: Optional[Path] = None,
         dry_run: bool = False) -> dict:
    """Scan runs, aggregate, and write the eight ``results/*.json`` tables.

    Returns a summary dict of how many runs and keys landed in each table. With
    ``dry_run=True`` nothing is written; the summary still reflects what would be.
    """
    runs_root = Path(runs_root) if runs_root else config.RUNS_ROOT
    results_dir = Path(results_dir) if results_dir else (config.REPO_ROOT / "results")
    results_dir.mkdir(parents=True, exist_ok=True)

    # Group measured runs by target table and entry key.
    by_table: Dict[str, Dict[str, List[dict]]] = {t: {} for t in RESULT_FILES}
    n_runs_seen = 0
    for path in _iter_run_files(runs_root):
        rec = _load_run(path)
        if rec is None:
            continue
        n_runs_seen += 1
        table = _target_table(rec)
        key = _entry_key(rec)
        by_table.setdefault(table, {}).setdefault(key, []).append(rec)

    summary: Dict[str, dict] = {"runs_admitted": n_runs_seen, "tables": {}}

    for table in RESULT_FILES:
        path = results_dir / f"{table}.json"
        existing = _load_existing(path)
        prior_meta = None
        if isinstance(existing, dict):
            prior_meta = existing.get(table) if table in existing else existing

        entries = by_table.get(table, {})
        if not entries:
            # Keep / restore the pending placeholder for an unfilled table.
            out_obj = _pending_block(table, prior_meta)
            summary["tables"][table] = {"keys": 0, "status": "pending"}
        else:
            out_obj = {"_status": "measured", "_table": table}
            # Carry forward any target-table/figure annotations from the prior
            # metadata so downstream tooling keeps its labels.
            if isinstance(prior_meta, dict):
                for k, v in prior_meta.items():
                    if k.startswith("_") and k not in out_obj:
                        out_obj[k] = v
            for key in sorted(entries):
                out_obj[key] = _entry_from_runs(key, entries[key])
            summary["tables"][table] = {"keys": len(entries), "status": "measured"}

        _assert_no_preset(out_obj)
        if not dry_run:
            with open(path, "w") as fh:
                json.dump(out_obj, fh, indent=2, sort_keys=True, default=str)

    return summary


# ----------------------------------------------------------------- CLI
def main(argv: Optional[list] = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m experiments.sync_results",
        description="Aggregate runs/*/run.json into results/*.json (measured only).",
    )
    p.add_argument("--runs-root", default=None,
                   help="override config.RUNS_ROOT")
    p.add_argument("--results-dir", default=None,
                   help="override results/ directory")
    p.add_argument("--dry-run", action="store_true",
                   help="report what would be written without writing")
    args = p.parse_args(argv)

    summary = sync(
        runs_root=Path(args.runs_root) if args.runs_root else None,
        results_dir=Path(args.results_dir) if args.results_dir else None,
        dry_run=args.dry_run,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
