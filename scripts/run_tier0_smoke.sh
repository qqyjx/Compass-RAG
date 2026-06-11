#!/usr/bin/env bash
# run_tier0_smoke.sh: Tier 0 plumbing smoke test (<1h, design budget < 0.1 GPU-day).
#
# Proves the pipeline end to end on a tiny synthetic in-memory set. --smoke writes
# ONLY to runs/smoke/ and NEVER to results/. This is the plumbing test, not a
# measured result: do not sync its output into results/.
#
# Budget: << 1 GPU-day. NO single experiment exceeds 3 GPU-days.
#
# Run inside tmux session "tier0":
#   scripts/tmux_run.sh tier0 "bash scripts/run_tier0_smoke.sh"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[tier0] smoke: tiny synthetic in-memory set, writes only runs/smoke/"
python -m experiments.run_compass --smoke

echo "[tier0] smoke complete. Verify runs/smoke/ exists and results/ is untouched:"
ls -la "$REPO_ROOT/experiments/runs/smoke" 2>/dev/null || ls -la "$REPO_ROOT/runs/smoke" 2>/dev/null || true
echo "[tier0] reminder: smoke output is NOT a measured result; do not sync it."
