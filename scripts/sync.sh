#!/usr/bin/env bash
# sync.sh: aggregate real run logs into results/ and push them back via git.
#
# Flow (A800 side):
#   1. python -m experiments.sync_results   (runs/ -> results/*.json, source="measured")
#   2. git add results/  (results only; runs/ are local logs, not committed)
#   3. commit + push so local WSL can pull the measured numbers for the tex.
#
# BANNER: real logs only. sync only ever copies measured run.json values into
# results/; it never invents numbers. Never hand-edit results/. smoke output
# (runs/smoke/) is excluded and must not be synced. tex is edited only on local
# WSL after pulling these measured results.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "[sync] aggregating runs/ -> results/ (measured only, excludes runs/smoke/)"
python -m experiments.sync_results

echo "[sync] staging results/ for commit (runs/ stay local; not committed)"
git add results/

if git diff --cached --quiet; then
  echo "[sync] no results changes to commit (nothing new measured)"
  exit 0
fi

TS="$(date +%Y-%m-%d_%H:%M:%S)"
HOSTNAME_TAG="$(hostname 2>/dev/null || echo a800)"
git commit -m "results(icde2027-2): sync measured runs from ${HOSTNAME_TAG} ${TS}

Aggregated from real A800 run.json logs via experiments.sync_results.
source=\"measured\" only; no hand-edited or preset numbers.

Co-Authored-By: Claude Opus 4.8 (1M context) <noreply@anthropic.com>"

echo "[sync] pushing to origin main"
git push origin main
echo "[sync] DONE. Pull on local WSL to update the tex tables."
