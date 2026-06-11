#!/usr/bin/env bash
# run_tier1.sh: Tier 1 headline MVP (~1 GPU-day, hard ceiling 3 GPU-days).
#
# Grid (DESIGN_BRIEF §10 Tier 1):
#   datasets : msmarco, beir
#   hosts    : pgvector_hnsw, faiss_hnsw
#   regimes  : static, drift, growth, multiclass
#   methods  : static_best, faiss_auto, cluster_oracle, compass
#   seeds    : config.SEEDS (13 17 23)
# Produces Tab 1 core + Fig 5 + Tab 2 core. Minimum submittable for R1.
#
# Real logs only. Each cell logs to runs/<ts>/. Idempotent: a cell whose
# run.json already exists is skipped. Never hand-edit results/.
#
# Budget accounting: 2 datasets x 2 hosts x 4 regimes x 4 methods x 3 seeds
#   = 192 cells. Sized to land near 1 GPU-day. NO single experiment exceeds
#   3 GPU-days; if the box is slow, drop seeds to {13} first, then cut beir.
#
# Run inside tmux session "tier1":
#   scripts/tmux_run.sh tier1 "bash scripts/run_tier1.sh"
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# beir (57K) is feasible per-cell; msmarco (8.84M) needs the index built once and
# reused (the host adapters currently rebuild per cell) so it is gated behind the
# env override until that lands. TIER1_DATASETS lets a run scope the datasets.
read -ra DATASETS <<< "${TIER1_DATASETS:-beir msmarco}"
HOSTS=(pgvector_hnsw faiss_hnsw)
REGIMES=(static drift growth multiclass)
METHODS=(static_best faiss_auto cluster_oracle compass)
SEEDS=(13 17 23)

RUNS_BASE="${COMPASS_RUNS_ROOT:-$REPO_ROOT/experiments/runs}"
TS_TAG="${COMPASS_RUN_TAG:-tier1_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${COMPASS_DATA_ROOT:-${COMPASS_ROOT:-$(pwd)}/runtime}/logs"
mkdir -p "$LOG_DIR"

total=0; ran=0; skipped=0
echo "[tier1] start tag=$TS_TAG  runs base=$RUNS_BASE"

for DS in "${DATASETS[@]}"; do
  for H in "${HOSTS[@]}"; do
    for R in "${REGIMES[@]}"; do
      for M in "${METHODS[@]}"; do
        for S in "${SEEDS[@]}"; do
          total=$((total+1))
          CELL="$TS_TAG/${M}__${R}__${DS}__${H}__seed${S}"
          OUT="$RUNS_BASE/$CELL"
          if [[ -f "$OUT/run.json" ]]; then
            echo "[tier1] SKIP (run.json exists): $CELL"
            skipped=$((skipped+1))
            continue
          fi
          mkdir -p "$OUT"
          LOG="$LOG_DIR/tier1_${M}_${R}_${DS}_${H}_s${S}.log"
          echo "[tier1] RUN  $CELL"
          python -m experiments.run_compass \
            --method "$M" --regime "$R" --dataset "$DS" --host "$H" \
            --seed "$S" --mode gold --limit "${TIER1_LIMIT:-1000}" --out "runs/$CELL" \
            2>&1 | tee "$LOG"
          ran=$((ran+1))
        done
      done
    done
  done
done

echo "[tier1] DONE total=$total ran=$ran skipped=$skipped"
echo "[tier1] next: scripts/sync.sh to aggregate runs/ -> results/ (measured only)"
