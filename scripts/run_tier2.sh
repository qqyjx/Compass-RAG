#!/usr/bin/env bash
# run_tier2.sh: Tier 2 full main matrix (~2-3 GPU-days, hard ceiling 3 GPU-days).
#
# Extends Tier 1 to the full 3-host x 4-regime x 4-dataset x (5 baselines +
# Compass) main matrix from DESIGN_BRIEF §5.1 (240 units before seeds):
#   datasets : msmarco, beir, nq, wiki-rag
#   hosts    : pgvector_hnsw, faiss_hnsw, diskann   (config.MAIN_HOSTS)
#   regimes  : static, drift, growth, multiclass
#   methods  : static_best, faiss_auto, adaivf, rabitq, cluster_oracle, compass
#   seeds    : config.SEEDS (13 17 23)
#
# Real logs only. Each cell logs to runs/<ts>/. Idempotent: existing run.json
# cells are skipped, so this resumes a partial Tier 1/2 cleanly. Never hand-edit
# results/.
#
# Budget accounting: 4 x 3 x 4 x 6 x 3 = 864 cells full. This is sized to the
# 2-3 GPU-day band by resuming over already-completed Tier 1 cells (skipped).
# NO single experiment exceeds 3 GPU-days: if projected over budget, run it
# host-by-host on separate days, or drop to seed {13} for the heavy
# wiki-rag/diskann cells. Each host is independently re-launchable.
#
# Run inside tmux session "tier2":
#   scripts/tmux_run.sh tier2 "bash scripts/run_tier2.sh"
#
# Optional first arg: restrict to a single host (pgvector_hnsw|faiss_hnsw|diskann)
# to split the matrix across days/cards and stay under 3 GPU-days each.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

DATASETS=(msmarco beir nq wiki-rag)
HOSTS=(pgvector_hnsw faiss_hnsw diskann)
if [[ $# -ge 1 ]]; then
  HOSTS=("$1")
fi
REGIMES=(static drift growth multiclass)
METHODS=(static_best faiss_auto adaivf rabitq cluster_oracle compass)
SEEDS=(13 17 23)

RUNS_BASE="${COMPASS_RUNS_ROOT:-$REPO_ROOT/experiments/runs}"
TS_TAG="${COMPASS_RUN_TAG:-tier2_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${COMPASS_DATA_ROOT:-${COMPASS_ROOT:-$(pwd)}/runtime}/logs"
mkdir -p "$LOG_DIR"

total=0; ran=0; skipped=0
echo "[tier2] start tag=$TS_TAG hosts=${HOSTS[*]} runs base=$RUNS_BASE"

for DS in "${DATASETS[@]}"; do
  for H in "${HOSTS[@]}"; do
    for R in "${REGIMES[@]}"; do
      for M in "${METHODS[@]}"; do
        for S in "${SEEDS[@]}"; do
          total=$((total+1))
          CELL="$TS_TAG/${M}__${R}__${DS}__${H}__seed${S}"
          OUT="$RUNS_BASE/$CELL"
          if [[ -f "$OUT/run.json" ]]; then
            echo "[tier2] SKIP (run.json exists): $CELL"
            skipped=$((skipped+1))
            continue
          fi
          mkdir -p "$OUT"
          LOG="$LOG_DIR/tier2_${M}_${R}_${DS}_${H}_s${S}.log"
          echo "[tier2] RUN  $CELL"
          python -m experiments.run_compass \
            --method "$M" --regime "$R" --dataset "$DS" --host "$H" \
            --seed "$S" --mode gold --out "runs/$CELL" \
            2>&1 | tee "$LOG"
          ran=$((ran+1))
        done
      done
    done
  done
done

echo "[tier2] DONE total=$total ran=$ran skipped=$skipped"
echo "[tier2] next: scripts/sync.sh to aggregate runs/ -> results/ (measured only)"
