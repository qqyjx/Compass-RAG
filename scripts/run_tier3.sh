#!/usr/bin/env bash
# run_tier3.sh: Tier 3 extensions (~1-2 GPU-days, hard ceiling 3 GPU-days).
#
# Covers DESIGN_BRIEF §10 Tier 3:
#   (A) footnote baselines on MS MARCO single rows: leanvec, vexless,
#       random_pareto, ottertune_gp  (+ static_best/compass anchor for the row)
#   (B) cross-tenant 8x8 transfer over the 8 BEIR tenants (§5.5.2):
#       64 donor-receiver pairs, each {with-transfer, no-transfer}
#   (C) sensitivity 4-panel: K, inducing points m, SLO, embedding robustness (§5.7)
#   (D) embedding-upgrade recovery (§5.5.1)
#   (E) case study queries (§5.8)
#
# Real logs only. Each cell logs to runs/<ts>/. Idempotent: existing run.json
# cells are skipped. Never hand-edit results/.
#
# Budget: each block is independently re-launchable and individually well under
# 3 GPU-days. NO single experiment exceeds 3 GPU-days. Run blocks on separate
# days if the box is contended; the judge card stays resident throughout.
#
# Run inside tmux session "tier3":
#   scripts/tmux_run.sh tier3 "bash scripts/run_tier3.sh"
#
# Optional first arg selects a single block: footnote | transfer | sensitivity |
# recovery | case  (default: run all blocks in order).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

RUNS_BASE="${COMPASS_RUNS_ROOT:-$REPO_ROOT/experiments/runs}"
TS_TAG="${COMPASS_RUN_TAG:-tier3_$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${COMPASS_DATA_ROOT:-${COMPASS_ROOT:-$(pwd)}/runtime}/logs"
mkdir -p "$LOG_DIR"

BLOCK="${1:-all}"
SEEDS=(13 17 23)
TENANTS=(fiqa hotpotqa nfcorpus scidocs scifact trec-covid webis-touche2020 quora)

total=0; ran=0; skipped=0

run_cell () {  # args: out-subpath, then the full run_compass arg list
  local cell="$1"; shift
  total=$((total+1))
  local out="$RUNS_BASE/$cell"
  if [[ -f "$out/run.json" ]]; then
    echo "[tier3] SKIP (run.json exists): $cell"
    skipped=$((skipped+1)); return 0
  fi
  mkdir -p "$out"
  local log="$LOG_DIR/tier3_$(echo "$cell" | tr '/__' '___').log"
  echo "[tier3] RUN  $cell"
  python -m experiments.run_compass "$@" --out "runs/$cell" 2>&1 | tee "$log"
  ran=$((ran+1))
}

# -------------------------------------------------- (A) footnote baselines, MS MARCO single row
block_footnote () {
  echo "[tier3] block: footnote baselines on msmarco/pgvector_hnsw/static"
  for M in leanvec vexless random_pareto ottertune_gp static_best compass; do
    for S in "${SEEDS[@]}"; do
      run_cell "$TS_TAG/footnote/${M}__static__msmarco__pgvector_hnsw__seed${S}" \
        --method "$M" --regime static --dataset msmarco --host pgvector_hnsw \
        --seed "$S" --mode gold
    done
  done
}

# -------------------------------------------------- (B) cross-tenant 8x8 transfer
block_transfer () {
  echo "[tier3] block: cross-tenant 8x8 transfer over BEIR tenants (§5.5.2)"
  for DONOR in "${TENANTS[@]}"; do
    for RECV in "${TENANTS[@]}"; do
      for MODE_T in transfer no_transfer; do
        for S in "${SEEDS[@]}"; do
          run_cell "$TS_TAG/transfer/${MODE_T}__donor-${DONOR}__recv-${RECV}__seed${S}" \
            --method compass --regime drift --dataset beir --host faiss_hnsw \
            --seed "$S" --mode gold \
            --transfer "$MODE_T" --donor "$DONOR" --tenant "$RECV"
        done
      done
    done
  done
}

# -------------------------------------------------- (C) sensitivity 4-panel
block_sensitivity () {
  echo "[tier3] block: sensitivity sweeps (§5.7)"
  # (a) K sweep
  for KVAL in 4 8 16 32; do
    for S in "${SEEDS[@]}"; do
      run_cell "$TS_TAG/sensitivity/K-${KVAL}__static__msmarco__faiss_hnsw__seed${S}" \
        --method compass --regime static --dataset msmarco --host faiss_hnsw \
        --seed "$S" --mode gold --sweep K --sweep-value "$KVAL"
    done
  done
  # (b) inducing points m sweep
  for MVAL in 8 16 32 64; do
    for S in "${SEEDS[@]}"; do
      run_cell "$TS_TAG/sensitivity/m-${MVAL}__static__msmarco__faiss_hnsw__seed${S}" \
        --method compass --regime static --dataset msmarco --host faiss_hnsw \
        --seed "$S" --mode gold --sweep inducing --sweep-value "$MVAL"
    done
  done
  # (c) SLO sweep (ms)
  for SLO in 0.5 1 2 5; do
    for S in "${SEEDS[@]}"; do
      run_cell "$TS_TAG/sensitivity/slo-${SLO}ms__static__msmarco__faiss_hnsw__seed${S}" \
        --method compass --regime static --dataset msmarco --host faiss_hnsw \
        --seed "$S" --mode gold --sweep slo --sweep-value "$SLO"
    done
  done
  # (d) embedding robustness: bge-large vs e5-large vs openai-3-large
  for EMB in bge-large e5-large openai-3-large; do
    for DS in msmarco beir; do
      for S in "${SEEDS[@]}"; do
        run_cell "$TS_TAG/sensitivity/embed-${EMB}__static__${DS}__faiss_hnsw__seed${S}" \
          --method compass --regime static --dataset "$DS" --host faiss_hnsw \
          --seed "$S" --mode gold --embed-model "$EMB"
      done
    done
  done
}

# -------------------------------------------------- (D) embedding-upgrade recovery
block_recovery () {
  echo "[tier3] block: embedding-upgrade recovery (§5.5.1)"
  for M in compass static_best; do
    for S in "${SEEDS[@]}"; do
      run_cell "$TS_TAG/recovery/${M}__drift__msmarco__faiss_hnsw__seed${S}" \
        --method "$M" --regime drift --dataset msmarco --host faiss_hnsw \
        --seed "$S" --mode gold --embedding-upgrade bge-v1.5-to-v3
    done
  done
}

# -------------------------------------------------- (E) case study
block_case () {
  echo "[tier3] block: case study queries (§5.8)"
  for S in "${SEEDS[@]}"; do
    run_cell "$TS_TAG/case/compass__multiclass__msmarco__pgvector_hnsw__seed${S}" \
      --method compass --regime multiclass --dataset msmarco --host pgvector_hnsw \
      --seed "$S" --mode gold --case-study
  done
}

case "$BLOCK" in
  all)         block_footnote; block_transfer; block_sensitivity; block_recovery; block_case ;;
  footnote)    block_footnote ;;
  transfer)    block_transfer ;;
  sensitivity) block_sensitivity ;;
  recovery)    block_recovery ;;
  case)        block_case ;;
  *) echo "[tier3] unknown block '$BLOCK' (use: all|footnote|transfer|sensitivity|recovery|case)" >&2; exit 2 ;;
esac

echo "[tier3] DONE block=$BLOCK total=$total ran=$ran skipped=$skipped"
echo "[tier3] next: scripts/sync.sh to aggregate runs/ -> results/ (measured only)"
