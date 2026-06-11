#!/usr/bin/env bash
# embed_all.sh: encode every dataset's passages + queries with BGE-large-en-v1.5
# and cache the vectors under $COMPASS_DATA_ROOT/embeddings.
#
# This is a prerequisite for the tiered runs: the host adapters build their
# indexes from these cached embeddings, and the workloads stream the query
# vectors. Embedding is GPU work but cheap relative to the search experiments;
# it writes ONLY to embeddings/, never to results/.
#
# Run inside tmux session "embed":
#   scripts/tmux_run.sh embed "bash scripts/embed_all.sh"
#
# Optional first arg: a single dataset key to (re)embed; default embeds all.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_ROOT="${COMPASS_DATA_ROOT:-${COMPASS_ROOT:-$(pwd)}/runtime}"
EMBED_GPU="${COMPASS_EMBED_GPU:-1}"          # a non-judge card
LOG_DIR="$WORK_ROOT/logs"
mkdir -p "$LOG_DIR" "$WORK_ROOT/embeddings"

# Datasets to embed (must match config.DATASETS keys). Tier 0/1 first.
ALL_DATASETS=(msmarco beir nq wiki-rag)
if [[ $# -ge 1 ]]; then
  ALL_DATASETS=("$1")
fi

export CUDA_VISIBLE_DEVICES="$EMBED_GPU"
cd "$REPO_ROOT"

for DS in "${ALL_DATASETS[@]}"; do
  TS="$(date +%Y%m%d_%H%M%S)"
  LOG="$LOG_DIR/embed_${DS}_${TS}.log"
  echo "[embed] dataset=$DS  model=BGE-large-en-v1.5  gpu=$EMBED_GPU  log=$LOG"
  # The embedding entry point lives in the experiments package. It writes
  # passage + query vectors to $COMPASS_EMB_ROOT/<dataset>/ and is idempotent
  # (skips a shard whose .npy already exists). Real encoder only.
  python -m experiments.embed_datasets \
    --dataset "$DS" \
    --model bge-large \
    2>&1 | tee "$LOG"
  echo "[embed] done: $DS"
done

echo "[embed] ALL DONE. Vectors under $WORK_ROOT/embeddings/. Nothing written to results/."
