#!/usr/bin/env bash
# launch_judge.sh: serve the Qwen3-8B LLM-as-judge on ONE A800 GPU via vLLM.
#
# This is the 1% online-recall proxy (DESIGN_BRIEF §5.1). It is served as a
# separate process; the experiment process talks to it over the OpenAI-compatible
# HTTP endpoint at config.LLM_JUDGE["served_url"]. The judge does NOT write
# results/ and is NOT imported by the experiment process.
#
# Run inside tmux session "judge":
#   scripts/tmux_run.sh judge "bash scripts/launch_judge.sh"
set -euo pipefail

WORK_ROOT="${COMPASS_DATA_ROOT:-${COMPASS_ROOT:-$(pwd)}/runtime}"
MODEL_PATH="${COMPASS_JUDGE_MODEL:-$WORK_ROOT/models/Qwen/Qwen3-8B}"
JUDGE_GPU="${COMPASS_JUDGE_GPU:-0}"          # one card reserved for the judge
JUDGE_PORT="${COMPASS_JUDGE_PORT:-8000}"
JUDGE_HOST="${COMPASS_JUDGE_HOST:-127.0.0.1}"
GPU_MEM_FRAC="${COMPASS_JUDGE_GPU_MEM:-0.45}" # leave room; judge time-shares the card
LOG="$WORK_ROOT/logs/judge_$(date +%Y%m%d_%H%M%S).log"

echo "[judge] model:   $MODEL_PATH"
echo "[judge] GPU:     $JUDGE_GPU (mem frac $GPU_MEM_FRAC)"
echo "[judge] serve:   http://$JUDGE_HOST:$JUDGE_PORT/v1"
echo "[judge] log:     $LOG"

if [[ ! -d "$MODEL_PATH" ]]; then
  echo "[judge] ERROR: model dir not found: $MODEL_PATH" >&2
  echo "[judge]        download first, e.g.: hf download Qwen/Qwen3-8B --local-dir $MODEL_PATH" >&2
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$JUDGE_GPU"

echo "[judge] starting vLLM OpenAI server (Ctrl-C or 'tmux kill-session -t judge' to stop)"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" \
  --served-model-name qwen3-8b-judge \
  --dtype float16 \
  --host "$JUDGE_HOST" \
  --port "$JUDGE_PORT" \
  --gpu-memory-utilization "$GPU_MEM_FRAC" \
  --max-model-len 4096 \
  2>&1 | tee "$LOG"
