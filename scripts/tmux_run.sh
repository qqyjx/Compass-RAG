#!/usr/bin/env bash
# tmux_run.sh: start a detached tmux session running a command.
# Usage: scripts/tmux_run.sh <session-name> "<command string>"
# Real logs only. This helper just detaches a long-running command so it
# survives logout, ssh drop, and power loss on the A800.
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: $0 <session-name> '<command>'" >&2
  exit 2
fi

SESSION="$1"
CMD="$2"

if tmux has-session -t "$SESSION" 2>/dev/null; then
  echo "[tmux_run] session '$SESSION' already exists; attach with: tmux attach -t $SESSION" >&2
  exit 0
fi

tmux new-session -d -s "$SESSION" "$CMD"
echo "[tmux_run] launched session '$SESSION' (attach: tmux attach -t $SESSION)"
