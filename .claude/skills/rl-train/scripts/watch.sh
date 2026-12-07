#!/usr/bin/env bash
# Event stream for the Monitor tool: one line per evaluation result, warning or
# error in the trainer log of DATA_DIR, and TRAINER EXITED (with the log tail)
# when the trainer process ends.
#
#   watch.sh DATA_DIR
set -uo pipefail

[[ $# -ge 1 ]] || { sed -n '2,6p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
DIR="$1"
cd "$(git rev-parse --show-toplevel)"
PID="$(cat "$DIR/trainer.pid" 2>/dev/null || true)"
LOG="$(ls -t "$DIR"/run_*.log 2>/dev/null | head -n 1)"
[[ -n "$PID" && -n "$LOG" ]] || { echo "TRAINER EXITED: no trainer.pid or log in $DIR"; exit 0; }
if ! kill -0 "$PID" 2>/dev/null; then echo "TRAINER EXITED pid $PID"; tail -n 5 "$LOG"; exit 0; fi

tail -n 0 -F "$LOG" 2>/dev/null \
  | grep --line-buffered -E '^\[eval\]|^\[train\] (stopping|checkpoint saved)|[Ee]rror|[Ee]xception|\bnan\b|NaN|terminate called|Segmentation|Killed|out of memory|Aborted' \
  | stdbuf -oL cut -c1-300 &
TAILPID=$!
trap 'kill $TAILPID 2>/dev/null; pkill -P $$ 2>/dev/null' EXIT
while kill -0 "$PID" 2>/dev/null; do sleep 20; done
sleep 2
echo "TRAINER EXITED pid $PID at $(date '+%F %T')"
tail -n 5 "$LOG" | cut -c1-300
