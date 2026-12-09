#!/usr/bin/env bash
# Event stream for the Monitor tool: one line per evaluation result, warning or
# error in the trainer log of DATA_DIR, and TRAINER EXITED (with the log tail)
# when the trainer process ends. Also warns on LOW MEMORY (under 1.5 GB
# available: a parallel build next to the trainer once froze WSL and got it
# OOM-killed) and TRAINER STALLED (no learner step for 3 minutes).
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
CSV="$DIR/train_log.csv"; last_step=""; still=0; low=0
while kill -0 "$PID" 2>/dev/null; do
  sleep 20
  avail_mb=$(awk '/MemAvailable/ { print int($2 / 1024) }' /proc/meminfo)
  if (( avail_mb < 1536 )); then
    (( low++ % 15 == 0 )) && echo "LOW MEMORY: ${avail_mb} MB available at $(date '+%T'); top: $(ps -eo rss,comm --sort=-rss | sed -n '2,4p' | awk '{ printf "%s %d MB; ", $2, $1 / 1024 }')"
  else low=0; fi
  step="$(tail -n 1 "$CSV" 2>/dev/null | cut -d, -f2)"
  if [[ -n "$step" && "$step" == "$last_step" ]]; then
    (( ++still == 9 )) && echo "TRAINER STALLED: learner at step $step for 3 minutes ($(date '+%T'))"
  else still=0; fi
  last_step="$step"
done
sleep 2
echo "TRAINER EXITED pid $PID at $(date '+%F %T')"
tail -n 5 "$LOG" | cut -c1-300
