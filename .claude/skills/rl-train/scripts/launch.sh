#!/usr/bin/env bash
# Starts one training segment detached from the calling session: the trainer
# keeps running if Claude exits, and stops by itself after MINUTES.
#
#   launch.sh GAME DATA_DIR MINUTES [trainer options...]
#
# Logs to DATA_DIR/run_<timestamp>.log (read by scripts/muzero_torch_monitor.sh)
# and writes the pid to DATA_DIR/trainer.pid. Set RLTRAIN_BIN to run another
# binary (for example one built in build/exp).
set -euo pipefail

[[ $# -ge 3 ]] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
GAME="$1"; DIR="$2"; MINUTES="$3"; shift 3
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
BIN="${RLTRAIN_BIN:-build/bin/${GAME}_muzero_torch_train}"
[[ -x "$BIN" ]] || { echo "no trainer $BIN" >&2; exit 1; }
[[ "$MINUTES" =~ ^[0-9]+([.][0-9]+)?$ ]] && awk "BEGIN { exit !($MINUTES > 0) }" || { echo "MINUTES must be > 0" >&2; exit 1; }

mkdir -p "$DIR"
if [[ -f "$DIR/trainer.pid" ]] && kill -0 "$(cat "$DIR/trainer.pid")" 2>/dev/null; then
  echo "a trainer is already running on $DIR (pid $(cat "$DIR/trainer.pid"))" >&2; exit 1
fi
LOG="$DIR/run_$(date +%Y%m%d_%H%M%S).log"
{ echo "# $(date '+%F %T') $BIN --data-dir $DIR --max-minutes $MINUTES $*"; } > "$LOG"
setsid nohup "$BIN" --data-dir "$DIR" --max-minutes "$MINUTES" "$@" >> "$LOG" 2>&1 < /dev/null &
PID=$!
echo "$PID" > "$DIR/trainer.pid"

# fail fast on bad options or startup crashes
for _ in $(seq 20); do
  kill -0 "$PID" 2>/dev/null || break
  grep -q '^\[train\] .*step' "$LOG" && break
  sleep 3
done
if kill -0 "$PID" 2>/dev/null; then
  echo "started pid $PID, log $LOG, stops by itself after $MINUTES minutes"
  grep '^\[train\]' "$LOG" | head -n 6 | cut -c1-200
else
  echo "trainer exited at startup; log $LOG:" >&2
  tail -n 20 "$LOG" >&2
  exit 1
fi
