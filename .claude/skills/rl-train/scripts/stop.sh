#!/usr/bin/env bash
# Stops the trainer of DATA_DIR gracefully: SIGINT makes it finish current work
# and save a checkpoint. Waits up to WAIT seconds (default 900), then sends a
# second SIGINT, which quits at once (the last periodic checkpoint remains).
#
#   stop.sh DATA_DIR [WAIT]
set -uo pipefail

[[ $# -ge 1 ]] || { sed -n '2,7p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
DIR="$1"; WAIT="${2:-900}"
cd "$(git rev-parse --show-toplevel)"
[[ -f "$DIR/trainer.pid" ]] || { echo "no $DIR/trainer.pid"; exit 0; }
PID="$(cat "$DIR/trainer.pid")"
kill -0 "$PID" 2>/dev/null || { echo "trainer $PID is not running"; exit 0; }
kill -INT "$PID"
for ((i = 0; i < WAIT; i += 5)); do
  kill -0 "$PID" 2>/dev/null || { echo "trainer $PID stopped after ${i}s"; tail -n 3 "$(ls -t "$DIR"/run_*.log | head -n 1)"; exit 0; }
  sleep 5
done
echo "trainer $PID still running after ${WAIT}s: sending a second SIGINT (quit now)"
kill -INT "$PID" 2>/dev/null
sleep 10
if kill -0 "$PID" 2>/dev/null; then echo "still alive, SIGKILL"; kill -KILL "$PID"; fi
exit 0
