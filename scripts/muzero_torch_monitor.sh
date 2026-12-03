#!/usr/bin/env bash
# Status of a *_muzero_torch_train run, for any game: whether the trainer is
# alive, the latest progress line, losses averaged over windows of train_log.csv,
# and the in-run evaluation (Elo of the latest snapshots and their baseline
# results).
#
#   scripts/muzero_torch_monitor.sh DATA_DIR [--window 300] [--snapshots 8]
#
# --window is the number of train_log.csv rows per averaged block (a row is
# written every --log-interval seconds, 30 by default, so 120 rows is 1 hour).
set -euo pipefail

[[ $# -ge 1 ]] || { sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
DIR="$1"; shift
WINDOW=120
SNAPSHOTS=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --window)    WINDOW="$2"; shift 2 ;;
    --snapshots) SNAPSHOTS="$2"; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

LOG=$(ls -t "$DIR"/run_*.log 2>/dev/null | head -n 1 || true)
pids=$(pgrep -f "muzero_torch_train .*$(basename "$DIR")" || true)
echo "=== $(date '+%F %T') $DIR"
if [[ -n "$pids" ]]; then echo "trainer running: pid $pids"; else echo "trainer NOT running"; fi
[[ -n "$LOG" ]] && { echo "log $LOG"; grep '^\[train\] ' "$LOG" | tail -n 1 | cut -c1-260; }
grep -iE 'error|exception|nan|abort|segfault' "${LOG:-/dev/null}" | tail -n 3 || true

CSV="$DIR/train_log.csv"
if [[ -f "$CSV" ]]; then
  echo "--- train_log.csv, mean over blocks of $WINDOW rows"
  awk -F, -v w="$WINDOW" '
    NR == 1 { next }
    { i = int((NR - 2) / w); n[i]++; st[i] = $2; h[i] = $1 / 3600
      for (c = 7; c <= 15; c++) s[i, c] += $c; pos[i] = $4; ip[i] += $16; lw[i] += $18 }
    END {
      printf "%6s %8s %8s %6s %6s %6s %6s %6s %6s %8s %7s %5s\n", "hours", "step", "pos", "loss", "pol", "val", "rew", "cons", "rec", "lr", "nn/s", "lwait"
      for (k = 0; k in n; k++)
        printf "%6.2f %8d %8d %6.3f %6.3f %6.3f %6.3f %6.3f %6.3f %8.2e %7.0f %5.2f\n", h[k], st[k], pos[k],
               s[k, 7] / n[k], s[k, 8] / n[k], s[k, 9] / n[k], s[k, 10] / n[k], s[k, 11] / n[k], s[k, 12] / n[k],
               s[k, 15] / n[k], ip[k] / n[k], lw[k] / n[k]
    }' "$CSV"
fi

if [[ -f "$DIR/eval/ratings.csv" ]]; then
  echo "--- Elo (baselines, then the last $SNAPSHOTS snapshots and the best)"
  grep -v '^step_\|^player' "$DIR/eval/ratings.csv" | tr '\n' ' '; echo
  grep '^step_' "$DIR/eval/ratings.csv" | tail -n "$SNAPSHOTS" | tr '\n' ' '; echo
  echo "best: $(grep '^step_' "$DIR/eval/ratings.csv" | sort -t, -k2 -g | tail -n 3 | tr '\n' ' ')"
  echo "--- baseline results of the last $SNAPSHOTS snapshots (w-d-l)"
  awk -F, 'NR > 1 && $2 !~ /^step_/ { r[$1] = r[$1] sprintf(" %s %d-%d-%d", $2, $3, $4, $5); if (!($1 in o)) { o[$1] = ++n; k[n] = $1 } }
           END { for (i = 1; i <= n; i++) print k[i] ":" r[k[i]] }' "$DIR/eval/results.csv" | tail -n "$SNAPSHOTS"
fi
