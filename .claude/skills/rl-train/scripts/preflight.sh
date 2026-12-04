#!/usr/bin/env bash
# Preflight for an rl-train campaign: checks that a GPU training run of GAME can
# start. Prints PASS / WARN / FAIL lines and exits 1 if anything FAILs.
#
#   preflight.sh GAME [--data-dir DIR] [--allow-cpu]
#
# GAME names build/bin/GAME_muzero_torch_train (othello, wall_go_v1, wall_go_v2,
# chess). Build and unit tests are separate steps (see SKILL.md).
set -uo pipefail

[[ $# -ge 1 ]] || { sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'; exit 2; }
GAME="$1"; shift
DIR=""
ALLOW_CPU=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)  DIR="$2"; shift 2 ;;
    --allow-cpu) ALLOW_CPU=1; shift ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done

ROOT="$(git rev-parse --show-toplevel 2>/dev/null)" || { echo "FAIL: not inside the repo"; exit 1; }
cd "$ROOT"
DIR="${DIR:-data/${GAME}_muzero_torch}"
fails=0
pass(){ echo "PASS: $*"; }
warn(){ echo "WARN: $*"; }
fail(){ echo "FAIL: $*"; fails=$((fails + 1)); }

# trainer binary
BIN="build/bin/${GAME}_muzero_torch_train"
if [[ -x "$BIN" ]]; then
  if "$BIN" --print-config > /dev/null 2>&1; then pass "trainer $BIN"; else fail "trainer $BIN does not run (--print-config failed)"; fi
else
  fail "no trainer $BIN; available: $(ls build/bin 2>/dev/null | grep _muzero_torch_train | tr '\n' ' ')"
fi

# LibTorch device
if [[ -x build/bin/torch_info ]]; then
  info="$(build/bin/torch_info 2>&1)"
  if grep -q "CUDA available: yes" <<< "$info"; then
    pass "LibTorch CUDA: $(grep -m1 'devices' <<< "$info")"
  elif [[ $ALLOW_CPU -eq 1 ]]; then
    warn "LibTorch has no CUDA, training on CPU as requested (expect almost no progress)"
  else
    fail "LibTorch built without CUDA or no CUDA device ($(tr '\n' ' ' <<< "$info")); install a CUDA LibTorch (~/.local/libtorch or -DTORCH_ROOT) and the CUDA toolkit, then make rebuild"
  fi
else
  fail "build/bin/torch_info missing; build first"
fi

# GPU health
if command -v nvidia-smi > /dev/null; then
  if gpu="$(nvidia-smi --query-gpu=name,memory.total,memory.used,temperature.gpu,utilization.gpu --format=csv,noheader 2>&1)"; then
    pass "GPU: $gpu"
    apps="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)"
    [[ -n "$apps" ]] && warn "other processes on the GPU: $(tr '\n' ';' <<< "$apps")"
  else
    fail "nvidia-smi error: $gpu"
  fi
elif [[ $ALLOW_CPU -eq 1 ]]; then
  warn "nvidia-smi missing (CPU run)"
else
  fail "nvidia-smi missing: no NVIDIA driver"
fi

# other trainers
# skip shells whose command text merely mentions a trainer
others="$(pgrep -af -- 'bin/[a-z0-9_]+_muzero_torch_train( |$)' | grep -vE '^[0-9]+ (/usr)?(/bin/)?(ba|z)?sh ' || true)"
if [[ -n "$others" ]]; then
  if grep -q -- "$(basename "$DIR")" <<< "$others"; then
    fail "another trainer is using this data dir: $others"
  else
    warn "other trainers running (they share the GPU): $others"
  fi
else
  pass "no other trainer running"
fi

# disk and memory
mkdir -p "$(dirname "$DIR")"
free_gb=$(df -BG --output=avail "$(dirname "$DIR")" | tail -n 1 | tr -dc '0-9')
if (( free_gb < 5 )); then fail "only ${free_gb} GB free for $DIR"
elif (( free_gb < 20 )); then warn "${free_gb} GB free for $DIR (snapshots and replay data grow)"
else pass "${free_gb} GB free disk"; fi
mem_gb=$(free -g | awk '/^Mem:/ { print $7 }')
if (( mem_gb < 4 )); then fail "only ${mem_gb} GB RAM available"
elif (( mem_gb < 8 )); then warn "${mem_gb} GB RAM available"
else pass "${mem_gb} GB RAM available, $(nproc) CPU threads"; fi

# monitoring
if [[ -x scripts/muzero_torch_monitor.sh ]]; then pass "monitor scripts/muzero_torch_monitor.sh"; else fail "scripts/muzero_torch_monitor.sh missing or not executable"; fi

# data dir state
if [[ -f "$DIR/checkpoint/learner.txt" ]]; then
  snaps=$(ls "$DIR"/snapshots/step_*.pt 2>/dev/null | wc -l)
  best=$(grep '^step_' "$DIR/eval/ratings.csv" 2>/dev/null | sort -t, -k2 -g | tail -n 1)
  pass "$DIR resumes: learner $(head -c 80 "$DIR/checkpoint/learner.txt" | tr '\n' ' '), $snaps snapshots, best ${best:-none}"
  [[ -f "$DIR/rl_train_journal.md" ]] && warn "$DIR has an rl-train journal: read it and continue that campaign"
elif [[ -d "$DIR" ]]; then
  warn "$DIR exists without a checkpoint: training starts from scratch there"
else
  pass "$DIR is new: training starts from scratch"
fi

echo "preflight: $fails failure(s)"
(( fails == 0 ))
