---
name: rl-train
description: Runs an autonomous, time-boxed MuZero reinforcement learning training campaign for a board game in this repo (othello, wall_go_v1, wall_go_v2, chess). It verifies the GPU, build, tests and training components; trains with checkpoints, snapshots and Elo evaluation under data/ for 8 hours by default; and when progress stalls, changes the recipe itself (hyperparameters, model size, architecture, reward or rule bugs, search or training algorithm, ideas from recent papers) without asking the user. Use when the user types /rl-train or asks to "train an agent for othello", "run RL training on chess overnight", or "keep training wall go and make it stronger". Do NOT use for one-off questions about training, for only reading the status of a run (run scripts/muzero_torch_monitor.sh), or for code changes that do not come with a training campaign.
argument-hint: "[what to train + extra specs, e.g. \"wall go v2 for 4 hours, beat rollout_1000\"]"
disable-model-invocation: true
---

# rl-train: autonomous MuZero training campaign

Request: **$ARGUMENTS**

## Ground rules (read first)

1. **Autonomous after preflight.** Once the first real training segment is launched, never ask the user anything and never wait for approval. Make the call yourself and write down why. The only questions allowed are during preflight, and only for blockers you cannot fix (no GPU, or a game that cannot be inferred from the request).
2. **The run journal is your memory.** Keep `DATA_DIR/rl_train_journal.md` (template below) current after every decision. After a context compaction, a crash or a new session, read the journal first and continue from it; never start over.
3. **The trainer always has a deadline.** Every segment is launched with `--max-minutes` set to the minutes left until the journal's deadline, so training stops on time even if this session dies.
4. **Never lose the best model.** Never delete snapshots, checkpoints or data dirs. Changes that cannot resume go to a new data dir. The journal always names the incumbent best snapshot.
5. **Stop on request.** If the user says stop at any point, run `scripts/stop.sh DATA_DIR`, then write the final report.
6. **Spend time where it pays.** While a segment trains, prepare and unit-test the next change on the side, so it is ready the moment a plateau is confirmed. Do not restart training for a change that the remaining time cannot pay back (see the time rules in the playbook).

`SK` below means `.claude/skills/rl-train/scripts` (run from the repo root). The repo's monitor is `scripts/muzero_torch_monitor.sh`.

## Step 1: Parse the request

From `$ARGUMENTS`, work out these values and use the defaults for anything not given:

| field | default |
|-------|---------|
| game | required; one of the `build/bin/*_muzero_torch_train` binaries (othello, wall_go_v1, wall_go_v2, chess) |
| duration | 480 minutes of training, counted from the first real launch (setup time is reported separately) |
| data dir | `data/<game>_muzero_torch`; resume if it holds a checkpoint, unless the request says from scratch |
| goal | keep raising the Elo of new snapshots and their scores against the fixed baselines |
| extra trainer options | anything in the request that maps to a trainer flag (`build/bin/<game>_muzero_torch_train --help`) |
| allowed changes | everything in the playbook, unless the request rules some out |

Examples:
- `othello` → othello, 8 h, resume `data/othello_muzero_torch`.
- `wall go v2 for 3 hours from scratch, bigger model` → wall_go_v2, 180 min, new data dir `data/wall_go_v2_muzero_torch_<yyyymmdd>`, start at `--dims 256 --heads 8`.
- `chess, fide rules, don't touch the game code` → chess with `--rules fide`, 8 h; reward/rule fixes are off limits and only get noted in the report.

If the game has no LibTorch trainer (for example connectx), building one is part of setup. Follow `src/app/wall_go_v2_muzero_torch_train.cpp`: it needs a `MuZeroGame`, an `Encoder`, encoder tests and a CMake target.

## Step 2: Preflight (gate: every FAIL fixed)

Run these checks in order. Fix what you can, then rerun until preflight passes.

1. `git status --short`: note any uncommitted work in the journal, and do not discard it.
2. Build with limited parallelism, since a full parallel build can be OOM-killed: `cmake --build build --parallel 4`. It must finish with no errors.
3. Tests: `ctest --test-dir build --output-on-failure`. Every test must pass. If one fails, fix it (or the code it tests) before training, because a broken game or encoder wastes the whole run.
4. `bash SK/preflight.sh <game> --data-dir <DATA_DIR>`. It checks the trainer binary, whether LibTorch has CUDA (`build/bin/torch_info`), `nvidia-smi` health and free memory, other trainers on the GPU, disk space, RAM, the monitor script, and the data dir's resume state.
   - `FAIL: LibTorch built without CUDA` or `nvidia-smi missing`: stop and tell the user. Do not train on CPU: a CPU run finished 0 self-play games in 30 seconds. The fix is a CUDA LibTorch at `~/.local/libtorch` (or `-DTORCH_ROOT=...`) plus the CUDA toolkit (`nvcc`), then `make rebuild`. Pass `--allow-cpu` only if the request explicitly asks for CPU.
   - `FAIL: another trainer is using this data dir`: if it is a run of yours from an earlier session (the journal says so), adopt it instead of starting a second one.
5. **Smoke test** (about 5 minutes, scratch data dir, nothing kept):
   ```sh
   bash SK/launch.sh <game> data/rltrain-smoke 4 --no-resume --min-replay 2000 --snapshot-interval 200 --checkpoint-interval 200 --eval-games 8 --eval-baseline-games 4
   ```
   Then read the log and `train_log.csv`. It passes only if: the device line says `cuda`; `games` and `step` both rise above 0; a `snapshots/step_*.pt` file appears; there is an `[eval]` line; and there is no `nan`, `error` or `terminate`. If the trainer is still alive 5 minutes after its limit, run `SK/stop.sh` on it and note the slow shutdown in the journal. Delete `data/rltrain-smoke` afterwards.

Write the preflight results into the journal. **The clock starts now:** deadline = launch time + duration, stored as an absolute time (`date -d '+480 min' '+%F %T'`).

## Step 3: Launch a segment

```sh
bash SK/launch.sh <game> <DATA_DIR> <minutes left until deadline> [trainer options]
```
The script runs the trainer detached (it survives this session), logs to `DATA_DIR/run_<timestamp>.log` and writes `DATA_DIR/trainer.pid`. Before the first launch, set these:
- `--max-steps 100000000` so the run cannot stop early at the default step cap.
- `--lr-decay-steps` near the number of steps expected by the deadline. Estimate it from the first 20-30 minutes of `train_log.csv`, and adjust it at the next relaunch if it is off by more than 30%.
- `--snapshot-interval` so that a snapshot (and its evaluation) comes about every 20-40 minutes.

## Step 4: Monitor and decide (loop until the deadline)

1. Load the `Monitor` tool (ToolSearch `select:Monitor`) and arm it with `bash SK/watch.sh <DATA_DIR>`, `timeout_ms: 1800000`. It emits `[eval]` results, error lines, `LOW MEMORY`, `TRAINER STALLED` and `TRAINER EXITED`. On `LOW MEMORY`, stop whatever side job (build, arena) is using the memory; on `TRAINER STALLED`, check memory and the GPU, then stop.sh and relaunch. Re-arm it every time it expires.
2. At every snapshot evaluation, and at least every 30 minutes, run `scripts/muzero_torch_monitor.sh <DATA_DIR>` and classify the run:
   - **improving**: a new best Elo, or baseline scores rising. Keep the recipe, and keep preparing the next idea on the side.
   - **unhealthy**: NaN or diverging loss, a crash, GPU out-of-memory, or `TRAINER EXITED` before the deadline. Act now (playbook section 1).
   - **plateau**: see the playbook's definition. Choose the next change with the playbook's ladder and time rules.
   - **regressing**: Elo more than 100 below the best for 2 snapshots in a row. Revert to the best snapshot (playbook section 5), then change the recipe.
3. To apply a change: if it touches code, build and test it in `build/exp` without touching the running binary, with at most 2 compile jobs and the compiler first in line for the OOM killer: `choom -n 1000 -- nice make BUILD_DIR=build/exp JOBS=2`, then ctest there. **Never build uncapped while a trainer runs**: on 2026-12-08 a build with one job per core (about 1.4 GB each) next to the trainer exhausted the 16 GB WSL VM, froze the trainer, and the OOM killer took WSL down. Commit it on branch `rl-train/<game>-<yyyymmdd>`. Then run `bash SK/stop.sh <DATA_DIR>`, switch the binary over, and relaunch with the minutes left. Record the change, why you made it, its cost and the result to expect in the journal **before** relaunching.
4. Judge every change against the incumbent. After the change has had a fair test (at least 2 snapshots, or 45 minutes), mark it kept or reverted in the journal.

For diagnosis signals, the escalation ladder, the levers this repo offers (with their flags) and the time rules, see [references/improvement-playbook.md](references/improvement-playbook.md). Read it at the first plateau, or earlier if the run is unhealthy.

## Step 5: Finish

At the deadline, the trainer stops by itself (wait for `TRAINER EXITED`; if it hangs for more than 10 minutes, run `SK/stop.sh`). If the user said stop, run `SK/stop.sh` right away. Then:
1. Run the monitor one last time. Identify the best snapshot by Elo and its baseline results, and record them.
2. If the game has an arena (`othello_muzero_torch_arena`), score the best snapshot against the start-of-run model and the fixed baselines.
3. Commit any code changes on the campaign branch, with tests passing. Push only if the request asked for it.
4. Report, in chat and in the journal:
   - training time and setup time;
   - steps and games;
   - Elo and baseline scores at the start, at the end, and per hour (chart them with `mcp__easel__chart` if it is available);
   - the path of the best snapshot;
   - every change tried, whether it was kept or reverted, and the evidence;
   - unresolved problems;
   - the 2-3 most promising next steps.

## Journal template (`DATA_DIR/rl_train_journal.md`)

```markdown
# rl-train journal: <game>
request: <verbatim $ARGUMENTS>
started: <time>   deadline: <absolute time>   data dir: <path>   branch: <name or none>
incumbent best: <snapshot path>, Elo <x>, baselines <w-d-l ...>

## Preflight
<checks and results, fixes made>

## Segments
| # | start | options / binary | ended by | steps | best Elo |

## Experiments
| # | change | why (evidence) | cost | expected | result | kept? |

## Notes
<observations, hypotheses, the next idea being prepared>
```

## Additional resources
- [references/improvement-playbook.md](references/improvement-playbook.md): plateau definition, diagnosis table, escalation ladder, repo levers and flags, reward-hacking checks, research workflow, time rules, reverting.
- Repo background: the `README.md` sections "MuZero on LibTorch", "Checking that training improves" and "Hyperparameter search" (lessons from earlier tuning runs).
