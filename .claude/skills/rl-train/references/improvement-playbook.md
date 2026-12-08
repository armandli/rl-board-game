# Improvement playbook

How to tell whether a run is improving, what to change when it is not, and whether the time left justifies the change. Every lever below exists in this repo today unless it says "code change".

## Contents
1. Diagnosis: what the numbers mean
2. Plateau definition
3. Time rules: change now or keep training
4. Escalation ladder (cheapest first)
5. Reverting to the best snapshot
6. Reward hacking and rule bugs
7. Research-driven changes
8. Worked examples

---

## 1. Diagnosis: what the numbers mean

Sources: `scripts/muzero_torch_monitor.sh DATA_DIR` (hour blocks of `train_log.csv`, Elo, baseline w-d-l), the run log (`[train]` lines every 30 s, `[eval]` per snapshot), and `eval/ratings.csv` / `eval/results.csv`. The random player is Elo 0; the fixed baselines (random, `mcts_rollout_1000`, and `alphabeta_4` for othello) make the ratings comparable across runs and data dirs.

| signal | likely meaning | action |
|--------|----------------|--------|
| `loss` NaN or rising fast, `grad_norm` exploding | instability | relaunch from the last checkpoint with lower `--lr` / `--muon-lr` (÷2), keep `--grad-clip 1`; if repeated, `--optimizer adamw` |
| `TRAINER EXITED` early, CUDA OOM in log | memory | lower `--batch-size` or `--inference-max-batch`, set `--latent-pool -1`; on WSL2 stay well under GPU memory (paging slows training 40×) |
| `lwait` (learner_wait_fraction) high, > 0.5 | the learner waits for self-play | more `--actors` / `--games-per-actor`, fewer `--simulations`, lower `--sample-reuse` |
| `lwait` near 0 and games/s low | self-play waits for the learner (the default balance) | fine; to get more data per step, lower `--sample-reuse` or use a smaller model |
| `nn/s` far below the README table for the model size | GPU underused or contended | check `nvidia-smi` for other processes; raise `--inference-max-batch` / `--games-per-actor` |
| value loss stuck near the outcome entropy (~0.8 per unroll step) in the first hours | normal: early games are coin flips | wait; not a plateau by itself |
| policy loss falls, Elo flat | the policy fits targets from a search that is not getting stronger | more `--simulations`, reanalyze, check the value head (bootstrapped targets) |
| train loss keeps falling, Elo falls | overfitting a stale replay buffer | smaller `--replay-capacity`, lower `--sample-reuse` |
| loss flat, Elo flat, model small | capacity limit | grow the model (section 4, rung 3) |
| draws or game lengths drift to extremes, Elo jumps against one baseline only | exploiting something | section 6 |

The evaluation noise is about ±40 Elo with the default 64 games. Do not react to a single snapshot.

## 2. Plateau definition

A run is on a plateau when **all** of these hold:
- it is past its warm-up: the replay buffer is full (`replay_positions` ≥ `--replay-capacity`), or 90 minutes have passed;
- none of the last 3 snapshots set a new best Elo by more than 40 points, and at least 60 minutes have passed since the last best;
- the baseline scores of those snapshots are flat or falling;
- the hour blocks of the monitor show no clear downward trend in `loss`.

Rising scores against baselines with a flat Elo still count as improving: the gauntlet of older snapshots grows harder as the model improves.

## 3. Time rules: change now or keep training

Let `T` be the time left until the deadline.

- **Whether to stop for a change:** stop only when the expected gain over the remaining time beats simply continuing. A change that discards progress (a new data dir, new dims) needs strong evidence and `T` ≥ 4 h, or ≥ 50% of the budget. Earlier tuning showed that a 10M model trained from scratch was far behind after 20 minutes.
- **T > 4 h:** any rung is allowed, including fresh-start changes (width, architecture code, rule fixes, a new algorithm) when the evidence points there.
- **1 h < T ≤ 4 h:** prefer changes that resume from the checkpoint: hyperparameters, loss weights, search budget, the lr schedule, and `muzero_torch_grow` (deeper with the same strength).
- **T ≤ 1 h:** no restarts. Only knob changes that need no new data. Use the time for the final evaluation and the report.
- **Cost of a relaunch:** about 2-5 minutes (checkpoint, reload, replay reload) plus the warm-up of the changed recipe. Batch several resume-compatible knob changes into one relaunch when they address the same symptom.
- **While waiting:** read games, inspect the data, look up research, and write and test the next change in `build/exp`. A change should be ready before the plateau is confirmed.

## 4. Escalation ladder (cheapest first)

Go up one rung at a time, unless the diagnosis points straight at a higher rung.

**Rung 0: health and throughput** (resume-compatible). Fix the problems from section 1 first; a faster pipeline is free improvement.

**Rung 1: schedule and data** (resume-compatible)
- `--lr-decay-steps`: match it to the steps expected by the deadline. A decay that ends too early freezes learning; one that ends too late never anneals.
- Replay window: `--replay-capacity` (200k won earlier tuning; a long window trains on near-random early games). Late in a long run, a larger window can reduce overfitting once the early games have been flushed out.
- `--sample-reuse` (4 is the default), `--reanalyze-actors` and `--reanalyze-positions` (fresher policy targets).

**Rung 2: search and targets** (resume-compatible)
- `--simulations` / `--fast-simulations` / `--full-search-prob`: more search per move beat more games in earlier tuning.
- `--value-horizon N`: bootstrapped value targets hurt early training, but can help late once the value head is good. Try 10-30 only after the value loss has clearly dropped.
- Loss weights: `--value-weight`, `--consistency-weight`, `--reconstruction-weight`, `--ownership-weight` (keep 0 for chess), `--unroll-steps`.
- `--root gumbel|puct` (`--max-considered-actions`, `--puct-c`, Dirichlet noise for puct).

**Rung 3: model capacity**
- Deeper with the same strength: copy the best checkpoint model, then `build/bin/muzero_torch_grow in.pt out.pt --repr-layers N --dyn-layers N --pred-layers N`. Put the result in a new data dir as `checkpoint/model.pt` with a copy of `checkpoint/learner.txt`, copy `experience/` to keep the replay data, and launch with the new layer counts. The optimizer state restarts, so use a short warm-up.
- Wider (`--dims`, `--heads`) cannot resume. It means a new data dir and a fresh start, so only take it when T > 4 h.
- Measured sizes, speeds and memory use are in the README table. A bigger model gives fewer steps per hour; that pays off only in long runs.

**Rung 4: algorithm and architecture** (code change; usually a fresh start)
- Examples: a new auxiliary target, a change to the dynamics or value head, a new search improvement, a different replay prioritization, or a different value target (TD(λ) instead of an n-step horizon).
- Implement on the campaign branch with unit tests, then build and test in `build/exp`. Check it in a short side run before committing the main run to it, if the GPU can be spared (otherwise, use one segment as the test, then decide).

**Rung 5: reward and rules** (section 6). Take this rung first whenever signs of exploitation show up.

## 5. Reverting to the best snapshot

Snapshots (`snapshots/step_*.pt`) hold model weights only. To continue from one:
1. Make a new data dir, `D2`.
2. Copy the snapshot to `D2/checkpoint/model.pt`, and write its step into `D2/checkpoint/learner.txt` (copy the original `learner.txt`, then set the step).
   Write `D2/checkpoint/loop.txt` as step × batch size / sample reuse (for example 36000 × 256 / 4 = 2304000). Do **not** copy the original `loop.txt`: it counts the positions played up to the later step, and the sample-ratio throttle then pauses self-play until the learner catches up, so the run trains on stale replay only (`games 0`, `nn 0 pos/s` in the log). Check the first progress lines for rising `games`.
3. Optionally copy `experience/` to keep the replay data.
4. Launch on `D2`. The optimizer restarts, so give it a warm-up (`--warmup-steps 500`).
5. Record `D2` and its parent in the journal. Its new snapshots are rated against `D2`'s own history only, so compare across data dirs with baseline scores (and the othello arena).

## 6. Reward hacking and rule bugs

In these games the only reward is the game outcome, so "reward hacking" means exploiting a rule or scoring bug, or a degenerate ending. Signs to look for:
- games that end much earlier or later than expected; many draws, passes, repetitions, or games stopped by a length cap;
- a large score against one baseline that does not carry over to the others;
- sudden Elo jumps together with changes in game length.

Checks:
- Watch actual games: `build/bin/wall_go_v2_bench --show`, the othello play app, or replay positions from `experience/`. Look at how games end.
- Re-read the game's `outcome()` and its terminal checks against the rules. Write a test that reproduces the suspected exploit.
- Fix it in the game or encoder code, with tests. A rule fix invalidates the replay data and the old ratings, so start a new data dir (initialized from the best snapshot if the fix is small), and say so in the report. Skip the fix if the request said the game code is off limits, and report it instead.

## 7. Research-driven changes

1. State the symptom first (for example "value head too weak", "sample efficiency", or "policy collapse").
2. Search with WebSearch (and the web-fetch agent for papers) for recent work on that symptom in MuZero, AlphaZero or EfficientZero-style training. Good starting points: EfficientZero V2, Gumbel MuZero, KataGo's training tricks (playout cap randomization, auxiliary targets), ReZero and reanalyze efficiency, Muon optimizer results, and transformer value/policy heads for board games.
3. Check what the repo already does (README "MuZero on LibTorch": Gumbel root, reanalyze, consistency, ownership, Muon, playout caps through `--full-search-prob`). Do not re-implement what already exists.
4. Pick the idea with the best expected gain for its implementation cost and T. Cite the paper in the journal, and note why it should help here.
5. Implement it behind a trainer flag (defaulting to the old behaviour) with unit tests, so both recipes stay comparable.

## 8. Worked examples

**A. Othello, 8 h, resumed at Elo ~900.** Hours 0-2 improve. At 2.5 h, there is no new best in 3 snapshots, losses are flat, `lwait` is 0.05, and the model is d192 4/3/1. T = 5.5 h. Decision: rung 3, grow to 6/4/2 with `muzero_torch_grow` (keeps strength, resumes). The next idea gets prepared meanwhile: `--value-horizon 20` once the grown model settles. Result: new best after 1 h; kept.

**B. Wall Go v2, from scratch, 3 h.** At 40 minutes, `TRAINER EXITED` with CUDA OOM during evaluation. Rung 0: relaunch with `--inference-max-batch 2048 --latent-pool -1`. No experiment row, but a note in the segment table.

**C. Chess, 8 h.** At 3 h, Elo against the gauntlet rises while the score against the random baseline drops, and the draw rate goes from 30% to 85%, almost all by repetition. Section 6: the agent farms repetition draws against stronger snapshots. With T = 5 h, add a small draw penalty option (code change, flag, tests) or switch to `--rules fide`, start a new data dir from the best snapshot, and explain in the report.
