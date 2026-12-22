# rl-board-game
RL board game environment

## Model based reinforcement learning (MuZero)

`othello_mcgs_selfplay_train` trains an othello player with MuZero: a learned
model (representation, dynamics, prediction) searched by Monte-Carlo graph
search, trained on its own self-play games. It needs MLX.

```sh
make
build/bin/othello_mcgs_selfplay_train                 # train, resuming from data/
build/bin/othello_mcgs_selfplay_train --print-config  # every option with its default
build/bin/othello_mcgs_selfplay_train --config my.toml --simulations 128
```

Ctrl-C stops after saving a checkpoint; the next run resumes from it.
Everything is written under `--data-dir` (default `data/`):

| path | contents |
|------|----------|
| `experience/games_*.bin` | every self-play game; reloaded into the replay buffer on resume |
| `checkpoint/` | model, optimizer state, step and data counters |
| `snapshots/step_*.safetensors` | model snapshots, one every `--snapshot-interval` steps |
| `eval/results.csv`, `eval/ratings.csv` | snapshot matches and Elo ratings (random player = 0) |
| `train_log.csv` | losses and throughput over time |
| `config.toml` | the options of the last run |

Progress shows up as `[eval]` lines: every snapshot plays older snapshots,
the random player and a UCT random playout baseline, and all results are
refit into Elo ratings. Rising Elo, and a growing score against the fixed
`mcts_rollout` baseline, mean the model keeps improving.

### Components

Each component is an interface with a first implementation that can be
swapped out:

| directory | interface | implementation |
|-----------|-----------|----------------|
| `game/` | `MuZeroGame` concept | `OthelloBitboard`: bitboard othello for fast search; `Chess`: bitboard chess, see [Chess](#chess) |
| `encoder/` | `Encoder<Game>`: state to token features, board symmetries | `OthelloEncoder`: a token per square, side-to-move relative, 8 symmetries; `ChessEncoder` |
| `model/` | `MuZeroModel`: represent, dynamics, predict + auxiliary heads | `TransformerMuZero`: pre-norm transformer (RMSNorm, SwiGLU, fused attention) over board tokens |
| `search/` | `Search<Game>`, `Inference` | `MCGS`: Monte-Carlo graph search on the learned model with a Gumbel MuZero or PUCT root |
| `selfplay/` | | `SelfPlayActor`, `ReanalyzeActor`, `InferenceServer` batching all actors on the GPU |
| `experience/` | `ReplayBuffer`, `ExperienceStore` | `FifoReplayBuffer` (uniform over recent positions), `BinaryExperienceStore` |
| `training/` | `Learner` | `MuZeroLearner`, `BatchBuilder`, `TrainingLoop` running everything in parallel |
| `evaluation/` | `Agent<Game>`, `Evaluator` | `NetworkAgent`, `RolloutMCTSAgent`, `RandomAgent`, `SnapshotEvaluator` with Elo |

Techniques, by source:

- MuZero (Schrittwieser et al. 2020): learned latent model, K = 5 step unroll
  training, gradient halving into the dynamics, Reanalyse (MuZero Unplugged)
- EfficientZero (Ye et al. 2021): SimSiam consistency loss between the unrolled
  latent and the encoded real next state
- Scholz et al. 2021: reconstruction of the board from every latent
- Gumbel MuZero (Danihelka et al. 2022): policy improvement that works with
  few simulations
- Monte-Carlo graph search (Czech et al. 2020; KataGo's formulation): the real
  rules detect transpositions so each position is evaluated once
- KataGo (Wu 2019): playout cap randomization, final ownership auxiliary target
- Muon optimizer for the transformer's weight matrices, bfloat16 training,
  float16 inference

The learner and self-play share the GPU at a fixed ratio
(`--sample-reuse` training samples per self-play position): whichever side
gets ahead waits, so the same settings balance any machine. Thread counts
default to the number of cores.

## MuZero on LibTorch (CUDA)

The same pipeline with a LibTorch model, sized for one consumer GPU (tuned on
an RTX 5080 laptop GPU, 16 GB, with a 24 thread CPU). The search, self-play,
replay, batching and evaluation code is shared with the MLX version; the
framework sits behind `TrainingBackend` (`src/training/training_backend.h`).

```sh
make
build/bin/othello_muzero_torch_train                       # train, resuming from data/othello_muzero_torch
build/bin/othello_muzero_torch_train --max-minutes 480     # stop after 8 hours (checkpoint + final model)
build/bin/othello_muzero_torch_train --print-config        # every option with its default
build/bin/othello_muzero_torch_play                        # play the final model
build/bin/othello_muzero_torch_play -m data/othello_muzero_torch/snapshots/step_00020000.pt -s 800 -c white
```

Ctrl-C stops after saving a checkpoint, and the next run resumes from it.
Along with the files listed above, a run writes `snapshots/step_*.pt` and
`final_model.pt` (the weights at the end of the last run).

### Playing

`othello_muzero_torch_play` is a full screen terminal app. Click a square to
place a disc (arrow keys + Enter work too), `u` undoes your last move, `n`
starts a new game, `s` swaps colors, `h` toggles legal move hints, `q` quits.
The model searches on a background thread with `--simulations` (default
256) and shows its winning chances after each move. Passes are automatic,
because othello only allows passing when there is no legal placement.

### Checking that training improves

Every snapshot is rated while training (`[eval]` lines, `eval/ratings.csv`)
against older snapshots, the random player, `mcts_rollout_1000` (UCT with
random playouts) and `alphabeta_4`, a classic engine (negamax alpha-beta,
square table + mobility + corners, exact in the last 8 empties). Two fixed
baselines that know nothing learned make the ratings meaningful across runs.
For a less noisy check, rate snapshots on a fixed yardstick:

```sh
build/bin/othello_muzero_torch_arena --snapshots data/othello_muzero_torch/snapshots --every 5 \
  --opponent alphabeta:2,alphabeta:4,rollout:1000 --games 200 --csv progress.csv
build/bin/othello_muzero_torch_arena --model new.pt --opponent model:old.pt --games 400
```

The arena plays color-swapped pairs from the same random openings for every
model, so scores compare across snapshots and runs.

### Model

`TransformerMuZero` (`src/libtorch/`) uses a game state embedding of 64 board
tokens. Each token is a learned embedding of the square's class (empty, own,
opponent; side-to-move relative), plus a projection of its other features
(legal placement), plus a learned position embedding. Representation,
dynamics and prediction are pre-norm transformers (fused RMSNorm, SwiGLU,
`scaled_dot_product_attention`). The dynamics prepends an action token and
marks the played square. The default is 192 dims, 6 heads, 4/3/1 blocks
(3.8M parameters). `--dims 256 --heads 8 --repr-layers 6 --dyn-layers 4
--pred-layers 2` (10M) also fits in 16 GB at batch 256.

Throughput on the RTX 5080 laptop GPU (`othello_muzero_torch_bench`):

| model | parameters | inference (positions/s) | training (samples/s, K = 5) | training memory, batch 256 |
|-------|-----------:|------------------------:|----------------------------:|---------------------------:|
| d256, 6/4/2 | 10.0M | 50k | 1.2k | 8.5 GB |
| d192, 6/4/2 | 5.5M | 78k | 1.5k | 6.3 GB |
| d192, 4/3/1 | 3.8M | 117k | 2.2k | 4.5 GB |
| d128, 6/4/1 | 2.3M | 150k | 2.4k | 3.8 GB |

Performance notes:

- Latents stay on the GPU. `ModelInference` keeps them in a ring buffer
  (`--latent-pool`, sized automatically), and the search holds 64-bit
  handles in their place, which it treats as opaque latents. This removed
  32 KB of host copies per evaluation and 8 GB of host RAM.
- Inference and the learner run on separate CUDA streams. Inputs and outputs
  pass through pinned buffers with one synchronization per batch.
- The fused `rms_norm` matters: the composite float32 formula kept float32
  copies of every activation for the backward pass. That pushed training
  past 16 GB, where WSL2 silently pages GPU memory into host RAM and slows
  training 40-fold.
- Learner and self-play share the GPU at the `--sample-reuse` ratio. With
  the defaults the learner is the bottleneck, and self-play waits for it.

### Hyperparameter search

Starting points came from the literature: MiniZero's Othello runs (Wu et al.
2023: batch 1024, 200 simulations for PUCT, Gumbel working with 2-16) and
Pgx's Gumbel AlphaZero (lr 1e-3, 32 simulations). Trials then trained from
scratch at an equal wall clock budget, with in-run evaluation off so every
trial got the same GPU time. Each final model played 100 games against each
fixed opponent in the arena (`scripts/othello_muzero_torch_sweep.sh`,
trial lists in `scripts/sweep_*.txt`). Scores run from 0 to 1.

Stage 1, value targets and learning rate (d192 4/3/1, 15 minutes):

| trial | alphabeta_1 | rollout_1000 | alphabeta_4 |
|-------|------------:|-------------:|------------:|
| value targets from the game result, lr 1e-3 | **0.280** | 0.040 | 0.035 |
| bootstrapped (EfficientZero, horizon 30), lr 1e-3 | 0.040 | 0.010 | 0.010 |
| bootstrapped, lr 3e-4 | 0.100 | 0.000 | 0.000 |

Stage 2, data pipeline and model size (game result targets, 20 minutes):

| trial | steps | games | alphabeta_1 | alphabeta_2 | rollout_1000 | mean |
|-------|------:|------:|------------:|------------:|-------------:|-----:|
| replay window 200k positions | 8616 | 9156 | **0.570** | **0.140** | **0.150** | **0.287** |
| + 32/8 simulations instead of 64/16 | 9333 | 9930 | 0.375 | 0.120 | 0.050 | 0.182 |
| + sample reuse 2 instead of 4 | 7473 | 15895 | 0.285 | 0.100 | 0.150 | 0.178 |
| replay window 1M positions | 8624 | 9158 | 0.255 | 0.040 | 0.000 | 0.098 |
| d256 6/4/2 (10M parameters), window 200k | 4343 | 4574 | 0.080 | 0.010 | 0.000 | 0.030 |

The defaults follow the best trial: d192 4/3/1, game result value targets,
a 200k position replay window, sample reuse 4, 64/16 simulations with full
search probability 0.4, batch 256, Muon 0.02 + AdamW 1e-3. Lessons:

- Bootstrapped value targets hurt early training. They learn from search
  values of a network that cannot evaluate yet.
- A short replay window helps most. A long one keeps training on the
  near-random games of the first minutes.
- More search per move beat more games. Halving the simulations, or the
  training per position, both lost strength.
- The 10M parameter model takes half as many steps in the same time and
  was far behind after 20 minutes. It may catch up in a run of many hours,
  which the search did not test.

Early in training, the value loss stays near the entropy of the outcomes
(about 0.8 per unroll step). That is expected and not a bug: games between
weak players are coin flips until late. An offline check of such a network
calls 84% of the last four positions of held-out games correctly, against
74% for the disc count.

## Chess

`src/game/chess.h` implements chess under the FIDE Laws of Chess: castling,
en passant, promotion to any piece, checkmate, stalemate, the repetition and
move-count draws, and insufficient material.

- `ChessPosition` is the board: 64-bit bitboards with magic bitboard sliders,
  fully legal move generation (pins and checks are resolved while generating,
  no make/test/unmake), copy-make moves of a ~150 byte value, incremental
  Zobrist keys, FEN and UCI move strings.
- `ChessGame<Rules>` is the `MuZeroGame`. The model has one action per token,
  so a move is 2 or 3 actions by the same player: select the piece's square,
  select its destination (castling is the king's two-square move), and for a
  promotion select the piece (actions 64-67). Squares are seen from the side to
  move (ranks mirrored for black).
- `ChessEncoder` has 68 tokens (64 squares from the side to move, 4
  promotion choices) with piece classes, legal actions, phase, attacked
  squares, en passant, castling rights, check, the move clock and repetitions.

A self-play agent cannot claim a draw, so the claimable draws are made
automatic. `Chess` (`CHESS_RULES`) ends the game at threefold repetition and
at the 50 move rule, as engines and AlphaZero do. `ChessFide`
(`CHESS_FIDE_RULES`) ends it only at the automatic FIDE draws, fivefold
repetition and the 75 move rule. `ChessRules::max_plies` can also cap game
length.

```sh
build/bin/chess_perft -d 6                           # perft(6) = 119060324
build/bin/chess_perft --fen "<fen>" -d 5 --divide    # counts per root move, to diff against another engine
build/bin/chess_perft -d 0 -g 20000                  # random games through the MuZero actions
build/bin/chess_muzero_torch_train                   # train, resuming from data/chess_muzero_torch
build/bin/chess_muzero_torch_train --rules fide --print-config
```

On one core, perft runs at 70-150M leaf nodes/s, and random games run at
about 5,000 games/s (1.5M moves/s), with terminal and draw checks after every
move. The trainer's defaults are a starting point and have not been tuned.
It turns the ownership loss off (`--ownership-weight 0`): the final
token classes are recorded from white's side, while black's board tokens are
mirrored.

## Card Janggi: hidden card orders

Card Janggi (`src/game/card_janggi.h`) hides one thing, the card orders. At
the start, player 0 orders five cards, then player 1 orders four without
seeing them. About 45% of games end before either player sets a second
order, so the opening is close to a 120 x 120 matrix game, and that is where
MuZero self-play falls short: each search best-responds to one uniform
redrawing of the hidden order, and self-play drifted to a few near-pure
orders. On the best network (`best_r9_step96000`), a pure best-response
opening beat the network's own openings 769-231.

Play against the model in the terminal (80 x 24 or larger), from the
repository root:

```sh
build/bin/card_janggi_muzero_torch_play                # you move first; --side second or random
build/bin/card_janggi_muzero_mlx_play                  # the same on MLX, for Macs (Metal)
build/bin/card_janggi_muzero_torch_play --simulations 256 --root-draws 256   # cheaper search
```

The defaults are the strongest agent measured: `best_r28_step420000` with the
`avg_defg` opening book, 512 simulations over 512 draws of the hidden cards,
and the solver 8 plies deep. The model (`.pt` for LibTorch, `.safetensors`
for MLX) and the book are in the repository under `data/card_janggi_refs`, the
only tracked part of `data/`. The screen and the model's searches both keep to
what each player may see.

`muzero_torch_to_mlx` converts a LibTorch model without attention bias to the
MLX file, configuration included. The two networks compute the same function:
`model_test` compares them on 64 positions (within 3e-5 in float32), on
whatever device MLX runs on, so run it once on a new machine.

```sh
build/bin/muzero_torch_to_mlx --input net.pt --output net.safetensors --reference net.reference.safetensors
ctest --test-dir build -L model_test
```

The opening book (`src/selfplay/card_janggi_opening_book.h`) plays the
opening as a matrix game:

- `CardJanggiOpeningBook` keeps the mean result of every pair of opening
  orders over recent self-play games, decayed so it follows the current
  network. A cell with few games shrinks toward the pairs that share their
  first cards. Regret matching+ (normal-form CFR+) solves the table, and
  the book plays an average of successive solutions. With `--book-pessimism`,
  each player solves on the table moved against itself by
  k / sqrt(games in the cell). Exploration plays uniform orders and the
  current best responses to the book (as in PSRO), so the cells an exploiter
  would use keep getting games.
- `CardJanggiBookSearch` wraps the search. It plays the book's picks in the
  opening, with the equilibrium as the policy target. With `belief` set, the
  search draws the opponent's hidden opening order from the book's posterior
  (the equilibrium restricted to the orders that agree with the cards shown)
  instead of uniformly, which is a public belief state in the sense of ReBeL.

```sh
# learn a book for a fixed network: self-play with the learner idle
build/bin/card_janggi_muzero_torch_train --data-dir data/book --lr 1e-9 --muon-lr 1e-9 --sample-reuse 0.1 \
  --reanalyze-actors 0 --no-evaluate --observe --full-search-prob 1 --opening-book --book-belief \
  --book-explore 0.3 --book-br-share 0.5 --book-pessimism 1 --book-shrink 60 --book-decay 0.998 --book-smooth 0.3
# play with it; --opening-moves 0 lets player 0 set its own order (the default 4 gives it a random order)
build/bin/card_janggi_muzero_torch_arena --model net.pt --observe --opening-book data/book/opening_book.csv --book-belief \
  --opening-moves 0 --opponent model:other.pt --opponent-observe --games 1000
# study recorded openings: solve them, and get the best responses to a book
build/bin/card_janggi_orders table --experience data/run/experience --book book.csv --br-out br.csv
build/bin/card_janggi_orders stats --experience data/run/experience
```

Judge an opening strategy by its worst case, not only head to head:
against fixed opponents a pure opening can do well by luck. Test it against
exploiter books (`--br-out`) and the opponents' own orders at
`--opening-moves 0`. Measured on `best_r9_step96000` (1000-2000 games each):

| `best_r9_step96000` with | vs plain 96k | vs plain 132k | vs plain d256 | vs best-response books | vs knowing exploiter |
|---|---|---|---|---|---|
| its own search orders | 0.500 | 0.794 | 0.633 | 0.231 | |
| book after 10 min, no belief | 0.466 | 0.618 | 0.469 | 0.442-0.511 | |
| book after 3 h of noisy self-play + belief | 0.574 | 0.634 | 0.578 | 0.533-0.612 | 0.399 |
| final book (7 h, noiseless self-play) + belief | 0.501 | 0.643 | 0.532 | 0.530 | 0.504 |

The knowing exploiter plays best-response orders to the book and searches
with a belief that assumes the book. Two fixes closed most of its edge:
self-play without Gumbel noise (`--no-search-noise`), so the table measures
the same play as the arena, and a long table memory (`--book-decay 0.998`).
The final book stays about even with the plain network at `--opening-moves 0`
and is not exploitable by any opponent tested. At the default
`--opening-moves 4`, player 0's order is forced at random, which breaks the
belief, and book + belief then scores below plain search (0.462 against plain
96k).

A search that builds its tree on one guess of the hidden cards stops scaling:
with `best_r28_step420000` and the solver (`--solve-plies 6 --root-solves 32
--root-solve-plies 8`), 256 simulations score 496-504 against 64.
`--root-draws K` spreads each root action's simulations over K redrawings of
the hidden cards, through a chance node below the action, and the same 256
simulations then win 580-420 (+56 Elo, K = 64). At 64 simulations it changes
nothing (1006-994), and 1024 simulations are level with 256 (302-298), so
play with `--simulations 256 --root-draws 64`. In self-play it did not make
the network stronger: the network sees only what its player sees, so it
already learns the average over single guesses.

The other hidden cards are worth little. A search that sees the real cards
once the opening order is spent gains only +22 Elo over book + belief.

## Tests

```sh
make test                                  # build, then run every suite with CTest
ctest --test-dir build -L search_test      # one suite
build/bin/training_test --gtest_filter='SampleRatio*'
```

GoogleTest suites live in `test/`, one executable per component:

| suite | covers |
|-------|--------|
| `game_test` | geometry types, `OthelloGameState`, `OthelloBitboard` (checked against `OthelloGameState`), `ConnectXGameState` (checked against a brute force line counter), minimax and rollout graph search; chess perft on the standard and tricky positions, magic tables against ray walking, FEN, keys, every rule and draw, actions against legal moves |
| `encoder_test` | features, token classes, symmetries form D4 and preserve the rules; chess side-to-move invariance under the color mirror |
| `experience_test` | replay buffer windowing, uniform sampling, thread safety; experience file round trip, rotation, truncation |
| `mlx_util_test` | modules, io, gradients, optimizers, transformer blocks |
| `model_test` | `TransformerMuZero` shapes, normalization, action conditioning, weights io; the converted Card Janggi model against LibTorch's outputs; `ModelInference` batching, precision, threads |
| `search_test` | Gumbel schedule; MCGS against exact models of tic-tac-toe and othello: tactics, transpositions, determinism, strength |
| `selfplay_test` | trajectory recording, inference server batching, self-play and reanalyze actors |
| `evaluation_test` | Elo fit, arena, agents, snapshot evaluator with restart |
| `training_test` | sample ratio control, batch targets and masks under symmetries, learner losses and checkpoints, a full training run and its resume |
| `evaluation_core_test` | the alpha-beta othello baseline: legal moves, pruning matches plain minimax, strength by depth |
| `libtorch_test` | LibTorch `TransformerMuZero` shapes and save/load; `ModelInference` latent pool matching transferred latents, eviction detection; learner fitting and checkpoint resume with Muon and AdamW; a full CPU training run with resume and the time limit |

`test/common/` holds the shared fixtures: tic-tac-toe as a second
`MuZeroGame`, "true models" that use the real rules as the dynamics, small
transformer configurations and random trajectories.
