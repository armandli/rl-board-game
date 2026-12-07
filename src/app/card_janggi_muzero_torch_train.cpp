// MuZero training for Card Janggi on LibTorch: the same self-play, reanalyze,
// learner and snapshot evaluation as the othello trainer, over
// CardJanggiMuZeroGame (a move is 2 actions, an order 4). The opponent's
// hidden cards stay hidden: the encoder leaves them out and every search
// (self-play, reanalyze, evaluation and the rollout baseline) redraws them at
// its root. --rules picks the goal rule; every other option is shared with
// the othello trainer, see --print-config.
#include <string>

#include <CLI/CLI.hpp>

#include <card_janggi_muzero.h>

#include <encoder/card_janggi_encoder.h>

#include <evaluation/agents.h>
#include <evaluation/basic_snapshot_evaluator.h>

#include "muzero_torch_train_cli.h"

namespace s = std;
namespace r = rlbg;
namespace ra = rlbg::app;
namespace lt = rlbg::libtorch;

namespace {

// starting point, not tuned: the Wall Go v2 model and schedule. 35 tokens,
// and a game is up to 200 plies, each move 2 actions and each order 4.
template <typename Game>
lt::TrainingConfig default_config(const r::Encoder<Game>& encoder){
  lt::TrainingConfig cfg;
  cfg.data_dir = "data/card_janggi_muzero_torch";
  ra::set_model_shape(cfg, encoder);
  cfg.model.dims = 192;
  cfg.model.num_heads = 6;
  cfg.model.repr_layers = 4;
  cfg.model.dyn_layers = 3;
  cfg.model.pred_layers = 1;
  cfg.model.proj_dims = 192;

  cfg.max_steps = 100000;
  cfg.batch_size = 256;
  cfg.unroll_steps = 5;
  cfg.replay_capacity = 200000;
  cfg.min_replay_positions = 20000;
  cfg.sample_reuse = 4.;
  cfg.selfplay_lead = 20000;
  cfg.publish_interval = 50;
  cfg.snapshot_interval = 2000;
  cfg.checkpoint_interval = 1000;

  cfg.selfplay.games_per_actor = 32;
  cfg.value.horizon = 0;
  cfg.selfplay.num_simulations = 64;
  cfg.selfplay.fast_simulations = 16;
  cfg.selfplay.full_search_prob = 0.4f;
  cfg.server.max_batch = 4096;

  cfg.learner.total_steps = 100000;
  cfg.learner.warmup_steps = 1000;
  // final token classes are not seen from the side to move (see CardJanggiEncoder)
  cfg.learner.ownership_weight = 0.;

  cfg.evaluator.games = 64;
  cfg.evaluator.simulations = 64;
  // actions: a random order for player 0
  cfg.evaluator.opening_moves = 4;
  cfg.evaluator.baseline_games = 32;
  cfg.evaluator.rollout_simulations = 1000;
  return cfg;
}

} // namespace

int main(int argc, char** argv){
  r::CardJanggiEncoder<r::CARD_JANGGI_RULES> encoder;
  r::CardJanggiEncoder<r::CARD_JANGGI_KING_GOAL_RULES> king_encoder;
  lt::TrainingConfig cfg = default_config(encoder);
  s::string root;
  s::string rules = "any-piece";
  bool print_config = false;
  int strong_rollout = 0;

  CLI::App app{"MuZero training for Card Janggi on LibTorch with Monte-Carlo graph search"};
  ra::add_training_options(app, cfg, root, print_config);
  app.add_option("--rules", rules,
                 "any-piece: any piece on the opponent king's start square wins (devilsgame.fun); "
                 "king: only the king does")
    ->check(CLI::IsMember({"any-piece", "king"}))->capture_default_str();

  app.add_option("--strong-rollout", strong_rollout,
                 "Simulations of a second UCT random playout baseline every snapshot also plays, "
                 "a yardstick once mcts_rollout is beaten; 0 for none")->capture_default_str();

  CLI11_PARSE(app, argc, argv);

  auto setup = [&]<typename Game>(){
    return [strong_rollout](r::BasicSnapshotEvaluator<Game>& ev){
      if (strong_rollout > 0)
        ev.add_baseline([strong_rollout](uint64_t seed){ return s::make_unique<r::RolloutMCTSAgent<Game>>(strong_rollout, seed); });
    };
  };
  if (rules == "king")
    return ra::run_training<r::CardJanggiKingGoalMuZero>(app, cfg, root, print_config, king_encoder,
                                                         setup.template operator()<r::CardJanggiKingGoalMuZero>());
  return ra::run_training<r::CardJanggiMuZero>(app, cfg, root, print_config, encoder,
                                               setup.template operator()<r::CardJanggiMuZero>());
}
