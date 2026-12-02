// MuZero training for chess on LibTorch: the same self-play, reanalyze,
// learner and snapshot evaluation as the othello trainer. --rules picks the
// draw rules (see ChessRules in chess.h); every other option is shared with
// the othello trainer, see --print-config.
#include <string>

#include <CLI/CLI.hpp>

#include <chess.h>

#include <encoder/chess_encoder.h>

#include "muzero_torch_train_cli.h"

namespace s = std;
namespace r = rlbg;
namespace ra = rlbg::app;
namespace lt = rlbg::libtorch;

namespace {

// starting point, not tuned: a wider and deeper model than othello's since
// chess is the harder game, and a longer schedule. A move is 2 or 3 actions
// and early self-play games run to the 50 move rule, so games are several
// hundred actions long.
lt::TrainingConfig default_config(const r::Encoder<r::Chess>& encoder){
  lt::TrainingConfig cfg;
  cfg.data_dir = "data/chess_muzero_torch";
  ra::set_model_shape(cfg, encoder);
  cfg.model.dims = 256;
  cfg.model.num_heads = 8;
  cfg.model.repr_layers = 6;
  cfg.model.dyn_layers = 4;
  cfg.model.pred_layers = 1;
  cfg.model.proj_dims = 256;

  cfg.max_steps = 300000;
  cfg.batch_size = 256;
  cfg.unroll_steps = 5;
  cfg.replay_capacity = 300000;
  cfg.min_replay_positions = 30000;
  cfg.sample_reuse = 4.;
  cfg.selfplay_lead = 30000;
  cfg.publish_interval = 50;
  cfg.snapshot_interval = 5000;
  cfg.checkpoint_interval = 1000;

  cfg.selfplay.games_per_actor = 32;
  cfg.value.horizon = 0;
  cfg.selfplay.num_simulations = 64;
  cfg.selfplay.fast_simulations = 16;
  cfg.selfplay.full_search_prob = 0.4f;
  cfg.server.max_batch = 4096;

  cfg.learner.total_steps = 300000;
  cfg.learner.warmup_steps = 2000;
  // the final token classes are not seen from the side to move the way the
  // board tokens are (see ChessEncoder), so the ownership head gets no loss
  cfg.learner.ownership_weight = 0.;

  cfg.evaluator.games = 64;
  cfg.evaluator.simulations = 64;
  // actions, so about 4 random plies
  cfg.evaluator.opening_moves = 8;
  cfg.evaluator.baseline_games = 32;
  // random chess playouts are long, keep the baseline affordable
  cfg.evaluator.rollout_simulations = 200;
  return cfg;
}

} // namespace

int main(int argc, char** argv){
  r::ChessEncoder<r::CHESS_RULES> encoder;
  r::ChessEncoder<r::CHESS_FIDE_RULES> fide_encoder;
  lt::TrainingConfig cfg = default_config(encoder);
  s::string root;
  s::string rules = "standard";
  bool print_config = false;

  CLI::App app{"MuZero training for chess on LibTorch with Monte-Carlo graph search"};
  ra::add_training_options(app, cfg, root, print_config);
  app.add_option("--rules", rules,
                 "standard: threefold repetition and the 50 move rule end the game as draws; "
                 "fide: only the automatic FIDE draws, fivefold repetition and the 75 move rule")
    ->check(CLI::IsMember({"standard", "fide"}))->capture_default_str();

  CLI11_PARSE(app, argc, argv);

  if (rules == "fide")
    return ra::run_training<r::ChessFide>(app, cfg, root, print_config, fide_encoder);
  return ra::run_training<r::Chess>(app, cfg, root, print_config, encoder);
}
