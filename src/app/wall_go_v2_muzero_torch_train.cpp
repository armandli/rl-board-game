// MuZero training for 2 player Wall Go v2 on LibTorch: the same self-play,
// reanalyze, learner and snapshot evaluation as the othello trainer, see
// --print-config. The 3 and 4 player games (WallGoV2P3, WallGoV2P4 in
// wall_go_v2.h) are not 2 player zero sum, which MuZero self-play here needs.
#include <string>

#include <CLI/CLI.hpp>

#include <wall_go_v2.h>

#include <encoder/wall_go_v2_encoder.h>

#include "muzero_torch_train_cli.h"

namespace s = std;
namespace r = rlbg;
namespace ra = rlbg::app;
namespace lt = rlbg::libtorch;

namespace {

// starting point, not tuned: the Wall Go v1 model and schedule
lt::TrainingConfig default_config(const r::WallGoV2Encoder<>& encoder){
  lt::TrainingConfig cfg;
  cfg.data_dir = "data/wall_go_v2_muzero_torch";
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
  cfg.replay_capacity = 150000;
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

  cfg.evaluator.games = 64;
  cfg.evaluator.simulations = 64;
  cfg.evaluator.baseline_games = 32;
  cfg.evaluator.rollout_simulations = 1000;
  return cfg;
}

} // namespace

int main(int argc, char** argv){
  r::WallGoV2Encoder<> encoder;
  lt::TrainingConfig cfg = default_config(encoder);
  s::string root;
  bool print_config = false;

  CLI::App app{"MuZero training for 2 player Wall Go v2 on LibTorch with Monte-Carlo graph search"};
  ra::add_training_options(app, cfg, root, print_config);

  CLI11_PARSE(app, argc, argv);

  return ra::run_training<r::WallGoV2>(app, cfg, root, print_config, encoder);
}
