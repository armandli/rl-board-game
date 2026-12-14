// MuZero training for Card Janggi on LibTorch: the same self-play, reanalyze,
// learner and snapshot evaluation as the othello trainer, over
// CardJanggiMuZeroGame (a move is 2 actions, an order 4). The opponent's
// hidden cards stay hidden: the encoder leaves them out and every search
// (self-play, reanalyze, evaluation and the rollout baseline) redraws them at
// its root. --rules picks the goal rule; every other option is shared with
// the othello trainer, see --print-config.
//
// --opening-book plays both opening card orders of every self-play game from
// an equilibrium of the opening matrix game, solved from the results of
// recent games (CardJanggiOpeningBook), instead of from the search.
#include <iostream>
#include <memory>
#include <string>

#include <CLI/CLI.hpp>

#include <card_janggi_muzero.h>

#include <encoder/card_janggi_encoder.h>

#include <evaluation/agents.h>
#include <evaluation/basic_snapshot_evaluator.h>
#include <selfplay/card_janggi_opening_book.h>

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

  bool opening_book = false;
  r::CardJanggiOpeningBook::Config book_cfg;
  int book_init_files = 120;
  bool book_belief = false;
  app.add_flag("--opening-book", opening_book,
               "Self-play and reanalyze play both opening orders from the equilibrium of the opening matrix game, "
               "re-solved from the results of recent games (saved in the data dir as opening_table.bin and opening_book.csv)");
  app.add_flag("--book-belief", book_belief,
               "Self-play and reanalyze searches draw the opponent's hidden opening order from the book's posterior "
               "instead of uniformly (CardJanggiBookSearch belief)");
  app.add_option("--book-explore", book_cfg.explore, "Share of uniformly drawn opening orders in self-play")->capture_default_str();
  app.add_option("--book-update-games", book_cfg.update_games, "Games between solves of the opening book")->capture_default_str();
  app.add_option("--book-decay", book_cfg.decay, "Weight older games keep at each solve")->capture_default_str();
  app.add_option("--book-shrink", book_cfg.shrink, "Pseudo games of the row + column model in each cell")->capture_default_str();
  app.add_option("--book-smooth", book_cfg.smooth, "Weight of each new solution in the book's running average (1: the last alone)")->capture_default_str();
  app.add_option("--book-pessimism", book_cfg.pessimism, "Robust solve: each player's table moves against it by this / sqrt(games + shrink)")->capture_default_str();
  app.add_option("--book-br-share", book_cfg.br_share, "Share of the exploration drawn from best responses to the book")->capture_default_str();
  app.add_option("--book-br-orders", book_cfg.br_orders, "Best responses per player that exploration draws from")->capture_default_str();
  app.add_option("--book-iterations", book_cfg.iterations, "Regret matching+ iterations per solve")->capture_default_str();
  app.add_option("--book-init-files", book_init_files,
                 "Without a saved table, the newest experience files of the data dir that seed it")->capture_default_str();

  CLI11_PARSE(app, argc, argv);

  auto setup = [&]<typename Game>(){
    return [strong_rollout](r::BasicSnapshotEvaluator<Game>& ev){
      if (strong_rollout > 0)
        ev.add_baseline([strong_rollout](uint64_t seed){ return s::make_unique<r::RolloutMCTSAgent<Game>>(strong_rollout, seed); });
    };
  };
  auto book_setup = [&]<typename Game>() -> s::function<void(r::BasicTrainingLoop<Game>&)> {
    if (not opening_book or print_config) return {};
    auto book = s::make_shared<r::CardJanggiOpeningBook>(book_cfg);
    s::string dir = cfg.data_dir;
    if (book->load_table(dir)) s::cout << "[book] resumed the opening table of " << dir << s::endl;
    else {
      long n = 0;
      r::CardJanggiOpeningBook::read_experience(dir + "/experience", book_init_files, [&](const s::vector<int16_t>& actions, int outcome){
        int a, b;
        if (r::CardJanggiOpeningBook::opening_orders<Game>(actions, a, b)){
          book->add(a, b, outcome);
          ++n;
        }
      });
      s::cout << "[book] seeded the opening table with " << n << " games" << s::endl;
    }
    book->update();
    book->save(dir);
    s::cout << "[book] " << book->describe() << s::endl;
    return [book, dir, belief = book_belief](r::BasicTrainingLoop<Game>& loop){
      loop.set_search_wrapper([book, belief](s::unique_ptr<r::Search<Game>> inner, uint64_t seed){
        return s::unique_ptr<r::Search<Game>>(s::make_unique<r::CardJanggiBookSearch<Game>>(s::move(inner), book, seed, belief, true));
      });
      loop.set_game_observer([book, dir](const r::Trajectory& t, bool loaded){
        if (loaded) return;
        if (book->add_game<Game>(t)){
          book->update();
          book->save(dir);
          s::cout << "[book] solve " << book->solves() << ": " << book->describe() << s::endl;
        }
      });
    };
  };

  if (rules == "king")
    return ra::run_training<r::CardJanggiKingGoalMuZero>(app, cfg, root, print_config, king_encoder,
                                                         setup.template operator()<r::CardJanggiKingGoalMuZero>(),
                                                         book_setup.template operator()<r::CardJanggiKingGoalMuZero>());
  return ra::run_training<r::CardJanggiMuZero>(app, cfg, root, print_config, encoder,
                                               setup.template operator()<r::CardJanggiMuZero>(),
                                               book_setup.template operator()<r::CardJanggiMuZero>());
}
