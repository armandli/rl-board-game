// Card Janggi simulator benchmark: uniformly random games through the MuZero
// action interface, with games and actions per second and how the games
// ended. --show prints the first game move by move.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>

#include <CLI/CLI.hpp>

#include <card_janggi.h>

namespace s = std;
namespace r = rlbg;
namespace sc = std::chrono;

namespace {

template <typename Game>
void run_games(int games, uint64_t seed, bool show){
  s::mt19937_64 rng(seed);
  r::ActionList<Game::NUM_ACTIONS> legal;
  uint64_t actions = 0, plies = 0;
  int wins[2] = {}, draws = 0;
  auto start = sc::steady_clock::now();
  for (int i = 0; i < games; ++i){
    Game g;
    if (show and i == 0) s::cout << g << '\n';
    while (not g.is_terminal()){
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % (uint64_t)legal.size)]);
      ++actions;
      if (show and i == 0) s::cout << g << '\n';
    }
    plies += g.plies();
    if (g.winner() < 0) ++draws;
    else                ++wins[g.winner()];
  }
  double t = sc::duration<double>(sc::steady_clock::now() - start).count();
  s::cout << games << " random games in " << t << " s: " << (uint64_t)(games / t) << " games/s, "
          << (uint64_t)(actions / t) << " actions/s, " << (double)actions / games << " actions and "
          << (double)plies / games << " moves per game\n"
          << "  player 0 wins: " << wins[0] << "\n  player 1 wins: " << wins[1] << "\n  draws: " << draws << '\n';
}

} // namespace

int main(int argc, char** argv){
  int games = 100000;
  uint64_t seed = 1;
  bool show = false;
  bool king_goal = false;

  CLI::App app{"Card Janggi random game benchmark"};
  app.add_option("-g,--games", games, "Random games to play")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--seed", seed, "Random game seed")->capture_default_str();
  app.add_flag("--show", show, "Print every state of the first game");
  app.add_flag("--king-goal", king_goal, "Only the king reaching the opponent king's start square wins");
  CLI11_PARSE(app, argc, argv);

  if (king_goal) run_games<r::CardJanggiKingGoal>(games, seed, show);
  else           run_games<r::CardJanggi>(games, seed, show);
  return 0;
}
