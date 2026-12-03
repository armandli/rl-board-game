// Wall Go v2 simulator benchmark: random games through the MuZero action
// interface for 2, 3 or 4 players, with games and actions per second and how
// the games ended. --show prints the final position of the first game.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>

#include <CLI/CLI.hpp>

#include <wall_go_v2.h>

namespace s = std;
namespace r = rlbg;
namespace sc = std::chrono;

namespace {

template <typename Game>
void run_games(int games, uint64_t seed, bool show){
  s::mt19937_64 rng(seed);
  r::ActionList<Game::NUM_ACTIONS> legal;
  uint64_t actions = 0;
  int wins[Game::NUM_PLAYERS] = {}, shared = 0;
  auto start = sc::steady_clock::now();
  for (int i = 0; i < games; ++i){
    Game g;
    while (not g.is_terminal()){
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % (uint64_t)legal.size)]);
      ++actions;
    }
    bool sole = false;
    for (int p = 0; p < Game::NUM_PLAYERS; ++p)
      if (g.outcome(p) == 1){
        ++wins[p];
        sole = true;
      }
    shared += not sole;
    if (show and i == 0) s::cout << g;
  }
  double t = sc::duration<double>(sc::steady_clock::now() - start).count();
  s::cout << games << " random " << Game::NUM_PLAYERS << " player games in " << t << " s: "
          << (uint64_t)(games / t) << " games/s, " << (uint64_t)(actions / t) << " actions/s, "
          << (double)actions / games << " actions per game\n";
  for (int p = 0; p < Game::NUM_PLAYERS; ++p) s::cout << "  player " << p << " wins: " << wins[p] << '\n';
  s::cout << "  shared or drawn: " << shared << '\n';
}

} // namespace

int main(int argc, char** argv){
  int players = 2;
  int games = 10000;
  uint64_t seed = 1;
  bool show = false;

  CLI::App app{"Wall Go v2 random game benchmark"};
  app.add_option("-p,--players", players, "Number of players")->check(CLI::Range(2, 4))->capture_default_str();
  app.add_option("-g,--games", games, "Random games to play")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--seed", seed, "Random game seed")->capture_default_str();
  app.add_flag("--show", show, "Print the final position of the first game");
  CLI11_PARSE(app, argc, argv);

  switch (players){
  case 2: run_games<r::WallGoV2>(games, seed, show); break;
  case 3: run_games<r::WallGoV2P3>(games, seed, show); break;
  default: run_games<r::WallGoV2P4>(games, seed, show); break;
  }
  return 0;
}
