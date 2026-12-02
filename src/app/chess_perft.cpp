// chess move generator check and simulator benchmark: perft (leaf counts of
// the legal move tree, comparable with any other engine's) of a FEN, split by
// root move with --divide, and random self-play through the MuZero action
// interface to measure games and actions per second.
#include <chrono>
#include <cstdint>
#include <iostream>
#include <random>
#include <string>

#include <CLI/CLI.hpp>

#include <chess.h>

namespace s = std;
namespace r = rlbg;
namespace sc = std::chrono;

namespace {

double seconds_since(sc::steady_clock::time_point start){
  return sc::duration<double>(sc::steady_clock::now() - start).count();
}

void run_perft(const r::ChessPosition& pos, int depth, bool divide){
  auto start = sc::steady_clock::now();
  uint64_t total = 0;
  if (divide){
    r::ChessMoveList list;
    pos.legal_moves(list);
    for (r::ChessMove m : list){
      r::ChessPosition next = pos;
      next.make_move(m);
      uint64_t n = next.perft(depth - 1);
      s::cout << m << ": " << n << '\n';
      total += n;
    }
  } else {
    total = pos.perft(depth);
  }
  double t = seconds_since(start);
  s::cout << "perft(" << depth << ") = " << total << " in " << t << " s ("
          << (uint64_t)(total / s::max(t, 1e-9)) << " nodes/s)" << s::endl;
}

void run_games(int games, uint64_t seed){
  s::mt19937_64 rng(seed);
  r::ActionList<r::Chess::NUM_ACTIONS> legal;
  uint64_t actions = 0, plies = 0;
  int results[7] = {};
  auto start = sc::steady_clock::now();
  for (int i = 0; i < games; ++i){
    r::Chess g;
    while (not g.is_terminal()){
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % (uint64_t)legal.size)]);
      ++actions;
    }
    plies += g.ply();
    ++results[(int)g.result()];
  }
  double t = seconds_since(start);
  s::cout << games << " random games in " << t << " s: " << (uint64_t)(games / t) << " games/s, "
          << (uint64_t)(actions / t) << " actions/s, " << (uint64_t)(plies / t) << " moves/s, "
          << (double)plies / games << " plies per game\n";
  for (int k = 1; k < 7; ++k)
    if (results[k]) s::cout << "  " << (r::ChessResult)k << ": " << results[k] << '\n';
}

} // namespace

int main(int argc, char** argv){
  s::string fen = r::ChessPosition::START_FEN;
  int depth = 5;
  bool divide = false;
  int games = 0;
  uint64_t seed = 1;

  CLI::App app{"Chess perft and random self-play benchmark"};
  app.add_option("--fen", fen, "Position to count from")->capture_default_str();
  app.add_option("-d,--depth", depth, "Perft depth, 0 skips perft")->check(CLI::Range(0, 10))->capture_default_str();
  app.add_flag("--divide", divide, "Count per root move");
  app.add_option("-g,--games", games, "Random games to play through the MuZero actions")->capture_default_str();
  app.add_option("--seed", seed, "Random game seed")->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  r::ChessPosition pos;
  try {
    pos = r::ChessPosition::from_fen(fen);
  } catch (const s::invalid_argument& e){
    s::cerr << e.what() << '\n';
    return 1;
  }
  s::cout << pos;
  if (depth > 0) run_perft(pos, depth, divide);
  if (games > 0) run_games(games, seed);
  return 0;
}
