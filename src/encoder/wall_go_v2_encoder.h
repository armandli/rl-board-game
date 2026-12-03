#ifndef RLBG_ENCODER_WALL_GO_V2_ENCODER_H
#define RLBG_ENCODER_WALL_GO_V2_ENCODER_H

#include <algorithm>
#include <bit>
#include <cstdint>
#include <utility>
#include <vector>

#include <wall_go_v2.h>

#include <encoder/encoder.h>

namespace rlbg {

namespace s = std;

// the 2 player game only: MuZero self-play is 2 player zero sum.
//
// One token per cell (0..48) and per interior edge (49..132), so token i is
// also action i and pass is the extra action the model expects. Every feature
// is relative to the side to move:
//   0..3   token class: 0 empty edge or cell outside any territory, 1 own
//          territory, 2 opponent territory, 3 wall
//   4, 5   own round piece, own square piece
//   6, 7   opponent round piece, opponent square piece
//   8      active piece: the one selected (Move phase) or just moved (Wall)
//   9      legal action on this token
//   10     cell of a region holding pieces of both players
//   11..14 phase one-hot: place, select, move, wall
//   15..18 own walls left >= 1, 3, 7, 13
//   19..22 opponent walls left >= 1, 3, 7, 13
//   23     the Place phase puts down a square piece next
//   24     cell of the largest region of a territory (the tie breaker)
// Features 11..23 repeat on every token. The game is Markov in this state, so
// no history is needed. Territory classes double as the final ownership
// target. Both piece moves are symmetric under the 8 symmetries of the
// square, which map edges along with the cells they separate.
template <WallGoV2Rules R = WALL_GO_V2_RULES>
  requires (R.num_players == 2)
struct WallGoV2Encoder : Encoder<WallGoV2Game<R>> {
  using Game = WallGoV2Game<R>;

  static constexpr int NUM_TOKENS   = Game::NUM_CELLS + Game::NUM_EDGES;
  static constexpr int NUM_CLASSES  = 4;
  static constexpr int NUM_FEATURES = 25;
  static constexpr int WALL_LEVELS[4] = {1, 3, 7, 13};

  WallGoV2Encoder(){
    constexpr int N = Game::SIZE;
    for (int sym = 0; sym < 8; ++sym){
      s::vector<int> tmap(NUM_TOKENS);
      for (int i = 0; i < Game::NUM_CELLS; ++i){
        auto [r, c] = transform(sym, i / N, i % N);
        tmap[i] = r * N + c;
      }
      for (int e = 0; e < Game::NUM_EDGES; ++e){
        auto [a, b] = Game::edge_cells(e);
        tmap[Game::FIRST_EDGE + e] = Game::FIRST_EDGE + edge_between(tmap[a], tmap[b]);
      }
      s::vector<int> amap = tmap;
      amap.push_back(Game::PASS);
      mTokenMaps.push_back(s::move(tmap));
      mActionMaps.push_back(s::move(amap));
    }
  }

  int num_tokens() const override { return NUM_TOKENS; }
  int num_features() const override { return NUM_FEATURES; }
  int num_actions() const override { return Game::NUM_ACTIONS; }
  int num_token_classes() const override { return NUM_CLASSES; }

  void encode(const Game& game, uint8_t* features) const override {
    s::fill(features, features + NUM_TOKENS * NUM_FEATURES, 0);
    const int me = game.to_play();
    uint8_t tokens[NUM_TOKENS];
    fill_tokens(game, me, tokens);

    // contested regions and the largest region of each territory in one pass
    // (every region of the largest size, so the symmetries commute)
    uint64_t contested = 0;
    uint64_t best[2] = {0, 0};
    int best_size[2] = {0, 0};
    for (uint64_t rest = (1ULL << Game::NUM_CELLS) - 1; rest;){
      uint64_t reg = game.region(rest & -rest);
      rest &= ~reg;
      bool a = reg & game.pieces(0);
      bool b = reg & game.pieces(1);
      if (a and b) contested |= reg;
      else if (a or b){
        int n = s::popcount(reg);
        if (n > best_size[b]){
          best_size[b] = n;
          best[b] = reg;
        } else if (n == best_size[b]) best[b] |= reg;
      }
    }
    uint64_t largest = best[0] | best[1];

    ActionList<Game::NUM_ACTIONS> legal;
    game.legal_actions(legal);
    bool legal_token[NUM_TOKENS] = {};
    for (int a : legal)
      if (a < NUM_TOKENS) legal_token[a] = true;

    uint8_t shared[NUM_FEATURES] = {};
    if (not game.is_terminal()) shared[11 + (int)game.phase()] = 1;
    for (int k = 0; k < 4; ++k){
      shared[15 + k] = game.walls_left(me) >= WALL_LEVELS[k];
      shared[19 + k] = game.walls_left(me ^ 1) >= WALL_LEVELS[k];
    }
    shared[23] = game.phase() == Game::Phase::Place and game.placing_square();

    for (int i = 0; i < NUM_TOKENS; ++i){
      uint8_t* f = features + i * NUM_FEATURES;
      for (int k = 11; k < 24; ++k) f[k] = shared[k];
      f[tokens[i]] = 1;
      f[9] = legal_token[i];
      if (i < Game::NUM_CELLS){
        f[4] = (game.rounds(me) >> i) & 1;
        f[5] = (game.squares(me) >> i) & 1;
        f[6] = (game.rounds(me ^ 1) >> i) & 1;
        f[7] = (game.squares(me ^ 1) >> i) & 1;
        f[8] = i == game.active_cell();
        f[10] = (contested >> i) & 1;
        f[24] = (largest >> i) & 1;
      }
    }
  }
  void encode_tokens(const Game& game, uint8_t* tokens) const override {
    fill_tokens(game, game.to_play(), tokens);
  }
  void encode_tokens_absolute(const Game& game, uint8_t* tokens) const override {
    fill_tokens(game, 0, tokens);
  }
  int flip_token_class(int token_class) const override {
    return token_class == 1 or token_class == 2 ? 3 - token_class : token_class;
  }

  int num_symmetries() const override { return 8; }
  const s::vector<int>& token_map(int sym) const override { return mTokenMaps[sym]; }
  const s::vector<int>& action_map(int sym) const override { return mActionMaps[sym]; }

  // rotations by 0, 90, 180, 270 degrees, then the same after a transpose
  static s::pair<int,int> transform(int sym, int r, int c){
    if (sym >= 4) s::swap(r, c);
    for (int i = 0; i < sym % 4; ++i){
      int nr = c;
      int nc = Game::SIZE - 1 - r;
      r = nr;
      c = nc;
    }
    return {r, c};
  }
  // the edge separating two neighbouring cells
  static int edge_between(int a, int b){
    if (a > b) s::swap(a, b);
    return b - a == 1 ? Game::east_edge(a) : Game::south_edge(a);
  }

protected:
  // classes seen from player
  static void fill_tokens(const Game& game, int player, uint8_t* tokens){
    uint64_t t[2];
    game.territories(t);
    for (int i = 0; i < Game::NUM_CELLS; ++i)
      tokens[i] = ((t[player] >> i) & 1) ? 1 : ((t[player ^ 1] >> i) & 1) ? 2 : 0;
    for (int e = 0; e < Game::NUM_EDGES; ++e){
      auto [is_east, cell] = Game::edge_cell(e);
      uint64_t walls = is_east ? game.walls_east() : game.walls_south();
      tokens[Game::FIRST_EDGE + e] = ((walls >> cell) & 1) ? 3 : 0;
    }
  }

  s::vector<s::vector<int>> mTokenMaps;
  s::vector<s::vector<int>> mActionMaps;
};

}  // namespace rlbg

#endif//RLBG_ENCODER_WALL_GO_V2_ENCODER_H
