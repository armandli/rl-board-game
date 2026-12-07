#ifndef RLBG_ENCODER_CARD_JANGGI_ENCODER_H
#define RLBG_ENCODER_CARD_JANGGI_ENCODER_H

#include <algorithm>
#include <bit>
#include <cstdint>
#include <numeric>
#include <vector>

#include <card_janggi_muzero.h>

#include <encoder/encoder.h>

namespace rlbg {

namespace s = std;

// Card Janggi through CardJanggiMuZeroGame. One token per cell seen from the
// side to move (0..29, the board turned around for player 1, as the actions
// are), then one per card (30..34: rat, horse, monkey, elephant, giraffe), so
// token i is also action i and pass is the extra action the model expects.
// Only what the side to move can see is encoded: the opponent's cards after
// its front card (all of them in the opening) are unknown. Features:
//   0..5   token class: 0 empty cell, 1 own pawn, 2 own king, 3 opponent pawn,
//          4 opponent king, 5 card
//   6      legal action on this token
//   7      selected piece (Move step)
//   8, 9   goal cell of the side to move (the opponent king's start), of the
//          opponent
//   10     cell the opponent's face up front card reaches from its pieces
//   11     cell the own front card reaches from own pieces
//   12..14 step one-hot: order, select, move
//   15..19 own card: place in the rest of the own order, 0 the front card;
//          in the Order step the place among the picks so far
//   20     own card played in the current order
//   21     own card not in the own order (left out, or not picked yet)
//   22     opponent card face up as its front card
//   23     opponent card played in its current order
//   24     opponent card unknown: later in its order or left out
//   25..27 plies >= 1/2, 3/4, 9/10 of the rules' draw limit (never set without one)
//   28     the side to move is player 0, who moves first
// Features 12..14 and 25..28 repeat on every token. The game is Markov in
// this state given the hidden cards, so no history is needed.
//
// Symmetries: the left-right mirror (the start position, the goals and every
// card's jumps are mirror symmetric). The final ownership target (from
// encode_tokens_absolute) is not seen from the side to move the way the
// board tokens are, so train with ownership_weight 0.
template <CardJanggiRules R = CARD_JANGGI_RULES>
struct CardJanggiEncoder : Encoder<CardJanggiMuZeroGame<R>> {
  using Game = CardJanggiMuZeroGame<R>;
  using Inner = typename Game::Inner;

  static constexpr int ROWS         = Inner::ROWS;
  static constexpr int COLS         = Inner::COLS;
  static constexpr int NUM_CELLS    = Inner::NUM_CELLS;
  static constexpr int NUM_CARDS    = Inner::NUM_CARDS;
  static constexpr int NUM_TOKENS   = NUM_CELLS + NUM_CARDS;
  static constexpr int NUM_CLASSES  = 6;
  static constexpr int NUM_FEATURES = 29;
  static constexpr int CARD_CLASS   = 5;

  CardJanggiEncoder(){
    s::vector<int> id(NUM_TOKENS);
    s::iota(id.begin(), id.end(), 0);
    s::vector<int> mirror = id;
    for (int i = 0; i < NUM_CELLS; ++i) mirror[i] = (i / COLS) * COLS + (COLS - 1 - i % COLS);
    for (const s::vector<int>* t : {&id, &mirror}){
      mTokenMaps.push_back(*t);
      s::vector<int> amap = *t;
      amap.push_back(Game::PASS);
      mActionMaps.push_back(s::move(amap));
    }
  }

  int num_tokens() const override { return NUM_TOKENS; }
  int num_features() const override { return NUM_FEATURES; }
  int num_actions() const override { return Game::NUM_ACTIONS; }
  int num_token_classes() const override { return NUM_CLASSES; }

  void encode(const Game& mz, uint8_t* features) const override {
    s::fill(features, features + NUM_TOKENS * NUM_FEATURES, 0);
    const Inner& g = mz.game();
    const int me = g.to_play(), op = me ^ 1;
    auto f = [&](int token) { return features + token * NUM_FEATURES; };

    uint8_t tokens[NUM_TOKENS];
    fill_tokens(mz, me, tokens);
    for (int i = 0; i < NUM_TOKENS; ++i) f(i)[tokens[i]] = 1;

    ActionList<Game::NUM_ACTIONS> legal;
    mz.legal_actions(legal);
    for (int a : legal)
      if (a < NUM_TOKENS) f(a)[6] = 1;

    if (mz.selected() >= 0) f(Game::relative(me, mz.selected()))[7] = 1;
    f(Game::relative(me, Inner::KING_START[op]))[8] = 1;
    f(Game::relative(me, Inner::KING_START[me]))[9] = 1;

    // reach of a front card from a player's pieces, onto anything but their own
    auto reach = [&](int player, int card){
      uint32_t out = 0;
      for (uint32_t m = g.pieces(player); m; m &= m - 1) out |= g.destinations(player, card, s::countr_zero(m));
      return out;
    };
    if (not g.is_terminal()){
      if (g.front_revealed() and g.front_card(op) >= 0)
        for (uint32_t m = reach(op, g.front_card(op)); m; m &= m - 1) f(Game::relative(me, s::countr_zero(m)))[10] = 1;
      if (g.phase() == Inner::Phase::Move and g.front_card(me) >= 0)
        for (uint32_t m = reach(me, g.front_card(me)); m; m &= m - 1) f(Game::relative(me, s::countr_zero(m)))[11] = 1;
    }

    // own cards
    int place[NUM_CARDS], status[NUM_CARDS];  // status: 0 in order (place), 1 played, 2 not in order
    s::fill(status, status + NUM_CARDS, 2);
    if (mz.step() == Game::Step::Order and not g.is_terminal()){
      for (int i = 0; i < mz.picked(); ++i){
        status[mz.picks()[i]] = 0;
        place[mz.picks()[i]] = i;
      }
    } else {
      for (int i = 0; i < g.order_size(me); ++i){
        int k = g.order(me)[i];
        if (i < g.cards_played(me)) status[k] = 1;
        else {
          status[k] = 0;
          place[k] = i - g.cards_played(me);
        }
      }
    }
    // opponent cards: 0 front face up, 1 played, 2 unknown
    int ostatus[NUM_CARDS];
    s::fill(ostatus, ostatus + NUM_CARDS, 2);
    for (int i = 0; i < g.cards_played(op) and i < g.order_size(op); ++i) ostatus[g.order(op)[i]] = 1;
    if (g.front_revealed() and g.front_card(op) >= 0) ostatus[g.front_card(op)] = 0;
    for (int k = 0; k < NUM_CARDS; ++k){
      uint8_t* t = f(NUM_CELLS + k);
      if (status[k] == 0) t[15 + place[k]] = 1;
      else                t[19 + status[k]] = 1;
      t[22 + ostatus[k]] = 1;
    }

    uint8_t shared[NUM_FEATURES] = {};
    if (not g.is_terminal()) shared[12 + (int)mz.step()] = 1;
    if (R.max_plies > 0){
      shared[25] = g.plies() * 2 >= R.max_plies;
      shared[26] = g.plies() * 4 >= R.max_plies * 3;
      shared[27] = g.plies() * 10 >= R.max_plies * 9;
    }
    shared[28] = me == 0;
    for (int i = 0; i < NUM_TOKENS; ++i)
      for (int k : {12, 13, 14, 25, 26, 27, 28}) f(i)[k] = shared[k];
  }
  void encode_tokens(const Game& game, uint8_t* tokens) const override {
    fill_tokens(game, game.to_play(), tokens);
  }
  void encode_tokens_absolute(const Game& game, uint8_t* tokens) const override {
    fill_tokens(game, 0, tokens);
  }
  int flip_token_class(int token_class) const override {
    return token_class >= 1 and token_class <= 4 ? (token_class + 1) % 4 + 1 : token_class;
  }

  int num_symmetries() const override { return 2; }
  const s::vector<int>& token_map(int sym) const override { return mTokenMaps[sym]; }
  const s::vector<int>& action_map(int sym) const override { return mActionMaps[sym]; }

protected:
  // classes seen from player, cells turned around for player 1
  static void fill_tokens(const Game& mz, int player, uint8_t* tokens){
    const Inner& g = mz.game();
    for (int i = 0; i < NUM_CELLS; ++i) tokens[i] = 0;
    for (int p = 0; p < 2; ++p)
      for (uint32_t m = g.pieces(p); m; m &= m - 1){
        int cell = s::countr_zero(m);
        int cls = (cell == g.king(p) ? 2 : 1) + (p == player ? 0 : 2);
        tokens[Game::relative(player, cell)] = (uint8_t)cls;
      }
    for (int k = 0; k < NUM_CARDS; ++k) tokens[NUM_CELLS + k] = CARD_CLASS;
  }

  s::vector<s::vector<int>> mTokenMaps;
  s::vector<s::vector<int>> mActionMaps;
};

}  // namespace rlbg

#endif//RLBG_ENCODER_CARD_JANGGI_ENCODER_H
