#ifndef RLBG_CARD_JANGGI_MUZERO
#define RLBG_CARD_JANGGI_MUZERO

#include <cassert>
#include <cstdint>

#include <bit>
#include <ostream>

#include <card_janggi.h>
#include <card_janggi_solver.h>
#include <muzero_game.h>

namespace rlbg {

namespace s = std;

enum class CardJanggiStep : uint8_t { Order = 0, Select = 1, Move = 2 };

// Card Janggi (card_janggi.h) with small actions for MuZero, whose network
// has one action per token plus pass. A move takes two actions, a card order
// four:
//   0..29  cells seen from the side to move: cell i is board cell i for
//          player 0 and 29 - i for player 1 (the board turned around), so
//          the mover always plays up the board. In the Select step the cell
//          of an own piece that can use the front card, in the Move step a
//          destination of the selected piece.
//   30..34 in the Order step, the next card of the order being set. Four
//          picks set an order: for an order of five the fifth card is the
//          one left.
//   35     pass, when no piece can use the front card.
// The game state is the full CardJanggiGame, hidden cards included;
// determinize() redraws what a player cannot see, which search uses at its
// root (see MCGS::start).
template <CardJanggiRules R = CARD_JANGGI_RULES>
struct CardJanggiMuZeroGame {
  using Inner = CardJanggiGame<R>;
  using Order = typename Inner::Order;
  using Step = CardJanggiStep;

  static constexpr int NUM_CELLS   = Inner::NUM_CELLS;
  static constexpr int NUM_CARDS   = Inner::NUM_CARDS;
  static constexpr int FIRST_CARD  = NUM_CELLS;
  static constexpr int PASS        = FIRST_CARD + NUM_CARDS;
  static constexpr int NUM_ACTIONS = PASS + 1;
  static constexpr int PICKS       = NUM_CARDS - 1;

  int to_play() const { return mGame.to_play(); }
  bool is_terminal() const { return mGame.is_terminal(); }
  int outcome(int player) const { return mGame.outcome(player); }
  const Inner& game() const { return mGame; }

  Step step() const {
    if (mGame.phase() == Inner::Phase::Order) return Step::Order;
    return mSelected < 0 ? Step::Select : Step::Move;
  }
  // a choice the other player does not see: picking the cards of an order
  bool secret_choice() const { return not mGame.is_terminal() and step() == Step::Order; }
  // board cell of the selected piece, -1 for none
  int selected() const { return mSelected; }
  // cards of the order being set picked so far, and the picks
  int picked() const { return mPicked; }
  const Order& picks() const { return mPicks; }

  // board cell <-> cell seen from player
  static int relative(int player, int cell){ return player == 0 ? cell : NUM_CELLS - 1 - cell; }
  static int absolute(int player, int rel){ return relative(player, rel); }

  void legal_actions(ActionList<NUM_ACTIONS>& list) const {
    list.size = 0;
    if (mGame.is_terminal()) return;
    const int p = mGame.to_play();
    switch (step()){
    case Step::Order:
      for (int k = 0; k < NUM_CARDS; ++k)
        if (not was_picked(k)) list.push_back(FIRST_CARD + k);
      return;
    case Step::Select: {
      int card = mGame.front_card(p);
      for (uint32_t m = mGame.pieces(p); m; m &= m - 1){
        int from = s::countr_zero(m);
        if (mGame.destinations(p, card, from)) list.push_back(relative(p, from));
      }
      if (list.size == 0) list.push_back(PASS);
      return;
    }
    case Step::Move:
      for (uint32_t d = mGame.destinations(p, mGame.front_card(p), mSelected); d; d &= d - 1)
        list.push_back(relative(p, s::countr_zero(d)));
      return;
    }
  }

  bool is_legal(int action) const {
    ActionList<NUM_ACTIONS> list;
    legal_actions(list);
    for (int a : list)
      if (a == action) return true;
    return false;
  }

  // action must be legal
  void apply(int action){
    assert(is_legal(action));
    const int p = mGame.to_play();
    switch (step()){
    case Step::Order:
      mPicks[mPicked++] = (int8_t)(action - FIRST_CARD);
      if (mPicked == PICKS){
        // a fifth of -1 is the card left: the order of four leaves it out,
        // the order of five ends with it
        mPicks[PICKS] = -1;
        mGame.apply(Inner::order_action(mPicks));
        mPicked = 0;
        mPicks = {-1, -1, -1, -1, -1};
      }
      return;
    case Step::Select:
      if (action == PASS) mGame.apply(Inner::PASS);
      else                mSelected = (int8_t)absolute(p, action);
      return;
    case Step::Move:
      mGame.apply(Inner::move_action(mSelected, absolute(p, action)));
      mSelected = -1;
      return;
    }
  }

  uint64_t hash() const {
    uint64_t sub = (uint64_t)(uint8_t)(mSelected + 1) | (uint64_t)mPicked << 8;
    for (int i = 0; i < mPicked; ++i) sub |= (uint64_t)mPicks[i] << (12 + 3 * i);
    if (sub == 0) return mGame.hash();
    sub ^= 0x452821e638d01377ULL;
    sub += 0x9e3779b97f4a7c15ULL;
    sub = (sub ^ (sub >> 30)) * 0xbf58476d1ce4e5b9ULL;
    sub = (sub ^ (sub >> 27)) * 0x94d049bb133111ebULL;
    return mGame.hash() ^ (sub ^ (sub >> 31));
  }

  // see CardJanggiGame::determinize; the picks of an order being set belong
  // to the player to move and are never hidden from them
  template <typename Rng>
  void determinize(int observer, Rng& rng){
    mGame.determinize(observer, rng);
  }

  // see CardJanggiGame::set_hidden_order
  void set_hidden_order(int player, const Order& order){ mGame.set_hidden_order(player, order); }

  // the forced result for the player to move within plies moves, +1 or -1, 0
  // when neither is proven; all cards are taken as known (CardJanggiSolver)
  using Solver = CardJanggiSolver<R>;
  int solve(Solver& solver, int plies) const {
    return solver.solve(mGame, plies, mSelected, mPicked > 0 ? mPicks[0] : -1);
  }

  s::ostream& print(s::ostream& out) const {
    mGame.print(out);
    if (mSelected >= 0) out << "selected cell " << (int)mSelected << '\n';
    if (mPicked > 0){
      out << "picked:";
      for (int i = 0; i < mPicked; ++i) out << ' ' << Inner::CARD_NAMES[mPicks[i]];
      out << '\n';
    }
    return out;
  }

protected:
  bool was_picked(int card) const {
    for (int i = 0; i < mPicked; ++i)
      if (mPicks[i] == card) return true;
    return false;
  }

  Inner  mGame;
  Order  mPicks{-1, -1, -1, -1, -1};
  int8_t mPicked = 0;
  int8_t mSelected = -1;
};

using CardJanggiMuZero         = CardJanggiMuZeroGame<CARD_JANGGI_RULES>;
using CardJanggiKingGoalMuZero = CardJanggiMuZeroGame<CARD_JANGGI_KING_GOAL_RULES>;

template <CardJanggiRules R>
s::ostream& operator<<(s::ostream& out, const CardJanggiMuZeroGame<R>& game){
  return game.print(out);
}

static_assert(MuZeroGame<CardJanggiMuZero>);

}  // namespace rlbg

#endif//RLBG_CARD_JANGGI_MUZERO
