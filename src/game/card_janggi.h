#ifndef RLBG_CARD_JANGGI
#define RLBG_CARD_JANGGI

#include <cassert>
#include <cstdint>

#include <array>
#include <bit>
#include <ostream>
#include <utility>

#include <muzero_game.h>

namespace rlbg {

namespace s = std;

struct CardJanggiRules {
  bool any_piece_goal = true;  // any piece on the opponent king's start square wins; false: only the king
  int  max_plies = 200;        // draw after this many moves and passes, 0 for no limit (not a rule of the show)
};

// the fan site rules: any piece reaching the goal wins
inline constexpr CardJanggiRules CARD_JANGGI_RULES{};
// the Wikipedia wording: only the king reaching the goal wins
inline constexpr CardJanggiRules CARD_JANGGI_KING_GOAL_RULES{false, 200};

enum class CardJanggiPhase : uint8_t { Order = 0, Move = 1 };

// Card Janggi, the Season 3 final of The Devil's Plan, after the rules at
// devilsgame.fun/en/rules/card-janggi. A 5 wide, 6 tall board with cell index
// r * 5 + c, row 0 at the top. Player 0 moves first and starts at the bottom:
// king on (5,2), pawns on (5,1), (5,3) and (4,2); player 1 mirrors it at the
// top. Kings and pawns move alike: only the king matters for winning.
//
// Both players hold the same five cards, each a set of jumps over anything in
// between, the same from either side:
//   Rat:      1 step orthogonally
//   Horse:    the 8 knight jumps
//   Monkey:   1 step in any of the 8 directions
//   Elephant: 1 or 2 steps diagonally
//   Giraffe:  exactly 2 steps orthogonally
//
// Each player sets an order of cards in secret: at the start player 0 orders
// all five and player 1 four of the five, leaving one out. Then the front
// cards of both are revealed and the players alternate, player 0 first, each
// moving one of their pieces to a square the front card shows. Moving onto an
// opponent's piece captures it, for good; moving onto one's own is illegal.
// After a move the next card of the mover is revealed. If no piece can use
// the front card, the card is spent and the player passes. A player who has
// played every card of their order sets a new order of all five at once and
// reveals its front card: player 1 runs out first, after the 8th ply, so
// player 0 sees player 1's new card before playing its 5th.
//
// A player wins by capturing the opponent's king or by moving a piece (with
// any_piece_goal, else only the king) onto the opponent king's start square.
// The game is drawn after max_plies moves and passes.
//
// The simulator sees everything: an order is a single action taken in the
// open, so the opponent of a search over this state sees the hidden cards.
// determinize() redraws what one player cannot see, for searches that must
// not.
//
// Actions: moves from * 30 + to (0..899), orders 900 + the permutation index
// of decode_order (900..1019; for player 1's first order of four the fifth
// card is left out), and pass (1020).
template <CardJanggiRules R = CARD_JANGGI_RULES>
struct CardJanggiGame {
  static_assert(R.max_plies >= 0 and R.max_plies < 32000);

  static constexpr int ROWS        = 6;
  static constexpr int COLS        = 5;
  static constexpr int NUM_CELLS   = ROWS * COLS;
  static constexpr int NUM_CARDS   = 5;
  static constexpr int NUM_ORDERS  = 120;  // 5!, and also the orders of 4 of the 5
  static constexpr int FIRST_ORDER = NUM_CELLS * NUM_CELLS;
  static constexpr int PASS        = FIRST_ORDER + NUM_ORDERS;
  static constexpr int NUM_ACTIONS = PASS + 1;

  static constexpr int RAT = 0, HORSE = 1, MONKEY = 2, ELEPHANT = 3, GIRAFFE = 4;
  static constexpr const char* CARD_NAMES[NUM_CARDS] = {"Rat", "Horse", "Monkey", "Elephant", "Giraffe"};
  static constexpr int KING_START[2] = {5 * COLS + 2, 2};

  using Phase = CardJanggiPhase;
  using Order = s::array<int8_t, NUM_CARDS>;

  // cells each card reaches from each cell, ignoring pieces
  static constexpr s::array<s::array<uint32_t, NUM_CELLS>, NUM_CARDS> DESTINATIONS = []{
    constexpr int8_t jumps[NUM_CARDS][8][2] = {
      {{-1, 0}, {1, 0}, {0, -1}, {0, 1}},
      {{-2, -1}, {-2, 1}, {-1, -2}, {-1, 2}, {1, -2}, {1, 2}, {2, -1}, {2, 1}},
      {{-1, -1}, {-1, 0}, {-1, 1}, {0, -1}, {0, 1}, {1, -1}, {1, 0}, {1, 1}},
      {{-1, -1}, {-1, 1}, {1, -1}, {1, 1}, {-2, -2}, {-2, 2}, {2, -2}, {2, 2}},
      {{-2, 0}, {2, 0}, {0, -2}, {0, 2}},
    };
    constexpr int counts[NUM_CARDS] = {4, 8, 8, 8, 4};
    s::array<s::array<uint32_t, NUM_CELLS>, NUM_CARDS> out{};
    for (int k = 0; k < NUM_CARDS; ++k)
      for (int cell = 0; cell < NUM_CELLS; ++cell)
        for (int j = 0; j < counts[k]; ++j){
          int r = cell / COLS + jumps[k][j][0], c = cell % COLS + jumps[k][j][1];
          if (r >= 0 and r < ROWS and c >= 0 and c < COLS) out[k][cell] |= 1U << (r * COLS + c);
        }
    return out;
  }();

  CardJanggiGame(){
    mPieces[0] = bit(5 * COLS + 1) | bit(5 * COLS + 2) | bit(5 * COLS + 3) | bit(4 * COLS + 2);
    mPieces[1] = bit(1) | bit(2) | bit(3) | bit(COLS + 2);
    mKing = {(int8_t)KING_START[0], (int8_t)KING_START[1]};
  }

  int to_play() const { return mPlayer; }
  bool is_terminal() const { return mTerminal; }
  Phase phase() const { return mPhase; }
  // the winning player, -1 for a draw or an unfinished game
  int winner() const { return mWinner; }
  int plies() const { return mPly; }
  uint32_t pieces(int player) const { return mPieces[player]; }
  int king(int player) const { return mKing[player]; }
  // before both first orders are set
  bool opening() const { return mOpening; }

  // the order the player set last and how many of its cards were played
  const Order& order(int player) const { return mOrder[player]; }
  int order_size(int player) const { return mLen[player]; }
  int cards_played(int player) const { return mPos[player]; }
  // the card the player moves with next, -1 while they have none
  int front_card(int player) const { return mPos[player] < mLen[player] ? mOrder[player][mPos[player]] : -1; }
  // whether the front cards are face up: from the end of the opening on
  bool front_revealed() const { return not mOpening; }
  // the cards of the current order the opponent cannot see: those after the
  // front card, or all of them in the opening
  int hidden_cards(int player) const { return mLen[player] - mPos[player] - (front_revealed() and mPos[player] < mLen[player]); }
  // how many cards the order to set now holds
  int order_length(int player) const { return player == 1 and mOpening ? NUM_CARDS - 1 : NUM_CARDS; }

  // +1 win, 0 draw, -1 loss
  int outcome(int player) const {
    if (mWinner < 0) return 0;
    return mWinner == player ? 1 : -1;
  }

  // cells the player's piece on from can move to with card
  uint32_t destinations(int player, int card, int from) const {
    return DESTINATIONS[card][from] & ~mPieces[player];
  }
  // whether the player to move has a move with their front card
  bool can_move() const {
    int card = front_card(mPlayer);
    for (uint32_t m = mPieces[mPlayer]; m; m &= m - 1)
      if (destinations(mPlayer, card, s::countr_zero(m))) return true;
    return false;
  }

  void legal_actions(ActionList<NUM_ACTIONS>& list) const {
    list.size = 0;
    if (mTerminal) return;
    if (mPhase == Phase::Order){
      for (int i = 0; i < NUM_ORDERS; ++i) list.push_back(FIRST_ORDER + i);
      return;
    }
    int card = front_card(mPlayer);
    for (uint32_t m = mPieces[mPlayer]; m; m &= m - 1){
      int from = s::countr_zero(m);
      for (uint32_t d = destinations(mPlayer, card, from); d; d &= d - 1)
        list.push_back(move_action(from, s::countr_zero(d)));
    }
    if (list.size == 0) list.push_back(PASS);
  }

  bool is_legal(int action) const {
    if (mTerminal or action < 0 or action >= NUM_ACTIONS) return false;
    if (mPhase == Phase::Order) return action >= FIRST_ORDER and action < PASS;
    if (action == PASS) return not can_move();
    if (action >= FIRST_ORDER) return false;
    int from = action / NUM_CELLS, to = action % NUM_CELLS;
    return (mPieces[mPlayer] & bit(from)) and (destinations(mPlayer, front_card(mPlayer), from) & bit(to));
  }

  // action must be legal
  void apply(int action){
    assert(is_legal(action));
    int p = mPlayer, o = 1 - p;
    if (mPhase == Phase::Order){
      Order ord = decode_order(action - FIRST_ORDER);
      int len = order_length(p);
      mOrder[p] = {-1, -1, -1, -1, -1};
      for (int i = 0; i < len; ++i) mOrder[p][i] = ord[i];
      mLen[p] = (int8_t)len;
      mPos[p] = 0;
      if (mOpening and p == 0){
        mPlayer = 1;
        return;
      }
      mOpening = false;
      mPhase = Phase::Move;
      mPlayer = (int8_t)o;
      return;
    }
    if (action != PASS){
      int from = action / NUM_CELLS, to = action % NUM_CELLS;
      bool is_king = from == mKing[p];
      if (mPieces[o] & bit(to)){
        mPieces[o] &= ~bit(to);
        if (to == mKing[o]) mWinner = (int8_t)p;
      }
      mPieces[p] ^= bit(from) | bit(to);
      if (is_king) mKing[p] = (int8_t)to;
      if (to == KING_START[o] and (R.any_piece_goal or is_king)) mWinner = (int8_t)p;
    }
    ++mPly;
    ++mPos[p];
    if (mWinner >= 0 or (R.max_plies and mPly >= R.max_plies)){
      mTerminal = true;
      return;
    }
    if (mPos[p] == mLen[p]) mPhase = Phase::Order;
    else                    mPlayer = (int8_t)o;
  }

  uint64_t hash() const {
    uint64_t cards = 0;
    for (int p = 0; p < 2; ++p){
      uint64_t pc = (uint64_t)mPos[p] | (uint64_t)mLen[p] << 3;
      for (int i = 0; i < mLen[p]; ++i) pc |= (uint64_t)mOrder[p][i] << (6 + 3 * i);
      cards |= pc << (21 * p);
    }
    cards |= (uint64_t)mPlayer << 42 | (uint64_t)mPhase << 43 | (uint64_t)mOpening << 44 | (uint64_t)mTerminal << 45;
    uint64_t kings = (uint64_t)(uint8_t)mKing[0] | (uint64_t)(uint8_t)mKing[1] << 8;
    return mix(((uint64_t)mPieces[1] << 32 | mPieces[0]) ^ 0x243f6a8885a308d3ULL)
         ^ mix(cards ^ 0x13198a2e03707344ULL) ^ mix(kings ^ 0xa4093822299f31d0ULL);
  }

  // what observer cannot see of the opponent's order redrawn at random from the
  // cards that could be there: the cards after the front one, or the whole
  // order in the opening. The result is a state the observer cannot tell from
  // this one, for determinized search.
  template <typename Rng>
  void determinize(int observer, Rng& rng){
    int o = 1 - observer;
    int shown = mPos[o] + (front_revealed() and mPos[o] < mLen[o]);
    int hidden = mLen[o] - shown;
    if (hidden <= 0) return;
    int pool[NUM_CARDS], n = 0;
    for (int k = 0; k < NUM_CARDS; ++k){
      bool seen = false;
      for (int i = 0; i < shown; ++i) seen |= mOrder[o][i] == k;
      if (not seen) pool[n++] = k;
    }
    for (int i = 0; i < hidden; ++i){
      int j = i + (int)(rng() % (uint64_t)(n - i));
      s::swap(pool[i], pool[j]);
      mOrder[o][shown + i] = (int8_t)pool[i];
    }
  }

  // replaces the cards of player's current order that observer cannot see
  // (see determinize) with those of order, which must agree with the cards
  // observer can see
  void set_hidden_order(int player, const Order& order){
    int shown = mPos[player] + (front_revealed() and mPos[player] < mLen[player]);
    for (int i = 0; i < shown; ++i) assert(order[i] == mOrder[player][i]);
    for (int i = shown; i < mLen[player]; ++i) mOrder[player][i] = order[i];
  }

  static int move_action(int from, int to){ return from * NUM_CELLS + to; }
  static int order_action(const Order& order){ return FIRST_ORDER + encode_order(order); }

  // permutation index (0..119) <-> card order, in lexicographic order; the
  // first four cards of the 120 permutations are the 120 orders of 4 of 5
  static Order decode_order(int index){
    assert(index >= 0 and index < NUM_ORDERS);
    int left[NUM_CARDS] = {0, 1, 2, 3, 4};
    Order out{};
    for (int i = 0, f = 24; i < NUM_CARDS; ++i){
      int n = NUM_CARDS - i, d = index / f;
      index %= f;
      out[i] = (int8_t)left[d];
      for (int j = d; j + 1 < n; ++j) left[j] = left[j + 1];
      if (n > 1) f /= (n - 1);
    }
    return out;
  }
  // the order must name each card at most once; a fifth card of -1 is filled
  // in with the card left out
  static int encode_order(Order order){
    bool used[NUM_CARDS] = {};
    for (int i = 0; i < NUM_CARDS - 1; ++i) used[order[i]] = true;
    if (order[NUM_CARDS - 1] < 0)
      for (int k = 0; k < NUM_CARDS; ++k)
        if (not used[k]) order[NUM_CARDS - 1] = (int8_t)k;
    int index = 0;
    for (int i = 0, f = 24; i < NUM_CARDS; ++i){
      int smaller = 0;
      for (int j = i + 1; j < NUM_CARDS; ++j) smaller += order[j] < order[i];
      index += smaller * f;
      if (NUM_CARDS - i > 1) f /= (NUM_CARDS - i - 1);
    }
    return index;
  }

  // the whole state, hidden cards included: player 0 as K P, player 1 as k p,
  // the goals as *, and each order with the front card in brackets
  s::ostream& print(s::ostream& out) const {
    out << "   0 1 2 3 4\n";
    for (int r = 0; r < ROWS; ++r){
      out << r << " ";
      for (int c = 0; c < COLS; ++c){
        int i = r * COLS + c;
        char ch = (i == KING_START[0] or i == KING_START[1]) ? '*' : '.';
        if (mPieces[0] & bit(i)) ch = i == mKing[0] ? 'K' : 'P';
        if (mPieces[1] & bit(i)) ch = i == mKing[1] ? 'k' : 'p';
        out << ' ' << ch;
      }
      out << '\n';
    }
    for (int p = 0; p < 2; ++p){
      out << "player " << p << " cards:";
      for (int i = 0; i < mLen[p]; ++i){
        bool front = i == mPos[p];
        out << ' ' << (front ? "[" : "") << (i < mPos[p] ? "-" : "") << CARD_NAMES[mOrder[p][i]] << (front ? "]" : "");
      }
      out << '\n';
    }
    out << "ply " << mPly << ", ";
    if (mTerminal) out << (mWinner < 0 ? "draw" : mWinner == 0 ? "player 0 wins" : "player 1 wins") << '\n';
    else           out << "player " << (int)mPlayer << (mPhase == Phase::Order ? " to order\n" : " to move\n");
    return out;
  }

protected:
  static uint32_t bit(int i){ return 1U << i; }
  static uint64_t mix(uint64_t x){
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  s::array<uint32_t, 2> mPieces{};
  s::array<Order, 2>    mOrder{{{-1, -1, -1, -1, -1}, {-1, -1, -1, -1, -1}}};
  s::array<int8_t, 2>   mKing{};
  s::array<int8_t, 2>   mPos{};  // cards of the order played
  s::array<int8_t, 2>   mLen{};  // cards in the order
  int16_t               mPly = 0;
  int8_t                mPlayer = 0;
  int8_t                mWinner = -1;
  Phase                 mPhase = Phase::Order;
  bool                  mOpening = true;
  bool                  mTerminal = false;
};

using CardJanggi         = CardJanggiGame<CARD_JANGGI_RULES>;
using CardJanggiKingGoal = CardJanggiGame<CARD_JANGGI_KING_GOAL_RULES>;

template <CardJanggiRules R>
s::ostream& operator<<(s::ostream& out, const CardJanggiGame<R>& game){
  return game.print(out);
}

static_assert(MuZeroGame<CardJanggi>);

}  // namespace rlbg

#endif//RLBG_CARD_JANGGI
