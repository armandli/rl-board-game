#ifndef RLBG_CARD_JANGGI_SOLVER
#define RLBG_CARD_JANGGI_SOLVER

#include <cstdint>

#include <algorithm>
#include <array>
#include <bit>
#include <vector>

#include <card_janggi.h>

namespace rlbg {

namespace s = std;

// Depth limited exact solver for Card Janggi: whether the player to move
// wins (+1) or loses (-1) by force within a number of plies, or neither is
// proven (0). All cards are taken as known, so a caller without them solves
// determinized states.
//
// Negamax over bitboards. The jumps are symmetric, so the pieces that take
// the king or reach the goal with a card are one mask lookup: the last ply
// costs no move generation, and one ply earlier only the moves that answer
// every such threat are searched.
//
// A player who spends their order sets a new one of all five cards: its
// front card is searched (the opponent sees it before moving), the cards
// behind it stay unknown and lines that need them are unproven.
template <CardJanggiRules R = CARD_JANGGI_RULES>
struct CardJanggiSolver {
  using Inner = CardJanggiGame<R>;

  // log2 of the transposition table entries, 0 for no table
  explicit CardJanggiSolver(int table_bits = 14) : mTable(table_bits > 0 ? (size_t)1 << table_bits : 0) {}

  // result for the player to move. selected: the piece the player has to
  // move, -1 for any. front: the front card of the order being set when the
  // player has picked it already, -1 for any
  int solve(const Inner& g, int plies, int selected = -1, int front = -1){
    if (g.is_terminal() or g.opening()) return 0;
    if (R.max_plies) plies = s::min(plies, R.max_plies - 1 - g.plies());
    if (plies <= 0) return 0;
    State st;
    for (int p = 0; p < 2; ++p){
      st.pieces[p] = g.pieces(p);
      st.king[p] = (int8_t)g.king(p);
      st.len[p] = (int8_t)(g.order_size(p) - g.cards_played(p));
      st.cards[p] = 0;
      for (int i = st.len[p] - 1; i >= 0; --i)
        st.cards[p] = (uint16_t)(st.cards[p] << 3 | g.order(p)[g.cards_played(p) + i]);
    }
    int p = g.to_play();
    if (g.phase() == CardJanggiPhase::Order) return order(st, p, plies, -1, 1, front);
    return search(st, p, plies, -1, 1, selected);
  }

  uint64_t nodes() const { return mNodes; }

protected:
  struct State {
    uint32_t pieces[2];
    uint16_t cards[2];  // 3 bits each, the front card lowest
    int8_t   king[2];
    int8_t   len[2];    // cards left, UNKNOWN included
  };
  struct Entry {
    uint64_t key = 0;
    int8_t   depth = -1;
    int8_t   lower = -1;
    int8_t   upper = 1;
  };

  // stands for the cards behind the front one of an order set in the search
  static constexpr int UNKNOWN = 7;

  static uint32_t bit(int i){ return 1U << i; }

  // the pieces of p that win at once with card
  static uint32_t winners(const State& st, int p, int card){
    int o = 1 - p, goal = Inner::KING_START[o];
    uint32_t m = Inner::DESTINATIONS[card][st.king[o]];
    uint32_t to_goal = Inner::DESTINATIONS[card][goal];
    if constexpr (R.any_piece_goal) m |= to_goal;
    else                            m |= to_goal & bit(st.king[p]);
    return m & st.pieces[p];
  }

  // p sets a new order, then the opponent moves
  int order(State& st, int p, int plies, int alpha, int beta, int front){
    if (plies <= 0) return 0;
    int best = -1;
    for (int k = front >= 0 ? front : 0; k < (front >= 0 ? front + 1 : Inner::NUM_CARDS); ++k){
      st.cards[p] = (uint16_t)(k | UNKNOWN << 3);
      st.len[p] = 2;
      int v = -search(st, 1 - p, plies, -beta, -s::max(alpha, best), -1);
      best = s::max(best, v);
      if (best >= beta) break;
    }
    st.cards[p] = 0;
    st.len[p] = 0;
    return best;
  }

  int search(State& st, int p, int plies, int alpha, int beta, int selected){
    ++mNodes;
    const int o = 1 - p;
    const int card = st.cards[p] & 7;
    if (card == UNKNOWN) return 0;
    uint32_t own = st.pieces[p];
    uint32_t movers = selected >= 0 ? bit(selected) : own;
    if (winners(st, p, card) & movers) return 1;
    if (plies <= 1) return 0;

    uint64_t key = 0;
    Entry* entry = nullptr;
    const int alpha0 = alpha, beta0 = beta;
    if (plies >= 4 and selected < 0 and not mTable.empty()){
      key = hash(st, p);
      entry = &mTable[key & (mTable.size() - 1)];
      if (entry->key == key and entry->depth == plies){
        if (entry->lower == entry->upper) return entry->lower;
        alpha = s::max<int>(alpha, entry->lower);
        beta = s::min<int>(beta, entry->upper);
        if (alpha >= beta) return entry->lower >= beta ? entry->lower : entry->upper;
      }
    }

    // the card the opponent threatens to win with at once
    const int ocard = (st.cards[o] & 7) == UNKNOWN ? -1 : st.cards[o] & 7;
    const uint16_t cards = st.cards[p];
    st.cards[p] = (uint16_t)(cards >> 3);
    st.len[p] -= 1;
    const bool reorder = st.len[p] == 0;

    int best = -1;
    bool any = false;
    // captures first: they answer most threats and win most races
    for (int pass = 0; pass < 2 and best < beta; ++pass)
      for (uint32_t m = movers; m and best < beta; m &= m - 1){
        int from = s::countr_zero(m);
        uint32_t all = Inner::DESTINATIONS[card][from] & ~own;
        any = any or all;
        for (uint32_t d = pass == 0 ? all & st.pieces[o] : all & ~st.pieces[o]; d; d &= d - 1){
          int to = s::countr_zero(d);
          const uint32_t opieces = st.pieces[o];
          const int8_t king = st.king[p];
          st.pieces[p] = own ^ (bit(from) | bit(to));
          st.pieces[o] = opieces & ~bit(to);
          if (from == king) st.king[p] = (int8_t)to;
          int v;
          if (ocard >= 0 and winners(st, o, ocard)) v = -1;
          else if (reorder) v = order(st, p, plies - 1, s::max(alpha, best), beta, -1);
          else if (plies == 2) v = 0;
          else v = -search(st, o, plies - 1, -beta, -s::max(alpha, best), -1);
          st.pieces[p] = own;
          st.pieces[o] = opieces;
          st.king[p] = king;
          best = s::max(best, v);
          if (best >= beta) break;
        }
      }
    if (not any){
      // pass
      if (reorder) best = order(st, p, plies - 1, alpha, beta, -1);
      else         best = -search(st, o, plies - 1, -beta, -alpha, -1);
    }
    st.cards[p] = cards;
    st.len[p] += 1;

    if (entry){
      if (entry->key != key or entry->depth != plies) *entry = Entry{key, (int8_t)plies, -1, 1};
      // fail soft bounds on the window searched
      if (best > s::max(alpha0, alpha)) entry->lower = (int8_t)s::max<int>(entry->lower, best);
      if (best < s::min(beta0, beta))   entry->upper = (int8_t)s::min<int>(entry->upper, best);
    }
    return best;
  }

  static uint64_t mix(uint64_t x){
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  static uint64_t hash(const State& st, int p){
    // cards beyond len are zero bits, so len and the cards name the order
    uint64_t a = (uint64_t)st.pieces[0] | (uint64_t)st.pieces[1] << 32;
    uint64_t b = (uint64_t)st.cards[0] | (uint64_t)st.cards[1] << 16 | (uint64_t)st.king[0] << 32 | (uint64_t)st.king[1] << 40 |
                 (uint64_t)st.len[0] << 48 | (uint64_t)st.len[1] << 52 | (uint64_t)p << 56;
    return mix(a + 0x9e3779b97f4a7c15ULL) ^ mix(b * 3 + 0x6a09e667f3bcc909ULL);
  }

  s::vector<Entry> mTable;
  uint64_t         mNodes = 0;
};

}  // namespace rlbg

#endif//RLBG_CARD_JANGGI_SOLVER
