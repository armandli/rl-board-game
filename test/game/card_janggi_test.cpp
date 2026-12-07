#include <algorithm>
#include <bit>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include <card_janggi.h>

namespace r = rlbg;

using G = r::CardJanggi;
using Phase = G::Phase;
using Order = G::Order;

namespace {

constexpr int cell(int r, int c){ return r * 5 + c; }
constexpr uint32_t bit(int i){ return 1U << i; }
int mv(int from, int to){ return G::move_action(from, to); }

template <typename Game>
std::vector<int> actions(const Game& g){
  r::ActionList<Game::NUM_ACTIONS> list;
  g.legal_actions(list);
  return std::vector<int>(list.begin(), list.end());
}

template <typename Game>
void play(Game& g, const std::vector<int>& seq){
  for (int a : seq){
    ASSERT_TRUE(g.is_legal(a)) << "action " << a << "\n" << g;
    g.apply(a);
  }
}

// sets up positions directly; both orders set, player 0 to move
template <r::CardJanggiRules R>
struct Position : r::CardJanggiGame<R> {
  using Base = r::CardJanggiGame<R>;

  void set(uint32_t p0, int k0, uint32_t p1, int k1, Order o0, Order o1, int player = 0){
    this->mPieces = {p0, p1};
    this->mKing = {(int8_t)k0, (int8_t)k1};
    this->mOrder = {o0, o1};
    this->mLen = {5, 5};
    this->mPos = {0, 0};
    this->mOpening = false;
    this->mPhase = Phase::Move;
    this->mPlayer = (int8_t)player;
  }
};

// independent move generation from the card descriptions
std::vector<std::pair<int, int>> jumps(int card){
  std::vector<std::pair<int, int>> out;
  for (int dr = -2; dr <= 2; ++dr)
    for (int dc = -2; dc <= 2; ++dc){
      int ar = std::abs(dr), ac = std::abs(dc);
      bool ok = false;
      switch (card){
      case G::RAT:      ok = ar + ac == 1; break;
      case G::HORSE:    ok = (ar == 1 and ac == 2) or (ar == 2 and ac == 1); break;
      case G::MONKEY:   ok = ar <= 1 and ac <= 1 and ar + ac > 0; break;
      case G::ELEPHANT: ok = ar == ac and ar > 0; break;
      case G::GIRAFFE:  ok = (ar == 2 and ac == 0) or (ar == 0 and ac == 2); break;
      }
      if (ok) out.push_back({dr, dc});
    }
  return out;
}

std::set<int> slow_moves(const G& g){
  std::set<int> out;
  int p = g.to_play(), card = g.front_card(p);
  for (int from = 0; from < 30; ++from){
    if (not (g.pieces(p) & bit(from))) continue;
    for (auto [dr, dc] : jumps(card)){
      int r = from / 5 + dr, c = from % 5 + dc;
      if (r < 0 or r > 5 or c < 0 or c > 4) continue;
      if (g.pieces(p) & bit(cell(r, c))) continue;
      out.insert(mv(from, cell(r, c)));
    }
  }
  if (out.empty()) out.insert(G::PASS);
  return out;
}

const Order RHMEG{G::RAT, G::HORSE, G::MONKEY, G::ELEPHANT, G::GIRAFFE};

}  // namespace

TEST(CardJanggi, StartPosition){
  G g;
  EXPECT_EQ(g.pieces(0), bit(cell(5, 1)) | bit(cell(5, 2)) | bit(cell(5, 3)) | bit(cell(4, 2)));
  EXPECT_EQ(g.pieces(1), bit(cell(0, 1)) | bit(cell(0, 2)) | bit(cell(0, 3)) | bit(cell(1, 2)));
  EXPECT_EQ(g.king(0), cell(5, 2));
  EXPECT_EQ(g.king(1), cell(0, 2));
  EXPECT_EQ(g.phase(), Phase::Order);
  EXPECT_EQ(g.to_play(), 0);
  EXPECT_TRUE(g.opening());
  EXPECT_FALSE(g.front_revealed());
  EXPECT_EQ(actions(g).size(), 120u);
  EXPECT_FALSE(g.is_legal(G::PASS));
  EXPECT_FALSE(g.is_legal(mv(cell(4, 2), cell(3, 2))));
}

TEST(CardJanggi, OrderCodes){
  std::set<std::vector<int>> fives, fours;
  for (int i = 0; i < G::NUM_ORDERS; ++i){
    Order o = G::decode_order(i);
    EXPECT_EQ(G::encode_order(o), i);
    fives.insert(std::vector<int>(o.begin(), o.end()));
    fours.insert(std::vector<int>(o.begin(), o.begin() + 4));
    Order four = o;
    four[4] = -1;
    EXPECT_EQ(G::encode_order(four), i);
    // lexicographic
    if (i > 0) EXPECT_LT(G::decode_order(i - 1), o);
  }
  EXPECT_EQ(fives.size(), 120u);
  EXPECT_EQ(fours.size(), 120u);
  for (auto& o : fives) EXPECT_EQ(std::set<int>(o.begin(), o.end()).size(), 5u);
}

TEST(CardJanggi, OpeningOrders){
  G g;
  Order o0{G::HORSE, G::RAT, G::MONKEY, G::GIRAFFE, G::ELEPHANT};
  play(g, {G::order_action(o0)});
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_EQ(g.phase(), Phase::Order);
  EXPECT_EQ(g.order_length(1), 4);
  EXPECT_EQ(g.hidden_cards(0), 5);
  // player 1 leaves the giraffe out
  play(g, {G::order_action({G::MONKEY, G::RAT, G::ELEPHANT, G::HORSE, -1})});
  EXPECT_FALSE(g.opening());
  EXPECT_TRUE(g.front_revealed());
  EXPECT_EQ(g.phase(), Phase::Move);
  EXPECT_EQ(g.to_play(), 0);
  EXPECT_EQ(g.order_size(0), 5);
  EXPECT_EQ(g.order_size(1), 4);
  EXPECT_EQ(g.order(1)[4], -1);
  EXPECT_EQ(g.front_card(0), G::HORSE);
  EXPECT_EQ(g.front_card(1), G::MONKEY);
  EXPECT_EQ(g.hidden_cards(0), 4);
  EXPECT_EQ(g.hidden_cards(1), 3);
  auto a = actions(g);
  EXPECT_EQ(std::set<int>(a.begin(), a.end()), slow_moves(g));
}

TEST(CardJanggi, CardCycles){
  // player 1 runs out after the 8th ply and orders again before player 0's
  // 5th move; player 0 orders again right after it
  G g;
  play(g, {G::order_action(RHMEG), G::order_action(RHMEG)});
  std::mt19937_64 rng(1);
  std::vector<int> movers;
  for (int ply = 0; ply < 8; ++ply){
    ASSERT_EQ(g.phase(), Phase::Move);
    movers.push_back(g.to_play());
    auto a = actions(g);
    g.apply(a[0]);
    ASSERT_FALSE(g.is_terminal()) << g;
  }
  EXPECT_EQ(movers, (std::vector<int>{0, 1, 0, 1, 0, 1, 0, 1}));
  EXPECT_EQ(g.phase(), Phase::Order);
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_EQ(g.order_length(1), 5);
  EXPECT_EQ(g.front_card(1), -1);
  EXPECT_EQ(g.front_card(0), G::GIRAFFE);
  play(g, {G::order_action({G::GIRAFFE, G::ELEPHANT, G::MONKEY, G::HORSE, G::RAT})});
  EXPECT_EQ(g.to_play(), 0);
  EXPECT_EQ(g.front_card(1), G::GIRAFFE);
  EXPECT_EQ(g.hidden_cards(1), 4);
  g.apply(actions(g)[0]);
  EXPECT_EQ(g.phase(), Phase::Order);
  EXPECT_EQ(g.to_play(), 0);
  play(g, {G::order_action(RHMEG)});
  EXPECT_EQ(g.phase(), Phase::Move);
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_EQ(g.front_card(1), G::GIRAFFE);
  EXPECT_EQ(g.front_card(0), G::RAT);
  EXPECT_EQ(g.plies(), 9);
}

TEST(CardJanggi, CardDestinations){
  Position<r::CARD_JANGGI_RULES> g;
  g.set(0, cell(5, 2), 0, cell(0, 2), RHMEG, RHMEG);
  int c = cell(2, 2);
  EXPECT_EQ(std::popcount(g.destinations(0, G::RAT, c)), 4);
  EXPECT_EQ(std::popcount(g.destinations(0, G::HORSE, c)), 8);
  EXPECT_EQ(std::popcount(g.destinations(0, G::MONKEY, c)), 8);
  EXPECT_EQ(std::popcount(g.destinations(0, G::ELEPHANT, c)), 8);
  EXPECT_EQ(std::popcount(g.destinations(0, G::GIRAFFE, c)), 4);
  // corners and edges cut the jumps off
  EXPECT_EQ(g.destinations(0, G::ELEPHANT, cell(0, 0)), bit(cell(1, 1)) | bit(cell(2, 2)));
  EXPECT_EQ(g.destinations(0, G::HORSE, cell(0, 0)), bit(cell(1, 2)) | bit(cell(2, 1)));
  EXPECT_EQ(g.destinations(0, G::GIRAFFE, cell(5, 4)), bit(cell(3, 4)) | bit(cell(5, 2)));
}

TEST(CardJanggi, JumpsOverPiecesButNotOntoOwn){
  Position<r::CARD_JANGGI_RULES> g;
  // player 0's giraffe from (3,2) jumps over its own (2,2) and the enemy (4,2)
  g.set(bit(cell(3, 2)) | bit(cell(2, 2)) | bit(cell(3, 0)), cell(3, 0),
        bit(cell(4, 2)) | bit(cell(0, 4)), cell(0, 4),
        {G::GIRAFFE, G::RAT, G::HORSE, G::MONKEY, G::ELEPHANT}, RHMEG);
  // (3,0) is player 0's own king
  EXPECT_EQ(g.destinations(0, G::GIRAFFE, cell(3, 2)), bit(cell(1, 2)) | bit(cell(5, 2)) | bit(cell(3, 4)));
  EXPECT_TRUE(g.is_legal(mv(cell(3, 2), cell(1, 2))));
  EXPECT_FALSE(g.is_legal(mv(cell(3, 2), cell(3, 0))));
  EXPECT_FALSE(g.is_legal(mv(cell(3, 2), cell(4, 2))));
  EXPECT_FALSE(g.is_legal(G::PASS));
}

TEST(CardJanggi, CaptureRemovesPiece){
  Position<r::CARD_JANGGI_RULES> g;
  g.set(bit(cell(3, 2)) | bit(cell(5, 0)), cell(5, 0),
        bit(cell(2, 2)) | bit(cell(0, 4)), cell(0, 4), RHMEG, RHMEG);
  play(g, {mv(cell(3, 2), cell(2, 2))});
  EXPECT_FALSE(g.is_terminal());
  EXPECT_EQ(g.pieces(0), bit(cell(2, 2)) | bit(cell(5, 0)));
  EXPECT_EQ(g.pieces(1), bit(cell(0, 4)));
  EXPECT_EQ(g.to_play(), 1);
}

TEST(CardJanggi, CapturingTheKingWins){
  Position<r::CARD_JANGGI_RULES> g;
  g.set(bit(cell(3, 2)) | bit(cell(5, 0)), cell(5, 0),
        bit(cell(2, 2)) | bit(cell(0, 4)), cell(2, 2), RHMEG, RHMEG);
  play(g, {mv(cell(3, 2), cell(2, 2))});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.winner(), 0);
  EXPECT_EQ(g.outcome(0), 1);
  EXPECT_EQ(g.outcome(1), -1);
  EXPECT_TRUE(actions(g).empty());
}

TEST(CardJanggi, ReachingTheGoalWins){
  // player 1's pawn reaches player 0's king start square (5,2)
  Position<r::CARD_JANGGI_RULES> g;
  g.set(bit(cell(3, 0)) | bit(cell(5, 4)), cell(3, 0),
        bit(cell(4, 2)) | bit(cell(0, 0)), cell(0, 0), RHMEG, RHMEG, 1);
  play(g, {mv(cell(4, 2), cell(5, 2))});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.winner(), 1);

  // only the king counts under the king goal rules
  Position<r::CARD_JANGGI_KING_GOAL_RULES> k;
  k.set(bit(cell(3, 0)) | bit(cell(5, 4)), cell(3, 0),
        bit(cell(4, 2)) | bit(cell(4, 0)), cell(4, 0), RHMEG, RHMEG, 1);
  play(k, {mv(cell(4, 2), cell(5, 2))});
  EXPECT_FALSE(k.is_terminal());
  k.set(bit(cell(3, 4)) | bit(cell(5, 4)), cell(3, 4),
        bit(cell(4, 2)) | bit(cell(4, 0)), cell(4, 2), RHMEG, RHMEG, 1);
  play(k, {mv(cell(4, 2), cell(5, 2))});
  EXPECT_TRUE(k.is_terminal());
  EXPECT_EQ(k.winner(), 1);
}

TEST(CardJanggi, PassNeverHappens){
  // with no move, every jump of every piece lands on an own piece, so the
  // pieces fill whole components of the card's jump graph; every component
  // has more cells than the 4 pieces a player starts with
  for (int card = 0; card < G::NUM_CARDS; ++card){
    uint32_t seen = 0;
    for (int start = 0; start < 30; ++start){
      if (seen & bit(start)) continue;
      uint32_t comp = bit(start), prev = 0;
      while (comp != prev){
        prev = comp;
        for (uint32_t m = prev; m; m &= m - 1) comp |= G::DESTINATIONS[card][std::countr_zero(m)];
      }
      seen |= comp;
      EXPECT_GT(std::popcount(comp), 4) << G::CARD_NAMES[card] << " from " << start;
    }
  }
}

TEST(CardJanggi, RandomGamesMatchSlowGeneration){
  std::mt19937_64 rng(7);
  r::ActionList<G::NUM_ACTIONS> legal;
  int wins[2] = {}, draws = 0;
  for (int game = 0; game < 2000; ++game){
    G g;
    std::set<uint64_t> hashes;
    while (not g.is_terminal()){
      g.legal_actions(legal);
      ASSERT_GT(legal.size, 0);
      if (g.phase() == Phase::Move){
        ASSERT_EQ(std::set<int>(legal.begin(), legal.end()), slow_moves(g)) << g;
        ASSERT_FALSE(g.is_legal(G::PASS));
        ASSERT_TRUE(g.pieces(g.to_play()) & bit(g.king(g.to_play())));
        ASSERT_EQ(g.pieces(0) & g.pieces(1), 0U);
      } else {
        ASSERT_EQ(legal.size, G::NUM_ORDERS);
      }
      for (int a : legal) ASSERT_TRUE(g.is_legal(a));
      int a = legal[(int)(rng() % (uint64_t)legal.size)];
      uint64_t h = g.hash();
      g.apply(a);
      ASSERT_NE(g.hash(), h);
    }
    ASSERT_LE(g.plies(), 200);
    if (g.winner() < 0){
      ++draws;
      EXPECT_EQ(g.plies(), 200);
      EXPECT_EQ(g.outcome(0), 0);
    } else {
      ++wins[g.winner()];
      EXPECT_EQ(g.outcome(g.winner()), 1);
      EXPECT_EQ(g.outcome(1 - g.winner()), -1);
    }
  }
  EXPECT_GT(wins[0], 0);
  EXPECT_GT(wins[1], 0);
}

TEST(CardJanggi, PlyLimitDraws){
  Position<r::CARD_JANGGI_RULES> g;
  g.set(bit(cell(5, 0)), cell(5, 0), bit(cell(0, 4)), cell(0, 4), RHMEG, RHMEG);
  std::mt19937_64 rng(3);
  while (not g.is_terminal()){
    if (g.phase() == Phase::Order){
      g.apply(G::order_action(RHMEG));
      continue;
    }
    // king 0 stays on columns 0-1 and king 1 on 3-4, off the goal column 2
    auto a = actions(g);
    std::vector<int> safe;
    for (int x : a){
      int to = x % 30;
      if (to % 5 != 2 and std::abs(to % 5 - g.king(g.to_play()) % 5) <= 1) safe.push_back(x);
    }
    ASSERT_FALSE(safe.empty()) << g;
    g.apply(safe[rng() % safe.size()]);
  }
  EXPECT_EQ(g.plies(), 200);
  EXPECT_EQ(g.winner(), -1);
  EXPECT_EQ(g.outcome(0), 0);
  EXPECT_EQ(g.outcome(1), 0);
}

TEST(CardJanggi, DeterminizeRedrawsOnlyHiddenCards){
  std::mt19937_64 rng(11);
  // opening: player 1, ordering, cannot see any of player 0's order
  G g;
  play(g, {G::order_action(RHMEG)});
  std::set<int> fronts;
  for (int i = 0; i < 200; ++i){
    G d = g;
    d.determinize(1, rng);
    fronts.insert(d.front_card(0));
    EXPECT_EQ(std::set<int>(d.order(0).begin(), d.order(0).end()).size(), 5u);
  }
  EXPECT_EQ(fronts.size(), 5u);

  // after the opening: player 1's left out card and its cards after the front
  play(g, {G::order_action({G::MONKEY, G::RAT, G::ELEPHANT, G::HORSE, -1})});
  std::set<std::vector<int>> seen;
  for (int i = 0; i < 400; ++i){
    G d = g;
    d.determinize(0, rng);
    EXPECT_EQ(d.order(0), g.order(0));           // own order untouched
    EXPECT_EQ(d.front_card(1), G::MONKEY);       // revealed
    EXPECT_EQ(d.order_size(1), 4);
    EXPECT_EQ(d.order(1)[4], -1);
    std::vector<int> rest(d.order(1).begin() + 1, d.order(1).begin() + 4);
    EXPECT_EQ(std::count(rest.begin(), rest.end(), (int)G::MONKEY), 0);
    EXPECT_EQ(std::set<int>(rest.begin(), rest.end()).size(), 3u);
    seen.insert(rest);
    EXPECT_FALSE(d.is_terminal());
  }
  // 3 of the 4 other cards in any order
  EXPECT_EQ(seen.size(), 24u);

  // played cards stay put
  g.apply(actions(g)[0]);
  g.apply(actions(g)[0]);
  ASSERT_EQ(g.to_play(), 0);
  for (int i = 0; i < 50; ++i){
    G d = g;
    d.determinize(0, rng);
    EXPECT_EQ(d.order(1)[0], G::MONKEY);
    EXPECT_EQ(d.front_card(1), G::RAT);
  }
}
