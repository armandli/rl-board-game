#include <algorithm>
#include <random>

#include <gtest/gtest.h>

#include <card_janggi_solver.h>

namespace r = rlbg;

namespace {

// the solver's definition over the real game: full width, no pruning. known:
// cards of each player's order the search may use
template <typename G>
int reference(const G& g, int plies, std::array<int, 2> known, int selected = -1, int front = -1){
  const int p = g.to_play();
  if (g.is_terminal()) return g.outcome(p);
  if (plies <= 0) return 0;
  int best = -1;
  if (g.phase() == G::Phase::Order){
    for (int k = 0; k < G::NUM_CARDS; ++k){
      if (front >= 0 and k != front) continue;
      typename G::Order ord{};
      ord[0] = (int8_t)k;
      for (int i = 1, c = 0; c < G::NUM_CARDS; ++c)
        if (c != k) ord[i++] = (int8_t)c;
      G h = g;
      h.apply(G::order_action(ord));
      auto kn = known;
      kn[p] = 1;
      best = std::max(best, -reference(h, plies, kn));
    }
    return best;
  }
  if (known[p] == 0) return 0;
  r::ActionList<G::NUM_ACTIONS> legal;
  g.legal_actions(legal);
  for (int a : legal){
    if (selected >= 0 and a / G::NUM_CELLS != selected) continue;
    G h = g;
    h.apply(a);
    auto kn = known;
    kn[p] -= 1;
    int v = reference(h, plies - 1, kn);
    best = std::max(best, h.to_play() == p ? v : -v);
    if (h.is_terminal()) best = std::max(best, h.outcome(p));
  }
  return best;
}

template <typename G, r::CardJanggiRules R>
void compare(int games, int max_plies, uint64_t seed){
  std::mt19937_64 rng(seed);
  r::CardJanggiSolver<R> table(12), plain(0);
  int count[3] = {};
  r::ActionList<G::NUM_ACTIONS> legal;
  for (int i = 0; i < games; ++i){
    G g;
    while (not g.is_terminal()){
      if (not g.opening()){
        std::array<int, 2> known{g.order_size(0) - g.cards_played(0), g.order_size(1) - g.cards_played(1)};
        int plies = 1 + (int)(rng() % max_plies);
        int want = reference(g, plies, known);
        ASSERT_EQ(table.solve(g, plies), want) << "plies " << plies << "\n" << g;
        ASSERT_EQ(plain.solve(g, plies), want) << "plies " << plies << "\n" << g;
        ++count[want + 1];
        g.legal_actions(legal);
        if (g.phase() == G::Phase::Move and legal[0] != G::PASS){
          int from = legal[(int)(rng() % legal.size)] / G::NUM_CELLS;
          ASSERT_EQ(table.solve(g, plies, from), reference(g, plies, known, from)) << "from " << from << "\n" << g;
        } else if (g.phase() == G::Phase::Order){
          int front = (int)(rng() % G::NUM_CARDS);
          ASSERT_EQ(table.solve(g, plies, -1, front), reference(g, plies, known, -1, front)) << "front " << front << "\n" << g;
        }
      }
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % legal.size)]);
    }
  }
  EXPECT_GT(count[0], 0);
  EXPECT_GT(count[1], 0);
  EXPECT_GT(count[2], 0);
}

} // namespace

TEST(CardJanggiSolver, MatchesFullWidthSearch){
  compare<r::CardJanggi, r::CARD_JANGGI_RULES>(60, 4, 7);
}

TEST(CardJanggiSolver, MatchesFullWidthSearchKingGoal){
  compare<r::CardJanggiKingGoal, r::CARD_JANGGI_KING_GOAL_RULES>(25, 4, 8);
}

TEST(CardJanggiSolver, TableKeepsDeepResults){
  // with and without the table, on positions of random games
  std::mt19937_64 rng(9);
  r::CardJanggiSolver<> table(16), plain(0);
  r::ActionList<r::CardJanggi::NUM_ACTIONS> legal;
  for (int i = 0; i < 60; ++i){
    r::CardJanggi g;
    while (not g.is_terminal()){
      if (not g.opening()){
        int plies = 5 + (int)(rng() % 3);
        ASSERT_EQ(table.solve(g, plies), plain.solve(g, plies)) << "plies " << plies << "\n" << g;
      }
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % legal.size)]);
    }
  }
}
