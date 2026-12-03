#include <algorithm>
#include <bit>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include <wall_go_v2.h>

namespace r = rlbg;

using G = r::WallGoV2;
using Phase = G::Phase;

namespace {

constexpr int cell(int r, int c){ return r * 7 + c; }
constexpr int east(int r, int c){ return G::FIRST_EDGE + r * 6 + c; }
constexpr int south(int r, int c){ return G::FIRST_EDGE + 42 + r * 7 + c; }
constexpr uint64_t bit(int i){ return 1ULL << i; }

template <typename Game>
std::vector<int> actions(const Game& g){
  r::ActionList<Game::NUM_ACTIONS> list;
  g.legal_actions(list);
  std::vector<int> out(list.begin(), list.end());
  std::sort(out.begin(), out.end());
  return out;
}

template <typename Game>
void play(Game& g, const std::vector<int>& seq){
  for (int a : seq){
    ASSERT_TRUE(g.is_legal(a)) << "action " << a << "\n" << g;
    g.apply(a);
  }
}

std::vector<int> cells_of(uint64_t bits){
  std::vector<int> out;
  for (; bits; bits &= bits - 1) out.push_back(std::countr_zero(bits));
  return out;
}

// sets up positions directly
template <r::WallGoV2Rules R>
struct Position : r::WallGoV2Game<R> {
  using Base = r::WallGoV2Game<R>;

  // pieces[p] = {rounds, squares}; starts player 0's turn
  void set(const std::vector<std::pair<uint64_t, uint64_t>>& pieces, uint64_t we = 0, uint64_t ws = 0){
    for (int p = 0; p < Base::NUM_PLAYERS; ++p){
      this->mRound[p] = pieces[p].first;
      this->mSquare[p] = pieces[p].second;
    }
    this->mWallE = we;
    this->mWallS = ws;
    this->mPlaced = Base::NUM_PLAYERS * Base::PIECES;
    this->mPlayer = 0;
    this->mPhase = Phase::Select;
    this->update(true);
  }
};

// independent move generation over coordinates
template <typename Game>
bool blocked(const Game& g, int from, int dr, int dc){
  int r = from / 7, c = from % 7, nr = r + dr, nc = c + dc;
  if (nr < 0 or nr > 6 or nc < 0 or nc > 6) return true;
  if (dc == 1 and ((g.walls_east() >> from) & 1)) return true;
  if (dc == -1 and ((g.walls_east() >> (from - 1)) & 1)) return true;
  if (dr == 1 and ((g.walls_south() >> from) & 1)) return true;
  if (dr == -1 and ((g.walls_south() >> (from - 7)) & 1)) return true;
  return (g.occupied() >> (nr * 7 + nc)) & 1;
}

template <typename Game>
uint64_t slow_destinations(const Game& g, int from, bool round){
  const int dirs[4][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
  uint64_t out = 0;
  for (auto& [dr, dc] : dirs){
    if (blocked(g, from, dr, dc)) continue;
    int mid = from + dr * 7 + dc;
    out |= bit(mid);
    if (round){
      for (auto& [er, ec] : dirs)
        if (er * dr + ec * dc == 0 and not blocked(g, mid, er, ec)) out |= bit(mid + er * 7 + ec);
    } else if (not blocked(g, mid, dr, dc)) out |= bit(mid + dr * 7 + dc);
  }
  return out;
}

// whether some region holds pieces of two players, by flood fill
template <typename Game>
bool slow_contested(const Game& g){
  for (int a = 0; a < Game::NUM_PLAYERS; ++a){
    uint64_t others = g.occupied() & ~g.pieces(a);
    for (int c : cells_of(g.pieces(a)))
      if (g.region(bit(c)) & others) return true;
  }
  return false;
}

}  // namespace

TEST(WallGoV2, Placement){
  G g;
  EXPECT_EQ(g.phase(), Phase::Place);
  EXPECT_EQ(actions(g).size(), 49u);
  // round pieces first, one per player per round, then square pieces
  play(g, {cell(0, 0), cell(6, 6), cell(0, 1), cell(6, 5)});
  EXPECT_TRUE(g.placing_square());
  play(g, {cell(1, 0), cell(5, 6), cell(1, 1)});
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_FALSE(g.is_legal(cell(1, 1)));
  play(g, {cell(5, 5)});
  EXPECT_EQ(g.rounds(0), bit(cell(0, 0)) | bit(cell(0, 1)));
  EXPECT_EQ(g.squares(0), bit(cell(1, 0)) | bit(cell(1, 1)));
  EXPECT_EQ(g.rounds(1), bit(cell(6, 6)) | bit(cell(6, 5)));
  EXPECT_EQ(g.squares(1), bit(cell(5, 6)) | bit(cell(5, 5)));
  EXPECT_EQ(g.phase(), Phase::Select);
  EXPECT_EQ(g.to_play(), 0);
  EXPECT_FALSE(g.is_terminal());
}

TEST(WallGoV2, SquareMovesInAStraightLine){
  Position<r::WALL_GO_V2_RULES> g;
  g.set({{bit(cell(6, 6)) | bit(cell(6, 5)), bit(cell(3, 3)) | bit(cell(0, 0))},
         {bit(cell(5, 3)) | bit(cell(6, 0)), bit(cell(0, 6)) | bit(cell(5, 6))}},
        bit(cell(3, 3)));  // wall east of (3,3)
  // west 1 and 2, north 1 and 2, south 1 (then blocked by a piece), east walled
  std::vector<int> want = {cell(1, 3), cell(2, 3), cell(3, 1), cell(3, 2), cell(4, 3)};
  std::sort(want.begin(), want.end());
  EXPECT_EQ(cells_of(g.destinations(cell(3, 3))), want);
  play(g, {cell(3, 3)});
  EXPECT_EQ(g.phase(), Phase::Move);
  // a piece never stays put
  EXPECT_FALSE(g.is_legal(cell(3, 3)));
  EXPECT_FALSE(g.is_legal(cell(2, 2)));
  play(g, {cell(1, 3)});
  EXPECT_EQ(g.squares(0), bit(cell(1, 3)) | bit(cell(0, 0)));
  EXPECT_EQ(g.phase(), Phase::Wall);
  // the 4 edges of the moved piece's cell
  EXPECT_EQ(actions(g), (std::vector<int>{east(1, 2), east(1, 3), south(0, 3), south(1, 3)}));
}

TEST(WallGoV2, RoundMovesOneStepThenTurns){
  Position<r::WALL_GO_V2_RULES> g;
  g.set({{bit(cell(3, 3)) | bit(cell(6, 6)), bit(cell(0, 0)) | bit(cell(6, 5))},
         {bit(cell(2, 3)) | bit(cell(6, 0)), bit(cell(0, 6)) | bit(cell(5, 6))}},
        bit(cell(3, 3)));  // wall east of (3,3)
  // north is occupied and east walled: west then north or south, south then
  // west or east
  std::vector<int> want = {cell(3, 2), cell(4, 3), cell(2, 2), cell(4, 2), cell(4, 4)};
  std::sort(want.begin(), want.end());
  EXPECT_EQ(cells_of(g.destinations(cell(3, 3))), want);
  // no straight 2 step moves
  EXPECT_FALSE((g.destinations(cell(3, 3)) >> cell(3, 1)) & 1);
  EXPECT_FALSE((g.destinations(cell(3, 3)) >> cell(5, 3)) & 1);
  // open board: 4 neighbours and 4 diagonals
  Position<r::WALL_GO_V2_RULES> h;
  h.set({{bit(cell(3, 3)) | bit(cell(6, 6)), bit(cell(0, 0)) | bit(cell(6, 5))},
         {bit(cell(0, 3)) | bit(cell(6, 0)), bit(cell(0, 6)) | bit(cell(5, 6))}});
  EXPECT_EQ(std::popcount(h.destinations(cell(3, 3))), 8);
}

TEST(WallGoV2, MovesMatchSlowGeneration){
  std::mt19937_64 rng(3);
  r::ActionList<G::NUM_ACTIONS> legal;
  for (int game = 0; game < 200; ++game){
    G g;
    while (not g.is_terminal()){
      if (g.phase() == Phase::Select)
        for (int p = 0; p < 2; ++p)
          for (int c : cells_of(g.pieces(p))){
            bool round = (g.rounds(p) >> c) & 1;
            ASSERT_EQ(g.destinations(c), slow_destinations(g, c, round)) << g;
            EXPECT_FALSE((g.destinations(c) >> c) & 1);
          }
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % (uint64_t)legal.size)]);
    }
  }
}

TEST(WallGoV2, LargestRegionBreaksTies){
  // full walls under rows 0, 1, 3: rows 0 and 1 apart, rows 2-3 together
  uint64_t row_walls = 0;
  for (int c = 0; c < 7; ++c) row_walls |= bit(cell(0, c)) | bit(cell(1, c)) | bit(cell(3, c));
  Position<r::WALL_GO_V2_RULES> g;
  g.set({{bit(cell(0, 0)) | bit(cell(1, 0)), bit(cell(0, 1)) | bit(cell(1, 1))},
         {bit(cell(2, 0)) | bit(cell(3, 0)), bit(cell(2, 1)) | bit(cell(3, 1))}},
        0, row_walls);
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.score(0), (G::Score{14, 7}));
  EXPECT_EQ(g.score(1), (G::Score{14, 14}));
  EXPECT_EQ(g.outcome(0), -1);
  EXPECT_EQ(g.outcome(1), 1);

  // rows 2 and 3 apart too: equal on both counts, a draw
  Position<r::WALL_GO_V2_RULES> h;
  h.set({{bit(cell(0, 0)) | bit(cell(1, 0)), bit(cell(0, 1)) | bit(cell(1, 1))},
         {bit(cell(2, 0)) | bit(cell(3, 0)), bit(cell(2, 1)) | bit(cell(3, 1))}},
        0, row_walls | (0x7fULL << cell(2, 0)));
  EXPECT_TRUE(h.is_terminal());
  EXPECT_EQ(h.outcome(0), 0);
  EXPECT_EQ(h.outcome(1), 0);

  // more cells wins over a larger region
  Position<r::WALL_GO_V2_RULES> k;
  uint64_t walls = (0x7fULL << cell(0, 0)) | (0x7fULL << cell(4, 0));
  k.set({{bit(cell(0, 0)) | bit(cell(6, 0)), bit(cell(0, 1)) | bit(cell(6, 1))},
         {bit(cell(2, 0)) | bit(cell(3, 0)), bit(cell(2, 1)) | bit(cell(3, 1))}},
        0, walls);
  EXPECT_EQ(k.score(0), (G::Score{21, 14}));
  EXPECT_EQ(k.score(1), (G::Score{28, 28}));
  EXPECT_EQ(k.outcome(1), 1);
}

TEST(WallGoV2, TwoPlayersHaveNoBreaker){
  Position<r::WALL_GO_V2_RULES> g;
  g.set({{bit(cell(3, 3)) | bit(cell(6, 6)), bit(cell(0, 0)) | bit(cell(6, 5))},
         {bit(cell(0, 3)) | bit(cell(6, 0)), bit(cell(0, 6)) | bit(cell(5, 6))}},
        bit(cell(3, 4)));  // wall east of (3,4)
  EXPECT_FALSE(g.breaker_left(0));
  play(g, {cell(3, 3), cell(3, 4)});
  // only the 3 free edges
  EXPECT_EQ(actions(g), (std::vector<int>{east(3, 3), south(2, 4), south(3, 4)}));
}

TEST(WallGoV2, ThreePlayerPlacementAndTurnOrder){
  r::WallGoV2P3 g;
  for (int i = 0; i < 6; ++i){
    EXPECT_EQ(g.to_play(), i % 3);
    EXPECT_EQ(g.placing_square(), i >= 3);
    play(g, {cell(i, i)});
  }
  EXPECT_EQ(g.phase(), Phase::Select);
  for (int p = 0; p < 3; ++p){
    EXPECT_EQ(g.rounds(p), bit(cell(p, p)));
    EXPECT_EQ(g.squares(p), bit(cell(p + 3, p + 3)));
  }
  play(g, {cell(0, 0), cell(0, 1), east(0, 1)});
  EXPECT_EQ(g.to_play(), 1);
  play(g, {cell(1, 1), cell(1, 2), east(1, 2)});
  EXPECT_EQ(g.to_play(), 2);
  play(g, {cell(2, 2), cell(2, 3), east(2, 3)});
  EXPECT_EQ(g.to_play(), 0);
}

TEST(WallGoV2, WallBreakerOncePerGame){
  Position<r::WALL_GO_V2_3P_RULES> g;
  // player 0's round piece on (3,3) with walls east and south of (3,4)
  g.set({{bit(cell(3, 3)), bit(cell(0, 0))},
         {bit(cell(6, 6)), bit(cell(6, 0))},
         {bit(cell(0, 6)), bit(cell(5, 5))}},
        bit(cell(3, 4)), bit(cell(3, 4)));
  EXPECT_TRUE(g.breaker_left(0));
  play(g, {cell(3, 3), cell(3, 4)});
  // every edge of the cell: free ones to place, walled ones to break
  EXPECT_EQ(actions(g), (std::vector<int>{east(3, 3), east(3, 4), south(2, 4), south(3, 4)}));
  play(g, {east(3, 4)});
  EXPECT_FALSE((g.walls_east() >> cell(3, 4)) & 1);
  EXPECT_EQ(g.walls_left(0), 20);
  EXPECT_FALSE(g.breaker_left(0));
  EXPECT_TRUE(g.breaker_left(1));
  EXPECT_EQ(g.to_play(), 1);
  play(g, {cell(6, 6), cell(6, 5), east(6, 4)});
  play(g, {cell(0, 6), cell(0, 5), east(0, 4)});
  // used: only free edges now
  play(g, {cell(3, 4), cell(3, 5)});
  EXPECT_FALSE(g.is_legal(south(3, 4)));
  EXPECT_EQ(actions(g), (std::vector<int>{east(3, 4), east(3, 5), south(2, 5), south(3, 5)}));
}

TEST(WallGoV2, BreakingReopensARegion){
  // player 0 walls its round piece into the top left corner, then breaks the
  // corner open again with its square piece
  Position<r::WALL_GO_V2_3P_RULES> g;
  g.set({{bit(cell(0, 1)), bit(cell(3, 0))},
         {bit(cell(6, 6)), bit(cell(6, 0))},
         {bit(cell(0, 6)), bit(cell(4, 4))}},
        0, bit(cell(0, 0)));
  play(g, {cell(0, 1), cell(0, 0), east(0, 0)});
  EXPECT_EQ(g.territory(0), bit(cell(0, 0)));
  EXPECT_FALSE(g.is_terminal());
  play(g, {cell(6, 6), cell(6, 5), east(6, 4)});
  play(g, {cell(0, 6), cell(0, 5), east(0, 4)});
  play(g, {cell(3, 0), cell(1, 0), south(0, 0)});
  EXPECT_FALSE((g.walls_south() >> cell(0, 0)) & 1);
  EXPECT_EQ(g.territory(0), 0u);
  EXPECT_TRUE(g.region(bit(cell(0, 0))) & bit(cell(6, 6)));
  EXPECT_FALSE(g.is_terminal());
}

TEST(WallGoV2, CannotActPasses){
  Position<r::WALL_GO_V2_3P_RULES> g;
  // player 0's pieces boxed in by player 1's pieces
  g.set({{bit(cell(0, 0)), bit(cell(0, 1))},
         {bit(cell(1, 0)), bit(cell(1, 1))},
         {bit(cell(0, 2)), bit(cell(5, 5))}});
  EXPECT_EQ(g.movable(0), 0u);
  EXPECT_EQ(actions(g), std::vector<int>{G::PASS});
  play(g, {G::PASS});
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_EQ(g.phase(), Phase::Select);
}

template <typename Game>
void random_games(int n, uint64_t seed){
  std::mt19937_64 rng(seed);
  r::ActionList<Game::NUM_ACTIONS> legal;
  for (int game = 0; game < n; ++game){
    Game g;
    int steps = 0;
    while (not g.is_terminal()){
      ASSERT_LT(++steps, 2000);
      g.legal_actions(legal);
      ASSERT_GT(legal.size, 0) << g;
      std::set<int> ls(legal.begin(), legal.end());
      for (int a = 0; a < Game::NUM_ACTIONS; ++a) ASSERT_EQ(g.is_legal(a), ls.count(a) == 1) << a << '\n' << g;
      if (g.phase() == Phase::Select) ASSERT_TRUE(slow_contested(g)) << g;
      Game copy = g;
      EXPECT_EQ(copy.hash(), g.hash());
      int a = legal[(int)(rng() % (uint64_t)legal.size)];
      g.apply(a);
      EXPECT_NE(copy.hash(), g.hash());
    }
    EXPECT_EQ(actions(g).size(), 0u);
    // walled apart, or no one can move any more
    if (slow_contested(g))
      for (int p = 0; p < Game::NUM_PLAYERS; ++p)
        EXPECT_TRUE(g.walls_left(p) == 0 or g.movable(p) == 0) << g;
    int winners = 0, sum = 0;
    for (int p = 0; p < Game::NUM_PLAYERS; ++p){
      winners += g.outcome(p) >= 0;
      sum += g.outcome(p);
    }
    EXPECT_GE(winners, 1);
    if (Game::NUM_PLAYERS == 2) EXPECT_EQ(sum, 0);
    // territories are disjoint and hold only their owner's pieces
    uint64_t seen = 0;
    for (int p = 0; p < Game::NUM_PLAYERS; ++p){
      uint64_t t = g.territory(p);
      EXPECT_EQ(seen & t, 0u);
      seen |= t;
      EXPECT_EQ(t & g.occupied(), t & g.pieces(p));
    }
  }
}

TEST(WallGoV2, RandomGamesTwoPlayers){ random_games<r::WallGoV2>(300, 5); }
TEST(WallGoV2, RandomGamesThreePlayers){ random_games<r::WallGoV2P3>(300, 6); }
TEST(WallGoV2, RandomGamesFourPlayers){ random_games<r::WallGoV2P4>(300, 7); }
