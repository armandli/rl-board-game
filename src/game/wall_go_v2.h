#ifndef RLBG_WALL_GO_V2
#define RLBG_WALL_GO_V2

#include <cassert>
#include <cstdint>

#include <algorithm>
#include <array>
#include <bit>
#include <compare>
#include <ostream>
#include <utility>

#include <muzero_game.h>

namespace rlbg {

namespace s = std;

struct WallGoV2Rules {
  int  num_players = 2;           // 2 to 4
  int  rounds_per_player = 2;     // round pieces: 1 step, then optionally 1 step at a right angle
  int  squares_per_player = 2;    // square pieces: 1 or 2 steps in a straight line
  int  walls_per_player = 20;
  bool wall_breaker = false;      // each player may once break a wall beside the moved piece
};

// 2 players: 2 round and 2 square pieces each, no wall breaker
inline constexpr WallGoV2Rules WALL_GO_V2_RULES{};
// 3 and 4 players: 1 round and 1 square piece each, with the wall breaker
inline constexpr WallGoV2Rules WALL_GO_V2_3P_RULES{3, 1, 1, 20, true};
inline constexpr WallGoV2Rules WALL_GO_V2_4P_RULES{4, 1, 1, 20, true};

// turn phases, shared by every player count
enum class WallGoV2Phase : uint8_t { Place = 0, Select = 1, Move = 2, Wall = 3 };

// Wall Go v2: 2 to 4 players on a 7x7 board, as bitboards with cell index
// r * 7 + c. Players move in turn 0, 1, .., n - 1.
//
// Placement: players place their pieces on empty cells in turn, player 0
// first, all round pieces first (one per player per round), then all square
// pieces. Then a turn is: move one piece, then place a wall on a free
// interior edge of the cell it moved to. A piece must move, and never passes
// through a piece or a wall:
//   square: 1 or 2 steps in a straight line
//   round:  1 orthogonal step, optionally followed by 1 step at a right angle
// With the wall breaker, a player may once per game remove a wall on an edge
// of the moved piece's cell instead of placing one. A player who cannot move
// any piece, or has no walls left, passes. The board edge needs no walls.
//
// Walls split the board into regions. The game ends at the start of a turn
// when no region holds pieces of two players, or when no player can act.
// Each player scores the cells of the regions holding only their pieces;
// more cells wins, equal totals go to the larger single region, and if that
// is equal too the players share the win.
//
// The actions are those of Wall Go v1: the 49 cells (0..48) to place, select
// and move, the 84 interior edges (49..132: 42 edges east of cells with c < 6
// at 49 + r * 6 + c, then 42 edges south of cells with r < 6 at
// 91 + r * 7 + c) to place or break a wall on, and pass (133).
template <WallGoV2Rules R = WALL_GO_V2_RULES>
struct WallGoV2Game {
  static_assert(R.num_players >= 2 and R.num_players <= 4);
  static_assert(R.rounds_per_player >= 0 and R.squares_per_player >= 0);
  static_assert(R.rounds_per_player + R.squares_per_player >= 1);
  static_assert(R.walls_per_player >= 1 and R.walls_per_player <= 84);
  static_assert(R.num_players * (R.rounds_per_player + R.squares_per_player) <= 49);

  static constexpr int NUM_PLAYERS = R.num_players;
  static constexpr int PIECES      = R.rounds_per_player + R.squares_per_player;
  static constexpr int SIZE        = 7;
  static constexpr int NUM_CELLS   = 49;
  static constexpr int NUM_EDGES   = 84;
  static constexpr int EAST_EDGES  = 42;
  static constexpr int FIRST_EDGE  = NUM_CELLS;
  static constexpr int PASS        = NUM_CELLS + NUM_EDGES;
  static constexpr int NUM_ACTIONS = PASS + 1;

  using Phase = WallGoV2Phase;

  // a player's score: territory cells, then the largest single region
  struct Score {
    int cells = 0;
    int largest = 0;
    auto operator<=>(const Score&) const = default;
  };

  WallGoV2Game(){
    mWalls.fill((int8_t)R.walls_per_player);
  }

  int to_play() const { return mPlayer; }
  bool is_terminal() const { return mTerminal; }
  Phase phase() const { return mPhase; }
  uint64_t rounds(int player) const { return mRound[player]; }
  uint64_t squares(int player) const { return mSquare[player]; }
  uint64_t pieces(int player) const { return mRound[player] | mSquare[player]; }
  uint64_t occupied() const {
    uint64_t occ = 0;
    for (int p = 0; p < NUM_PLAYERS; ++p) occ |= pieces(p);
    return occ;
  }
  // bit i: wall between cell i and i + 1 / i + 7
  uint64_t walls_east() const { return mWallE; }
  uint64_t walls_south() const { return mWallS; }
  int walls_left(int player) const { return mWalls[player]; }
  bool breaker_left(int player) const { return R.wall_breaker and not ((mBroken >> player) & 1); }
  // the selected piece in the Move phase, the moved piece in the Wall phase,
  // -1 otherwise
  int active_cell() const { return mActive; }
  // the piece type the Place phase puts down next
  bool placing_square() const { return mPlaced / NUM_PLAYERS >= R.rounds_per_player; }

  // cells of the regions holding only each player's pieces, and the scores
  void territories(uint64_t out[NUM_PLAYERS], Score score[NUM_PLAYERS] = nullptr) const {
    uint64_t own[NUM_PLAYERS];
    for (int p = 0; p < NUM_PLAYERS; ++p){
      out[p] = 0;
      own[p] = pieces(p);
      if (score) score[p] = Score{};
    }
    Steps st(*this);
    for (uint64_t rest = occupied(); rest;){
      uint64_t reg = st.region(rest & -rest);
      rest &= ~reg;
      int owner = -1;
      for (int p = 0; p < NUM_PLAYERS; ++p){
        if (not (reg & own[p])) continue;
        owner = owner == -1 ? p : -2;
      }
      if (owner < 0) continue;
      out[owner] |= reg;
      if (score){
        int n = s::popcount(reg);
        score[owner].cells += n;
        score[owner].largest = s::max(score[owner].largest, n);
      }
    }
  }
  uint64_t territory(int player) const {
    uint64_t t[NUM_PLAYERS];
    territories(t);
    return t[player];
  }
  Score score(int player) const {
    uint64_t t[NUM_PLAYERS];
    Score sc[NUM_PLAYERS];
    territories(t, sc);
    return sc[player];
  }

  // +1 sole winner, 0 winner sharing the best score, -1 otherwise
  int outcome(int player) const {
    uint64_t t[NUM_PLAYERS];
    Score sc[NUM_PLAYERS];
    territories(t, sc);
    int better = 0, equal = 0;
    for (int p = 0; p < NUM_PLAYERS; ++p){
      if (p == player) continue;
      better += sc[p] > sc[player];
      equal += sc[p] == sc[player];
    }
    return better ? -1 : equal ? 0 : 1;
  }

  void legal_actions(ActionList<NUM_ACTIONS>& list) const {
    list.size = 0;
    if (mTerminal) return;
    switch (mPhase){
    case Phase::Place:
      push_cells(list, BOARD & ~occupied());
      break;
    case Phase::Select:
      if (mCanAct) push_cells(list, movable(mPlayer));
      else         list.push_back(PASS);
      break;
    case Phase::Move:
      push_cells(list, destinations(mActive));
      break;
    case Phase::Wall:{
      auto [east, south] = legal_walls();
      for (uint64_t m = east; m; m &= m - 1)
        list.push_back(FIRST_EDGE + east_edge(s::countr_zero(m)));
      for (uint64_t m = south; m; m &= m - 1)
        list.push_back(FIRST_EDGE + south_edge(s::countr_zero(m)));
    } break;
    }
  }

  bool is_legal(int action) const {
    if (mTerminal or action < 0 or action >= NUM_ACTIONS) return false;
    switch (mPhase){
    case Phase::Place:
      return action < NUM_CELLS and not (occupied() & bit(action));
    case Phase::Select:
      if (not mCanAct) return action == PASS;
      return action < NUM_CELLS and (movable(mPlayer) & bit(action));
    case Phase::Move:
      return action < NUM_CELLS and (destinations(mActive) & bit(action));
    case Phase::Wall:{
      if (action < FIRST_EDGE or action == PASS) return false;
      auto [east, south] = legal_walls();
      auto [is_east, cell] = edge_cell(action - FIRST_EDGE);
      return ((is_east ? east : south) >> cell) & 1ULL;
    }
    }
    return false;
  }

  // action must be legal
  void apply(int action){
    assert(is_legal(action));
    switch (mPhase){
    case Phase::Place:
      (placing_square() ? mSquare : mRound)[mPlayer] |= bit(action);
      mPlayer = next(mPlayer);
      if (++mPlaced == NUM_PLAYERS * PIECES){
        mPlayer = 0;
        mPhase = Phase::Select;
        update(true);
      }
      break;
    case Phase::Select:
      if (action == PASS){
        mPlayer = next(mPlayer);
        update(false);
      } else {
        mActive = (int8_t)action;
        mPhase = Phase::Move;
      }
      break;
    case Phase::Move:{
      uint64_t move = bit(mActive) | bit(action);
      if (mRound[mPlayer] & bit(mActive)) mRound[mPlayer] ^= move;
      else                                mSquare[mPlayer] ^= move;
      mActive = (int8_t)action;
      mPhase = Phase::Wall;
    } break;
    case Phase::Wall:{
      auto [is_east, cell] = edge_cell(action - FIRST_EDGE);
      uint64_t& walls = is_east ? mWallE : mWallS;
      bool changed;
      if (walls & bit(cell)){
        // breaking a wall can only join regions
        walls &= ~bit(cell);
        mBroken |= (uint8_t)(1 << mPlayer);
        changed = true;
      } else {
        walls |= bit(cell);
        mWalls[mPlayer] -= 1;
        // the regions change only if the wall split one
        changed = not connected(bit(cell), bit(cell + (is_east ? 1 : SIZE)));
      }
      mActive = -1;
      mPlayer = next(mPlayer);
      mPhase = Phase::Select;
      update(changed);
    } break;
    }
  }

  uint64_t hash() const {
    uint64_t small = (uint64_t)mPlayer | (uint64_t)mPhase << 2 | (uint64_t)(uint8_t)mActive << 4
                   | (uint64_t)mBroken << 12 | (uint64_t)mPlaced << 16;
    for (int p = 0; p < NUM_PLAYERS; ++p) small |= (uint64_t)(uint8_t)mWalls[p] << (24 + 8 * p);
    uint64_t h = mix(mWallE ^ 0xd1b54a32d192ed03ULL) ^ mix(mWallS ^ 0x8cb92ba72f3d8dd7ULL)
               ^ mix(small ^ 0x5851f42d4c957f2dULL);
    for (int p = 0; p < NUM_PLAYERS; ++p)
      h ^= mix(mRound[p] ^ PLAYER_SALT[p]) ^ mix(mSquare[p] ^ PLAYER_SALT[p] ^ 0x9e3779b97f4a7c15ULL);
    return h;
  }

  // cells the piece on cell can move to
  uint64_t destinations(int cell) const {
    uint64_t empty = BOARD & ~occupied();
    uint64_t c = bit(cell);
    uint64_t e = east(c) & empty, w = west(c) & empty, n = north(c) & empty, so = south(c) & empty;
    uint64_t one = e | w | n | so;
    if (is_round(cell))
      return one | ((north(e | w) | south(e | w) | east(n | so) | west(n | so)) & empty);
    return one | ((east(e) | west(w) | north(n) | south(so)) & empty);
  }
  // player's pieces with somewhere to go: those next to an empty cell, since
  // a single step is a legal move for both piece types
  uint64_t movable(int player) const {
    return pieces(player) & step(BOARD & ~occupied());
  }
  // cells reachable from cells in one step, ignoring pieces
  uint64_t step(uint64_t cells) const {
    return east(cells) | west(cells) | north(cells) | south(cells);
  }
  uint64_t east(uint64_t cells) const { return (cells & ~COL6 & ~mWallE) << 1; }
  uint64_t west(uint64_t cells) const { return (cells & ~COL0 & ~(mWallE << 1)) >> 1; }
  uint64_t south(uint64_t cells) const { return (cells & ~ROW6 & ~mWallS) << SIZE; }
  uint64_t north(uint64_t cells) const { return (cells & ~ROW0 & ~(mWallS << SIZE)) >> SIZE; }

  // the region of cells connected to seed
  uint64_t region(uint64_t seed) const { return Steps(*this).region(seed); }
  // whether a path without walls joins cells a and b; stops as soon as the
  // flood from a reaches b
  bool connected(uint64_t a, uint64_t b) const {
    Steps st(*this);
    for (uint64_t next = st(a); not (a & b); next = st(a)){
      if (next == a) return false;
      a = next;
    }
    return true;
  }
  // whether some region holds pieces of two players
  bool contested() const {
    Steps st(*this);
    uint64_t others = occupied() & ~pieces(0);
    for (int p = 0; p + 1 < NUM_PLAYERS; ++p){
      for (uint64_t rest = pieces(p); rest;){
        uint64_t reg = st.region(rest & -rest);
        if (reg & others) return true;
        rest &= ~reg;
      }
      others &= ~pieces(p + 1);
    }
    return false;
  }

  // edges as walls_east / walls_south bits that the Wall phase may take now:
  // the free edges of the moved piece's cell, and its walled edges while the
  // player has the breaker
  s::pair<uint64_t, uint64_t> legal_walls() const {
    if (mPhase != Phase::Wall) return {0, 0};
    uint64_t c = bit(mActive);
    uint64_t east  = ~COL6 & BOARD & (c | (c >> 1));
    uint64_t south = ~ROW6 & BOARD & (c | (c >> SIZE));
    if (breaker_left(mPlayer)) return {east, south};
    return {east & ~mWallE, south & ~mWallS};
  }

  // edge index (0..83) <-> (whether it lies east of the cell, the cell)
  static int east_edge(int cell){ return cell / SIZE * (SIZE - 1) + cell % SIZE; }
  static int south_edge(int cell){ return EAST_EDGES + cell; }
  static s::pair<bool, int> edge_cell(int edge){
    if (edge < EAST_EDGES) return {true, edge / (SIZE - 1) * SIZE + edge % (SIZE - 1)};
    return {false, edge - EAST_EDGES};
  }
  // the two cells an edge separates
  static s::pair<int, int> edge_cells(int edge){
    auto [is_east, cell] = edge_cell(edge);
    return {cell, cell + (is_east ? 1 : SIZE)};
  }

  // round pieces as a b c d, square pieces as A B C D for players 0..3
  s::ostream& print(s::ostream& out) const {
    out << "   0 1 2 3 4 5 6\n";
    for (int r = 0; r < SIZE; ++r){
      out << r << "  ";
      for (int c = 0; c < SIZE; ++c){
        int i = r * SIZE + c;
        char ch = '.';
        for (int p = 0; p < NUM_PLAYERS; ++p){
          if (mRound[p] & bit(i))  ch = (char)('a' + p);
          if (mSquare[p] & bit(i)) ch = (char)('A' + p);
        }
        out << ch;
        if (c < SIZE - 1) out << ((mWallE & bit(i)) ? '|' : ' ');
      }
      out << '\n';
      if (r < SIZE - 1){
        out << "   ";
        for (int c = 0; c < SIZE; ++c)
          out << ((mWallS & bit(r * SIZE + c)) ? '-' : ' ') << (c < SIZE - 1 ? " " : "");
        out << '\n';
      }
    }
    uint64_t t[NUM_PLAYERS];
    Score sc[NUM_PLAYERS];
    territories(t, sc);
    for (int p = 0; p < NUM_PLAYERS; ++p){
      out << "player " << p << ": walls left " << (int)mWalls[p];
      if (R.wall_breaker) out << (breaker_left(p) ? ", breaker" : ", breaker used");
      out << ", score " << sc[p].cells << " (largest " << sc[p].largest << ")\n";
    }
    return out;
  }

protected:
  // one flood step with the wall masks worked out once: cells plus their
  // neighbours
  struct Steps {
    explicit Steps(const WallGoV2Game& g)
    : east(~COL6 & ~g.mWallE & BOARD), west(east << 1),
      south(~ROW6 & ~g.mWallS & BOARD), north(south << SIZE)
    {}
    uint64_t operator()(uint64_t cells) const {
      return cells | (cells & east) << 1 | (cells & west) >> 1 | (cells & south) << SIZE | (cells & north) >> SIZE;
    }
    uint64_t region(uint64_t seed) const {
      for (uint64_t next = (*this)(seed); next != seed; next = (*this)(seed))
        seed = next;
      return seed;
    }

    uint64_t east, west, south, north;
  };

  static constexpr uint64_t BOARD = (1ULL << NUM_CELLS) - 1;
  static constexpr uint64_t ROW0  = (1ULL << SIZE) - 1;
  static constexpr uint64_t ROW6  = ROW0 << (NUM_CELLS - SIZE);
  static constexpr uint64_t COL0  = 0x0040810204081ULL;
  static constexpr uint64_t COL6  = COL0 << (SIZE - 1);
  static constexpr uint64_t PLAYER_SALT[4] = {
    0x243f6a8885a308d3ULL, 0x13198a2e03707344ULL, 0xa4093822299f31d0ULL, 0x082efa98ec4e6c89ULL,
  };

  static uint64_t bit(int i){ return 1ULL << i; }
  static int next(int player){ return player + 1 == NUM_PLAYERS ? 0 : player + 1; }
  static uint64_t mix(uint64_t x){
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }
  static void push_cells(ActionList<NUM_ACTIONS>& list, uint64_t cells){
    for (; cells; cells &= cells - 1)
      list.push_back(s::countr_zero(cells));
  }
  bool is_round(int cell) const {
    for (int p = 0; p < NUM_PLAYERS; ++p)
      if (mRound[p] & bit(cell)) return true;
    return false;
  }
  // a turn needs a piece to move and a wall to place: the cell a piece moves
  // to always has a free edge, the one it came through
  bool can_act(int player) const {
    return mWalls[player] > 0 and movable(player) != 0;
  }
  // at the start of a turn: ends the game once no region is shared or no one
  // can act. A turn that did not change the regions (a pass, or a wall
  // between still connected cells) cannot end the contest, since moves stay
  // inside their region and the game was contested when the turn began
  void update(bool regions_changed){
    mCanAct = can_act(mPlayer);
    bool anyone = mCanAct;
    for (int p = next(mPlayer); not anyone and p != mPlayer; p = next(p))
      anyone = can_act(p);
    mTerminal = (regions_changed and not contested()) or not anyone;
    assert(mTerminal or contested());
  }

  s::array<uint64_t, NUM_PLAYERS> mRound{};
  s::array<uint64_t, NUM_PLAYERS> mSquare{};
  uint64_t                        mWallE = 0;
  uint64_t                        mWallS = 0;
  s::array<int8_t, NUM_PLAYERS>   mWalls{};
  int8_t                          mActive = -1;
  int8_t                          mPlayer = 0;
  uint8_t                         mPlaced = 0;
  uint8_t                         mBroken = 0;  // bit p: player p used the breaker
  Phase                           mPhase = Phase::Place;
  bool                            mCanAct = true;
  bool                            mTerminal = false;
};

using WallGoV2   = WallGoV2Game<WALL_GO_V2_RULES>;
using WallGoV2P3 = WallGoV2Game<WALL_GO_V2_3P_RULES>;
using WallGoV2P4 = WallGoV2Game<WALL_GO_V2_4P_RULES>;

template <WallGoV2Rules R>
s::ostream& operator<<(s::ostream& out, const WallGoV2Game<R>& game){
  return game.print(out);
}

// MuZero self-play is 2 player zero sum; the 3 and 4 player games share the
// interface but not the value semantics
static_assert(MuZeroGame<WallGoV2>);

}  // namespace rlbg

#endif//RLBG_WALL_GO_V2
