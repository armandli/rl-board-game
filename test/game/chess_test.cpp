#include <algorithm>
#include <cstdint>
#include <random>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <chess.h>

namespace r = rlbg;
namespace c = rlbg::chess;

using G = r::Chess;
using Phase = G::Phase;

namespace {

constexpr int sq(const char* name){ return (name[1] - '1') * 8 + (name[0] - 'a'); }

std::vector<std::string> uci_moves(const r::ChessPosition& p){
  r::ChessMoveList list;
  p.legal_moves(list);
  std::vector<std::string> out;
  for (r::ChessMove m : list) out.push_back(m.uci());
  std::sort(out.begin(), out.end());
  return out;
}

bool has_move(const r::ChessPosition& p, const std::string& uci){
  return not p.parse_uci(uci).is_null();
}

template <typename Game>
void play_uci(Game& g, const std::vector<std::string>& moves){
  for (const std::string& u : moves){
    r::ChessMove m = g.position().parse_uci(u);
    ASSERT_FALSE(m.is_null()) << u << "\n" << g;
    ASSERT_FALSE(g.is_terminal());
    g.apply_move(m);
  }
}

template <typename Game>
std::vector<int> actions(const Game& g){
  r::ActionList<Game::NUM_ACTIONS> list;
  g.legal_actions(list);
  return std::vector<int>(list.begin(), list.end());
}

struct PerftCase {
  const char* fen;
  int         depth;
  uint64_t    nodes;
};

}  // namespace

// the standard perft positions (chessprogramming.org/Perft_Results), at depths
// that run in well under a second; chess_perft runs them deeper
TEST(ChessPerft, MatchesKnownCounts){
  const PerftCase cases[] = {
    {r::ChessPosition::START_FEN, 1, 20},
    {r::ChessPosition::START_FEN, 2, 400},
    {r::ChessPosition::START_FEN, 3, 8902},
    {r::ChessPosition::START_FEN, 4, 197281},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467},
    {"r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 3, 9467},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 3, 62379},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 3, 89890},
  };
  for (const PerftCase& pc : cases)
    EXPECT_EQ(r::ChessPosition::from_fen(pc.fen).perft(pc.depth), pc.nodes) << pc.fen << " depth " << pc.depth;
}

// positions known to trip move generators
TEST(ChessPerft, TrickyPositions){
  const PerftCase cases[] = {
    {"3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888},     // en passant discovered check
    {"8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1015133},     // double push into check
    {"8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467},    // en passant out of check
    {"5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661072},          // short castling gives check
    {"3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803711},          // long castling gives check
    {"r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206}, // castling rights
    {"r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1720476},  // castling prevented
    {"2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3821001},      // promote out of check
    {"8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1004658},    // discovered check
    {"4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217342},          // promote to give check
    {"8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92683},            // under promote to give check
    {"K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2217},             // self stalemate
    {"8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567584},          // stalemate and checkmate
    {"8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23527},        // double check
  };
  for (const PerftCase& pc : cases)
    EXPECT_EQ(r::ChessPosition::from_fen(pc.fen).perft(pc.depth), pc.nodes) << pc.fen << " depth " << pc.depth;
}

// every relevant occupancy of every square looks up the attacks walking the
// rays finds, so the fixed magics have no bad collision
TEST(ChessTables, SlidersMatchRays){
  const c::Tables& T = c::tables();
  for (int s = 0; s < 64; ++s){
    for (bool diagonal : {false, true}){
      uint64_t mask = diagonal ? T.bishop_magic[s].mask : T.rook_magic[s].mask;
      uint64_t occ = 0;
      do {
        // squares outside the mask must not matter
        uint64_t noisy = occ | (~mask & 0x8142241818244281ULL & ~c::bit(s));
        uint64_t want = c::slide(s, noisy, diagonal);
        ASSERT_EQ(diagonal ? T.bishop(s, noisy) : T.rook(s, noisy), want) << s;
        occ = (occ - mask) & mask;
      } while (occ);
    }
  }
}

TEST(ChessPosition, FenRoundTrip){
  const char* fens[] = {
    r::ChessPosition::START_FEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/8/8/8/8/8/8/K6k b - - 99 120",
  };
  for (const char* fen : fens){
    r::ChessPosition p = r::ChessPosition::from_fen(fen);
    EXPECT_EQ(p.fen(), fen);
    EXPECT_EQ(p.key(), p.compute_key());
  }
  EXPECT_THROW(r::ChessPosition::from_fen("8/8/8 w - - 0 1"), std::invalid_argument);
  EXPECT_THROW(r::ChessPosition::from_fen("8/8/8/8/8/8/8/K7 w - - 0 1"), std::invalid_argument);
  EXPECT_THROW(r::ChessPosition::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR x KQkq - 0 1"), std::invalid_argument);
}

TEST(ChessPosition, EnPassantSquareOnlyWhenCapturable){
  r::ChessPosition p = r::ChessPosition::start();
  p.make_move(p.parse_uci("e2e4"));
  EXPECT_EQ(p.en_passant(), c::NO_SQUARE);  // no black pawn beside e4
  EXPECT_EQ(p.fen(), "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  for (const char* u : {"d7d5", "e4e5", "f7f5"}) p.make_move(p.parse_uci(u));
  EXPECT_EQ(p.en_passant(), sq("f6"));
  ASSERT_TRUE(has_move(p, "e5f6"));
  p.make_move(p.parse_uci("e5f6"));
  EXPECT_EQ(p.piece_on(sq("f5")), c::NO_PIECE);
  EXPECT_EQ(p.piece_on(sq("f6")), c::make_piece(c::WHITE, c::PAWN));
  EXPECT_EQ(p.key(), p.compute_key());
}

TEST(ChessPosition, EnPassantRankPin){
  // capturing would leave both pawns' rank open to the rook
  r::ChessPosition p = r::ChessPosition::from_fen("8/8/8/KPp4r/8/8/8/7k w - c6 0 1");
  EXPECT_FALSE(has_move(p, "b5c6"));
  r::ChessPosition q = r::ChessPosition::from_fen("8/8/8/K1Pp3r/8/8/8/7k w - d6 0 1");
  EXPECT_FALSE(has_move(q, "c5d6"));
}

TEST(ChessPosition, Castling){
  r::ChessPosition p = r::ChessPosition::from_fen("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
  EXPECT_TRUE(has_move(p, "e1g1"));
  EXPECT_TRUE(has_move(p, "e1c1"));
  p.make_move(p.parse_uci("e1g1"));
  EXPECT_EQ(p.piece_on(sq("f1")), c::make_piece(c::WHITE, c::ROOK));
  EXPECT_EQ(p.piece_on(sq("h1")), c::NO_PIECE);
  EXPECT_EQ(p.castling(), c::BLACK_OO | c::BLACK_OOO);
  EXPECT_EQ(p.key(), p.compute_key());

  // through an attacked square, out of check, or with a piece between
  EXPECT_FALSE(has_move(r::ChessPosition::from_fen("r3k2r/8/8/8/8/8/5r2/R3K2R w KQkq - 0 1"), "e1g1"));
  EXPECT_FALSE(has_move(r::ChessPosition::from_fen("r3k2r/8/8/8/8/8/4r3/R3K2R w KQkq - 0 1"), "e1c1"));
  EXPECT_FALSE(has_move(r::ChessPosition::from_fen("r3k2r/8/8/8/8/8/8/RN2K2R w KQkq - 0 1"), "e1c1"));
  // the rook may pass an attacked square on the queen side
  EXPECT_TRUE(has_move(r::ChessPosition::from_fen("r3k2r/8/8/8/8/8/1r6/R3K2R w KQkq - 0 1"), "e1c1"));

  // capturing a rook takes its castling right
  r::ChessPosition q = r::ChessPosition::from_fen("r3k2r/8/8/8/8/8/6B1/R3K2R w KQkq - 0 1");
  q.make_move(q.parse_uci("g2a8"));
  EXPECT_EQ(q.castling(), c::WHITE_OO | c::WHITE_OOO | c::BLACK_OO);
}

TEST(ChessPosition, Promotions){
  r::ChessPosition p = r::ChessPosition::from_fen("1r5k/P7/8/8/8/8/8/K7 w - - 0 1");
  auto moves = uci_moves(p);
  for (const char* u : {"a7a8n", "a7a8b", "a7a8r", "a7a8q", "a7b8n", "a7b8b", "a7b8r", "a7b8q"})
    EXPECT_TRUE(std::count(moves.begin(), moves.end(), u)) << u;
  p.make_move(p.parse_uci("a7b8n"));
  EXPECT_EQ(p.piece_on(sq("b8")), c::make_piece(c::WHITE, c::KNIGHT));
  EXPECT_EQ(p.halfmove_clock(), 0);
  EXPECT_EQ(p.key(), p.compute_key());
}

TEST(ChessPosition, InsufficientMaterial){
  EXPECT_TRUE(r::ChessPosition::from_fen("8/8/4k3/8/8/3K4/8/8 w - - 0 1").insufficient_material());
  EXPECT_TRUE(r::ChessPosition::from_fen("8/8/4k3/8/8/3KN3/8/8 w - - 0 1").insufficient_material());
  EXPECT_TRUE(r::ChessPosition::from_fen("8/8/4kb2/8/8/3KB3/8/8 w - - 0 1").insufficient_material());  // same colored bishops
  EXPECT_FALSE(r::ChessPosition::from_fen("8/8/4k1b1/8/8/3KB3/8/8 w - - 0 1").insufficient_material()); // opposite colors
  EXPECT_FALSE(r::ChessPosition::from_fen("8/8/4kn2/8/8/3KN3/8/8 w - - 0 1").insufficient_material());
  EXPECT_FALSE(r::ChessPosition::from_fen("8/8/4k3/8/8/3KNN2/8/8 w - - 0 1").insufficient_material());
  EXPECT_FALSE(r::ChessPosition::from_fen("8/8/4k3/8/8/3K4/7P/8 w - - 0 1").insufficient_material());
}

// incremental keys stay equal to recomputed ones, and equal keys mean equal
// positions, over many random games
TEST(ChessPosition, IncrementalKeyAndCopyMake){
  std::mt19937_64 rng(7);
  for (int game = 0; game < 200; ++game){
    r::ChessPosition p = r::ChessPosition::start();
    for (int ply = 0; ply < 300; ++ply){
      r::ChessMoveList list;
      p.legal_moves(list);
      if (list.empty()) break;
      r::ChessPosition before = p;
      p.make_move(list[(int)(rng() % (uint64_t)list.size)]);
      ASSERT_EQ(p.key(), p.compute_key()) << p;
      ASSERT_EQ(r::ChessPosition::from_fen(p.fen()), p) << p.fen();
      ASSERT_EQ(r::ChessPosition::from_fen(p.fen()).key(), p.key());
      ASSERT_NE(p.key(), before.key());
    }
  }
}

TEST(Chess, StartPosition){
  G g;
  EXPECT_EQ(g.to_play(), 0);
  EXPECT_FALSE(g.is_terminal());
  EXPECT_EQ(g.phase(), Phase::Select);
  auto a = actions(g);
  // the 8 pawns and 2 knights
  EXPECT_EQ(a.size(), 10u);
  EXPECT_FALSE(g.is_legal(G::PASS));
  EXPECT_FALSE(g.is_legal(sq("e1")));

  g.apply(sq("g1"));
  EXPECT_EQ(g.phase(), Phase::Move);
  EXPECT_EQ(g.to_play(), 0);
  auto d = actions(g);
  std::sort(d.begin(), d.end());
  EXPECT_EQ(d, (std::vector<int>{sq("f3"), sq("h3")}));
  g.apply(sq("f3"));
  EXPECT_EQ(g.phase(), Phase::Select);
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_EQ(g.position().piece_on(sq("f3")), c::make_piece(c::WHITE, c::KNIGHT));
}

TEST(Chess, ActionsAreSeenFromTheSideToMove){
  G g;
  g.apply_move(g.position().parse_uci("e2e4"));
  // black's e7 pawn is action e2, its e5 destination action e4
  ASSERT_TRUE(g.is_legal(sq("e2")));
  g.apply(sq("e2"));
  ASSERT_TRUE(g.is_legal(sq("e4")));
  g.apply(sq("e4"));
  EXPECT_EQ(g.position().piece_on(sq("e5")), c::make_piece(c::BLACK, c::PAWN));
  EXPECT_EQ(G::square_of(sq("e2"), 1), sq("e7"));
  EXPECT_EQ(G::action_of(sq("e7"), 1), sq("e2"));
}

TEST(Chess, PromotionPhase){
  G g = G::from_fen("8/P6k/8/8/8/8/8/K7 w - - 0 1");
  g.apply(sq("a7"));
  g.apply(sq("a8"));
  EXPECT_EQ(g.phase(), Phase::Promote);
  EXPECT_EQ(g.to_play(), 0);
  EXPECT_EQ(g.target_square(), sq("a8"));
  auto a = actions(g);
  EXPECT_EQ(a, (std::vector<int>{64, 65, 66, 67}));
  EXPECT_FALSE(g.is_legal(sq("a8")));
  g.apply(G::promotion_action(c::ROOK));
  EXPECT_EQ(g.position().piece_on(sq("a8")), c::make_piece(c::WHITE, c::ROOK));
  EXPECT_EQ(g.to_play(), 1);
  EXPECT_EQ(g.phase(), Phase::Select);
}

TEST(Chess, CastlingAndEnPassantThroughActions){
  G g = G::from_fen("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
  g.apply(sq("e1"));
  g.apply(sq("c1"));
  EXPECT_EQ(g.position().piece_on(sq("d1")), c::make_piece(c::WHITE, c::ROOK));

  G e = G::from_fen("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
  play_uci(e, {"e2e4"});
  // black's d4 pawn takes on e3, which is e6 from black's side
  e.apply(G::action_of(sq("d4"), 1));
  e.apply(G::action_of(sq("e3"), 1));
  EXPECT_EQ(e.position().piece_on(sq("e4")), c::NO_PIECE);
  EXPECT_EQ(e.position().piece_on(sq("e3")), c::make_piece(c::BLACK, c::PAWN));
}

TEST(Chess, Checkmate){
  G g;
  play_uci(g, {"f2f3", "e7e5", "g2g4", "d8h4"});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::Checkmate);
  EXPECT_EQ(g.winner(), 1);
  EXPECT_EQ(g.outcome(1), 1);
  EXPECT_EQ(g.outcome(0), -1);
  EXPECT_TRUE(actions(g).empty());
}

TEST(Chess, Stalemate){
  G g = G::from_fen("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1");
  play_uci(g, {"f7f6"});
  EXPECT_FALSE(g.is_terminal());
  G s = G::from_fen("7k/8/5QK1/8/8/8/8/8 w - - 0 1");
  play_uci(s, {"f6f7"});
  EXPECT_TRUE(s.is_terminal());
  EXPECT_EQ(s.result(), r::ChessResult::Stalemate);
  EXPECT_EQ(s.outcome(0), 0);
  EXPECT_EQ(s.outcome(1), 0);
}

TEST(Chess, ThreefoldRepetition){
  G g;
  std::vector<std::string> shuffle = {"g1f3", "g8f6", "f3g1", "f6g8"};
  play_uci(g, shuffle);
  EXPECT_EQ(g.repetitions(), 1);
  EXPECT_FALSE(g.is_terminal());
  play_uci(g, {"g1f3", "g8f6", "f3g1"});
  EXPECT_FALSE(g.is_terminal());
  uint64_t before = g.hash();
  play_uci(g, {"f6g8"});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::Repetition);
  EXPECT_EQ(g.outcome(0), 0);
  EXPECT_NE(g.hash(), before);

  // FIDE rules only end it at the fifth occurrence
  r::ChessFide f;
  for (int i = 0; i < 3; ++i) play_uci(f, shuffle);
  EXPECT_FALSE(f.is_terminal());
  play_uci(f, shuffle);
  EXPECT_TRUE(f.is_terminal());
  EXPECT_EQ(f.result(), r::ChessResult::Repetition);
}

TEST(Chess, RepetitionNeedsSameCastlingRights){
  // the first king move loses the castling rights, so the positions after it
  // differ from the start ones
  G g = G::from_fen("r3k3/8/8/8/8/8/8/4K2R w Kq - 0 1");
  play_uci(g, {"e1f1", "e8f8", "f1e1", "f8e8", "e1f1", "e8f8", "f1e1", "f8e8"});
  EXPECT_FALSE(g.is_terminal());
  play_uci(g, {"e1f1", "e8f8"});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::Repetition);
}

TEST(Chess, FiftyMoveRule){
  G g = G::from_fen("4k3/8/8/8/8/8/8/R3K3 w - - 98 80");
  play_uci(g, {"a1a2"});
  EXPECT_FALSE(g.is_terminal());
  play_uci(g, {"e8d8"});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::FiftyMoveRule);

  // a pawn move resets the clock
  G h = G::from_fen("4k3/8/8/8/8/8/P7/R3K3 w - - 99 80");
  play_uci(h, {"a2a3"});
  EXPECT_FALSE(h.is_terminal());
  EXPECT_EQ(h.position().halfmove_clock(), 0);

  // checkmate on the hundredth ply stands
  G m = G::from_fen("6k1/8/6K1/8/8/8/8/R7 w - - 99 80");
  play_uci(m, {"a1a8"});
  EXPECT_EQ(m.result(), r::ChessResult::Checkmate);
  EXPECT_EQ(m.winner(), 0);
}

TEST(Chess, InsufficientMaterialEndsTheGame){
  G g = G::from_fen("8/8/4k3/8/8/3K4/4q3/8 w - - 0 1");
  play_uci(g, {"d3e2"});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::InsufficientMaterial);
}

TEST(Chess, MoveLimitRule){
  constexpr r::ChessRules SHORT{100, 3, true, 4};
  r::ChessGame<SHORT> g;
  play_uci(g, {"e2e4", "e7e5", "d2d4"});
  EXPECT_FALSE(g.is_terminal());
  play_uci(g, {"d7d5"});
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::MoveLimit);
}

TEST(Chess, HashSeparatesPhases){
  G g;
  std::set<uint64_t> seen{g.hash()};
  g.apply(sq("e2"));
  EXPECT_TRUE(seen.insert(g.hash()).second);
  G h;
  h.apply(sq("d2"));
  EXPECT_TRUE(seen.insert(h.hash()).second);
  // transpositions meet
  G a, b;
  play_uci(a, {"g1f3", "g8f6", "b1c3"});
  play_uci(b, {"b1c3", "g8f6", "g1f3"});
  EXPECT_EQ(a.hash(), b.hash());
}

// random games through the actions agree with the move generator: every
// legal action sequence plays a legal move, and every legal move is reachable
TEST(Chess, ActionsMatchLegalMoves){
  std::mt19937_64 rng(3);
  for (int game = 0; game < 100; ++game){
    G g;
    while (not g.is_terminal()){
      ASSERT_EQ(g.phase(), Phase::Select);
      r::ChessMoveList moves;
      g.position().legal_moves(moves);
      std::set<std::string> want, got;
      for (r::ChessMove m : moves) want.insert(m.uci());
      for (int a : actions(g)){
        G s = g;
        s.apply(a);
        for (int b : actions(s)){
          G t = s;
          t.apply(b);
          if (t.phase() == Phase::Promote){
            for (int p : actions(t)){
              G u = t;
              u.apply(p);
              got.insert(r::ChessMove(s.selected_square(), t.target_square(), r::ChessMove::Promotion, p - G::FIRST_PROMOTION + c::KNIGHT).uci());
            }
          } else {
            got.insert(r::ChessMove(s.selected_square(), G::square_of(b, g.to_play())).uci());
          }
        }
      }
      ASSERT_EQ(got, want) << g;
      g.apply_move(moves[(int)(rng() % (uint64_t)moves.size)]);
    }
    EXPECT_NE(g.result(), r::ChessResult::Ongoing);
  }
}

// an en passant square nobody can use legally (here the capture would open
// the king's rank) does not make the position differ from its repetitions
TEST(Chess, UnusableEnPassantDoesNotHideRepetition){
  G g = G::from_fen("7k/2p5/8/KP5r/8/8/8/8 b - - 0 1");
  play_uci(g, {"c7c5"});
  EXPECT_EQ(g.position().en_passant(), c::NO_SQUARE);
  EXPECT_EQ(g.position().key(), g.position().compute_key());
  std::vector<std::string> shuffle = {"a5a6", "h8g8", "a6a5", "g8h8"};
  play_uci(g, shuffle);
  EXPECT_EQ(g.repetitions(), 1);
  play_uci(g, shuffle);
  EXPECT_TRUE(g.is_terminal());
  EXPECT_EQ(g.result(), r::ChessResult::Repetition);
}

// the movable pieces and their destinations, worked out without listing
// moves, match the legal move list: along random games from the tricky
// perft positions and the start, and over a perft tree
TEST(Chess, MovableAndDestinationsMatchLegalMoves){
  auto check = [](const G& g){
    r::ChessMoveList moves;
    g.position().legal_moves(moves);
    uint64_t movable = 0;
    uint64_t dest[64] = {};
    for (r::ChessMove m : moves){
      movable |= c::bit(m.from());
      dest[m.from()] |= c::bit(m.to());
    }
    ASSERT_EQ(g.movable(), movable) << g;
    for (uint64_t b = movable; b; b &= b - 1){
      int from = std::countr_zero(b);
      ASSERT_EQ(g.destinations(from), dest[from]) << g << c::square_name(from);
    }
  };
  const char* fens[] = {
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1",
    "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
    "r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1",
    "r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1",
    "8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1",
    "8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1",
  };
  std::mt19937_64 rng(17);
  for (const char* fen : fens){
    for (int game = 0; game < 40; ++game){
      G g = G::from_fen(fen);
      while (not g.is_terminal()){
        check(g);
        if (::testing::Test::HasFatalFailure()) return;
        r::ChessMoveList moves;
        g.position().legal_moves(moves);
        g.apply_move(moves[(int)(rng() % (uint64_t)moves.size)]);
      }
    }
    // every position two plies deep
    G root = G::from_fen(fen);
    r::ChessMoveList first;
    root.position().legal_moves(first);
    for (r::ChessMove m : first){
      G a = root;
      a.apply_move(m);
      if (a.is_terminal()) continue;
      check(a);
      r::ChessMoveList second;
      a.position().legal_moves(second);
      for (r::ChessMove n : second){
        G b = a;
        b.apply_move(n);
        if (not b.is_terminal()) check(b);
      }
    }
  }
}

// a copy carries the repetition history: assigned over a game with a longer
// history, it finishes a threefold repetition like the original
TEST(Chess, CopyKeepsRepetitionHistory){
  std::vector<std::string> shuffle = {"g1f3", "g8f6", "f3g1", "f6g8"};
  G original;
  play_uci(original, {"e2e4", "e7e5"});
  play_uci(original, shuffle);
  play_uci(original, {"g1f3", "g8f6"});
  // a game with more history than the copy will use
  G copy;
  play_uci(copy, {"b1c3", "b8c6", "c3e4", "c6e5", "e4c3", "e5c6", "c3b1", "c6b8"});
  ASSERT_GT(copy.position().halfmove_clock(), original.position().halfmove_clock());
  copy = original;
  G constructed(original);
  for (G* g : {&original, &copy, &constructed}){
    // the position after 1.e4 e5 recurs a third time
    play_uci(*g, {"f3g1"});
    EXPECT_EQ(g->repetitions(), 1);
    play_uci(*g, {"f6g8"});
    EXPECT_EQ(g->result(), r::ChessResult::Repetition);
    EXPECT_EQ(g->hash(), original.hash());
  }
}

TEST(ChessPosition, FenEnPassantOnlyWhenUsable){
  // the c5 pawn is pinned to its king on g1 by the bishop on a7: no legal
  // capture, so the FEN's d6 gives the same position as "-"
  r::ChessPosition pinned = r::ChessPosition::from_fen("4k3/b7/8/2Pp4/8/8/8/6K1 w - d6 0 1");
  r::ChessPosition plain = r::ChessPosition::from_fen("4k3/b7/8/2Pp4/8/8/8/6K1 w - - 0 1");
  EXPECT_EQ(pinned.en_passant(), c::NO_SQUARE);
  EXPECT_EQ(pinned.key(), plain.key());
  // usable: kept
  r::ChessPosition usable = r::ChessPosition::from_fen("4k3/8/8/2Pp4/8/8/8/6K1 w - d6 0 1");
  EXPECT_EQ(usable.en_passant(), sq("d6"));
  EXPECT_TRUE(has_move(usable, "c5d6"));
  // no pawn could have skipped e3 (none on e4): ignored, no phantom capture
  r::ChessPosition bogus = r::ChessPosition::from_fen("4k3/8/8/8/8/8/3P4/4K3 w - e3 0 1");
  EXPECT_EQ(bogus.en_passant(), c::NO_SQUARE);
  EXPECT_EQ(bogus.fen(), "4k3/8/8/8/8/8/3P4/4K3 w - - 0 1");
}
