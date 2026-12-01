#include <algorithm>
#include <cctype>
#include <cstdint>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <chess.h>

#include <encoder/chess_encoder.h>

namespace r = rlbg;
namespace c = rlbg::chess;

using Game = r::Chess;
using Enc = r::ChessEncoder<>;

namespace {

constexpr int sq(const char* name){ return (name[1] - '1') * 8 + (name[0] - 'a'); }

std::vector<uint8_t> features(const Enc& enc, const Game& g){
  std::vector<uint8_t> f(enc.observation_size());
  enc.encode(g, f.data());
  return f;
}

uint8_t at(const std::vector<uint8_t>& f, int token, int feature){
  return f[token * Enc::NUM_FEATURES + feature];
}

// the FEN with colors swapped and the board mirrored top to bottom
std::string color_flip(const std::string& fen){
  std::string board, side, castling, ep, half, full;
  std::istringstream in(fen);
  in >> board >> side >> castling >> ep >> half >> full;
  std::vector<std::string> ranks;
  std::stringstream bs(board);
  for (std::string rank; std::getline(bs, rank, '/');) ranks.push_back(rank);
  std::reverse(ranks.begin(), ranks.end());
  std::string out;
  for (size_t i = 0; i < ranks.size(); ++i){
    for (char ch : ranks[i]) out += std::isalpha(ch) ? (char)(std::isupper(ch) ? std::tolower(ch) : std::toupper(ch)) : ch;
    if (i + 1 < ranks.size()) out += '/';
  }
  std::string rights;
  for (char ch : castling) rights += ch == '-' ? ch : (char)(std::isupper(ch) ? std::tolower(ch) : std::toupper(ch));
  std::sort(rights.begin(), rights.end());  // uppercase first, as FEN orders them
  if (ep != "-") ep[1] = ep[1] == '3' ? '6' : '3';
  return out + (side == "w" ? " b " : " w ") + rights + " " + ep + " " + half + " " + full;
}

}  // namespace

TEST(ChessEncoder, Shape){
  Enc enc;
  EXPECT_EQ(enc.num_tokens(), 68);
  EXPECT_EQ(enc.num_actions(), enc.num_tokens() + 1);
  EXPECT_GT(enc.num_features(), enc.num_token_classes());
  EXPECT_EQ(enc.num_symmetries(), 1);
  EXPECT_EQ((int)enc.token_map(0).size(), enc.num_tokens());
  EXPECT_EQ((int)enc.action_map(0).size(), enc.num_actions());
}

TEST(ChessEncoder, StartPosition){
  Enc enc;
  Game g;
  auto f = features(enc, g);
  // own pieces on the first two ranks, opponent's on the last two
  EXPECT_EQ(at(f, sq("e1"), 6), 1);        // own king
  EXPECT_EQ(at(f, sq("d1"), 5), 1);        // own queen
  EXPECT_EQ(at(f, sq("a2"), 1), 1);        // own pawn
  EXPECT_EQ(at(f, sq("e8"), 12), 1);       // opponent king
  EXPECT_EQ(at(f, sq("e4"), 0), 1);        // empty
  EXPECT_EQ(at(f, 64, 0), 1);              // promotion tokens are class 0
  EXPECT_EQ(at(f, sq("g1"), 13), 1);       // knight may move
  EXPECT_EQ(at(f, sq("e1"), 13), 0);
  EXPECT_EQ(at(f, sq("e4"), 16), 1);       // select phase on every token
  EXPECT_EQ(at(f, sq("e3"), 20), 1);       // attacked by own pawns
  EXPECT_EQ(at(f, sq("e6"), 19), 1);       // attacked by opponent pawns
  for (int k = 22; k < 26; ++k) EXPECT_EQ(at(f, 0, k), 1);
  EXPECT_EQ(at(f, 0, 26), 0);
  // every token has exactly one class
  for (int i = 0; i < Enc::NUM_TOKENS; ++i){
    int n = 0;
    for (int k = 0; k < Enc::NUM_CLASSES; ++k) n += at(f, i, k);
    EXPECT_EQ(n, 1) << "token " << i;
  }
}

// a position and its color flipped mirror look the same to the side to move
TEST(ChessEncoder, SideToMovePerspective){
  Enc enc;
  const char* fens[] = {
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    "4k3/8/8/8/8/8/8/R3K3 w Q - 40 80",
  };
  for (const char* fen : fens){
    Game a = Game::from_fen(fen);
    Game b = Game::from_fen(color_flip(fen));
    ASSERT_EQ(b.to_play(), 1) << color_flip(fen);
    EXPECT_EQ(features(enc, a), features(enc, b)) << fen;
    std::vector<uint8_t> ta(enc.num_tokens()), tb(enc.num_tokens());
    enc.encode_tokens(a, ta.data());
    enc.encode_tokens(b, tb.data());
    EXPECT_EQ(ta, tb);
    // the same legal actions
    r::ActionList<Game::NUM_ACTIONS> la, lb;
    a.legal_actions(la);
    b.legal_actions(lb);
    std::vector<int> va(la.begin(), la.end()), vb(lb.begin(), lb.end());
    std::sort(va.begin(), va.end());
    std::sort(vb.begin(), vb.end());
    EXPECT_EQ(va, vb);
  }
}

TEST(ChessEncoder, PhasesAndSelection){
  Enc enc;
  Game g = Game::from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  g.apply(sq("a7"));
  auto f = features(enc, g);
  EXPECT_EQ(at(f, sq("a7"), 14), 1);
  EXPECT_EQ(at(f, 0, 17), 1);
  EXPECT_EQ(at(f, sq("a8"), 13), 1);
  EXPECT_EQ(at(f, sq("e1"), 13), 0);
  g.apply(sq("a8"));
  f = features(enc, g);
  EXPECT_EQ(at(f, 0, 18), 1);
  EXPECT_EQ(at(f, sq("a8"), 15), 1);
  for (int t = 64; t < 68; ++t) EXPECT_EQ(at(f, t, 13), 1);
  EXPECT_EQ(at(f, sq("a8"), 13), 0);
}

TEST(ChessEncoder, ClocksRepetitionsAndEnPassant){
  Enc enc;
  Game g = Game::from_fen("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 60 3");
  auto f = features(enc, g);
  EXPECT_EQ(at(f, sq("f6"), 21), 1);
  EXPECT_EQ(at(f, 0, 27), 1);
  EXPECT_EQ(at(f, 0, 29), 1);
  EXPECT_EQ(at(f, 0, 30), 0);

  Game h;
  for (const char* u : {"g1f3", "g8f6", "f3g1", "f6g8"}) h.apply_move(h.position().parse_uci(u));
  f = features(enc, h);
  EXPECT_EQ(at(f, 5, 31), 1);
  EXPECT_EQ(at(f, 5, 32), 0);
}

TEST(ChessEncoder, TokenClassFlip){
  Enc enc;
  EXPECT_EQ(enc.flip_token_class(0), 0);
  for (int k = 1; k <= 6; ++k){
    EXPECT_EQ(enc.flip_token_class(k), k + 6);
    EXPECT_EQ(enc.flip_token_class(k + 6), k);
  }
  // absolute tokens are the side to move ones for white
  Game g;
  std::vector<uint8_t> a(enc.num_tokens()), b(enc.num_tokens());
  enc.encode_tokens(g, a.data());
  enc.encode_tokens_absolute(g, b.data());
  EXPECT_EQ(a, b);
}

// legal flags match legal actions over random games, in every phase
TEST(ChessEncoder, LegalFlagsMatchActions){
  Enc enc;
  std::mt19937_64 rng(11);
  r::ActionList<Game::NUM_ACTIONS> legal;
  for (int game = 0; game < 20; ++game){
    Game g;
    for (int step = 0; step < 400 and not g.is_terminal(); ++step){
      auto f = features(enc, g);
      g.legal_actions(legal);
      std::vector<int> flags(Enc::NUM_TOKENS, 0);
      for (int a : legal) flags[a] = 1;
      for (int i = 0; i < Enc::NUM_TOKENS; ++i) ASSERT_EQ(at(f, i, 13), flags[i]);
      g.apply(legal[(int)(rng() % (uint64_t)legal.size)]);
    }
  }
}
