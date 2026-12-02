#ifndef RLBG_CHESS
#define RLBG_CHESS

#include <cassert>
#include <cstdint>

#include <algorithm>
#include <array>
#include <bit>
#include <ostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <muzero_game.h>

namespace rlbg {

namespace s = std;

// Classic chess (FIDE Laws of Chess) on bitboards with square index
// rank * 8 + file, a1 = 0, h1 = 7, a8 = 56.
//
// ChessPosition is the board: piece bitboards plus a mailbox, side to move,
// castling rights, en passant square, move clocks and an incrementally kept
// Zobrist key. Moves are generated fully legal (pins, checks, en passant
// discovered checks and castling through attacked squares are handled during
// generation, no make/test/unmake) with magic bitboard slider attacks, and
// played by copy-make, so a position is a small trivially copyable value.
//
// ChessGame wraps it in the MuZeroGame interface used for reinforcement
// learning.

namespace chess {

enum Color : int { WHITE = 0, BLACK = 1 };
enum PieceType : int { PAWN = 0, KNIGHT = 1, BISHOP = 2, ROOK = 3, QUEEN = 4, KING = 5 };

// a piece is color * 6 + type
inline constexpr int NO_PIECE = 12;
inline constexpr int NO_SQUARE = 64;

// castling right bits
inline constexpr int WHITE_OO  = 1;
inline constexpr int WHITE_OOO = 2;
inline constexpr int BLACK_OO  = 4;
inline constexpr int BLACK_OOO = 8;

inline constexpr uint64_t FILE_A = 0x0101010101010101ULL;
inline constexpr uint64_t FILE_H = FILE_A << 7;
inline constexpr uint64_t RANK_1 = 0xffULL;
inline constexpr uint64_t RANK_8 = RANK_1 << 56;
// a1 is dark
inline constexpr uint64_t DARK_SQUARES = 0xaa55aa55aa55aa55ULL;

[[gnu::always_inline]] constexpr uint64_t bit(int sq){ return 1ULL << sq; }
[[gnu::always_inline]] constexpr int make_piece(int color, int type){ return color * 6 + type; }
[[gnu::always_inline]] constexpr int piece_color(int piece){ return piece >= 6; }
[[gnu::always_inline]] constexpr int piece_type(int piece){ return piece >= 6 ? piece - 6 : piece; }
[[gnu::always_inline]] constexpr bool more_than_one(uint64_t b){ return b & (b - 1); }
[[gnu::always_inline]] inline int pop_lsb(uint64_t& b){
  int sq = s::countr_zero(b);
  b &= b - 1;
  return sq;
}

inline s::string square_name(int sq){
  return s::string{(char)('a' + sq % 8), (char)('1' + sq / 8)};
}

// squares a slider on sq attacks given the occupancy, by walking the rays;
// only used to build the tables
constexpr uint64_t slide(int sq, uint64_t occ, bool diagonal){
  constexpr int ROOK_DIRS[4][2]   = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
  constexpr int BISHOP_DIRS[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
  uint64_t out = 0;
  for (int d = 0; d < 4; ++d){
    int dr = diagonal ? BISHOP_DIRS[d][0] : ROOK_DIRS[d][0];
    int df = diagonal ? BISHOP_DIRS[d][1] : ROOK_DIRS[d][1];
    for (int r = sq / 8 + dr, f = sq % 8 + df; r >= 0 and r < 8 and f >= 0 and f < 8; r += dr, f += df){
      out |= bit(r * 8 + f);
      if (occ & bit(r * 8 + f)) break;
    }
  }
  return out;
}

// attack tables: leapers, pawn captures, the squares between and the line
// through two aligned squares, and magic bitboards for sliders, built once
// at first use (about a millisecond).
struct Tables {
  struct Magic {
    uint64_t        mask;
    uint64_t        magic;
    const uint64_t* attacks;
    int             shift;
  };

  s::array<uint64_t, 64>                  knight{};
  s::array<uint64_t, 64>                  king{};
  s::array<s::array<uint64_t, 64>, 2>     pawn{};   // squares a pawn of the color on sq attacks
  s::array<s::array<uint64_t, 64>, 64>    between{}; // strictly between two aligned squares, else 0
  s::array<s::array<uint64_t, 64>, 64>    line{};    // the whole line through two aligned squares, else 0
  s::array<Magic, 64>                     rook_magic{};
  s::array<Magic, 64>                     bishop_magic{};
  s::array<uint64_t, 102400>              rook_table{};
  s::array<uint64_t, 5248>                bishop_table{};

  Tables(){
    for (int sq = 0; sq < 64; ++sq){
      int r = sq / 8, f = sq % 8;
      auto add = [&](uint64_t& b, int dr, int df){
        int rr = r + dr, ff = f + df;
        if (rr >= 0 and rr < 8 and ff >= 0 and ff < 8) b |= bit(rr * 8 + ff);
      };
      constexpr int KN[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
      for (auto& d : KN) add(knight[sq], d[0], d[1]);
      for (int dr = -1; dr <= 1; ++dr)
        for (int df = -1; df <= 1; ++df)
          if (dr or df) add(king[sq], dr, df);
      add(pawn[WHITE][sq], 1, -1);
      add(pawn[WHITE][sq], 1, 1);
      add(pawn[BLACK][sq], -1, -1);
      add(pawn[BLACK][sq], -1, 1);
    }
    init_magics(rook_magic, rook_table.data(), false);
    init_magics(bishop_magic, bishop_table.data(), true);
    for (int a = 0; a < 64; ++a)
      for (int b = 0; b < 64; ++b){
        if (a == b) continue;
        for (bool diagonal : {false, true}){
          if (slide(a, 0, diagonal) & bit(b)){
            line[a][b]    = (slide(a, 0, diagonal) & slide(b, 0, diagonal)) | bit(a) | bit(b);
            between[a][b] = slide(a, bit(b), diagonal) & slide(b, bit(a), diagonal);
          }
        }
      }
  }
  Tables(const Tables&) = delete;
  Tables& operator=(const Tables&) = delete;

  [[gnu::always_inline]] uint64_t rook(int sq, uint64_t occ) const {
    const Magic& m = rook_magic[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
  }
  [[gnu::always_inline]] uint64_t bishop(int sq, uint64_t occ) const {
    const Magic& m = bishop_magic[sq];
    return m.attacks[((occ & m.mask) * m.magic) >> m.shift];
  }
  [[gnu::always_inline]] uint64_t queen(int sq, uint64_t occ) const {
    return rook(sq, occ) | bishop(sq, occ);
  }

private:
  // magic multipliers found by trial (xorshift64* sparse candidates from
  // per rank seeds, as Stockfish does) and kept so start up need not search
  static constexpr uint64_t ROOK_MAGICS[64] = {
    0x0a80004000801220ULL, 0x8040004010002008ULL, 0x2080200010008008ULL, 0x1100100008210004ULL,
    0xc200209084020008ULL, 0x2100010004000208ULL, 0x0400081000822421ULL, 0x0200010422048844ULL,
    0x0800800080400024ULL, 0x0001402000401000ULL, 0x3000801000802001ULL, 0x4400800800100083ULL,
    0x0904802402480080ULL, 0x4040800400020080ULL, 0x0018808042000100ULL, 0x4040800080004100ULL,
    0x0040048001458024ULL, 0x00a0004000205000ULL, 0x3100808010002000ULL, 0x4825010010000820ULL,
    0x5004808008000401ULL, 0x2024818004000a00ULL, 0x0005808002000100ULL, 0x2100060004806104ULL,
    0x0080400880008421ULL, 0x4062220600410280ULL, 0x010a004a00108022ULL, 0x0000100080080080ULL,
    0x0021000500080010ULL, 0x0044000202001008ULL, 0x0000100400080102ULL, 0xc020128200040545ULL,
    0x0080002000400040ULL, 0x0000804000802004ULL, 0x0000120022004080ULL, 0x010a386103001001ULL,
    0x9010080080800400ULL, 0x8440020080800400ULL, 0x0004228824001001ULL, 0x000000490a000084ULL,
    0x0080002000504000ULL, 0x200020005000c000ULL, 0x0012088020420010ULL, 0x0010010080080800ULL,
    0x0085001008010004ULL, 0x0002000204008080ULL, 0x0040413002040008ULL, 0x0000304081020004ULL,
    0x0080204000800080ULL, 0x3008804000290100ULL, 0x1010100080200080ULL, 0x2008100208028080ULL,
    0x5000850800910100ULL, 0x8402019004680200ULL, 0x0120911028020400ULL, 0x0000008044010200ULL,
    0x0020850200244012ULL, 0x0020850200244012ULL, 0x0000102001040841ULL, 0x140900040a100021ULL,
    0x000200282410a102ULL, 0x000200282410a102ULL, 0x000200282410a102ULL, 0x4048240043802106ULL,
  };
  static constexpr uint64_t BISHOP_MAGICS[64] = {
    0x40106000a1160020ULL, 0x0020010250810120ULL, 0x2010010220280081ULL, 0x002806004050c040ULL,
    0x0002021018000000ULL, 0x2001112010000400ULL, 0x0881010120218080ULL, 0x1030820110010500ULL,
    0x0000120222042400ULL, 0x2000020404040044ULL, 0x8000480094208000ULL, 0x0003422a02000001ULL,
    0x000a220210100040ULL, 0x8004820202226000ULL, 0x0018234854100800ULL, 0x0100004042101040ULL,
    0x0004001004082820ULL, 0x0010000810010048ULL, 0x1014004208081300ULL, 0x2080818802044202ULL,
    0x0040880c00a00100ULL, 0x0080400200522010ULL, 0x0001000188180b04ULL, 0x0080249202020204ULL,
    0x1004400004100410ULL, 0x00013100a0022206ULL, 0x2148500001040080ULL, 0x4241080011004300ULL,
    0x4020848004002000ULL, 0x10101380d1004100ULL, 0x0008004422020284ULL, 0x01010a1041008080ULL,
    0x0808080400082121ULL, 0x0808080400082121ULL, 0x0091128200100c00ULL, 0x0202200802010104ULL,
    0x8c0a020200440085ULL, 0x01a0008080b10040ULL, 0x0889520080122800ULL, 0x100902022202010aULL,
    0x04081a0816002000ULL, 0x0000681208005000ULL, 0x8170840041008802ULL, 0x0a00004200810805ULL,
    0x0830404408210100ULL, 0x2602208106006102ULL, 0x1048300680802628ULL, 0x2602208106006102ULL,
    0x0602010120110040ULL, 0x0941010801043000ULL, 0x000040440a210428ULL, 0x0008240020880021ULL,
    0x0400002012048200ULL, 0x00ac102001210220ULL, 0x0220021002009900ULL, 0x84440c080a013080ULL,
    0x0001008044200440ULL, 0x0004c04410841000ULL, 0x2000500104011130ULL, 0x1a0c010011c20229ULL,
    0x0044800112202200ULL, 0x0434804908100424ULL, 0x0300404822c08200ULL, 0x48081010008a2a80ULL,
  };

  // fills the slider attack tables of every square (ChessTables.SlidersMatchRays
  // checks every occupancy against the rays)
  static void init_magics(s::array<Magic, 64>& magics, uint64_t* table, bool diagonal){
    uint64_t* next = table;
    for (int sq = 0; sq < 64; ++sq){
      uint64_t edges = ((RANK_1 | RANK_8) & ~(RANK_1 << (sq / 8 * 8))) | ((FILE_A | FILE_H) & ~(FILE_A << (sq % 8)));
      Magic& m = magics[sq];
      m.mask = slide(sq, 0, diagonal) & ~edges;
      m.magic = diagonal ? BISHOP_MAGICS[sq] : ROOK_MAGICS[sq];
      m.shift = 64 - s::popcount(m.mask);
      m.attacks = next;
      uint64_t occ = 0;
      do {
        next[((occ * m.magic) >> m.shift)] = slide(sq, occ, diagonal);
        occ = (occ - m.mask) & m.mask;
      } while (occ);
      next += (size_t)1 << (64 - m.shift);
    }
  }
};

inline const Tables& tables(){
  static const Tables t;
  return t;
}

struct Zobrist {
  uint64_t piece[12][64];
  uint64_t castling[16];
  uint64_t en_passant[8];
  uint64_t side;
};

constexpr Zobrist make_zobrist(){
  Zobrist z{};
  uint64_t x = 0x6a09e667f3bcc909ULL;
  auto next = [&x]{
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t r = x;
    r = (r ^ (r >> 30)) * 0xbf58476d1ce4e5b9ULL;
    r = (r ^ (r >> 27)) * 0x94d049bb133111ebULL;
    return r ^ (r >> 31);
  };
  for (auto& p : z.piece)
    for (auto& k : p) k = next();
  uint64_t rights[4] = {next(), next(), next(), next()};
  for (int m = 0; m < 16; ++m)
    for (int i = 0; i < 4; ++i)
      if (m & (1 << i)) z.castling[m] ^= rights[i];
  for (auto& k : z.en_passant) k = next();
  z.side = next();
  return z;
}

inline constexpr Zobrist ZOBRIST = make_zobrist();

// castling rights kept after a move touches a square
constexpr s::array<uint8_t, 64> make_castle_keep(){
  s::array<uint8_t, 64> k{};
  k.fill(15);
  k[0]  = 15 & ~WHITE_OOO;
  k[4]  = 15 & ~(WHITE_OO | WHITE_OOO);
  k[7]  = 15 & ~WHITE_OO;
  k[56] = 15 & ~BLACK_OOO;
  k[60] = 15 & ~(BLACK_OO | BLACK_OOO);
  k[63] = 15 & ~BLACK_OO;
  return k;
}

inline constexpr s::array<uint8_t, 64> CASTLE_KEEP = make_castle_keep();

}  // namespace chess

// from, to, promotion piece and kind in 16 bits; castling is the king's two
// square move, en passant the pawn's move to the en passant square. The all
// zero value (a1a1) is no move.
struct ChessMove {
  enum Kind : int { Normal = 0, Promotion = 1, EnPassant = 2, Castling = 3 };

  uint16_t data = 0;

  constexpr ChessMove() = default;
  constexpr ChessMove(int from, int to, Kind kind = Normal, int promotion = chess::KNIGHT)
  : data((uint16_t)(from | to << 6 | (promotion - chess::KNIGHT) << 12 | kind << 14)) {}

  constexpr int from() const { return data & 63; }
  constexpr int to() const { return (data >> 6) & 63; }
  constexpr Kind kind() const { return (Kind)(data >> 14); }
  // the piece type a pawn promotes to, only meaningful for Promotion
  constexpr int promotion() const { return ((data >> 12) & 3) + chess::KNIGHT; }
  constexpr bool is_null() const { return data == 0; }

  // long algebraic notation as UCI uses it: e2e4, e7e8q, e1g1
  s::string uci() const {
    if (is_null()) return "0000";
    s::string out = chess::square_name(from()) + chess::square_name(to());
    if (kind() == Promotion) out += "nbrq"[promotion() - chess::KNIGHT];
    return out;
  }

  friend constexpr bool operator==(ChessMove a, ChessMove b){ return a.data == b.data; }
};

inline s::ostream& operator<<(s::ostream& out, ChessMove m){
  return out << m.uci();
}

// fixed capacity legal move list; no position has more than 218 legal moves
struct ChessMoveList {
  s::array<ChessMove, 256> moves;
  int                      size = 0;

  [[gnu::always_inline]] void push_back(ChessMove m){ moves[size++] = m; }
  bool empty() const { return size == 0; }
  ChessMove operator[](int i) const { return moves[i]; }
  const ChessMove* begin() const { return moves.data(); }
  const ChessMove* end() const { return moves.data() + size; }
};

struct ChessPosition {
  // what the legal destinations of every piece depend on, computed once per
  // position: the checkers, the squares a non-king move must land on, the
  // pinned pieces and the king's legal destinations (castling included)
  struct LegalInfo {
    uint64_t checks;
    uint64_t target;
    uint64_t pinned;
    uint64_t king;
  };

  static constexpr const char* START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

  ChessPosition(){ mBoard.fill(chess::NO_PIECE); }

  static ChessPosition start(){ return from_fen(START_FEN); }

  // throws s::invalid_argument on a malformed FEN; the move clocks may be
  // left out. Castling rights whose king or rook is missing are dropped, and
  // the en passant square is only kept when a pawn could capture there.
  static ChessPosition from_fen(const s::string& fen){
    using namespace chess;
    ChessPosition p;
    s::istringstream in(fen);
    s::string board, side, castling = "-", ep = "-";
    int halfmove = 0, fullmove = 1;
    if (not (in >> board >> side)) throw s::invalid_argument("FEN needs a board and a side to move: " + fen);
    in >> castling >> ep;
    if (not (in >> halfmove)) halfmove = 0;
    if (not (in >> fullmove)) fullmove = 1;

    int r = 7, f = 0;
    for (char ch : board){
      if (ch == '/'){
        if (f != 8 or r == 0) throw s::invalid_argument("bad FEN board: " + fen);
        --r;
        f = 0;
      } else if (ch >= '1' and ch <= '8'){
        f += ch - '0';
      } else {
        auto pos = s::string_view("PNBRQKpnbrqk").find(ch);
        if (pos == s::string_view::npos or f > 7) throw s::invalid_argument("bad FEN board: " + fen);
        p.put_piece((int)pos, r * 8 + f);
        ++f;
      }
      if (f > 8) throw s::invalid_argument("bad FEN board: " + fen);
    }
    if (r != 0 or f != 8) throw s::invalid_argument("bad FEN board: " + fen);
    if (s::popcount(p.pieces(WHITE, KING)) != 1 or s::popcount(p.pieces(BLACK, KING)) != 1)
      throw s::invalid_argument("FEN needs one king per side: " + fen);
    if (side != "w" and side != "b") throw s::invalid_argument("bad FEN side to move: " + fen);
    p.mSide = side == "b" ? BLACK : WHITE;
    if (side == "b") p.mKey ^= ZOBRIST.side;

    int rights = 0;
    if (castling != "-")
      for (char ch : castling){
        switch (ch){
        case 'K': rights |= WHITE_OO; break;
        case 'Q': rights |= WHITE_OOO; break;
        case 'k': rights |= BLACK_OO; break;
        case 'q': rights |= BLACK_OOO; break;
        default: throw s::invalid_argument("bad FEN castling rights: " + fen);
        }
      }
    auto has = [&p](int piece, int sq){ return p.mBoard[sq] == piece; };
    if (not has(make_piece(WHITE, KING), 4))  rights &= ~(WHITE_OO | WHITE_OOO);
    if (not has(make_piece(WHITE, ROOK), 7))  rights &= ~WHITE_OO;
    if (not has(make_piece(WHITE, ROOK), 0))  rights &= ~WHITE_OOO;
    if (not has(make_piece(BLACK, KING), 60)) rights &= ~(BLACK_OO | BLACK_OOO);
    if (not has(make_piece(BLACK, ROOK), 63)) rights &= ~BLACK_OO;
    if (not has(make_piece(BLACK, ROOK), 56)) rights &= ~BLACK_OOO;
    p.mCastling = (uint8_t)rights;
    p.mKey ^= ZOBRIST.castling[rights];

    if (ep != "-"){
      if (ep.size() != 2 or ep[0] < 'a' or ep[0] > 'h' or (ep[1] != '3' and ep[1] != '6'))
        throw s::invalid_argument("bad FEN en passant square: " + fen);
      int sq = (ep[1] - '1') * 8 + (ep[0] - 'a');
      // only a square a pawn of the side that just moved skipped: on the
      // rank behind the double push, empty, with that pawn in front of it
      // and its start square empty
      int them = p.mSide ^ 1;
      int pushed = them == WHITE ? sq + 8 : sq - 8;
      int origin = them == WHITE ? sq - 8 : sq + 8;
      bool skipped = (ep[1] == (them == WHITE ? '3' : '6')) and p.piece_on(sq) == NO_PIECE
                 and p.piece_on(origin) == NO_PIECE and p.piece_on(pushed) == make_piece(them, PAWN);
      if (skipped) p.set_en_passant_if_capturable(sq);
    }
    p.mHalfmove = (uint8_t)s::clamp(halfmove, 0, 255);
    p.mFullmove = (uint16_t)s::clamp(fullmove, 1, 65535);
    return p;
  }

  s::string fen() const {
    using namespace chess;
    s::string out;
    for (int r = 7; r >= 0; --r){
      int empty = 0;
      for (int f = 0; f < 8; ++f){
        int pc = mBoard[r * 8 + f];
        if (pc == NO_PIECE){
          ++empty;
          continue;
        }
        if (empty) out += (char)('0' + empty);
        empty = 0;
        out += "PNBRQKpnbrqk"[pc];
      }
      if (empty) out += (char)('0' + empty);
      if (r) out += '/';
    }
    out += mSide == WHITE ? " w " : " b ";
    if (mCastling & WHITE_OO)  out += 'K';
    if (mCastling & WHITE_OOO) out += 'Q';
    if (mCastling & BLACK_OO)  out += 'k';
    if (mCastling & BLACK_OOO) out += 'q';
    if (not mCastling) out += '-';
    out += ' ';
    out += mEp == NO_SQUARE ? "-" : square_name(mEp);
    out += ' ' + s::to_string(mHalfmove) + ' ' + s::to_string(mFullmove);
    return out;
  }

  int side() const { return mSide; }
  int piece_on(int sq) const { return mBoard[sq]; }
  uint64_t pieces(int color) const { return mByColor[color]; }
  uint64_t pieces(int color, int type) const { return mByColor[color] & mByType[type]; }
  uint64_t pieces_of_type(int type) const { return mByType[type]; }
  uint64_t occupied() const { return mByColor[0] | mByColor[1]; }
  int king_square(int color) const { return s::countr_zero(pieces(color, chess::KING)); }
  int castling() const { return mCastling; }
  // the square a pawn may capture en passant on, chess::NO_SQUARE if none
  int en_passant() const { return mEp; }
  int halfmove_clock() const { return mHalfmove; }
  int fullmove_number() const { return mFullmove; }
  // Zobrist key of the piece placement, side to move, castling rights and
  // en passant square: equal keys are the same position for repetitions
  uint64_t key() const { return mKey; }

  // pieces of either color attacking sq given the occupancy
  uint64_t attackers_to(int sq, uint64_t occ) const {
    using namespace chess;
    const Tables& T = tables();
    return (T.pawn[WHITE][sq] & pieces(BLACK, PAWN))
         | (T.pawn[BLACK][sq] & pieces(WHITE, PAWN))
         | (T.knight[sq] & mByType[KNIGHT])
         | (T.king[sq] & mByType[KING])
         | (T.rook(sq, occ) & (mByType[ROOK] | mByType[QUEEN]))
         | (T.bishop(sq, occ) & (mByType[BISHOP] | mByType[QUEEN]));
  }
  // every square color attacks given the occupancy
  uint64_t attacks_by(int color, uint64_t occ) const {
    using namespace chess;
    const Tables& T = tables();
    uint64_t p = pieces(color, PAWN);
    uint64_t out = color == WHITE ? ((p << 7) & ~FILE_H) | ((p << 9) & ~FILE_A)
                                  : ((p >> 9) & ~FILE_H) | ((p >> 7) & ~FILE_A);
    for (uint64_t b = pieces(color, KNIGHT); b;) out |= T.knight[pop_lsb(b)];
    for (uint64_t b = pieces(color, BISHOP) | pieces(color, QUEEN); b;) out |= T.bishop(pop_lsb(b), occ);
    for (uint64_t b = pieces(color, ROOK) | pieces(color, QUEEN); b;) out |= T.rook(pop_lsb(b), occ);
    out |= T.king[king_square(color)];
    return out;
  }
  uint64_t attacks_by(int color) const { return attacks_by(color, occupied()); }
  // pieces giving check to the side to move
  uint64_t checkers() const {
    return attackers_to(king_square(mSide), occupied()) & mByColor[mSide ^ 1];
  }
  bool in_check() const { return checkers() != 0; }

  // no sequence of legal moves can checkmate: only kings and at most one
  // minor piece, or only kings and bishops all on squares of one color
  bool insufficient_material() const {
    using namespace chess;
    if (mByType[PAWN] | mByType[ROOK] | mByType[QUEEN]) return false;
    if (not more_than_one(mByType[KNIGHT] | mByType[BISHOP])) return true;
    if (mByType[KNIGHT]) return false;
    return not (mByType[BISHOP] & DARK_SQUARES) or not (mByType[BISHOP] & ~DARK_SQUARES);
  }

  // the legal moves of the side to move whose piece stands on from_mask
  void legal_moves(ChessMoveList& list, uint64_t from_mask = ~0ULL) const {
    using namespace chess;
    const Tables& T = tables();
    list.size = 0;
    const int us = mSide, them = us ^ 1;
    const uint64_t own = mByColor[us], opp = mByColor[them], occ = own | opp;
    const int ksq = king_square(us);
    const uint64_t checks = attackers_to(ksq, occ) & opp;

    if (from_mask & bit(ksq)){
      // the king may not step along a checking ray, so take it off the board
      uint64_t danger = attacks_by(them, occ ^ bit(ksq));
      for (uint64_t b = T.king[ksq] & ~own & ~danger; b;) list.push_back(ChessMove(ksq, pop_lsb(b)));
      if (not checks and (mCastling & (us == WHITE ? WHITE_OO | WHITE_OOO : BLACK_OO | BLACK_OOO))){
        int base = us == WHITE ? 0 : 56;
        int oo = us == WHITE ? WHITE_OO : BLACK_OO, ooo = us == WHITE ? WHITE_OOO : BLACK_OOO;
        if ((mCastling & oo) and not (occ & (bit(base + 5) | bit(base + 6)))
            and not (danger & (bit(base + 5) | bit(base + 6))))
          list.push_back(ChessMove(ksq, base + 6, ChessMove::Castling));
        if ((mCastling & ooo) and not (occ & (bit(base + 1) | bit(base + 2) | bit(base + 3)))
            and not (danger & (bit(base + 2) | bit(base + 3))))
          list.push_back(ChessMove(ksq, base + 2, ChessMove::Castling));
      }
    }
    if (more_than_one(checks)) return;

    // single check: capture the checker or block its ray
    const uint64_t target = (checks ? checks | T.between[ksq][s::countr_zero(checks)] : ~0ULL) & ~own;
    uint64_t pinned = 0;
    uint64_t snipers = (T.rook(ksq, opp) & (pieces(them, ROOK) | pieces(them, QUEEN)))
                     | (T.bishop(ksq, opp) & (pieces(them, BISHOP) | pieces(them, QUEEN)));
    while (snipers){
      uint64_t b = T.between[ksq][pop_lsb(snipers)] & occ;
      if (b and not more_than_one(b)) pinned |= b & own;
    }

    auto push_all = [&list](int from, uint64_t to){
      while (to) list.push_back(ChessMove(from, pop_lsb(to)));
    };
    // a pinned piece may only move along the line through it and its king
    auto pin_line = [&](int from, uint64_t to){
      return (pinned & bit(from)) ? to & T.line[ksq][from] : to;
    };

    for (uint64_t b = pieces(us, KNIGHT) & ~pinned & from_mask; b;){
      int from = pop_lsb(b);
      push_all(from, T.knight[from] & target);
    }
    for (uint64_t b = (pieces(us, BISHOP) | pieces(us, QUEEN)) & from_mask; b;){
      int from = pop_lsb(b);
      push_all(from, pin_line(from, T.bishop(from, occ) & target));
    }
    for (uint64_t b = (pieces(us, ROOK) | pieces(us, QUEEN)) & from_mask; b;){
      int from = pop_lsb(b);
      push_all(from, pin_line(from, T.rook(from, occ) & target));
    }

    const int forward = us == WHITE ? 8 : -8;
    const uint64_t double_rank = us == WHITE ? RANK_1 << 8 : RANK_1 << 48;
    const uint64_t last_rank = us == WHITE ? RANK_8 : RANK_1;
    for (uint64_t b = pieces(us, PAWN) & from_mask; b;){
      int from = pop_lsb(b);
      uint64_t to = 0;
      int one = from + forward;
      if (not (occ & bit(one))){
        to |= bit(one);
        if ((bit(from) & double_rank) and not (occ & bit(one + forward))) to |= bit(one + forward);
      }
      to |= T.pawn[us][from] & opp;
      to = pin_line(from, to & target);
      if (to & last_rank){
        while (to){
          int sq = pop_lsb(to);
          for (int pt = QUEEN; pt >= KNIGHT; --pt) list.push_back(ChessMove(from, sq, ChessMove::Promotion, pt));
        }
      } else {
        push_all(from, to);
      }
      if (mEp != NO_SQUARE and (T.pawn[us][from] & bit(mEp))){
        // play it on the occupancy: covers checks, pins and the rank pin of
        // both pawns leaving the king's rank
        int captured = mEp ^ 8;
        uint64_t after = (occ ^ bit(from) ^ bit(captured)) | bit(mEp);
        uint64_t attackers = (T.rook(ksq, after) & (pieces(them, ROOK) | pieces(them, QUEEN)))
                           | (T.bishop(ksq, after) & (pieces(them, BISHOP) | pieces(them, QUEEN)))
                           | (checks & ~bit(captured));
        if (not attackers) list.push_back(ChessMove(from, mEp, ChessMove::EnPassant));
      }
    }
  }

  LegalInfo legal_info() const {
    using namespace chess;
    const Tables& T = tables();
    const int us = mSide, them = us ^ 1;
    const uint64_t own = mByColor[us], opp = mByColor[them], occ = own | opp;
    const int ksq = king_square(us);
    LegalInfo li;
    li.checks = attackers_to(ksq, occ) & opp;
    uint64_t danger = attacks_by(them, occ ^ bit(ksq));
    li.king = T.king[ksq] & ~own & ~danger;
    if (not li.checks and (mCastling & (us == WHITE ? WHITE_OO | WHITE_OOO : BLACK_OO | BLACK_OOO))){
      int base = us == WHITE ? 0 : 56;
      int oo = us == WHITE ? WHITE_OO : BLACK_OO, ooo = us == WHITE ? WHITE_OOO : BLACK_OOO;
      if ((mCastling & oo) and not (occ & (bit(base + 5) | bit(base + 6))) and not (danger & (bit(base + 5) | bit(base + 6))))
        li.king |= bit(base + 6);
      if ((mCastling & ooo) and not (occ & (bit(base + 1) | bit(base + 2) | bit(base + 3))) and not (danger & (bit(base + 2) | bit(base + 3))))
        li.king |= bit(base + 2);
    }
    li.pinned = 0;
    if (more_than_one(li.checks)){
      li.target = 0;
      return li;
    }
    li.target = (li.checks ? li.checks | T.between[ksq][s::countr_zero(li.checks)] : ~0ULL) & ~own;
    uint64_t snipers = (T.rook(ksq, opp) & (pieces(them, ROOK) | pieces(them, QUEEN)))
                     | (T.bishop(ksq, opp) & (pieces(them, BISHOP) | pieces(them, QUEEN)));
    while (snipers){
      uint64_t b = T.between[ksq][pop_lsb(snipers)] & occ;
      if (b and not more_than_one(b)) li.pinned |= b & own;
    }
    return li;
  }

  // en passant by the pawn on from is legal: played on the occupancy
  bool ep_legal(int from, uint64_t checks) const {
    using namespace chess;
    const Tables& T = tables();
    const int us = mSide, them = us ^ 1;
    int captured = mEp ^ 8;
    uint64_t after = (occupied() ^ bit(from) ^ bit(captured)) | bit(mEp);
    int ksq = king_square(us);
    return not ((T.rook(ksq, after) & (pieces(them, ROOK) | pieces(them, QUEEN)))
              | (T.bishop(ksq, after) & (pieces(them, BISHOP) | pieces(them, QUEEN)))
              | (checks & ~bit(captured)));
  }

  // legal destinations of the side to move's piece on from
  uint64_t destinations(int from, const LegalInfo& li) const {
    using namespace chess;
    const Tables& T = tables();
    const int us = mSide;
    const uint64_t occ = occupied();
    uint64_t to;
    switch (piece_type(mBoard[from])){
    case KING:
      return li.king;
    case KNIGHT:
      return (li.pinned & bit(from)) ? 0 : T.knight[from] & li.target;
    case BISHOP:
      to = T.bishop(from, occ) & li.target;
    break; case ROOK:
      to = T.rook(from, occ) & li.target;
    break; case QUEEN:
      to = T.queen(from, occ) & li.target;
    break; default: {
      const int forward = us == WHITE ? 8 : -8;
      const uint64_t double_rank = us == WHITE ? RANK_1 << 8 : RANK_1 << 48;
      to = 0;
      int one = from + forward;
      if (not (occ & bit(one))){
        to |= bit(one);
        if ((bit(from) & double_rank) and not (occ & bit(one + forward))) to |= bit(one + forward);
      }
      to |= T.pawn[us][from] & mByColor[us ^ 1];
      to &= li.target;
      if (li.pinned & bit(from)) to &= T.line[king_square(us)][from];
      if (mEp != NO_SQUARE and (T.pawn[us][from] & bit(mEp)) and ep_legal(from, li.checks)) to |= bit(mEp);
      return to;
    }
    }
    if (li.pinned & bit(from)) to &= T.line[king_square(us)][from];
    return to;
  }

  // squares of the side to move's pieces that have a legal move
  uint64_t movable(const LegalInfo& li) const {
    using namespace chess;
    const Tables& T = tables();
    const int us = mSide;
    const uint64_t occ = occupied(), empty = ~occ, opp = mByColor[us ^ 1];
    const int ksq = king_square(us);
    uint64_t out = li.king ? bit(ksq) : 0;
    if (not li.target) return out;
    for (uint64_t b = pieces(us, KNIGHT) & ~li.pinned; b;){
      int from = pop_lsb(b);
      if (T.knight[from] & li.target) out |= bit(from);
    }
    for (uint64_t b = (pieces(us, BISHOP) | pieces(us, QUEEN)); b;){
      int from = pop_lsb(b);
      uint64_t to = T.bishop(from, occ) & li.target;
      if (li.pinned & bit(from)) to &= T.line[ksq][from];
      if (to) out |= bit(from);
    }
    for (uint64_t b = (pieces(us, ROOK) | pieces(us, QUEEN)) & ~out; b;){
      int from = pop_lsb(b);
      uint64_t to = T.rook(from, occ) & li.target;
      if (li.pinned & bit(from)) to &= T.line[ksq][from];
      if (to) out |= bit(from);
    }
    // pawns in bulk for the unpinned ones: a single push, a double push
    // (through an empty square) or a capture landing on the target
    uint64_t pawns = pieces(us, PAWN);
    uint64_t free = pawns & ~li.pinned;
    if (us == WHITE){
      uint64_t one = (free << 8) & empty;
      uint64_t two = ((one & (RANK_1 << 16)) << 8) & empty;
      out |= ((one & li.target) >> 8) | ((two & li.target) >> 16)
           | ((((free << 7) & ~FILE_H) & opp & li.target) >> 7) | ((((free << 9) & ~FILE_A) & opp & li.target) >> 9);
    } else {
      uint64_t one = (free >> 8) & empty;
      uint64_t two = ((one & (RANK_1 << 40)) >> 8) & empty;
      out |= ((one & li.target) << 8) | ((two & li.target) << 16)
           | ((((free >> 9) & ~FILE_H) & opp & li.target) << 9) | ((((free >> 7) & ~FILE_A) & opp & li.target) << 7);
    }
    for (uint64_t b = pawns & li.pinned; b;){
      int from = pop_lsb(b);
      if (destinations(from, li)) out |= bit(from);
    }
    if (mEp != NO_SQUARE)
      for (uint64_t b = pawns & T.pawn[us ^ 1][mEp] & ~out; b;){
        int from = pop_lsb(b);
        if (ep_legal(from, li.checks)) out |= bit(from);
      }
    return out;
  }

  // the move from -> to with its kind worked out from the position;
  // promotion is the piece a pawn reaching the last rank becomes
  ChessMove make_move_from(int from, int to, int promotion = chess::QUEEN) const {
    using namespace chess;
    int type = piece_type(mBoard[from]);
    if (type == KING and (from - to == 2 or to - from == 2)) return ChessMove(from, to, ChessMove::Castling);
    if (type == PAWN){
      if (to == mEp) return ChessMove(from, to, ChessMove::EnPassant);
      if (to >= 56 or to < 8) return ChessMove(from, to, ChessMove::Promotion, promotion);
    }
    return ChessMove(from, to);
  }

  // the legal move a UCI string names, a null move if none
  ChessMove parse_uci(const s::string& uci) const {
    ChessMoveList list;
    legal_moves(list);
    for (ChessMove m : list)
      if (m.uci() == uci) return m;
    return ChessMove();
  }

  // plays a legal move
  void make_move(ChessMove m){
    using namespace chess;
    const int us = mSide, them = us ^ 1;
    const int from = m.from(), to = m.to();
    const int type = piece_type(mBoard[from]);
    mKey ^= ZOBRIST.castling[mCastling];
    if (mEp != NO_SQUARE) mKey ^= ZOBRIST.en_passant[mEp & 7];
    mEp = NO_SQUARE;
    int ep = NO_SQUARE;
    if (mHalfmove < 255) ++mHalfmove;

    if (m.kind() == ChessMove::Castling){
      bool king_side = to > from;
      move_piece(from, to);
      move_piece(king_side ? from + 3 : from - 4, king_side ? from + 1 : from - 1);
    } else {
      int captured = m.kind() == ChessMove::EnPassant ? to ^ 8 : to;
      if (mBoard[captured] != NO_PIECE){
        remove_piece(captured);
        mHalfmove = 0;
      }
      move_piece(from, to);
      if (type == PAWN){
        mHalfmove = 0;
        if (m.kind() == ChessMove::Promotion){
          remove_piece(to);
          put_piece(make_piece(us, m.promotion()), to);
        } else if ((from ^ to) == 16){
          ep = (from + to) / 2;
        }
      }
    }
    mCastling &= CASTLE_KEEP[from] & CASTLE_KEEP[to];
    mKey ^= ZOBRIST.castling[mCastling];
    if (us == BLACK) ++mFullmove;
    mSide = (uint8_t)them;
    mKey ^= ZOBRIST.side;
    if (ep != NO_SQUARE) set_en_passant_if_capturable(ep);
  }

  // leaf nodes of the legal move tree, for testing move generation
  uint64_t perft(int depth) const {
    if (depth <= 0) return 1;
    ChessMoveList list;
    legal_moves(list);
    if (depth == 1) return list.size;
    uint64_t n = 0;
    for (ChessMove m : list){
      ChessPosition next = *this;
      next.make_move(m);
      n += next.perft(depth - 1);
    }
    return n;
  }

  // the key computed from scratch, to check the incremental one
  uint64_t compute_key() const {
    using namespace chess;
    uint64_t k = 0;
    for (int sq = 0; sq < 64; ++sq)
      if (mBoard[sq] != NO_PIECE) k ^= ZOBRIST.piece[mBoard[sq]][sq];
    k ^= ZOBRIST.castling[mCastling];
    if (mEp != NO_SQUARE) k ^= ZOBRIST.en_passant[mEp & 7];
    if (mSide == BLACK) k ^= ZOBRIST.side;
    return k;
  }

  s::ostream& print(s::ostream& out) const {
    for (int r = 7; r >= 0; --r){
      out << r + 1 << "  ";
      for (int f = 0; f < 8; ++f){
        int pc = mBoard[r * 8 + f];
        out << (pc == chess::NO_PIECE ? '.' : "PNBRQKpnbrqk"[pc]) << (f < 7 ? " " : "");
      }
      out << '\n';
    }
    out << "   a b c d e f g h\n" << fen() << '\n';
    return out;
  }

  friend bool operator==(const ChessPosition& a, const ChessPosition& b){
    return a.mBoard == b.mBoard and a.mSide == b.mSide and a.mCastling == b.mCastling and a.mEp == b.mEp
       and a.mHalfmove == b.mHalfmove and a.mFullmove == b.mFullmove;
  }

protected:
  [[gnu::always_inline]] void put_piece(int piece, int sq){
    mBoard[sq] = (uint8_t)piece;
    mByType[chess::piece_type(piece)] |= chess::bit(sq);
    mByColor[chess::piece_color(piece)] |= chess::bit(sq);
    mKey ^= chess::ZOBRIST.piece[piece][sq];
  }
  [[gnu::always_inline]] void remove_piece(int sq){
    int piece = mBoard[sq];
    mBoard[sq] = chess::NO_PIECE;
    mByType[chess::piece_type(piece)] &= ~chess::bit(sq);
    mByColor[chess::piece_color(piece)] &= ~chess::bit(sq);
    mKey ^= chess::ZOBRIST.piece[piece][sq];
  }
  [[gnu::always_inline]] void move_piece(int from, int to){
    int piece = mBoard[from];
    uint64_t m = chess::bit(from) | chess::bit(to);
    mBoard[from] = chess::NO_PIECE;
    mBoard[to] = (uint8_t)piece;
    mByType[chess::piece_type(piece)] ^= m;
    mByColor[chess::piece_color(piece)] ^= m;
    mKey ^= chess::ZOBRIST.piece[piece][from] ^ chess::ZOBRIST.piece[piece][to];
  }
  // the side to move may capture en passant on sq only when a pawn of theirs
  // can do it legally; otherwise no en passant square is set, so the key
  // matches the same position reached without the double push (FIDE counts
  // positions with the same legal moves as repeated)
  void set_en_passant_if_capturable(int sq){
    using namespace chess;
    uint64_t capturers = tables().pawn[mSide ^ 1][sq] & pieces(mSide, PAWN);
    if (not capturers) return;
    mEp = (uint8_t)sq;
    uint64_t checks = attackers_to(king_square(mSide), occupied()) & mByColor[mSide ^ 1];
    while (capturers)
      if (ep_legal(pop_lsb(capturers), checks)){
        mKey ^= ZOBRIST.en_passant[sq & 7];
        return;
      }
    mEp = NO_SQUARE;
  }

  s::array<uint64_t, 6> mByType{};
  s::array<uint64_t, 2> mByColor{};
  uint64_t              mKey = 0;
  s::array<uint8_t, 64> mBoard;
  uint16_t              mFullmove = 1;
  uint8_t               mSide = chess::WHITE;
  uint8_t               mCastling = 0;
  uint8_t               mEp = chess::NO_SQUARE;
  uint8_t               mHalfmove = 0;
};

inline s::ostream& operator<<(s::ostream& out, const ChessPosition& p){
  return p.print(out);
}

// draw rules. The FIDE Laws make threefold repetition and the 50 move rule
// draws a player may claim, and fivefold repetition and the 75 move rule
// automatic; a self-play agent cannot claim, so one of the two pairs is made
// automatic.
struct ChessRules {
  int  fifty_move_plies = 100;       // draw once this many plies pass without a capture or pawn move
  int  repetitions = 3;              // draw when a position occurs this many times, 0 disables
  bool insufficient_material = true; // draw when neither side can checkmate
  int  max_plies = 0;                // draw after this many plies, 0 for no limit (not a FIDE rule)
};

// the claimable draws played as automatic ones, as chess engines and
// AlphaZero do: threefold repetition and the 50 move rule
inline constexpr ChessRules CHESS_RULES{};
// only the automatic FIDE draws: fivefold repetition and the 75 move rule
inline constexpr ChessRules CHESS_FIDE_RULES{150, 5, true, 0};

enum class ChessResult : uint8_t {
  Ongoing,
  Checkmate,
  Stalemate,
  FiftyMoveRule,
  Repetition,
  InsufficientMaterial,
  MoveLimit,
};

inline s::ostream& operator<<(s::ostream& out, ChessResult r){
  constexpr const char* NAMES[] = {"ongoing", "checkmate", "stalemate", "move rule", "repetition", "insufficient material", "move limit"};
  return out << NAMES[(int)r];
}

// Chess as a MuZeroGame: player 0 is white, player 1 black.
//
// The model wants one action per board token, so a move takes two or three
// actions by the same player: select the piece (its square), pick its
// destination square (the king's two square move castles, a pawn's move to
// the en passant square captures en passant), then for a pawn reaching the
// last rank pick the piece it becomes. Squares are seen from the side to
// move: action a is square a for white and square a ^ 56 (ranks mirrored)
// for black, so both players see their pieces start on ranks 1 and 2. The
// actions are the 64 squares (0..63), the promotions to knight, bishop, rook
// and queen (64..67) and pass (68), which is never legal but is the extra
// action the model has.
//
// Positions since the last capture or pawn move are kept by key for the
// repetition rule. The game ends in checkmate, stalemate or one of the draws
// of the rules R.
template <ChessRules R = CHESS_RULES>
struct ChessGame {
  static_assert(R.fifty_move_plies >= 1 and R.fifty_move_plies <= 254, "the 50 move rule bounds the repetition history");
  static_assert(R.repetitions == 0 or R.repetitions >= 2);

  static constexpr int NUM_SQUARES     = 64;
  static constexpr int FIRST_PROMOTION = NUM_SQUARES;
  static constexpr int NUM_PROMOTIONS  = 4;
  static constexpr int PASS            = FIRST_PROMOTION + NUM_PROMOTIONS;
  static constexpr int NUM_ACTIONS     = PASS + 1;
  static constexpr int HISTORY         = R.fifty_move_plies + 1;

  enum class Phase : uint8_t { Select = 0, Move = 1, Promote = 2 };

  ChessGame(): ChessGame(ChessPosition::start()) {}
  explicit ChessGame(const ChessPosition& position): mPos(position) {
    mKeys.fill(0);
    if (mPos.halfmove_clock() < HISTORY) mKeys[mPos.halfmove_clock()] = mPos.key();
    update();
  }
  static ChessGame from_fen(const s::string& fen){ return ChessGame(ChessPosition::from_fen(fen)); }
  // copies only the history entries in use (keys up to the halfmove clock),
  // most of the object is the history array
  ChessGame(const ChessGame& o){ copy_from(o); }
  ChessGame& operator=(const ChessGame& o){
    if (this != &o) copy_from(o);
    return *this;
  }

  const ChessPosition& position() const { return mPos; }
  int to_play() const { return mPos.side(); }
  bool is_terminal() const { return mResult != ChessResult::Ongoing; }
  ChessResult result() const { return mResult; }
  // the winning player, -1 for a draw or an unfinished game
  int winner() const { return mWinner; }
  int outcome(int player) const {
    return mWinner < 0 ? 0 : mWinner == player ? 1 : -1;
  }
  Phase phase() const { return mPhase; }
  // the selected piece's square in the Move and Promote phases, the chosen
  // destination in the Promote phase, -1 otherwise (absolute squares)
  int selected_square() const { return mFrom; }
  int target_square() const { return mTo; }
  // earlier occurrences of the current position
  int repetitions() const { return mRepeats; }
  // plies played since the game began
  int ply() const { return mPly; }

  // action <-> absolute square for the player to move
  static int square_of(int action, int player){ return action ^ (player ? 56 : 0); }
  static int action_of(int square, int player){ return square ^ (player ? 56 : 0); }
  static int promotion_action(int piece_type){ return FIRST_PROMOTION + piece_type - chess::KNIGHT; }
  // the actions playing a legal move, returns how many (2 or 3)
  static int move_actions(ChessMove m, int player, int out[3]){
    out[0] = action_of(m.from(), player);
    out[1] = action_of(m.to(), player);
    if (m.kind() != ChessMove::Promotion) return 2;
    out[2] = promotion_action(m.promotion());
    return 3;
  }

  // squares whose piece has a legal move
  uint64_t movable() const { return mMovable; }
  // destinations of the piece on from
  uint64_t destinations(int from) const { return mPos.destinations(from, mInfo); }

  void legal_actions(ActionList<NUM_ACTIONS>& list) const {
    list.size = 0;
    if (is_terminal()) return;
    int me = to_play();
    switch (mPhase){
    case Phase::Select:
      for (uint64_t b = mMovable; b;) list.push_back(action_of(chess::pop_lsb(b), me));
      break;
    case Phase::Move:
      for (uint64_t b = destinations(mFrom); b;) list.push_back(action_of(chess::pop_lsb(b), me));
      break;
    case Phase::Promote:
      for (int a = FIRST_PROMOTION; a < PASS; ++a) list.push_back(a);
      break;
    }
  }

  bool is_legal(int action) const {
    if (is_terminal() or action < 0 or action >= NUM_ACTIONS) return false;
    switch (mPhase){
    case Phase::Select:
      return action < NUM_SQUARES and (mMovable & chess::bit(square_of(action, to_play())));
    case Phase::Move:
      return action < NUM_SQUARES and (destinations(mFrom) & chess::bit(square_of(action, to_play())));
    case Phase::Promote:
      return action >= FIRST_PROMOTION and action < PASS;
    }
    return false;
  }

  // action must be legal
  void apply(int action){
    assert(is_legal(action));
    switch (mPhase){
    case Phase::Select:
      mFrom = (int8_t)square_of(action, to_play());
      mPhase = Phase::Move;
      break;
    case Phase::Move:{
      int to = square_of(action, to_play());
      ChessMove m = mPos.make_move_from(mFrom, to);
      if (m.kind() == ChessMove::Promotion){
        mTo = (int8_t)to;
        mPhase = Phase::Promote;
      } else {
        play(m);
      }
    } break;
    case Phase::Promote:
      play(ChessMove(mFrom, mTo, ChessMove::Promotion, action - FIRST_PROMOTION + chess::KNIGHT));
      break;
    }
  }

  // plays a whole legal move at the start of a turn
  void apply_move(ChessMove m){
    assert(mPhase == Phase::Select);
    int actions[3];
    int n = move_actions(m, to_play(), actions);
    for (int i = 0; i < n; ++i) apply(actions[i]);
  }

  uint64_t hash() const {
    uint64_t extra = (uint64_t)mPhase | (uint64_t)(uint8_t)mFrom << 2 | (uint64_t)(uint8_t)mTo << 10
                   | (uint64_t)mRepeats << 18;
    return mPos.key() ^ mix64(extra ^ 0x5851f42d4c957f2dULL);
  }

  s::ostream& print(s::ostream& out) const {
    mPos.print(out);
    if (mPhase != Phase::Select) out << "selected " << chess::square_name(mFrom) << '\n';
    if (mPhase == Phase::Promote) out << "promoting on " << chess::square_name(mTo) << '\n';
    if (is_terminal()) out << "result: " << mResult << ", " << (mWinner < 0 ? "draw" : mWinner == 0 ? "white wins" : "black wins") << '\n';
    return out;
  }

protected:
  void play(ChessMove m){
    mPos.make_move(m);
    mPhase = Phase::Select;
    mFrom = mTo = -1;
    ++mPly;
    int h = mPos.halfmove_clock();
    mRepeats = 0;
    if (h < HISTORY){
      uint64_t key = mPos.key();
      mKeys[h] = key;
      for (int i = h - 2; i >= 0; i -= 2) mRepeats += mKeys[i] == key;
    }
    update();
  }

  // works out the movable pieces and whether the game ended
  void update(){
    mInfo = mPos.legal_info();
    mMovable = mPos.movable(mInfo);
    mWinner = -1;
    if (not mMovable){
      if (mInfo.checks){
        mResult = ChessResult::Checkmate;
        mWinner = (int8_t)(to_play() ^ 1);
      } else {
        mResult = ChessResult::Stalemate;
      }
    } else if (mPos.halfmove_clock() >= R.fifty_move_plies){
      mResult = ChessResult::FiftyMoveRule;
    } else if (R.repetitions and mRepeats + 1 >= R.repetitions){
      mResult = ChessResult::Repetition;
    } else if (R.insufficient_material and mPos.insufficient_material()){
      mResult = ChessResult::InsufficientMaterial;
    } else if (R.max_plies and mPly >= R.max_plies){
      mResult = ChessResult::MoveLimit;
    } else {
      mResult = ChessResult::Ongoing;
    }
  }

  void copy_from(const ChessGame& o){
    mPos = o.mPos;
    mInfo = o.mInfo;
    mMovable = o.mMovable;
    mPly = o.mPly;
    mFrom = o.mFrom;
    mTo = o.mTo;
    mWinner = o.mWinner;
    mRepeats = o.mRepeats;
    mPhase = o.mPhase;
    mResult = o.mResult;
    int n = s::min(o.mPos.halfmove_clock(), HISTORY - 1) + 1;
    s::copy_n(o.mKeys.data(), n, mKeys.data());
  }

  static uint64_t mix64(uint64_t x){
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
  }

  ChessPosition                 mPos;
  ChessPosition::LegalInfo      mInfo{};
  uint64_t                      mMovable = 0;
  int32_t                       mPly = 0;
  int8_t                        mFrom = -1;
  int8_t                        mTo = -1;
  int8_t                        mWinner = -1;
  uint8_t                       mRepeats = 0;
  Phase                         mPhase = Phase::Select;
  ChessResult                   mResult = ChessResult::Ongoing;
  // keys of the positions since the last capture or pawn move, by halfmove clock
  s::array<uint64_t, HISTORY>   mKeys;
};

using Chess = ChessGame<CHESS_RULES>;
using ChessFide = ChessGame<CHESS_FIDE_RULES>;

template <ChessRules R>
s::ostream& operator<<(s::ostream& out, const ChessGame<R>& game){
  return game.print(out);
}

static_assert(MuZeroGame<Chess>);
static_assert(MuZeroGame<ChessFide>);

}  // namespace rlbg

#endif//RLBG_CHESS
