#ifndef RLBG_OTHELLO_BITS
#define RLBG_OTHELLO_BITS

// 8x8 othello move generation on bitboards (square r * 8 + c), shared by
// OthelloBitboard, OthelloBoard<8> and the alpha-beta agent
#include <bit>
#include <cstdint>

namespace rlbg::othello_bits {

namespace s = std;

// excludes columns 0 and 7: runs that move across columns pass only through
// the inner columns, so they never wrap around the board edge
constexpr uint64_t INNER = 0x7e7e7e7e7e7e7e7eULL;

template <int D>
constexpr uint64_t shift(uint64_t b){
  if constexpr (D > 0) return b << D;
  else                 return b >> -D;
}

// empty or not, squares one step beyond each run of mo that starts next to p
// in direction D; doubling the step covers the 6 square runs in 4 shifts
template <int D>
constexpr uint64_t beyond_runs(uint64_t p, uint64_t mo){
  uint64_t f = mo & shift<D>(p);
  f |= mo & shift<D>(f);
  uint64_t pairs = mo & shift<D>(mo);
  f |= pairs & shift<2 * D>(f);
  f |= pairs & shift<2 * D>(f);
  return shift<D>(f);
}

// placements for p against o
constexpr uint64_t legal_moves(uint64_t p, uint64_t o){
  uint64_t mo = o & INNER;
  uint64_t m = beyond_runs<1>(p, mo) | beyond_runs<-1>(p, mo) | beyond_runs<8>(p, o) | beyond_runs<-8>(p, o)
             | beyond_runs<9>(p, mo) | beyond_runs<-9>(p, mo) | beyond_runs<7>(p, mo) | beyond_runs<-7>(p, mo);
  return m & ~(p | o);
}

// the squares beyond each square to the edge in 8 directions: the first 4
// (E, S, SE, SW) toward higher indices, the last 4 (W, N, NW, NE) toward
// lower ones
struct Rays {
  uint64_t rays[64][8];
};

constexpr Rays make_rays(){
  constexpr int dr[8] = {0, 1, 1, 1, 0, -1, -1, -1};
  constexpr int dc[8] = {1, 0, 1, -1, -1, 0, -1, 1};
  Rays t{};
  for (int sq = 0; sq < 64; ++sq)
    for (int k = 0; k < 8; ++k){
      uint64_t m = 0;
      for (int r = sq / 8 + dr[k], c = sq % 8 + dc[k]; r >= 0 and r < 8 and c >= 0 and c < 8; r += dr[k], c += dc[k])
        m |= 1ULL << (r * 8 + c);
      t.rays[sq][k] = m;
    }
  return t;
}

inline constexpr Rays RAYS = make_rays();

// discs of o flipped by p placing on sq: along each ray the first square
// that is not o's (the outflank) must be p's, then the o discs before it flip
constexpr uint64_t flips(uint64_t p, uint64_t o, int sq){
  const uint64_t* rays = RAYS.rays[sq];
  uint64_t f = 0;
  for (int k = 0; k < 4; ++k){
    uint64_t ray = rays[k];
    uint64_t blockers = ray & ~o;
    uint64_t outflank = blockers & -blockers;
    f |= (outflank - 1) & ray & -(uint64_t)((outflank & p) != 0);
  }
  for (int k = 4; k < 8; ++k){
    uint64_t ray = rays[k];
    uint64_t blockers = ray & ~o;
    uint64_t outflank = (0x8000000000000000ULL >> s::countl_zero(blockers | 1)) & blockers;
    f |= ray & -(outflank << 1) & -(uint64_t)((outflank & p) != 0);
  }
  return f;
}

// a uniformly random set bit of m != 0, from a 64 bit random number r
inline int random_bit(uint64_t m, uint64_t r){
  uint64_t k = (uint64_t)(((unsigned __int128)r * (unsigned)s::popcount(m)) >> 64);
#ifdef __BMI2__
  return s::countr_zero(__builtin_ia32_pdep_di(1ULL << k, m));
#else
  for (; k > 0; --k) m &= m - 1;
  return s::countr_zero(m);
#endif
}

}  // namespace rlbg::othello_bits

#endif//RLBG_OTHELLO_BITS
