#ifndef RLBG_ENCODER_CHESS_ENCODER_H
#define RLBG_ENCODER_CHESS_ENCODER_H

#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

#include <chess.h>

#include <encoder/encoder.h>

namespace rlbg {

namespace s = std;

// one token per square (0..63) seen from the side to move, as the actions
// are: token i is square i for white and square i ^ 56 for black, so the
// player to move always plays up the board. Then one token per promotion
// choice (64..67: knight, bishop, rook, queen), so token i is also action i
// and pass is the extra action the model expects. Features, all relative to
// the side to move:
//   0..12  token class: 0 empty or promotion token, 1..6 own pawn, knight,
//          bishop, rook, queen, king, 7..12 the opponent's
//   13     legal action on this token
//   14     selected piece (Move and Promote phases)
//   15     chosen destination (Promote phase)
//   16..18 phase one-hot: select, move, promote
//   19, 20 square attacked by the opponent, by the side to move
//   21     en passant square
//   22..25 castling rights: own king side, own queen side, opponent's
//   26     side to move in check
//   27..30 plies without capture or pawn move >= 1/5 .. 4/5 of the 50 move rule
//   31, 32 position occurred before at least once, twice
//   33, 34 game length >= 1/2, 3/4 of the rules' ply limit (never set without one)
// Features 21..34 other than 21 repeat on every token. The game is Markov in
// this state, so no history planes are needed.
//
// There are no symmetries: castling breaks the left-right mirror, and the
// color mirror is already applied by the encoding. The ownership target
// (final token classes, from encode_tokens_absolute) is not seen from the
// side to move the way the board tokens are, so train with ownership_weight 0.
template <ChessRules R = CHESS_RULES>
struct ChessEncoder : Encoder<ChessGame<R>> {
  using Game = ChessGame<R>;

  static constexpr int NUM_TOKENS   = Game::PASS;
  static constexpr int NUM_CLASSES  = 13;
  static constexpr int NUM_FEATURES = 35;

  ChessEncoder(){
    mTokenMap.resize(NUM_TOKENS);
    s::iota(mTokenMap.begin(), mTokenMap.end(), 0);
    mActionMap.resize(Game::NUM_ACTIONS);
    s::iota(mActionMap.begin(), mActionMap.end(), 0);
  }

  int num_tokens() const override { return NUM_TOKENS; }
  int num_features() const override { return NUM_FEATURES; }
  int num_actions() const override { return Game::NUM_ACTIONS; }
  int num_token_classes() const override { return NUM_CLASSES; }

  void encode(const Game& game, uint8_t* features) const override {
    using namespace chess;
    s::fill(features, features + NUM_TOKENS * NUM_FEATURES, 0);
    const ChessPosition& pos = game.position();
    const int me = game.to_play();
    uint8_t tokens[NUM_TOKENS];
    fill_tokens(game, me, tokens);

    ActionList<Game::NUM_ACTIONS> legal;
    game.legal_actions(legal);
    bool legal_token[NUM_TOKENS] = {};
    for (int a : legal)
      if (a < NUM_TOKENS) legal_token[a] = true;

    uint64_t occ = pos.occupied();
    uint64_t theirs = pos.attacks_by(me ^ 1, occ);
    uint64_t ours = pos.attacks_by(me, occ);

    uint8_t shared[NUM_FEATURES] = {};
    if (not game.is_terminal()) shared[16 + (int)game.phase()] = 1;
    int oo = me == WHITE ? WHITE_OO : BLACK_OO, ooo = me == WHITE ? WHITE_OOO : BLACK_OOO;
    int opp_oo = me == WHITE ? BLACK_OO : WHITE_OO, opp_ooo = me == WHITE ? BLACK_OOO : WHITE_OOO;
    shared[22] = (pos.castling() & oo) != 0;
    shared[23] = (pos.castling() & ooo) != 0;
    shared[24] = (pos.castling() & opp_oo) != 0;
    shared[25] = (pos.castling() & opp_ooo) != 0;
    shared[26] = pos.in_check();
    for (int k = 1; k <= 4; ++k) shared[26 + k] = pos.halfmove_clock() * 5 >= R.fifty_move_plies * k;
    shared[31] = game.repetitions() >= 1;
    shared[32] = game.repetitions() >= 2;
    if (R.max_plies > 0){
      shared[33] = game.ply() * 2 >= R.max_plies;
      shared[34] = game.ply() * 4 >= R.max_plies * 3;
    }

    for (int i = 0; i < NUM_TOKENS; ++i){
      uint8_t* f = features + i * NUM_FEATURES;
      for (int k = 22; k < NUM_FEATURES; ++k) f[k] = shared[k];
      for (int k = 16; k < 19; ++k) f[k] = shared[k];
      f[tokens[i]] = 1;
      f[13] = legal_token[i];
      if (i < Game::NUM_SQUARES){
        int sq = Game::square_of(i, me);
        f[14] = sq == game.selected_square();
        f[15] = sq == game.target_square();
        f[19] = (theirs >> sq) & 1;
        f[20] = (ours >> sq) & 1;
        f[21] = sq == pos.en_passant();
      }
    }
  }
  void encode_tokens(const Game& game, uint8_t* tokens) const override {
    fill_tokens(game, game.to_play(), tokens);
  }
  void encode_tokens_absolute(const Game& game, uint8_t* tokens) const override {
    fill_tokens(game, 0, tokens);
  }
  int flip_token_class(int token_class) const override {
    return token_class == 0 ? 0 : token_class <= 6 ? token_class + 6 : token_class - 6;
  }
  // pawn 1, knight 3, bishop 3, rook 5, queen 9
  float final_material(const uint8_t* final_tokens) const override {
    static constexpr int VALUE[7] = {0, 1, 3, 3, 5, 9, 0};
    int m = 0;
    for (int i = 0; i < Game::NUM_SQUARES; ++i){
      int c = final_tokens[i];
      if (c >= 1 and c <= 6) m += VALUE[c];
      else if (c >= 7)       m -= VALUE[c - 6];
    }
    return (float)m;
  }

  int num_symmetries() const override { return 1; }
  const s::vector<int>& token_map(int) const override { return mTokenMap; }
  const s::vector<int>& action_map(int) const override { return mActionMap; }

protected:
  // classes seen from player, squares in player's frame
  static void fill_tokens(const Game& game, int player, uint8_t* tokens){
    const ChessPosition& pos = game.position();
    for (int i = 0; i < Game::NUM_SQUARES; ++i){
      int pc = pos.piece_on(Game::square_of(i, player));
      tokens[i] = pc == chess::NO_PIECE ? 0
                : (uint8_t)((chess::piece_color(pc) == player ? 1 : 7) + chess::piece_type(pc));
    }
    for (int i = Game::NUM_SQUARES; i < NUM_TOKENS; ++i) tokens[i] = 0;
  }

  s::vector<int> mTokenMap;
  s::vector<int> mActionMap;
};

}  // namespace rlbg

#endif//RLBG_ENCODER_CHESS_ENCODER_H
