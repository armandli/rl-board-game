#include <algorithm>
#include <cstdint>
#include <random>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include <card_janggi_muzero.h>

#include <encoder/card_janggi_encoder.h>

namespace r = rlbg;

using Game = r::CardJanggiMuZero;
using Inner = Game::Inner;
using Enc = r::CardJanggiEncoder<>;

namespace {

std::vector<int> legal_of(const Game& g){
  r::ActionList<Game::NUM_ACTIONS> list;
  g.legal_actions(list);
  return std::vector<int>(list.begin(), list.end());
}

// random games as their action sequences, cut at random lengths
std::vector<std::vector<int>> random_games(int n, uint64_t seed, int max_len = 700){
  std::mt19937_64 rng(seed);
  std::vector<std::vector<int>> out;
  for (int i = 0; i < n; ++i){
    Game g;
    std::vector<int> seq;
    int stop = std::uniform_int_distribution<int>(0, max_len)(rng);
    while (not g.is_terminal() and (int)seq.size() < stop){
      std::vector<int> legal = legal_of(g);
      int a = legal[std::uniform_int_distribution<int>(0, (int)legal.size() - 1)(rng)];
      seq.push_back(a);
      g.apply(a);
    }
    out.push_back(seq);
  }
  return out;
}

Game replay(const std::vector<int>& seq, const std::vector<int>& amap){
  Game g;
  for (int a : seq){
    EXPECT_TRUE(g.is_legal(amap[a])) << g;
    g.apply(amap[a]);
  }
  return g;
}

std::vector<int> identity(){
  std::vector<int> v(Game::NUM_ACTIONS);
  for (int i = 0; i < Game::NUM_ACTIONS; ++i) v[i] = i;
  return v;
}

std::vector<uint8_t> encode(const Enc& enc, const Game& g){
  std::vector<uint8_t> f(enc.observation_size());
  enc.encode(g, f.data());
  return f;
}

} // namespace

// the moves reachable by select then move are exactly the inner game's moves,
// and the four picks of an order set the inner order
TEST(CardJanggiMuZero, MatchesInnerGame){
  std::mt19937_64 rng(7);
  for (int game = 0; game < 200; ++game){
    Game g;
    int actions = 0;
    while (not g.is_terminal()){
      const Inner& in = g.game();
      ASSERT_EQ(g.to_play(), in.to_play());
      std::vector<int> legal = legal_of(g);
      ASSERT_FALSE(legal.empty());
      if (g.step() == Game::Step::Select){
        r::ActionList<Inner::NUM_ACTIONS> inner;
        in.legal_actions(inner);
        std::set<int> want(inner.begin(), inner.end()), got;
        int p = g.to_play();
        for (int a : legal){
          if (a == Game::PASS){
            got.insert(Inner::PASS);
            continue;
          }
          Game h = g;
          h.apply(a);
          ASSERT_EQ(h.step(), Game::Step::Move);
          ASSERT_EQ(h.selected(), Game::absolute(p, a));
          for (int b : legal_of(h)) got.insert(Inner::move_action(h.selected(), Game::absolute(p, b)));
        }
        ASSERT_EQ(want, got);
      } else if (g.step() == Game::Step::Order){
        ASSERT_EQ((int)legal.size(), Game::NUM_CARDS - g.picked());
        for (int a : legal) ASSERT_GE(a, Game::FIRST_CARD);
      }
      Game before = g;
      int a = legal[std::uniform_int_distribution<int>(0, (int)legal.size() - 1)(rng)];
      g.apply(a);
      ++actions;
      if (before.step() == Game::Step::Order and before.picked() == Game::PICKS - 1){
        // the order went into the inner game
        int p = before.to_play();
        const Inner& in2 = g.game();
        ASSERT_EQ(g.picked(), 0);
        int len = before.game().order_length(p);
        ASSERT_EQ(in2.order_size(p), len);
        for (int i = 0; i < Game::PICKS - 1; ++i) ASSERT_EQ(in2.order(p)[i], before.picks()[i]);
        ASSERT_EQ(in2.order(p)[Game::PICKS - 1], a - Game::FIRST_CARD);
        if (len == Game::NUM_CARDS){
          std::set<int> cards(in2.order(p).begin(), in2.order(p).end());
          ASSERT_EQ(cards.size(), 5u);
        }
      }
    }
    ASSERT_LT(actions, 200 * 2 + 50 * 4);
  }
}

TEST(CardJanggiMuZero, HashSeesSubSteps){
  Game g;
  uint64_t h0 = g.hash();
  g.apply(Game::FIRST_CARD + 2);
  uint64_t h1 = g.hash();
  EXPECT_NE(h0, h1);
  Game g2;
  g2.apply(Game::FIRST_CARD + 3);
  EXPECT_NE(h1, g2.hash());
  for (int k : {0, 1, 4}) g.apply(Game::FIRST_CARD + k);
  for (int k : {0, 1, 2, 3}) g.apply(Game::FIRST_CARD + k);
  ASSERT_EQ(g.step(), Game::Step::Select);
  uint64_t hs = g.hash();
  g.apply(legal_of(g)[0]);
  ASSERT_EQ(g.step(), Game::Step::Move);
  EXPECT_NE(hs, g.hash());
}

TEST(CardJanggiEncoder, Dimensions){
  Enc enc;
  EXPECT_EQ(enc.num_tokens(), 35);
  EXPECT_EQ(enc.num_actions(), 36);
  EXPECT_EQ(enc.num_actions(), enc.num_tokens() + 1);
  EXPECT_GT(enc.num_features(), enc.num_token_classes());
  EXPECT_EQ(enc.num_symmetries(), 2);
}

TEST(CardJanggiEncoder, StartPositionSeenFromEitherSide){
  Enc enc;
  Game g;
  std::vector<uint8_t> t(enc.num_tokens());
  enc.encode_tokens(g, t.data());
  // own king at the bottom middle, own pawns beside and above it
  EXPECT_EQ(t[27], 2);
  EXPECT_EQ(t[26], 1);
  EXPECT_EQ(t[28], 1);
  EXPECT_EQ(t[22], 1);
  EXPECT_EQ(t[2], 4);
  EXPECT_EQ(t[1], 3);
  for (int k = 0; k < 5; ++k) EXPECT_EQ(t[30 + k], Enc::CARD_CLASS);
  for (int k : {0, 1, 2, 3}) g.apply(Game::FIRST_CARD + k);
  ASSERT_EQ(g.to_play(), 1);
  std::vector<uint8_t> t1(enc.num_tokens());
  enc.encode_tokens(g, t1.data());
  EXPECT_EQ(t, t1);
}

// the one-hot class features agree with encode_tokens, legal flags with the
// legal actions, and every card token carries exactly one own and one
// opponent status
TEST(CardJanggiEncoder, FeaturesConsistent){
  Enc enc;
  for (const auto& seq : random_games(150, 3)){
    Game g = replay(seq, identity());
    std::vector<uint8_t> f = encode(enc, g);
    std::vector<uint8_t> t(enc.num_tokens());
    enc.encode_tokens(g, t.data());
    std::vector<int> legal = legal_of(g);
    for (int i = 0; i < enc.num_tokens(); ++i){
      const uint8_t* x = f.data() + i * enc.num_features();
      int ones = 0;
      for (int c = 0; c < enc.num_token_classes(); ++c) ones += x[c];
      ASSERT_EQ(ones, 1);
      ASSERT_EQ(x[t[i]], 1);
      bool is_legal = std::find(legal.begin(), legal.end(), i) != legal.end();
      ASSERT_EQ(x[6], is_legal);
      if (i >= Enc::NUM_CELLS){
        int own = 0, opp = 0;
        for (int k = 15; k <= 21; ++k) own += x[k];
        for (int k = 22; k <= 24; ++k) opp += x[k];
        ASSERT_EQ(own, 1);
        ASSERT_EQ(opp, 1);
      }
    }
  }
}

// redrawing what the side to move cannot see changes nothing it is shown
TEST(CardJanggiEncoder, HiddenCardsNotEncoded){
  Enc enc;
  std::mt19937_64 rng(11);
  int changed = 0;
  for (const auto& seq : random_games(300, 5)){
    Game g = replay(seq, identity());
    if (g.is_terminal()) continue;
    std::vector<uint8_t> f = encode(enc, g);
    for (int i = 0; i < 4; ++i){
      Game h = g;
      h.determinize(g.to_play(), rng);
      changed += h.game().order(g.to_play() ^ 1) != g.game().order(g.to_play() ^ 1);
      ASSERT_EQ(f, encode(enc, h));
    }
  }
  EXPECT_GT(changed, 20);
}

// the mirror maps actions to actions of the mirrored game, and its encoding
// to the permuted encoding
TEST(CardJanggiEncoder, MirrorSymmetry){
  Enc enc;
  const auto& tmap = enc.token_map(1);
  const auto& amap = enc.action_map(1);
  for (const auto& seq : random_games(100, 9)){
    Game g = replay(seq, identity());
    Game m = replay(seq, amap);
    ASSERT_EQ(g.is_terminal(), m.is_terminal());
    ASSERT_EQ(g.outcome(0), m.outcome(0));
    std::vector<uint8_t> fg = encode(enc, g), fm = encode(enc, m);
    int nf = enc.num_features();
    for (int i = 0; i < enc.num_tokens(); ++i)
      for (int k = 0; k < nf; ++k) ASSERT_EQ(fg[i * nf + k], fm[tmap[i] * nf + k]) << "token " << i << " feature " << k;
  }
}

TEST(CardJanggiEncoder, FlipTokenClass){
  Enc enc;
  EXPECT_EQ(enc.flip_token_class(0), 0);
  EXPECT_EQ(enc.flip_token_class(1), 3);
  EXPECT_EQ(enc.flip_token_class(2), 4);
  EXPECT_EQ(enc.flip_token_class(3), 1);
  EXPECT_EQ(enc.flip_token_class(4), 2);
  EXPECT_EQ(enc.flip_token_class(5), 5);
}
