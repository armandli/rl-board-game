#include <algorithm>
#include <cmath>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <chess.h>
#include <othello_bitboard.h>

#include <encoder/chess_encoder.h>
#include <encoder/othello_encoder.h>
#include <experience/fifo_replay_buffer.h>
#include <training/batch.h>

#include <common/random_games.h>

namespace r = rlbg;
namespace rt = rlbg::test;

using Game = r::OthelloBitboard;

namespace {

constexpr int K = 5;

struct Fixture {
  r::OthelloEncoder enc;
  r::BatchBuilder<Game> builder{&enc, 1, K, true};
  r::TrainingBatch batch;
  std::mt19937_64 rng{1};

  Fixture(){ batch.resize(1, K, 64, 4, 65); }
};

} // namespace

TEST(BatchBuilder, IdentitySampleCopiesTheTrajectory){
  Fixture f;
  auto t = rt::random_trajectory(f.enc, f.rng);
  ASSERT_GT(t->length, 3 + K + 1);
  f.builder.fill(*t, 3, 0, 0, f.batch);
  const r::TrainingBatch& b = f.batch;
  EXPECT_TRUE(std::equal(b.observations.begin(), b.observations.end(), t->observation(3)));
  for (int k = 0; k <= K; ++k){
    int j = 3 + k;
    EXPECT_EQ(b.state_mask[k], 1.f);
    EXPECT_EQ(b.value_mask[k], 1.f);
    EXPECT_EQ(b.policy_mask[k], 1.f);
    // without a bootstrap horizon the value target is the final result, one hot
    for (int c = 0; c < 3; ++c)
      EXPECT_EQ(b.values[k * 3 + c], c == t->value_target(j) + 1 ? 1.f : 0.f);
    for (int a = 0; a < 65; ++a) EXPECT_EQ(b.policies[k * 65 + a], t->policies[j * 65 + a]);
    for (int i = 0; i < 64; ++i){
      EXPECT_EQ(b.tokens[k * 64 + i], t->token_classes(j)[i]);
      int c = t->final_tokens[i];
      EXPECT_EQ(b.ownership[k * 64 + i], t->to_play[j] == 0 ? c : f.enc.flip_token_class(c));
    }
    if (k > 0)
      EXPECT_TRUE(std::equal(t->observation(j), t->observation(j) + 256, b.target_observations.begin() + (k - 1) * 256));
    if (k < K){
      EXPECT_EQ(b.actions[k], t->actions[j]);
      EXPECT_EQ(b.rewards[k], t->rewards[j] + 1);
      EXPECT_EQ(b.reward_mask[k], 1.f);
    }
  }
}

TEST(BatchBuilder, MasksStopAtTheEndOfTheGame){
  Fixture f;
  auto t = rt::random_trajectory(f.enc, f.rng);
  int L = t->length;
  f.builder.fill(*t, L - 2, 0, 0, f.batch);
  const r::TrainingBatch& b = f.batch;
  // states L-2, L-1 are playable, L is terminal, beyond does not exist
  for (int k = 0; k <= K; ++k){
    int j = L - 2 + k;
    EXPECT_EQ(b.value_mask[k], j < L ? 1.f : 0.f) << k;
    EXPECT_EQ(b.policy_mask[k], j < L ? 1.f : 0.f) << k;
    EXPECT_EQ(b.state_mask[k], j <= L ? 1.f : 0.f) << k;
    if (k < K){
      EXPECT_EQ(b.reward_mask[k], j < L ? 1.f : 0.f) << k;
      if (j >= L) EXPECT_EQ(b.actions[k], 0) << "padding action";
    }
  }
  // the move into the terminal state is rewarded with the result for its mover
  int mover = t->to_play[L - 1];
  int result = mover == 0 ? t->outcome : -t->outcome;
  EXPECT_EQ(b.rewards[1], result + 1);
  // the terminal observation is still a consistency target
  EXPECT_TRUE(std::equal(t->observation(L), t->observation(L) + 256, b.target_observations.begin() + 256));
}

TEST(BatchBuilder, FastSearchesAreNotPolicyTargets){
  Fixture f;
  auto t = rt::random_trajectory(f.enc, f.rng, 0.0);
  f.builder.fill(*t, 0, 0, 0, f.batch);
  for (int k = 0; k <= K; ++k){
    EXPECT_EQ(f.batch.policy_mask[k], 0.f);
    EXPECT_EQ(f.batch.value_mask[k], 1.f);
  }
}

// under every symmetry the sample stays a consistent othello sample: the
// policy covers legal squares of the transformed board, token classes agree
// with the features, and actions lead to the transformed next states
TEST(BatchBuilder, SymmetriesTransformEveryTargetAlike){
  Fixture f;
  auto t = rt::random_trajectory(f.enc, f.rng);
  for (int sym = 0; sym < 8; ++sym){
    f.builder.fill(*t, 5, sym, 0, f.batch);
    const r::TrainingBatch& b = f.batch;
    const std::vector<int>& m = f.enc.token_map(sym);
    for (int k = 0; k <= K; ++k){
      const uint8_t* obs = k == 0 ? b.observations.data() : b.target_observations.data() + (k - 1) * 256;
      for (int i = 0; i < 64; ++i){
        int c = b.tokens[k * 64 + i];
        ASSERT_EQ(obs[i * 4 + c], 1) << "token class matches features, sym " << sym;
        if (k < K and b.policies[k * 65 + i] > 0.f) ASSERT_EQ(obs[i * 4 + 3], 1) << "policy on a legal square";
      }
      for (int i = 0; i < 64; ++i)
        ASSERT_EQ(b.tokens[k * 64 + m[i]], t->token_classes(5 + k)[i]);
      if (k < K) ASSERT_EQ(b.actions[k], f.enc.action_map(sym)[t->actions[5 + k]]);
    }
  }
}

TEST(BatchBuilder, BuildsFromReplay){
  r::OthelloEncoder enc;
  std::mt19937_64 rng(2);
  r::FifoReplayBuffer replay(100000);
  for (int i = 0; i < 10; ++i) replay.add(rt::random_trajectory(enc, rng, 0.7));
  r::BatchBuilder<Game> builder(&enc, 32, K, true);
  r::TrainingBatch b;
  builder.build(replay, rng, b);
  EXPECT_EQ(b.B, 32);
  EXPECT_EQ(b.observations.size(), 32u * 64 * 4);
  for (int s = 0; s < 32; ++s){
    EXPECT_EQ(b.value_mask[s * (K + 1)], 1.f) << "the sampled position is never terminal";
    for (int k = 0; k <= K; ++k){
      size_t i = s * (K + 1) + k;
      if (b.value_mask[i] > 0) EXPECT_EQ(b.state_mask[i], 1.f);
      if (b.policy_mask[i] > 0) EXPECT_EQ(b.value_mask[i], 1.f);
      if (k < K) EXPECT_EQ(b.reward_mask[s * K + k], b.state_mask[i + 1]);
    }
  }
}

namespace {

// a trajectory whose root values are all searched by network version 1000
std::shared_ptr<r::Trajectory> searched_trajectory(r::OthelloEncoder& enc, std::mt19937_64& rng){
  auto t = rt::random_trajectory(enc, rng);
  t->model_version = 1000;
  for (int i = 0; i < t->length; ++i){
    t->root_values[i] = 0.01f * (i + 1);
    t->value_versions[i] = 1000;
  }
  return t;
}

// expected bootstrap of state j from the root value of state i
float boot(const r::Trajectory& t, int j, int i){
  return t.to_play[i] == t.to_play[j] ? t.root_values[i] : -t.root_values[i];
}

float expectation(const r::TrainingBatch& b, int k){
  return b.values[k * 3 + 2] - b.values[k * 3];
}

r::ValueTargetConfig value_config(){
  return r::ValueTargetConfig{.horizon = 10, .min_horizon = 2, .horizon_decay_steps = 100, .max_value_age = 500};
}

} // namespace

TEST(BatchBuilder, FreshGamesBootstrapAfterTheFullHorizon){
  r::OthelloEncoder enc;
  std::mt19937_64 rng(5);
  r::BatchBuilder<Game> builder(&enc, 1, K, false, value_config());
  r::TrainingBatch b;
  b.resize(1, K, 64, 4, 65);
  auto t = searched_trajectory(enc, rng);
  ASSERT_GT(t->length, 20);
  builder.fill(*t, 0, 0, 0, b, 1000);
  for (int k = 0; k <= K; ++k){
    EXPECT_NEAR(expectation(b, k), boot(*t, k, k + 10), 1e-6) << k;
    // two hot on {-1, 0, +1}
    EXPECT_NEAR(b.values[k * 3] + b.values[k * 3 + 1] + b.values[k * 3 + 2], 1.f, 1e-6);
    EXPECT_TRUE(b.values[k * 3] == 0.f or b.values[k * 3 + 2] == 0.f);
  }
}

TEST(BatchBuilder, OlderGamesBootstrapSooner){
  r::OthelloEncoder enc;
  std::mt19937_64 rng(6);
  r::BatchBuilder<Game> builder(&enc, 1, K, false, value_config());
  r::TrainingBatch b;
  b.resize(1, K, 64, 4, 65);
  auto t = searched_trajectory(enc, rng);
  // the game is 450 steps old: horizon 10 - 4 = 6; values 450 old are fresh
  builder.fill(*t, 0, 0, 0, b, 1450);
  EXPECT_NEAR(expectation(b, 0), boot(*t, 0, 6), 1e-6);
  // 2000 steps old: the horizon bottoms out at 2, but the values are stale
  builder.fill(*t, 0, 0, 0, b, 3000);
  EXPECT_NEAR(expectation(b, 0), (float)t->value_target(0), 1e-6) << "stale values fall back to the result";
  // a reanalyzed value further on is still used
  t->value_versions[5] = 2900;
  builder.fill(*t, 0, 0, 0, b, 3000);
  EXPECT_NEAR(expectation(b, 0), boot(*t, 0, 5), 1e-6);
}

TEST(BatchBuilder, BootstrapNeedsASearchedValueBeforeTheEnd){
  r::OthelloEncoder enc;
  std::mt19937_64 rng(7);
  r::BatchBuilder<Game> builder(&enc, 1, K, false, value_config());
  r::TrainingBatch b;
  b.resize(1, K, 64, 4, 65);
  auto t = searched_trajectory(enc, rng);
  int L = t->length;
  // the horizon reaches past the end of the game: the final result
  builder.fill(*t, L - 3, 0, 0, b, 1000);
  for (int k = 0; k < 3; ++k)
    EXPECT_NEAR(expectation(b, k), (float)t->value_target(L - 3 + k), 1e-6) << k;
  // unsearched (forced) moves are skipped
  t->value_versions[10] = r::Trajectory::NO_VALUE;
  builder.fill(*t, 0, 0, 0, b, 1000);
  EXPECT_NEAR(expectation(b, 0), boot(*t, 0, 11), 1e-6);
}

TEST(BatchBuilder, DrawMaterialShapesOnlyDrawnChessGames){
  r::ChessEncoder<r::CHESS_RULES> enc;
  r::Trajectory t;
  t.length = 2;
  t.num_tokens = enc.num_tokens();
  t.to_play = {0, 1, 0};
  t.final_tokens.assign(enc.num_tokens(), 0);
  // player 0: king and queen; player 1: king and pawn, so player 0 is 8 up
  t.final_tokens[4] = 6;
  t.final_tokens[3] = 5;
  t.final_tokens[60] = 12;
  t.final_tokens[52] = 7;
  EXPECT_EQ(enc.final_material(t.final_tokens.data()), 8.f);

  r::BatchBuilder<r::Chess> plain(&enc, 1, K, false);
  EXPECT_EQ(plain.value_target(t, 0, 0), 0.f);

  r::ValueTargetConfig vc;
  vc.draw_material = 0.5f;
  r::BatchBuilder<r::Chess> shaped(&enc, 1, K, false, vc);
  float expected = 0.5f * std::tanh(8.f / 5.f);
  EXPECT_FLOAT_EQ(shaped.value_target(t, 0, 0), expected);
  EXPECT_FLOAT_EQ(shaped.value_target(t, 1, 0), -expected);

  // decisive results are not shaped
  t.outcome = -1;
  EXPECT_EQ(shaped.value_target(t, 0, 0), -1.f);
  EXPECT_EQ(shaped.value_target(t, 1, 0), 1.f);
}

TEST(BatchBuilder, DrawMaterialIsZeroWithoutMaterial){
  Fixture f;
  r::ValueTargetConfig vc;
  vc.draw_material = 0.5f;
  r::BatchBuilder<Game> shaped(&f.enc, 1, K, false, vc);
  auto t = rt::random_trajectory(f.enc, f.rng);
  t->outcome = 0;
  EXPECT_EQ(shaped.value_target(*t, 0, 0), 0.f);
}

TEST(BatchBuilder, LambdaReturnsMixSearchValuesWithTheResult){
  r::OthelloEncoder enc;
  r::Trajectory t;
  t.length = 4;
  t.num_tokens = enc.num_tokens();
  t.to_play = {0, 0, 1, 0, 1};
  t.rewards = {0, 0, 0, 1};
  t.outcome = 1;
  t.root_values = {0.2f, 0.9f, -0.4f, 0.6f};
  // state 1 was played without a search
  t.value_versions = {1, r::Trajectory::NO_VALUE, 1, 1};
  r::ValueTargetConfig vc;
  vc.lambda = 0.75f;
  r::BatchBuilder<Game> b(&enc, 1, 0, false, vc);
  float g3 = 0.25f * 0.6f + 0.75f * 1.f;
  float g2 = 0.25f * -0.4f + 0.75f * -g3;
  float g1 = -g2;
  float g0 = 0.25f * 0.2f + 0.75f * g1;
  EXPECT_FLOAT_EQ(b.value_target(t, 3, 100000), g3);
  EXPECT_FLOAT_EQ(b.value_target(t, 2, 100000), g2);
  EXPECT_FLOAT_EQ(b.value_target(t, 1, 100000), g1);
  EXPECT_FLOAT_EQ(b.value_target(t, 0, 100000), g0);
  vc.lambda = 1.f;
  r::BatchBuilder<Game> plain(&enc, 1, 0, false, vc);
  EXPECT_EQ(plain.value_target(t, 0, 0), 1.f);
  EXPECT_EQ(plain.value_target(t, 2, 0), -1.f);
}
