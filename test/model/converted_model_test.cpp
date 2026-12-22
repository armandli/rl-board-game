// the Card Janggi model converted from LibTorch (muzero_torch_to_mlx) must
// give the outputs LibTorch computed, on whatever device MLX runs here
#include <cstdlib>

#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>

#include <gtest/gtest.h>
#include <mlx/mlx.h>

#include <encoder/card_janggi_encoder.h>
#include <model/model_inference.h>
#include <model/transformer_muzero.h>

namespace s = std;
namespace mx = mlx::core;
namespace r = rlbg;

namespace {

const s::string BASE = s::string(RLBG_SOURCE_DIR) + "/data/card_janggi_refs/best_r28_step420000";

// MLX multiplies float32 matrices in TF32 (10 bit mantissa) by default on
// GPUs that have it, which moves the logits by about 0.03; the comparison
// needs real float32. Read at MLX's first use, so set before main
const int FULL_FLOAT32 = setenv("MLX_ENABLE_TF32", "0", 1);

float max_diff(const mx::array& a, const mx::array& b){
  EXPECT_EQ(a.shape(), b.shape());
  return mx::max(mx::abs(mx::astype(a, mx::float32) - mx::astype(b, mx::float32))).item<float>();
}

struct ConvertedModel : testing::Test {
  void SetUp() override {
    if (not s::filesystem::exists(BASE + ".safetensors")) GTEST_SKIP() << "no " << BASE << ".safetensors";
    ref = mx::load_safetensors(BASE + ".reference.safetensors").first;
  }
  const mx::array& at(const char* name) const { return ref.at(name); }

  s::unordered_map<s::string, mx::array> ref;
};

} // namespace

TEST_F(ConvertedModel, MatchesLibTorch){
  auto m = r::load_model(BASE + ".safetensors");
  mx::array latent = m->represent(mx::astype(at("features"), mx::float32));
  r::Prediction root = m->predict(latent);
  r::DynamicsOutput dyn = m->dynamics(latent, at("actions"));
  r::Prediction next = m->predict(dyn.latent);
  struct { const char* name; const mx::array& out; } checks[] = {
    {"policy_logits", root.policy_logits}, {"value_logits", root.value_logits}, {"reward_logits", dyn.reward_logits},
    {"next_policy_logits", next.policy_logits}, {"next_value_logits", next.value_logits}};
  for (const auto& c : checks){
    float d = max_diff(c.out, at(c.name));
    RecordProperty(c.name, s::to_string(d));
    EXPECT_LT(d, 1e-4f) << c.name;
  }
}

// what the search sees at the precision the play app uses on a GPU
TEST_F(ConvertedModel, HalfPrecisionInferenceMatches){
  r::CardJanggiEncoder<> enc;
  r::ModelInference inf(r::load_model(BASE + ".safetensors"), enc.observation_size(), mx::float16);
  mx::array features = mx::contiguous(at("features")), policy = mx::contiguous(at("policy_logits"));
  mx::array value = mx::contiguous(r::outcome_scalar(at("value_logits")));
  mx::eval({features, policy, value});
  const int n = features.shape(0);
  r::InferenceRequests req;
  req.observation_size = inf.observation_size();
  req.latent_size = inf.latent_size();
  for (int i = 0; i < n; ++i) req.add_initial(features.data<uint8_t>() + (size_t)i * req.observation_size);
  r::InferenceResults res;
  inf.infer(req, res);
  for (int i = 0; i < n; ++i){
    EXPECT_NEAR(res.values[i], value.data<float>()[i], 0.03f) << i;
    for (int a = 0; a < enc.num_actions(); ++a)
      EXPECT_NEAR(res.logits(i)[a], policy.data<float>()[i * enc.num_actions() + a], 0.15f) << i << " " << a;
  }
}

TEST(LoadModel, RejectsFilesWithoutAConfiguration){
  s::string file = (s::filesystem::temp_directory_path() / "rlbg_no_config.safetensors").string();
  mx::save_safetensors(file, {{"x", mx::zeros({1})}});
  EXPECT_THROW(r::load_model_config(file), s::invalid_argument);
  s::filesystem::remove(file);
}
