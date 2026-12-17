// deepens a LibTorch MuZero model without changing what it computes: the
// new transformer blocks are appended to each stack with their output
// projections (attention out, SwiGLU w2) zeroed, so every new block starts as
// the identity on its residual stream. Copies every other parameter, then
// checks that the grown model gives the same outputs as the original on
// random inputs. The result trains on as a bigger model from the original's
// strength (put it in a data dir as checkpoint/model.pt with learner.txt).
#include <cstdint>
#include <format>
#include <iostream>
#include <string>

#include <CLI/CLI.hpp>
#include <torch/torch.h>

#include <libtorch/transformer_muzero.h>

namespace s = std;
namespace lt = rlbg::libtorch;
namespace t = torch;

namespace {

// largest absolute difference of the two models' outputs on random inputs
double max_output_difference(lt::TransformerMuZero& a, lt::TransformerMuZero& b){
  t::NoGradGuard no_grad;
  a->eval();
  b->eval();
  const lt::TransformerMuZeroConfig& c = a->config;
  int64_t batch = 32;
  // a random token class per square, one-hot, then random binary features
  t::Tensor cls = t::randint(c.num_token_classes, {batch, c.num_tokens}, t::kLong);
  t::Tensor onehot = t::one_hot(cls, c.num_token_classes);
  t::Tensor rest = t::randint(2, {batch, c.num_tokens, c.num_features - c.num_token_classes}, t::kLong);
  t::Tensor features = t::cat({onehot, rest}, -1).to(t::kUInt8);
  t::Tensor actions = t::randint(c.num_actions, {batch}, t::kLong);

  double diff = 0.;
  auto track = [&](const t::Tensor& x, const t::Tensor& y){ diff = s::max(diff, (x - y).abs().max().item<double>()); };
  t::Tensor la = a->represent(features), lb = b->represent(features);
  track(la, lb);
  lt::DynamicsOutput da = a->dynamics(la, actions), db = b->dynamics(lb, actions);
  track(da.latent, db.latent);
  track(da.reward_logits, db.reward_logits);
  lt::Prediction pa = a->predict(da.latent), pb = b->predict(db.latent);
  track(pa.policy_logits, pb.policy_logits);
  track(pa.value_logits, pb.value_logits);
  track(pa.ownership_logits, pb.ownership_logits);
  return diff;
}

} // namespace

int main(int argc, char** argv){
  s::string input, output;
  int64_t repr_layers = 0, dyn_layers = 0, pred_layers = 0, attention_bias = -1;

  CLI::App app{"Deepen a LibTorch MuZero model with identity initialized blocks"};
  app.add_option("input", input, "Model file to grow")->required()->check(CLI::ExistingFile);
  app.add_option("output", output, "Grown model file")->required();
  app.add_option("--repr-layers", repr_layers, "Representation blocks, 0 to keep")->capture_default_str();
  app.add_option("--dyn-layers", dyn_layers, "Dynamics blocks, 0 to keep")->capture_default_str();
  app.add_option("--pred-layers", pred_layers, "Prediction blocks, 0 to keep")->capture_default_str();
  app.add_option("--attention-bias", attention_bias, "Attention bias to add (0 to 2, starts at zero), -1 to keep")->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  lt::TransformerMuZero src = lt::load_model(input);
  lt::TransformerMuZeroConfig cfg = src->config;
  auto grow = [](int64_t& layers, int64_t want, const char* name){
    if (want == 0) return;
    if (want < layers) throw s::invalid_argument(s::format("--{}-layers cannot shrink {} to {}", name, layers, want));
    layers = want;
  };
  grow(cfg.repr_layers, repr_layers, "repr");
  grow(cfg.dyn_layers, dyn_layers, "dyn");
  grow(cfg.pred_layers, pred_layers, "pred");
  if (attention_bias >= 0){
    if (attention_bias < cfg.attention_bias) throw s::invalid_argument("--attention-bias cannot remove a bias");
    cfg.attention_bias = attention_bias;
  }

  lt::TransformerMuZero dst(cfg);
  {
    t::NoGradGuard no_grad;
    auto dp = dst->named_parameters(true);
    for (const auto& item : src->named_parameters(true)) dp[item.key()].copy_(item.value());
    auto db = dst->named_buffers(true);
    for (const auto& item : src->named_buffers(true)) db[item.key()].copy_(item.value());
    auto zero_new_blocks = [&](const char* stack, int64_t from, int64_t to){
      for (int64_t i = from; i < to; ++i){
        dp[s::format("{}.{}.attn.out.weight", stack, i)].zero_();
        dp[s::format("{}.{}.mlp.w2.weight", stack, i)].zero_();
      }
    };
    zero_new_blocks("repr_blocks", src->config.repr_layers, cfg.repr_layers);
    zero_new_blocks("dyn_blocks", src->config.dyn_layers, cfg.dyn_layers);
    zero_new_blocks("pred_blocks", src->config.pred_layers, cfg.pred_layers);
  }

  double diff = max_output_difference(src, dst);
  s::cout << s::format("{}: {}, {} parameters\n", input, src->config.describe(), src->num_parameters());
  s::cout << s::format("{}: {}, {} parameters\n", output, cfg.describe(), dst->num_parameters());
  s::cout << s::format("largest output difference on random inputs: {:.3g}\n", diff);
  if (diff > 1e-4){
    s::cerr << "grown model does not match the original" << s::endl;
    return 1;
  }
  lt::save_model(dst, output);
  return 0;
}
