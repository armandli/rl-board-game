// compares network structures without self-play: trains a Card Janggi model
// on the targets of recorded games and reports its losses on games held out
// from training. From scratch, or from a model file with --init.
//
//   card_janggi_net_lab --experience data/run/experience --attention-bias 2 --steps 5000
//
// Every --val-every-th game is held out, so a comparison of two structures
// on the same experience and step count uses the same games.
#include <cstdint>

#include <chrono>
#include <format>
#include <future>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <torch/torch.h>

#include <encoder/card_janggi_encoder.h>
#include <experience/binary_experience_store.h>
#include <experience/fifo_replay_buffer.h>
#include <libtorch/learner.h>
#include <training/batch.h>

namespace s = std;
namespace r = rlbg;
namespace lt = rlbg::libtorch;
namespace t = torch;

using Game = r::CardJanggiMuZero;

namespace {

// held out positions on the device
struct Validation {
  t::Tensor observations, policies, policy_mask, values;
};

struct ValidationLoss {
  double policy = 0.;   // cross entropy minus the target's entropy, over full searches
  double value = 0.;    // cross entropy to the value target
  double value_mse = 0.;
};

Validation to_device(const r::TrainingBatch& b, t::Device device){
  auto f = [&](const s::vector<float>& v, t::IntArrayRef shape){
    return t::from_blob(const_cast<float*>(v.data()), shape, t::kFloat).clone().to(device);
  };
  Validation v;
  v.observations = t::from_blob(const_cast<uint8_t*>(b.observations.data()), {b.B, b.T, b.F}, t::kUInt8).clone().to(device);
  v.policies = f(b.policies, {b.B, b.A});
  v.policy_mask = f(b.policy_mask, {b.B});
  v.values = f(b.values, {b.B, 3});
  return v;
}

ValidationLoss validate(lt::Learner& learner, const s::vector<Validation>& batches){
  t::NoGradGuard no_grad;
  lt::DeviceStream::Scope scope(learner.stream());
  lt::TransformerMuZero& model = learner.published();
  t::Tensor sums = t::zeros({3}, t::TensorOptions(t::kDouble).device(batches[0].values.device()));
  t::Tensor counts = t::zeros_like(sums);
  for (const Validation& v : batches){
    lt::Prediction p = model->predict(model->represent(v.observations));
    t::Tensor logp = t::log_softmax(p.policy_logits.to(t::kFloat), -1);
    t::Tensor kl = (v.policies * (v.policies.clamp_min(1e-9).log() - logp)).sum(-1) * v.policy_mask;
    t::Tensor ce = -(v.values * t::log_softmax(p.value_logits.to(t::kFloat), -1)).sum(-1);
    t::Tensor diff = lt::outcome_scalar(p.value_logits) - (v.values.select(-1, 2) - v.values.select(-1, 0));
    sums += t::stack({kl.sum(), ce.sum(), (diff * diff).sum()}).to(t::kDouble);
    counts += t::stack({v.policy_mask.sum(), t::full_like(kl.sum(), (double)v.values.size(0)),
                        t::full_like(kl.sum(), (double)v.values.size(0))}).to(t::kDouble);
  }
  t::Tensor out = (sums / counts).to(t::kCPU);
  return {out[0].item<double>(), out[1].item<double>(), out[2].item<double>()};
}

} // namespace

int main(int argc, char** argv){
  s::string experience, init, save;
  size_t positions = 800000;
  int val_every = 20, val_batches = 40, batch_size = 1024, steps = 5000, report = 1000;
  uint64_t seed = 1;
  float lambda = 0.7f;
  lt::TransformerMuZeroConfig model;
  model.repr_layers = 4;
  model.dyn_layers = 3;
  model.pred_layers = 1;
  lt::LearnerConfig learn;
  learn.learning_rate = 1e-3;
  learn.muon_learning_rate = 0.02;
  learn.warmup_steps = 500;
  learn.consistency_weight = 0.;

  CLI::App app{"Supervised comparison of Card Janggi networks on recorded games"};
  app.add_option("--experience", experience, "Experience directory")->required()->check(CLI::ExistingDirectory);
  app.add_option("--positions", positions, "Newest positions to load")->capture_default_str();
  app.add_option("--val-every", val_every, "Hold out every n-th game")->check(CLI::Range(2, 1000000))->capture_default_str();
  app.add_option("--val-batches", val_batches, "Held out batches")->capture_default_str();
  app.add_option("--init", init, "Start from this model file (its structure is used)")->check(CLI::ExistingFile);
  app.add_option("--save", save, "Write the trained model here");
  app.add_option("--dims", model.dims)->capture_default_str();
  app.add_option("--heads", model.num_heads)->capture_default_str();
  app.add_option("--repr-layers", model.repr_layers)->capture_default_str();
  app.add_option("--dyn-layers", model.dyn_layers)->capture_default_str();
  app.add_option("--pred-layers", model.pred_layers)->capture_default_str();
  app.add_option("--attention-bias", model.attention_bias)->capture_default_str();
  app.add_option("--batch-size", batch_size)->capture_default_str();
  app.add_option("--steps", steps)->capture_default_str();
  app.add_option("--report", report, "Steps between validations")->capture_default_str();
  app.add_option("--lr", learn.learning_rate)->capture_default_str();
  app.add_option("--muon-lr", learn.muon_learning_rate)->capture_default_str();
  app.add_option("--warmup-steps", learn.warmup_steps)->capture_default_str();
  app.add_option("--policy-weight", learn.policy_weight)->capture_default_str();
  app.add_option("--value-lambda", lambda, "TD(lambda) value targets")->capture_default_str();
  app.add_option("--seed", seed)->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  t::Device device = t::cuda::is_available() ? t::Device(t::kCUDA, 0) : t::Device(t::kCPU);
  t::manual_seed(seed);
  r::CardJanggiEncoder<> encoder;
  model.num_tokens = encoder.num_tokens();
  model.num_features = encoder.num_features();
  model.num_actions = encoder.num_actions();
  model.num_token_classes = encoder.num_token_classes();
  if (not init.empty()) model = lt::load_model_config(init);
  learn.total_steps = steps;

  r::FifoReplayBuffer train(SIZE_MAX), held(SIZE_MAX);
  {
    auto games = r::BinaryExperienceStore(experience).load_recent(positions);
    for (size_t i = 0; i < games.size(); ++i) (i % val_every == 0 ? held : train).add(s::move(games[i]));
  }
  s::cout << s::format("{} training and {} held out positions", train.num_positions(), held.num_positions()) << s::endl;
  if (train.num_positions() == 0 or held.num_positions() == 0) return 1;

  r::ValueTargetConfig value;
  value.lambda = lambda;
  r::BatchBuilder<Game> builder(&encoder, batch_size, 0, true, value);
  s::vector<Validation> validation;
  {
    s::mt19937_64 rng(12345);  // the same positions for every structure and seed
    r::TrainingBatch b;
    for (int i = 0; i < val_batches; ++i){
      builder.build(held, rng, b);
      validation.push_back(to_device(b, device));
    }
  }

  lt::Learner learner(model, learn, device);
  if (not init.empty()){
    lt::TransformerMuZero m = lt::load_model(init, device);
    lt::copy_weights(learner.model(), m);
  }
  s::cout << s::format("{}, {} parameters", model.describe(), learner.model()->num_parameters()) << s::endl;
  auto print = [&](double seconds){
    ValidationLoss v = validate(learner, validation);
    s::cout << s::format("step {:>6} policy kl {:.4f} value ce {:.4f} value mse {:.4f} | {:.0f}s", learner.step(), v.policy, v.value,
                         v.value_mse, seconds) << s::endl;
  };
  s::mt19937_64 rng(seed);
  r::TrainingBatch batches[2];
  auto begin = s::chrono::steady_clock::now();
  print(0.);
  auto next = s::async(s::launch::async, [&]{ builder.build(train, rng, batches[0]); });
  for (int i = 0; i < steps; ++i){
    next.get();
    next = s::async(s::launch::async, [&, i]{ builder.build(train, rng, batches[(i + 1) % 2]); });
    learner.train_step(batches[i % 2]);
    if ((i + 1) % report == 0 or i + 1 == steps)
      print(s::chrono::duration<double>(s::chrono::steady_clock::now() - begin).count());
  }
  next.get();
  if (not save.empty()) learner.save_weights(save);
  return 0;
}
