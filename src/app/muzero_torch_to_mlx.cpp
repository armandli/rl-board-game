// converts a LibTorch MuZero model (.pt) to the MLX model of the same
// architecture (src/model/transformer_muzero.h), as a .safetensors file with
// the configuration in its metadata:
//
//   muzero_torch_to_mlx --input net.pt --output net.safetensors
//
// The two models compute the same function; only the parameters are laid out
// differently:
//   class_embedding, feature_proj  one input_proj over all features: the token
//                                  class is one-hot, so its embedding is a
//                                  matrix product too
//   attn.qkv                       attention.query_proj, key_proj, value_proj
//   norm1, norm2                   attention_norm, mlp_norm
//
// --reference also writes positions of random Card Janggi games with this
// model's outputs, for the MLX side to check itself against (model_test).
//
// The safetensors format is a JSON header and raw little endian data, written
// here directly: linking MLX next to LibTorch would load two CUDA runtimes.
#include <bit>
#include <cstdint>
#include <format>
#include <fstream>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>
#include <torch/torch.h>

#include <encoder/card_janggi_encoder.h>
#include <libtorch/transformer_muzero.h>

namespace s = std;
namespace r = rlbg;
namespace lt = rlbg::libtorch;
namespace t = torch;

namespace {

static_assert(s::endian::native == s::endian::little);

using Tensors = s::map<s::string, t::Tensor>;

const char* dtype_name(t::Dtype d){
  switch (d){
  case t::kFloat: return "F32";
  case t::kInt:   return "I32";
  case t::kByte:  return "U8";
  default: throw s::invalid_argument("unsupported dtype");
  }
}

void save_safetensors(const s::string& path, Tensors tensors, const s::map<s::string, s::string>& metadata){
  s::string header = "{\"__metadata__\":{";
  const char* sep = "";
  for (const auto& [k, v] : metadata){
    header += s::format("{}\"{}\":\"{}\"", sep, k, v);
    sep = ",";
  }
  header += "}";
  size_t offset = 0;
  for (auto& [name, x] : tensors){
    x = x.detach().to(t::kCPU).contiguous();
    s::string shape;
    for (int64_t d : x.sizes()) shape += s::format("{}{}", shape.empty() ? "" : ",", d);
    header += s::format(",\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", name,
                        dtype_name(x.scalar_type()), shape, offset, offset + x.nbytes());
    offset += x.nbytes();
  }
  header += "}";
  header.resize((header.size() + 7) / 8 * 8, ' ');  // aligns the data
  s::ofstream out(path, s::ios::binary);
  uint64_t size = header.size();
  out.write(reinterpret_cast<const char*>(&size), sizeof size);
  out.write(header.data(), (s::streamsize)header.size());
  for (const auto& [name, x] : tensors) out.write(static_cast<const char*>(x.data_ptr()), (s::streamsize)x.nbytes());
  out.close();
  if (not out) throw s::runtime_error("cannot write " + path);
}

void replace(s::string& text, const s::string& from, const s::string& to){
  if (size_t i = text.find(from); i != s::string::npos) text.replace(i, from.size(), to);
}

// the parameters under their MLX names
Tensors convert(lt::TransformerMuZero& model){
  Tensors in, out;
  for (const auto& item : model->named_parameters(true)) in.emplace(item.key(), item.value().detach().to(t::kFloat));

  // Linear weights are (out, in) in both
  out.emplace("input_proj.weight", t::cat({in.at("class_embedding.weight").t(), in.at("feature_proj.weight")}, 1));
  out.emplace("input_proj.bias", in.at("feature_proj.bias"));
  for (const char* k : {"class_embedding.weight", "feature_proj.weight", "feature_proj.bias"}) in.erase(k);

  for (const auto& [key, x] : in){
    s::string name = key;
    if (size_t i = name.find(".attn.qkv.weight"); i != s::string::npos){
      s::vector<t::Tensor> parts = x.chunk(3, 0);
      const char* names[3] = {"query_proj", "key_proj", "value_proj"};
      for (int k = 0; k < 3; ++k) out.emplace(s::format("{}.attention.{}.weight", name.substr(0, i), names[k]), parts[k]);
      continue;
    }
    replace(name, ".attn.out.", ".attention.out_proj.");
    replace(name, ".norm1.", ".attention_norm.");
    replace(name, ".norm2.", ".mlp_norm.");
    // Sequential keeps its children under "layers"; the indices agree
    for (const char* q : {"value_head", "projector", "predictor"})
      if (name.starts_with(s::string(q) + ".")) name.insert(s::string(q).size(), ".layers");
    out.emplace(name, x);
  }
  return out;
}

s::map<s::string, s::string> metadata(lt::TransformerMuZero& model){
  const lt::TransformerMuZeroConfig& c = model->config;
  s::map<s::string, s::string> m;
  for (const auto& [k, v] : s::initializer_list<s::pair<const char*, int64_t>>{
         {"num_tokens", c.num_tokens}, {"num_features", c.num_features}, {"num_actions", c.num_actions},
         {"num_token_classes", c.num_token_classes}, {"dims", c.dims}, {"num_heads", c.num_heads},
         {"repr_layers", c.repr_layers}, {"dyn_layers", c.dyn_layers}, {"pred_layers", c.pred_layers},
         {"proj_dims", c.proj_dims}})
    m[k] = s::to_string(v);
  m["norm_eps"] = s::format("{}", model->reward_norm->eps);
  m["model"] = "TransformerMuZero";
  return m;
}

// positions of random games and what the model makes of them, in float32
Tensors reference(lt::TransformerMuZero& model, int positions, uint64_t seed){
  using Game = r::CardJanggiMuZero;
  r::CardJanggiEncoder<> enc;
  const lt::TransformerMuZeroConfig& c = model->config;
  if (c.num_tokens != enc.num_tokens() or c.num_features != enc.num_features() or c.num_actions != enc.num_actions())
    throw s::invalid_argument("--reference is for Card Janggi models");
  s::mt19937_64 rng(seed);
  t::Tensor features = t::zeros({positions, c.num_tokens, c.num_features}, t::kByte);
  t::Tensor actions = t::zeros({positions}, t::kInt);
  Game g;
  r::ActionList<Game::NUM_ACTIONS> legal;
  for (int i = 0; i < positions; ++i){
    if (g.is_terminal()) g = Game();
    enc.encode(g, features[i].data_ptr<uint8_t>());
    g.legal_actions(legal);
    int a = legal[(int)(rng() % (uint64_t)legal.size)];
    actions[i] = a;
    g.apply(a);
  }
  t::NoGradGuard no_grad;
  model->eval();
  t::Tensor latent = model->represent(features);
  lt::Prediction root = model->predict(latent);
  lt::DynamicsOutput dyn = model->dynamics(latent, actions.to(t::kLong));
  lt::Prediction next = model->predict(dyn.latent);
  return {{"features", features}, {"actions", actions},
          {"policy_logits", root.policy_logits}, {"value_logits", root.value_logits},
          {"reward_logits", dyn.reward_logits},
          {"next_policy_logits", next.policy_logits}, {"next_value_logits", next.value_logits}};
}

} // namespace

int main(int argc, char** argv){
  s::string input, output, reference_file;
  int positions = 64;
  uint64_t seed = 1;

  CLI::App app{"Convert a LibTorch MuZero model to an MLX .safetensors file"};
  app.add_option("--input", input, "LibTorch model file (.pt)")->required()->check(CLI::ExistingFile);
  app.add_option("--output", output, "MLX model file (.safetensors)")->required();
  app.add_option("--reference", reference_file, "Also write Card Janggi positions with this model's outputs (.safetensors)");
  app.add_option("--positions", positions, "Positions in --reference")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--seed", seed, "Seeds the random games of --reference")->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  try {
    for (const s::string& f : {output, reference_file})
      if (not f.empty() and not f.ends_with(".safetensors")) throw s::invalid_argument(f + " must end in .safetensors");
    lt::TransformerMuZero model = lt::load_model(input);
    if (model->config.attention_bias != 0) throw s::invalid_argument("the MLX model has no attention bias");
    save_safetensors(output, convert(model), metadata(model));
    s::cout << s::format("converted {} ({}, {} parameters) to {}\n", input, model->config.describe(), model->num_parameters(), output);
    if (not reference_file.empty()){
      save_safetensors(reference_file, reference(model, positions, seed), {});
      s::cout << s::format("wrote {} reference positions to {}\n", positions, reference_file);
    }
  } catch (const s::exception& e){
    s::cerr << "muzero_torch_to_mlx: " << e.what() << s::endl;
    return 1;
  }
  return 0;
}
