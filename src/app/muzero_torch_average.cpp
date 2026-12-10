// averages the weights of LibTorch MuZero models of the same configuration
// (stochastic weight averaging of snapshots from one training run): every
// parameter and floating point buffer of the output is the mean of the
// inputs'. Averaging only makes sense for snapshots close together on one
// run, where the weights still sit in the same basin.
#include <format>
#include <iostream>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <torch/torch.h>

#include <libtorch/transformer_muzero.h>

namespace s = std;
namespace lt = rlbg::libtorch;
namespace t = torch;

int main(int argc, char** argv){
  s::vector<s::string> inputs;
  s::string output;

  CLI::App app{"Average the weights of LibTorch MuZero models of one configuration"};
  app.add_option("--input", inputs, "Model files to average")->required()->expected(2, -1)->check(CLI::ExistingFile);
  app.add_option("--output", output, "Averaged model file")->required();
  CLI11_PARSE(app, argc, argv);

  lt::TransformerMuZero avg = lt::load_model(inputs[0]);
  const s::string config = avg->config.describe();
  {
    t::NoGradGuard no_grad;
    auto ap = avg->named_parameters(true);
    auto ab = avg->named_buffers(true);
    for (size_t i = 1; i < inputs.size(); ++i){
      lt::TransformerMuZero m = lt::load_model(inputs[i]);
      if (m->config.describe() != config)
        throw s::invalid_argument(s::format("{}: {} differs from {}", inputs[i], m->config.describe(), config));
      for (const auto& item : m->named_parameters(true)) ap[item.key()].add_(item.value());
      for (const auto& item : m->named_buffers(true))
        if (item.value().is_floating_point()) ab[item.key()].add_(item.value());
    }
    const double n = (double)inputs.size();
    for (auto& item : ap) item.value().div_(n);
    for (auto& item : ab)
      if (item.value().is_floating_point()) item.value().div_(n);
  }
  s::cout << s::format("averaged {} models ({}) into {}\n", inputs.size(), config, output);
  lt::save_model(avg, output);
  return 0;
}
