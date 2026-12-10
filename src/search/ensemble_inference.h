#ifndef RLBG_SEARCH_ENSEMBLE_INFERENCE_H
#define RLBG_SEARCH_ENSEMBLE_INFERENCE_H

#include <cmath>

#include <algorithm>
#include <memory>
#include <stdexcept>
#include <vector>

#include <search/inference.h>

namespace rlbg {

namespace s = std;

// several networks evaluating the same positions: the policy is the mean of
// their log-softmax policies, the value the mean of their values. Only
// initial inference (MCGSConfig::observe search) is supported, since the
// members' latents and dynamics do not mix; the latents returned are the
// first member's, which observe search does not unroll. The members must
// share observation size, latent size and actions.
struct EnsembleInference : Inference {
  explicit EnsembleInference(s::vector<s::shared_ptr<Inference>> members): mMembers(s::move(members)) {
    if (mMembers.empty()) throw s::invalid_argument("EnsembleInference: no members");
    for (const auto& m : mMembers)
      if (m->observation_size() != observation_size() or m->latent_size() != latent_size() or m->num_actions() != num_actions())
        throw s::invalid_argument("EnsembleInference: members differ in observation, latent or action size");
  }

  void infer(const InferenceRequests& requests, InferenceResults& results) override {
    if (requests.num_recurrent() > 0) throw s::logic_error("EnsembleInference: recurrent inference (use observe search)");
    mMembers[0]->infer(requests, results);
    int n = requests.size(), a = num_actions();
    to_log_softmax(results.policy_logits, n, a);
    InferenceResults scratch;
    for (size_t k = 1; k < mMembers.size(); ++k){
      mMembers[k]->infer(requests, scratch);
      to_log_softmax(scratch.policy_logits, n, a);
      for (size_t i = 0; i < results.policy_logits.size(); ++i) results.policy_logits[i] += scratch.policy_logits[i];
      for (int i = 0; i < n; ++i) results.values[i] += scratch.values[i];
    }
    const float inv = 1.f / (float)mMembers.size();
    for (float& x : results.policy_logits) x *= inv;
    for (float& v : results.values) v *= inv;
  }
  int observation_size() const override { return mMembers[0]->observation_size(); }
  int latent_size() const override { return mMembers[0]->latent_size(); }
  int num_actions() const override { return mMembers[0]->num_actions(); }

private:
  static void to_log_softmax(s::vector<float>& logits, int n, int a){
    for (int i = 0; i < n; ++i){
      float* x = logits.data() + (size_t)i * a;
      float mx = *s::max_element(x, x + a);
      double z = 0.;
      for (int j = 0; j < a; ++j) z += s::exp((double)(x[j] - mx));
      float lz = mx + (float)s::log(z);
      for (int j = 0; j < a; ++j) x[j] -= lz;
    }
  }

  s::vector<s::shared_ptr<Inference>> mMembers;
};

}  // namespace rlbg

#endif//RLBG_SEARCH_ENSEMBLE_INFERENCE_H
