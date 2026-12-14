#ifndef RLBG_SEARCH_ENSEMBLE_SEARCH_H
#define RLBG_SEARCH_ENSEMBLE_SEARCH_H

#include <algorithm>
#include <functional>
#include <map>
#include <memory>
#include <utility>
#include <vector>

#include <search/search.h>

namespace rlbg {

namespace s = std;

// runs several searches of the same position one after another, splitting
// the simulation budget between them, and combines their results: the mean
// of their policy targets and root values, and the action most of them chose
// (ties go to the higher mean policy). For games with hidden information
// whose searches each redraw the hidden part at their root (see
// MCGS::start), this is determinized search over several samples instead of
// one, so a single unlucky guess of the opponent's cards does not decide the
// move.
template <typename Game>
struct EnsembleSearch : Search<Game> {
  explicit EnsembleSearch(s::vector<s::unique_ptr<Search<Game>>> searches): mSearches(s::move(searches)) {}

  void start(const Game& root, int num_simulations, bool add_noise) override {
    int k = (int)mSearches.size();
    for (int i = 0; i < k; ++i){
      // the first searches take what does not divide evenly
      int sims = num_simulations / k + (i < num_simulations % k ? 1 : 0);
      if (mRootMap) mSearches[i]->start(mRootMap(root), s::max(1, sims), add_noise);
      else          mSearches[i]->start(root, s::max(1, sims), add_noise);
    }
    mCurrent = 0;
  }

  bool step(InferenceRequests& requests) override {
    while (mCurrent < (int)mSearches.size()){
      if (mSearches[mCurrent]->step(requests)) return true;
      ++mCurrent;
    }
    return false;
  }

  void receive(const InferenceResults& results) override {
    mSearches[mCurrent]->receive(results);
  }

  bool finished() const override { return mCurrent >= (int)mSearches.size(); }

  SearchResult result(float temperature) override {
    SearchResult out;
    s::map<int, int> votes;
    int k = (int)mSearches.size();
    for (int i = 0; i < k; ++i){
      SearchResult r = mSearches[i]->result(temperature);
      if (out.policy.empty()) out.policy.assign(r.policy.size(), 0.f);
      for (size_t a = 0; a < r.policy.size(); ++a) out.policy[a] += r.policy[a] / k;
      out.root_value += r.root_value / k;
      out.simulations += r.simulations;
      votes[r.action] += 1;
    }
    int best = -1, best_votes = 0;
    for (auto [a, n] : votes)
      if (n > best_votes or (n == best_votes and out.policy[a] > out.policy[best])){
        best = a;
        best_votes = n;
      }
    out.action = best;
    return out;
  }

  const s::vector<s::unique_ptr<Search<Game>>>& searches() const { return mSearches; }

  // when set, each search starts from its own map of the root (called once
  // per search): a caller with a better belief than uniform draws each
  // search's hidden part itself (see CardJanggiBookSearch)
  s::function<Game(const Game&)> mRootMap;

protected:
  s::vector<s::unique_ptr<Search<Game>>> mSearches;
  int                                    mCurrent = 0;
};

}  // namespace rlbg

#endif//RLBG_SEARCH_ENSEMBLE_SEARCH_H
