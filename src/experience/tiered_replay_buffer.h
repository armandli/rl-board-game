#ifndef RLBG_EXPERIENCE_TIERED_REPLAY_BUFFER_H
#define RLBG_EXPERIENCE_TIERED_REPLAY_BUFFER_H

#include <cstdint>

#include <algorithm>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <vector>

#include <experience/replay_buffer.h>
#include <experience/trajectory.h>

namespace rlbg {

namespace s = std;

// a sliding window over the most recent `capacity` positions plus an
// archive: a game leaving the window is kept with probability keep_prob in a
// second window of `archive_capacity` positions, so the archive reaches back
// about 1 / keep_prob times as far as its size. Sampling is uniform over the
// positions of both. In self-play games of a single model the window alone
// narrows to that model's play; the archive keeps games of earlier versions
// in the training data.
struct TieredReplayBuffer : ReplayBuffer {
  TieredReplayBuffer(size_t capacity, size_t archive_capacity, double keep_prob, uint64_t seed)
  : mCapacity(capacity), mArchiveCapacity(archive_capacity), mKeepProb(keep_prob), mRng(seed) {}

  void add(s::shared_ptr<Trajectory> trajectory) override {
    s::unique_lock lock(mMutex);
    trajectory->id = mTotalGames;
    mTotalPositions += trajectory->length;
    ++mTotalGames;
    push(mRecent, s::move(trajectory));
    s::uniform_real_distribution<double> u(0., 1.);
    while (mRecent.entries.size() > 1 and mRecent.positions - mRecent.entries.front().trajectory->length >= mCapacity){
      s::shared_ptr<Trajectory> old = s::move(mRecent.entries.front().trajectory);
      mRecent.positions -= old->length;
      mRecent.entries.pop_front();
      if (mArchiveCapacity > 0 and u(mRng) < mKeepProb){
        push(mArchive, s::move(old));
        while (mArchive.entries.size() > 1 and mArchive.positions - mArchive.entries.front().trajectory->length >= mArchiveCapacity){
          mArchive.positions -= mArchive.entries.front().trajectory->length;
          mArchive.entries.pop_front();
        }
      }
    }
  }

  void sample_positions(int n, s::mt19937_64& rng, s::vector<PositionRef>& out) const override {
    s::shared_lock lock(mMutex);
    out.clear();
    size_t total = mRecent.positions + mArchive.positions;
    if (total == 0) return;
    s::uniform_int_distribution<uint64_t> dist(0, total - 1);
    for (int i = 0; i < n; ++i){
      uint64_t g = dist(rng);
      const Tier& tier = g < mArchive.positions ? mArchive : mRecent;
      if (g >= mArchive.positions) g -= mArchive.positions;
      out.push_back(locate(tier, g));
    }
  }

  s::shared_ptr<Trajectory> sample_trajectory(s::mt19937_64& rng) const override {
    s::shared_lock lock(mMutex);
    size_t games = mRecent.entries.size() + mArchive.entries.size();
    if (games == 0) return nullptr;
    s::uniform_int_distribution<size_t> dist(0, games - 1);
    size_t i = dist(rng);
    return i < mArchive.entries.size() ? mArchive.entries[i].trajectory : mRecent.entries[i - mArchive.entries.size()].trajectory;
  }

  size_t num_positions() const override {
    s::shared_lock lock(mMutex);
    return mRecent.positions + mArchive.positions;
  }
  size_t num_games() const override {
    s::shared_lock lock(mMutex);
    return mRecent.entries.size() + mArchive.entries.size();
  }
  uint64_t total_positions() const override {
    s::shared_lock lock(mMutex);
    return mTotalPositions;
  }
  uint64_t total_games() const override {
    s::shared_lock lock(mMutex);
    return mTotalGames;
  }
  size_t archive_positions() const {
    s::shared_lock lock(mMutex);
    return mArchive.positions;
  }

protected:
  struct Entry {
    uint64_t                  start;   // offset of the first position in the tier's numbering
    s::shared_ptr<Trajectory> trajectory;
  };
  struct Tier {
    s::deque<Entry> entries;
    size_t          positions = 0;
    uint64_t        next = 0;          // numbering keeps growing; entries[0].start is the base
  };

  static void push(Tier& tier, s::shared_ptr<Trajectory> t){
    tier.entries.push_back(Entry{tier.next, s::move(t)});
    tier.next += tier.entries.back().trajectory->length;
    tier.positions += tier.entries.back().trajectory->length;
  }

  // the k-th position held by the tier, counted from its oldest
  static PositionRef locate(const Tier& tier, uint64_t k){
    uint64_t g = tier.entries.front().start + k;
    auto it = s::upper_bound(tier.entries.begin(), tier.entries.end(), g,
      [](uint64_t v, const Entry& e){ return v < e.start; });
    --it;
    return PositionRef{it->trajectory, (int)(g - it->start)};
  }

  size_t                  mCapacity, mArchiveCapacity;
  double                  mKeepProb;
  s::mt19937_64           mRng;
  mutable s::shared_mutex mMutex;
  Tier                    mRecent, mArchive;
  uint64_t                mTotalPositions = 0;
  uint64_t                mTotalGames = 0;
};

}  // namespace rlbg

#endif//RLBG_EXPERIENCE_TIERED_REPLAY_BUFFER_H
