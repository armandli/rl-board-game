#ifndef RLBG_TRAINING_BASIC_TRAINING_LOOP_H
#define RLBG_TRAINING_BASIC_TRAINING_LOOP_H

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <muzero_game.h>

#include <encoder/encoder.h>
#include <evaluation/basic_snapshot_evaluator.h>
#include <experience/binary_experience_store.h>
#include <experience/fifo_replay_buffer.h>
#include <experience/tiered_replay_buffer.h>
#include <search/mcgs.h>
#include <selfplay/actor.h>
#include <selfplay/batching_inference_server.h>
#include <training/batch.h>
#include <training/learner_stats.h>
#include <training/sample_ratio.h>
#include <training/training_backend.h>

namespace rlbg {

namespace s = std;
namespace sf = std::filesystem;

// options of the training loop common to every ML framework; a backend adds
// its learner's options
struct BasicTrainingLoopConfig {
  s::string data_dir = "data";
  bool      resume = true;
  int64_t   max_steps = 300000;
  double    max_minutes = 0.;         // wall clock limit of this run, 0 for none
  uint64_t  seed = 0;                 // 0 picks a random seed

  // learner
  int       batch_size = 256;
  int       unroll_steps = 5;
  bool      augment = true;           // random symmetry per sample
  size_t    replay_capacity = 1000000; // positions
  // archive of older games (TieredReplayBuffer): a game leaving the window
  // is kept with probability archive_keep_prob in an archive of this many
  // positions; 0 for a plain sliding window
  size_t    replay_archive = 0;
  double    archive_keep_prob = 0.25;
  size_t    min_replay_positions = 50000;
  // training samples drawn per self-play position: the learner waits when
  // it gets ahead and self-play waits when it gets more than
  // selfplay_lead positions ahead, which keeps the ratio of training to
  // self-play fixed whatever the machine's balance of CPU and GPU
  double    sample_reuse = 2.;
  size_t    selfplay_lead = 20000;
  int       publish_interval = 100;   // steps between weight pushes to self-play
  int       snapshot_interval = 2500; // steps between evaluated snapshots
  int       checkpoint_interval = 1000;

  // self-play; 0 picks from the hardware
  int       num_actors = 0;
  int       reanalyze_actors = -1;    // -1: one in eight actors
  // league: this many self-play threads play every game against a frozen
  // past model (thread i against league_models[i % size]) instead of the
  // current network; those opponent moves carry no policy target
  int       league_actors = 0;
  s::vector<s::string> league_models;
  s::string inference_dtype = "float16";

  bool      evaluate = true;
  int       log_interval_s = 30;

  SelfPlayConfig        selfplay;
  // EfficientZero off-policy value correction; a game ages out of the full
  // horizon over about horizon * horizon_decay_steps learner steps, roughly
  // the time the replay window covers at the default reuse
  ValueTargetConfig     value{.horizon = 30, .min_horizon = 3, .horizon_decay_steps = 250, .max_value_age = 1000};
  MCGSConfig            search;
  InferenceServerConfig server;
  EvaluatorConfig       evaluator;
};

// MuZero training with every component on its own threads:
//   actors (CPU): self-play games, many per thread, searches batched
//   reanalyze actors (CPU): refresh policy targets of replayed games
//   inference server (GPU): one network call for all actors' requests
//   learner (GPU): samples the replay buffer and trains, pushing weights to
//     the inference server and saving snapshots and checkpoints
//   evaluator (GPU + CPU): rates each snapshot against older snapshots and
//     fixed baselines
// The ML framework is behind a TrainingBackend. Everything persists under
// data_dir: experience/ (every game), checkpoint/ (model, optimizer,
// counters), snapshots/, eval/, train_log.csv and final_model (the weights
// at the end of the last run). With resume set a run continues from the
// checkpoint and the most recent experience.
template <MuZeroGame Game>
struct BasicTrainingLoop {
  using EvaluatorSetup = s::function<void(BasicSnapshotEvaluator<Game>&)>;

  BasicTrainingLoop(const BasicTrainingLoopConfig& config, const Encoder<Game>* encoder,
                    s::shared_ptr<TrainingBackend> backend)
  : mConfig(config), mEncoder(encoder), mBackend(s::move(backend))
  {}

  // called on the evaluator before it starts, e.g. to add baselines
  void set_evaluator_setup(EvaluatorSetup setup){ mEvaluatorSetup = s::move(setup); }

  // wraps every self-play and reanalyze search (not the evaluator's), e.g.
  // to play some positions from a book
  using SearchWrapper = s::function<s::unique_ptr<Search<Game>>(s::unique_ptr<Search<Game>>, uint64_t seed)>;
  void set_search_wrapper(SearchWrapper wrapper){ mSearchWrapper = s::move(wrapper); }
  // sees every game: those loaded from experience at the start (loaded
  // true), then each finished self-play game, from the actor threads
  using GameObserver = s::function<void(const Trajectory&, bool loaded)>;
  void set_game_observer(GameObserver observer){ mGameObserver = s::move(observer); }

  void run(const s::atomic<bool>& interrupt){
    const BasicTrainingLoopConfig& c = mConfig;
    TrainingBackend& backend = *mBackend;
    sf::path data(c.data_dir);
    sf::path ckpt = data / "checkpoint";
    sf::path snapshots = data / "snapshots";
    sf::create_directories(ckpt);
    sf::create_directories(snapshots);
    uint64_t seed = c.seed ? c.seed : s::random_device()();
    backend.seed(seed);
    s::mt19937_64 rng(seed);
    s::string ext = backend.weights_extension();
    auto t0 = s::chrono::steady_clock::now();

    // learner and its state
    s::unique_ptr<TrainingLearner> learner = backend.make_learner();
    uint64_t previous_positions = 0;
    if (c.resume and learner->load_checkpoint(ckpt.string())){
      s::ifstream(ckpt / "loop.txt") >> previous_positions;
      s::cout << "[train] resumed from step " << learner->step() << s::endl;
    }
    s::cout << "[train] " << learner->describe() << s::endl;

    TieredReplayBuffer replay(c.replay_capacity, c.replay_archive, c.archive_keep_prob, seed ^ 0x9e3779b97f4a7c15ULL);
    BinaryExperienceStore store((data / "experience").string());
    ObservingStore observed(&store, mGameObserver ? &mGameObserver : nullptr);
    if (c.resume){
      auto trajectories = store.load_recent(c.replay_capacity + (c.replay_archive > 0 ? (size_t)((double)c.replay_archive / c.archive_keep_prob) : 0));
      if (mGameObserver)
        for (const auto& t : trajectories) mGameObserver(*t, true);
      for (auto& t : trajectories) replay.add(t);
      if (not trajectories.empty())
        s::cout << "[train] loaded " << replay.num_games() << " games, " << replay.num_positions()
                << " positions of experience" << s::endl;
    }
    uint64_t loaded_positions = replay.total_positions();
    // positions of finished games, persisted across runs
    auto generated = [&]{ return previous_positions + replay.total_positions() - loaded_positions; };

    // inference server for the self-play threads
    s::shared_ptr<SnapshotInference> server_backend = backend.make_inference();
    BatchingInferenceServer server(server_backend, c.server);
    server.post_update(learner->weights_update(*server_backend), (uint32_t)learner->step());

    int latent_size = backend.latent_size();
    SearchFactory<Game> make_search = [this, latent_size, sc = c.search](uint64_t seed){
      return s::unique_ptr<Search<Game>>(s::make_unique<MCGS<Game>>(mEncoder, latent_size, sc, seed));
    };
    SearchFactory<Game> make_play_search = make_search;
    if (mSearchWrapper)
      make_play_search = [this, make_search](uint64_t seed){ return mSearchWrapper(make_search(seed), seed ^ 0x5bd1e995ULL); };

    int hw = (int)s::max(1u, s::thread::hardware_concurrency());
    int actors = c.num_actors > 0 ? c.num_actors : s::max(1, hw - 2 - (c.evaluate ? 1 : 0));
    int reanalyzers = c.reanalyze_actors >= 0 ? s::min(c.reanalyze_actors, actors - 1) : actors / 8;
    int league = c.league_models.empty() ? 0 : s::min(c.league_actors, actors - reanalyzers);
    if (league > 0) s::cout << "[train] " << league << " league threads against " << c.league_models.size() << " past models" << s::endl;
    s::cout << "[train] " << actors - reanalyzers << " self-play and " << reanalyzers
            << " reanalyze threads x " << c.selfplay.games_per_actor << " games, "
            << c.selfplay.num_simulations << "/" << c.selfplay.fast_simulations << " simulations, inference "
            << c.inference_dtype << ", data in " << data.string() << s::endl;

    s::atomic<bool> stop{false};
    SelfPlayStats stats;
    // the training ratio counts moves as they are played: games run in
    // lockstep batches, so finished positions arrive in bursts
    auto played = [&]{ return (double)(previous_positions + stats.moves.load()); };
    SampleRatio ratio(c.batch_size, c.sample_reuse, c.min_replay_positions, c.selfplay_lead);
    s::atomic<int64_t> learner_step{learner->step()};
    s::vector<s::thread> threads;
    s::thread server_thread([&]{ server.run(); });
    for (int i = 0; i < actors; ++i){
      server.add_client();
      uint64_t aseed = rng();
      if (i < actors - reanalyzers){
        threads.emplace_back([&, aseed, i]{
          SelfPlayActor<Game> actor(c.selfplay, mEncoder, &server, make_play_search, &replay, &observed, &stats,
                                    [&]{ return server.weights_version(); }, aseed);
          s::shared_ptr<SnapshotInference> opponent;
          if (i < league){
            opponent = backend.make_evaluation_inference();
            opponent->load_weights(c.league_models[(size_t)i % c.league_models.size()]);
            actor.set_opponent(opponent.get(), make_search);
          }
          // a paused actor leaves the server's client count so batches do
          // not wait for it
          bool paused = false;
          actor.set_pause([&]{
            bool p = ratio.selfplay_should_pause(learner_step.load(), played(), replay.num_positions());
            if (p != paused){
              if (p) server.remove_client();
              else   server.add_client();
              paused = p;
            }
            return p;
          });
          actor.run(stop);
          if (not paused) server.remove_client();
        });
      } else {
        threads.emplace_back([&, aseed]{
          ReanalyzeActor<Game> actor(c.selfplay, &server, make_play_search, &replay, &stats,
                                     [&]{ return server.weights_version(); }, aseed);
          // reanalyze pauses with self-play: the learner is behind and needs
          // the GPU, and no search tree grows while others wait (backends may
          // keep latents in a bounded pool)
          bool paused = false;
          actor.set_pause([&]{
            bool p = ratio.selfplay_should_pause(learner_step.load(), played(), replay.num_positions());
            if (p != paused){
              if (p) server.remove_client();
              else   server.add_client();
              paused = p;
            }
            return p;
          });
          actor.run(stop);
          if (not paused) server.remove_client();
        });
      }
    }

    // evaluator
    s::unique_ptr<BasicSnapshotEvaluator<Game>> evaluator;
    s::thread eval_thread;
    if (c.evaluate){
      evaluator = s::make_unique<BasicSnapshotEvaluator<Game>>(
        c.evaluator, (data / "eval").string(), [&backend]{ return backend.make_evaluation_inference(); }, make_search, rng()
      );
      if (mEvaluatorSetup) mEvaluatorSetup(*evaluator);
      s::vector<sf::path> existing;
      for (const auto& e : sf::directory_iterator(snapshots))
        if (e.path().extension() == ext) existing.push_back(e.path());
      s::sort(existing.begin(), existing.end());
      for (const sf::path& p : existing) evaluator->add_existing(p.stem().string(), p.string());
      if (existing.empty()){
        sf::path p = snapshots / (snapshot_name(learner->step()) + ext);
        learner->save_weights(p.string());
        evaluator->submit(p.stem().string(), p.string());
      }
      eval_thread = s::thread([&]{ evaluator->run(stop); });
    }

    // learner
    s::mutex log_mutex;
    LearnerStatsAverage averages;
    s::atomic<int64_t> waiting_ms{0};
    auto checkpoint = [&]{
      learner->save_checkpoint(ckpt.string());
      s::ofstream(ckpt / "loop.txt") << generated() << "\n";
      store.flush();
    };
    auto out_of_time = [&]{
      double minutes = s::chrono::duration<double>(s::chrono::steady_clock::now() - t0).count() / 60.;
      return c.max_minutes > 0. and minutes >= c.max_minutes;
    };
    s::thread learner_thread([&]{
      s::mt19937_64 lrng(rng());
      BatchBuilder<Game> builder(mEncoder, c.batch_size, c.unroll_steps, c.augment, c.value);
      TrainingBatch batch;
      while (not stop.load() and learner->step() < c.max_steps and not out_of_time()){
        if (not ratio.learner_may_step(learner->step(), played(), replay.num_positions())){
          s::this_thread::sleep_for(s::chrono::milliseconds(20));
          waiting_ms += 20;
          continue;
        }
        builder.build(replay, lrng, batch, learner->step());
        LearnerStats st = learner->train_step(batch);
        {
          s::lock_guard<s::mutex> lock(log_mutex);
          averages.add(st);
        }
        int64_t step = learner->step();
        learner_step = step;
        if (step % c.publish_interval == 0)
          server.post_update(learner->weights_update(*server_backend), (uint32_t)step);
        if (step % c.checkpoint_interval == 0) checkpoint();
        if (step % c.snapshot_interval == 0){
          sf::path p = snapshots / (snapshot_name(step) + ext);
          learner->save_weights(p.string());
          if (evaluator) evaluator->submit(p.stem().string(), p.string());
        }
      }
      // the last weights, as a snapshot when they are not one already (rated
      // by the next run's evaluator), and as the final model
      if (learner->step() % c.snapshot_interval != 0)
        learner->save_weights((snapshots / (snapshot_name(learner->step()) + ext)).string());
      learner->save_weights((data / ("final_model" + ext)).string());
      stop = true;
    });

    // progress log
    sf::path log_path = data / "train_log.csv";
    bool header = not sf::exists(log_path);
    s::ofstream log(log_path, s::ios::app);
    if (header)
      log << "seconds,step,games,positions,replay_positions,reanalyzed,loss,policy,value,reward,"
             "consistency,reconstruction,ownership,grad_norm,lr,inference_positions_per_s,"
             "mean_batch,learner_wait_fraction\n";
    auto last = t0;
    uint64_t last_games = 0, last_positions = 0, last_nn = 0, last_batches = 0;
    while (not stop.load()){
      for (int i = 0; i < 10 * c.log_interval_s and not stop.load() and not interrupt.load(); ++i)
        s::this_thread::sleep_for(s::chrono::milliseconds(100));
      if (interrupt.load()) break;
      auto now = s::chrono::steady_clock::now();
      double dt = s::chrono::duration<double>(now - last).count();
      double elapsed = s::chrono::duration<double>(now - t0).count();
      last = now;
      LearnerStats avg;
      {
        s::lock_guard<s::mutex> lock(log_mutex);
        avg = averages.take();
      }
      uint64_t games = stats.games, positions = stats.positions;
      uint64_t nn_pos = server.num_positions(), batches = server.num_batches();
      double nn_rate = (nn_pos - last_nn) / dt;
      double mean_batch = batches > last_batches ? (double)(nn_pos - last_nn) / (batches - last_batches) : 0.;
      double wait = s::min(1., waiting_ms.exchange(0) / (1000. * dt));
      s::cout << s::format(
        "[train] {:>6.0f}s step {} | games {} ({:.1f}/s) positions {} ({:.0f}/s) replay {} reanalyzed {} | "
        "loss {:.3f} (p {:.3f} v {:.3f} r {:.3f} c {:.3f} g {:.3f} o {:.3f}) lr {:.2e} | "
        "nn {:.0f} pos/s batch {:.0f} | learner waits {:.0f}%",
        elapsed, learner_step.load(), games, (games - last_games) / dt, positions, (positions - last_positions) / dt,
        replay.num_positions(), stats.reanalyzed.load(),
        avg.loss, avg.policy, avg.value, avg.reward, avg.consistency, avg.reconstruction, avg.ownership,
        avg.learning_rate, nn_rate, mean_batch, 100. * wait) << s::endl;
      log << s::format("{:.0f},{},{},{},{},{},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.5f},{:.4f},{:.3e},{:.0f},{:.1f},{:.3f}\n",
        elapsed, learner_step.load(), games, positions, replay.num_positions(), stats.reanalyzed.load(),
        avg.loss, avg.policy, avg.value, avg.reward, avg.consistency, avg.reconstruction, avg.ownership,
        avg.grad_norm, avg.learning_rate, nn_rate, mean_batch, wait);
      log.flush();
      last_games = games;
      last_positions = positions;
      last_nn = nn_pos;
      last_batches = batches;
    }

    s::cout << "[train] stopping" << s::endl;
    stop = true;
    learner_thread.join();
    server.stop();
    for (s::thread& t : threads) t.join();
    server_thread.join();
    if (eval_thread.joinable()) eval_thread.join();
    checkpoint();
    s::cout << "[train] checkpoint saved at step " << learner->step() << s::endl;
  }

protected:
  static s::string snapshot_name(int64_t step){
    return s::format("step_{:08d}", step);
  }
  BasicTrainingLoopConfig        mConfig;
  const Encoder<Game>*           mEncoder;
  s::shared_ptr<TrainingBackend> mBackend;
  EvaluatorSetup                 mEvaluatorSetup;
  SearchWrapper                  mSearchWrapper;
  GameObserver                   mGameObserver;

  // passes every written game to the observer
  struct ObservingStore : ExperienceStore {
    ObservingStore(ExperienceStore* inner, const GameObserver* observer) : mInner(inner), mObserver(observer) {}
    void write(const Trajectory& t) override {
      mInner->write(t);
      if (mObserver) (*mObserver)(t, false);
    }
    void flush() override { mInner->flush(); }
    s::vector<s::shared_ptr<Trajectory>> load_recent(size_t max_positions) override { return mInner->load_recent(max_positions); }
    ExperienceStore*    mInner;
    const GameObserver* mObserver;
  };
};

}  // namespace rlbg

#endif//RLBG_TRAINING_BASIC_TRAINING_LOOP_H
