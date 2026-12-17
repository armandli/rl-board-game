// plays LibTorch MuZero Card Janggi models against fixed opponents or each
// other and reports the score and the Elo difference it implies. Used to
// compare training runs on the same yardstick, and to measure what more
// search is worth (--opponent-simulations):
//
//   card_janggi_muzero_torch_arena --model a.pt --opponent rollout:1000,rollout:3000 --games 200
//   card_janggi_muzero_torch_arena --snapshots data/run/snapshots --every 2 --opponent rollout:1000
//   card_janggi_muzero_torch_arena --model a.pt --simulations 256 --opponent model:a.pt --opponent-simulations 64
//
// Every search, the rollout baseline's included, sees only one redrawing of
// the opponent's hidden cards (see MCGS::start).
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>
#include <torch/torch.h>

#include <card_janggi_muzero.h>

#include <encoder/card_janggi_encoder.h>
#include <evaluation/agents.h>
#include <evaluation/arena.h>
#include <experience/binary_experience_store.h>
#include <libtorch/model_inference.h>
#include <search/ensemble_search.h>
#include <search/ensemble_inference.h>
#include <search/mcgs.h>
#include <selfplay/card_janggi_opening_book.h>

namespace s = std;
namespace sf = std::filesystem;
namespace r = rlbg;
namespace lt = rlbg::libtorch;
namespace t = torch;

using Game = r::CardJanggiMuZero;
using Enc = r::CardJanggiEncoder<>;

namespace {

struct Network {
  s::shared_ptr<r::Inference>        inference;
  s::unique_ptr<r::NetworkAgent<Game>> agent;
};

Network load_network(const s::string& file, const Enc& enc, const r::MCGSConfig& search, int games,
                     int simulations, t::Device device, int determinizations = 1,
                     const s::vector<s::string>& ensemble = {}, const s::string& book_file = "", bool belief = false, bool cheat_reorders = false,
                     const s::string& belief_file = "", double belief_uniform = 0., uint64_t arena_seed = 1){
  // an observing search never reads a latent back, so the pool only has to
  // hold the batch being written
  int64_t pool = search.observe ? 2 * 4096 : 2 * ((int64_t)games * (simulations + 1) + 4096);
  auto model = [&](const s::string& f){
    auto m = s::make_shared<lt::ModelInference>(lt::load_model_config(f), device, device.is_cuda() ? t::kHalf : t::kFloat, pool);
    m->load_weights(f);
    return m;
  };
  Network n;
  if (ensemble.empty()) n.inference = model(file);
  else {
    if (not search.observe) throw s::invalid_argument("--ensemble needs --observe");
    s::vector<s::shared_ptr<r::Inference>> members{model(file)};
    for (const s::string& f : ensemble) members.push_back(model(f));
    n.inference = s::make_shared<r::EnsembleInference>(s::move(members));
  }
  int latent = n.inference->latent_size();
  s::shared_ptr<r::CardJanggiOpeningBook> book;
  if (not book_file.empty()){
    book = s::make_shared<r::CardJanggiOpeningBook>();
    book->load_strategies(book_file);
  }
  auto make_inner = [&enc, latent, search, determinizations](uint64_t seed) -> s::unique_ptr<r::Search<Game>> {
    if (determinizations <= 1) return s::make_unique<r::MCGS<Game>>(&enc, latent, search, seed);
    s::vector<s::unique_ptr<r::Search<Game>>> parts;
    for (int i = 0; i < determinizations; ++i)
      parts.push_back(s::make_unique<r::MCGS<Game>>(&enc, latent, search, seed * 1000003ULL + i));
    return s::make_unique<r::EnsembleSearch<Game>>(s::move(parts));
  };
  s::shared_ptr<r::CardJanggiOpeningBook> belief_book;
  if (not belief_file.empty()){
    belief_book = s::make_shared<r::CardJanggiOpeningBook>();
    belief_book->load_strategies(belief_file);
  }
  auto make_search = [make_inner, book, belief, cheat_reorders, belief_book, belief_uniform, arena_seed](uint64_t seed) -> s::unique_ptr<r::Search<Game>> {
    // the agent numbers its searches 1, 2, ...: without random opening moves
    // only this makes matches of different --seed differ (seed 1 adds nothing)
    seed += (arena_seed - 1) * 0x9e3779b97f4a7c15ULL;
    if (not book) return make_inner(seed);
    auto bs = s::make_unique<r::CardJanggiBookSearch<Game>>(make_inner(seed), book, seed ^ 0x5bd1e995ULL, belief);
    bs->mCheatReorders = cheat_reorders;
    bs->mBeliefBook = belief_book;
    bs->mBeliefUniform = belief_uniform;
    return bs;
  };
  s::string name = sf::path(file).stem().string();
  for (const s::string& f : ensemble) name += "+" + sf::path(f).stem().string();
  if (book) name += belief ? "+bookbelief" : "+book";
  n.agent = s::make_unique<r::NetworkAgent<Game>>(name, n.inference.get(), make_search,
                                                  simulations);
  return n;
}

// "rollout:N", "random" or "model:FILE"
s::unique_ptr<r::Agent<Game>> make_baseline(const s::string& spec, uint64_t seed){
  auto arg = [&]{ return s::stoi(spec.substr(spec.find(':') + 1)); };
  if (spec.starts_with("rollout:"))   return s::make_unique<r::RolloutMCTSAgent<Game>>(arg(), seed);
  if (spec == "random")               return s::make_unique<r::RandomAgent<Game>>(seed);
  throw s::invalid_argument("unknown opponent " + spec);
}

// how well a model's value predicts the outcome of recorded games, by the
// number of actions left until the game ends: mean squared error to the
// outcome of the side to move and how often the sign is right
void value_probe(const s::string& file, const s::string& experience, size_t positions, t::Device device){
  lt::TransformerMuZeroConfig cfg = lt::load_model_config(file);
  lt::ModelInference inference(cfg, device, device.is_cuda() ? t::kHalf : t::kFloat, 0);
  inference.load_weights(file);
  r::BinaryExperienceStore store(experience);
  auto trajectories = store.load_recent(positions);
  constexpr int BUCKETS = 6;
  const int edges[BUCKETS] = {1, 3, 7, 15, 31, 1 << 30};
  double se[BUCKETS] = {}, right[BUCKETS] = {}, n[BUCKETS] = {}, prior_se[BUCKETS] = {};
  r::InferenceRequests req;
  req.observation_size = inference.observation_size();
  req.latent_size = inference.latent_size();
  r::InferenceResults res;
  s::vector<s::pair<int, float>> pending;  // bucket, target
  auto flush = [&]{
    if (pending.empty()) return;
    inference.infer(req, res);
    for (size_t i = 0; i < pending.size(); ++i){
      auto [b, z] = pending[i];
      float v = res.values[res.initial_index((int)i)];
      se[b] += (v - z) * (v - z);
      prior_se[b] += z * z;
      right[b] += (v > 0) == (z > 0);
      n[b] += 1;
    }
    req.clear();
    pending.clear();
  };
  for (const auto& tr : trajectories){
    if (tr->outcome == 0) continue;
    for (int t = 0; t < tr->length; ++t){
      int left = tr->length - t;
      int b = 0;
      while (left > edges[b]) ++b;
      float z = tr->to_play[t] == 0 ? tr->outcome : -tr->outcome;
      req.add_initial(tr->features.data() + (size_t)t * req.observation_size);
      pending.emplace_back(b, z);
      if (pending.size() == 2048) flush();
    }
  }
  flush();
  s::cout << s::format("value probe of {} on {} positions of {}", sf::path(file).stem().string(),
                       (long)(n[0] + n[1] + n[2] + n[3] + n[4] + n[5]), experience) << s::endl;
  s::cout << "actions left   positions   mse    (mse of 0)  sign right" << s::endl;
  for (int b = 0; b < BUCKETS; ++b){
    if (n[b] == 0) continue;
    s::string range = b + 1 < BUCKETS ? s::format("{}..{}", b ? edges[b - 1] + 1 : 1, edges[b]) : s::format("{}+", edges[b - 1] + 1);
    s::cout << s::format("{:<12} {:>10.0f}   {:.3f}   ({:.3f})     {:.3f}", range, n[b], se[b] / n[b], prior_se[b] / n[b],
                         right[b] / n[b]) << s::endl;
  }
}

double elo_diff(double score, int games){
  // half a game of slack keeps a perfect score finite
  double sc = s::clamp(score, 0.5 / games, 1. - 0.5 / games);
  return 400. * s::log10(sc / (1. - sc));
}

} // namespace

int main(int argc, char** argv){
  s::vector<s::string> models;
  s::string snapshots;
  int every = 1;
  s::vector<s::string> opponents = {"rollout:1000"};
  int games = 100;
  int simulations = 64;
  int opponent_simulations = 0;
  int opening_moves = 4;
  uint64_t seed = 1;
  s::string csv;
  s::string device_name = "auto";
  s::string probe;
  bool observe = false, opponent_observe = false, secret_prior = false, opponent_secret_prior = false;
  int determinizations = 1, opponent_determinizations = 1;
  float secret_temperature = 0.f, opponent_secret_temperature = 0.f;
  s::vector<s::string> ensemble;
  size_t probe_positions = 50000;
  s::string book_file, opponent_book_file;
  bool omniscient = false, book_belief = false, opponent_book_belief = false, cheat_reorders = false;
  s::string opponent_belief_book;
  double belief_uniform = 0.;
  int solve_plies = 0, opponent_solve_plies = 0;
  float value_scale = 0.1f, opponent_value_scale = 0.1f;
  bool rescale_values = true, opponent_rescale_values = true;
  int root_draws = 1, opponent_root_draws = 1;
  int root_solves = 0, opponent_root_solves = 0, root_solve_plies = 0, opponent_root_solve_plies = 0;

  CLI::App app{"Card Janggi arena for LibTorch MuZero models"};
  app.add_option("--model", models, "Model files to rate")->delimiter(',');
  app.add_option("--snapshots", snapshots, "Rate every snapshot (step_*.pt) of this directory");
  app.add_option("--every", every, "With --snapshots, every n-th snapshot (always the last)")->capture_default_str();
  app.add_option("--opponent", opponents, "rollout:SIMULATIONS, random or model:FILE")
    ->delimiter(',')->capture_default_str();
  app.add_option("--games", games, "Games per pairing, in color swapped pairs")->capture_default_str();
  app.add_option("--simulations", simulations, "Search budget of the networks")->capture_default_str();
  app.add_option("--opponent-simulations", opponent_simulations, "Search budget of model: opponents, 0 for --simulations")
    ->capture_default_str();
  app.add_option("--opening-moves", opening_moves, "Random moves before each game pair")->capture_default_str();
  app.add_option("--seed", seed, "Seeds the random opening moves and every search")->capture_default_str();
  app.add_option("--csv", csv, "Append results to this CSV file");
  app.add_option("--device", device_name, "auto, cuda or cpu")->capture_default_str();
  app.add_flag("--observe", observe, "Networks evaluate every search node from its real state (MCGSConfig::observe)");
  app.add_option("--determinizations", determinizations,
                 "Networks split their simulations over this many searches, each with its own redrawing of the hidden cards")
    ->capture_default_str();
  app.add_option("--opponent-determinizations", opponent_determinizations, "The same for model: opponents")->capture_default_str();
  app.add_flag("--opponent-observe", opponent_observe, "The same for model: opponents");
  app.add_flag("--secret-prior", secret_prior, "Opponent card orders below the root follow the network prior (MCGSConfig::secret_prior)");
  app.add_flag("--opponent-secret-prior", opponent_secret_prior, "The same for model: opponents");
  app.add_option("--ensemble", ensemble, "More model files whose policies and values the --model networks average (EnsembleInference, needs --observe)");
  app.add_option("--secret-temperature", secret_temperature, "Above 0, card orders are drawn from the improved policy at this temperature (MCGSConfig::secret_temperature)")->capture_default_str();
  app.add_option("--opponent-secret-temperature", opponent_secret_temperature, "The same for model: opponents")->capture_default_str();
  app.add_option("--opening-book", book_file,
                 "The --model networks play both opening orders from this opening_book.csv (CardJanggiOpeningBook); "
                 "use with --opening-moves 0 so player 0 sets its own order");
  app.add_flag("--omniscient", omniscient, "The --model networks search the real state, the opponent's hidden cards included "
               "(cheating, to measure what the hidden information is worth)");
  app.add_flag("--book-belief", book_belief, "With --opening-book: searches draw the opponent's hidden opening order from the book's posterior "
               "instead of uniformly (CardJanggiBookSearch belief)");
  app.add_flag("--cheat-reorders", cheat_reorders, "With --book-belief: searches see the opponent's real cards once its opening order "
               "is spent (cheating, to measure what the re-order hidden information is worth)");
  app.add_option("--belief-uniform", belief_uniform, "With --book-belief: share of uniform orders mixed into the book's posterior")
    ->capture_default_str();
  app.add_flag("--opponent-book-belief", opponent_book_belief, "The same for model: opponents");
  app.add_option("--opponent-belief-book", opponent_belief_book,
                 "With --opponent-book-belief: the book the opponent believes the --model networks play (default: its own "
                 "--opponent-opening-book), e.g. an exploiter that knows its victim's book");
  app.add_option("--solve-plies", solve_plies, "Networks' searches solve every new node this many plies deep (MCGSConfig::solve_plies)")->capture_default_str();
  app.add_option("--opponent-solve-plies", opponent_solve_plies, "The same for model: opponents")->capture_default_str();
  app.add_option("--root-solves", root_solves, "Networks' searches also solve every root action over this many redrawings of the hidden cards (MCGSConfig::root_solves)")->capture_default_str();
  app.add_option("--root-solve-plies", root_solve_plies, "Depth of --root-solves, 0 for --solve-plies")->capture_default_str();
  app.add_option("--opponent-root-solves", opponent_root_solves, "The same for model: opponents")->capture_default_str();
  app.add_option("--opponent-root-solve-plies", opponent_root_solve_plies, "The same for model: opponents")->capture_default_str();
  app.add_option("--value-scale", value_scale, "Networks' Gumbel c_scale (MCGSConfig::value_scale)")->capture_default_str();
  app.add_option("--opponent-value-scale", opponent_value_scale, "The same for model: opponents")->capture_default_str();
  app.add_flag("--rescale-values,!--no-rescale-values", rescale_values, "Networks' searches min-max normalize the action values of each node (MCGSConfig::rescale_values)");
  app.add_flag("--opponent-rescale-values,!--no-opponent-rescale-values", opponent_rescale_values, "The same for model: opponents");
  app.add_option("--root-draws", root_draws, "Redrawings of the hidden cards each search spreads its root actions' simulations over (MCGSConfig::root_draws)")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--opponent-root-draws", opponent_root_draws, "The same for model: opponents")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--opponent-opening-book", opponent_book_file, "The same for model: opponents");
  app.add_option("--value-probe", probe, "Instead of games: score the models' values on this experience directory");
  app.add_option("--probe-positions", probe_positions, "Recent positions the value probe reads")->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  if (not snapshots.empty()){
    s::vector<s::string> found;
    for (const auto& e : sf::directory_iterator(snapshots))
      if (e.path().extension() == ".pt" and e.path().filename().string().starts_with("step_"))
        found.push_back(e.path().string());
    s::sort(found.begin(), found.end());
    for (size_t i = 0; i < found.size(); ++i)
      if (i % every == 0 or i + 1 == found.size()) models.push_back(found[i]);
  }
  if (models.empty()){
    s::cerr << "nothing to rate: give --model or --snapshots" << s::endl;
    return 1;
  }

  t::Device device = lt::parse_device(device_name);
  if (not probe.empty()){
    for (const s::string& file : models) value_probe(file, probe, probe_positions, device);
    return 0;
  }
  Enc enc;
  r::MCGSConfig search;
  s::mt19937_64 rng(seed);
  bool header = not csv.empty() and not sf::exists(csv);
  s::ofstream out;
  if (not csv.empty()) out.open(csv, s::ios::app);
  if (header) out << "model,opponent,games,simulations,wins,draws,losses,score,elo_diff\n";

  for (const s::string& file : models){
    r::MCGSConfig msearch = search;
    msearch.observe = observe;
    msearch.secret_prior = secret_prior;
    msearch.secret_temperature = secret_temperature;
    msearch.omniscient = omniscient;
    msearch.solve_plies = solve_plies;
    msearch.root_solves = root_solves;
    msearch.root_solve_plies = root_solve_plies;
    msearch.root_draws = root_draws;
    msearch.value_scale = value_scale;
    msearch.rescale_values = rescale_values;
    Network net = load_network(file, enc, msearch, games, simulations, device, determinizations, ensemble, book_file, book_belief, cheat_reorders, "", belief_uniform, seed);
    for (const s::string& spec : opponents){
      Network other;
      s::unique_ptr<r::Agent<Game>> baseline;
      r::Agent<Game>* opponent = nullptr;
      if (spec.starts_with("model:")){
        int sims = opponent_simulations > 0 ? opponent_simulations : simulations;
        r::MCGSConfig osearch = search;
        osearch.observe = opponent_observe;
        osearch.secret_prior = opponent_secret_prior;
        osearch.secret_temperature = opponent_secret_temperature;
        osearch.solve_plies = opponent_solve_plies;
        osearch.root_solves = opponent_root_solves;
        osearch.root_solve_plies = opponent_root_solve_plies;
        osearch.root_draws = opponent_root_draws;
        osearch.value_scale = opponent_value_scale;
        osearch.rescale_values = opponent_rescale_values;
        other = load_network(spec.substr(6), enc, osearch, games, sims, device, opponent_determinizations, {}, opponent_book_file, opponent_book_belief, false, opponent_belief_book, 0., seed);
        if (spec.substr(6) == file)
          other.agent->set_name(other.agent->name() + s::format("@{}{}{}{}x{}", sims, opponent_observe ? "obs" : "", opponent_secret_prior ? "sp" : "",
                                                                opponent_secret_temperature > 0.f ? s::format("st{}", opponent_secret_temperature) : "",
                                                                opponent_determinizations));
        opponent = other.agent.get();
      } else {
        baseline = make_baseline(spec, rng());
        opponent = baseline.get();
      }
      // the same openings for every model, so ratings compare
      s::mt19937_64 match_rng(seed);
      r::MatchResult res = r::play_match<Game>(*net.agent, *opponent, games, opening_moves, match_rng);
      double score = res.score();
      s::string name = sf::path(file).stem().string() + (omniscient ? "+omni" : "");
      s::cout << s::format("{:<22} vs {:<20} {:>4}-{:>3}-{:<4} score {:.3f} elo {:+.0f}", name, opponent->name(),
                           res.wins, res.draws, res.losses, score, elo_diff(score, games)) << s::endl;
      if (out.is_open())
        out << s::format("{},{},{},{},{},{},{},{:.4f},{:.1f}\n", file, opponent->name(), games, simulations, res.wins,
                         res.draws, res.losses, score, elo_diff(score, games)) << s::flush;
    }
  }
  return 0;
}
