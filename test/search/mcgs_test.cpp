#include <cmath>
#include <format>
#include <memory>
#include <numeric>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include <othello_bitboard.h>

#include <card_janggi_muzero.h>
#include <encoder/card_janggi_encoder.h>
#include <encoder/othello_encoder.h>
#include <search/ensemble_inference.h>
#include <evaluation/agents.h>
#include <evaluation/arena.h>
#include <search/ensemble_search.h>
#include <search/mcgs.h>

#include <common/tictactoe.h>
#include <common/true_model.h>

namespace r = rlbg;
namespace rt = rlbg::test;

using Othello = r::OthelloBitboard;
using TTT = rt::TicTacToe;

namespace {

// runs a search to the end against a model; returns the number of requests
template <typename Game>
int run(r::Search<Game>& search, r::Inference& model){
  r::InferenceRequests req;
  req.observation_size = model.observation_size();
  req.latent_size = model.latent_size();
  r::InferenceResults res;
  int requests = 0;
  while (true){
    req.clear();
    if (not search.step(req)) break;
    EXPECT_EQ(req.size(), 1);
    model.infer(req, res);
    search.receive(res);
    ++requests;
  }
  EXPECT_TRUE(search.finished());
  return requests;
}

r::MCGSConfig config(r::MCGSConfig::Root root, bool transpositions = true){
  r::MCGSConfig c;
  c.root = root;
  c.transpositions = transpositions;
  return c;
}

TTT play(std::initializer_list<int> moves){
  TTT g;
  for (int a : moves) g.apply(a);
  return g;
}

const r::MCGSConfig::Root ROOTS[] = {r::MCGSConfig::Root::Gumbel, r::MCGSConfig::Root::PUCT};

std::string root_name(r::MCGSConfig::Root root){
  return root == r::MCGSConfig::Root::Gumbel ? "gumbel" : "puct";
}

} // namespace

TEST(GumbelConsideredVisits, SequentialHalvingSchedule){
  EXPECT_EQ(r::gumbel_considered_visits(4, 8), (std::vector<int>{0, 0, 0, 0, 1, 1, 2, 2}));
  EXPECT_EQ(r::gumbel_considered_visits(1, 4), (std::vector<int>{0, 1, 2, 3}));
  EXPECT_EQ(r::gumbel_considered_visits(16, 3), (std::vector<int>{0, 0, 0}));
  for (int m : {2, 5, 16})
    for (int n : {1, 7, 64, 200}){
      std::vector<int> seq = r::gumbel_considered_visits(m, n);
      ASSERT_EQ((int)seq.size(), n);
      // the first m simulations visit m distinct actions once
      for (int i = 0; i < std::min(m, n); ++i) EXPECT_EQ(seq[i], 0);
    }
}

TEST(MCGS, ForcedMoveNeedsNoSearch){
  rt::TicTacToeEncoder enc;
  rt::TicTacToeTrueModel model;
  // one empty square left
  TTT g = play({0, 1, 2, 4, 3, 5, 7, 6});
  for (auto root : ROOTS){
    r::MCGS<TTT> search(&enc, model.latent_size(), config(root), 1);
    search.start(g, 50, true);
    EXPECT_TRUE(search.finished());
    EXPECT_EQ(run(search, model), 0);
    r::SearchResult res = search.result(1.f);
    EXPECT_EQ(res.action, 8);
    EXPECT_EQ(res.policy[8], 1.f);
    EXPECT_EQ(res.simulations, 0);
  }
}

TEST(MCGS, ResultIsAValidPolicy){
  r::OthelloEncoder enc;
  rt::OthelloTrueModel model;
  Othello g;
  g.apply(19);
  for (auto root : ROOTS)
    for (bool noise : {false, true}){
      r::MCGS<Othello> search(&enc, model.latent_size(), config(root), 7);
      search.start(g, 32, noise);
      int requests = run(search, model);
      EXPECT_LE(requests, 33) << "one root evaluation plus at most one per simulation";
      r::SearchResult res = search.result(0.f);
      EXPECT_TRUE(g.is_legal(res.action));
      EXPECT_EQ(res.simulations, 32);
      EXPECT_LE(std::abs(res.root_value), 1.f);
      double sum = 0.;
      for (int a = 0; a < 65; ++a){
        EXPECT_GE(res.policy[a], 0.f);
        if (res.policy[a] > 0.f) EXPECT_TRUE(g.is_legal(a)) << root_name(root) << " action " << a;
        sum += res.policy[a];
      }
      EXPECT_NEAR(sum, 1., 1e-4);
    }
}

TEST(MCGS, DeterministicWithoutNoise){
  r::OthelloEncoder enc;
  rt::OthelloTrueModel model;
  Othello g;
  for (auto root : ROOTS){
    r::MCGS<Othello> a(&enc, model.latent_size(), config(root), 1);
    r::MCGS<Othello> b(&enc, model.latent_size(), config(root), 2);
    a.start(g, 24, false);
    b.start(g, 24, false);
    run(a, model);
    run(b, model);
    r::SearchResult ra = a.result(0.f), rb = b.result(0.f);
    EXPECT_EQ(ra.action, rb.action);
    EXPECT_EQ(ra.policy, rb.policy);
  }
}

TEST(MCGS, GumbelNoiseVariesTheChoice){
  r::OthelloEncoder enc;
  rt::OthelloTrueModel model;
  Othello g;
  std::set<int> actions;
  for (int seed = 0; seed < 20; ++seed){
    r::MCGS<Othello> search(&enc, model.latent_size(), config(r::MCGSConfig::Root::Gumbel), seed);
    search.start(g, 4, true);
    run(search, model);
    actions.insert(search.result(0.f).action);
  }
  EXPECT_GT(actions.size(), 1u);
}

TEST(MCGS, PuctTemperatureSamplesVisits){
  r::OthelloEncoder enc;
  rt::OthelloTrueModel model;
  Othello g;
  std::set<int> greedy, sampled;
  for (int seed = 0; seed < 20; ++seed){
    r::MCGS<Othello> search(&enc, model.latent_size(), config(r::MCGSConfig::Root::PUCT), seed);
    search.start(g, 16, false);
    run(search, model);
    greedy.insert(search.result(0.f).action);
    sampled.insert(search.result(1.f).action);
  }
  EXPECT_EQ(greedy.size(), 1u);
  EXPECT_GT(sampled.size(), 1u);
}

TEST(MCGS, TakesAWinAndBlocksALoss){
  rt::TicTacToeEncoder enc;
  rt::TicTacToeTrueModel model;
  // X to move with 0 1 taken: 2 wins
  TTT win = play({0, 3, 1, 4});
  // X to move must block O's 3 4 at 5
  TTT block = play({0, 3, 8, 4});
  for (auto root : ROOTS){
    for (auto [g, expected] : {std::pair{win, 2}, std::pair{block, 5}}){
      r::MCGS<TTT> search(&enc, model.latent_size(), config(root), 3);
      search.start(g, 200, false);
      run(search, model);
      EXPECT_EQ(search.result(0.f).action, expected) << root_name(root);
    }
  }
}

TEST(MCGS, WinningPositionHasAWinningValue){
  rt::TicTacToeEncoder enc;
  rt::TicTacToeTrueModel model;
  TTT win = play({0, 3, 1, 4});
  r::MCGS<TTT> search(&enc, model.latent_size(), config(r::MCGSConfig::Root::PUCT), 3);
  search.start(win, 200, false);
  run(search, model);
  EXPECT_GT(search.result(0.f).root_value, 0.5f);
}

// tic-tac-toe reaches positions by many move orders: the graph shares them
TEST(MCGS, TranspositionsShareNodesAndEvaluations){
  rt::TicTacToeEncoder enc;
  for (auto root : ROOTS){
    rt::TicTacToeTrueModel graph_model, tree_model;
    r::MCGS<TTT> graph(&enc, graph_model.latent_size(), config(root, true), 1);
    r::MCGS<TTT> tree(&enc, tree_model.latent_size(), config(root, false), 1);
    graph.start(TTT(), 800, false);
    tree.start(TTT(), 800, false);
    int g = run(graph, graph_model);
    int t = run(tree, tree_model);
    EXPECT_LT(g, t) << root_name(root);
    EXPECT_LT(graph.num_nodes(), tree.num_nodes()) << root_name(root);
  }
}

// with no value function the search sees only terminal rewards, so deep
// forks are occasionally missed: losses are rare, not impossible
TEST(MCGS, RarelyLosesTicTacToeToRandom){
  rt::TicTacToeEncoder enc;
  rt::TicTacToeTrueModel model;
  std::mt19937_64 rng(5);
  for (auto root : ROOTS){
    auto make = [&enc, &model, root](uint64_t seed){
      return std::unique_ptr<r::Search<TTT>>(std::make_unique<r::MCGS<TTT>>(&enc, model.latent_size(), config(root), seed));
    };
    r::NetworkAgent<TTT> search(root_name(root), &model, make, 300);
    r::RandomAgent<TTT> random(6);
    r::MatchResult m = r::play_match<TTT>(search, random, 40, 0, rng);
    EXPECT_LE(m.losses, 2) << root_name(root);
    EXPECT_GE(m.wins, 32) << root_name(root);
  }
}

// with a meaningful value function more simulations play better othello
TEST(MCGS, MoreSimulationsPlayStronger){
  r::OthelloEncoder enc;
  rt::OthelloTrueModel model;
  std::mt19937_64 rng(11);
  for (auto root : ROOTS){
    auto agent = [&](int sims){
      auto make = [&enc, &model, root](uint64_t seed){
        return std::unique_ptr<r::Search<Othello>>(
          std::make_unique<r::MCGS<Othello>>(&enc, model.latent_size(), config(root), seed));
      };
      return r::NetworkAgent<Othello>(std::format("{}_{}", root_name(root), sims), &model, make, sims);
    };
    auto strong = agent(96);
    auto weak = agent(8);
    r::RandomAgent<Othello> random(3);
    EXPECT_GT(r::play_match<Othello>(strong, random, 20, 4, rng).score(), 0.85) << strong.name();
    EXPECT_GT(r::play_match<Othello>(strong, weak, 20, 4, rng).score(), 0.6) << strong.name();
  }
}

// observe evaluates every node from its real state: only initial requests,
// and with the true model the search still finds wins and blocks
TEST(MCGS, ObserveUsesOnlyInitialInference){
  rt::TicTacToeEncoder enc;
  for (auto root : ROOTS){
    rt::TicTacToeTrueModel model;
    r::MCGSConfig c = config(root);
    c.observe = true;
    r::MCGS<TTT> search(&enc, model.latent_size(), c, 3);
    search.start(play({0, 3, 1, 4}), 64, false);
    r::InferenceRequests req;
    req.observation_size = model.observation_size();
    req.latent_size = model.latent_size();
    r::InferenceResults res;
    int requests = 0;
    while (true){
      req.clear();
      if (not search.step(req)) break;
      EXPECT_EQ(req.num_recurrent(), 0);
      EXPECT_EQ(req.num_initial(), 1);
      model.infer(req, res);
      search.receive(res);
      ++requests;
    }
    EXPECT_GT(requests, 1) << root_name(root);
    EXPECT_EQ(search.result(0.f).action, 2) << root_name(root);
    search.start(play({0, 3, 1}), 64, false);
    run(search, model);
    EXPECT_EQ(search.result(0.f).action, 2) << root_name(root);
  }
}

// a stub network for Card Janggi: prefers lower cards (logit -k for card k)
// and gives each observation a value from a hash of it, so the search has
// value differences to chase
struct CardJanggiStub : r::Inference {
  int obs_size;
  explicit CardJanggiStub(int obs) : obs_size(obs) {}
  void infer(const r::InferenceRequests& req, r::InferenceResults& res) override {
    int n = req.num_initial() + req.num_recurrent();
    res.num_initial = req.num_initial();
    res.latent_size = 1;
    res.num_actions = r::CardJanggiMuZero::NUM_ACTIONS;
    res.latents.assign(n, r::latent_t{});
    res.policy_logits.assign((size_t)n * res.num_actions, 0.f);
    res.values.assign(n, 0.f);
    res.rewards.assign(n, 0.f);
    for (int i = 0; i < n; ++i){
      for (int k = 0; k < r::CardJanggiMuZero::NUM_CARDS; ++k)
        res.policy_logits[(size_t)i * res.num_actions + r::CardJanggiMuZero::FIRST_CARD + k] = -(float)k;
      if (i < req.num_initial()){
        uint64_t h = 1469598103934665603ULL;
        const uint8_t* o = req.features.data() + (size_t)i * obs_size;
        for (int j = 0; j < obs_size; ++j) h = (h ^ ((uint64_t)o[j] << 16 | (uint64_t)j)) * 1099511628211ULL;
        res.values[i] = (float)((h >> 11) % 2001) / 1000.f - 1.f;
      }
    }
  }
  int observation_size() const override { return obs_size; }
  int latent_size() const override { return 1; }
  int num_actions() const override { return r::CardJanggiMuZero::NUM_ACTIONS; }
};

// with solve_plies, a search plays forced wins out: the actions it picks keep
// a win proven, whatever the network says
TEST(MCGS, SolvePliesPlaysForcedWins){
  using CJ = r::CardJanggiMuZero;
  r::CardJanggiEncoder<> enc;
  CardJanggiStub model(enc.observation_size());
  r::MCGSConfig c = config(r::MCGSConfig::Root::Gumbel);
  c.observe = true;
  c.omniscient = true;  // the searched cards are the real ones
  c.solve_plies = 5;
  std::mt19937_64 rng(11);
  CJ::Solver solver;
  r::ActionList<CJ::NUM_ACTIONS> legal;
  int found = 0;
  for (int i = 0; i < 400 and found < 60; ++i){
    CJ g;
    while (not g.is_terminal()){
      if (g.step() == r::CardJanggiStep::Select and g.solve(solver, 1) == 0 and g.solve(solver, 5) == 1){
        ++found;
        CJ h = g;
        for (int k = 0; k < 2; ++k){
          // every other win also through root_solves, with the real cards as
          // every redrawing
          c.root_solves = i % 2 ? 4 : 0;
          r::MCGS<CJ> search(&enc, model.latent_size(), c, 5 + i);
          search.set_root_sampler([](const CJ& real){ return real; });
          search.start(h, 64, false);
          run(search, model);
          h.apply(search.result(0.f).action);
          // the mover still wins, seen from whoever is to act next (the mover
          // again after selecting a piece or spending its last card)
          ASSERT_EQ(h.solve(solver, k == 0 ? 5 : 4), h.to_play() == g.to_play() ? 1 : -1) << g;
        }
        break;
      }
      g.legal_actions(legal);
      g.apply(legal[(int)(rng() % legal.size)]);
    }
  }
  EXPECT_GE(found, 20);
}

// root_solves takes a root action's forced results over the redrawings, not
// over the one searched: an action that wins in half of them is worth about
// half a win
TEST(MCGS, RootSolvesAverageOverRedrawings){
  using CJ = r::CardJanggiMuZero;
  struct Probe : r::MCGS<CJ> {
    using r::MCGS<CJ>::MCGS;
    float q(int i) const { return this->edge_q(this->mNodes[0], this->mEdges[this->mNodes[0].edge_begin + i]); }
    float win(int i) const { return this->mRootWin[i]; }
    float loss(int i) const { return this->mRootLoss[i]; }
    int edges() const { return this->mNodes[0].edge_count; }
    bool visited(int i) const { return this->mEdges[this->mNodes[0].edge_begin + i].visits > 0; }
  };
  r::CardJanggiEncoder<> enc;
  CardJanggiStub model(enc.observation_size());
  r::MCGSConfig c = config(r::MCGSConfig::Root::Gumbel);
  c.observe = true;
  c.solve_plies = 4;
  c.root_solves = 32;
  std::mt19937_64 rng(3);
  r::ActionList<CJ::NUM_ACTIONS> legal;
  int mixed = 0;
  for (int i = 0; i < 200; ++i){
    CJ g;
    while (not g.is_terminal()){
      g.legal_actions(legal);
      if (g.step() == r::CardJanggiStep::Move and legal.size > 1){
        Probe search(&enc, model.latent_size(), c, 5 + i);
        search.start(g, 32, false);
        run(search, model);
        for (int e = 0; e < search.edges(); ++e){
          float w = search.win(e), l = search.loss(e);
          ASSERT_LE(w + l, 1.0001f);
          if (not search.visited(e)) continue;
          EXPECT_GE(search.q(e), w - l - (1 - w - l) - 1e-4f);
          EXPECT_LE(search.q(e), w - l + (1 - w - l) + 1e-4f);
          mixed += w > 0.1f and w < 0.9f;
        }
      }
      g.apply(legal[(int)(rng() % legal.size)]);
    }
  }
  EXPECT_GT(mixed, 10);
}

// root_draws: below every visited root action the simulations are spread over
// the distinct redrawings in proportion to their shares, the root value of an
// action is the mean over them, and the budget stays that of one search
TEST(MCGS, RootDrawsAverageOverRedrawings){
  using CJ = r::CardJanggiMuZero;
  struct Probe : r::MCGS<CJ> {
    using r::MCGS<CJ>::MCGS;
    void check(int simulations, int& chance_nodes) const {
      const Node& root = this->mNodes[0];
      int total = 0;
      for (int i = 0; i < root.edge_count; ++i){
        const Edge& e = this->mEdges[root.edge_begin + i];
        total += e.visits;
        if (e.visits == 0) continue;
        const Node& c = this->mNodes[e.child];
        if (not c.chance) continue;
        ++chance_nodes;
        ASSERT_EQ(c.edge_count, (int)this->mDraws.size());
        int visits = 0;
        float sum = 0.f, shares = 0.f;
        for (int k = 0; k < c.edge_count; ++k){
          const Edge& d = this->mEdges[c.edge_begin + k];
          shares += d.prior;
          visits += d.visits;
          EXPECT_LE(std::abs(d.visits - d.prior * e.visits), 1.5f);
          if (d.visits == 0) continue;
          sum += d.visits * this->edge_q(c, d);
          // each subtree holds its own redrawing of the cards
          EXPECT_EQ(this->mNodes[d.child].state.game().order(1 - root.state.to_play()),
                    this->mDraws[k].game().order(1 - root.state.to_play()));
        }
        EXPECT_NEAR(shares, 1.f, 1e-4f);
        EXPECT_EQ(visits, e.visits);
        float sign = c.state.to_play() == root.state.to_play() ? 1.f : -1.f;
        EXPECT_NEAR(this->edge_q(root, e), sign * sum / visits, 1e-4f);
      }
      EXPECT_EQ(total, simulations);
    }
  };
  r::CardJanggiEncoder<> enc;
  CardJanggiStub model(enc.observation_size());
  r::MCGSConfig c = config(r::MCGSConfig::Root::Gumbel);
  c.observe = true;
  c.root_draws = 8;
  std::mt19937_64 rng(3);
  r::ActionList<CJ::NUM_ACTIONS> legal;
  int chance_nodes = 0;
  for (int i = 0; i < 40; ++i){
    CJ g;
    c.solve_plies = i % 2 ? 4 : 0;
    while (not g.is_terminal()){
      g.legal_actions(legal);
      if (g.step() != r::CardJanggiStep::Order and legal.size > 1){
        Probe search(&enc, model.latent_size(), c, 5 + i);
        search.start(g, 48, i % 4 < 2);
        run(search, model);
        search.check(48, chance_nodes);
        EXPECT_TRUE(g.is_legal(search.result(0.f).action));
      }
      g.apply(legal[(int)(rng() % legal.size)]);
    }
  }
  EXPECT_GT(chance_nodes, 100);
}

// with secret_prior the opponent's order picks below the root keep their
// visits in proportion to the prior; without it they chase the values
TEST(MCGS, SecretPriorMakesOpponentOrdersChanceNodes){
  using CJ = r::CardJanggiMuZero;
  r::CardJanggiEncoder<> enc;
  CardJanggiStub model(enc.observation_size());
  CJ root;
  // player 0 has picked 3 of its 4 cards: one pick left, then player 1 orders
  for (int k = 0; k < 3; ++k) root.apply(CJ::FIRST_CARD + k);
  ASSERT_EQ(root.to_play(), 0);
  CJ next = root;
  next.apply(CJ::FIRST_CARD + 3);
  ASSERT_EQ(next.to_play(), 1);
  ASSERT_TRUE(next.secret_choice());
  ASSERT_FALSE(root.secret_choice() and root.to_play() != 0);

  double prior[CJ::NUM_CARDS], z = 0.;
  for (int k = 0; k < CJ::NUM_CARDS; ++k) z += prior[k] = std::exp(-(double)k);
  for (bool secret : {true, false}){
    r::MCGSConfig c = config(r::MCGSConfig::Root::Gumbel);
    c.observe = true;
    c.secret_prior = secret;
    r::MCGS<CJ> search(&enc, model.latent_size(), c, 5);
    search.start(root, 400, false);
    run(search, model);
    auto visits = search.edge_visits({CJ::FIRST_CARD + 3});
    ASSERT_EQ(visits.size(), (size_t)CJ::NUM_CARDS);
    int total = 0;
    for (auto [a, v] : visits) total += v;
    ASSERT_GT(total, 50);
    double worst = 0.;
    for (auto [a, v] : visits)
      worst = std::max(worst, std::abs(v - total * prior[a - CJ::FIRST_CARD] / z));
    if (secret) EXPECT_LE(worst, 1.5) << total;
    else EXPECT_GT(worst, 1.5) << total;
  }
}

// with secret_temperature a root card order is drawn from the improved
// policy, so searches of the same order step with different seeds disagree;
// without it the noiseless search always takes the same card, and moves are
// never sampled
TEST(MCGS, SecretTemperatureSamplesRootOrders){
  using CJ = r::CardJanggiMuZero;
  r::CardJanggiEncoder<> enc;
  CardJanggiStub model(enc.observation_size());
  CJ order;
  ASSERT_TRUE(order.secret_choice());
  for (float temperature : {1.f, 0.f}){
    std::set<int> actions;
    for (uint64_t seed = 1; seed <= 40; ++seed){
      r::MCGSConfig c = config(r::MCGSConfig::Root::Gumbel);
      c.observe = true;
      c.secret_temperature = temperature;
      r::MCGS<CJ> search(&enc, model.latent_size(), c, seed);
      search.start(order, 32, false);
      run(search, model);
      r::SearchResult res = search.result(0.f);
      EXPECT_GT(res.policy[res.action], 0.f);
      actions.insert(res.action);
    }
    if (temperature > 0.f) EXPECT_GE(actions.size(), 2u);
    else                   EXPECT_EQ(actions.size(), 1u);
  }
}

// fixed answers for any request: these logits, this value
struct ConstantInference : r::Inference {
  std::vector<float> logits;
  float value;
  ConstantInference(std::vector<float> l, float v) : logits(std::move(l)), value(v) {}
  void infer(const r::InferenceRequests& req, r::InferenceResults& res) override {
    int n = req.size();
    res.num_initial = req.num_initial();
    res.latent_size = 1;
    res.num_actions = (int)logits.size();
    res.latents.assign(n, r::latent_t{});
    res.policy_logits.clear();
    for (int i = 0; i < n; ++i) res.policy_logits.insert(res.policy_logits.end(), logits.begin(), logits.end());
    res.values.assign(n, value);
    res.rewards.assign(n, 0.f);
  }
  int observation_size() const override { return 4; }
  int latent_size() const override { return 1; }
  int num_actions() const override { return (int)logits.size(); }
};

// the ensemble's policy is the mean of the members' log-softmax policies and
// its value the mean value; recurrent requests are refused
TEST(EnsembleInference, AveragesLogPoliciesAndValues){
  auto a = std::make_shared<ConstantInference>(std::vector<float>{0.f, 1.f, 2.f}, 0.5f);
  auto b = std::make_shared<ConstantInference>(std::vector<float>{5.f, 5.f, 3.f}, -0.1f);
  r::EnsembleInference ens({a, b});
  r::InferenceRequests req;
  req.observation_size = 4;
  req.latent_size = 1;
  req.features.assign(8, 0);
  r::InferenceResults res;
  // two initial requests
  r::InferenceRequests two = req;
  two.features.resize(8);
  ASSERT_EQ(two.num_initial(), 2);
  ens.infer(two, res);
  auto lsm = [](std::vector<double> x){
    double mx = *std::max_element(x.begin(), x.end()), z = 0.;
    for (double v : x) z += std::exp(v - mx);
    for (double& v : x) v -= mx + std::log(z);
    return x;
  };
  auto la = lsm({0., 1., 2.}), lb = lsm({5., 5., 3.});
  for (int i = 0; i < 2; ++i){
    EXPECT_NEAR(res.values[i], 0.2f, 1e-6);
    for (int j = 0; j < 3; ++j) EXPECT_NEAR(res.logits(i)[j], (la[j] + lb[j]) / 2., 1e-5);
  }
  r::InferenceRequests rec = two;
  rec.latents.assign(1, r::latent_t{});
  rec.actions.assign(1, 0);
  EXPECT_THROW(ens.infer(rec, res), std::logic_error);
}

// the ensemble splits the budget, averages the policies and votes
TEST(EnsembleSearch, SplitsBudgetAndCombines){
  rt::TicTacToeEncoder enc;
  rt::TicTacToeTrueModel model;
  std::vector<std::unique_ptr<r::Search<TTT>>> parts;
  for (int i = 0; i < 3; ++i)
    parts.push_back(std::make_unique<r::MCGS<TTT>>(&enc, model.latent_size(), config(r::MCGSConfig::Root::Gumbel), 10 + i));
  r::EnsembleSearch<TTT> search(std::move(parts));
  search.start(play({0, 3, 1, 4}), 100, false);
  run(search, model);
  r::SearchResult res = search.result(0.f);
  EXPECT_EQ(res.action, 2);
  EXPECT_EQ(res.simulations, 100);
  float sum = 0.f;
  for (float p : res.policy) sum += p;
  EXPECT_NEAR(sum, 1.f, 1e-4);
}
