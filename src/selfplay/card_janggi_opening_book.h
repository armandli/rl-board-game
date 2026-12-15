#ifndef RLBG_SELFPLAY_CARD_JANGGI_OPENING_BOOK_H
#define RLBG_SELFPLAY_CARD_JANGGI_OPENING_BOOK_H

#include <cmath>
#include <cstdint>
#include <cstring>

#include <algorithm>
#include <array>
#include <filesystem>
#include <format>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <card_janggi_muzero.h>

#include <experience/trajectory.h>
#include <search/ensemble_search.h>
#include <search/mcgs.h>
#include <search/search.h>

namespace rlbg {

namespace s = std;
namespace sf = std::filesystem;

// The Card Janggi opening is a matrix game in the hidden information: player
// 0 sets an order of five cards, then player 1 one of four without seeing it,
// and both take effect together. MuZero self-play handles such a choice
// badly: each search best-responds to one redrawing of the hidden order, so
// self-play drifts to a few pure orders (player 0 played one order in 41%
// of the games of the best run) that a best response beats by about 14% of
// win rate.
//
// The opening book instead plays an equilibrium of the matrix game. It
// keeps the mean result of every pair of opening orders (player 0 order,
// player 1 order) over recent self-play games, decayed so it follows the
// current network, and solves the matrix game with regret matching+ (the
// normal form case of CFR+). Self-play samples both opening orders from the
// equilibrium mixed with some uniform exploration, which keeps every cell
// of the table estimated; the network's policy target at those picks is the
// equilibrium itself. Mean results of cells with few games shrink toward an
// additive row + column model of the table.
struct CardJanggiOpeningBook {
  static constexpr int N = 120;   // orders: 5! for player 0, ordered 4 of 5 for player 1
  static constexpr int CARDS = 5;
  static constexpr int PICKS = 4;

  struct Config {
    double shrink = 20.;         // pseudo games of the row + column model in each cell
    int    iterations = 3000;    // regret matching+ iterations per solve
    double explore = 0.2;        // self-play: share of orders drawn uniformly
    int    update_games = 2000;  // games between solves
    double decay = 0.98;         // weight kept by older games at each solve
    // the book plays an exponential average of successive solutions, the
    // new one weighted smooth (1: the last solution alone); like CFR's
    // average strategy, it damps the jumps of solving a noisy table
    double smooth = 1.;
    // what cells with few games shrink toward (see estimate_cells)
    int    prior = 0;  // 0 Prefix, 1 Additive
    // robust solve: each player's strategy comes from the table moved
    // against it by pessimism / sqrt(games in the cell + shrink), so a
    // player does not bet on cells that look good from a few lucky games
    double pessimism = 0.;
    // share of the exploration (explore) drawn from the best responses to
    // the book (the br_orders best of each player), the rest uniform: the
    // cells an exploiter would use get games (the PSRO / double oracle idea)
    double br_share = 0.;
    int    br_orders = 4;
  };

  CardJanggiOpeningBook() : CardJanggiOpeningBook(Config{}) {}
  explicit CardJanggiOpeningBook(const Config& config) : mConfig(config) {
    mSum.assign(N * N, 0.);
    mCount.assign(N * N, 0.);
    auto st = s::make_shared<Strategies>();
    st->p[0].assign(N, 1. / N);
    st->p[1].assign(N, 1. / N);
    mStrategies = st;
  }

  const Config& config() const { return mConfig; }

  // records a finished game: its opening orders and result for player 0
  void add(int a, int b, int outcome){
    s::lock_guard<s::mutex> lock(mMutex);
    mSum[a * N + b] += outcome;
    mCount[a * N + b] += 1.;
    ++mPending;
  }
  // records a game of trajectory t (actions of CardJanggiMuZeroGame) when it
  // has both opening orders; true when the book is due for a solve
  template <typename Game>
  bool add_game(const Trajectory& t){
    int a, b;
    if (not opening_orders<Game>(t.actions, a, b)) return false;
    add(a, b, t.outcome);
    s::lock_guard<s::mutex> lock(mMutex);
    return mPending >= mConfig.update_games;
  }

  // decays the table and solves it; the new strategies apply to the next
  // searches. Safe to call from any thread.
  void update(){
    s::vector<double> m;
    {
      s::lock_guard<s::mutex> lock(mMutex);
      if (mPending == 0 and mSolved) return;
      m = estimate_locked();
      for (double& v : mSum) v *= mConfig.decay;
      for (double& v : mCount) v *= mConfig.decay;
      mPending = 0;
      mSolved = true;
    }
    auto st = s::make_shared<Strategies>();
    s::vector<double> count;
    {
      s::lock_guard<s::mutex> lock(mMutex);
      count = mCount;
      // the decay above already ran: undo it for the counts of this solve
      if (mConfig.decay > 0.) for (double& c : count) c /= mConfig.decay;
    }
    solve_robust(m, count, mConfig.shrink, mConfig.pessimism, mConfig.iterations, st->p[0], st->p[1], st->value);
    s::lock_guard<s::mutex> lock(mMutex);
    if (mSolves > 0 and mConfig.smooth < 1.){
      for (int pl = 0; pl < 2; ++pl)
        for (int o = 0; o < N; ++o) st->p[pl][o] = mConfig.smooth * st->p[pl][o] + (1. - mConfig.smooth) * mStrategies->p[pl][o];
      st->value = 0.;
      for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j) st->value += st->p[0][i] * m[i * N + j] * st->p[1][j];
    }
    best_responses(m, st->p[0], st->p[1], mConfig.br_orders, st->br[0], st->br[1]);
    mStrategies = st;
    ++mSolves;
  }

  // the robust solve (see Config::pessimism); pessimism 0 is solve()
  static void solve_robust(const s::vector<double>& m, const s::vector<double>& count, double shrink, double pessimism, int iterations,
                           s::vector<double>& x, s::vector<double>& y, double& value){
    if (pessimism <= 0.){
      solve(m, iterations, x, y, value);
      return;
    }
    s::vector<double> m0(N * N), m1(N * N), unused;
    double v;
    for (int i = 0; i < N * N; ++i){
      double sd = pessimism / s::sqrt(count[i] + shrink);
      m0[i] = m[i] - sd;
      m1[i] = m[i] + sd;
    }
    solve(m0, iterations, x, unused, v);
    solve(m1, iterations, unused, y, v);
    value = 0.;
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) value += x[i] * m[i * N + j] * y[j];
  }

  // uniform over the k best pure responses of each player to the other's
  // strategy on m
  static void best_responses(const s::vector<double>& m, const s::vector<double>& x, const s::vector<double>& y, int k,
                             s::vector<double>& br0, s::vector<double>& br1){
    s::vector<double> u0(N, 0.), u1(N, 0.);
    for (int a = 0; a < N; ++a)
      for (int b = 0; b < N; ++b){
        u0[a] += m[a * N + b] * y[b];
        u1[b] -= m[a * N + b] * x[a];
      }
    auto top = [k](const s::vector<double>& u, s::vector<double>& out){
      s::vector<int> idx(N);
      s::iota(idx.begin(), idx.end(), 0);
      s::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int i, int j){ return u[i] > u[j]; });
      out.assign(N, 0.);
      for (int i = 0; i < k; ++i) out[idx[i]] = 1. / k;
    };
    top(u0, br0);
    top(u1, br1);
  }

  // equilibrium value for player 0 and the strategies of the last solve
  double value() const { return strategies()->value; }
  s::vector<double> strategy(int player) const { return strategies()->p[player]; }
  int solves() const { s::lock_guard<s::mutex> lock(mMutex); return mSolves; }
  double games() const {
    s::lock_guard<s::mutex> lock(mMutex);
    return s::accumulate(mCount.begin(), mCount.end(), 0.);
  }
  // fixes the strategies (a book read from a file, for play)
  void set_strategies(const s::vector<double>& p0, const s::vector<double>& p1, double value = 0.){
    auto st = s::make_shared<Strategies>();
    st->p[0] = p0;
    st->p[1] = p1;
    st->value = value;
    s::lock_guard<s::mutex> lock(mMutex);
    mStrategies = st;
    mSolved = true;
  }

  // distribution of the next pick (cards 0..4) of player's opening order
  // after the picks so far, under the equilibrium mixed with explore share
  // of uniform orders; cards already picked get 0
  s::array<double, CARDS> pick_distribution(int player, const int8_t* picks, int picked, double explore) const {
    auto st = strategies();
    const s::vector<double>& p = st->p[player];
    s::array<double, CARDS> out{};
    double total = 0.;
    for (int o = 0; o < N; ++o){
      const s::array<int8_t, 5>& ord = order_table()[o];
      bool match = true;
      for (int i = 0; i < picked and match; ++i) match = ord[i] == picks[i];
      if (not match) continue;
      double w = (1. - explore) * p[o] + explore * ((1. - mConfig.br_share) / N + mConfig.br_share * st->br[player][o]);
      out[ord[picked]] += w;
      total += w;
    }
    if (total <= 0.){
      // no equilibrium weight left on this prefix: uniform over the free cards
      for (int k = 0; k < CARDS; ++k){
        bool used = false;
        for (int i = 0; i < picked; ++i) used |= picks[i] == k;
        out[k] = used ? 0. : 1.;
        total += out[k];
      }
    }
    for (double& v : out) v /= total;
    return out;
  }

  // the table (sums and counts) for resuming, and the strategies for play
  void save(const s::string& dir) const {
    sf::create_directories(dir);
    {
      s::lock_guard<s::mutex> lock(mMutex);
      s::ofstream out(sf::path(dir) / "opening_table.bin", s::ios::binary);
      out.write(reinterpret_cast<const char*>(mSum.data()), mSum.size() * sizeof(double));
      out.write(reinterpret_cast<const char*>(mCount.data()), mCount.size() * sizeof(double));
    }
    auto st = strategies();
    s::ofstream out(sf::path(dir) / "opening_book.csv");
    out << s::format("# value {:.4f}\n", st->value);
    out << "player,order,name,probability\n";
    for (int pl = 0; pl < 2; ++pl)
      for (int o = 0; o < N; ++o) out << s::format("{},{},{},{:.6f}\n", pl, o, order_name(o, pl == 0 ? 5 : 4), st->p[pl][o]);
  }
  // loads the table saved by save(); false when there is none
  bool load_table(const s::string& dir){
    s::ifstream in(sf::path(dir) / "opening_table.bin", s::ios::binary);
    if (not in) return false;
    s::lock_guard<s::mutex> lock(mMutex);
    in.read(reinterpret_cast<char*>(mSum.data()), mSum.size() * sizeof(double));
    in.read(reinterpret_cast<char*>(mCount.data()), mCount.size() * sizeof(double));
    mPending = 1;
    return bool(in);
  }
  // reads the strategies of an opening_book.csv
  void load_strategies(const s::string& file){
    s::ifstream in(file);
    if (not in) throw s::runtime_error("cannot read opening book " + file);
    s::vector<double> p[2] = {s::vector<double>(N, 0.), s::vector<double>(N, 0.)};
    double value = 0.;
    s::string line;
    while (s::getline(in, line)){
      if (line.starts_with("# value ")){ value = s::stod(line.substr(8)); continue; }
      if (line.empty() or line[0] == '#' or line.starts_with("player")) continue;
      s::stringstream ss(line);
      s::string pl, o, name, prob;
      s::getline(ss, pl, ',');
      s::getline(ss, o, ',');
      s::getline(ss, name, ',');
      s::getline(ss, prob, ',');
      p[s::stoi(pl)][s::stoi(o)] = s::stod(prob);
    }
    for (auto& v : p){
      double t = s::accumulate(v.begin(), v.end(), 0.);
      if (t <= 0.) throw s::runtime_error("empty opening book " + file);
      for (double& x : v) x /= t;
    }
    set_strategies(p[0], p[1], value);
  }

  // the inner order indices of both opening orders of a game given by its
  // CardJanggiMuZeroGame actions, false when it ended before both were set
  template <typename Game>
  static bool opening_orders(const s::vector<int16_t>& actions, int& a, int& b){
    Game game;
    int orders[2] = {-1, -1};
    for (int16_t act : actions){
      if (game.is_terminal() or not game.game().opening()) break;
      int p = game.to_play();
      bool last = game.step() == Game::Step::Order and game.picked() == Game::PICKS - 1;
      s::array<int8_t, 5> picks = game.picks();
      game.apply(act);
      if (last){
        picks[Game::PICKS - 1] = (int8_t)(act - Game::FIRST_CARD);
        picks[Game::PICKS] = -1;
        orders[p] = Game::Inner::encode_order(picks);
      }
    }
    a = orders[0];
    b = orders[1];
    return a >= 0 and b >= 0;
  }

  // passes the CardJanggiMuZeroGame actions and result (for player 0) of
  // every game in the newest max_files experience files of dir
  // (BinaryExperienceStore) to fn, oldest first
  template <typename Fn>
  static void read_experience(const s::string& dir, int max_files, Fn&& fn){
    s::vector<sf::path> files;
    if (not sf::exists(dir)) return;
    for (const auto& e : sf::directory_iterator(dir)){
      s::string name = e.path().filename().string();
      if (name.starts_with("games_") and name.ends_with(".bin")) files.push_back(e.path());
    }
    s::sort(files.begin(), files.end());
    if (max_files > 0 and (int)files.size() > max_files) files.erase(files.begin(), files.end() - max_files);
    s::vector<char> buf;
    s::vector<int16_t> actions;
    for (const sf::path& p : files){
      s::ifstream in(p, s::ios::binary);
      buf.assign(s::istreambuf_iterator<char>(in), {});
      size_t pos = 0, n = buf.size();
      auto get = [&]<typename T>(T& v){ s::memcpy(&v, buf.data() + pos, sizeof(T)); pos += sizeof(T); };
      while (pos + 29 <= n){
        uint32_t magic, version, model_version;
        int32_t length, obs, ntok, nact;
        int8_t outcome;
        get(magic); get(version); get(length); get(obs); get(ntok); get(nact); get(outcome); get(model_version);
        if (magic != 0x4a544c52 or version < 1 or version > 2) break;
        size_t L = length;
        pos += (L + 1) * obs + (L + 1) * ntok + (L + 1);
        if (pos + 2 * L > n) break;
        actions.resize(L);
        s::memcpy(actions.data(), buf.data() + pos, 2 * L);
        pos += 2 * L + L + 4 * L + 4 * L * nact + L + ntok + (version >= 2 ? 4 * L : 0);
        if (pos > n) break;
        fn(actions, (int)outcome);
      }
    }
  }

  // a line about the last solve: value and the main orders of both players
  s::string describe() const {
    auto st = strategies();
    s::string out = s::format("value {:+.3f}", st->value);
    for (int pl = 0; pl < 2; ++pl){
      s::vector<int> idx(N);
      s::iota(idx.begin(), idx.end(), 0);
      s::sort(idx.begin(), idx.end(), [&](int i, int j){ return st->p[pl][i] > st->p[pl][j]; });
      int support = 0;
      for (double v : st->p[pl]) support += v > 0.005;
      out += s::format(" | p{} {} orders:", pl, support);
      for (int k = 0; k < 4; ++k) out += s::format(" {} {:.2f}", order_name(idx[k], pl == 0 ? 5 : 4), st->p[pl][idx[k]]);
    }
    return out;
  }

  static s::string order_name(int index, int len){
    auto o = order_table()[index];
    static constexpr char LETTERS[] = "RHMEG";
    s::string out;
    for (int i = 0; i < len; ++i) out += LETTERS[o[i]];
    return out;
  }

  // regret matching+ with linear averaging on payoff matrix m (rows: player
  // 0, who maximizes); x and y get the average strategies, value x' m y
  static void solve(const s::vector<double>& m, int iterations, s::vector<double>& x, s::vector<double>& y, double& value){
    s::vector<double> rx(N, 0.), ry(N, 0.), sx(N, 0.), sy(N, 0.), cx(N), cy(N), ux(N), uy(N);
    auto strat = [](const s::vector<double>& reg, s::vector<double>& out){
      double t = 0.;
      for (double v : reg) t += v;
      for (int i = 0; i < N; ++i) out[i] = t > 0. ? reg[i] / t : 1. / N;
    };
    for (int it = 1; it <= iterations; ++it){
      strat(rx, cx);
      strat(ry, cy);
      double v = 0.;
      for (int i = 0; i < N; ++i){
        double u = 0.;
        const double* row = m.data() + i * N;
        for (int j = 0; j < N; ++j) u += row[j] * cy[j];
        ux[i] = u;
        v += cx[i] * u;
      }
      s::fill(uy.begin(), uy.end(), 0.);
      for (int i = 0; i < N; ++i){
        const double* row = m.data() + i * N;
        for (int j = 0; j < N; ++j) uy[j] -= row[j] * cx[i];
      }
      for (int i = 0; i < N; ++i) rx[i] = s::max(rx[i] + ux[i] - v, 0.);
      for (int j = 0; j < N; ++j) ry[j] = s::max(ry[j] + uy[j] + v, 0.);
      for (int i = 0; i < N; ++i) sx[i] += it * cx[i];
      for (int j = 0; j < N; ++j) sy[j] += it * cy[j];
    }
    double tx = s::accumulate(sx.begin(), sx.end(), 0.), ty = s::accumulate(sy.begin(), sy.end(), 0.);
    x.resize(N);
    y.resize(N);
    for (int i = 0; i < N; ++i) x[i] = sx[i] / tx;
    for (int j = 0; j < N; ++j) y[j] = sy[j] / ty;
    value = 0.;
    for (int i = 0; i < N; ++i)
      for (int j = 0; j < N; ++j) value += x[i] * m[i * N + j] * y[j];
  }

  // the payoff matrix the next solve uses: mean result per cell, shrunk
  // toward row mean + column mean - overall mean
  s::vector<double> estimate() const {
    s::lock_guard<s::mutex> lock(mMutex);
    return estimate_locked();
  }

  static const s::array<s::array<int8_t, 5>, N>& order_table(){
    static const s::array<s::array<int8_t, 5>, N> table = []{
      s::array<s::array<int8_t, 5>, N> t{};
      for (int i = 0; i < N; ++i) t[i] = CardJanggi::decode_order(i);
      return t;
    }();
    return table;
  }

protected:
  struct Strategies {
    s::vector<double> p[2];
    s::vector<double> br[2] = {s::vector<double>(N, 1. / N), s::vector<double>(N, 1. / N)};
    double value = 0.;
  };

  s::shared_ptr<const Strategies> strategies() const {
    s::lock_guard<s::mutex> lock(mMutex);
    return mStrategies;
  }

  s::vector<double> estimate_locked() const {
    return estimate_cells(mSum, mCount, mConfig.shrink, mConfig.prior == 0 ? Prior::Prefix : Prior::Additive);
  }

public:
  // mean result per cell, shrunk with shrink pseudo games toward a prior:
  //   Prior::Prefix: the mean over the cells whose orders share their first
  //     k cards with this one's, itself shrunk toward the mean of first k-1
  //     cards, down to the overall mean. Games are short, so the first cards
  //     of both orders decide most; a cell without games gets the result of
  //     its nearest played relatives
  //   Prior::Additive: overall mean + row effect + column effect
  enum class Prior { Prefix, Additive };
  static s::vector<double> estimate_cells(const s::vector<double>& sum, const s::vector<double>& count, double shrink, Prior prior){
    double total = s::accumulate(sum.begin(), sum.end(), 0.), games = s::accumulate(count.begin(), count.end(), 0.);
    double mean = games > 0. ? total / games : 0.;
    s::vector<double> m(N * N);
    if (prior == Prior::Additive){
      s::vector<double> rs(N, 0.), rc(N, 0.), cs(N, 0.), cc(N, 0.);
      for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b){
          rs[a] += sum[a * N + b]; rc[a] += count[a * N + b];
          cs[b] += sum[a * N + b]; cc[b] += count[a * N + b];
        }
      s::vector<double> re(N), ce(N);
      for (int i = 0; i < N; ++i){
        re[i] = (rs[i] - rc[i] * mean) / (rc[i] + shrink);
        ce[i] = (cs[i] - cc[i] * mean) / (cc[i] + shrink);
      }
      for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b){
          double pr = s::clamp(mean + re[a] + ce[b], -1., 1.);
          m[a * N + b] = (sum[a * N + b] + shrink * pr) / (count[a * N + b] + shrink);
        }
      return m;
    }
    // group of a cell at depth k: the first k cards of both orders. With
    // lexicographic order indices the orders sharing their first k cards
    // are consecutive blocks of 120 / (5!/(5-k)!) indices.
    static constexpr int BLOCK[PICKS + 1] = {120, 24, 6, 2, 1};
    s::vector<double> parent(1, mean);  // estimates at depth k - 1, by group
    for (int k = 1; k <= PICKS; ++k){
      int groups = N / BLOCK[k], pg = N / BLOCK[k - 1];
      s::vector<double> gs(groups * groups, 0.), gc(groups * groups, 0.), est(groups * groups);
      for (int a = 0; a < N; ++a)
        for (int b = 0; b < N; ++b){
          int g = (a / BLOCK[k]) * groups + b / BLOCK[k];
          gs[g] += sum[a * N + b];
          gc[g] += count[a * N + b];
        }
      int ratio = BLOCK[k - 1] / BLOCK[k];
      for (int ga = 0; ga < groups; ++ga)
        for (int gb = 0; gb < groups; ++gb){
          double pr = parent[(ga / ratio) * pg + gb / ratio];
          int g = ga * groups + gb;
          est[g] = (gs[g] + shrink * pr) / (gc[g] + shrink);
        }
      parent = s::move(est);
    }
    // depth 4 is the cell itself
    return parent;
  }

protected:
  Config                         mConfig;
  mutable s::mutex               mMutex;
  s::vector<double>              mSum, mCount;
  s::shared_ptr<const Strategies> mStrategies;
  long                           mPending = 0;
  bool                           mSolved = false;
  int                            mSolves = 0;
};

// a Search that plays the opening book at the picks of both opening orders
// and leaves every other position to the search it wraps. At a book pick it
// asks the network nothing; its result has 0 simulations (no value target,
// see TrajectoryRecorder), the equilibrium's next-pick distribution as the
// policy target, and an action drawn from the equilibrium mixed with the
// book's exploration share when explore is set (self-play), from the
// equilibrium alone otherwise.
//
// With belief set (and an MCGS inner search), the search's root
// determinization draws the opponent's hidden opening order from the book's
// posterior, the equilibrium restricted to the orders that agree with the
// cards already shown, instead of uniformly: the belief a player holds about
// an opponent who plays the equilibrium (a public belief state, as in ReBeL).
// Every other hidden card is still drawn uniformly.
template <typename Game>
struct CardJanggiBookSearch : Search<Game> {
  CardJanggiBookSearch(s::unique_ptr<Search<Game>> inner, s::shared_ptr<const CardJanggiOpeningBook> book, uint64_t seed,
                       bool belief = false, bool explore = false)
  : mInner(s::move(inner)), mBook(s::move(book)), mRng(seed), mExplore(explore)
  {
    if (not belief) return;
    if (auto* mcgs = dynamic_cast<MCGS<Game>*>(mInner.get())){
      mcgs->set_omniscient(true);
      mcgs->set_root_sampler([this](const Game& g){ return belief_state(g); });
      mBelief = true;
    }
    // several determinizations: each search of the ensemble gets its own
    // draw from the belief
    else if (auto* ens = dynamic_cast<EnsembleSearch<Game>*>(mInner.get())){
      bool all = true;
      for (const auto& part : ens->searches()) all = all and dynamic_cast<MCGS<Game>*>(part.get());
      if (not all) return;
      for (const auto& part : ens->searches()){
        static_cast<MCGS<Game>*>(part.get())->set_omniscient(true);
        static_cast<MCGS<Game>*>(part.get())->set_root_sampler([this](const Game& g){ return belief_state(g); });
      }
      ens->mRootMap = [this](const Game& g){ return g.is_terminal() ? g : belief_state(g); };
      mBelief = true;
      mEnsembleBelief = true;
    }
  }

  // whether player's current order is their opening order
  static bool opening_order(const typename Game::Inner& g, int player){
    if (player == 1) return g.order_size(1) == CardJanggiOpeningBook::PICKS;
    return g.order_size(0) == CardJanggiOpeningBook::CARDS and g.cards_played(0) == (g.plies() + 1) / 2 and g.plies() <= 9;
  }

  // root redrawn for the player to move: the opponent's opening order from
  // the book's posterior, everything else uniformly
  Game belief_state(const Game& root){
    Game st = root;
    int me = root.to_play(), op = 1 - me;
    const auto& g = root.game();
    // measuring only: the real cards once the opponent's opening order is spent
    if (mCheatReorders and not opening_order(g, op)) return st;
    st.determinize(me, mRng);
    if (not opening_order(g, op)) return st;
    int shown = g.cards_played(op) + (g.front_revealed() and g.cards_played(op) < g.order_size(op));
    if (shown >= g.order_size(op)) return st;
    s::vector<double> p = (mBeliefBook ? mBeliefBook : mBook)->strategy(op);
    for (double& v : p) v = (1. - mBeliefUniform) * v + mBeliefUniform / CardJanggiOpeningBook::N;
    const auto& real = g.order(op);
    double total = 0.;
    for (int o = 0; o < CardJanggiOpeningBook::N; ++o){
      const auto& ord = CardJanggiOpeningBook::order_table()[o];
      bool match = true;
      for (int i = 0; i < shown and match; ++i) match = ord[i] == real[i];
      if (not match) p[o] = 0.;
      total += p[o];
    }
    if (total <= 0.) return st;  // not a book player: keep the uniform draw
    s::discrete_distribution<int> d(p.begin(), p.end());
    st.set_hidden_order(op, CardJanggiOpeningBook::order_table()[d(mRng)]);
    return st;
  }

  void start(const Game& root, int num_simulations, bool add_noise) override {
    mActive = not root.is_terminal() and root.step() == Game::Step::Order and root.game().opening();
    if (not mActive){
      if (mBelief and not mEnsembleBelief and not root.is_terminal()) mInner->start(belief_state(root), num_simulations, add_noise);
      else                                    mInner->start(root, num_simulations, add_noise);
      return;
    }
    int player = root.to_play();
    s::array<int8_t, 5> picks = root.picks();
    mTarget = mBook->pick_distribution(player, picks.data(), root.picked(), 0.);
    mPlay = mExplore ? mBook->pick_distribution(player, picks.data(), root.picked(), mBook->config().explore) : mTarget;
  }
  bool step(InferenceRequests& requests) override { return mActive ? false : mInner->step(requests); }
  void receive(const InferenceResults& results) override { if (not mActive) mInner->receive(results); }
  bool finished() const override { return mActive or mInner->finished(); }
  SearchResult result(float temperature) override {
    if (not mActive) return mInner->result(temperature);
    SearchResult r;
    r.policy.assign(Game::NUM_ACTIONS, 0.f);
    for (int k = 0; k < CardJanggiOpeningBook::CARDS; ++k) r.policy[Game::FIRST_CARD + k] = (float)mTarget[k];
    s::discrete_distribution<int> d(mPlay.begin(), mPlay.end());
    r.action = Game::FIRST_CARD + d(mRng);
    r.simulations = 0;
    return r;
  }

protected:
  s::unique_ptr<Search<Game>>                 mInner;
  s::shared_ptr<const CardJanggiOpeningBook>  mBook;
  s::mt19937_64                               mRng;
  bool                                        mActive = false;
  bool                                        mBelief = false;
  bool                                        mExplore = false;
  bool                                        mEnsembleBelief = false;
public:
  // cheating, for measurement: with belief, searches see the opponent's real
  // cards once its opening order is spent
  bool                                        mCheatReorders = false;
  // with belief: the book the opponent is assumed to play, when it is not
  // the one this search plays (an exploiter that knows its victim's book)
  s::shared_ptr<const CardJanggiOpeningBook>  mBeliefBook;
  // with belief: share of uniform orders mixed into the book's posterior,
  // a hedge against opponents that do not play the book
  double                                      mBeliefUniform = 0.;
  s::array<double, CardJanggiOpeningBook::CARDS> mTarget{}, mPlay{};
};

}  // namespace rlbg

#endif//RLBG_SELFPLAY_CARD_JANGGI_OPENING_BOOK_H
