// studies the card order choices of Card Janggi, the game's hidden
// information, from recorded self-play games:
//
//   card_janggi_orders table --experience data/run/experience[,more] [--min-version N]
//
// The opening is a matrix game: player 0 sets an order of five, then player 1
// one of four without seeing it, and both orders take effect together. The
// table subcommand counts the result of every opening pair (player 0 order,
// player 1 order) in the games, solves the matrix game of the mean results
// (regret matching+), and reports how far the recorded order choices are
// from its equilibrium: the value a best response gets against them.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <format>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include <CLI/CLI.hpp>

#include <card_janggi_muzero.h>

#include <selfplay/card_janggi_opening_book.h>

namespace s = std;
namespace sf = std::filesystem;
namespace r = rlbg;

using Game = r::CardJanggiMuZero;
using Inner = Game::Inner;

namespace {

constexpr int N = Inner::NUM_ORDERS;

struct GameRecord {
  uint32_t            version;
  int8_t              outcome;  // for player 0
  s::vector<int16_t>  actions;
};

// reads the actions and results of every game in an experience directory
// (BinaryExperienceStore files) and passes them to fn
template <typename Fn>
void for_each_game(const sf::path& dir, Fn&& fn){
  s::vector<sf::path> files;
  for (const auto& e : sf::directory_iterator(dir)){
    s::string name = e.path().filename().string();
    if (name.starts_with("games_") and name.ends_with(".bin")) files.push_back(e.path());
  }
  s::sort(files.begin(), files.end());
  s::vector<char> buf;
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
      GameRecord g{model_version, outcome, s::vector<int16_t>(L)};
      s::memcpy(g.actions.data(), buf.data() + pos, 2 * L);
      pos += 2 * L + L + 4 * L + 4 * L * nact + L + ntok + (version >= 2 ? 4 * L : 0);
      if (pos > n) break;
      fn(g);
    }
  }
}

// the inner order indices (0..119) of both opening orders of a recorded game,
// or false when it has none
bool opening_orders(const GameRecord& g, int& a, int& b){
  Game game;
  int orders[2] = {-1, -1};
  for (int16_t act : g.actions){
    if (game.is_terminal()) return false;
    int p = game.to_play();
    bool order = game.step() == Game::Step::Order and game.picked() == Game::PICKS - 1;
    s::array<int8_t, 5> picks = game.picks();
    game.apply(act);
    if (order){
      picks[Game::PICKS - 1] = (int8_t)(act - Game::FIRST_CARD);
      picks[Game::PICKS] = -1;
      orders[p] = Inner::encode_order(picks);
      if (orders[0] >= 0 and orders[1] >= 0) break;
    }
  }
  a = orders[0];
  b = orders[1];
  return a >= 0 and b >= 0;
}

s::string order_name(int index, int len){
  Inner::Order o = Inner::decode_order(index);
  s::string out;
  for (int i = 0; i < len; ++i) out += Inner::CARD_NAMES[o[i]][0];
  return out;
}

// regret matching+ with linear averaging on the payoff matrix m (row player
// maximizes); returns the average strategies of both
void solve(const s::vector<double>& m, int rows, int cols, int iterations, s::vector<double>& x, s::vector<double>& y){
  s::vector<double> rx(rows, 0.), ry(cols, 0.), sx(rows, 0.), sy(cols, 0.), cx(rows), cy(cols), ux(rows), uy(cols);
  auto strat = [](const s::vector<double>& reg, s::vector<double>& out){
    double t = 0.;
    for (double v : reg) t += s::max(v, 0.);
    for (size_t i = 0; i < reg.size(); ++i) out[i] = t > 0. ? s::max(reg[i], 0.) / t : 1. / reg.size();
  };
  for (int it = 1; it <= iterations; ++it){
    strat(rx, cx);
    strat(ry, cy);
    double v = 0.;
    for (int i = 0; i < rows; ++i){
      ux[i] = 0.;
      for (int j = 0; j < cols; ++j) ux[i] += m[i * cols + j] * cy[j];
      v += cx[i] * ux[i];
    }
    for (int j = 0; j < cols; ++j){
      uy[j] = 0.;
      for (int i = 0; i < rows; ++i) uy[j] -= m[i * cols + j] * cx[i];
    }
    for (int i = 0; i < rows; ++i) rx[i] = s::max(rx[i] + ux[i] - v, 0.);
    for (int j = 0; j < cols; ++j) ry[j] = s::max(ry[j] + uy[j] + v, 0.);
    for (int i = 0; i < rows; ++i) sx[i] += it * cx[i];
    for (int j = 0; j < cols; ++j) sy[j] += it * cy[j];
  }
  double tx = s::accumulate(sx.begin(), sx.end(), 0.), ty = s::accumulate(sy.begin(), sy.end(), 0.);
  x.resize(rows);
  y.resize(cols);
  for (int i = 0; i < rows; ++i) x[i] = sx[i] / tx;
  for (int j = 0; j < cols; ++j) y[j] = sy[j] / ty;
}

int table(const s::vector<s::string>& dirs, uint32_t min_version, uint32_t max_version, double shrink, int iterations,
          const s::string& out_file, const s::string& prior, const s::string& book_file, const s::string& br_out, double pessimism){
  s::vector<double> sum(N * N, 0.), cnt(N * N, 0.);
  long games = 0, skipped = 0;
  double total = 0.;
  for (const s::string& d : dirs){
    long before = games;
    for_each_game(d, [&](const GameRecord& g){
      if (g.version < min_version or g.version > max_version) return;
      int a, b;
      if (not opening_orders(g, a, b)){ ++skipped; return; }
      sum[a * N + b] += g.outcome;
      cnt[a * N + b] += 1.;
      total += g.outcome;
      ++games;
    });
    s::cout << s::format("{}: {} games", d, games - before) << s::endl;
  }
  if (games == 0){
    s::cerr << "no games" << s::endl;
    return 1;
  }
  double mean = total / games;
  using Book = r::CardJanggiOpeningBook;
  s::vector<double> m = Book::estimate_cells(sum, cnt, shrink, prior == "additive" ? Book::Prior::Additive : Book::Prior::Prefix);
  s::vector<double> px(N, 0.), py(N, 0.);
  for (int a = 0; a < N; ++a)
    for (int b = 0; b < N; ++b){
      px[a] += cnt[a * N + b] / games;
      py[b] += cnt[a * N + b] / games;
    }
  s::vector<double> x, y;
  double robust_value;
  Book::solve_robust(m, cnt, shrink, pessimism, iterations, x, y, robust_value);
  auto row_values = [&](const s::vector<double>& col){
    s::vector<double> u(N, 0.);
    for (int a = 0; a < N; ++a)
      for (int b = 0; b < N; ++b) u[a] += m[a * N + b] * col[b];
    return u;
  };
  auto col_values = [&](const s::vector<double>& row){
    s::vector<double> u(N, 0.);
    for (int b = 0; b < N; ++b)
      for (int a = 0; a < N; ++a) u[b] += m[a * N + b] * row[a];
    return u;
  };
  auto dot = [](const s::vector<double>& p, const s::vector<double>& u){
    double v = 0.;
    for (size_t i = 0; i < p.size(); ++i) v += p[i] * u[i];
    return v;
  };
  s::vector<double> ux = row_values(y), uy = col_values(x), uxe = row_values(py), uye = col_values(px);
  double value = dot(x, ux);
  double br0 = *s::max_element(ux.begin(), ux.end()), br1 = *s::min_element(uy.begin(), uy.end());
  s::cout << s::format("{} games ({} without an opening), mean result for player 0 {:+.3f}, shrink {}", games, skipped, mean, shrink) << s::endl;
  s::cout << s::format("equilibrium value for player 0 {:+.3f} (best responses to it: {:+.3f} / {:+.3f})", value, br0, br1) << s::endl;
  s::cout << s::format("recorded choices: player 0 vs recorded player 1 {:+.3f}; best player 0 response {:+.3f} ({})", dot(px, uxe),
                       *s::max_element(uxe.begin(), uxe.end()), order_name((int)(s::max_element(uxe.begin(), uxe.end()) - uxe.begin()), 5))
            << s::endl;
  s::cout << s::format("recorded player 1 vs recorded player 0 {:+.3f}; best player 1 response {:+.3f} ({})", dot(py, uye),
                       *s::min_element(uye.begin(), uye.end()), order_name((int)(s::min_element(uye.begin(), uye.end()) - uye.begin()), 4))
            << s::endl;
  s::cout << s::format("recorded player 0 vs equilibrium player 1 {:+.3f}; equilibrium player 0 vs recorded player 1 {:+.3f}",
                       dot(px, ux), dot(x, uxe)) << s::endl;
  auto top = [&](const s::vector<double>& p, const s::vector<double>& emp, int len, const char* who){
    s::vector<int> idx(N);
    s::iota(idx.begin(), idx.end(), 0);
    s::sort(idx.begin(), idx.end(), [&](int i, int j){ return p[i] > p[j]; });
    double support = 0.;
    for (double v : p) support += v > 0.005;
    s::cout << s::format("{} equilibrium: {} orders above 0.5%; top:", who, support);
    for (int k = 0; k < 12; ++k) s::cout << s::format(" {} {:.3f} (rec {:.3f})", order_name(idx[k], len), p[idx[k]], emp[idx[k]]);
    s::cout << s::endl;
  };
  top(x, px, 5, "player 0");
  top(y, py, 4, "player 1");
  if (not book_file.empty()){
    // best responses on this table to a given book
    Book book;
    book.load_strategies(book_file);
    s::vector<double> bx = book.strategy(0), by = book.strategy(1);
    s::vector<double> u0 = row_values(by), u1 = col_values(bx);
    int a = (int)(s::max_element(u0.begin(), u0.end()) - u0.begin()), b = (int)(s::min_element(u1.begin(), u1.end()) - u1.begin());
    s::cout << s::format("book {}: book vs book {:+.3f}; best player 0 response {} {:+.3f}; best player 1 response {} {:+.3f}; "
                         "exploitability {:.3f}", book_file, dot(bx, row_values(by)), order_name(a, 5), u0[a], order_name(b, 4), u1[b],
                         (u0[a] - u1[b]) / 2.) << s::endl;
    if (not br_out.empty()){
      s::ofstream out(br_out);
      out << "player,order,name,probability\n";
      for (int o = 0; o < N; ++o) out << s::format("0,{},{},{}\n", o, order_name(o, 5), o == a ? 1 : 0);
      for (int o = 0; o < N; ++o) out << s::format("1,{},{},{}\n", o, order_name(o, 4), o == b ? 1 : 0);
    }
  }
  if (not out_file.empty()){
    s::ofstream out(out_file);
    out << "player,order,name,equilibrium,recorded\n";
    for (int a = 0; a < N; ++a) out << s::format("0,{},{},{:.6f},{:.6f}\n", a, order_name(a, 5), x[a], px[a]);
    for (int b = 0; b < N; ++b) out << s::format("1,{},{},{:.6f},{:.6f}\n", b, order_name(b, 4), y[b], py[b]);
  }
  return 0;
}

// how far games get: the share that ends before each ply, and how many
// card orders each player set
int stats(const s::vector<s::string>& dirs){
  s::vector<long> end_ply(256, 0), orders(16, 0);
  long games = 0, p0wins = 0;
  for (const s::string& d : dirs)
    for_each_game(d, [&](const GameRecord& g){
      Game game;
      int n_orders = 0;
      for (int16_t act : g.actions){
        bool last = game.step() == Game::Step::Order and game.picked() == Game::PICKS - 1;
        game.apply(act);
        n_orders += last;
      }
      ++end_ply[s::min(255, game.game().plies())];
      ++orders[s::min(15, n_orders)];
      p0wins += g.outcome > 0;
      ++games;
    });
  s::cout << s::format("{} games, player 0 wins {:.3f}", games, (double)p0wins / games) << s::endl;
  long cum = 0;
  for (int p = 0; p < 40; ++p){
    cum += end_ply[p];
    if (end_ply[p]) s::cout << s::format("ended at ply {:>2}: {:.3f} (by then {:.3f})", p, (double)end_ply[p] / games, (double)cum / games) << s::endl;
  }
  for (int k = 0; k < 16; ++k)
    if (orders[k]) s::cout << s::format("{} orders set: {:.3f}", k, (double)orders[k] / games) << s::endl;
  return 0;
}

} // namespace

int main(int argc, char** argv){
  CLI::App app{"Card Janggi card order studies"};
  app.require_subcommand(1);
  auto* tab = app.add_subcommand("table", "Solve the opening order matrix game of recorded games");
  s::vector<s::string> dirs;
  uint32_t min_version = 0, max_version = UINT32_MAX;
  double shrink = 20.;
  int iterations = 20000;
  s::string out_file, prior = "prefix", book_file, br_out;
  double pessimism = 0.;
  tab->add_option("--experience", dirs, "Experience directories")->delimiter(',')->required();
  tab->add_option("--min-version", min_version, "Only games of model versions from this one")->capture_default_str();
  tab->add_option("--max-version", max_version, "Only games of model versions up to this one");
  tab->add_option("--shrink", shrink, "Pseudo games at the mean result added to every cell")->capture_default_str();
  tab->add_option("--iterations", iterations, "Regret matching iterations")->capture_default_str();
  tab->add_option("--out", out_file, "Write both strategies to this CSV");
  tab->add_option("--prior", prior, "What cells with few games shrink toward: prefix or additive")->capture_default_str();
  tab->add_option("--pessimism", pessimism, "Robust solve (CardJanggiOpeningBook::Config::pessimism)")->capture_default_str();
  tab->add_option("--book", book_file, "Also report the best responses on this table to this opening_book.csv");
  tab->add_option("--br-out", br_out, "With --book: write the pure best responses as an opening book");
  auto* st = app.add_subcommand("stats", "Game lengths and card orders per game");
  s::vector<s::string> stat_dirs;
  st->add_option("--experience", stat_dirs, "Experience directories")->delimiter(',')->required();
  CLI11_PARSE(app, argc, argv);
  if (st->parsed()) return stats(stat_dirs);
  if (tab->parsed()) return table(dirs, min_version, max_version, shrink, iterations, out_file, prior, book_file, br_out, pessimism);
  return 0;
}
