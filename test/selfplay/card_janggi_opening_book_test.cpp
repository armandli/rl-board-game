#include <cmath>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <card_janggi_muzero.h>
#include <encoder/card_janggi_encoder.h>
#include <search/ensemble_search.h>

#include <selfplay/card_janggi_opening_book.h>

#include <common/temp_dir.h>

namespace r = rlbg;
namespace s = std;

using Game = r::CardJanggiMuZero;
using Book = r::CardJanggiOpeningBook;
constexpr int N = Book::N;

namespace {

// applies the 4 picks of order index o for the player to move
void play_order(Game& g, int o){
  auto ord = Game::Inner::decode_order(o);
  for (int i = 0; i < Game::PICKS; ++i) g.apply(Game::FIRST_CARD + ord[i]);
}

// a search that must never be asked anything at a book position
struct CountingSearch : r::Search<Game> {
  int starts = 0;
  void start(const Game&, int, bool) override { ++starts; }
  bool step(r::InferenceRequests&) override { return false; }
  void receive(const r::InferenceResults&) override {}
  bool finished() const override { return true; }
  r::SearchResult result(float) override { r::SearchResult res; res.action = 123; return res; }
};

} // namespace

TEST(CardJanggiOpeningBook, SolvesMatchingPennies){
  // rows 0 and 1 against columns 0 and 1 form matching pennies; everything
  // else is strictly worse for whoever plays it
  s::vector<double> m(N * N, 0.);
  for (int a = 0; a < N; ++a)
    for (int b = 0; b < N; ++b){
      if (a < 2 and b < 2) m[a * N + b] = a == b ? 1. : -1.;
      else if (a < 2)      m[a * N + b] = 1.;   // column b >= 2 loses for player 1
      else if (b < 2)      m[a * N + b] = -1.;  // row a >= 2 loses for player 0
      else                 m[a * N + b] = 0.;
    }
  s::vector<double> x, y;
  double v;
  Book::solve(m, 20000, x, y, v);
  EXPECT_NEAR(x[0], 0.5, 0.02);
  EXPECT_NEAR(x[1], 0.5, 0.02);
  EXPECT_NEAR(y[0], 0.5, 0.02);
  EXPECT_NEAR(y[1], 0.5, 0.02);
  EXPECT_NEAR(v, 0., 0.02);
}

TEST(CardJanggiOpeningBook, ReadsOpeningOrders){
  Game g;
  play_order(g, 37);
  play_order(g, 101);
  s::vector<int16_t> actions;
  Game replay;
  // record the actions through a fresh game to get them as a trajectory would
  for (int o : {37, 101}){
    auto ord = Game::Inner::decode_order(o);
    for (int i = 0; i < Game::PICKS; ++i) actions.push_back((int16_t)(Game::FIRST_CARD + ord[i]));
  }
  int a = -1, b = -1;
  ASSERT_TRUE(Book::opening_orders<Game>(actions, a, b));
  EXPECT_EQ(a, 37);
  EXPECT_EQ(b, 101);
  // player 0's order really is order 37, and player 1's its first four cards
  EXPECT_EQ(Game::Inner::encode_order(g.game().order(0)), 37);
  auto o1 = g.game().order(1);
  EXPECT_EQ(g.game().order_size(1), 4);
  auto d = Game::Inner::decode_order(101);
  for (int i = 0; i < 4; ++i) EXPECT_EQ(o1[i], d[i]);
  actions.resize(6);
  EXPECT_FALSE(Book::opening_orders<Game>(actions, a, b));
}

TEST(CardJanggiOpeningBook, PickDistributionFollowsTheStrategy){
  Book book;
  s::vector<double> p0(N, 0.), p1(N, 1. / N);
  p0[37] = 0.75;
  p0[38] = 0.25;
  book.set_strategies(p0, p1);
  auto o37 = Game::Inner::decode_order(37), o38 = Game::Inner::decode_order(38);
  int8_t picks[5] = {-1, -1, -1, -1, -1};
  // walk order 37's picks: each step puts all weight on its next card, unless
  // 37 and 38 differ there
  bool both = true;  // order 38 still matches the picks
  for (int i = 0; i < 4; ++i){
    auto d = book.pick_distribution(0, picks, i, 0.);
    double total = 0.;
    for (double v : d) total += v;
    EXPECT_NEAR(total, 1., 1e-9);
    if (not both or o37[i] == o38[i]) EXPECT_NEAR(d[o37[i]], 1., 1e-9);
    else {
      EXPECT_NEAR(d[o37[i]], 0.75, 1e-9);
      EXPECT_NEAR(d[o38[i]], 0.25, 1e-9);
      both = false;
    }
    picks[i] = o37[i];
  }
  // full exploration: uniform over the cards not picked yet
  int8_t two[5] = {o37[0], o37[1], -1, -1, -1};
  auto u = book.pick_distribution(0, two, 2, 1.);
  EXPECT_EQ(u[o37[0]], 0.);
  EXPECT_EQ(u[o37[1]], 0.);
  for (int k = 0; k < 5; ++k)
    if (k != o37[0] and k != o37[1]) EXPECT_NEAR(u[k], 1. / 3, 1e-9);
  // a prefix without equilibrium weight falls back to uniform
  int8_t other[5] = {(int8_t)((o37[0] + 1) % 5), -1, -1, -1, -1};
  if (other[0] != o38[0]){
    auto f = book.pick_distribution(0, other, 1, 0.);
    EXPECT_NEAR(f[other[0]], 0., 1e-12);
    for (int k = 0; k < 5; ++k)
      if (k != other[0]) EXPECT_NEAR(f[k], 0.25, 1e-9);
  }
}

TEST(CardJanggiOpeningBook, LearnsAPlantedBestResponse){
  // player 1 order 5 beats every player 0 order, all else is even: the
  // equilibrium puts player 1 on order 5
  Book::Config cfg;
  cfg.update_games = 1;
  cfg.decay = 1.;
  Book book(cfg);
  // mt19937_64's output is fixed by the standard but std::uniform_*_distribution
  // is not (libc++ and libstdc++ draw differently), so map the raw output by
  // hand to get the same games, and the same result, on every platform
  s::mt19937_64 rng(3);
  auto o = [](s::mt19937_64& g){ return (int)(g() % N); };  // bias of 2^64 mod 120 is negligible
  auto uniform01 = [](s::mt19937_64& g){ return (double)(g() >> 11) * 0x1.0p-53; };
  for (int i = 0; i < 200000; ++i){
    int a = o(rng), b = o(rng);
    double p0win = b == 5 ? 0.1 : 0.5;
    int res = uniform01(rng) < p0win ? 1 : -1;
    book.add(a, b, res);
  }
  for (int i = 0; i < 400; ++i){
    int a = o(rng);
    book.add(a, 5, -1);
  }
  book.update();
  auto y = book.strategy(1);
  // ~14 games a cell leave noise the equilibrium exploits: over seeds y[5]
  // ranges 0.64..1 (0.88 here) with the rest on one or two lucky orders, so
  // ask that order 5 dominates rather than that it is played almost purely
  EXPECT_GT(y[5], 0.6);
  for (int b = 0; b < N; ++b)
    if (b != 5) EXPECT_LT(y[b], y[5]) << "order " << b;
  EXPECT_LT(book.value(), -0.25);  // cells shrink toward the sibling order (prefix prior)
}

TEST(CardJanggiOpeningBook, SearchPlaysTheBookOnlyInTheOpening){
  auto book = s::make_shared<Book>();
  s::vector<double> p0(N, 0.), p1(N, 0.);
  p0[37] = 1.;
  p1[101] = 1.;
  book->set_strategies(p0, p1);
  auto inner = s::make_unique<CountingSearch>();
  CountingSearch* counter = inner.get();
  r::CardJanggiBookSearch<Game> search(s::move(inner), book, 7);
  Game g;
  r::InferenceRequests req;
  for (int o : {37, 101}){
    auto ord = Game::Inner::decode_order(o);
    for (int i = 0; i < Game::PICKS; ++i){
      search.start(g, 64, false);
      EXPECT_FALSE(search.step(req));
      EXPECT_TRUE(search.finished());
      r::SearchResult res = search.result(0.f);
      EXPECT_EQ(res.simulations, 0);
      EXPECT_EQ(res.action, Game::FIRST_CARD + ord[i]);
      ASSERT_EQ((int)res.policy.size(), Game::NUM_ACTIONS);
      EXPECT_NEAR(res.policy[Game::FIRST_CARD + ord[i]], 1.f, 1e-6);
      g.apply(res.action);
    }
  }
  EXPECT_EQ(counter->starts, 0);
  EXPECT_FALSE(g.game().opening());
  search.start(g, 64, false);
  EXPECT_EQ(counter->starts, 1);
  EXPECT_EQ(search.result(0.f).action, 123);
}

TEST(CardJanggiOpeningBook, SavesAndLoads){
  rlbg::test::TempDir dir;
  Book::Config cfg;
  cfg.update_games = 1;
  Book book(cfg);
  for (int i = 0; i < 1000; ++i) book.add(i % N, (i * 7) % N, i % 3 == 0 ? 1 : -1);
  book.update();
  book.save(dir.str());
  Book copy(cfg);
  ASSERT_TRUE(copy.load_table(dir.str()));
  EXPECT_NEAR(copy.games(), book.games(), 1e-9);
  Book play;
  play.load_strategies((dir / "opening_book.csv").string());
  auto a = book.strategy(0), b = play.strategy(0);
  for (int i = 0; i < N; ++i) EXPECT_NEAR(a[i], b[i], 1e-5);
  EXPECT_NEAR(play.value(), book.value(), 1e-4);
}

TEST(CardJanggiOpeningBook, SmoothsSuccessiveSolutions){
  Book::Config cfg;
  cfg.update_games = 1;
  cfg.decay = 0.;    // each solve sees only the games since the last one
  cfg.smooth = 0.5;
  Book book(cfg);
  // first table: player 1 order 5 wins everything; second: order 9 does
  for (int planted : {5, 9}){
    for (int a = 0; a < N; ++a)
      for (int b = 0; b < N; ++b) book.add(a, b, b == planted ? -1 : 1);
    book.update();
  }
  auto y = book.strategy(1);
  EXPECT_NEAR(y[5], 0.5, 0.05);
  EXPECT_NEAR(y[9], 0.5, 0.05);
}

TEST(CardJanggiOpeningBook, ExploresBestResponses){
  // player 1 order 5 beats everything: with br_share 1, exploration of
  // player 1 draws only from its best responses, which include order 5
  Book::Config cfg;
  cfg.update_games = 1;
  cfg.br_share = 1.;
  cfg.br_orders = 1;
  cfg.pessimism = 1.;
  Book book(cfg);
  for (int a = 0; a < N; ++a)
    for (int b = 0; b < N; ++b)
      for (int i = 0; i < 4; ++i) book.add(a, b, b == 5 ? -1 : (i % 2 ? 1 : -1));
  book.update();
  auto ord = Game::Inner::decode_order(5);
  int8_t picks[5] = {-1, -1, -1, -1, -1};
  for (int i = 0; i < 4; ++i){
    auto d = book.pick_distribution(1, picks, i, 1.);
    EXPECT_NEAR(d[ord[i]], 1., 1e-9);
    picks[i] = ord[i];
  }
  EXPECT_GT(book.strategy(1)[5], 0.9);
}

TEST(CardJanggiOpeningBook, BeliefDrawsTheOpponentOpeningFromTheBook){
  auto book = s::make_shared<Book>();
  s::vector<double> p0(N, 1. / N), p1(N, 0.);
  p1[101] = 1.;  // player 1 always plays order 101
  book->set_strategies(p0, p1);
  r::CardJanggiBookSearch<Game> search(s::make_unique<CountingSearch>(), book, 11);
  auto o100 = Game::Inner::decode_order(100), o101 = Game::Inner::decode_order(101);
  ASSERT_EQ(o100[0], o101[0]);  // same front card, so 101 agrees with what player 0 sees
  Game g;
  play_order(g, 37);
  play_order(g, 100);
  ASSERT_EQ(g.to_play(), 0);
  for (int rep = 0; rep < 20; ++rep){
    Game st = search.belief_state(g);
    for (int i = 0; i < 4; ++i) EXPECT_EQ(st.game().order(1)[i], o101[i]);
    EXPECT_EQ(Game::Inner::encode_order(st.game().order(0)), 37);  // own cards untouched
  }
  // an opponent order the book never plays: back to the uniform redrawing
  s::vector<double> other(N, 0.);
  int far = -1;
  for (int o = 0; o < N and far < 0; ++o)
    if (Game::Inner::decode_order(o)[0] != o100[0]) far = o;
  other[far] = 1.;
  book->set_strategies(p0, other);
  Game st = search.belief_state(g);
  EXPECT_EQ(st.game().order(1)[0], o100[0]);
}

TEST(CardJanggiOpeningBook, BeliefDrawsEachDeterminizationOfAnEnsemble){
  auto book = s::make_shared<Book>();
  s::vector<double> p0(N, 1. / N), p1(N, 0.);
  p1[101] = 1.;
  book->set_strategies(p0, p1);
  r::CardJanggiEncoder<> enc;
  s::vector<s::unique_ptr<r::Search<Game>>> parts;
  for (int i = 0; i < 3; ++i) parts.push_back(s::make_unique<r::MCGS<Game>>(&enc, 8, r::MCGSConfig{}, i));
  auto ens = s::make_unique<r::EnsembleSearch<Game>>(s::move(parts));
  auto* raw = ens.get();
  r::CardJanggiBookSearch<Game> search(s::move(ens), book, 11, true);
  ASSERT_TRUE(raw->mRootMap);
  Game g;
  play_order(g, 37);
  play_order(g, 100);
  auto o101 = Game::Inner::decode_order(101);
  Game st = raw->mRootMap(g);
  for (int i = 0; i < 4; ++i) EXPECT_EQ(st.game().order(1)[i], o101[i]);
  // without belief the ensemble keeps its own uniform redrawing
  s::vector<s::unique_ptr<r::Search<Game>>> plain;
  plain.push_back(s::make_unique<r::MCGS<Game>>(&enc, 8, r::MCGSConfig{}, 5));
  auto ens2 = s::make_unique<r::EnsembleSearch<Game>>(s::move(plain));
  auto* raw2 = ens2.get();
  r::CardJanggiBookSearch<Game> search2(s::move(ens2), book, 11, false);
  EXPECT_FALSE(raw2->mRootMap);
}
