// play Card Janggi against a MuZero model in the terminal: click a piece and
// then a square (or move the cursor with the arrow keys and press Enter), and
// set card orders by clicking the cards or with the keys 1 to 5. Built twice:
// card_janggi_muzero_torch_play runs a .pt model on LibTorch and
// card_janggi_muzero_mlx_play (RLBG_PLAY_MLX) a .safetensors model on MLX.
//
//   card_janggi_muzero_torch_play                  # you move first
//   card_janggi_muzero_mlx_play --side second --simulations 256 --root-draws 256
//
// The defaults are the strongest agent measured so far: network, opening book
// and search settings. It plays fair: its searches redraw the cards it cannot
// see (MCGS::start, CardJanggiBookSearch::belief_state), and the screen shows
// only what you may see of its order.
//
// The search runs on one worker thread that owns nothing of the game: it gets
// a copy and posts its actions to the UI thread, which alone touches the
// state. It is the same thread for every move because MLX keeps a stream (and
// its GPU queue) for each thread that ever used it.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <format>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>
#include <ftxui/component/app.hpp>
#include <ftxui/component/component.hpp>
#include <ftxui/component/event.hpp>
#include <ftxui/component/mouse.hpp>
#include <ftxui/dom/elements.hpp>
#include <ftxui/screen/terminal.hpp>

#include <card_janggi_muzero.h>

#include <encoder/card_janggi_encoder.h>
#ifdef RLBG_PLAY_MLX
#include <mlx/mlx.h>
#include <model/model_inference.h>
#include <model/transformer_muzero.h>
#else
#include <torch/torch.h>
#include <libtorch/model_inference.h>
#endif
#include <search/inference.h>
#include <search/mcgs.h>
#include <selfplay/card_janggi_opening_book.h>

namespace s = std;
namespace sf = std::filesystem;
namespace r = rlbg;
namespace fx = ftxui;

using Game = r::CardJanggiMuZero;
using Inner = Game::Inner;
using Clock = s::chrono::steady_clock;

namespace {

constexpr int ROWS = Inner::ROWS, COLS = Inner::COLS, CELLS = Inner::NUM_CELLS, CARDS = Inner::NUM_CARDS;
constexpr const char* CARD_MOVES[CARDS] = {"1 step straight", "knight's jump", "1 step any way", "1-2 diagonally", "exactly 2 straight"};

// the network on the framework this binary is built for
#ifdef RLBG_PLAY_MLX

namespace mx = mlx::core;

constexpr const char* MODEL_FILE = "data/card_janggi_refs/best_r28_step420000.safetensors";
constexpr const char* MODEL_HELP = "Model file (.safetensors) written by muzero_torch_to_mlx";
const s::vector<s::string> DEVICES = {"auto", "gpu", "cpu"};

s::unique_ptr<r::Inference> load_inference(const s::string& file, const s::string& device, int observation_size){
  mx::Device gpu(mx::Device::gpu);
  const bool available = mx::is_available(gpu);
  if (device == "gpu" and not available) throw s::runtime_error("MLX has no GPU here");
  const bool use_gpu = device != "cpu" and available;
  mx::set_default_device(use_gpu ? gpu : mx::Device(mx::Device::cpu));
  return s::make_unique<r::ModelInference>(r::load_model(file), observation_size, use_gpu ? mx::float16 : mx::float32);
}

#else

constexpr const char* MODEL_FILE = "data/card_janggi_refs/best_r28_step420000.pt";
constexpr const char* MODEL_HELP = "Model file (.pt) written by card_janggi_muzero_torch_train";
const s::vector<s::string> DEVICES = {"auto", "cuda", "cpu"};

s::unique_ptr<r::Inference> load_inference(const s::string& file, const s::string& device_name, int){
  torch::Device device = r::libtorch::parse_device(device_name);
  // an observing search never reads a latent back, so the pool only has to
  // hold the batch being written
  auto inference = s::make_unique<r::libtorch::ModelInference>(r::libtorch::load_model_config(file), device,
                                                               device.is_cuda() ? torch::kHalf : torch::kFloat, 2 * 4096);
  inference->load_weights(file);
  return inference;
}

#endif

struct Turn {
  s::vector<int>     actions;  // up to and including the last one before the human's turn
  s::optional<float> value;    // for the model, of its last searched action
};

// the model's play: network, search and opening book
struct Thinker {
  Thinker(const s::string& file, const s::string& book_file, const r::MCGSConfig& config, int simulations,
          double belief_uniform, uint64_t seed, const s::string& device)
  : mSimulations(simulations), mInference(load_inference(file, device, mEncoder.observation_size()))
  {
    if (mInference->observation_size() != mEncoder.observation_size() or mInference->num_actions() != Game::NUM_ACTIONS)
      throw s::invalid_argument(file + " is not a Card Janggi model");
    mSearch = s::make_unique<r::MCGS<Game>>(&mEncoder, mInference->latent_size(), config, seed);
    if (book_file.empty()) return;
    auto book = s::make_shared<r::CardJanggiOpeningBook>();
    book->load_strategies(book_file);
    auto search = s::make_unique<r::CardJanggiBookSearch<Game>>(s::move(mSearch), book, seed ^ 0x5bd1e995ULL, true);
    search->mBeliefUniform = belief_uniform;
    mSearch = s::move(search);
  }

  // plays until it is the other player's turn: a move is two actions, a card
  // order four. Empty when stopped; both functions are called between
  // evaluations
  s::optional<Turn> play(Game game, const s::function<bool()>& stopped, const s::function<void()>& on_tick){
    const int me = game.to_play();
    Turn turn;
    r::InferenceRequests requests;
    requests.observation_size = mInference->observation_size();
    requests.latent_size = mInference->latent_size();
    r::InferenceResults results;
    while (not game.is_terminal() and game.to_play() == me){
      mSearch->start(game, mSimulations, false);
      while (true){
        if (stopped()) return s::nullopt;
        on_tick();
        requests.clear();
        if (not mSearch->step(requests)) break;
        mInference->infer(requests, results);
        mSearch->receive(results);
      }
      r::SearchResult res = mSearch->result(0.f);
      if (res.simulations > 0) turn.value = res.root_value;
      game.apply(res.action);
      turn.actions.push_back(res.action);
    }
    return turn;
  }

protected:
  r::CardJanggiEncoder<>          mEncoder;
  int                             mSimulations;
  s::unique_ptr<r::Inference>     mInference;
  s::unique_ptr<r::Search<Game>>  mSearch;
};

// runs jobs one after the other on a single thread
struct Worker {
  Worker(): mThread([this]{ run(); }) {}
  // waits for the running job; one not started yet is dropped
  ~Worker(){
    {
      s::lock_guard<s::mutex> lock(mMutex);
      mQuit = true;
    }
    mWake.notify_one();
    mThread.join();
  }

  // replaces a job that has not started yet
  void post(s::function<void()> job){
    {
      s::lock_guard<s::mutex> lock(mMutex);
      mJob = s::move(job);
    }
    mWake.notify_one();
  }

protected:
  void run(){
    s::unique_lock<s::mutex> lock(mMutex);
    while (true){
      mWake.wait(lock, [this]{ return mQuit or mJob; });
      if (mQuit) return;
      s::function<void()> job = s::exchange(mJob, nullptr);
      lock.unlock();
      job();
      lock.lock();
    }
  }

  s::mutex               mMutex;
  s::condition_variable  mWake;
  s::function<void()>    mJob;
  bool                   mQuit = false;
  s::thread              mThread;  // last: starts once the rest is there
};

s::string cell_name(int cell){
  return s::format("{}{}", (char)('a' + cell % COLS), ROWS - cell / COLS);
}

bool has(uint32_t cells, int cell){ return (cells >> cell) & 1U; }

// the game as the UI thread sees it; everything needed to take a move back
struct Position {
  Game                                game;
  s::vector<s::pair<int, s::string>>  log;         // player, what they did
  int                                 last_from = -1, last_to = -1;
  s::optional<float>                  value;       // for the model
};

struct Table {
  Table(Thinker& thinker, fx::App& screen, int human)
  : mThinker(thinker), mScreen(screen), mHuman(human) {}

  fx::Component component(){
    auto ui = fx::Renderer([this]{ return render(); });
    return fx::CatchEvent(ui, [this](const fx::Event& e){ return on_event(e); });
  }

  void new_game(int human){
    stop();
    mHuman = human;
    mPos = Position{};
    mHistory.clear();
    advance();
  }

  // cancels a running search and drops a result already on its way
  void stop(){
    ++mTurn;
    mThinking = false;
  }

protected:
  const Inner& inner() const { return mPos.game.game(); }
  int model() const { return 1 - mHuman; }
  bool human_turn() const { return not mThinking and not inner().is_terminal() and inner().to_play() == mHuman; }
  bool ordering() const { return human_turn() and inner().phase() == Inner::Phase::Order; }
  bool moving() const { return human_turn() and inner().phase() == Inner::Phase::Move; }

  // applies one player's actions and records them
  void apply(const s::vector<int>& actions){
    for (int a : actions){
      const Inner before = inner();
      const int p = before.to_play();
      const Game::Step step = mPos.game.step();
      const int from = mPos.game.selected();
      mPos.game.apply(a);
      switch (step){
      case Game::Step::Order:
        if (mPos.game.picked() == 0) mPos.log.emplace_back(p, "sets a new card order");
        break;
      case Game::Step::Select:
        if (a == Game::PASS) mPos.log.emplace_back(p, s::format("{}: no move, passes", Inner::CARD_NAMES[before.front_card(p)]));
        break;
      case Game::Step::Move: {
        const int to = Game::absolute(p, a);
        s::string taken;
        if (has(before.pieces(1 - p), to)) taken = to == before.king(1 - p) ? " takes KING" : " takes pawn";
        mPos.log.emplace_back(p, s::format("{:<8} {}-{}{}", Inner::CARD_NAMES[before.front_card(p)], cell_name(from), cell_name(to), taken));
        mPos.last_from = from;
        mPos.last_to = to;
        break;
      }
      }
    }
  }

  // hands the turn to whoever has it
  void advance(){
    mSelected = -1;
    mPicks.clear();
    mNote.clear();
    if (inner().is_terminal() or inner().to_play() == mHuman) return;
    mThinking = true;
    // App::Post is the thread-safe way in; PostEvent is not
    mWorker.post([this, game = mPos.game, turn = ++mTurn]{
      auto stopped = [&]{ return turn != mTurn; };
      s::optional<Turn> result;
      s::string error;
      Clock::time_point last = Clock::now();
      try {
        result = mThinker.play(game, stopped, [&]{
          if (Clock::now() - last < s::chrono::milliseconds(100)) return;
          last = Clock::now();
          mScreen.Post(fx::Event::Custom);  // the spinner
        });
      } catch (const s::exception& e){
        error = e.what();
      }
      if (stopped()) return;
      mScreen.Post(fx::Closure([this, turn, result = s::move(result), error = s::move(error)]{
        if (turn != mTurn) return;
        mThinking = false;
        if (not result){
          mError = error.substr(0, error.find('\n'));
          return;
        }
        apply(result->actions);
        if (result->value) mPos.value = result->value;
        advance();
      }));
      mScreen.Post(fx::Event::Custom);  // a closure alone does not redraw
    });
  }

  void play_human(const s::vector<int>& actions){
    mHistory.push_back(mPos);
    apply(actions);
    advance();
  }

  void undo(){
    if (mHistory.empty()) return;
    stop();
    mError.clear();
    mPos = s::move(mHistory.back());
    mHistory.pop_back();
    advance();
  }

  // cell is a board cell
  void choose_cell(int cell){
    if (not moving()) return;
    mNote.clear();
    const int card = inner().front_card(mHuman);
    if (has(inner().pieces(mHuman), cell)){
      if (cell == mSelected)                               mSelected = -1;
      else if (inner().destinations(mHuman, card, cell))   mSelected = cell;
      else {
        mSelected = -1;
        mNote = s::format("The {} cannot move that piece", Inner::CARD_NAMES[card]);
      }
      return;
    }
    if (mSelected < 0){
      mNote = "Choose one of your pieces first";
      return;
    }
    if (not has(inner().destinations(mHuman, card, mSelected), cell)){
      mNote = s::format("The {} does not reach {} from {}", Inner::CARD_NAMES[card], cell_name(cell), cell_name(mSelected));
      return;
    }
    play_human({Game::relative(mHuman, mSelected), Game::relative(mHuman, cell)});
  }

  // adds a card to the order being set, or takes it back out
  void toggle_card(int card){
    if (not ordering()) return;
    mNote.clear();
    if (auto it = s::find(mPicks.begin(), mPicks.end(), card); it != mPicks.end()) mPicks.erase(it);
    else if ((int)mPicks.size() < Game::PICKS)                                     mPicks.push_back(card);
  }

  void confirm(){
    if (ordering()){
      if ((int)mPicks.size() < Game::PICKS){
        mNote = s::format("Pick {} more first", Game::PICKS - (int)mPicks.size());
        return;
      }
      s::vector<int> actions;
      for (int k : mPicks) actions.push_back(Game::FIRST_CARD + k);
      play_human(actions);
    }
    else if (moving() and not inner().can_move()) play_human({Game::PASS});
    else choose_cell(Game::absolute(mHuman, mCursor));
  }

  bool on_event(fx::Event e){
    if (e == fx::Event::Custom) return true;
    if (e.is_mouse()){
      const fx::Mouse& m = e.mouse();
      const bool click = m.button == fx::Mouse::Left and m.motion == fx::Mouse::Pressed;
      for (int v = 0; v < CELLS; ++v)
        if (mCellBoxes[v].Contain(m.x, m.y)){
          mCursor = v;
          if (click) choose_cell(Game::absolute(mHuman, v));
        }
      for (int k = 0; k < CARDS; ++k)
        if (click and mCardBoxes[k].Contain(m.x, m.y)) toggle_card(k);
      if (click and ordering() and mConfirmBox.Contain(m.x, m.y)) confirm();
      return true;
    }
    if (e == fx::Event::ArrowUp)    { mCursor = (mCursor + CELLS - COLS) % CELLS; return true; }
    if (e == fx::Event::ArrowDown)  { mCursor = (mCursor + COLS) % CELLS; return true; }
    if (e == fx::Event::ArrowLeft)  { mCursor = mCursor / COLS * COLS + (mCursor % COLS + COLS - 1) % COLS; return true; }
    if (e == fx::Event::ArrowRight) { mCursor = mCursor / COLS * COLS + (mCursor % COLS + 1) % COLS; return true; }
    if (e == fx::Event::Return or e == fx::Event::Character(' ')){ confirm(); return true; }
    if (e == fx::Event::Backspace){
      if (not mPicks.empty()) mPicks.pop_back();
      mSelected = -1;
      return true;
    }
    if (e == fx::Event::Character('u')){ undo(); return true; }
    if (e == fx::Event::Character('n')){ mError.clear(); new_game(mHuman); return true; }
    if (e == fx::Event::Character('s')){ mError.clear(); new_game(1 - mHuman); return true; }
    if (e == fx::Event::Character('t')){ mShowThreats = not mShowThreats; return true; }
    if (e == fx::Event::Character('e')){ mShowValue = not mShowValue; return true; }
    if (e == fx::Event::Character('q') or e == fx::Event::Escape){ mScreen.Exit(); return true; }
    for (int k = 0; k < CARDS; ++k)
      if (e == fx::Event::Character((char)('1' + k))){ toggle_card(k); return true; }
    return false;
  }

  fx::Color player_color(int player) const { return player == mHuman ? fx::Color::RGB(40, 100, 210) : fx::Color::RGB(190, 45, 45); }

  fx::Element render_cell(int view) const {
    const int cell = Game::absolute(mHuman, view);
    const Inner& g = inner();
    int owner = has(g.pieces(0), cell) ? 0 : has(g.pieces(1), cell) ? 1 : -1;
    const bool target = mSelected >= 0 and has(g.destinations(mHuman, g.front_card(mHuman), mSelected), cell);

    fx::Color back = (view / COLS + view % COLS) % 2 ? fx::Color::RGB(58, 58, 64) : fx::Color::RGB(44, 44, 50);
    if (cell == mPos.last_from or cell == mPos.last_to) back = fx::Color::RGB(96, 88, 40);
    if (target)                                         back = fx::Color::RGB(40, 120, 60);
    if (cell == mSelected)                              back = fx::Color::RGB(60, 170, 90);
    if (view == mCursor and moving())                   back = fx::Color::RGB(170, 170, 90);

    s::string label;
    if (owner >= 0)                                             label = cell == g.king(owner) ? "KING" : "pawn";
    else if (cell == Inner::KING_START[0] or cell == Inner::KING_START[1]) label = "goal";
    else if (target)                                            label = "•";
    bool threat = false;
    if (mShowThreats and not g.is_terminal() and g.front_revealed() and g.front_card(model()) >= 0)
      for (int from = 0; from < CELLS; ++from)
        threat |= has(g.pieces(model()), from) and has(g.destinations(model(), g.front_card(model()), from), cell);

    fx::Element inside = fx::vbox({
      fx::text(threat ? "!" : " ") | fx::color(fx::Color::RGB(255, 170, 60)) | fx::bold,
      fx::text(label) | fx::hcenter,
      fx::text(" "),
    }) | fx::size(fx::WIDTH, fx::EQUAL, 5);
    if (owner >= 0) inside = inside | fx::color(fx::Color::White) | fx::bold | fx::bgcolor(player_color(owner));
    else if (label == "goal")
      inside = inside | fx::color(cell == Inner::KING_START[model()] ? fx::Color::RGB(240, 120, 120) : fx::Color::RGB(130, 170, 250));
    return fx::hbox({fx::text(" "), inside, fx::text(" ")}) | fx::bgcolor(back);
  }

  fx::Element render_board(){
    fx::Elements header{fx::text("  ")};
    for (int c = 0; c < COLS; ++c)
      header.push_back(fx::text(s::format("   {}   ", cell_name(Game::absolute(mHuman, c))[0])) | fx::dim);
    fx::Elements rows{fx::hbox(s::move(header))};
    for (int row = 0; row < ROWS; ++row){
      fx::Elements cells{fx::vbox({fx::text(""), fx::text(s::format("{} ", cell_name(Game::absolute(mHuman, row * COLS))[1])) | fx::dim})};
      for (int c = 0; c < COLS; ++c) cells.push_back(render_cell(row * COLS + c) | fx::reflect(mCellBoxes[row * COLS + c]));
      rows.push_back(fx::hbox(s::move(cells)));
    }
    return fx::vbox(s::move(rows));
  }

  // a player's order: played cards dim, the front card in brackets, and the
  // model's cards behind it hidden until the game is over
  fx::Element render_order(int player) const {
    const Inner& g = inner();
    if (g.order_size(player) == 0) return fx::text("  no order set yet") | fx::dim;
    const int shown = g.order_size(player) - (player == mHuman or g.is_terminal() ? 0 : g.hidden_cards(player));
    fx::Elements cards;
    for (int i = 0; i < g.order_size(player); ++i){
      s::string name = i < shown ? Inner::CARD_NAMES[g.order(player)[i]] : "?";
      if (i < g.cards_played(player))       cards.push_back(fx::text(" " + name) | fx::dim | fx::strikethrough);
      else if (i == g.cards_played(player)) cards.push_back(fx::text(" [" + name + "]") | fx::bold);
      else                                  cards.push_back(fx::text(" " + name));
    }
    return fx::hbox(s::move(cards));
  }

  // which cards the model's hidden ones can be
  s::string hidden_text() const {
    const Inner& g = inner();
    const int p = model(), hidden = g.hidden_cards(p), shown = g.order_size(p) - hidden;
    if (g.is_terminal() or hidden <= 0) return "";
    s::string out = s::format("  {} hidden of:", hidden);
    for (int k = 0; k < CARDS; ++k){
      bool seen = false;
      for (int i = 0; i < shown; ++i) seen |= g.order(p)[i] == k;
      if (not seen) out += s::format(" {}", s::string(Inner::CARD_NAMES[k]).substr(0, 4));
    }
    return out;
  }

  // the five cards with what they do; also where orders are set
  fx::Element render_cards(){
    s::vector<int> picks = mPicks;
    // the fifth card of an order of five is the one left
    if ((int)picks.size() == Game::PICKS and inner().order_length(mHuman) == CARDS)
      for (int k = 0; k < CARDS; ++k)
        if (s::find(mPicks.begin(), mPicks.end(), k) == mPicks.end()) picks.push_back(k);
    fx::Elements rows;
    for (int k = 0; k < CARDS; ++k){
      auto it = s::find(picks.begin(), picks.end(), k);
      s::string place = ordering() ? it == picks.end() ? "[ ]" : s::format("[{}]", it - picks.begin() + 1) : "   ";
      fx::Element row = fx::text(s::format("{} {} {:<9}{}", place, k + 1, Inner::CARD_NAMES[k], CARD_MOVES[k]));
      if (it != picks.end())     row = row | fx::bold | fx::color(fx::Color::RGB(120, 210, 140));
      else if (not ordering())   row = row | fx::dim;
      rows.push_back(row | fx::reflect(mCardBoxes[k]));
    }
    return fx::vbox(s::move(rows));
  }

  s::string status() const {
    const Inner& g = inner();
    if (g.is_terminal()){
      if (g.winner() < 0) return s::format("Draw after {} moves", g.plies());
      const bool king = not has(g.pieces(1 - g.winner()), g.king(1 - g.winner()));
      return s::format("{} by {}", g.winner() == mHuman ? "YOU WIN" : "The model wins",
                       king ? "taking the king" : "reaching the goal");
    }
    if (not mError.empty()) return "The model failed: " + mError;
    if (not mNote.empty())  return mNote;
    if (mThinking)          return "";
    if (ordering()){
      if ((int)mPicks.size() == Game::PICKS) return "Enter or click here to confirm, Backspace to change";
      return s::format("Set your order of {} cards, first card first (keys 1-5 or click)", g.order_length(mHuman));
    }
    if (not g.can_move()) return "No piece can use your card: Enter to pass";
    const char* card = Inner::CARD_NAMES[g.front_card(mHuman)];
    return mSelected < 0 ? s::format("Your move with the {}: choose a piece", card) : s::format("Move {} with the {} to a green square", cell_name(mSelected), card);
  }

  fx::Element render_panel(){
    const Inner& g = inner();
    auto name = [&](int p){
      return fx::text(s::format("{} ({})", p == mHuman ? "You" : "Model", p == 0 ? "first" : "second")) | fx::bold | fx::color(player_color(p));
    };
    fx::Element title = fx::hbox({fx::text("Card Janggi") | fx::bold, fx::filler(), fx::text(s::format("move {}", g.plies())) | fx::dim});
    if (mShowValue)
      title = fx::hbox({fx::text("Card Janggi") | fx::bold, fx::filler(),
                        fx::text(mPos.value ? s::format("model's chances {:.0f}%", 50.f * (*mPos.value + 1.f)) : "model's chances -")});

    fx::Element state = fx::paragraph(status());
    if (g.is_terminal()) state = fx::vbox({fx::text(status()) | fx::bold, fx::text("n: new game, s: swap sides")});
    if (mThinking) state = fx::hbox({fx::spinner(2, (size_t)(Clock::now().time_since_epoch() / s::chrono::milliseconds(100))), fx::text(" The model is thinking")});

    // the newest moves, as many as the terminal has room for
    const size_t room = (size_t)s::clamp(fx::Terminal::Size().dimy - 21, 3, 14);
    fx::Elements log;
    for (size_t i = mPos.log.size() > room ? mPos.log.size() - room : 0; i < mPos.log.size(); ++i)
      log.push_back(fx::hbox({fx::text(mPos.log[i].first == mHuman ? "You   " : "Model ") | fx::color(player_color(mPos.log[i].first)),
                              fx::text(mPos.log[i].second)}));

    return fx::vbox({
      title,
      name(model()), render_order(model()), fx::text(hidden_text()) | fx::dim,
      name(mHuman), render_order(mHuman),
      fx::separator(),
      render_cards(),
      fx::separator(),
      state | fx::size(fx::HEIGHT, fx::EQUAL, 2) | fx::reflect(mConfirmBox),
      fx::separator(),
      fx::vbox(s::move(log)) | fx::size(fx::HEIGHT, fx::EQUAL, (int)room),
    }) | fx::size(fx::WIDTH, fx::EQUAL, 39);
  }

  fx::Element render(){
    return fx::vbox({
      fx::hbox({fx::vbox({render_board(), fx::filler()}) | fx::border, render_panel() | fx::border}),
      fx::text(" arrows/Enter/mouse  u undo  n new  s swap sides  t threats  e eval  q quit") | fx::dim,
    }) | fx::center;
  }

  Thinker&             mThinker;
  fx::App&             mScreen;
  int                  mHuman;             // 0 moves first
  Position             mPos;
  s::vector<Position>  mHistory;           // before each decision of the human
  int                  mCursor = 27;       // cell as seen by the human
  int                  mSelected = -1;     // board cell
  s::vector<int>       mPicks;             // of the order being set
  s::string            mNote, mError;
  bool                 mShowThreats = false;
  bool                 mShowValue = false; // off: it hints at the hidden cards
  bool                 mThinking = false;
  s::atomic<uint64_t>  mTurn{0};           // numbers the searches; one of an older number stops
  s::array<fx::Box, CELLS> mCellBoxes{};
  s::array<fx::Box, CARDS> mCardBoxes{};
  fx::Box              mConfirmBox{};
  Worker               mWorker;            // last: ends before the rest goes
};

} // namespace

int main(int argc, char** argv){
  s::string model = MODEL_FILE;
  s::string book = "data/card_janggi_refs/books/avg_defg.csv";
  s::string side = "first";
  s::string device_name = "auto";
  int simulations = 512;
  double belief_uniform = 0.;
  uint64_t seed = s::random_device{}();
  r::MCGSConfig config;
  config.observe = true;
  config.root_draws = 512;
  config.solve_plies = 8;
  config.root_solves = 32;
  config.root_solve_plies = 8;

  CLI::App app{"Play Card Janggi against a MuZero model"};
  app.add_option("-m,--model", model, MODEL_HELP)->capture_default_str();
  app.add_option("--opening-book", book, "Opening orders the model plays and expects (CardJanggiOpeningBook); \"\" for none")->capture_default_str();
  app.add_option("--side", side, "Your side: first, second or random")->check(CLI::IsMember({"first", "second", "random"}))->capture_default_str();
  app.add_option("-s,--simulations", simulations, "Search budget per action; a move is two actions")->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--root-draws", config.root_draws, "Guesses of your hidden cards per search (MCGSConfig::root_draws)")
    ->check(CLI::PositiveNumber)->capture_default_str();
  app.add_option("--solve-plies", config.solve_plies, "Exact solver depth at every search node, 0 for off")->check(CLI::NonNegativeNumber)->capture_default_str();
  app.add_option("--root-solves", config.root_solves, "Guesses of your hidden cards the solver tries on every root action, 0 for off")
    ->check(CLI::NonNegativeNumber)->capture_default_str();
  app.add_option("--root-solve-plies", config.root_solve_plies, "Solver depth of --root-solves, 0 for --solve-plies")
    ->check(CLI::NonNegativeNumber)->capture_default_str();
  app.add_option("--belief-uniform", belief_uniform, "How far the model doubts that you open by its book: share of uniform orders in its guesses")
    ->check(CLI::Range(0., 1.))->capture_default_str();
  app.add_option("--seed", seed, "Seeds the model's play (default: random)");
  app.add_option("--device", device_name, "Where the network runs")->check(CLI::IsMember(DEVICES))->capture_default_str();
  CLI11_PARSE(app, argc, argv);

  for (const s::string& file : {model, book})
    if (not file.empty() and not sf::exists(file)){
      s::cerr << file << " not found; run from the repository root, or pass --model and --opening-book" << s::endl;
      return 1;
    }
  s::cout << "loading " << model << " ..." << s::endl;
  s::optional<Thinker> thinker;
  try {
    thinker.emplace(model, book, config, simulations, belief_uniform, seed, device_name);
  } catch (const s::exception& e){
    s::cerr << "cannot load the model: " << e.what() << s::endl;
    return 1;
  }

  auto screen = fx::App::Fullscreen();
  int human = side == "first" ? 0 : side == "second" ? 1 : (int)(s::random_device{}() & 1U);
  Table table(*thinker, screen, human);
  table.new_game(human);
  screen.Loop(table.component());
  table.stop();
  return 0;
}
