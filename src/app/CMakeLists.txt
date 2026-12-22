# play connectx against minimax
add_executable(connectx_minimax connectx_minimax.cpp)

set_property(TARGET connectx_minimax PROPERTY CXX_STANDARD 26)

target_link_libraries(connectx_minimax util game
  ftxui::component)  # brings ftxui::dom and ftxui::screen

# play connectx against mcgs
add_executable(connectx_mcgs connectx_mcgs.cpp)

set_property(TARGET connectx_mcgs PROPERTY CXX_STANDARD 26)

target_link_libraries(connectx_mcgs util game
  ftxui::component)  # brings ftxui::dom and ftxui::screen

# connectx minimax self play
add_executable(connectx_minimax_selfplay connectx_minimax_selfplay.cpp)

set_property(TARGET connectx_minimax_selfplay PROPERTY CXX_STANDARD 26)

target_link_libraries(connectx_minimax_selfplay util)
target_link_libraries(connectx_minimax_selfplay game)

# play othello against mcgs
add_executable(othello_mcgs othello_mcgs.cpp)

set_property(TARGET othello_mcgs PROPERTY CXX_STANDARD 26)

target_link_libraries(othello_mcgs util game
  ftxui::component)  # brings ftxui::dom and ftxui::screen

# othello mcgs self play
add_executable(othello_mcgs_selfplay othello_mcgs_selfplay.cpp)

set_property(TARGET othello_mcgs_selfplay PROPERTY CXX_STANDARD 26)

target_link_libraries(othello_mcgs_selfplay util)
target_link_libraries(othello_mcgs_selfplay game)

# human vs human connectx simulator
add_executable(connectx_simulator connectx_simulator.cpp)

set_property(TARGET connectx_simulator PROPERTY CXX_STANDARD 26)

target_link_libraries(connectx_simulator util game
  ftxui::component)  # brings ftxui::dom and ftxui::screen

# human vs human othello simulator
add_executable(othello_simulator othello_simulator.cpp)

set_property(TARGET othello_simulator PROPERTY CXX_STANDARD 26)

target_link_libraries(othello_simulator util game
  ftxui::component)  # brings ftxui::dom and ftxui::screen

# report the available ML backend and device
if(TARGET rlbg_torch)
  add_executable(torch_info torch_info.cpp)

  set_property(TARGET torch_info PROPERTY CXX_STANDARD 26)

  target_link_libraries(torch_info rlbg_torch)
endif()

if(TARGET rlbg_mlx)
  add_executable(mlx_info mlx_info.cpp)

  set_property(TARGET mlx_info PROPERTY CXX_STANDARD 26)

  target_link_libraries(mlx_info rlbg_mlx)
endif()

# MuZero self-play training for othello
if(TARGET training)
  add_executable(othello_mcgs_selfplay_train othello_mcgs_selfplay_train.cpp)

  set_property(TARGET othello_mcgs_selfplay_train PROPERTY CXX_STANDARD 26)

  target_link_libraries(othello_mcgs_selfplay_train training CLI11::CLI11)
endif()

# MuZero self-play training, arena and play for othello on LibTorch
if(TARGET rlbg_libtorch)
  add_executable(othello_muzero_torch_train othello_muzero_torch_train.cpp)

  set_property(TARGET othello_muzero_torch_train PROPERTY CXX_STANDARD 26)

  target_link_libraries(othello_muzero_torch_train rlbg_libtorch CLI11::CLI11)
endif()

# MuZero self-play training for Wall Go v1 on LibTorch
if(TARGET rlbg_libtorch)
  add_executable(wall_go_v1_muzero_torch_train wall_go_v1_muzero_torch_train.cpp)

  set_property(TARGET wall_go_v1_muzero_torch_train PROPERTY CXX_STANDARD 26)

  target_link_libraries(wall_go_v1_muzero_torch_train rlbg_libtorch CLI11::CLI11)
endif()

# MuZero self-play training for 2 player Wall Go v2 on LibTorch
if(TARGET rlbg_libtorch)
  add_executable(wall_go_v2_muzero_torch_train wall_go_v2_muzero_torch_train.cpp)

  set_property(TARGET wall_go_v2_muzero_torch_train PROPERTY CXX_STANDARD 26)

  target_link_libraries(wall_go_v2_muzero_torch_train rlbg_libtorch CLI11::CLI11)
endif()

# MuZero self-play training for Card Janggi on LibTorch
if(TARGET rlbg_libtorch)
  add_executable(card_janggi_muzero_torch_train card_janggi_muzero_torch_train.cpp)

  set_property(TARGET card_janggi_muzero_torch_train PROPERTY CXX_STANDARD 26)

  target_link_libraries(card_janggi_muzero_torch_train rlbg_libtorch CLI11::CLI11)
endif()

# plays Card Janggi MuZero models against baselines and each other
if(TARGET rlbg_libtorch)
  add_executable(card_janggi_muzero_torch_arena card_janggi_muzero_torch_arena.cpp)

  set_property(TARGET card_janggi_muzero_torch_arena PROPERTY CXX_STANDARD 26)

  target_link_libraries(card_janggi_muzero_torch_arena rlbg_libtorch CLI11::CLI11)
endif()

# play Card Janggi against a MuZero model in the terminal, on LibTorch and on MLX
if(TARGET rlbg_libtorch)
  add_executable(card_janggi_muzero_torch_play card_janggi_muzero_play.cpp)

  set_property(TARGET card_janggi_muzero_torch_play PROPERTY CXX_STANDARD 26)

  target_link_libraries(card_janggi_muzero_torch_play rlbg_libtorch CLI11::CLI11
    ftxui::component)  # brings ftxui::dom and ftxui::screen
endif()

if(TARGET selfplay)
  add_executable(card_janggi_muzero_mlx_play card_janggi_muzero_play.cpp)

  set_property(TARGET card_janggi_muzero_mlx_play PROPERTY CXX_STANDARD 26)

  target_compile_definitions(card_janggi_muzero_mlx_play PRIVATE RLBG_PLAY_MLX)

  target_link_libraries(card_janggi_muzero_mlx_play selfplay CLI11::CLI11
    ftxui::component)  # brings ftxui::dom and ftxui::screen
endif()

# convert a LibTorch MuZero model to an MLX .safetensors file
if(TARGET rlbg_libtorch)
  add_executable(muzero_torch_to_mlx muzero_torch_to_mlx.cpp)

  set_property(TARGET muzero_torch_to_mlx PROPERTY CXX_STANDARD 26)

  target_link_libraries(muzero_torch_to_mlx rlbg_libtorch CLI11::CLI11)
endif()

# MuZero self-play training for chess on LibTorch
if(TARGET rlbg_libtorch)
  add_executable(chess_muzero_torch_train chess_muzero_torch_train.cpp)

  set_property(TARGET chess_muzero_torch_train PROPERTY CXX_STANDARD 26)

  target_link_libraries(chess_muzero_torch_train rlbg_libtorch CLI11::CLI11)
endif()

if(TARGET rlbg_libtorch)
  add_executable(othello_muzero_torch_bench othello_muzero_torch_bench.cpp)

  set_property(TARGET othello_muzero_torch_bench PROPERTY CXX_STANDARD 26)

  target_link_libraries(othello_muzero_torch_bench rlbg_libtorch CLI11::CLI11)
endif()

if(TARGET rlbg_libtorch)
  add_executable(othello_muzero_torch_arena othello_muzero_torch_arena.cpp)

  set_property(TARGET othello_muzero_torch_arena PROPERTY CXX_STANDARD 26)

  target_link_libraries(othello_muzero_torch_arena rlbg_libtorch CLI11::CLI11)
endif()

if(TARGET rlbg_libtorch)
  add_executable(othello_muzero_torch_play othello_muzero_torch_play.cpp)

  set_property(TARGET othello_muzero_torch_play PROPERTY CXX_STANDARD 26)

  target_link_libraries(othello_muzero_torch_play rlbg_libtorch CLI11::CLI11
    ftxui::component)  # brings ftxui::dom and ftxui::screen
endif()

# chess perft and random self-play benchmark
add_executable(chess_perft chess_perft.cpp)

set_property(TARGET chess_perft PROPERTY CXX_STANDARD 26)

target_link_libraries(chess_perft util game CLI11::CLI11)

# Wall Go v2 random game benchmark for 2 to 4 players
add_executable(wall_go_v2_bench wall_go_v2_bench.cpp)

set_property(TARGET wall_go_v2_bench PROPERTY CXX_STANDARD 26)

target_link_libraries(wall_go_v2_bench util game CLI11::CLI11)

# Card Janggi random game benchmark
add_executable(card_janggi_bench card_janggi_bench.cpp)

set_property(TARGET card_janggi_bench PROPERTY CXX_STANDARD 26)

target_link_libraries(card_janggi_bench util game CLI11::CLI11)

# deepen a LibTorch MuZero model with identity initialized blocks
if(TARGET rlbg_libtorch)
  add_executable(muzero_torch_grow muzero_torch_grow.cpp)

  set_property(TARGET muzero_torch_grow PROPERTY CXX_STANDARD 26)

  target_link_libraries(muzero_torch_grow rlbg_libtorch CLI11::CLI11)
endif()

# compare network structures by supervised training on recorded Card Janggi games
if(TARGET rlbg_libtorch)
  add_executable(card_janggi_net_lab card_janggi_net_lab.cpp)

  set_property(TARGET card_janggi_net_lab PROPERTY CXX_STANDARD 26)

  target_link_libraries(card_janggi_net_lab rlbg_libtorch CLI11::CLI11)
endif()

# average the weights of LibTorch MuZero snapshots of one run
if(TARGET rlbg_libtorch)
  add_executable(muzero_torch_average muzero_torch_average.cpp)

  set_property(TARGET muzero_torch_average PROPERTY CXX_STANDARD 26)

  target_link_libraries(muzero_torch_average rlbg_libtorch CLI11::CLI11)
endif()

# Card Janggi card order studies on recorded games
add_executable(card_janggi_orders card_janggi_orders.cpp)

set_property(TARGET card_janggi_orders PROPERTY CXX_STANDARD 26)

target_link_libraries(card_janggi_orders util game selfplay_core CLI11::CLI11)
