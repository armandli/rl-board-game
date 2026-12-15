rlbg_add_test(game_test
  SOURCES
    types_test.cpp
    othello_test.cpp
    othello_bitboard_test.cpp
    connectx_test.cpp
    wall_go_v1_test.cpp
    wall_go_v2_test.cpp
    card_janggi_test.cpp
    card_janggi_solver_test.cpp
    chess_test.cpp
    classic_search_test.cpp
  LIBS util game
)
