if(NOT TARGET selfplay)
  return()
endif()

rlbg_add_test(selfplay_test
  SOURCES
    recorder_test.cpp
    inference_server_test.cpp
    actor_test.cpp
    card_janggi_opening_book_test.cpp
  LIBS selfplay
  MLX
)
