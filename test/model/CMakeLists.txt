if(NOT TARGET model)
  return()
endif()

rlbg_add_test(model_test
  SOURCES
    transformer_muzero_test.cpp
    model_inference_test.cpp
    converted_model_test.cpp
  LIBS model encoder
  MLX
)

# the converted Card Janggi model of the repository
target_compile_definitions(model_test PRIVATE RLBG_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
