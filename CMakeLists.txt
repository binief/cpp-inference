cmake_minimum_required(VERSION 3.16)
project(cpu_llm_avx2 CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimized for Intel Xeon AVX2 + FMA (your CPU)
add_compile_options(
    -O3
    -march=native
    -mfma
    -mavx2
    -mbmi2
    -mf16c
    -fno-math-errno
    -funroll-loops
)

find_package(OpenMP)
if(OpenMP_CXX_FOUND)
    add_compile_options(${OpenMP_CXX_FLAGS})
    add_link_options(${OpenMP_CXX_FLAGS})
    message(STATUS "OpenMP found: ${OpenMP_CXX_FLAGS}")
else()
    message(WARNING "OpenMP not found - single threaded only")
endif()

include_directories(include)

add_library(avx2_kernels STATIC src/avx2_kernels.cpp)
target_include_directories(avx2_kernels PUBLIC include)

add_library(llm_engine STATIC
    src/model.cpp
    src/tokenizer.cpp
    src/sampler.cpp
    src/engine.cpp
)
target_include_directories(llm_engine PUBLIC include)
target_link_libraries(llm_engine PUBLIC avx2_kernels)

add_executable(cpu_llm src/main.cpp)
target_link_libraries(cpu_llm PRIVATE llm_engine)

add_executable(avx2_benchmark src/benchmark.cpp)
target_link_libraries(avx2_benchmark PRIVATE avx2_kernels)

enable_testing()
add_executable(kernels_test tests/kernels_test.cpp)
target_link_libraries(kernels_test PRIVATE avx2_kernels)
add_test(NAME kernels_test COMMAND kernels_test)
set_tests_properties(kernels_test PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
add_test(NAME tiny_smoke COMMAND cpu_llm --model ${CMAKE_SOURCE_DIR}/examples/tiny_model --prompt Hello --max-tokens 4 --temp 0)
set_tests_properties(tiny_smoke PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")

find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
    add_test(NAME web_answer_tests COMMAND ${Python3_EXECUTABLE} -m unittest discover -s ${CMAKE_SOURCE_DIR}/tests -p test_web_answer.py)
endif()

add_executable(cpu_llm_tokens src/tokens_main.cpp)
target_link_libraries(cpu_llm_tokens PRIVATE llm_engine)
