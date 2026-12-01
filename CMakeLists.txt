cmake_minimum_required(VERSION 4.0)

project(tensor_cpp VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

# use gTest for testing modules
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
FetchContent_MakeAvailable(googletest)

enable_testing()

# Define your test executable
add_executable(test_buffer tests/test_buffer.cpp)
target_include_directories(test_buffer PRIVATE include)
target_link_libraries(test_buffer PRIVATE GTest::gtest_main)

add_subdirectory(src)
add_subdirectory(tests)

