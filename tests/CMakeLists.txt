# fetch GoogleTest

# collect test source files
set(TEST_SOURCES
    test_buffer.cpp
    test_tensor_utils.cpp
    test_tensor.cpp
    test_ops.cpp

    )

# create test executable
add_executable(tensor_cpp_tests ${TEST_SOURCES})


# link against tensor_cpp lib and GoogleTest
target_link_libraries(tensor_cpp_tests
    PRIVATE
        tensor_cpp
        GTest::gtest_main
)

enable_sanitizers(tensor_cpp_tests)

include(GoogleTest)
# find all individual tests in tensor_cpp_tests executable and register them with CTest
gtest_discover_tests(tensor_cpp_tests)
