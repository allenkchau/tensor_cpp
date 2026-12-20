cmake_minimum_required(VERSION 4.0)

project(tensor_cpp VERSION 1.0.0 LANGUAGES CXX)

# use C++20
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# want standard C++ instead of compiler-specific extensions
set(CMAKE_CXX_EXTENSIONS OFF)

# name include dir
set(INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/include)

# enable testing infra for the project
# CTest is a built-in test runner
enable_testing()


# enable clang-tidy
option(ENABLE_CLANG_TIDY "Enable clang-tidy" OFF)

if(ENABLE_CLANG_TIDY)
    # locates installed clang-tidy executable
    find_program(CLANG_TIDY_EXE NAMES clang-tidy REQUIRED)

    set(CMAKE_CXX_CLANG_TIDY
        "${CLANG_TIDY_EXE}"
    )
endif()


# sanitizers
option(ENABLE_SANITIZERS "Enable sanitizers" OFF)

function(enable_sanitizers target)
    if(ENABLE_SANITIZERS AND CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
        target_compile_options(${target} PRIVATE
            -fsanitize=address,undefined
            -fno-omit-frame-pointer
        )

        get_target_property(target_type ${target} TYPE)

        if(NOT target_type STREQUAL "STATIC_LIBRARY")
            target_link_options(${target} PRIVATE
                -fsanitize=address,undefined
            )
        endif()
    endif()
endfunction()


# GoogleTest
# here we provide the option not to build test
option(BUILD_TESTING "Build tests" ON)

if(BUILD_TESTING)
    # FetchContent provides functionality for downloading and making external dependencies available during configuration
    include(FetchContent)

    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.15.2
        GIT_SHALLOW TRUE
    )
    # actually make GoogleTest available to our project
    FetchContent_MakeAvailable(googletest)

    enable_testing()
    add_subdirectory(tests)
endif()


# add project subdirectories
add_subdirectory(src)
add_subdirectory(demos)





