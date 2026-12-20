# here we tell CMake to create a library target named tensor_cpp using these source files
# a target is just something that CMake knows how to build (3 common target types are executables, libraries, and interface libraries)
# we can decide to make this a static or shared library (see cmake notes)
add_library(tensor_cpp
    tensor_utils.cpp
)


# tell CMake where to find our header files
target_include_directories(tensor_cpp
    PUBLIC
        ${INCLUDE_DIR})

enable_sanitizers(tensor_cpp)
