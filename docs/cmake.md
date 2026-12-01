This is my first time using the CMake build system so I want to take some notes for myself.

First, what is a build system?
Remember something like g++ is a compiler driver, not a build automation tool.
While g++ orchestrates all the steps (preprocess, compile, linking, etc.) for us, it has no memory or dependency tracking. For projects with many files this sucks. On its own it can't figure out:
- which files were modified since last build (g++ might naively recompile everything from scratch)
- which object files depend on an updated header
- what order tasks must run in (ex: g++ doesn't know that sometimes we have to link some object files before others; it just does the command we give it and sometimes the order in our command is WRONG)
- can't recognize dependencies (unable to parallelize compilation tasks across different threads or cores)

A build tool like Make or Ninja is a dependency graph runner and task scheduler. It treats files like nodes in a DAG and relies on file modification timestamps to decide what needs work. 
- can parallelize work
- incremental builds (invokes g++ only on the files that need to be recompiled/linked)


CMake is not a compiler or a build system. It is a level higher (meta-build system generator).
Instead of writing Makefiles ourselves (this looks complicated) we write configuration instructions in plain text files. CMake reads these instructions and generates native build files tailored to whatever platform we are using.

There are 2 phases before any source code is compiled:
1. config phase
- run through CMakeLists.txt from top to bottom
- detect compiler, system libraries, platform capabilities, and build internal representation of what needs to be compiled and linked
2. generation phase
- CMake translates its internal model into actual build files (like Makefiles)

Now the build tool/system can handle the compilation and linking into executables or libraries.


There are often multiple CMake files in a project because it's better to strucutre the build system in a tree hierarchy that matches the dir structure. We have modularity, and we can connect the tree with add_subdirectory(dir).
ex: src/CMakeLists.txt cares only about compiling the source code into a library or application


Cool. We have organized CMakeLists.txt that save us the headache of writing Makefiles or doing the compiling and linking ourselves with g++. Now how do we get an executable that can be run?

We have add_executable() in CMake. The subdirectories (like src) can define one and we can run a couple of commands that will generate the executable in the build/ folder.
1. cmake -B build -S .
- point to source dir containing the root CMakeLists.txt
- create a folder named build/ and generate the Makefiles in it

2. cmake --build build
- invoke whichever build took it generated files for in the build/ folder
- the tool calls g++ or clang++ to compile, link, and generate the executable



I copied the CMakeLists.txt file in the root dir below and wrote some comments above the lines to understand what they do.

// cmake must be at least version 3.20 to build the project
cmake_minimum_required(VERSION 3.20)

// define meta-data and requirements for the project
// tells cmake we are using C++, so it will look for a C++ compiler on the system before proceeding
project(tensor_cpp VERSION 1.0.0 LANGUAGES CXX)

// we want to use C++20 and it's a strict requirement
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)


# use gTest for testing modules
include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.15.2
  GIT_SHALLOW TRUE
  DOWNLOAD_EXTRACT_TIMESTAMP TRUE
)
