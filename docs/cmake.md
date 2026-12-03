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



A static library and a shared library are two ways of packaging compiled C++ code so that other programs can use it.

Static libraries:
- copies compiled code directly into final executable during build process (linking)

Shared libraries:
- the libraries remain as separate files that are loaded into memory at runtime



CMake has 3 visibility options. They control how a target’s build requirements (such as include directories, compiler flags, or linked libraries) are applied to the target itself and whether they are passed along to other targets that link against it.
When you use commands like target_include_directories(), target_link_libraries(), or target_compile_definitions(), you are defining two things: what the target needs to compile itself and what other targets need when they link against this target.
1. PRIVATE -> the requirement is used ONLY to build the target itself; usually use if a dependency or header is used only in your .cpp implementation files and never appears in your public header files
ex: Your NetworkLib uses OpenSSL internally inside network.cpp to encrypt data, but network.h only exposes standard C++ types like std::string.
target_link_libraries(NetworkLib PRIVATE OpenSSL::SSL)
Result: NetworkLib compiles with OpenSSL, but an App linking to NetworkLib doesn't need to know OpenSSL exists.

2. PUBLIC -> combo of private and interface; use when a dependency or include path is used inside your .cpp files and is also exposed in your public .h / .hpp headers
ex: Your GeometryLib uses a third-party Vec3 type both inside geometry.cpp and as a return type in geometry.h.
target_link_libraries(GeometryLib PUBLIC Vec3Lib)
Result: Both GeometryLib and any App that includes geometry.h will get access to Vec3Lib's headers and symbols.

3. INTERFACE -> the requirement is not used to build the target itself but is passed along to any target that links against it; usually used for header only libraries which have no .cpp files to compile on their own or when a target exposes a dependency in its public headers without using it in its own compiled source files
ex: You create a header-only math library (MathHeaders) that consists only of .hpp files inside an include/ folder.
add_library(MathHeaders INTERFACE)
target_include_directories(MathHeaders INTERFACE include/)
Result: MathHeaders compiles nothing itself, but any executable linking to MathHeaders automatically gets include/ added to its header search path.
