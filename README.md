This is my first step into better understanding how ML systems work.
Deeply. From the ground up.

I used AI to format my markdown notes to make them more presentable and to help me write some of the unit tests.
Everything else is written by me.


To build and run the project:

1. Configure the project (generate build files in build/)
cmake -S . -B build

2. Compile the targets
cmake --build build

3. Run tests and display failures
cd build
ctest --output-on-failure
