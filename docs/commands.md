Adding the commands to run for the debug and release builds here.

Configure debug with sanitizers:
1. cmake -S . -B build/debug \
    -DCMAKE_BUILD_TYPE=Debug \
    -DENABLE_SANITIZERS=ON

2. cmake --build build/debug

3. ctest --test-dir build/debug --output-on-failure


Configure release without sanitizers:
1. cmake -S . -B build/release \
    -DCMAKE_BUILD_TYPE=Release \
    -DENABLE_SANITIZERS=OFF

2. cmake --build build/release

3. ctest --test-dir build/release --output-on-failure
