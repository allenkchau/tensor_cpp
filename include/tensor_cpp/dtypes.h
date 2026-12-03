#include <concepts>
#include <type_traits>

namespace tensor_cpp {
    template <typename T>
    concept TensorType = std::integral<T> || std::floating_point<T>;

}   // namespace tensor_cpp
