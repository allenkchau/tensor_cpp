#ifndef TENSOR_CPP_DTYPES_H
#define TENSOR_CPP_DTYPES_H

// Define allowed types that our Tensor can hold

#include <concepts>
#include <type_traits>

namespace tensor_cpp {

template <typename T>
concept NonCharOrBool =
    // we strip qualifiers like const or volatile and then see if the type the same as bool or char, etc
    !std::same_as<std::remove_cv_t<T>, bool> && !std::same_as<std::remove_cv_t<T>, char> && !std::same_as<std::remove_cv_t<T>, signed char> &&
    !std::same_as<std::remove_cv_t<T>, unsigned char> && !std::same_as<std::remove_cv_t<T>, wchar_t> && !std::same_as<std::remove_cv_t<T>, char8_t> &&
    !std::same_as<std::remove_cv_t<T>, char16_t> && !std::same_as<std::remove_cv_t<T>, char32_t>;

template <typename T>
concept TensorType = (std::integral<T> || std::floating_point<T>) && NonCharOrBool<T>;

} // namespace tensor_cpp

#endif // TENSOR_CPP_DTYPES_H
