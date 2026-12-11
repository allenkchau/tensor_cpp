#ifndef TENSOR_CPP_TENSOR_UTILS_H
#define TENSOR_CPP_TENSOR_UTILS_H

#include <vector>
#include <cstddef>

namespace tensor_cpp {

std::vector<std::size_t> compute_strides(const std::vector<std::size_t>& shape);
std::size_t compute_numel (const std::vector<std::size_t>& shape) noexcept;

}

#endif  // TENSOR_CPP_TENSOR_UTILS_H
