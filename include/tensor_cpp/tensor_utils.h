#ifndef TENSOR_CPP_TENSOR_UTILS_H
#define TENSOR_CPP_TENSOR_UTILS_H

#include <cstddef>
#include <vector>

namespace tensor_cpp {

std::vector<std::size_t> compute_strides(const std::vector<std::size_t>& shape);
std::size_t compute_numel(const std::vector<std::size_t>& shape) noexcept;
std::vector<std::size_t> flat_to_coords(std::size_t flat_idx, const std::vector<std::size_t>& shape);
} // namespace tensor_cpp

#endif // TENSOR_CPP_TENSOR_UTILS_H
