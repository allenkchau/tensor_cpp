#ifndef TENSOR_CPP_TENSOR_UTILS_H
#define TENSOR_CPP_TENSOR_UTILS_H

#include <vector>
#include <cstddef>

namespace tensor_cpp {

std::vector<std::size_t> compute_strides(std::vector<std::size_t> shape);
std::size_t compute_numel(std::vector<std::size_t> shape);

}

#endif  // TENSOR_CPP_TENSOR_UTILS_H
