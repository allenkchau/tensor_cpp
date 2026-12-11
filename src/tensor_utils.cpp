#include <cstddef>
#include <vector>
#include <ranges>
#include <algorithm>

#include <iostream>

namespace tensor_cpp {

std::vector<std::size_t> compute_strides(const std::vector<std::size_t>& shape) {
    if (shape.empty()) {
        return std::vector<std::size_t> {};
    }

    // we know strides will have the same length as shape
    std::vector<std::size_t> strides(shape.size(), 1);

    // build strides in reverse order
    for (auto i = strides.size(); i > 1; --i) {
        strides[i - 2] = (shape[i - 1] * strides[i - 1]);
    }

    return strides;
}

std::size_t compute_numel(const std::vector<std::size_t>& shape) {
    std::size_t numel = 1;
    for (auto dim : shape) {
        numel *= dim;
    }
    return numel;
}

}   // namespace tensor_cpp
