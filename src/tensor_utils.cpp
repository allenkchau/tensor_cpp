#include <algorithm>
#include <cstddef>
#include <format>
#include <vector>

namespace tensor_cpp {

std::vector<std::size_t> compute_strides(const std::vector<std::size_t>& shape) {
    if (shape.empty()) {
        return std::vector<std::size_t>{};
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

std::vector<std::size_t> flat_to_coords(std::size_t flat_idx, const std::vector<std::size_t>& shape) {
    std::size_t total_elems = compute_numel(shape);
    if (flat_idx >= total_elems) {
        throw std::out_of_range(std::format("Idx {} is greater than number of elements in tensor: {}", flat_idx, compute_numel(shape)));
    }
    std::vector<std::size_t> coords(shape.size(), 0);
    std::size_t carry = flat_idx;
    std::size_t curr_section = total_elems;
    for (std::size_t i = 0; i < shape.size(); ++i) {
        curr_section /= shape[i];
        coords[i] = (carry / curr_section);
        carry %= curr_section;
    }
    return coords;
}

} // namespace tensor_cpp
