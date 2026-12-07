#include <vector>


namespace tensor_cpp {

std::vector<std::size_t> compute_strides(std::vector<std::size_t> shape) {
    std::vector<std::size_t> strides {};
    for (auto dim : shape) {
        
    }
    return strides;
}

std::size_t compute_numel(std::vector<std::size_t> shape) {
    std::size_t numel = 1;
    for (auto dim : shape) {
        numel *= dim;
    }
    return numel;
}

}   // namespace tensor_cpp
