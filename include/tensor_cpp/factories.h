#ifndef TENSOR_CPP_FACTORIES_H
#define TENSOR_CPP_FACTORIES_H

#include <algorithm>

#include "tensor_cpp/dtypes.h"
#include "tensor_cpp/tensor.h"

namespace tensor_cpp {

// helper func to fill a tensor with a val
template <TensorType T>
Tensor<T> full(const std::vector<size_t>& shape, T val) {
    Tensor<T> tensor(shape);
    std::fill_n(tensor.data(), tensor.numel(), T{val});
    return tensor;
}

template <TensorType T>
Tensor<T> zeros(const std::vector<size_t>& shape) {
    Tensor<T> tensor{full(shape, T{0})};
    return tensor;
}

template <TensorType T>
Tensor<T> ones(const std::vector<size_t>& shape) {
    Tensor<T> tensor{full(shape, T{1})};
    return tensor;
}

}   // namespace tensor_cpp

#endif // TENSOR_CPP_FACTORIES_H
