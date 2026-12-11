#ifndef TENSOR_CPP_FACTORIES_H
#define TENSOR_CPP_FACTORIES_H

#include "tensor_cpp/dtypes.h"
#include "tensor_cpp/tensor.h"

namespace tensor_cpp {

template <TensorType T>
Tensor<T> zeros(std::vector<size_t> shape) {
    return Tensor()
}

template <TensorType T>
Tensor<T> zeros(std::vector<size_t> shape) {
    return Tensor()
}

}   // namespace tensor_cpp

#endif // TENSOR_CPP_FACTORIES_H
