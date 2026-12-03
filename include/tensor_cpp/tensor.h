#ifndef TENSOR_CPP_TENSOR_H
#define TENSOR_CPP_TENSOR_H

#include <memory>
#include <vector>

#include "tensor_cpp/buffer.h"
#include "tensor_cpp/dtypes.h"

namespace tensor_cpp {

template <TensorType T>
class Tensor {
  public:
    Tensor() = default;
    Tensor::zeros(std::vector<std::size_t> shape);
    ~Tensor() = default;
    
  private:
    std::shared_ptr<Buffer<T>> buffer_;
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
};

}   // namespace tensor_cpp

#endif  // TENSOR_CPP_TENSOR_H

