#ifndef TENSOR_CPP_TENSOR_H
#define TENSOR_CPP_TENSOR_H

#include <vector>


#include "buffer.h"

namespace tensor_cpp {

template <typename T>
class Tensor {
  public:
    Tensor();
    Tensor::zeros(shape_);
    ~Tensor();
    
  private:
    std::shared_ptr<Buffer<T>> buffer_;
    std::vector<size_t> shape_;
    std::vector<size_t> strides_;
};

}   // namespace tensor_cpp

#endif  // TENSOR_CPP_TENSOR_H

