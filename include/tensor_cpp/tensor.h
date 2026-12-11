#ifndef TENSOR_CPP_TENSOR_H
#define TENSOR_CPP_TENSOR_H

#include <memory>
#include <vector>

#include "tensor_cpp/buffer.h"
#include "tensor_cpp/dtypes.h"
#include "tensor_cpp/tensor_utils.h"

namespace tensor_cpp {

template <TensorType T> class Tensor {
  public:
    // constructors
    explicit Tensor(std::vector<size_t> shape) 
        : buffer_{std::make_shared<Buffer<T>>(compute_numel(shape))},
          offset_{0},
          // cast shape to an rvalue ref which invokes std::vector move constructor
          shape_{std::move(shape)},
          strides_{compute_strides(shape_)}  {}

    

    // metadata getters
    const std::vector<size_t>& shape() const noexcept {return shape_;}
    std::size_t ndim() const noexcept {return shape_.size();}
    const std::vector<std::size_t>& strides() const noexcept {return strides_;}
    std::size_t offset() const noexcept {return offset_;}
    std::size_t numel() const noexcept {return compute_numel(shape_);}


  private:
    // we have our buffer
    // how do we interpret that flat 1D buffer as an N-dimensional grid??
    std::shared_ptr<Buffer<T>> buffer_;
    std::size_t offset_;
    std::vector<std::size_t> shape_;
    std::vector<std::size_t> strides_;
};

} // namespace tensor_cpp

#endif // TENSOR_CPP_TENSOR_H
