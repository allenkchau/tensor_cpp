#ifndef TENSOR_CPP_TENSOR_H
#define TENSOR_CPP_TENSOR_H

#include <memory>
#include <vector>
#include <format>
#include <stdexcept>
#include <initializer_list>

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

    // flat indexing
    // reading from the buffer
    const T& at(std::initializer_list<size_t> indices) const {
      if (indices.size() != shape_.size()) {
        throw std::invalid_argument(
          std::format("Number of dimensions passed in {} must match number of dimensions tensor shape {}", indices, shape_)
        );
      }
      std::size_t flat_idx = 0;
      for (std::size_t i = 0; i < indices.size(); ++i) {
        auto dim = indices[i];
        if (dim < 0 || dim > shape_[i]) {
          throw std::out_of_range(
            std::format("Dimension {} is out of bounds", i)
          );
        }
        flat_idx += dim * strides_[i];
      }
      return buffer_[flat_idx];
    }

    // writing to the buffer
    T& at(std::initializer_list<size_t> indices) {
      if (indices.size() != shape_.size()) {
        throw std::invalid_argument(
          std::format("Number of dimensions passed in {} must match number of dimensions tensor shape {}", indices, shape_)
        );
      }
      std::size_t flat_idx = 0;
      for (std::size_t i = 0; i < indices.size(); ++i) {
        auto dim = indices[i];
        if (dim < 0 || dim > shape_[i]) {
          throw std::out_of_range(
            std::format("Dimension {} is out of bounds", i)
          );
        }
        flat_idx += dim * strides_[i];
      }
      return buffer_[flat_idx];
    }

    // raw ptrs to memory block
    T* data() noexcept {
      return buffer_->data() + offset_;
    }

    const T* data() const noexcept {
        return buffer_->data() + offset_;
    }

    // memory contiguity
    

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
