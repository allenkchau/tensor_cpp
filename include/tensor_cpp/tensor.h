#ifndef TENSOR_CPP_TENSOR_H
#define TENSOR_CPP_TENSOR_H

#include <memory>
#include <vector>
#include <format>
#include <stdexcept>
#include <initializer_list>
#include <span>

#include "tensor_cpp/buffer.h"
#include "tensor_cpp/dtypes.h"
#include "tensor_cpp/tensor_utils.h"

namespace tensor_cpp {

template <TensorType T> class Tensor {
  public:
    // constructors
    explicit Tensor(std::vector<std::size_t> shape) 
        : buffer_{std::make_shared<Buffer<T>>(compute_numel(shape))},
          offset_{0},
          // cast shape to an rvalue ref which invokes std::vector move constructor
          shape_{std::move(shape)},
          strides_{compute_strides(shape_)}  {}


    // metadata getters
    const std::vector<std::size_t>& shape() const noexcept {return shape_;}
    std::size_t ndim() const noexcept {return shape_.size();}
    const std::vector<std::size_t>& strides() const noexcept {return strides_;}
    std::size_t offset() const noexcept {return offset_;}
    std::size_t numel() const noexcept {return compute_numel(shape_);}


    // flat indexing
    // reading from the buffer
    // having both span and initializer_list versions lets us pass in other containers and direct braces of indices to at()
    const T& at(std::span<const std::size_t> indices) const {
      if (indices.size() != shape_.size()) {
        throw std::invalid_argument(
          std::format("Got {} indices; tensor rank is {}", indices.size(), shape_.size())
        );
      }
      std::size_t flat_idx = 0;
      for (std::size_t i = 0; i < indices.size(); ++i) {
        auto dim = indices[i];
        if (dim >= shape_[i]) {
          throw std::out_of_range(
            std::format("Dimension {} is out of bounds", i)
          );
        }
        flat_idx += dim * strides_[i];
      }
      // remember buffer_ is a shared ptr
      return (*buffer_)[flat_idx];
    }

    const T& at(std::initializer_list<std::size_t> indices) const {
      return at(std::span<const std::size_t>{indices.begin(), indices.size()});
    }

    // writing to the buffer
    T& at(std::span<const std::size_t> indices) {
      if (indices.size() != shape_.size()) {
        throw std::invalid_argument(
          std::format("Got {} indices; tensor rank is {}", indices.size(), shape_.size())
        );
      }
      std::size_t flat_idx = 0;
      for (std::size_t i = 0; i < indices.size(); ++i) {
        auto dim = indices[i];
        if (dim >= shape_[i]) {
          throw std::out_of_range(
            std::format("Dimension {} is out of bounds", i)
          );
        }
        flat_idx += dim * strides_[i];
      }
      return (*buffer_)[flat_idx];
    }

    T& at(std::initializer_list<std::size_t> indices) {
      return at(std::span<const std::size_t>{indices.begin(), indices.size()});
    }


    // raw ptrs to memory block
    T* data() noexcept {
      return buffer_->data() + offset_;
    }

    const T* data() const noexcept {
      return buffer_->data() + offset_;
    }


    // memory contiguity
    bool is_contiguous() const noexcept {
      // a scalar is contiguous in memory by default
      // empty tensors are contiguous since they have no elements
      if (shape_.empty() || this->numel() == 0) {
        return true;
      }
 
      // we have contiguity if each preceding stride equals the product of the next dim's size and stride
      // the last dim must have a stride of 1
      std::size_t expected_stride = 1;
      for (auto i = strides_.size(); i > 1; --i) {
        if (expected_stride != strides_[i - 1]) {
          return false;
        }
        expected_stride *= shape_[i - 1];
      }
      return true;
    }

    Tensor<T>& contiguous() {
      // just return the tensor if it's already contiguous
      if (this->is_contiguous()) {
        return (*this);
      }
      // allocate a new tensor
      Tensor<T> new_tensor(shape_);

      return new_tensor;
    }


    // common tensor class methods
    Tensor<T>& transpose(std::size_t dim_1, std::size_t dim_2) {
      // check if transposed dims are valid
      if (dim_1 >= shape_.size()) {
        throw std::out_of_range(
            std::format("First dim arg {} is out of bounds", dim_1)
          );
      }
      if (dim_2 >= shape_.size()) {
        throw std::out_of_range(
            std::format("Second dim arg {} is out of bounds", dim_2)
          );
      }

      
    }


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
