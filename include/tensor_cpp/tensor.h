#ifndef TENSOR_CPP_TENSOR_H
#define TENSOR_CPP_TENSOR_H

#include <format>
#include <initializer_list>
#include <memory>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "tensor_cpp/buffer.h"
#include "tensor_cpp/dtypes.h"
#include "tensor_cpp/tensor_utils.h"

namespace tensor_cpp {

template <TensorType T> class Tensor {
  public:
    // constructor
    explicit Tensor(std::vector<std::size_t> shape)
        : buffer_{std::make_shared<Buffer<T>>(compute_numel(shape))}, offset_{0},
          // cast shape to an rvalue ref which invokes std::vector move constructor
          shape_{std::move(shape)}, strides_{compute_strides(shape_)} {}

    // view constructor (doesn't allocate a new buffer)
    explicit Tensor(std::shared_ptr<Buffer<T>> buffer,
        std::size_t offset,
        std::vector<std::size_t> shape,
        std::vector<std::size_t> strides)
      : buffer_{std::move(buffer)},
        offset_(offset),
        shape_{std::move(shape)},
        strides_{std::move(strides)} {}

    // metadata getters
    const std::vector<std::size_t>& shape() const noexcept {
        return shape_;
    }
    std::size_t ndim() const noexcept {
        return shape_.size();
    }
    const std::vector<std::size_t>& strides() const noexcept {
        return strides_;
    }
    std::size_t offset() const noexcept {
        return offset_;
    }
    std::size_t numel() const noexcept {
        return compute_numel(shape_);
    }

    // flat indexing
    // reading from the buffer
    // having both span and initializer_list versions lets us pass in other containers and direct braces of indices to at()
    // also if we are accessing many elems in a loop, we avoid heap allocations and deallocations under the hoop if we pass in coords in {}
    const T& at(std::span<const std::size_t> indices) const {
        if (indices.size() != shape_.size()) {
            throw std::invalid_argument(std::format("Got {} indices; tensor rank is {}", indices.size(), shape_.size()));
        }
        std::size_t flat_idx = offset_;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            auto dim = indices[i];
            if (dim >= shape_[i]) {
                throw std::out_of_range(std::format("Dimension {} is out of bounds", i));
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
            throw std::invalid_argument(std::format("Got {} indices; tensor rank is {}", indices.size(), shape_.size()));
        }
        std::size_t flat_idx = offset_;
        for (std::size_t i = 0; i < indices.size(); ++i) {
            auto dim = indices[i];
            if (dim >= shape_[i]) {
                throw std::out_of_range(std::format("Dimension {} is out of bounds", i));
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

    Tensor<T> contiguous() const {
        // just return the tensor if it's already contiguous
        if (this->is_contiguous()) {
            return (*this);
        }
        // allocate a new tensor
        Tensor<T> new_tensor(shape_);
        for (std::size_t i = 0; i < new_tensor.numel(); ++i) {
            std::vector<std::size_t> coords = flat_to_coords(i, shape_);
            new_tensor.data()[i] = (*this).at(coords);
        }
        return new_tensor;
    }

    // common tensor class methods
    Tensor<T> transpose(std::size_t dim_1, std::size_t dim_2) const {
        // check if transposed dims are valid
        if (dim_1 >= shape_.size()) {
            throw std::out_of_range(std::format("First dim arg {} is out of bounds", dim_1));
        }
        if (dim_2 >= shape_.size()) {
            throw std::out_of_range(std::format("Second dim arg {} is out of bounds", dim_2));
        }

        // make a new tensor and swap the shape and strides
        Tensor<T> new_tensor{*this};
        std::swap(new_tensor.shape_[dim_1], new_tensor.shape_[dim_2]);
        std::swap(new_tensor.strides_[dim_1], new_tensor.strides_[dim_2]);
        return new_tensor;
    }

    Tensor<T> reshape(std::vector<std::size_t> new_shape) const {
      const std::size_t new_numel = compute_numel(new_shape);
      if (this->numel() != new_numel) {
        throw std::invalid_argument(std::format(
            "Number of elements in new tensor ({}) is different from elements in current tensor ({})",
            new_numel,
            this->numel()
        ));
      }

      auto new_strides = compute_strides(new_shape);
      if (this->is_contiguous()) {
        return Tensor(buffer_, offset_, std::move(new_shape), std::move(new_strides));
      } else {
        auto new_tensor = this->contiguous();
        return Tensor(new_tensor.buffer_, new_tensor.offset_, std::move(new_shape), std::move(new_strides));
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
