#ifndef TENSOR_CPP_BUFFER_H
#define TENSOR_CPP_BUFFER_H

// 1D storage buffer allocated for tensors

#include <cassert>
#include <cstddef>
#include <memory>

namespace tensor_cpp {

template <typename T> class Buffer {
  public:
    explicit Buffer(std::size_t num_elems) : num_elems_{num_elems}, buffer_{std::make_unique<T[]>(num_elems)} {}

    // accessing data in our storage
    // it's better to not check if we are in bounds during runtime for perf reasons
    // read and write priviledges
    T& operator[](std::size_t idx) {
        assert(idx < num_elems_);
        return buffer_[idx];
    }

    // read only
    const T& operator[](std::size_t idx) const {
        assert(idx < num_elems_);
        return buffer_[idx];
    }

    // APIs and algos usually require a raw ptr to the start of the memory block
    // data gives us this non-owning raw ptr
    T* data() noexcept {
        return buffer_.get();
    }

    const T* data() const noexcept {
        return buffer_.get();
    }

    // getter for num_elems_
    std::size_t size() const noexcept {
        return num_elems_;
    }

    // if we add a default destructor the compiler would not generate the move constructor and move assignement ops
    // this is b/c the compiler assumes we manage a custom resource and thinks default move logic would probably be unsafe

  private:
    std::size_t num_elems_;
    // ptr to where the tensor buffer starts
    std::unique_ptr<T[]> buffer_;
};

} // namespace tensor_cpp

#endif // TENSOR_CPP_BUFFER_H
