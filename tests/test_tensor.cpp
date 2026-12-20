#include <cstddef>
#include <gtest/gtest.h>
#include <stdexcept>
#include <vector>

#include "tensor_cpp/tensor.h"

namespace tensor_cpp::test {

// Tests for construction and metadata.
TEST(TensorTest, Constructs1DVectorWithUnitStride) {
    Tensor<float> t({5});

    EXPECT_EQ(t.ndim(), 1);
    EXPECT_EQ(t.numel(), 5);
    EXPECT_EQ(t.offset(), 0);
    EXPECT_EQ(t.shape(), (std::vector<std::size_t>{5}));
    EXPECT_EQ(t.strides(), (std::vector<std::size_t>{1}));
    EXPECT_TRUE(t.is_contiguous());
}

TEST(TensorTest, Constructs3DTensorWithRowMajorStrides) {
    Tensor<int> t({2, 3, 4});

    EXPECT_EQ(t.ndim(), 3);
    EXPECT_EQ(t.numel(), 24);
    EXPECT_EQ(t.offset(), 0);
    EXPECT_EQ(t.shape(), (std::vector<std::size_t>{2, 3, 4}));
    EXPECT_EQ(t.strides(), (std::vector<std::size_t>{12, 4, 1}));
    EXPECT_TRUE(t.is_contiguous());
}

TEST(TensorTest, Constructs0DScalarTensor) {
    Tensor<double> scalar({});

    EXPECT_EQ(scalar.ndim(), 0);
    EXPECT_EQ(scalar.numel(), 1);
    EXPECT_EQ(scalar.offset(), 0);
    EXPECT_TRUE(scalar.shape().empty());
    EXPECT_TRUE(scalar.strides().empty());
    EXPECT_TRUE(scalar.is_contiguous());

    scalar.at({}) = 3.14;
    EXPECT_DOUBLE_EQ(scalar.at({}), 3.14);
}

TEST(TensorTest, ConstructsEmptyDimensionTensor) {
    Tensor<float> empty_t({2, 0, 4});

    EXPECT_EQ(empty_t.ndim(), 3);
    EXPECT_EQ(empty_t.numel(), 0);
    EXPECT_TRUE(empty_t.is_contiguous());
}

// Tests for indexing and row-major layout.
TEST(TensorTest, ReadAndWriteFollowsRowMajorLayout) {
    Tensor<int> t({2, 3});

    // Populate the tensor using multidimensional coordinates.
    int counter = 0;
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 3; ++j) {
            t.at({i, j}) = counter++;
        }
    }

    // Verify reads using multidimensional coordinates.
    EXPECT_EQ(t.at({0, 0}), 0);
    EXPECT_EQ(t.at({0, 2}), 2);
    EXPECT_EQ(t.at({1, 0}), 3);
    EXPECT_EQ(t.at({1, 2}), 5);

    // Verify that flat storage uses C-style row-major order:
    // [0, 1, 2, 3, 4, 5]
    for (std::size_t flat_idx = 0; flat_idx < t.numel(); ++flat_idx) {
        EXPECT_EQ(t.data()[flat_idx], static_cast<int>(flat_idx));
    }
}

TEST(TensorTest, ConstTensorAllowsReadOnlyAtAccess) {
    Tensor<float> t({2, 2});
    t.at({0, 1}) = 7.5f;
    t.at({1, 0}) = -2.25f;

    const Tensor<float>& const_view = t;
    EXPECT_FLOAT_EQ(const_view.at({0, 1}), 7.5f);
    EXPECT_FLOAT_EQ(const_view.at({1, 0}), -2.25f);
}

// Tests for bounds and rank validation.
TEST(TensorTest, ThrowsOnOutOfBoundsCoordinate) {
    Tensor<int> t({2, 3});

    EXPECT_THROW((void)t.at({2, 0}), std::out_of_range);
    EXPECT_THROW((void)t.at({0, 3}), std::out_of_range);
    EXPECT_THROW((void)t.at({2, 3}), std::out_of_range);
}

TEST(TensorTest, ThrowsOnMismatchedCoordinateRank) {
    Tensor<int> t({2, 3});

    // Too few indices.
    EXPECT_THROW((void)t.at({1}), std::invalid_argument);
    EXPECT_THROW((void)t.at({}), std::invalid_argument);

    // Too many indices.
    EXPECT_THROW((void)t.at({1, 1, 0}), std::invalid_argument);
}

// Tests for copy semantics and contiguity.
TEST(TensorTest, CopyConstructorSharesUnderlyingBuffer) {
    Tensor<int> a({2, 2});
    a.at({0, 0}) = 10;

    // A shallow copy shares the underlying buffer.
    Tensor<int> b = a;
    EXPECT_EQ(a.data(), b.data());

    b.at({1, 1}) = 99;
    EXPECT_EQ(a.at({1, 1}), 99);
}

TEST(TensorTest, ContiguousReturnsShallowCopyWhenAlreadyContiguous) {
    Tensor<float> a({3, 4});
    a.at({1, 2}) = 5.0f;

    Tensor<float> b = a.contiguous();
    EXPECT_TRUE(b.is_contiguous());
    // An already-contiguous tensor should not allocate a new buffer.
    EXPECT_EQ(a.data(), b.data());
    EXPECT_FLOAT_EQ(b.at({1, 2}), 5.0f);
}

// Tests for views and non-contiguous tensors.

TEST(TensorTest, TransposeSwapsShapeAndStridesWithoutCopying) {
    Tensor<int> a({2, 3});
    int val = 0;
    for (std::size_t i = 0; i < 2; ++i)
        for (std::size_t j = 0; j < 3; ++j)
            a.at({i, j}) = val++;

    Tensor<int> t = a.transpose(0, 1);

    EXPECT_EQ(t.data(), a.data());
    EXPECT_EQ(t.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(t.strides(), (std::vector<std::size_t>{1, 3}));
    EXPECT_FALSE(t.is_contiguous());

    EXPECT_EQ(t.at({0, 1}), a.at({1, 0}));
    EXPECT_EQ(t.at({2, 1}), a.at({1, 2}));

    // Materializing a contiguous copy allocates a fresh buffer in row-major order.
    Tensor<int> tc = t.contiguous();
    EXPECT_TRUE(tc.is_contiguous());
    EXPECT_NE(tc.data(), t.data());
    EXPECT_EQ(tc.strides(), (std::vector<std::size_t>{2, 1}));
    EXPECT_EQ(tc.at({2, 1}), t.at({2, 1}));
}

// Tests for reshape.
TEST(TensorTest, ReshapeContiguousReturnsZeroCopyView) {
    Tensor<int> a({2, 3});
    for (std::size_t i = 0; i < 6; ++i) {
        a.data()[i] = static_cast<int>(i);
    }

    Tensor<int> r = a.reshape({3, 2});

    // Should share the underlying buffer when contiguous.
    EXPECT_EQ(r.data(), a.data());
    EXPECT_EQ(r.shape(), (std::vector<std::size_t>{3, 2}));
    EXPECT_EQ(r.strides(), (std::vector<std::size_t>{2, 1}));
    EXPECT_TRUE(r.is_contiguous());

    // Flat row-major order [0, 1, 2, 3, 4, 5] maps to:
    // [[0, 1],
    //  [2, 3],
    //  [4, 5]]
    EXPECT_EQ(r.at({0, 0}), 0);
    EXPECT_EQ(r.at({0, 1}), 1);
    EXPECT_EQ(r.at({1, 0}), 2);
    EXPECT_EQ(r.at({2, 1}), 5);

    // Mutating the reshaped view mutates the original buffer.
    r.at({1, 1}) = 99;
    EXPECT_EQ(a.at({1, 0}), 99);
}

TEST(TensorTest, ReshapeCanFlattenAndExpandRank) {
    Tensor<int> a({2, 3, 4});
    for (std::size_t i = 0; i < a.numel(); ++i) {
        a.data()[i] = static_cast<int>(i);
    }

    Tensor<int> flat = a.reshape({24});
    EXPECT_EQ(flat.ndim(), 1);
    EXPECT_EQ(flat.shape(), (std::vector<std::size_t>{24}));
    EXPECT_EQ(flat.strides(), (std::vector<std::size_t>{1}));
    EXPECT_EQ(flat.at({13}), 13);

    Tensor<int> expanded = flat.reshape({4, 1, 6});
    EXPECT_EQ(expanded.ndim(), 3);
    EXPECT_EQ(expanded.shape(), (std::vector<std::size_t>{4, 1, 6}));
    EXPECT_EQ(expanded.strides(), (std::vector<std::size_t>{6, 6, 1}));
    EXPECT_EQ(expanded.at({2, 0, 1}), 13);
}

TEST(TensorTest, ReshapeScalarAndSingleElementTensor) {
    Tensor<double> scalar({});
    scalar.at({}) = 3.14;

    Tensor<double> as_1d = scalar.reshape({1});
    EXPECT_EQ(as_1d.ndim(), 1);
    EXPECT_EQ(as_1d.numel(), 1);
    EXPECT_EQ(as_1d.shape(), (std::vector<std::size_t>{1}));
    EXPECT_DOUBLE_EQ(as_1d.at({0}), 3.14);

    Tensor<double> back_to_scalar = as_1d.reshape({});
    EXPECT_EQ(back_to_scalar.ndim(), 0);
    EXPECT_EQ(back_to_scalar.numel(), 1);
    EXPECT_TRUE(back_to_scalar.shape().empty());
    EXPECT_TRUE(back_to_scalar.strides().empty());
    EXPECT_DOUBLE_EQ(back_to_scalar.at({}), 3.14);
}

TEST(TensorTest, ReshapeEmptyTensor) {
    Tensor<float> empty_t({2, 0, 4});

    Tensor<float> r = empty_t.reshape({0, 8});
    EXPECT_EQ(r.numel(), 0);
    EXPECT_EQ(r.shape(), (std::vector<std::size_t>{0, 8}));
    EXPECT_TRUE(r.is_contiguous());
}

TEST(TensorTest, ReshapeNonContiguousMaterializesNewBuffer) {
    Tensor<int> a({2, 3});
    for (std::size_t i = 0; i < 6; ++i) {
        a.data()[i] = static_cast<int>(i);
    }

    // Transposed view is non-contiguous: [[0, 3], [1, 4], [2, 5]].
    Tensor<int> t = a.transpose(0, 1);
    ASSERT_FALSE(t.is_contiguous());

    Tensor<int> r = t.reshape({6});
    EXPECT_NE(r.data(), t.data());
    EXPECT_TRUE(r.is_contiguous());
    EXPECT_EQ(r.shape(), (std::vector<std::size_t>{6}));
    EXPECT_EQ(r.strides(), (std::vector<std::size_t>{1}));

    const std::vector<int> expected{0, 3, 1, 4, 2, 5};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_EQ(r.at({i}), expected[i]);
    }
}

TEST(TensorTest, ReshapeThrowsOnMismatchedNumel) {
    Tensor<int> a({2, 3});

    EXPECT_THROW((void)a.reshape({2, 2}), std::invalid_argument);
    EXPECT_THROW((void)a.reshape({7}), std::invalid_argument);
    EXPECT_THROW((void)a.reshape({}), std::invalid_argument);
    EXPECT_THROW((void)a.reshape({2, 0, 3}), std::invalid_argument);
}


// TEST(TensorTest, SliceAdjustsOffsetShapeAndStrides) {
//     Tensor<int> a({4, 4});
//     for (std::size_t i = 0; i < 4; ++i)
//         for (std::size_t j = 0; j < 4; ++j)
//             a.at({i, j}) = static_cast<int>(i * 4 + j);

//     // Slicing rows [1, 3) with step 1 shifts the offset by 1 * 4 = 4.
//     Tensor<int> s = a.slice(0, 1, 3, 1);
//     EXPECT_EQ(s.offset(), 4);
//     EXPECT_EQ(s.shape(), (std::vector<std::size_t>{2, 4}));
//     EXPECT_EQ(s.at({0, 0}), 4);
//     EXPECT_EQ(s.at({1, 3}), 11);

//     // Mutating a slice also mutates the original tensor.
//     s.at({0, 1}) = -100;
//     EXPECT_EQ(a.at({1, 1}), -100);
// }

} // namespace tensor_cpp::test
