#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

#include "tensor_cpp/tensor_utils.h"

namespace tensor_cpp::test {

// Tests for compute_numel.
TEST(TensorUtilsTest, NumelStandardShapes) {
    // 1D vector.
    EXPECT_EQ(compute_numel({5}), 5);

    // 2D matrix.
    EXPECT_EQ(compute_numel({3, 4}), 12);

    // 3D tensor.
    EXPECT_EQ(compute_numel({2, 3, 4}), 24);

    // 4D NCHW batch tensor.
    EXPECT_EQ(compute_numel({8, 3, 32, 32}), 24576);
}

TEST(TensorUtilsTest, NumelScalarShapeReturnsOne) {
    // A 0-D scalar tensor has an empty shape and holds one element.
    EXPECT_EQ(compute_numel({}), 1);
}

TEST(TensorUtilsTest, NumelSingletonDimensions) {
    EXPECT_EQ(compute_numel({1}), 1);
    EXPECT_EQ(compute_numel({1, 1, 1}), 1);
    EXPECT_EQ(compute_numel({1, 5, 1, 3}), 15);
}

TEST(TensorUtilsTest, NumelZeroDimensionReturnsZero) {
    EXPECT_EQ(compute_numel({0}), 0);
    EXPECT_EQ(compute_numel({2, 0, 4}), 0);
    EXPECT_EQ(compute_numel({0, 5, 3}), 0);
    EXPECT_EQ(compute_numel({2, 3, 0}), 0);
}

// Tests for compute_strides.
TEST(TensorUtilsTest, StridesStandardShapes) {
    // 1D: The rightmost stride is always 1.
    EXPECT_EQ(compute_strides({5}), (std::vector<std::size_t>{1}));

    // 2D (3 rows x 4 columns): Jump 4 elements per row and 1 per column.
    EXPECT_EQ(compute_strides({3, 4}), (std::vector<std::size_t>{4, 1}));

    // 3D (2 blocks x 3 rows x 4 columns).
    EXPECT_EQ(compute_strides({2, 3, 4}), (std::vector<std::size_t>{12, 4, 1}));

    // 4D (2 x 3 x 4 x 5).
    EXPECT_EQ(compute_strides({2, 3, 4, 5}), (std::vector<std::size_t>{60, 20, 5, 1}));
}

TEST(TensorUtilsTest, StridesScalarShapeReturnsEmpty) {
    // A 0-D scalar has no axes, so its stride vector is empty.
    EXPECT_TRUE(compute_strides({}).empty());
}

TEST(TensorUtilsTest, StridesSingletonDimensions) {
    EXPECT_EQ(compute_strides({1}), (std::vector<std::size_t>{1}));
    EXPECT_EQ(compute_strides({1, 1, 1}), (std::vector<std::size_t>{1, 1, 1}));
    EXPECT_EQ(compute_strides({1, 4, 1, 2}), (std::vector<std::size_t>{8, 2, 2, 1}));
}

TEST(TensorUtilsTest, StridesZeroDimensionsDoNotDivideByZero) {
    // Right-to-left cumulative products handle zero-sized axes without division.
    EXPECT_EQ(compute_strides({0}), (std::vector<std::size_t>{1}));
    EXPECT_EQ(compute_strides({2, 0, 4}), (std::vector<std::size_t>{0, 4, 1}));
    EXPECT_EQ(compute_strides({2, 3, 0}), (std::vector<std::size_t>{0, 0, 1}));
    EXPECT_EQ(compute_strides({0, 3, 4}), (std::vector<std::size_t>{12, 4, 1}));
}

} // namespace tensor_cpp::test
