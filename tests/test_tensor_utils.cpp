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

// Tests for flat_to_coords.
TEST(TensorUtilsTest, FlatToCoordsStandardShapes) {
    // 1D vector of length 5.
    EXPECT_EQ(flat_to_coords(0, {5}), (std::vector<std::size_t>{0}));
    EXPECT_EQ(flat_to_coords(4, {5}), (std::vector<std::size_t>{4}));

    // 2D matrix (2 rows x 3 columns).
    EXPECT_EQ(flat_to_coords(0, {2, 3}), (std::vector<std::size_t>{0, 0}));
    EXPECT_EQ(flat_to_coords(2, {2, 3}), (std::vector<std::size_t>{0, 2}));
    EXPECT_EQ(flat_to_coords(3, {2, 3}), (std::vector<std::size_t>{1, 0}));
    EXPECT_EQ(flat_to_coords(5, {2, 3}), (std::vector<std::size_t>{1, 2}));

    // 3D tensor (2 blocks x 3 rows x 4 columns).
    EXPECT_EQ(flat_to_coords(0, {2, 3, 4}), (std::vector<std::size_t>{0, 0, 0}));
    EXPECT_EQ(flat_to_coords(7, {2, 3, 4}), (std::vector<std::size_t>{0, 1, 3}));
    EXPECT_EQ(flat_to_coords(12, {2, 3, 4}), (std::vector<std::size_t>{1, 0, 0}));
    EXPECT_EQ(flat_to_coords(23, {2, 3, 4}), (std::vector<std::size_t>{1, 2, 3}));
}

TEST(TensorUtilsTest, FlatToCoordsScalarShapeReturnsEmpty) {
    // A 0-D scalar has only flat index 0 and maps to an empty coordinate vector.
    EXPECT_TRUE(flat_to_coords(0, {}).empty());
}

TEST(TensorUtilsTest, FlatToCoordsSingletonDimensions) {
    EXPECT_EQ(flat_to_coords(0, {1}), (std::vector<std::size_t>{0}));
    EXPECT_EQ(flat_to_coords(0, {1, 1, 1}), (std::vector<std::size_t>{0, 0, 0}));

    // Shape {1, 4, 1, 2}: strides are {8, 2, 2, 1}.
    EXPECT_EQ(flat_to_coords(5, {1, 4, 1, 2}), (std::vector<std::size_t>{0, 2, 0, 1}));
    EXPECT_EQ(flat_to_coords(7, {1, 4, 1, 2}), (std::vector<std::size_t>{0, 3, 0, 1}));
}

TEST(TensorUtilsTest, FlatToCoordsRoundTripsWithComputeStrides) {
    const std::vector<std::size_t> shape{2, 3, 4};
    const auto strides = compute_strides(shape);
    const std::size_t numel = compute_numel(shape);

    for (std::size_t flat_idx = 0; flat_idx < numel; ++flat_idx) {
        const auto coords = flat_to_coords(flat_idx, shape);
        ASSERT_EQ(coords.size(), shape.size());

        std::size_t reconstructed = 0;
        for (std::size_t d = 0; d < shape.size(); ++d) {
            EXPECT_LT(coords[d], shape[d]);
            reconstructed += coords[d] * strides[d];
        }
        EXPECT_EQ(reconstructed, flat_idx);
    }
}

TEST(TensorUtilsTest, FlatToCoordsOutOfRangeThrows) {
    // 0-D scalar only allows flat index 0.
    EXPECT_THROW(flat_to_coords(1, {}), std::out_of_range);

    // 1D and N-D tensors throw when flat_idx >= numel.
    EXPECT_THROW(flat_to_coords(5, {5}), std::out_of_range);
    EXPECT_THROW(flat_to_coords(24, {2, 3, 4}), std::out_of_range);

    // Zero-sized shapes have numel == 0, so every flat index is out of range.
    EXPECT_THROW(flat_to_coords(0, {0}), std::out_of_range);
    EXPECT_THROW(flat_to_coords(0, {2, 0, 4}), std::out_of_range);
}

} // namespace tensor_cpp::test
