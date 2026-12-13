#include <cstdint>
#include <gtest/gtest.h>
#include <vector>

#include "tensor_cpp/factories.h"
#include "tensor_cpp/tensor.h"

namespace tensor_cpp::test {

// Tests for metadata and strides.
TEST(FactoriesTest, ZerosMetadataAndStrides) {
    auto t = zeros<float>({2, 3, 4});

    EXPECT_EQ(t.ndim(), 3);
    EXPECT_EQ(t.numel(), 24);
    EXPECT_EQ(t.offset(), 0);
    EXPECT_TRUE(t.is_contiguous());

    const std::vector<std::size_t> expected_shape{2, 3, 4};
    const std::vector<std::size_t> expected_strides{12, 4, 1};
    EXPECT_EQ(t.shape(), expected_shape);
    EXPECT_EQ(t.strides(), expected_strides);
}

// Tests for zero and one initialization.
TEST(FactoriesTest, ZerosPopulatesAllElements) {
    auto t = zeros<float>({3, 5});
    ASSERT_NE(t.data(), nullptr);

    for (std::size_t i = 0; i < t.numel(); ++i) {
        EXPECT_FLOAT_EQ(t.data()[i], 0.0f);
    }
    EXPECT_FLOAT_EQ(t.at({0, 0}), 0.0f);
    EXPECT_FLOAT_EQ(t.at({2, 4}), 0.0f);
}

TEST(FactoriesTest, OnesPopulatesAllElements) {
    auto t = ones<double>({2, 2, 3});
    ASSERT_NE(t.data(), nullptr);

    for (std::size_t i = 0; i < t.numel(); ++i) {
        EXPECT_DOUBLE_EQ(t.data()[i], 1.0);
    }
    EXPECT_DOUBLE_EQ(t.at({0, 0, 0}), 1.0);
    EXPECT_DOUBLE_EQ(t.at({1, 1, 2}), 1.0);
}

// Tests for supported element types.
TEST(FactoriesTest, SupportsIntegerAndFloatingTypes) {
    auto t_int = ones<std::int32_t>({4, 4});
    auto t_f64 = full<double>({2, 3}, -3.5);

    for (std::size_t i = 0; i < t_int.numel(); ++i) {
        EXPECT_EQ(t_int.data()[i], 1);
    }
    for (std::size_t i = 0; i < t_f64.numel(); ++i) {
        EXPECT_DOUBLE_EQ(t_f64.data()[i], -3.5);
    }
}

// Tests for scalar tensors.
TEST(FactoriesTest, ZeroDimScalarTensor) {
    auto z_scalar = zeros<float>({});
    auto o_scalar = ones<int>({});

    EXPECT_EQ(z_scalar.ndim(), 0);
    EXPECT_EQ(z_scalar.numel(), 1);
    EXPECT_TRUE(z_scalar.shape().empty());
    EXPECT_TRUE(z_scalar.strides().empty());
    EXPECT_FLOAT_EQ(z_scalar.at({}), 0.0f);

    EXPECT_EQ(o_scalar.numel(), 1);
    EXPECT_EQ(o_scalar.at({}), 1);
}

// Tests for zero-sized dimensions.
TEST(FactoriesTest, EmptyDimensionProducesZeroElements) {
    auto t = zeros<float>({2, 0, 3});

    EXPECT_EQ(t.ndim(), 3);
    EXPECT_EQ(t.numel(), 0);
    EXPECT_TRUE(t.is_contiguous());
}

// Tests for independent factory allocations.
TEST(FactoriesTest, SeparateCallsAllocateDistinctBuffers) {
    auto a = zeros<float>({2, 2});
    auto b = zeros<float>({2, 2});

    EXPECT_NE(a.data(), b.data());

    a.at({0, 1}) = 42.0f;
    EXPECT_FLOAT_EQ(b.at({0, 1}), 0.0f);
}

} // namespace tensor_cpp::test
