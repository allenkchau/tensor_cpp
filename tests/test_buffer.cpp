#include <gtest/gtest.h>

#include "tensor_cpp/buffer.h"

namespace tensor_cpp::test {

// Tests for buffer storage and access.
TEST(BufferTest, ReadAndWriteToBuffer) {
    Buffer<int> buf{10};

    buf[0] = 10;
    buf[1] = 50;
    buf[9] = 99;

    EXPECT_EQ(buf.size(), 10);
    EXPECT_EQ(buf[0], 10);
    EXPECT_EQ(buf[1], 50);
    // Unused elements are value-initialized.
    EXPECT_EQ(buf[2], 0);
    EXPECT_EQ(buf[9], 99);
}

TEST(BufferTest, RawDataPointerAliasesBuffer) {
    Buffer<float> buf{4};
    buf[2] = 3.14f;

    float* raw = buf.data();
    ASSERT_NE(raw, nullptr);
    EXPECT_FLOAT_EQ(raw[2], 3.14f);

    // Writes through the pointer are visible through operator[].
    raw[3] = 6.28f;
    EXPECT_FLOAT_EQ(buf[3], 6.28f);
}

TEST(BufferTest, ConstCorrectness) {
    Buffer<int> buf{3};
    buf[0] = 7;
    buf[1] = 14;
    buf[2] = 21;

    const Buffer<int>& const_buf = buf;

    EXPECT_EQ(const_buf.size(), 3);
    EXPECT_EQ(const_buf[0], 7);
    EXPECT_EQ(const_buf[2], 21);

    const int* const_raw = const_buf.data();
    ASSERT_NE(const_raw, nullptr);
    EXPECT_EQ(const_raw[1], 14);
}

TEST(BufferTest, ZeroSizeBuffer) {
    Buffer<double> empty_buf{0};
    EXPECT_EQ(empty_buf.size(), 0);
}

TEST(BufferTest, MoveSemanticsTransferOwnership) {
    Buffer<int> src{5};
    src[0] = 42;
    const int* original_ptr = src.data();

    Buffer<int> dst{std::move(src)};

    EXPECT_EQ(dst.size(), 5);
    EXPECT_EQ(dst.data(), original_ptr);
    EXPECT_EQ(dst[0], 42);
    EXPECT_EQ(src.data(), nullptr);
}

TEST(BufferTest, AllocatesAndReportsSize) {
    Buffer<float> buf(10);
    EXPECT_EQ(buf.size(), 10);
    ASSERT_NE(buf.data(), nullptr);
}

#ifndef NDEBUG
TEST(BufferTest, OutOfBoundsTriggersAssert) {
    Buffer<int> buf{5};
    EXPECT_DEATH({ (void)buf[5]; }, "");
}
#endif

} // namespace tensor_cpp::test
