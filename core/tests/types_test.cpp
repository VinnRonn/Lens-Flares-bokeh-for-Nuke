#include <gtest/gtest.h>

#include <vector>

#include "common/types.h"

using opticalfx::Dot;
using opticalfx::ImageView;
using opticalfx::RectI;
using opticalfx::Vec3;

namespace {

constexpr int kFloatBytes = static_cast<int>(sizeof(float));

}  // namespace

TEST(RectI, ReportsSize) {
    const RectI rect{10, 20, 30, 50};
    EXPECT_EQ(rect.width(), 20);
    EXPECT_EQ(rect.height(), 30);
}

TEST(RectI, IsEmptyWhenAnUpperBoundIsNotAboveTheLowerBound) {
    EXPECT_TRUE((RectI{0, 0, 0, 10}).empty());
    EXPECT_TRUE((RectI{0, 0, 10, 0}).empty());
    EXPECT_TRUE((RectI{5, 5, 5, 5}).empty());
    EXPECT_FALSE((RectI{0, 0, 1, 1}).empty());
}

TEST(RectI, ContainsUsesExclusiveUpperBounds) {
    const RectI rect{2, 3, 5, 6};
    EXPECT_TRUE(rect.contains(2, 3));
    EXPECT_TRUE(rect.contains(4, 5));
    EXPECT_FALSE(rect.contains(5, 5));
    EXPECT_FALSE(rect.contains(1, 3));
    EXPECT_FALSE(rect.contains(4, 6));
}

TEST(ImageView, RejectsAnUnusableBuffer) {
    std::vector<float> buffer(64, 0.0f);
    EXPECT_FALSE((ImageView{}).valid());
    EXPECT_FALSE((ImageView{buffer.data(), 0, 4, 64}).valid());
    EXPECT_FALSE((ImageView{buffer.data(), 4, 0, 64}).valid());
    EXPECT_FALSE((ImageView{buffer.data(), 4, 4, 8}).valid());
    EXPECT_TRUE((ImageView{buffer.data(), 4, 4, 64}).valid());
}

TEST(ImageView, AddressesPixelsWithTheRowStride) {
    const int width = 4;
    const int height = 3;
    const int row_bytes = width * 4 * kFloatBytes;
    std::vector<float> buffer(static_cast<size_t>(width) * height * 4, 0.0f);

    const ImageView view{buffer.data(), width, height, row_bytes};
    ASSERT_TRUE(view.valid());

    // Pixel (1, 2), component 0: two rows down, one pixel to the right.
    const size_t index = static_cast<size_t>(2) * width * 4 + static_cast<size_t>(1) * 4;
    buffer[index] = 0.5f;

    const float* pixel = view.pixel(1, 2);
    ASSERT_NE(pixel, nullptr);
    EXPECT_FLOAT_EQ(pixel[0], 0.5f);

    // The neighbouring pixels of the same row and of the row above stay empty.
    const float* left = view.pixel(0, 2);
    const float* above = view.pixel(1, 1);
    ASSERT_NE(left, nullptr);
    ASSERT_NE(above, nullptr);
    EXPECT_FLOAT_EQ(left[0], 0.0f);
    EXPECT_FLOAT_EQ(above[0], 0.0f);
}

TEST(ImageView, ReturnsNullOutsideTheImage) {
    std::vector<float> buffer(2 * 2 * 4, 0.0f);
    const ImageView view{buffer.data(), 2, 2, 2 * 4 * kFloatBytes};
    EXPECT_EQ(view.pixel(-1, 0), nullptr);
    EXPECT_EQ(view.pixel(0, -1), nullptr);
    EXPECT_EQ(view.pixel(2, 0), nullptr);
    EXPECT_EQ(view.pixel(0, 2), nullptr);
    EXPECT_NE(view.pixel(1, 1), nullptr);
}

TEST(Vec3, ArithmeticFollowsTheComponentOrder) {
    const Vec3 a{1.0f, 2.0f, 3.0f};
    const Vec3 b{0.5f, -1.0f, 2.0f};
    EXPECT_FLOAT_EQ((a + b).x, 1.5f);
    EXPECT_FLOAT_EQ((a + b).y, 1.0f);
    EXPECT_FLOAT_EQ((a + b).z, 5.0f);
    EXPECT_FLOAT_EQ((a - b).y, 3.0f);
    EXPECT_FLOAT_EQ((a * 2.0f).z, 6.0f);
    EXPECT_FLOAT_EQ(Dot(a, b), 4.5f);
}
