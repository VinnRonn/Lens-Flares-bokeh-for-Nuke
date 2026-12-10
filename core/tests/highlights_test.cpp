#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "color/highlights.h"
#include "highlight_reference.h"

using opticalfx::ExtractHighlight;
using opticalfx::LinearRgbSpace;
using opticalfx::Vec3;

TEST(Highlights, MatchesRND001NumPyReference) {
    // Float32 arithmetic: at most 4 ulp for rounded weights and operations.
    for (const auto& c : kReferenceCases) {
        SCOPED_TRACE(c.name);
        const auto result = ExtractHighlight(
            {c.rgb[0], c.rgb[1], c.rgb[2]}, c.low, c.high, c.gain,
            c.rec709 ? LinearRgbSpace::Rec709 : LinearRgbSpace::ACEScg);
        auto close = [](float actual, float expected) {
            const float scale = std::max(1.0f, std::abs(expected));
            EXPECT_LE(std::abs(actual - expected),
                      4.0f * std::numeric_limits<float>::epsilon() * scale);
        };
        close(result.mask, c.mask);
        close(result.rgb.x, c.out[0]);
        close(result.rgb.y, c.out[1]);
        close(result.rgb.z, c.out[2]);
    }
}

TEST(Highlights, RejectsInvalidInputAndOverflow) {
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(ExtractHighlight({nan, 2, 3}), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, inf, 3}), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, 2, 3}, nan), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, 2, 3}, 1, inf), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, 2, 3}, 1, 2, inf), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, 2, 3}, 2, 1), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, 2, 3}, 1, 2, -1), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({inf, 1, 1}), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({1, 2, 3}, -3e38f, 3e38f), std::invalid_argument);
    EXPECT_THROW(ExtractHighlight({3e38f, 3e38f, 3e38f}, 1, 2, 2),
                 std::overflow_error);
    EXPECT_THROW(ExtractHighlight({2, 2, 2}, 0, 1, 3e38f),
                 std::overflow_error);
    EXPECT_THROW(ExtractHighlight({1, 1, 1}, 0, 1, 1,
                                 static_cast<LinearRgbSpace>(99)), std::invalid_argument);
}
