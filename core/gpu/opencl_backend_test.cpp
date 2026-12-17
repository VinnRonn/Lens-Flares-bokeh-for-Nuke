#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <vector>

#include "color/highlights.h"
#include "gpu/opencl_backend.h"

namespace {

TEST(OpenClHighlights, MatchesCpuAndCountsTransfers) {
    std::unique_ptr<opticalfx::gpu::OpenClBackend> backend;
    try {
        backend = std::make_unique<opticalfx::gpu::OpenClBackend>();
    } catch (const std::runtime_error& error) {
        GTEST_SKIP() << "OpenCL GPU unavailable: " << error.what();
    }
    const std::vector<opticalfx::Vec3> pixels = {
        {-2.0f, 0.1f, 0.5f}, {0.0f, 0.0f, 0.0f},
        {0.5f, 1.0f, 2.0f}, {10000.0f, -100.0f, 3.0f},
    };
    for (auto space : {opticalfx::LinearRgbSpace::ACEScg,
                       opticalfx::LinearRgbSpace::Rec709}) {
        opticalfx::gpu::TransferStats stats;
        const auto actual = backend->ExtractHighlights(pixels, 0.2f, 2.0f,
                                                        1.5f, space, &stats);
        ASSERT_EQ(actual.size(), pixels.size());
        EXPECT_EQ(stats.uploaded_bytes, pixels.size() * 3 * sizeof(float));
        EXPECT_EQ(stats.downloaded_bytes, pixels.size() * 4 * sizeof(float));
        for (std::size_t i = 0; i < pixels.size(); ++i) {
            const auto expected = opticalfx::ExtractHighlight(pixels[i], 0.2f,
                                                               2.0f, 1.5f, space);
            auto close = [](float a, float b) {
                EXPECT_LE(std::abs(a - b), 2e-5f * std::max(1.0f, std::abs(b)));
            };
            close(actual[i].mask, expected.mask);
            close(actual[i].rgb.x, expected.rgb.x);
            close(actual[i].rgb.y, expected.rgb.y);
            close(actual[i].rgb.z, expected.rgb.z);
        }
    }
    EXPECT_THROW(backend->ExtractHighlights(pixels, 1.0f, 1.0f, 1.0f,
                 opticalfx::LinearRgbSpace::ACEScg), std::invalid_argument);
    EXPECT_THROW(backend->ExtractHighlights({}, 1.0f, 1.0f, 1.0f,
                 opticalfx::LinearRgbSpace::ACEScg), std::invalid_argument);
}

}  // namespace
