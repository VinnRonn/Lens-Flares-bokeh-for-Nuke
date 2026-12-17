#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "color/highlights.h"
#include "gpu/opencl_backend.h"

namespace {

TEST(OpenClHighlights, MatchesCpuAndCountsTransfers) {
    std::unique_ptr<opticalfx::gpu::OpenClBackend> backend;
    try {
        backend = std::make_unique<opticalfx::gpu::OpenClBackend>();
    } catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message == "OpenCL loader unavailable" || message == "No OpenCL platform" ||
            message == "No OpenCL GPU device") GTEST_SKIP() << message;
        throw;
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

TEST(OpenClBokeh, MatchesCpuPsfAndKeepsIntermediateOnGpu) {
    std::unique_ptr<opticalfx::gpu::OpenClBackend> backend;
    try { backend = std::make_unique<opticalfx::gpu::OpenClBackend>(); }
    catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message == "OpenCL loader unavailable" || message == "No OpenCL platform" ||
            message == "No OpenCL GPU device") GTEST_SKIP() << message;
        throw;
    }
    constexpr int width = 7, height = 5;
    std::vector<opticalfx::Vec3> rgb(width * height);
    rgb[0] = {1000.0f, -10.0f, 4.0f};
    rgb[2 * width + 3] = {3.0f, 2.0f, -0.5f};
    const opticalfx::Aperture aperture{2.25f, 5, 25.0f, 0.25f};
    const auto psf = opticalfx::RasterizePsf(aperture);
    opticalfx::gpu::TransferStats stats;
    const auto actual = backend->RenderBokeh(rgb, width, height, aperture,
        0.5f, 2.0f, 1.0f, opticalfx::LinearRgbSpace::ACEScg, &stats);
    ASSERT_EQ(actual.size(), rgb.size());
    EXPECT_EQ(stats.uploaded_bytes, rgb.size() * 3 * sizeof(float) + psf.weights.size() * sizeof(float));
    EXPECT_EQ(stats.downloaded_bytes, rgb.size() * 3 * sizeof(float));
    const int side = 2 * psf.half_size + 1;
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        opticalfx::Vec3 expected{};
        for (int dy = -psf.half_size; dy <= psf.half_size; ++dy)
            for (int dx = -psf.half_size; dx <= psf.half_size; ++dx) {
                const int sx = x - dx, sy = y - dy;
                if (sx < 0 || sx >= width || sy < 0 || sy >= height) continue;
                const auto highlight = opticalfx::ExtractHighlight(rgb[sy * width + sx],
                    0.5f, 2.0f, 1.0f, opticalfx::LinearRgbSpace::ACEScg).rgb;
                const float weight = psf.weights[(dy + psf.half_size) * side + dx + psf.half_size];
                expected = expected + highlight * weight;
            }
        const auto& got = actual[y * width + x];
        EXPECT_NEAR(got.x, expected.x, 2e-4f);
        EXPECT_NEAR(got.y, expected.y, 2e-5f);
        EXPECT_NEAR(got.z, expected.z, 2e-5f);
    }
}

TEST(OpenClChromatic, MatchesCpuWithSignedHdrAndCountsTransfers) {
    std::unique_ptr<opticalfx::gpu::OpenClBackend> backend;
    try { backend = std::make_unique<opticalfx::gpu::OpenClBackend>(); }
    catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message == "OpenCL loader unavailable" || message == "No OpenCL platform" ||
            message == "No OpenCL GPU device") GTEST_SKIP() << message;
        throw;
    }
    constexpr int width = 7, height = 5;
    std::vector<opticalfx::Vec3> rgb(width * height);
    rgb[0] = {1000.0f, -4.0f, 2.0f};
    rgb[2 * width + 3] = {10.0f, -1.0f, 3.0f};
    const opticalfx::Vec2 center{2.25f, 1.5f};
    opticalfx::ChromaticAberration model;
    model.scales_rgb = {1.1f, 1.0f, 0.8f};
    model.radii_rgb = {0.0f, 1.25f, 2.0f};
    model.center = &center;
    opticalfx::gpu::TransferStats stats;
    const auto actual = backend->ApplyChromatic(rgb, width, height, model, &stats);
    const auto expected = opticalfx::ApplyChromatic(rgb, width, height, model);
    ASSERT_EQ(actual.size(), expected.size());
    size_t psf_bytes = 0;
    for (float radius : model.radii_rgb)
        psf_bytes += opticalfx::RasterizePsf({radius, 0, 0, 0}).weights.size() * sizeof(float);
    EXPECT_EQ(stats.uploaded_bytes, rgb.size() * 3 * sizeof(float) + psf_bytes);
    EXPECT_EQ(stats.downloaded_bytes, rgb.size() * 3 * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        EXPECT_NEAR(actual[i].x, expected[i].x, 2e-4f) << i;
        EXPECT_NEAR(actual[i].y, expected[i].y, 2e-5f) << i;
        EXPECT_NEAR(actual[i].z, expected[i].z, 2e-5f) << i;
    }
    model.scales_rgb[0] = 0;
    EXPECT_THROW(backend->ApplyChromatic(rgb, width, height, model), std::invalid_argument);
}

}  // namespace
