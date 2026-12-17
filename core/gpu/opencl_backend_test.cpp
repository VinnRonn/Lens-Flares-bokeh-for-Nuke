#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <memory>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "color/highlights.h"
#include "bokeh/cat_eye.h"
#include "gpu/opencl_backend.h"
#include "lens/bokeh_profile.h"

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

TEST(OpenClCatEye, MatchesCpuAtFieldPositionsAndCountsTransfers) {
    std::unique_ptr<opticalfx::gpu::OpenClBackend> backend;
    try { backend = std::make_unique<opticalfx::gpu::OpenClBackend>(); }
    catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message == "OpenCL loader unavailable" || message == "No OpenCL platform" ||
            message == "No OpenCL GPU device") GTEST_SKIP() << message;
        throw;
    }
    for (const auto [width, height] : {std::pair{9, 7}, std::pair{1, 7}}) {
        std::vector<opticalfx::Vec3> rgb(width * height);
        rgb[0] = {1000, -5, 3};
        rgb[(height / 2) * width + width / 2] = {2, -1, 4};
        rgb.back() = {5, 2, -0.5f};
        opticalfx::BokehProfile profile;
        profile.width = width; profile.height = height;
        profile.aperture = {2.25f, 5, 19, 0.25f};
        profile.cat_eye = 0.8f;
        profile.low = 0.1f; profile.high = 0.2f; profile.gain = 1;
        opticalfx::gpu::TransferStats stats;
        const auto actual = backend->RenderBokeh(rgb, width, height, profile.aperture,
            profile.low, profile.high, profile.gain, profile.color_space, &stats, profile.cat_eye);
        const auto expected = opticalfx::RenderFixedBokeh(rgb, profile);
        const auto bank = opticalfx::BuildCatEyeBank(profile.aperture, profile.cat_eye);
        EXPECT_EQ(stats.uploaded_bytes, rgb.size() * 3 * sizeof(float) +
            bank.psfs.size() * bank.psfs.front().weights.size() * sizeof(float));
        EXPECT_EQ(stats.downloaded_bytes, rgb.size() * 3 * sizeof(float));
        for (size_t i = 0; i < actual.size(); ++i) {
            EXPECT_NEAR(actual[i].x, expected[i].x, 3e-4f) << i;
            EXPECT_NEAR(actual[i].y, expected[i].y, 3e-5f) << i;
            EXPECT_NEAR(actual[i].z, expected[i].z, 3e-5f) << i;
        }
    }
}

TEST(OpenClCoC, MatchesCpuAndCountsTransfers) {
    std::unique_ptr<opticalfx::gpu::OpenClBackend> backend;
    try { backend = std::make_unique<opticalfx::gpu::OpenClBackend>(); }
    catch (const std::runtime_error& error) {
        const std::string message = error.what();
        if (message == "OpenCL loader unavailable" || message == "No OpenCL platform" ||
            message == "No OpenCL GPU device") GTEST_SKIP() << message;
        throw;
    }
    const std::vector<float> depth = {0.01f, 0.05f, 1.0f, 3.0f, 7.0f,
        std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(), -1.0f};
    for (double focus : {3.0, std::numeric_limits<double>::infinity()}) {
        opticalfx::Camera camera;
        camera.focus_distance_m = focus;
        camera.frame_width_px = 1920;
        camera.max_radius_px = 8.0f;
        opticalfx::gpu::TransferStats stats;
        const auto actual = backend->CircleOfConfusion(depth, camera, &stats);
        const auto expected = opticalfx::Defocus(camera).RadiusMap(depth);
        EXPECT_EQ(stats.uploaded_bytes, depth.size() * sizeof(float));
        EXPECT_EQ(stats.downloaded_bytes, depth.size() * sizeof(float));
        ASSERT_EQ(actual.size(), expected.size());
        for (size_t i = 0; i < actual.size(); ++i)
            EXPECT_NEAR(actual[i], expected[i], 2e-5f) << i;
    }
}

TEST(OpenClDepthBokeh, MatchesCpuLayersAndCountsTransfers) {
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
    std::vector<float> coc(width * height);
    rgb[0] = {1000, -5, 3}; coc[0] = -2.25f;
    rgb[2 * width + 3] = {8, -1, 4}; coc[2 * width + 3] = 1.5f;
    rgb.back() = {5, 2, -0.5f}; coc.back() = -0.75f;
    coc[1] = std::numeric_limits<float>::quiet_NaN();
    for (float cat_eye : {0.0f, 0.8f}) {
        opticalfx::DepthBokehSettings settings;
        settings.aperture = {2.25f, 5, 19, 0.25f};
        settings.cat_eye = cat_eye;
        settings.low = 0.1f; settings.high = 0.2f;
        opticalfx::gpu::TransferStats stats;
        const auto actual = backend->RenderDepthBokeh(rgb, coc, width, height, settings, &stats);
        const auto expected = opticalfx::RenderDepthBokeh(rgb, coc, width, height, settings);
        size_t bank_bytes = 0;
        for (int r = 0; r <= 3; ++r) {
            auto aperture = settings.aperture;
            aperture.radius = static_cast<float>(r);
            const auto bank = opticalfx::BuildCatEyeBank(aperture, cat_eye);
            for (const auto& psf : bank.psfs) bank_bytes += psf.weights.size() * sizeof(float);
        }
        EXPECT_EQ(stats.uploaded_bytes, rgb.size() * 4 * sizeof(float) +
            bank_bytes + 4 * sizeof(int));
        EXPECT_EQ(stats.downloaded_bytes, rgb.size() * 6 * sizeof(float));
        for (size_t i = 0; i < rgb.size(); ++i) for (int c = 0; c < 3; ++c) {
            const float near = c == 0 ? actual.near[i].x : c == 1 ? actual.near[i].y : actual.near[i].z;
            const float far = c == 0 ? actual.far[i].x : c == 1 ? actual.far[i].y : actual.far[i].z;
            const float near_ref = c == 0 ? expected.near[i].x : c == 1 ? expected.near[i].y : expected.near[i].z;
            const float far_ref = c == 0 ? expected.far[i].x : c == 1 ? expected.far[i].y : expected.far[i].z;
            EXPECT_NEAR(near, near_ref, 3e-4f) << i;
            EXPECT_NEAR(far, far_ref, 3e-4f) << i;
        }
    }
    opticalfx::DepthBokehSettings zero;
    zero.aperture.radius = 0;
    const auto empty = backend->RenderDepthBokeh(rgb, coc, width, height, zero);
    for (size_t i = 0; i < rgb.size(); ++i) {
        EXPECT_EQ(empty.near[i].x, 0);
        EXPECT_EQ(empty.far[i].x, 0);
    }
}

TEST(OpenClDepthBokeh, ZOcclusionMatchesCpuComposite) {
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
    std::vector<float> depth(width * height, 8.0f);
    rgb[2 * width + 2] = {20, -2, 5}; depth[2 * width + 2] = 12.0f;
    rgb[2 * width + 4] = {9, 1, -0.5f}; depth[2 * width + 4] = 2.0f;
    depth[2 * width + 3] = 4.0f;
    opticalfx::Camera camera;
    camera.focus_distance_m = 4;
    opticalfx::DepthBokehSettings settings;
    settings.aperture = {2.0f, 5, 0, 0};
    settings.low = 0.1f; settings.high = 0.2f;
    for (float tolerance : {0.0f, 20.0f}) {
        settings.depth_tolerance_m = tolerance;
        camera.frame_width_px = width;
        camera.max_radius_px = settings.aperture.radius;
        const auto coc = opticalfx::Defocus(camera).RadiusMap(depth);
        opticalfx::gpu::TransferStats stats;
        const auto layers = backend->RenderDepthBokeh(rgb, coc, width, height,
            settings, &stats, &depth, &camera);
        const auto expected = opticalfx::RenderDepthComposite(rgb, depth, width, height, camera, settings);
        if (tolerance == 0) EXPECT_EQ(layers.far[2 * width + 3].x, 0);
        else EXPECT_GT(layers.far[2 * width + 3].x, 0);
        EXPECT_EQ(stats.downloaded_bytes, rgb.size() * 6 * sizeof(float));
        size_t bank_bytes = 0;
        for (int r = 0; r <= 2; ++r) {
            auto aperture = settings.aperture; aperture.radius = static_cast<float>(r);
            for (const auto& psf : opticalfx::BuildCatEyeBank(aperture, 0).psfs)
                bank_bytes += psf.weights.size() * sizeof(float);
        }
        EXPECT_EQ(stats.uploaded_bytes, rgb.size() * 5 * sizeof(float) +
            bank_bytes + 3 * sizeof(int));
        for (size_t i = 0; i < rgb.size(); ++i) {
            const auto highlight = opticalfx::ExtractHighlight(rgb[i], settings.low,
                settings.high, 1, settings.color_space).rgb;
            const auto moved = coc[i] != 0 ? highlight : opticalfx::Vec3{};
            const auto actual = rgb[i] + layers.near[i] + layers.far[i] - moved;
            EXPECT_NEAR(actual.x, expected[i].x, 3e-4f) << i;
            EXPECT_NEAR(actual.y, expected[i].y, 3e-4f) << i;
            EXPECT_NEAR(actual.z, expected[i].z, 3e-4f) << i;
        }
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
