#include "bokeh/depth_bokeh.h"

#include <gtest/gtest.h>

#include <numeric>

namespace opticalfx {
namespace {
float Sum(const std::vector<Vec3>& pixels) {
    float total = 0;
    for (const auto& pixel : pixels) total += pixel.x;
    return total;
}

TEST(DepthBokeh, SplitsSignedLayersAndPreservesEnergy) {
    std::vector<Vec3> rgb(9 * 9);
    std::vector<float> coc(rgb.size());
    rgb[3 * 9 + 3] = {4, -2, 8};
    rgb[5 * 9 + 5] = {5, 5, 5};
    coc[3 * 9 + 3] = -1.5f;
    coc[5 * 9 + 5] = 2.25f;
    DepthBokehSettings settings;
    settings.aperture = {3, 5, 19, 0};
    settings.cat_eye = 0.75f;
    settings.low = -1;
    settings.high = 0;
    const auto layers = RenderDepthBokeh(rgb, coc, 9, 9, settings);
    EXPECT_NEAR(Sum(layers.near), 4, 1e-5);
    EXPECT_NEAR(Sum(layers.far), 5, 1e-5);
    EXPECT_NEAR(layers.near[3 * 9 + 3].y / layers.near[3 * 9 + 3].x, -0.5, 1e-6);
    EXPECT_EQ(layers.far[3 * 9 + 3].y, layers.far[3 * 9 + 3].x);
}

TEST(DepthBokeh, MatchesRND006NumPyFractionalCatEyeReference) {
    std::vector<Vec3> rgb(9 * 9);
    std::vector<float> coc(rgb.size());
    rgb[4 * 9 + 4] = {5, 5, 5};
    coc[4 * 9 + 4] = 1.5f;
    DepthBokehSettings settings;
    settings.aperture = {3, 5, 19, 0};
    settings.cat_eye = 0.75f;
    settings.low = 0;
    settings.high = 1;
    const auto layers = RenderDepthBokeh(rgb, coc, 9, 9, settings);
    EXPECT_NEAR(layers.far[4 * 9 + 4].x, 1.32896185f, 1e-6);
    EXPECT_NEAR(layers.far[4 * 9 + 5].x, 0.61229509f, 1e-6);
    EXPECT_NEAR(layers.far[5 * 9 + 5].x, 0.21748634f, 1e-6);
    EXPECT_NEAR(layers.far[4 * 9 + 6].x, 0.04918033f, 1e-6);
    EXPECT_NEAR(Sum(layers.far), 5, 1e-5);
}

TEST(DepthBokeh, OcclusionAndToleranceMatchPrototypeRules) {
    constexpr int width = 25, height = 11;
    std::vector<Vec3> rgb(width * height);
    std::vector<float> depth(rgb.size(), 7);
    rgb[5 * width + 13] = {4, 4, 4};
    DepthBokehSettings settings;
    settings.aperture = {5, 0, 0, 0};
    settings.low = 0;
    settings.high = 1;
    Camera camera;
    camera.focus_distance_m = 3;
    camera.focal_length_mm = 500;
    camera.f_stop = 0.5;
    const auto open = RenderDepthComposite(rgb, depth, width, height, camera, settings);
    for (int y = 0; y < height; ++y) for (int x = 0; x < 12; ++x)
        depth[y * width + x] = 3;
    const auto blocked = RenderDepthComposite(rgb, depth, width, height, camera, settings);
    EXPECT_GT(open[5 * width + 11].x, 0);
    EXPECT_FLOAT_EQ(blocked[5 * width + 11].x, 0);
    EXPECT_NEAR(blocked[5 * width + 12].x, 0.050955415f, 1e-6);
    EXPECT_NEAR(blocked[5 * width + 13].x, 0.050955296f, 1e-6);
    EXPECT_NEAR(Sum(blocked), 2.75318464f, 1e-5);
    EXPECT_NEAR(Sum(open), 4, 1e-5);
    EXPECT_LT(Sum(blocked), Sum(open));
    settings.depth_tolerance_m = 4;
    const auto tolerated = RenderDepthComposite(rgb, depth, width, height, camera, settings);
    EXPECT_NEAR(tolerated[5 * width + 11].x, open[5 * width + 11].x, 1e-6);
}

TEST(DepthBokeh, ZeroApertureRadiusPreservesSignedHdrSource) {
    const std::vector<Vec3> rgb = {{4, -2, 8}, {0, 0, 0}, {3, 1, -1}};
    const std::vector<float> depth(rgb.size(), 7);
    DepthBokehSettings settings;
    settings.aperture.radius = 0;
    settings.low = -1;
    settings.high = 0;
    const auto output = RenderDepthComposite(rgb, depth, 3, 1, Camera{}, settings);
    ASSERT_EQ(output.size(), rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) {
        EXPECT_FLOAT_EQ(output[i].x, rgb[i].x);
        EXPECT_FLOAT_EQ(output[i].y, rgb[i].y);
        EXPECT_FLOAT_EQ(output[i].z, rgb[i].z);
    }
}
} // namespace
} // namespace opticalfx
