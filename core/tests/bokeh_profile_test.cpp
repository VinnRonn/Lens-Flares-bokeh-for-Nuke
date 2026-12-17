#include "lens/bokeh_profile.h"
#include "lens/profile_json.h"

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <iterator>

namespace opticalfx {
namespace {

TEST(BokehProfileTest, RecoversSyntheticRadiusAndCatEye) {
    BokehProfile truth;
    truth.width = 19; truth.height = 15;
    truth.aperture.radius = 3;
    truth.cat_eye = 0.5f;
    truth.gain = 1.7f;
    BokehCalibrationFrame frame;
    frame.rgb.resize(size_t(truth.width) * truth.height);
    for (auto [x, y] : {std::pair{2, 2}, {16, 3}, {3, 12}, {15, 11}})
        frame.rgb[size_t(y) * truth.width + x] = {8, 6, 4};
    frame.reference = RenderFixedBokeh(frame.rgb, truth);
    BokehProfile initial = truth;
    initial.aperture.radius = 2.5f;
    initial.cat_eye = 0.25f;
    initial.gain = 1;
    BokehFitOptions options;
    options.radius_min = 2; options.radius_max = 4;
    options.cat_eye_min = 0.25f; options.cat_eye_max = 0.75f;
    const auto fit = FitBokehProfile({frame}, initial, options);
    EXPECT_LT(fit.metrics.relative_rmse, 1e-4);
    EXPECT_NEAR(fit.profile.aperture.radius, truth.aperture.radius, 0.03f);
    EXPECT_NEAR(fit.profile.cat_eye, truth.cat_eye, 0.03f);
    EXPECT_NEAR(fit.profile.gain, truth.gain, 1e-3f);
    EXPECT_GT(fit.metrics.cat_eye_endpoint_relative_change, 0.01);
}

TEST(BokehProfileTest, RejectsEmptyReference) {
    BokehProfile profile; profile.width = 5; profile.height = 5;
    BokehCalibrationFrame frame;
    frame.rgb.resize(25); frame.reference.resize(25);
    EXPECT_THROW(FitBokehProfile({frame}, profile), std::invalid_argument);
}

TEST(BokehProfileTest, RecoversWithDefaultSearchBounds) {
    BokehProfile truth;
    truth.width = 19; truth.height = 15; truth.aperture.radius = 3;
    truth.cat_eye = 0.5f; truth.gain = 1.7f;
    BokehCalibrationFrame frame;
    frame.rgb.resize(size_t(truth.width) * truth.height);
    for (auto [x, y] : {std::pair{2, 2}, {16, 3}, {3, 12}, {15, 11}})
        frame.rgb[size_t(y) * truth.width + x] = {8, 6, 4};
    frame.reference = RenderFixedBokeh(frame.rgb, truth);
    BokehProfile initial = truth;
    initial.aperture.radius = 2.5f; initial.cat_eye = 0.25f;
    const auto fit = FitBokehProfile({frame}, initial);
    EXPECT_LT(fit.metrics.relative_rmse, 1e-4);
    EXPECT_NEAR(fit.profile.aperture.radius, truth.aperture.radius, 0.03f);
    EXPECT_NEAR(fit.profile.cat_eye, truth.cat_eye, 0.03f);
}

TEST(BokehProfileTest, JsonRoundTripAndUnknownField) {
    BokehProfile p;
    p.width = 19; p.height = 15; p.aperture.radius = 3;
    p.aperture.blades = 5; p.aperture.rotation_degrees = 19;
    p.aperture.roundness = 0.25f; p.cat_eye = 0.5f;
    p.color_space = LinearRgbSpace::Rec709;
    const auto json = SaveBokehProfileJson(p);
    const auto restored = LoadBokehProfileJson(json);
    EXPECT_EQ(restored.width, p.width);
    EXPECT_EQ(restored.aperture.blades, 5);
    std::vector<Vec3> rgb(size_t(p.width) * p.height);
    rgb[2 * p.width + 2] = {8, 6, 4};
    const auto original = RenderFixedBokeh(rgb, p);
    const auto loaded = RenderFixedBokeh(rgb, restored);
    ASSERT_EQ(original.size(), loaded.size());
    for (size_t i = 0; i < original.size(); ++i)
        EXPECT_NEAR(original[i].x, loaded[i].x, 1e-6f);
    std::string extra = json;
    extra.insert(extra.find('}'), ",\"unexpected\":1");
    EXPECT_THROW(LoadBokehProfileJson(extra), std::invalid_argument);
}

TEST(BokehProfileTest, LoadsPythonSyntheticProfile) {
    const auto path = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
        "rnd/RND-001-highlight-extraction/profile-synthetic-bokeh.json";
    std::ifstream file(path);
    ASSERT_TRUE(file.good());
    const std::string json(std::istreambuf_iterator<char>{file}, {});
    const auto p = LoadBokehProfileJson(json);
    EXPECT_EQ(p.width, 65);
    EXPECT_EQ(p.height, 49);
    EXPECT_NEAR(p.aperture.radius, 4.69921875f, 1e-6f);
    EXPECT_NEAR(p.cat_eye, 0.73828125f, 1e-6f);
}

TEST(BokehProfileTest, MatchesNumpyReferencePixels) {
    BokehProfile p;
    p.width = 19; p.height = 15; p.aperture.radius = 3;
    p.cat_eye = 0.5f; p.gain = 1.7f;
    std::vector<Vec3> rgb(size_t(p.width) * p.height);
    for (auto [x, y] : {std::pair{2, 2}, {16, 3}, {3, 12}, {15, 11}})
        rgb[size_t(y) * p.width + x] = {8, 6, 4};
    const auto output = RenderFixedBokeh(rgb, p);
    EXPECT_NEAR(output[2 * p.width + 2].x, 0.6083774567f, 2e-6f);
    EXPECT_NEAR(output[4 * p.width + 4].y, 0.3065652251f, 2e-6f);
    EXPECT_NEAR(output[11 * p.width + 15].z, 0.2913345695f, 2e-6f);
}

} // namespace
} // namespace opticalfx
