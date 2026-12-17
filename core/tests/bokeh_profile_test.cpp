#include "lens/bokeh_profile.h"

#include <gtest/gtest.h>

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

} // namespace
} // namespace opticalfx
