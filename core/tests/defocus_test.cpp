#include "camera/defocus.h"

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace opticalfx {
namespace {

TEST(DefocusTest, MatchesNumPyFiniteFocusReference) {
    const Defocus defocus(Camera{});
    const auto actual = defocus.RadiusMap({0.2f, 1.0f, 3.0f, 5.0f,
                                          std::numeric_limits<float>::infinity()});
    const std::vector<float> expected = {-112.99434662f, -16.14204979f, 0.0f,
                                         3.22841001f, 8.07102489f};
    for (std::size_t i = 0; i < expected.size(); ++i) {
        EXPECT_NEAR(actual[i], expected[i], 2e-5f);
    }
}

TEST(DefocusTest, DepthUnitsClippingAndInvalidDepth) {
    Camera camera;
    camera.meters_per_unit = 0.01;
    camera.max_radius_px = 2.5f;
    const Defocus defocus(camera);
    const float inf = std::numeric_limits<float>::infinity();
    const float nan = std::numeric_limits<float>::quiet_NaN();
    EXPECT_EQ(defocus.RadiusMap({nan, -inf, -1, 0, 5, 20, 300, inf}),
              (std::vector<float>{0, 0, 0, 0, 0, -2.5f, 0, 2.5f}));
    camera.max_radius_px = 0;
    EXPECT_FLOAT_EQ(Defocus(camera).Radius(100), 0);
}

TEST(DefocusTest, InfiniteFocusUsesThinLensLimit) {
    Camera camera;
    camera.focus_distance_m = std::numeric_limits<double>::infinity();
    const Defocus defocus(camera);
    const double pupil_radius_px = (50.0 / 2.8) * (0.5 * 1920 / 36);
    EXPECT_NEAR(defocus.Radius(1), -pupil_radius_px * 0.05, 2e-6);
    EXPECT_FLOAT_EQ(defocus.Radius(std::numeric_limits<float>::infinity()), 0);
}

TEST(DefocusTest, RejectsInvalidCamera) {
    Camera camera;
    camera.focus_distance_m = 0.05;
    EXPECT_THROW((void)Defocus{camera}, std::invalid_argument);
    camera = Camera{};
    camera.f_stop = 0;
    EXPECT_THROW((void)Defocus{camera}, std::invalid_argument);
    camera = Camera{};
    camera.sensor_width_mm = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW((void)Defocus{camera}, std::invalid_argument);
    camera = Camera{};
    camera.frame_width_px = 0;
    EXPECT_THROW((void)Defocus{camera}, std::invalid_argument);
}

} // namespace
} // namespace opticalfx
