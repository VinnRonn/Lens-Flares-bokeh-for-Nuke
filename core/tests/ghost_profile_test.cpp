#include "lens/ghost_profile.h"

#include <gtest/gtest.h>

namespace opticalfx {
namespace {

TEST(GhostProfile, RecoversSyntheticOverlappingGhosts) {
    constexpr int width = 17, height = 13;
    const std::vector<Ghost> truth{{-0.6f, 3.2f, {0.5f, 1, 1.5f}, 0.3f},
                                   {0.35f, 2.4f, {1.5f, 1, 0.5f}, 0.2f}};
    std::vector<GhostCalibrationFrame> frames;
    for (Vec2 source : {Vec2{20, 4}, Vec2{-3, 10}, Vec2{8, -4}}) {
        const Vec2 center{8, 6};
        const Vec3 rgb{12, -6, 3};
        frames.push_back({RenderGhosts(width, height, source, rgb, truth, &center),
                          source, rgb, center});
    }
    GhostFitOptions options;
    options.factor_min = -1; options.factor_max = 1;
    options.radius_min = 1; options.radius_max = 5;
    auto fit = FitGhostProfile(width, height, frames,
                              {{-0.55f, 3.0f}, {0.3f, 2.2f}}, options);
    EXPECT_TRUE(fit.metrics.converged);
    EXPECT_LT(fit.metrics.relative_rmse, 1e-3);
    EXPECT_NEAR(fit.ghosts[0].position_factor, -0.6f, 2e-3f);
    EXPECT_NEAR(fit.ghosts[1].radius_px, 2.4f, 2e-2f);
    EXPECT_NEAR(fit.ghosts[0].tint.x + fit.ghosts[0].tint.y + fit.ghosts[0].tint.z, 3, 1e-5f);
}

TEST(GhostProfile, RejectsUninformativeCalibration) {
    const Vec2 center{2, 2};
    GhostCalibrationFrame frame{{}, center, {1, 1, 1}, center};
    frame.reference.resize(25);
    EXPECT_THROW(FitGhostProfile(5, 5, {frame}, {Ghost{}}), std::invalid_argument);
}

} // namespace
} // namespace opticalfx
