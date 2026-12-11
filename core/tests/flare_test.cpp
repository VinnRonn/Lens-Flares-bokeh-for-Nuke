#include "flare/flare.h"

#include <gtest/gtest.h>

namespace opticalfx {
namespace {

TEST(Flare, GhostOffscreenAndSignedHdr) {
    const Ghost ghost{-1, 2, {0.5f, 1, 2}, 0.25f};
    const Vec2 center{2, 1};
    const auto frame = RenderGhosts(5, 3, {5, 1}, {8, -4, 2}, {ghost}, &center);
    // Ghost center is (-1, 1); only its right tail is inside the frame.
    EXPECT_NEAR(frame[5].x, 0.5625f, 1e-6f);
    EXPECT_NEAR(frame[5].y, -0.5625f, 1e-6f);
    EXPECT_NEAR(frame[5].z, 0.5625f, 1e-6f);
    EXPECT_EQ(frame[7].x, 0);
}

TEST(Flare, GhostOverlapAdds) {
    const Ghost ghost{0, 1, {1, 1, 1}, 1};
    const auto frame = RenderGhosts(3, 3, {20, 20}, {2, 3, 4}, {ghost, ghost});
    EXPECT_FLOAT_EQ(frame[4].x, 4);
    EXPECT_FLOAT_EQ(frame[4].y, 6);
}

TEST(Flare, DiffractionCenterAndStreakAdd) {
    Diffraction diffraction;
    diffraction.blades = 4;
    diffraction.rotation = 0;
    diffraction.length_px = 4;
    diffraction.width_px = 1;
    diffraction.intensity = 0.5f;
    Ray streak;
    streak.length_px = 4;
    streak.width_px = 1;
    streak.intensity = 0.25f;
    const auto frame = RenderDiffraction(5, 5, {2, 2}, {8, -4, 2}, &diffraction, &streak);
    EXPECT_FLOAT_EQ(frame[12].x, 6);
    EXPECT_FLOAT_EQ(frame[12].y, -3);
    EXPECT_FLOAT_EQ(frame[12].z, 1.5f);
    const auto streak_only = RenderDiffraction(5, 5, {2, 2}, {8, -4, 2}, nullptr, &streak);
    EXPECT_GT(frame[13].x, streak_only[13].x);
}

TEST(Flare, DiffractionSourceOutsideFrame) {
    Ray streak;
    streak.length_px = 4;
    streak.width_px = 1;
    const auto frame = RenderDiffraction(3, 3, {-1, 1}, {4, 2, 1}, nullptr, &streak);
    EXPECT_NEAR(frame[3].x, 4 * 0.75f * 0.75f, 1e-6f);
    EXPECT_NEAR(frame[5].x, 0.25f, 1e-6f);
}

TEST(Flare, RejectsInvalidControls) {
    Ghost ghost;
    ghost.radius_px = 0;
    EXPECT_THROW(RenderGhosts(3, 3, {1, 1}, {1, 1, 1}, {ghost}), std::invalid_argument);
    Diffraction diffraction;
    diffraction.blades = 2;
    EXPECT_THROW(RenderDiffraction(3, 3, {1, 1}, {1, 1, 1}, &diffraction), std::invalid_argument);
}

TEST(Flare, MatchesRND008AndRND009NumPyPixels) {
    const std::vector<Ghost> ghosts{{-0.5f, 2.5f, {0.5f, 1, 2}, 0.25f},
                                    {0.25f, 1.5f, {1, 0.5f, 1}, 0.5f}};
    const auto ghost = RenderGhosts(7, 5, {9.25f, 1.5f}, {8, -4, 2}, ghosts);
    EXPECT_NEAR(ghost[2 * 7 + 1].x, 0.620156288f, 2e-6f);
    EXPECT_NEAR(ghost[2 * 7 + 4].x, 2.90655160f, 2e-6f);
    EXPECT_NEAR(ghost[0].x, 0.035156272f, 2e-6f);
    Diffraction diffraction;
    diffraction.blades = 5; diffraction.rotation = 11;
    diffraction.length_px = 5; diffraction.width_px = 1.5f;
    diffraction.intensity = 0.4f;
    Ray streak;
    streak.rotation = -8; streak.length_px = 6; streak.width_px = 1;
    streak.intensity = 0.2f; streak.falloff = 1.5f;
    streak.tint = {0.2f, 0.5f, 1};
    const auto rays = RenderDiffraction(7, 5, {-1.25f, 2.5f}, {8, -4, 2},
                                         &diffraction, &streak);
    EXPECT_NEAR(rays[2 * 7 + 1].x, 0.91129005f, 2e-5f);
    EXPECT_NEAR(rays[2 * 7 + 1].y, -0.56439698f, 2e-5f);
    EXPECT_NEAR(rays[2 * 7 + 4].z, 0.015191115f, 2e-5f);
    EXPECT_NEAR(rays[0].x, 0.615923166f, 2e-5f);
}

} // namespace
} // namespace opticalfx
