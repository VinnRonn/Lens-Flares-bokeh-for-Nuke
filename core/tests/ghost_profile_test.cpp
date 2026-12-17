#include "lens/ghost_profile.h"
#include "lens/profile_json.h"

#include <gtest/gtest.h>
#include <filesystem>
#include <fstream>
#include <iterator>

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

TEST(GhostProfile, JsonRoundTripAndUnknownField) {
    GhostProfileDocument p;
    p.width = 17; p.height = 13;
    p.ghosts = {{-0.6f, 3.2f, {0.5f, 1, 1.5f}, 0.3f}};
    const auto json = SaveGhostProfileJson(p);
    const auto restored = LoadGhostProfileJson(json);
    const Vec2 source{20, 4}, center{8, 6};
    const Vec3 rgb{12, -6, 3};
    const auto a = RenderGhosts(p.width, p.height, source, rgb, p.ghosts, &center);
    const auto b = RenderGhosts(restored.width, restored.height, source, rgb, restored.ghosts, &center);
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) EXPECT_NEAR(a[i].x, b[i].x, 1e-6f);
    std::string extra = json;
    extra.insert(extra.find("\"ghosts\""), "\"unexpected\":1,");
    EXPECT_THROW(LoadGhostProfileJson(extra), std::invalid_argument);
}

TEST(GhostProfile, LoadsPythonSyntheticProfile) {
    const auto path = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() /
        "rnd/RND-001-highlight-extraction/profile-synthetic-ghosts.json";
    std::ifstream file(path);
    ASSERT_TRUE(file.good());
    const std::string json(std::istreambuf_iterator<char>{file}, {});
    const auto p = LoadGhostProfileJson(json);
    EXPECT_EQ(p.width, 97);
    EXPECT_EQ(p.height, 65);
    ASSERT_EQ(p.ghosts.size(), 3u);
    EXPECT_NEAR(p.ghosts[0].position_factor, -0.7f, 1e-4f);
}

TEST(GhostProfile, MatchesNumpyReferencePixels) {
    const Vec2 source{20, 4}, center{8, 6};
    const Ghost ghost{-0.6f, 3.2f, {0.5f, 1, 1.5f}, 0.3f};
    const auto output = RenderGhosts(17, 13, source, {12, -6, 3}, {ghost}, &center);
    EXPECT_NEAR(output[6 * 17 + 1].x, 1.3172883987f, 2e-6f);
    EXPECT_NEAR(output[6 * 17 + 2].y, -0.929882884f, 2e-6f);
    EXPECT_NEAR(output[5 * 17 + 1].z, 0.369882375f, 2e-6f);
}

} // namespace
} // namespace opticalfx
