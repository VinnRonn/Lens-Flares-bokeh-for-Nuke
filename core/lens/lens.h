#pragma once

#include "common/types.h"
#include "flare/flare.h"

#include <array>
#include <vector>

namespace opticalfx {

struct LensDistortion {
    float k1 = 0, k2 = 0, k3 = 0, p1 = 0, p2 = 0;
    float anamorphic = 1;
    const Vec2* center = nullptr;
};

enum class WarpDirection { Distort, Undistort };
enum class FlareOrder { BeforeFlare, AfterFlare };

// Pixel centers use upper-left (0,0). Failed inversion and out-of-frame
// bilinear taps contribute black. RGB values remain scene-linear and signed.
Vec2 DistortPoint(Vec2 point, int width, int height, const LensDistortion& lens);
std::vector<Vec3> WarpDistortion(const std::vector<Vec3>& rgb, int width, int height,
                                 const LensDistortion& lens, WarpDirection direction);
// STMap u=0..1 maps left to right, v=0..1 maps bottom to top.
std::vector<Vec3> WarpStmap(const std::vector<Vec3>& rgb, int width, int height,
                            const std::vector<Vec2>& uv, int output_width, int output_height);
std::vector<Vec3> RenderLensGhosts(int width, int height, Vec2 source, Vec3 rgb,
                                   const std::vector<Ghost>& ghosts, const LensDistortion& lens,
                                   FlareOrder order, const Vec2* center = nullptr);

struct ChromaticAberration {
    std::array<float, 3> scales_rgb{{1, 1, 1}};
    std::array<float, 3> radii_rgb{{0, 0, 0}};
    const Vec2* center = nullptr;
};

// Per-channel circular PSF convolution precedes inverse scale sampling.
std::vector<Vec3> ApplyChromatic(const std::vector<Vec3>& rgb, int width, int height,
                                 const ChromaticAberration& model);

} // namespace opticalfx
