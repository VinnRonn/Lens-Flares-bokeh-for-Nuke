#pragma once

#include "common/types.h"

#include <vector>

namespace opticalfx {

struct Ghost {
    float position_factor = 0;
    float radius_px = 1;
    Vec3 tint{1, 1, 1};
    float intensity = 1;
};

struct Ray {
    float rotation = 0; // degrees clockwise in image coordinates
    float length_px = 1;
    float width_px = 1;
    float intensity = 1;
    float falloff = 2;
    Vec3 tint{1, 1, 1};
};

struct Diffraction : Ray {
    int blades = 6;
};

// Row-major scene-linear RGB additive layers; (0,0) is the upper-left pixel center.
// The optical center defaults to ((width-1)/2, (height-1)/2).
std::vector<Vec3> RenderGhosts(int width, int height, Vec2 source, Vec3 rgb,
                               const std::vector<Ghost>& ghosts,
                               const Vec2* optical_center = nullptr);
std::vector<Vec3> RenderDiffraction(int width, int height, Vec2 source, Vec3 rgb,
                                   const Diffraction* diffraction = nullptr,
                                   const Ray* streak = nullptr);

} // namespace opticalfx
