#pragma once

#include "bokeh/psf.h"
#include "camera/defocus.h"
#include "color/highlights.h"

#include <vector>

namespace opticalfx {

struct DepthBokehSettings {
    Aperture aperture{8, 0, 0, 0};
    float cat_eye = 0;
    float low = 1;
    float high = 2;
    float gain = 1;
    LinearRgbSpace color_space = LinearRgbSpace::ACEScg;
    float depth_tolerance_m = 0;
};

struct DepthBokehLayers {
    std::vector<Vec3> near;
    std::vector<Vec3> far;
};

// RGB and guide are row-major with width * height samples. CoC is signed pixels.
DepthBokehLayers RenderDepthBokeh(const std::vector<Vec3>& rgb,
                                   const std::vector<float>& coc, int width, int height,
                                   const DepthBokehSettings& settings = {});

// Depth is linear camera-space Z in camera units. Output replaces moved highlights.
std::vector<Vec3> RenderDepthComposite(const std::vector<Vec3>& rgb,
                                        const std::vector<float>& depth, int width, int height,
                                        Camera camera,
                                        const DepthBokehSettings& settings = {});

} // namespace opticalfx
