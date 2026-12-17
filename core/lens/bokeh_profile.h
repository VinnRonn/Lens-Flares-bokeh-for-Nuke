#pragma once

#include "bokeh/cat_eye.h"
#include "color/highlights.h"
#include "common/types.h"

#include <vector>

namespace opticalfx {

struct BokehProfile {
    int width = 0, height = 0;
    Aperture aperture;
    float cat_eye = 0, gain = 1;
    float low = 1, high = 2;
    LinearRgbSpace color_space = LinearRgbSpace::ACEScg;
};

struct BokehCalibrationFrame {
    std::vector<Vec3> rgb, reference;
};

struct BokehFitOptions {
    float radius_min = 0, radius_max = 16;
    float cat_eye_min = 0, cat_eye_max = 1;
    int refinements = 5;
};

struct BokehFitMetrics {
    double rmse = 0, relative_rmse = 0, initial_relative_rmse = 0;
    double cat_eye_endpoint_relative_change = 0;
    int evaluations = 0;
    float radius_step = 0, cat_eye_step = 0;
    bool at_bound = false;
};

struct BokehFitResult {
    BokehProfile profile;
    BokehFitMetrics metrics;
};

std::vector<Vec3> RenderFixedBokeh(const std::vector<Vec3>& rgb,
                                    const BokehProfile& profile);
BokehFitResult FitBokehProfile(const std::vector<BokehCalibrationFrame>& frames,
                               const BokehProfile& initial,
                               const BokehFitOptions& options = {});

} // namespace opticalfx
