#pragma once

#include "flare/flare.h"

#include <vector>

namespace opticalfx {

struct GhostCalibrationFrame {
    std::vector<Vec3> reference; // isolated additive layer, row-major scene-linear RGB
    Vec2 source;
    Vec3 source_rgb;
    Vec2 optical_center;
};

struct GhostFitOptions {
    float factor_min = -2, factor_max = 2;
    float radius_min = 0.5f, radius_max = 64;
    int max_sweeps = 160;
};

struct GhostFitMetrics {
    double rmse = 0;
    double relative_rmse = 0;
    double initial_relative_rmse = 0;
    int evaluations = 0;
    int sweeps = 0;
    bool converged = false;
    bool at_bound = false;
    float factor_step = 0;
    float radius_step = 0;
};

struct GhostFitResult {
    std::vector<Ghost> ghosts;
    GhostFitMetrics metrics;
};

GhostFitResult FitGhostProfile(int width, int height,
                              const std::vector<GhostCalibrationFrame>& frames,
                              const std::vector<Ghost>& initial,
                              const GhostFitOptions& options = {});

} // namespace opticalfx
