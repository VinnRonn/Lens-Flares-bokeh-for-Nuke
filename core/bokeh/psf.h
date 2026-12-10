#pragma once

#include <vector>

namespace opticalfx {

struct Aperture {
    float radius = 0;
    int blades = 0;
    float rotation_degrees = 0;
    float roundness = 0;
};

struct Psf {
    int half_size = 0;
    std::vector<float> weights; // Row major, (2 * half_size + 1)^2.
};

Psf RasterizePsf(const Aperture& aperture, float pupil_x = 0, float pupil_y = 0);

// Positions span [-1, 1] on each axis. The caller supplies pupil shift.
std::vector<Psf> BuildFieldPsfBank(const Aperture& aperture, int grid_size,
                                   float pupil_shift);
Psf SampleFieldPsf(const std::vector<Psf>& bank, int grid_size,
                   float x, float y);

} // namespace opticalfx
