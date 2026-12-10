#include "bokeh/cat_eye.h"

#include <cmath>
#include <stdexcept>

namespace opticalfx {

CatEyeBank BuildCatEyeBank(const Aperture& aperture, float cat_eye) {
    if (!std::isfinite(cat_eye) || cat_eye < 0 || cat_eye > 1) {
        throw std::invalid_argument("Cat-eye strength must be in [0, 1]");
    }
    const int grid_size = cat_eye == 0 ? 1 : 5;
    const float shift = -0.6f * aperture.radius * cat_eye;
    return {grid_size, BuildFieldPsfBank(aperture, grid_size, shift)};
}

Psf SampleCatEyePsf(const CatEyeBank& bank, int frame_width, int frame_height,
                    int source_x, int source_y) {
    if (frame_width < 1 || frame_height < 1 || source_x < 0 || source_y < 0 ||
        source_x >= frame_width || source_y >= frame_height) {
        throw std::invalid_argument("Source outside frame");
    }
    const float x = frame_width == 1 ? 0.5f :
        static_cast<float>(source_x) / (frame_width - 1);
    const float y = frame_height == 1 ? 0.5f :
        static_cast<float>(source_y) / (frame_height - 1);
    return SampleFieldPsf(bank.psfs, bank.grid_size, x, y);
}

} // namespace opticalfx
