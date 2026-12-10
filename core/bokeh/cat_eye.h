#pragma once

#include "bokeh/psf.h"

namespace opticalfx {

struct CatEyeBank {
    int grid_size = 1;
    std::vector<Psf> psfs;
};

// Matches RND-004: zero strength uses one centered PSF, otherwise a 5x5 bank.
CatEyeBank BuildCatEyeBank(const Aperture& aperture, float cat_eye);

// Source coordinates are pixel centers in the full frame. A one-pixel axis
// samples the optical center. Returned weights sum to one before edge cropping.
Psf SampleCatEyePsf(const CatEyeBank& bank, int frame_width, int frame_height,
                    int source_x, int source_y);

} // namespace opticalfx
