#ifndef OPTICALFX_CORE_COLOR_HIGHLIGHTS_H
#define OPTICALFX_CORE_COLOR_HIGHLIGHTS_H

#include "common/types.h"

namespace opticalfx {

enum class LinearRgbSpace { ACEScg, Rec709 };

struct HighlightResult {
    float mask;
    Vec3 rgb;
};

// Float32 scene-linear extraction. Throws std::invalid_argument for invalid
// parameters/input and std::overflow_error for non-finite intermediate/output.
HighlightResult ExtractHighlight(Vec3 rgb, float low = 1.0f,
                                 float high = 2.0f, float gain = 1.0f,
                                 LinearRgbSpace space = LinearRgbSpace::ACEScg);

}  // namespace opticalfx
#endif
