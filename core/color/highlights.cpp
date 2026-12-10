#include "color/highlights.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace opticalfx {

HighlightResult ExtractHighlight(Vec3 rgb, float low, float high, float gain,
                                 LinearRgbSpace space) {
    const float width = high - low;
    if (!std::isfinite(low) || !std::isfinite(high) || !std::isfinite(gain) ||
        !std::isfinite(width) || width <= 0.0f || gain < 0.0f ||
        !std::isfinite(rgb.x) || !std::isfinite(rgb.y) || !std::isfinite(rgb.z)) {
        throw std::invalid_argument("Expected finite RGB and parameters, low < high, gain >= 0");
    }

    float r, g, b;
    switch (space) {
        case LinearRgbSpace::ACEScg:
            r = 0.2722287168f; g = 0.6740817658f; b = 0.0536895174f;
            break;
        case LinearRgbSpace::Rec709:
            r = 0.2126f; g = 0.7152f; b = 0.0722f;
            break;
        default:
            throw std::invalid_argument("Unsupported linear RGB space");
    }
    const float y = (rgb.x * r + rgb.y * g) + rgb.z * b;
    const float normalized = (y - low) / width;
    if (!std::isfinite(y) || !std::isfinite(normalized)) {
        throw std::overflow_error("Luminance exceeds float32 range");
    }
    const float t = std::clamp(normalized, 0.0f, 1.0f);
    const float mask = t * t * (3.0f - 2.0f * t);
    const float scale = mask * gain;
    const Vec3 out{rgb.x * scale, rgb.y * scale, rgb.z * scale};
    if (!std::isfinite(out.x) || !std::isfinite(out.y) || !std::isfinite(out.z)) {
        throw std::overflow_error("Highlights exceed float32 range");
    }
    return {mask, out};
}

}  // namespace opticalfx
