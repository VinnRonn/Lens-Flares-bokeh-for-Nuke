#include "camera/defocus.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace opticalfx {
namespace {
bool PositiveFinite(double value) { return std::isfinite(value) && value > 0; }
}

Defocus::Defocus(const Camera& camera) {
    const double focal_m = camera.focal_length_mm / 1000.0;
    infinite_focus_ = std::isinf(camera.focus_distance_m) && camera.focus_distance_m > 0;
    if (!PositiveFinite(camera.focal_length_mm) ||
        !(PositiveFinite(camera.focus_distance_m) || infinite_focus_) ||
        !PositiveFinite(camera.f_stop) || !PositiveFinite(camera.sensor_width_mm) ||
        !PositiveFinite(camera.meters_per_unit) || camera.frame_width_px <= 0 ||
        !std::isfinite(camera.max_radius_px) || camera.max_radius_px < 0 ||
        camera.focus_distance_m <= focal_m) {
        throw std::invalid_argument("Invalid camera parameters");
    }
    const double focal_z = focal_m / camera.meters_per_unit;
    const double focus_z = camera.focus_distance_m / camera.meters_per_unit;
    const double pupil_radius_px = (camera.focal_length_mm / camera.f_stop) *
        (0.5 * camera.frame_width_px / camera.sensor_width_mm);
    const double scale = infinite_focus_ ? 0 :
        pupil_radius_px * focal_m / (camera.focus_distance_m - focal_m);
    const double infinity_coefficient = pupil_radius_px * focal_z;
    const double max_float = std::numeric_limits<float>::max();
    if (!PositiveFinite(focal_z) || focal_z > max_float ||
        (!infinite_focus_ && (!PositiveFinite(focus_z) || focus_z > max_float ||
                              focus_z / focal_z > max_float ||
                              !PositiveFinite(scale) || scale > max_float)) ||
        (infinite_focus_ && (!PositiveFinite(infinity_coefficient) ||
                             infinity_coefficient > max_float))) {
        throw std::invalid_argument("Camera settings exceed float32 range");
    }
    focal_z_ = static_cast<float>(focal_z);
    focus_z_ = static_cast<float>(focus_z);
    if (!infinite_focus_ && !(focal_z_ < focus_z_)) {
        throw std::invalid_argument("Camera settings exceed float32 precision");
    }
    scale_px_ = static_cast<float>(scale);
    infinity_coefficient_px_ = static_cast<float>(infinity_coefficient);
    limit_ = camera.max_radius_px;
}

float Defocus::Radius(float depth) const {
    if (std::isinf(depth) && depth > 0) {
        return infinite_focus_ ? 0.0f : std::min(scale_px_, limit_);
    }
    if (!std::isfinite(depth) || depth <= focal_z_) return 0.0f;
    const double radius = infinite_focus_ ?
        -static_cast<double>(infinity_coefficient_px_) / depth :
        static_cast<double>(scale_px_) *
            ((static_cast<double>(depth) - focus_z_) / depth);
    return static_cast<float>(std::clamp(radius, -static_cast<double>(limit_),
                                        static_cast<double>(limit_)));
}

std::vector<float> Defocus::RadiusMap(const std::vector<float>& depth) const {
    std::vector<float> output;
    output.reserve(depth.size());
    for (float z : depth) output.push_back(Radius(z));
    return output;
}
} // namespace opticalfx
