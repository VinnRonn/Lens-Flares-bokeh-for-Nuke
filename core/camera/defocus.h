#pragma once

#include <vector>

namespace opticalfx {

struct Camera {
    double focal_length_mm = 50;
    double focus_distance_m = 3;
    double f_stop = 2.8;
    double sensor_width_mm = 36;
    double meters_per_unit = 1;
    int frame_width_px = 1920;
    float max_radius_px = 3.402823466e38f;
};

// Linear camera-space Z. Negative radius is near; positive radius is far.
// +infinity focus is supported as the thin-lens limit.
class Defocus {
public:
    explicit Defocus(const Camera& camera);
    float Radius(float depth) const;
    std::vector<float> RadiusMap(const std::vector<float>& depth) const;

private:
    float focal_z_;
    float focus_z_;
    float scale_px_;
    float infinity_coefficient_px_;
    float limit_;
    bool infinite_focus_;
};

} // namespace opticalfx
