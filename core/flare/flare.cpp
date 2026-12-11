#include "flare/flare.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace opticalfx {
namespace {

bool Finite(Vec2 v) { return std::isfinite(v.x) && std::isfinite(v.y); }
bool Finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
bool Nonnegative(Vec3 v) { return Finite(v) && v.x >= 0 && v.y >= 0 && v.z >= 0; }
void CheckFrame(int width, int height, Vec2 source, Vec3 rgb) {
    if (width <= 0 || height <= 0 || !Finite(source) || !Finite(rgb))
        throw std::invalid_argument("Invalid flare frame or source");
}
Vec3 Peak(Vec3 rgb, Vec3 tint, float intensity) {
    const Vec3 peak{rgb.x * tint.x * intensity, rgb.y * tint.y * intensity,
                    rgb.z * tint.z * intensity};
    if (!Finite(peak)) throw std::invalid_argument("Flare peak exceeds float range");
    return peak;
}
void CheckRay(const Ray& ray) {
    if (!std::isfinite(ray.rotation) || !std::isfinite(ray.length_px) ||
        !std::isfinite(ray.width_px) || !std::isfinite(ray.falloff) ||
        !std::isfinite(ray.intensity) || ray.length_px <= 0 || ray.width_px <= 0 ||
        ray.falloff <= 0 || ray.intensity < 0 || !Nonnegative(ray.tint))
        throw std::invalid_argument("Invalid flare ray");
}
float Weight(float dx, float dy, float axis_x, float axis_y, const Ray& ray) {
    const float u = std::abs(dx * axis_x + dy * axis_y) / ray.length_px;
    const float v = (dy * axis_x - dx * axis_y) / ray.width_px;
    const float lateral = std::max(0.0f, 1.0f - v * v);
    return std::pow(std::max(0.0f, 1.0f - u), ray.falloff) * lateral * lateral;
}
constexpr double kPi = 3.14159265358979323846;

} // namespace

std::vector<Vec3> RenderGhosts(int width, int height, Vec2 source, Vec3 rgb,
                               const std::vector<Ghost>& ghosts, const Vec2* optical_center) {
    CheckFrame(width, height, source, rgb);
    const Vec2 center = optical_center ? *optical_center :
        Vec2{(width - 1) * 0.5f, (height - 1) * 0.5f};
    if (!Finite(center)) throw std::invalid_argument("Invalid optical center");
    std::vector<Vec3> frame(static_cast<size_t>(width) * height);
    for (const Ghost& ghost : ghosts) {
        if (!std::isfinite(ghost.position_factor) || !std::isfinite(ghost.radius_px) ||
            !std::isfinite(ghost.intensity) || ghost.radius_px <= 0 ||
            ghost.intensity < 0 || !Nonnegative(ghost.tint))
            throw std::invalid_argument("Invalid ghost");
        const Vec2 pos{center.x + ghost.position_factor * (source.x - center.x),
                       center.y + ghost.position_factor * (source.y - center.y)};
        if (!Finite(pos)) throw std::invalid_argument("Ghost position exceeds float range");
        const Vec3 peak = Peak(rgb, ghost.tint, ghost.intensity);
        for (int y = 0; y < height; ++y) {
            const float dy = (y - pos.y) / ghost.radius_px;
            if (std::abs(dy) >= 1) continue;
            for (int x = 0; x < width; ++x) {
                const float dx = (x - pos.x) / ghost.radius_px;
                const float base = std::max(0.0f, 1.0f - dx * dx - dy * dy);
                const float weight = base * base;
                Vec3& out = frame[static_cast<size_t>(y) * width + x];
                out.x += weight * peak.x; out.y += weight * peak.y; out.z += weight * peak.z;
            }
        }
    }
    return frame;
}

std::vector<Vec3> RenderDiffraction(int width, int height, Vec2 source, Vec3 rgb,
                                   const Diffraction* diffraction, const Ray* streak) {
    CheckFrame(width, height, source, rgb);
    if (diffraction) {
        CheckRay(*diffraction);
        if (diffraction->blades < 3 || diffraction->blades > 16)
            throw std::invalid_argument("Diffraction expects 3 to 16 blades");
    }
    if (streak) CheckRay(*streak);
    std::vector<Vec3> frame(static_cast<size_t>(width) * height);
    const Vec3 spike_peak = diffraction ? Peak(rgb, diffraction->tint, diffraction->intensity) : Vec3{};
    const Vec3 streak_peak = streak ? Peak(rgb, streak->tint, streak->intensity) : Vec3{};
    for (int y = 0; y < height; ++y) for (int x = 0; x < width; ++x) {
        const float dx = x - source.x, dy = y - source.y;
        float spike_weight = 0;
        if (diffraction) {
            const double sector = 2 * kPi / diffraction->blades;
            const double start = std::fmod(std::fmod(static_cast<double>(diffraction->rotation), 360.0) + 360.0, 360.0)
                * kPi / 180 + sector / 2;
            const int count = diffraction->blades % 2 ? diffraction->blades : diffraction->blades / 2;
            for (int i = 0; i < count; ++i) {
                const double angle = start + i * sector;
                spike_weight = std::max(spike_weight, Weight(dx, dy, static_cast<float>(std::cos(angle)),
                    static_cast<float>(std::sin(angle)), *diffraction));
            }
        }
        float streak_weight = 0;
        if (streak) {
            const double angle = static_cast<double>(streak->rotation) * kPi / 180;
            streak_weight = Weight(dx, dy, static_cast<float>(std::cos(angle)),
                                   static_cast<float>(std::sin(angle)), *streak);
        }
        frame[static_cast<size_t>(y) * width + x] = {
            spike_weight * spike_peak.x + streak_weight * streak_peak.x,
            spike_weight * spike_peak.y + streak_weight * streak_peak.y,
            spike_weight * spike_peak.z + streak_weight * streak_peak.z};
    }
    return frame;
}

} // namespace opticalfx
