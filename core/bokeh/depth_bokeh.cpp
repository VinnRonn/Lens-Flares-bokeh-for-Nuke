#include "bokeh/depth_bokeh.h"

#include "bokeh/cat_eye.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace opticalfx {
namespace {
void ValidateSize(size_t image_size, size_t guide_size, int width, int height) {
    if (width <= 0 || height <= 0 || static_cast<size_t>(width) * height != image_size ||
        guide_size != image_size) throw std::invalid_argument("Invalid image or guide dimensions");
}

DepthBokehLayers Splat(const std::vector<Vec3>& highlights, const std::vector<float>& coc,
                       int width, int height, const DepthBokehSettings& settings,
                       const std::vector<float>* depth, float focal_z, float tolerance) {
    const int half = static_cast<int>(std::ceil(settings.aperture.radius));
    std::vector<CatEyeBank> banks;
    banks.reserve(half + 1);
    for (int r = 0; r <= half; ++r) {
        Aperture aperture = settings.aperture;
        aperture.radius = static_cast<float>(r);
        banks.push_back(BuildCatEyeBank(aperture, settings.cat_eye));
    }
    DepthBokehLayers layers{std::vector<Vec3>(highlights.size()),
                             std::vector<Vec3>(highlights.size())};
    for (int sy = 0; sy < height; ++sy) for (int sx = 0; sx < width; ++sx) {
        const size_t source = static_cast<size_t>(sy) * width + sx;
        const float signed_radius = coc[source];
        const Vec3 value = highlights[source];
        if (!std::isfinite(signed_radius) || signed_radius == 0 ||
            settings.aperture.radius == 0 || (value.x == 0 && value.y == 0 && value.z == 0)) continue;
        const float radius = std::min(std::abs(signed_radius), settings.aperture.radius);
        const int lower = static_cast<int>(std::floor(radius));
        const int upper = std::min(lower + 1, half);
        const float fraction = radius - lower;
        const Psf a = SampleCatEyePsf(banks[lower], width, height, sx, sy);
        const Psf b = SampleCatEyePsf(banks[upper], width, height, sx, sy);
        auto& target = signed_radius < 0 ? layers.near : layers.far;
        for (int dy = -half; dy <= half; ++dy) for (int dx = -half; dx <= half; ++dx) {
            const int x = sx + dx, y = sy + dy;
            if (x < 0 || y < 0 || x >= width || y >= height) continue;
            const size_t dest = static_cast<size_t>(y) * width + x;
            if (depth) {
                const float source_z = (*depth)[source], dest_z = (*depth)[dest];
                if (dest_z > focal_z && dest_z < source_z &&
                    static_cast<double>(source_z) - dest_z > tolerance) continue;
            }
            const float aw = std::abs(dx) <= a.half_size && std::abs(dy) <= a.half_size ?
                a.weights[static_cast<size_t>(dy + a.half_size) * (2 * a.half_size + 1) + dx + a.half_size] : 0;
            const float bw = std::abs(dx) <= b.half_size && std::abs(dy) <= b.half_size ?
                b.weights[static_cast<size_t>(dy + b.half_size) * (2 * b.half_size + 1) + dx + b.half_size] : 0;
            const float weight = aw + fraction * (bw - aw);
            target[dest] = target[dest] + value * weight;
        }
    }
    return layers;
}
} // namespace

DepthBokehLayers RenderDepthBokeh(const std::vector<Vec3>& rgb,
                                   const std::vector<float>& coc, int width, int height,
                                   const DepthBokehSettings& settings) {
    ValidateSize(rgb.size(), coc.size(), width, height);
    std::vector<Vec3> highlights;
    highlights.reserve(rgb.size());
    for (const Vec3& pixel : rgb)
        highlights.push_back(ExtractHighlight(pixel, settings.low, settings.high,
                                              settings.gain, settings.color_space).rgb);
    return Splat(highlights, coc, width, height, settings, nullptr, 0, 0);
}

std::vector<Vec3> RenderDepthComposite(const std::vector<Vec3>& rgb,
                                        const std::vector<float>& depth, int width, int height,
                                        Camera camera, const DepthBokehSettings& settings) {
    ValidateSize(rgb.size(), depth.size(), width, height);
    if (!std::isfinite(settings.gain) || settings.gain < 0 ||
        !std::isfinite(settings.depth_tolerance_m) || settings.depth_tolerance_m < 0 ||
        !std::isfinite(settings.depth_tolerance_m / camera.meters_per_unit))
        throw std::invalid_argument("Invalid composite controls");
    camera.frame_width_px = width;
    camera.max_radius_px = settings.aperture.radius;
    const auto coc = Defocus(camera).RadiusMap(depth);
    std::vector<Vec3> highlights;
    highlights.reserve(rgb.size());
    for (const Vec3& pixel : rgb)
        highlights.push_back(ExtractHighlight(pixel, settings.low, settings.high,
                                              1, settings.color_space).rgb);
    const float focal_z = static_cast<float>(camera.focal_length_mm / 1000 / camera.meters_per_unit);
    const auto layers = Splat(highlights, coc, width, height, settings, &depth, focal_z,
                              settings.depth_tolerance_m / static_cast<float>(camera.meters_per_unit));
    std::vector<Vec3> result(rgb.size());
    for (size_t i = 0; i < rgb.size(); ++i) {
        const Vec3 moved = settings.aperture.radius > 0 && std::isfinite(coc[i]) && coc[i] != 0 ?
            highlights[i] : Vec3{};
        result[i] = rgb[i] + (layers.near[i] + layers.far[i] - moved) * settings.gain;
    }
    return result;
}
} // namespace opticalfx
