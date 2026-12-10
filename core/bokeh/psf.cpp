#include "bokeh/psf.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace opticalfx {
namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr int kSubpixels = 8;

void Validate(const Aperture& a) {
    if (!std::isfinite(a.radius) || a.radius < 0 || a.radius > 16 ||
        (a.blades != 0 && (a.blades < 3 || a.blades > 16)) ||
        !std::isfinite(a.rotation_degrees) || !std::isfinite(a.roundness) ||
        a.roundness < 0 || a.roundness > 1) {
        throw std::invalid_argument("Invalid aperture settings");
    }
}
} // namespace

Psf RasterizePsf(const Aperture& a, float pupil_x, float pupil_y) {
    Validate(a);
    if (!std::isfinite(pupil_x) || !std::isfinite(pupil_y)) {
        throw std::invalid_argument("Invalid pupil position");
    }
    const int half = static_cast<int>(std::ceil(a.radius));
    const int side = 2 * half + 1;
    Psf psf{half, std::vector<float>(side * side)};
    const double radius = a.radius;
    const double angle = std::fmod(std::fmod(static_cast<double>(a.rotation_degrees), 360.0) + 360.0, 360.0) * kPi / 180.0;
    const double sector = a.blades ? 2 * kPi / a.blades : 0;
    double total = 0;
    for (int row = 0; row < side; ++row) {
        for (int col = 0; col < side; ++col) {
            int count = 0;
            for (int sy = 0; sy < kSubpixels; ++sy) {
                for (int sx = 0; sx < kSubpixels; ++sx) {
                    const double x = col - half + (sx + 0.5) / kSubpixels - 0.5;
                    const double y = row - half + (sy + 0.5) / kSubpixels - 0.5;
                    double boundary = radius;
                    if (a.blades && a.roundness < 1) {
                        double phase = std::fmod(std::fmod(std::atan2(y, x) - angle, sector) + sector, sector) - sector / 2;
                        const double polygon = radius * std::cos(sector / 2) / std::cos(phase);
                        boundary = polygon + a.roundness * (radius - polygon);
                    }
                    if (std::hypot(x, y) <= boundary + 1e-6 &&
                        std::hypot(x - pupil_x, y - pupil_y) <= radius + 1e-6) {
                        ++count;
                    }
                }
            }
            const float coverage = count / 64.0f;
            psf.weights[row * side + col] = coverage;
            total += coverage;
        }
    }
    if (total == 0) {
        psf.weights[half * side + half] = 1;
        total = 1;
    }
    for (float& weight : psf.weights) weight = static_cast<float>(weight / total);
    return psf;
}

std::vector<Psf> BuildFieldPsfBank(const Aperture& a, int grid_size, float pupil_shift) {
    Validate(a);
    if (grid_size < 1 || !std::isfinite(pupil_shift)) {
        throw std::invalid_argument("Invalid field grid");
    }
    std::vector<Psf> bank;
    bank.reserve(grid_size * grid_size);
    for (int y = 0; y < grid_size; ++y) {
        for (int x = 0; x < grid_size; ++x) {
            const float px = grid_size == 1 ? 0 : pupil_shift * (2.0f * x / (grid_size - 1) - 1);
            const float py = grid_size == 1 ? 0 : pupil_shift * (2.0f * y / (grid_size - 1) - 1);
            bank.push_back(RasterizePsf(a, px, py));
        }
    }
    return bank;
}

Psf SampleFieldPsf(const std::vector<Psf>& bank, int grid_size, float x, float y) {
    if (grid_size < 1 || bank.size() != static_cast<size_t>(grid_size * grid_size) ||
        !std::isfinite(x) || !std::isfinite(y) || x < 0 || x > 1 || y < 0 || y > 1) {
        throw std::invalid_argument("Invalid field sample");
    }
    if (grid_size == 1) return bank.front();
    const float gx = x * (grid_size - 1), gy = y * (grid_size - 1);
    const int ix = std::min(static_cast<int>(gx), grid_size - 2);
    const int iy = std::min(static_cast<int>(gy), grid_size - 2);
    const float tx = gx - ix, ty = gy - iy;
    const auto& tl = bank[iy * grid_size + ix];
    const auto& tr = bank[iy * grid_size + ix + 1];
    const auto& bl = bank[(iy + 1) * grid_size + ix];
    const auto& br = bank[(iy + 1) * grid_size + ix + 1];
    Psf result{tl.half_size, std::vector<float>(tl.weights.size())};
    for (size_t i = 0; i < result.weights.size(); ++i) {
        const float top = tl.weights[i] + tx * (tr.weights[i] - tl.weights[i]);
        const float bottom = bl.weights[i] + tx * (br.weights[i] - bl.weights[i]);
        result.weights[i] = top + ty * (bottom - top);
    }
    return result;
}
} // namespace opticalfx
