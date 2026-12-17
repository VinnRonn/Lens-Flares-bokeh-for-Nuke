#include "lens/ghost_profile.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace opticalfx {
namespace {

bool Finite(Vec2 v) { return std::isfinite(v.x) && std::isfinite(v.y); }
bool Finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }
double Channel(Vec3 v, int c) { return c == 0 ? v.x : c == 1 ? v.y : v.z; }
struct Evaluation {
    double mse = std::numeric_limits<double>::infinity();
    std::vector<std::array<double, 3>> gains;
};

Evaluation Evaluate(int width, int height, const std::vector<GhostCalibrationFrame>& frames,
                    const std::vector<Ghost>& geometry) {
    const size_t count = geometry.size();
    const size_t pixels = static_cast<size_t>(width) * height;
    const size_t rows = pixels * frames.size();
    std::vector<std::vector<double>> basis(count, std::vector<double>(rows));
    for (size_t g = 0; g < count; ++g) {
        Ghost unit = geometry[g]; unit.tint = {1, 1, 1}; unit.intensity = 1;
        for (size_t f = 0; f < frames.size(); ++f) {
            const auto layer = RenderGhosts(width, height, frames[f].source, {1, 1, 1},
                                            {unit}, &frames[f].optical_center);
            for (size_t p = 0; p < pixels; ++p) basis[g][f * pixels + p] = layer[p].x;
        }
        double power = 0;
        for (double value : basis[g]) power += value * value;
        if (power == 0) return {};
    }
    Evaluation result;
    result.gains.resize(count);
    double squared_error = 0;
    for (int c = 0; c < 3; ++c) {
        std::vector<std::vector<double>> gram(count, std::vector<double>(count));
        std::vector<double> rhs(count), gain(count);
        for (size_t row = 0; row < rows; ++row) {
            const size_t f = row / pixels, p = row % pixels;
            const double color = Channel(frames[f].source_rgb, c);
            const double target = Channel(frames[f].reference[p], c);
            for (size_t i = 0; i < count; ++i) {
                const double a = basis[i][row] * color;
                rhs[i] += a * target;
                for (size_t j = 0; j < count; ++j)
                    gram[i][j] += a * basis[j][row] * color;
            }
        }
        for (int iteration = 0; iteration < 128; ++iteration) {
            double change = 0, maximum = 1;
            for (size_t i = 0; i < count; ++i) {
                if (gram[i][i] == 0) continue;
                double residual = rhs[i];
                for (size_t j = 0; j < count; ++j) residual -= gram[i][j] * gain[j];
                const double updated = std::max(0.0, gain[i] + residual / gram[i][i]);
                change = std::max(change, std::abs(updated - gain[i]));
                gain[i] = updated;
                maximum = std::max(maximum, updated);
            }
            if (change <= 1e-10 * maximum) break;
        }
        for (size_t i = 0; i < count; ++i) result.gains[i][c] = gain[i];
        for (size_t row = 0; row < rows; ++row) {
            const size_t f = row / pixels, p = row % pixels;
            double predicted = 0;
            for (size_t i = 0; i < count; ++i)
                predicted += basis[i][row] * Channel(frames[f].source_rgb, c) * gain[i];
            const double delta = predicted - Channel(frames[f].reference[p], c);
            squared_error += delta * delta;
        }
    }
    result.mse = squared_error / (rows * 3);
    return result;
}

} // namespace

GhostFitResult FitGhostProfile(int width, int height,
                              const std::vector<GhostCalibrationFrame>& frames,
                              const std::vector<Ghost>& initial, const GhostFitOptions& options) {
    if (width <= 0 || height <= 0 || frames.empty() || initial.empty() ||
        options.max_sweeps <= 0 || !std::isfinite(options.factor_min) ||
        !std::isfinite(options.factor_max) || !std::isfinite(options.radius_min) ||
        !std::isfinite(options.radius_max) || options.factor_min >= options.factor_max ||
        options.radius_min <= 0 || options.radius_min >= options.radius_max)
        throw std::invalid_argument("Invalid ghost calibration settings");
    double target_power = 0;
    bool off_axis = false;
    for (const auto& frame : frames) {
        if (frame.reference.size() != static_cast<size_t>(width) * height ||
            !Finite(frame.source) || !Finite(frame.source_rgb) || !Finite(frame.optical_center))
            throw std::invalid_argument("Invalid ghost calibration frame");
        off_axis |= std::abs(frame.source.x - frame.optical_center.x) > 1e-6f ||
                    std::abs(frame.source.y - frame.optical_center.y) > 1e-6f;
        for (Vec3 pixel : frame.reference) {
            if (!Finite(pixel)) throw std::invalid_argument("Nonfinite calibration layer");
            target_power += static_cast<double>(pixel.x) * pixel.x +
                            static_cast<double>(pixel.y) * pixel.y +
                            static_cast<double>(pixel.z) * pixel.z;
        }
    }
    if (!off_axis || target_power == 0) throw std::invalid_argument("Uninformative ghost calibration");
    std::vector<Ghost> geometry = initial;
    for (const Ghost& ghost : geometry) {
        if (ghost.position_factor < options.factor_min || ghost.position_factor > options.factor_max ||
            ghost.radius_px < options.radius_min || ghost.radius_px > options.radius_max)
            throw std::invalid_argument("Initial geometry outside bounds");
    }
    const double target_rms = std::sqrt(target_power / (frames.size() * static_cast<size_t>(width) * height * 3));
    Evaluation best = Evaluate(width, height, frames, geometry);
    if (!std::isfinite(best.mse)) throw std::invalid_argument("Initial ghost has no visible support");
    GhostFitResult result;
    auto& metrics = result.metrics;
    metrics.evaluations = 1;
    metrics.initial_relative_rmse = std::sqrt(best.mse) / target_rms;
    float factor_step = (options.factor_max - options.factor_min) / 16;
    float radius_step = (options.radius_max - options.radius_min) / 16;
    for (int sweep = 0; sweep < options.max_sweeps; ++sweep) {
        bool improved = false;
        for (size_t g = 0; g < geometry.size(); ++g) for (int parameter = 0; parameter < 2; ++parameter)
            for (int sign : {-1, 1}) {
                auto candidate = geometry;
                float& value = parameter == 0 ? candidate[g].position_factor : candidate[g].radius_px;
                const float lo = parameter == 0 ? options.factor_min : options.radius_min;
                const float hi = parameter == 0 ? options.factor_max : options.radius_max;
                value = std::clamp(value + sign * (parameter == 0 ? factor_step : radius_step), lo, hi);
                Evaluation evaluated = Evaluate(width, height, frames, candidate);
                ++metrics.evaluations;
                if (evaluated.mse < best.mse) {
                    geometry = std::move(candidate); best = std::move(evaluated); improved = true;
                }
            }
        metrics.sweeps = sweep + 1;
        if (!improved) { factor_step *= 0.5f; radius_step *= 0.5f; }
        if (factor_step <= 1e-5f && radius_step <= 1e-3f) {
            metrics.converged = true; break;
        }
    }
    metrics.factor_step = factor_step; metrics.radius_step = radius_step;
    metrics.rmse = std::sqrt(best.mse); metrics.relative_rmse = metrics.rmse / target_rms;
    for (size_t g = 0; g < geometry.size(); ++g) {
        auto& ghost = geometry[g];
        const auto& gains = best.gains[g];
        const double intensity = (gains[0] + gains[1] + gains[2]) / 3;
        ghost.intensity = static_cast<float>(intensity);
        ghost.tint = intensity > 0 ? Vec3{static_cast<float>(gains[0] / intensity),
                                         static_cast<float>(gains[1] / intensity),
                                         static_cast<float>(gains[2] / intensity)} : Vec3{1, 1, 1};
        metrics.at_bound |= std::abs(ghost.position_factor - options.factor_min) <= 1e-5f ||
                            std::abs(ghost.position_factor - options.factor_max) <= 1e-5f ||
                            std::abs(ghost.radius_px - options.radius_min) <= 1e-5f ||
                            std::abs(ghost.radius_px - options.radius_max) <= 1e-5f;
    }
    result.ghosts = std::move(geometry);
    return result;
}

} // namespace opticalfx
