#include "lens/bokeh_profile.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace opticalfx {
namespace {

double Dot64(Vec3 a, Vec3 b) { return double(a.x) * b.x + double(a.y) * b.y + double(a.z) * b.z; }
bool Finite(Vec3 v) { return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z); }

void Validate(const BokehProfile& p) {
    if (p.width <= 0 || p.height <= 0 || !std::isfinite(p.gain) || p.gain < 0 ||
        !std::isfinite(p.low) || !std::isfinite(p.high) || p.high <= p.low ||
        !std::isfinite(p.aperture.radius) || p.aperture.radius < 0 || p.aperture.radius > 16 ||
        !std::isfinite(p.cat_eye) || p.cat_eye < 0 || p.cat_eye > 1)
        throw std::invalid_argument("Invalid fixed bokeh profile");
    RasterizePsf(p.aperture);
}

struct Score { double error = std::numeric_limits<double>::infinity(), gain = 0; };

Score Evaluate(const std::vector<BokehCalibrationFrame>& frames, BokehProfile p) {
    p.gain = 1;
    double cross = 0, power = 0, target_power = 0;
    std::vector<std::vector<Vec3>> predictions;
    for (const auto& frame : frames) {
        predictions.push_back(RenderFixedBokeh(frame.rgb, p));
        for (size_t i = 0; i < frame.reference.size(); ++i) {
            cross += Dot64(predictions.back()[i], frame.reference[i]);
            power += Dot64(predictions.back()[i], predictions.back()[i]);
            target_power += Dot64(frame.reference[i], frame.reference[i]);
        }
    }
    const double gain = power > 0 ? std::max(0.0, cross / power) : 0;
    return {std::max(0.0, target_power - 2 * gain * cross + gain * gain * power), gain};
}

} // namespace

std::vector<Vec3> RenderFixedBokeh(const std::vector<Vec3>& rgb, const BokehProfile& p) {
    Validate(p);
    if (rgb.size() != static_cast<size_t>(p.width) * p.height)
        throw std::invalid_argument("Bokeh input dimensions mismatch");
    const CatEyeBank bank = BuildCatEyeBank(p.aperture, p.cat_eye);
    std::vector<Vec3> output(rgb.size());
    for (int y = 0; y < p.height; ++y) for (int x = 0; x < p.width; ++x) {
        const Vec3 highlight = ExtractHighlight(rgb[size_t(y) * p.width + x], p.low, p.high,
                                                 p.gain, p.color_space).rgb;
        if (highlight.x == 0 && highlight.y == 0 && highlight.z == 0) continue;
        const Psf psf = SampleCatEyePsf(bank, p.width, p.height, x, y);
        const int side = 2 * psf.half_size + 1;
        for (int dy = -psf.half_size; dy <= psf.half_size; ++dy) {
            const int yy = y + dy;
            if (yy < 0 || yy >= p.height) continue;
            for (int dx = -psf.half_size; dx <= psf.half_size; ++dx) {
                const int xx = x + dx;
                if (xx < 0 || xx >= p.width) continue;
                const float weight = psf.weights[size_t(dy + psf.half_size) * side + dx + psf.half_size];
                Vec3& out = output[size_t(yy) * p.width + xx];
                out.x += highlight.x * weight; out.y += highlight.y * weight; out.z += highlight.z * weight;
            }
        }
    }
    return output;
}

BokehFitResult FitBokehProfile(const std::vector<BokehCalibrationFrame>& frames,
                               const BokehProfile& initial, const BokehFitOptions& options) {
    Validate(initial);
    if (frames.empty() || options.refinements < 0 || options.refinements > 12 ||
        !std::isfinite(options.radius_min) || !std::isfinite(options.radius_max) ||
        !std::isfinite(options.cat_eye_min) || !std::isfinite(options.cat_eye_max) ||
        options.radius_min < 0 || options.radius_min >= options.radius_max || options.radius_max > 16 ||
        options.cat_eye_min < 0 || options.cat_eye_min >= options.cat_eye_max || options.cat_eye_max > 1 ||
        initial.aperture.radius < options.radius_min || initial.aperture.radius > options.radius_max ||
        initial.cat_eye < options.cat_eye_min || initial.cat_eye > options.cat_eye_max)
        throw std::invalid_argument("Invalid bokeh calibration settings");
    double target_power = 0;
    for (const auto& frame : frames) {
        if (frame.rgb.size() != static_cast<size_t>(initial.width) * initial.height ||
            frame.reference.size() != frame.rgb.size())
            throw std::invalid_argument("Bokeh calibration dimensions mismatch");
        for (size_t i = 0; i < frame.rgb.size(); ++i) {
            if (!Finite(frame.rgb[i]) || !Finite(frame.reference[i]))
                throw std::invalid_argument("Nonfinite bokeh calibration frame");
            target_power += Dot64(frame.reference[i], frame.reference[i]);
        }
    }
    if (target_power == 0) throw std::invalid_argument("Empty bokeh reference");
    BokehProfile best = initial;
    Score score = Evaluate(frames, best);
    if (score.gain <= 0) throw std::invalid_argument("Initial bokeh response is uncorrelated");
    BokehFitMetrics metrics;
    metrics.evaluations = 1;
    metrics.initial_relative_rmse = std::sqrt(score.error / target_power);
    float rlo = options.radius_min, rhi = options.radius_max;
    float clo = options.cat_eye_min, chi = options.cat_eye_max;
    for (int level = 0; level <= options.refinements; ++level) {
        const int radius_samples = level == 0 ? 33 : 5;
        const int cat_eye_samples = level == 0 ? 9 : 5;
        metrics.radius_step = (rhi - rlo) / (radius_samples - 1);
        metrics.cat_eye_step = (chi - clo) / (cat_eye_samples - 1);
        for (int ri = 0; ri < radius_samples; ++ri) for (int ci = 0; ci < cat_eye_samples; ++ci) {
            BokehProfile candidate = initial;
            candidate.aperture.radius = rlo + ri * metrics.radius_step;
            candidate.cat_eye = clo + ci * metrics.cat_eye_step;
            Score trial = Evaluate(frames, candidate);
            ++metrics.evaluations;
            if (trial.error < score.error) { best = candidate; score = trial; }
        }
        rlo = std::max(options.radius_min, best.aperture.radius - metrics.radius_step);
        rhi = std::min(options.radius_max, best.aperture.radius + metrics.radius_step);
        clo = std::max(options.cat_eye_min, best.cat_eye - metrics.cat_eye_step);
        chi = std::min(options.cat_eye_max, best.cat_eye + metrics.cat_eye_step);
    }
    best.gain = static_cast<float>(score.gain);
    metrics.rmse = std::sqrt(score.error / (target_power > 0 ? frames.size() * size_t(initial.width) * initial.height * 3 : 1));
    metrics.relative_rmse = std::sqrt(score.error / target_power);
    metrics.at_bound = std::abs(best.aperture.radius - options.radius_min) < 1e-6f ||
        std::abs(best.aperture.radius - options.radius_max) < 1e-6f ||
        std::abs(best.cat_eye - options.cat_eye_min) < 1e-6f ||
        std::abs(best.cat_eye - options.cat_eye_max) < 1e-6f;
    BokehProfile endpoint = best; endpoint.gain = 1; endpoint.cat_eye = options.cat_eye_min;
    double baseline = 0, delta = 0;
    for (const auto& frame : frames) {
        const auto a = RenderFixedBokeh(frame.rgb, endpoint);
        endpoint.cat_eye = options.cat_eye_max;
        const auto b = RenderFixedBokeh(frame.rgb, endpoint);
        endpoint.cat_eye = options.cat_eye_min;
        for (size_t i = 0; i < a.size(); ++i) {
            baseline += Dot64(a[i], a[i]);
            delta += Dot64({b[i].x-a[i].x,b[i].y-a[i].y,b[i].z-a[i].z},
                         {b[i].x-a[i].x,b[i].y-a[i].y,b[i].z-a[i].z});
        }
    }
    metrics.cat_eye_endpoint_relative_change = std::sqrt(delta / std::max(baseline, 1e-30));
    return {best, metrics};
}

} // namespace opticalfx

