"""Compare PSF sampling methods on sparse scenes with fixed-radius cat-eye."""

import json
import platform

import numpy as np

from aperture import FIELD_GRID, PUPIL_SHIFT, _field_psf_bank, _rasterize_psf, aperture_settings
from benchmark import measure
from opencl_backend import OpenCLHighlights


FRAME_SIZE = 257
POINT_SPACING = 20
SWEEP_Y = 174
REPEATS = 3
OPTICS = dict(radius=8, blades=5, rotation=25, roundness=0.25, cat_eye=0.8)


def direct_psf(settings, cat_eye, x, y):
    pupil_shift = -PUPIL_SHIFT * settings[0] * cat_eye
    scale = 2.0 / (FRAME_SIZE - 1)
    return _rasterize_psf(settings, pupil_shift * (x * scale - 1), pupil_shift * (y * scale - 1))


def grid_psf(bank, x, y, *, interpolate):
    grid_size = bank.shape[0]
    scale = (grid_size - 1) / (FRAME_SIZE - 1)
    gx, gy = x * scale, y * scale
    if not interpolate:
        return bank[int(gy + 0.5), int(gx + 0.5)]
    ix, iy = min(int(gx), grid_size - 2), min(int(gy), grid_size - 2)
    tx, ty = np.float32(gx - ix), np.float32(gy - iy)
    top = bank[iy, ix] + tx * (bank[iy, ix + 1] - bank[iy, ix])
    bottom = bank[iy + 1, ix] + tx * (bank[iy + 1, ix + 1] - bank[iy + 1, ix])
    return top + ty * (bottom - top)


def splat_points(points, psf_at, radius):
    frame = np.zeros((FRAME_SIZE, FRAME_SIZE), dtype=np.float32)
    for x, y in points:
        frame[y - radius:y + radius + 1, x - radius:x + radius + 1] += psf_at(x, y)
    return frame


def render_grid(points, settings, cat_eye, grid_size, *, interpolate):
    bank = _field_psf_bank(settings, cat_eye, grid_size)
    return splat_points(points, lambda x, y: grid_psf(bank, x, y, interpolate=interpolate),
                        settings[-1])


def measure_quality(frame, reference, points, sweep, radius):
    difference = np.abs(frame - reference)
    point_errors = [
        difference[y - radius:y + radius + 1, x - radius:x + radius + 1].sum(dtype=np.float64)
        for x, y in points
    ]
    steps = np.abs(np.diff(sweep, axis=0)).sum(axis=(1, 2), dtype=np.float64)
    energy_errors = np.abs(sweep.sum(axis=(1, 2), dtype=np.float64) - 1)
    return {
        "mean_point_l1_error": float(np.mean(point_errors)),
        "max_point_l1_error": max(point_errors),
        "max_one_pixel_step_l1": float(steps.max()),
        "max_sweep_energy_error": float(energy_errors.max()),
    }


def run():
    radius = OPTICS["radius"]
    cat_eye = OPTICS["cat_eye"]
    settings = aperture_settings(radius, OPTICS["blades"], OPTICS["rotation"], OPTICS["roundness"])
    positions = range(radius, FRAME_SIZE - radius, POINT_SPACING)
    points = [(x, y) for y in positions for x in positions]
    sweep_x = range(radius, FRAME_SIZE - radius)

    def rasterize(x, y):
        return direct_psf(settings, cat_eye, x, y)

    elapsed, reference = measure(lambda sources: splat_points(sources, rasterize, radius),
                                 points, REPEATS)
    reference_sweep = np.array([rasterize(x, SWEEP_Y) for x in sweep_x])
    metrics = {
        "direct": dict(cpu_ms=round(elapsed, 3), **measure_quality(
            reference, reference, points, reference_sweep, radius)),
    }
    frames = {"direct": reference}
    for name, grid_size, interpolate in (
        ("nearest_5x5", FIELD_GRID, False),
        ("bilinear_5x5", FIELD_GRID, True),
        ("bilinear_9x9", 9, True),
    ):
        elapsed, frame = measure(
            lambda sources: render_grid(sources, settings, cat_eye, grid_size, interpolate=interpolate),
            points, REPEATS,
        )
        bank = _field_psf_bank(settings, cat_eye, grid_size)
        sweep = np.array([grid_psf(bank, x, SWEEP_Y, interpolate=interpolate) for x in sweep_x])
        metrics[name] = dict(cpu_ms=round(elapsed, 3), psf_bank_bytes=bank.nbytes,
                             **measure_quality(frame, reference, points, sweep, radius))
        frames[name] = frame

    rgb = np.zeros((FRAME_SIZE, FRAME_SIZE, 3), dtype=np.float32)
    for x, y in points:
        rgb[y, x] = 16.0
    with OpenCLHighlights() as renderer:
        elapsed, output = measure(lambda image: renderer.render_bokeh(image, **OPTICS), rgb, REPEATS)
    gpu_psf = output[..., 0] / 16.0
    np.testing.assert_allclose(gpu_psf, frames["bilinear_5x5"], rtol=3e-6, atol=1e-8)
    report = {
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "repeats": REPEATS,
        "resolution": [FRAME_SIZE, FRAME_SIZE],
        "point_count": len(points),
        "point_spacing_px": POINT_SPACING,
        "sweep_y": SWEEP_Y,
        "sweep_x_range": [sweep_x.start, sweep_x.stop - 1],
        "parameters": OPTICS,
        "cpu_methods": metrics,
        "production_opencl": {
            "round_trip_ms": round(elapsed, 3),
            "max_weight_error_vs_bilinear_5x5": float(np.max(np.abs(gpu_psf - frames["bilinear_5x5"]))),
        },
    }
    return report, frames


if __name__ == "__main__":
    report, _ = run()
    print(json.dumps(report, indent=2))
