"""Fit a synthetic cat-eye profile and validate at unused field positions."""

import argparse
import json
import platform
import struct
import time
import zlib
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from aperture import render_bokeh_cpu
from bokeh_matching import (
    BokehCalibrationFrame, BokehProfile, fit_bokeh_profile, load_bokeh_profile, save_bokeh_profile,
)
from opencl_backend import OpenCLHighlights


SHAPE = (49, 65)
COLOR = (24, -2, 8)
SOURCES = ((32, 24), (12, 10), (53, 37))
HOLDOUT = ((51, 11), (14, 37))
TRUTH = BokehProfile(SHAPE, radius=4.7, cat_eye=0.74, gain=1.25, blades=5,
                     rotation=19, roundness=0.25)
INITIAL = replace(TRUTH, radius=5.5, cat_eye=0.35, gain=1)
NOISE_SIGMA = 0.0005


def point_scene(positions):
    rgb = np.zeros((*SHAPE, 3), dtype=np.float32)
    for x, y in positions:
        rgb[y, x] = COLOR
    return rgb


def write_reference(panels):
    encoded = []
    for panel in panels:
        positive = np.maximum(0, panel)
        encoded.append(np.rint(255 * (positive / (1 + positive)) ** (1 / 2.2)).astype(np.uint8)
                       .repeat(4, axis=0).repeat(4, axis=1))
    gap = np.full((encoded[0].shape[0], 5, 3), 32, dtype=np.uint8)
    preview = np.concatenate((encoded[0], gap, encoded[1], gap, encoded[2], gap, encoded[3]), axis=1)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    height, width = preview.shape[:2]
    scanlines = b"".join(b"\x00" + row.tobytes() for row in preview)
    Path(__file__).with_name("reference-bokeh-matching.png").write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(42)
    frames = []
    for source in SOURCES:
        rgb = point_scene([source])
        target = render_bokeh_cpu(rgb, **TRUTH.render_settings())
        noisy = target + rng.normal(0, NOISE_SIGMA, target.shape).astype(np.float32)
        frames.append(BokehCalibrationFrame(rgb, noisy))
    start = time.perf_counter()
    fitted, metrics = fit_bokeh_profile(frames, INITIAL, radius_bounds=(3, 6), refinements=5)
    fit_ms = (time.perf_counter() - start) * 1000
    profile_path = Path(__file__).with_name("profile-synthetic-bokeh.json")
    save_bokeh_profile(profile_path, fitted)
    restored = load_bokeh_profile(profile_path)
    rgb = point_scene(HOLDOUT)
    truth = render_bokeh_cpu(rgb, **TRUTH.render_settings())
    initial = render_bokeh_cpu(rgb, **INITIAL.render_settings())
    result = render_bokeh_cpu(rgb, **restored.render_settings())
    relative_error = float(np.linalg.norm(result - truth) / np.linalg.norm(truth))
    assert relative_error < 0.025
    with OpenCLHighlights() as renderer:
        actual = renderer.render_bokeh(rgb, **restored.render_settings())
    np.testing.assert_allclose(actual, result, rtol=4e-6, atol=2e-6)
    if args.reference:
        write_reference((truth, initial, actual, np.abs(actual - truth) * 8))
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "seed": 42,
        "noise_sigma": NOISE_SIGMA,
        "source_rgb": COLOR,
        "calibration_positions": SOURCES,
        "holdout_positions": HOLDOUT,
        "radius_bounds": [3, 6],
        "cat_eye_bounds": [0, 1],
        "truth": asdict(TRUTH),
        "initial": asdict(INITIAL),
        "fitted": asdict(fitted),
        "fit_ms": round(fit_ms, 3),
        "fit": metrics,
        "holdout_relative_rmse": relative_error,
        "holdout_max_rgb_error": float(np.max(np.abs(result - truth))),
        "gpu_max_error_vs_cpu": float(np.max(np.abs(actual - result))),
        "profile_file": profile_path.name,
    }, indent=2))


if __name__ == "__main__":
    main()
