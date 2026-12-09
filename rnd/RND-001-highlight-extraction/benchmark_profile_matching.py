"""Fit a synthetic ghost profile and validate it at an unseen source position."""

import argparse
import json
import platform
import struct
import time
import zlib
from dataclasses import asdict
from pathlib import Path

import numpy as np

from flare import Ghost, render_ghosts_cpu
from opencl_backend import OpenCLHighlights
from profile_matching import CalibrationFrame, fit_ghost_profile, load_profile, save_profile


SHAPE = (65, 97)
COLOR = (24, 16, 8)
SOURCES = ((102, 12), (-8, 53), (78, -15))
TRUTH = (Ghost(-0.70, 8.5, (0.25, 0.6, 1), 0.4),
         Ghost(-0.34, 6, (1, 0.3, 0.2), 0.25),
         Ghost(0.42, 9.5, (0.25, 1, 0.4), 0.2))
INITIAL = (Ghost(-0.63, 9.5, (0.25, 0.6, 1), 0.4),
           Ghost(-0.39, 5, (1, 0.3, 0.2), 0.25),
           Ghost(0.47, 8.5, (0.25, 1, 0.4), 0.2))
NOISE_SIGMA = 0.002
FACTOR_BOUNDS = (-1.2, 1.2)
RADIUS_BOUNDS = (2, 14)


def write_reference(panels):
    encoded = []
    for panel in panels:
        positive = np.maximum(0, panel)
        encoded.append(np.rint(255 * (positive / (1 + positive)) ** (1 / 2.2)).astype(np.uint8)
                       .repeat(3, axis=0).repeat(3, axis=1))
    gap = np.full((encoded[0].shape[0], 5, 3), 32, dtype=np.uint8)
    preview = np.concatenate((encoded[0], gap, encoded[1], gap, encoded[2], gap, encoded[3]), axis=1)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    height, width = preview.shape[:2]
    scanlines = b"".join(b"\x00" + row.tobytes() for row in preview)
    Path(__file__).with_name("reference-profile-matching.png").write_bytes(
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
        reference = render_ghosts_cpu(SHAPE, source, COLOR, TRUTH)
        noisy = reference + rng.normal(0, NOISE_SIGMA, reference.shape).astype(np.float32)
        frames.append(CalibrationFrame(noisy, source, COLOR))
    start = time.perf_counter()
    profile, metrics = fit_ghost_profile(
        frames, INITIAL, factor_bounds=FACTOR_BOUNDS, radius_bounds=RADIUS_BOUNDS,
    )
    fit_ms = (time.perf_counter() - start) * 1000
    profile_path = Path(__file__).with_name("profile-synthetic-ghosts.json")
    save_profile(profile_path, profile)
    restored = load_profile(profile_path)
    holdout = (105, 50)
    truth = render_ghosts_cpu(SHAPE, holdout, COLOR, TRUTH)
    initial = render_ghosts_cpu(SHAPE, holdout, COLOR, INITIAL)
    fitted = render_ghosts_cpu(SHAPE, holdout, COLOR, restored.ghosts)
    relative_error = float(np.linalg.norm(fitted - truth) / np.linalg.norm(truth))
    assert metrics["converged"] and relative_error < 0.005
    with OpenCLHighlights() as renderer:
        actual = renderer.render_ghosts(SHAPE, holdout, COLOR, restored.ghosts)
    np.testing.assert_allclose(actual, fitted, rtol=4e-6, atol=2e-6)
    if args.reference:
        write_reference((truth, initial, actual, np.abs(actual - truth) * 8))
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "color_space": profile.color_space,
        "shape": SHAPE,
        "seed": 42,
        "noise_sigma": NOISE_SIGMA,
        "source_rgb": COLOR,
        "calibration_source_positions": SOURCES,
        "holdout_source_position": holdout,
        "factor_bounds": FACTOR_BOUNDS,
        "radius_bounds": RADIUS_BOUNDS,
        "truth": [asdict(ghost) for ghost in TRUTH],
        "initial": [asdict(ghost) for ghost in INITIAL],
        "fit_ms": round(fit_ms, 3),
        "fit": metrics,
        "holdout_relative_rmse": relative_error,
        "holdout_max_rgb_error": float(np.max(np.abs(fitted - truth))),
        "gpu_max_error_vs_cpu": float(np.max(np.abs(actual - fitted))),
        "profile_file": profile_path.name,
    }, indent=2))


if __name__ == "__main__":
    main()
