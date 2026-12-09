"""Compare CPU and OpenCL Brown–Conrady resampling on an HDR grid."""

import json
import platform
from dataclasses import asdict
from functools import partial

import numpy as np

from benchmark import measure
from distortion import LensDistortion, warp_distortion_cpu
from opencl_backend import OpenCLHighlights


MODEL = LensDistortion(k1=0.28, k2=0.06, k3=0.015, p1=-0.018, p2=0.013, anamorphic=1.3)
REPEATS = 3


def grid_scene(shape):
    height, width = shape
    step = max(8, height // 12)
    line_width = max(1, step // 12)
    x = np.arange(width) - width // 2
    y = np.arange(height) - height // 2
    vertical = (x + step // 2) % step
    horizontal = (y + step // 2) % step
    lines = (vertical[None, :] < line_width) | (horizontal[:, None] < line_width)
    background = np.array([0.025, 0.036, 0.05], dtype=np.float32)
    foreground = np.array([1.25, 2.0, 3.5], dtype=np.float32)
    return np.where(lines[..., None], foreground, background)


def main():
    results = []
    with OpenCLHighlights() as renderer:
        for width, height in ((1920, 1080), (3840, 2160)):
            rgb = grid_scene((height, width))
            for direction in ("distort", "undistort"):
                controls = dict(model=MODEL, direction=direction)
                cpu_ms, cpu = measure(partial(warp_distortion_cpu, **controls), rgb, REPEATS)
                gpu_ms, gpu = measure(partial(renderer.warp_distortion, **controls), rgb, REPEATS)
                np.testing.assert_allclose(cpu, gpu, rtol=4e-4, atol=0.003)
                results.append({
                    "resolution": [width, height],
                    "direction": direction,
                    "cpu_ms": round(cpu_ms, 3),
                    "opencl_round_trip_ms": round(gpu_ms, 3),
                    "max_rgb_error": float(np.max(np.abs(cpu - gpu))),
                })
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "repeats": REPEATS,
        "color_space": "ACEScg",
        "model": asdict(MODEL),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
