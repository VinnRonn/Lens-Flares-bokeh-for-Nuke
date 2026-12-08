import argparse
from functools import partial
import json
import platform
import statistics
import time

import numpy as np

from aperture import render_bokeh_cpu
from highlights import LUMINANCE_WEIGHTS, extract_cpu
from opencl_backend import OpenCLHighlights


def measure(render, image, repeats):
    render(image)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = render(image)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples), result


def main():
    parser = argparse.ArgumentParser(description="Measure standalone HDR extraction or geometric bokeh")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--color-space", choices=LUMINANCE_WEIGHTS, default="ACEScg")
    parser.add_argument("--bokeh", action="store_true", help="Include geometric PSF and direct convolution")
    parser.add_argument("--cat-eye", type=float, default=0.0, help="Cat-eye strength for --bokeh (0–1)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 0 <= args.cat_eye <= 1 or (args.cat_eye and not args.bokeh):
        parser.error("--cat-eye needs --bokeh and a value between 0 and 1")

    rng = np.random.default_rng(42)
    optics = dict(radius=4, blades=5, rotation=25, roundness=0.25, cat_eye=args.cat_eye) if args.bokeh else {}
    settings = dict(color_space=args.color_space, **optics)
    with OpenCLHighlights() as renderer:
        cpu_render = partial(render_bokeh_cpu if args.bokeh else extract_cpu, **settings)
        gpu_render = partial(renderer.render_bokeh if args.bokeh else renderer.extract, **settings)
        results = []
        for width, height in ((1920, 1080), (3840, 2160)):
            image = rng.random((height, width, 3), dtype=np.float32)
            image *= 16
            image -= 2
            cpu_ms, cpu = measure(cpu_render, image, args.repeats)
            gpu_ms, gpu = measure(gpu_render, image, args.repeats)
            result = {
                "resolution": [width, height],
                "cpu_ms": round(cpu_ms, 3),
                "opencl_round_trip_ms": round(gpu_ms, 3),
                "speedup": round(cpu_ms / gpu_ms, 3),
            }
            if not args.bokeh:
                result["max_mask_error"] = float(np.max(np.abs(cpu[0] - gpu[0])))
                cpu, gpu = cpu[1], gpu[1]
            result["max_rgb_error"] = float(np.max(np.abs(cpu - gpu)))
            results.append(result)
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "color_space": args.color_space,
        "repeats": args.repeats,
        "seed": 42,
        "parameters": {"low": 1.0, "high": 2.0, "gain": 1.0, **optics},
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
