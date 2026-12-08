import argparse
from functools import partial
import json
import platform
import statistics
import time

import numpy as np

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
    parser = argparse.ArgumentParser(description="Measure standalone HDR highlight extraction")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--color-space", choices=LUMINANCE_WEIGHTS, default="ACEScg")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")

    rng = np.random.default_rng(42)
    with OpenCLHighlights() as renderer:
        results = []
        for width, height in ((1920, 1080), (3840, 2160)):
            image = rng.random((height, width, 3), dtype=np.float32)
            image *= 16
            image -= 2
            cpu_ms, cpu = measure(partial(extract_cpu, color_space=args.color_space), image, args.repeats)
            gpu_ms, gpu = measure(partial(renderer.extract, color_space=args.color_space), image, args.repeats)
            results.append({
                "resolution": [width, height],
                "cpu_ms": round(cpu_ms, 3),
                "opencl_round_trip_ms": round(gpu_ms, 3),
                "speedup": round(cpu_ms / gpu_ms, 3),
                "max_mask_error": float(np.max(np.abs(cpu[0] - gpu[0]))),
                "max_rgb_error": float(np.max(np.abs(cpu[1] - gpu[1]))),
            })
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "color_space": args.color_space,
        "repeats": args.repeats,
        "seed": 42,
        "parameters": {"low": 1.0, "high": 2.0, "gain": 1.0},
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
