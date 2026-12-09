"""Measure RGB chromatic aberration and render a repeatable comparison chart."""

import argparse
import json
import platform
import struct
import zlib
from dataclasses import asdict
from functools import partial
from pathlib import Path

import numpy as np

from benchmark import measure
from chromatic import ChromaticAberration, apply_chromatic_cpu
from opencl_backend import OpenCLHighlights


MODEL = ChromaticAberration(scales_rgb=(1.004, 1, 0.996), radii_rgb=(3.5, 0, 1.5))
REPEATS = 3


def chart(shape):
    height, width = shape
    step = max(8, height // 8)
    y, x = np.indices(shape)
    lines = (x % step == 0) | (y % step == 0)
    value = np.where(lines, np.float32(8), np.float32(0.015))
    return np.repeat(value[..., None], 3, axis=-1)


def write_reference(renderer):
    shape = (161, 241)
    rgb = chart(shape)
    # A magnified effect makes the two mechanisms readable at this small size.
    model = ChromaticAberration(scales_rgb=(1.025, 1, 0.975), radii_rgb=(3.5, 0, 1.5))
    models = (
        ChromaticAberration(scales_rgb=model.scales_rgb),
        ChromaticAberration(radii_rgb=model.radii_rgb),
        model,
    )
    panels = [rgb]
    for controls in models:
        result = renderer.apply_chromatic(rgb, controls)
        np.testing.assert_allclose(result, apply_chromatic_cpu(rgb, controls), rtol=4e-6, atol=1e-4)
        panels.append(result)
    encoded = [np.rint(255 * (panel / (1 + panel)) ** (1 / 2.2)).astype(np.uint8)
               for panel in panels]
    separator = np.full((shape[0], 5, 3), 32, dtype=np.uint8)
    preview = np.concatenate((encoded[0], separator, encoded[1], separator,
                              encoded[2], separator, encoded[3]), axis=1)

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    height, width = preview.shape[:2]
    scanlines = b"".join(b"\x00" + row.tobytes() for row in preview)
    Path(__file__).with_name("reference-chromatic.png").write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines))
        + chunk(b"IEND", b"")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Also save the small comparison PNG")
    args = parser.parse_args()
    results = []
    with OpenCLHighlights() as renderer:
        for width, height in ((1920, 1080), (3840, 2160)):
            rgb = chart((height, width))
            cpu_ms, cpu = measure(partial(apply_chromatic_cpu, model=MODEL), rgb, REPEATS)
            gpu_ms, gpu = measure(partial(renderer.apply_chromatic, model=MODEL), rgb, REPEATS)
            error = np.abs(cpu - gpu)
            np.testing.assert_allclose(cpu, gpu, rtol=4e-5, atol=0.003)
            results.append({
                "resolution": [width, height],
                "cpu_ms": round(cpu_ms, 3),
                "opencl_round_trip_ms": round(gpu_ms, 3),
                "max_rgb_error": float(error.max()),
                "mean_rgb_error": float(error.mean()),
            })
        if args.reference:
            write_reference(renderer)
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "color_space": "ACEScg",
        "repeats": REPEATS,
        "model": asdict(MODEL),
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
