"""Compare nine synthetic spectral bands with an RGB average-radius approximation."""

import argparse
import json
import platform
import struct
import zlib
from functools import partial
from pathlib import Path

import numpy as np

from benchmark import measure
from chromatic import ChromaticAberration, apply_chromatic_cpu
from opencl_backend import OpenCLHighlights
from spectral import render_spectral_cpu


WAVELENGTHS = np.linspace(450, 650, 9)
RADII = np.abs(WAVELENGTHS - 550) * 0.04
# Synthetic overlapping RGB response curves, normalized for a flat band spectrum.
MATRIX = np.maximum(0, 1 - np.abs(WAVELENGTHS[:, None] - np.array([625, 550, 475])) / 100)
MATRIX = (MATRIX / MATRIX.sum(axis=0)).astype(np.float32)
REPEATS = 3


def comparison(renderer, write_reference):
    bands = np.zeros((65, 65, len(WAVELENGTHS)), dtype=np.float32)
    bands[32, 32] = 16
    rgb = bands @ MATRIX
    rgb_radii = (RADII[:, None] * MATRIX).sum(axis=0) / MATRIX.sum(axis=0)
    approximate = apply_chromatic_cpu(rgb, ChromaticAberration(radii_rgb=tuple(rgb_radii)))
    spectral = renderer.render_spectral(bands, WAVELENGTHS, RADII, MATRIX)
    np.testing.assert_allclose(spectral, render_spectral_cpu(bands, WAVELENGTHS, RADII, MATRIX),
                               rtol=4e-6, atol=2e-6)
    difference = np.abs(spectral - approximate)
    if write_reference:
        panels = [rgb[24:41, 24:41], approximate[24:41, 24:41],
                  spectral[24:41, 24:41], difference[24:41, 24:41]]
        tiles = [np.rint(255 * (p / (1 + p)) ** (1 / 2.2)).astype(np.uint8)
                 .repeat(10, axis=0).repeat(10, axis=1) for p in panels]
        gap = np.full((170, 5, 3), 32, dtype=np.uint8)
        preview = np.concatenate((tiles[0], gap, tiles[1], gap, tiles[2], gap, tiles[3]), axis=1)

        def chunk(kind, data):
            return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

        height, width = preview.shape[:2]
        scanlines = b"".join(b"\x00" + row.tobytes() for row in preview)
        Path(__file__).with_name("reference-spectral.png").write_bytes(
            b"\x89PNG\r\n\x1a\n"
            + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(scanlines))
            + chunk(b"IEND", b"")
        )
    return {
        "rgb_average_radii_px": rgb_radii.tolist(),
        "point_energy_rgb": spectral.sum(axis=(0, 1), dtype=np.float64).tolist(),
        "relative_l1_difference_rgb": (difference.sum(axis=(0, 1), dtype=np.float64) / 16).tolist(),
        "max_rgb_difference": float(difference.max()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true")
    args = parser.parse_args()
    controls = dict(wavelengths_nm=WAVELENGTHS, radii_px=RADII, band_to_rgb=MATRIX)
    results = []
    with OpenCLHighlights() as renderer:
        for width, height in ((1920, 1080), (3840, 2160)):
            bands = np.zeros((height, width, len(WAVELENGTHS)), dtype=np.float32)
            bands[8::32, 8::32] = 16
            cpu_ms, cpu = measure(partial(render_spectral_cpu, **controls), bands, REPEATS)
            gpu_ms, gpu = measure(partial(renderer.render_spectral, **controls), bands, REPEATS)
            np.testing.assert_allclose(cpu, gpu, rtol=4e-6, atol=2e-6)
            results.append({
                "resolution": [width, height],
                "cpu_ms": round(cpu_ms, 3),
                "opencl_round_trip_ms": round(gpu_ms, 3),
                "max_rgb_error": float(np.max(np.abs(cpu - gpu))),
            })
        comparison_result = comparison(renderer, args.reference)
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "repeats": REPEATS,
        "scene": "flat spectrum points on a 32-pixel grid",
        "projection": "synthetic RGB response",
        "wavelengths_nm": WAVELENGTHS.tolist(),
        "radii_px": RADII.tolist(),
        "band_to_rgb": MATRIX.tolist(),
        "comparison": comparison_result,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
