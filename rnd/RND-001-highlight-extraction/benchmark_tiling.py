"""Measure output tiling, ROI and single-entry PSF cache for fixed-radius bokeh."""

import json
import platform
from functools import partial

import numpy as np

from benchmark import measure
from opencl_backend import OpenCLHighlights


CONTROLS = dict(radius=4, blades=5, rotation=19, roundness=0.25, cat_eye=0.8)
TILE_SHAPE = (128, 128)
REPEATS = 3


def main():
    rng = np.random.default_rng(42)
    results = []
    with OpenCLHighlights() as renderer:
        for width, height in ((1920, 1080), (3840, 2160)):
            rgb = rng.uniform(-2, 16, (height, width, 3)).astype(np.float32)
            full_ms, full = measure(partial(renderer.render_bokeh, **CONTROLS), rgb, REPEATS)

            def cold_render(image):
                renderer.clear_bokeh_cache()
                return renderer.render_bokeh_tiled(image, tile_shape=TILE_SHAPE, **CONTROLS)

            cold_ms, cold = measure(cold_render, rgb, REPEATS)
            warm_ms, warm = measure(
                partial(renderer.render_bokeh_tiled, tile_shape=TILE_SHAPE, **CONTROLS), rgb, REPEATS,
            )
            roi = (width // 4, height // 4, 3 * width // 4, 3 * height // 4)
            roi_ms, region = measure(
                partial(renderer.render_bokeh_tiled, tile_shape=TILE_SHAPE, roi=roi, **CONTROLS), rgb, REPEATS,
            )
            np.testing.assert_array_equal(cold, full)
            np.testing.assert_array_equal(warm, full)
            x0, y0, x1, y1 = roi
            np.testing.assert_array_equal(region, full[y0:y1, x0:x1])
            results.append({
                "resolution": [width, height],
                "full_frame_ms": round(full_ms, 3),
                "tiled_cold_psf_ms": round(cold_ms, 3),
                "tiled_warm_psf_ms": round(warm_ms, 3),
                "roi_warm_psf_ms": round(roi_ms, 3),
                "roi": list(roi),
                "max_rgb_error_vs_full": 0.0,
                "input_upload_bytes": rgb.nbytes,
                "full_readback_bytes": full.nbytes,
                "roi_readback_bytes": region.nbytes,
                "full_image_buffers_bytes": rgb.nbytes * 3,
                "roi_image_buffers_bytes": rgb.nbytes * 2 + region.nbytes,
                "psf_cache": renderer.bokeh_cache_info(),
            })
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "color_space": "ACEScg",
        "seed": 42,
        "repeats": REPEATS,
        "parameters": CONTROLS,
        "tile_shape": list(TILE_SHAPE),
        "timing_scope": "allocation, upload, highlight extraction, requested PSF work, convolution, readback",
        "image_buffers_scope": "logical source, extracted highlights and output allocations, excludes driver overhead",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
