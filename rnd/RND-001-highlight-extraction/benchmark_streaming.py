"""Measure halo-streamed bokeh and its allocated OpenCL image buffers."""

import json
import platform
from functools import partial
from unittest.mock import patch

import numpy as np

from benchmark import measure
from opencl_backend import OpenCLHighlights


CONTROLS = dict(radius=4, blades=5, rotation=19, roundness=0.25, cat_eye=0.8)
TILE_SHAPE = (256, 256)
REPEATS = 3


def main():
    rng = np.random.default_rng(42)
    results = []
    with OpenCLHighlights() as renderer:
        for width, height in ((1920, 1080), (3840, 2160)):
            rgb = rng.uniform(-2, 16, (height, width, 3)).astype(np.float32)
            full_ms, full = measure(partial(renderer.render_bokeh, **CONTROLS), rgb, REPEATS)
            modes = []
            for roi in (None, (width // 4, height // 4, 3 * width // 4, 3 * height // 4)):
                render = partial(renderer.render_bokeh_streamed, tile_shape=TILE_SHAPE, roi=roi, **CONTROLS)
                elapsed, streamed = measure(render, rgb, REPEATS)
                # The warm PSF is already cached, so these allocations are image buffers only.
                with patch.object(renderer, "_buffer", wraps=renderer._buffer) as allocated:
                    with patch.object(renderer, "check", wraps=renderer.check) as checked:
                        verified = render(rgb)
                expected = full if roi is None else full[roi[1]:roi[3], roi[0]:roi[2]]
                np.testing.assert_array_equal(streamed, expected)
                np.testing.assert_array_equal(verified, expected)
                allocations = [call.args[1] for call in allocated.call_args_list]
                transfers = [(call.args[0], call.args[5]) for call in checked.call_args_list
                             if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
                modes.append({
                    "roi": list(roi) if roi is not None else None,
                    "round_trip_ms": round(elapsed, 3),
                    "image_buffer_allocations_bytes": allocations,
                    "live_image_buffer_bytes": sum(allocations),
                    "total_upload_bytes": sum(size for name, size in transfers if name == "EnqueueWriteBuffer"),
                    "total_readback_bytes": sum(size for name, size in transfers if name == "EnqueueReadBuffer"),
                    "tile_count": sum(name == "EnqueueReadBuffer" for name, _ in transfers),
                    "max_rgb_error_vs_full": 0.0,
                    "psf_cache": renderer.bokeh_cache_info(),
                })
            results.append({
                "resolution": [width, height],
                "full_frame_ms": round(full_ms, 3),
                "full_image_buffers_bytes": rgb.nbytes * 3,
                "streamed": modes,
            })
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "seed": 42,
        "color_space": "ACEScg",
        "repeats": REPEATS,
        "parameters": CONTROLS,
        "tile_shape": list(TILE_SHAPE),
        "timing_scope": "allocation, halo packing, per-tile upload, extraction, convolution, readback and host assembly",
        "memory_scope": "live clCreateBuffer image allocations, excludes cached PSF and driver overhead",
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
