"""Reproduce the RND-013 numerical, transfer and determinism matrix on one GPU."""

import json
import platform
import sys
from dataclasses import dataclass
from functools import partial
from hashlib import sha256
from pathlib import Path
from typing import Callable
from unittest.mock import patch

import numpy as np

from aperture import geometric_psf, render_bokeh_cpu, render_depth_bokeh_cpu, render_depth_composite_cpu
from chromatic import ChromaticAberration, apply_chromatic_cpu
from defocus import circle_of_confusion_cpu
from distortion import LensDistortion, warp_distortion_cpu, warp_stmap_cpu
from flare import Diffraction, Ghost, Streak, render_diffraction_cpu, render_ghosts_cpu
from highlights import extract_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable
from spectral import render_spectral_cpu
from tiling import iter_tile_regions, render_bokeh_region_cpu, render_depth_composite_region_cpu


SEED = 42
SHAPES = ((1, 17), (17, 1), (33, 49), (65, 97))
CAMERA = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8,
              sensor_width_mm=36, frame_width_px=1920)
OPTICS = dict(radius=3.5, blades=5, rotation=19, roundness=0.25, cat_eye=0.8)
LENS = LensDistortion(k1=0.2, k2=0.03, p1=-0.01, p2=0.008, anamorphic=1.2)
CHROMATIC = ChromaticAberration(scales_rgb=(1.03, 1, 0.97), radii_rgb=(3.5, 0, 1.25))
GHOSTS = (Ghost(-0.55, 5.25), Ghost(0.7, 7.5, tint=(0.2, 0.5, 1), intensity=0.3))
SPIKES = Diffraction(5, 19, 20, 2.5, intensity=0.5)
STREAK = Streak(-8, 30, 1.75, intensity=0.2)


@dataclass
class ParityCase:
    name: str
    cpu: Callable
    gpu: Callable
    upload_bytes: tuple[int, ...]
    rtol: float = 4e-6
    atol: float = 5e-6
    transfer_plan: tuple[tuple[str, int], ...] | None = None


def _outputs(value):
    return value if isinstance(value, tuple) else (value,)


def check_case(renderer, case):
    reference = _outputs(case.cpu())
    with patch.object(renderer, "check", wraps=renderer.check) as checked:
        actual = _outputs(case.gpu())
    repeated = _outputs(case.gpu())
    if len(reference) != len(actual) or len(actual) != len(repeated):
        raise AssertionError(f"{case.name}: output count changed")
    metrics = []
    for cpu, gpu, repeat in zip(reference, actual, repeated):
        if cpu.shape != gpu.shape or cpu.dtype != gpu.dtype:
            raise AssertionError(f"{case.name}: output representation changed")
        if not np.isfinite(cpu).all() or not np.isfinite(gpu).all():
            raise AssertionError(f"{case.name}: nonfinite output")
        np.testing.assert_allclose(gpu, cpu, rtol=case.rtol, atol=case.atol, err_msg=case.name)
        np.testing.assert_array_equal(gpu, repeat, err_msg=f"{case.name}: nondeterministic output")
        delta = gpu.astype(np.float64) - cpu
        metrics.append({
            "shape": list(cpu.shape),
            "max_absolute_error": float(np.max(np.abs(delta))),
            "rmse": float(np.sqrt(np.mean(delta * delta))),
        })
    transfers = [(call.args[0], call.args[5]) for call in checked.call_args_list
                 if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
    expected = [("EnqueueWriteBuffer", size) for size in case.upload_bytes]
    expected.extend(("EnqueueReadBuffer", output.nbytes) for output in reference)
    if case.transfer_plan is not None:
        expected = list(case.transfer_plan)
    if transfers != expected:
        raise AssertionError(f"{case.name}: unexpected transfers {transfers}, expected {expected}")
    return {
        "name": case.name,
        "status": "passed",
        "rtol": case.rtol,
        "atol": case.atol,
        "deterministic": True,
        "uploads_bytes": [size for name, size in transfers if name == "EnqueueWriteBuffer"],
        "downloads_bytes": [size for name, size in transfers if name == "EnqueueReadBuffer"],
        "outputs": metrics,
    }, reference, actual


def scene_cases(renderer, shape, rng):
    height, width = shape
    # Slices exercise the public API's conversion of strided RGB input.
    rgb = rng.uniform(-3, 24, (height, width * 2, 3)).astype(np.float32)[:, ::2]
    depth = rng.uniform(0.7, 9, shape).astype(np.float32)
    depth.flat[:min(depth.size, 6)] = [np.nan, np.inf, -np.inf, 0, 0.05, 3][:min(depth.size, 6)]
    coc = rng.uniform(-5, 5, shape).astype(np.float32)
    coc.flat[:3] = [np.nan, np.inf, 0]
    uv = rng.uniform(-0.1, 1.1, (*shape, 2)).astype(np.float32)
    uv[0, 0] = [np.nan, 0]
    source, color = (width + 3.25, height * 0.37), (24, -2, 8)
    depth_optics = dict(max_radius_px=3.5, blades=5, rotation=19, cat_eye=0.8)
    wavelengths = [450, 500, 550, 600, 650]
    radii = [3.5, 1.75, 0, 1.75, 3.5]
    matrix = rng.uniform(-0.1, 0.5, (5, 3)).astype(np.float32)
    bands = rng.uniform(-2, 16, (*shape, 5)).astype(np.float32)
    psf = dict(radius=3.5, blades=5, rotation=19, roundness=0.25)
    roi = (width // 3, height // 3, width, height)
    stream_plans = []
    depth_stream_plans = []
    for region in (None, roi):
        transfers = []
        depth_transfers = []
        for destination, source_region in iter_tile_regions(shape, (7, 11), region, 4):
            dx0, dy0, dx1, dy1 = destination
            sx0, sy0, sx1, sy1 = source_region
            transfers.extend([("EnqueueWriteBuffer", (sx1 - sx0) * (sy1 - sy0) * 12),
                              ("EnqueueReadBuffer", (dx1 - dx0) * (dy1 - dy0) * 12)])
            depth_transfers.extend([("EnqueueWriteBuffer", (sx1 - sx0) * (sy1 - sy0) * 12),
                                    ("EnqueueWriteBuffer", (sx1 - sx0) * (sy1 - sy0) * 4),
                                    ("EnqueueReadBuffer", (dx1 - dx0) * (dy1 - dy0) * 12)])
        stream_plans.append(tuple(transfers))
        depth_stream_plans.append(tuple(depth_transfers))
    return [
        ParityCase("highlights_acescg", partial(extract_cpu, rgb),
                   partial(renderer.extract, rgb), (rgb.nbytes,)),
        ParityCase("highlights_rec709", partial(extract_cpu, rgb, color_space="Rec.709"),
                   partial(renderer.extract, rgb, color_space="Rec.709"), (rgb.nbytes,)),
        ParityCase("aperture", partial(geometric_psf, **psf),
                   partial(renderer.geometric_psf, **psf), ()),
        ParityCase("cat_eye_bokeh", partial(render_bokeh_cpu, rgb, **OPTICS),
                   partial(renderer.render_bokeh, rgb, **OPTICS), (rgb.nbytes,)),
        ParityCase("tiled_bokeh", partial(render_bokeh_cpu, rgb, **OPTICS),
                   partial(renderer.render_bokeh_tiled, rgb, tile_shape=(7, 11), **OPTICS), (rgb.nbytes,)),
        ParityCase("tiled_bokeh_roi", partial(render_bokeh_region_cpu, rgb,
                                             roi=(width // 3, height // 3, width, height), **OPTICS),
                   partial(renderer.render_bokeh_tiled, rgb, tile_shape=(7, 11),
                           roi=(width // 3, height // 3, width, height), **OPTICS), (rgb.nbytes,)),
        ParityCase("streamed_bokeh", partial(render_bokeh_cpu, rgb, **OPTICS),
                   partial(renderer.render_bokeh_streamed, rgb, tile_shape=(7, 11), **OPTICS),
                   (), transfer_plan=stream_plans[0]),
        ParityCase("streamed_bokeh_roi", partial(render_bokeh_region_cpu, rgb, roi=roi, **OPTICS),
                   partial(renderer.render_bokeh_streamed, rgb, tile_shape=(7, 11), roi=roi, **OPTICS),
                   (), transfer_plan=stream_plans[1]),
        ParityCase("zero_radius_bokeh", partial(render_bokeh_cpu, rgb, radius=0, cat_eye=1),
                   partial(renderer.render_bokeh, rgb, radius=0, cat_eye=1), (rgb.nbytes,)),
        ParityCase("signed_coc", partial(circle_of_confusion_cpu, depth, **CAMERA, max_radius_px=16),
                   partial(renderer.circle_of_confusion, depth, **CAMERA, max_radius_px=16), (depth.nbytes,)),
        ParityCase("depth_bokeh", partial(render_depth_bokeh_cpu, rgb, depth=depth, camera=CAMERA, **depth_optics),
                   partial(renderer.render_depth_bokeh, rgb, depth=depth, camera=CAMERA, **depth_optics),
                   (rgb.nbytes, depth.nbytes)),
        ParityCase("external_coc_bokeh", partial(render_depth_bokeh_cpu, rgb, coc=coc, **depth_optics),
                   partial(renderer.render_depth_bokeh, rgb, coc=coc, **depth_optics), (rgb.nbytes, coc.nbytes)),
        ParityCase("depth_composite", partial(render_depth_composite_cpu, rgb, depth, camera=CAMERA, **depth_optics),
                   partial(renderer.render_depth_composite, rgb, depth, camera=CAMERA, **depth_optics),
                   (rgb.nbytes, depth.nbytes)),
        ParityCase("streamed_depth_composite",
                   partial(render_depth_composite_cpu, rgb, depth, camera=CAMERA, **depth_optics),
                   partial(renderer.render_depth_composite_streamed, rgb, depth, camera=CAMERA,
                           tile_shape=(7, 11), **depth_optics), (), transfer_plan=depth_stream_plans[0]),
        ParityCase("streamed_depth_composite_roi",
                   partial(render_depth_composite_region_cpu, rgb, depth, roi=roi, camera=CAMERA, **depth_optics),
                   partial(renderer.render_depth_composite_streamed, rgb, depth, camera=CAMERA, roi=roi,
                           tile_shape=(7, 11), **depth_optics), (), transfer_plan=depth_stream_plans[1]),
        ParityCase("offscreen_ghosts", partial(render_ghosts_cpu, shape, source, color, GHOSTS),
                   partial(renderer.render_ghosts, shape, source, color, GHOSTS), (len(GHOSTS) * 6 * 4,)),
        ParityCase("ghosts_then_distort", partial(render_ghosts_cpu, shape, source, color, GHOSTS,
                                                 distortion=LENS, order="after_flare"),
                   partial(renderer.render_ghosts, shape, source, color, GHOSTS,
                           distortion=LENS, order="after_flare"),
                   (len(GHOSTS) * 6 * 4,), rtol=2e-5, atol=2e-4),
        ParityCase("ghosts_in_distorted_space", partial(render_ghosts_cpu, shape, source, color, GHOSTS,
                                                       distortion=LENS, order="before_flare"),
                   partial(renderer.render_ghosts, shape, source, color, GHOSTS,
                           distortion=LENS, order="before_flare"), (len(GHOSTS) * 6 * 4,)),
        ParityCase("diffraction_streak", partial(render_diffraction_cpu, shape, source, color,
                                                diffraction=SPIKES, streak=STREAK),
                   partial(renderer.render_diffraction, shape, source, color, diffraction=SPIKES, streak=STREAK),
                   ((5 + 1) * 8 * 4,)),
        ParityCase("distort", partial(warp_distortion_cpu, rgb, LENS),
                   partial(renderer.warp_distortion, rgb, LENS), (rgb.nbytes,), rtol=2e-5, atol=2e-4),
        ParityCase("undistort", partial(warp_distortion_cpu, rgb, LENS, direction="undistort"),
                   partial(renderer.warp_distortion, rgb, LENS, direction="undistort"),
                   (rgb.nbytes,), rtol=2e-5, atol=2e-4),
        ParityCase("stmap", partial(warp_stmap_cpu, rgb, uv),
                   partial(renderer.warp_stmap, rgb, uv), (rgb.nbytes, uv.nbytes)),
        ParityCase("chromatic", partial(apply_chromatic_cpu, rgb, CHROMATIC),
                   partial(renderer.apply_chromatic, rgb, CHROMATIC), (rgb.nbytes,)),
        ParityCase("spectral", partial(render_spectral_cpu, bands, wavelengths, radii, matrix),
                   partial(renderer.render_spectral, bands, wavelengths, radii, matrix), (bands.nbytes,)),
    ]


def temporal_series(renderer, name, values, make_case):
    cases = []
    previous_cpu = previous_gpu = None
    for value in values:
        case = make_case(float(value))
        record, cpu, gpu = check_case(renderer, case)
        record["parameter"] = float(value)
        if previous_cpu is not None:
            cpu_delta = cpu[0].astype(np.float64) - previous_cpu
            gpu_delta = gpu[0].astype(np.float64) - previous_gpu
            record["cpu_frame_delta_l1"] = float(np.sum(np.abs(cpu_delta)))
            record["gpu_frame_delta_l1"] = float(np.sum(np.abs(gpu_delta)))
            record["max_frame_delta_error"] = float(np.max(np.abs(gpu_delta - cpu_delta)))
        previous_cpu, previous_gpu = cpu[0].copy(), gpu[0].copy()
        cases.append(record)
    return {"name": name, "frames": cases}


def run(renderer):
    rng = np.random.default_rng(SEED)
    results = []
    for shape in SHAPES:
        records = [check_case(renderer, case)[0] for case in scene_cases(renderer, shape, rng)]
        results.append({"shape": list(shape), "cases": records})

    shape = (33, 49)
    rgb = np.zeros((*shape, 3), dtype=np.float32)
    rgb[16, 24] = [1e10, -1e8, 2e9]
    stress = [
        ParityCase("hdr_1e10", partial(extract_cpu, rgb), partial(renderer.extract, rgb), (rgb.nbytes,)),
        ParityCase("maximum_radius", partial(render_bokeh_cpu, rgb, radius=16, cat_eye=1),
                   partial(renderer.render_bokeh, rgb, radius=16, cat_eye=1), (rgb.nbytes,)),
    ]
    stress_results = [check_case(renderer, case)[0] for case in stress]

    def moving_source(x):
        controls = dict(diffraction=SPIKES, streak=STREAK)
        return ParityCase("moving_offscreen_source",
                          partial(render_diffraction_cpu, shape, (x, 14.125), (24, -2, 8), **controls),
                          partial(renderer.render_diffraction, shape, (x, 14.125), (24, -2, 8), **controls),
                          ((5 + 1) * 8 * 4,))

    rgb[:] = 0.125
    rgb[16, 15] = [24, -2, 8]
    rgb[16, 32] = [16, 4, 8]
    depth = np.full(shape, 6, dtype=np.float32)
    depth[:, :24] = 3

    def focus_sweep(focus):
        camera = dict(CAMERA, focus_distance_m=focus)
        controls = dict(camera=camera, max_radius_px=5, blades=5, cat_eye=0.8)
        return ParityCase("focus_sweep", partial(render_depth_composite_cpu, rgb, depth, **controls),
                          partial(renderer.render_depth_composite, rgb, depth, **controls),
                          (rgb.nbytes, depth.nbytes))

    temporal = [
        temporal_series(renderer, "source_x_px", np.linspace(48.5, 49.5, 9), moving_source),
        temporal_series(renderer, "focus_distance_m", np.linspace(2.8, 3.2, 9), focus_sweep),
    ]
    all_records = [case for result in results for case in result["cases"]] + stress_results
    all_records.extend(frame for series in temporal for frame in series["frames"])
    return {
        "status": "passed",
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "seed": SEED,
        "color_space": "ACEScg unless specified by case",
        "case_count": len(all_records),
        "source_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                          for path in sorted(Path(__file__).parent.iterdir())
                          if path.suffix in (".py", ".cl")},
        "matrix": results,
        "stress": stress_results,
        "temporal": temporal,
    }


def main():
    try:
        with OpenCLHighlights() as renderer:
            report = run(renderer)
    except OpenCLUnavailable as exc:
        print(json.dumps({"status": "unavailable", "reason": str(exc)}))
        sys.exit(2)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
