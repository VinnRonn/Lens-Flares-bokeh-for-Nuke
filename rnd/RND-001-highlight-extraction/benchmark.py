import argparse
from functools import partial
import json
import platform
import statistics
import time

import numpy as np

from aperture import render_bokeh_cpu, render_depth_composite_cpu
from defocus import circle_of_confusion_cpu
from flare import Ghost, render_ghosts_cpu
from highlights import LUMINANCE_WEIGHTS, extract_cpu
from opencl_backend import OpenCLHighlights


GHOST_SCENE = {
    "source_xy_fraction": (1.15, 0.26),
    "source_rgb": (32, 24, 16),
    "elements": (
        (-0.78, 0.11, (0.25, 0.65, 1.0), 0.20),
        (-0.53, 0.045, (0.8, 0.25, 1.0), 0.22),
        (-0.28, 0.065, (0.15, 0.9, 0.6), 0.12),
        (-0.06, 0.025, (1.0, 0.55, 0.15), 0.16),
        (0.27, 0.10, (0.3, 0.6, 1.0), 0.08),
        (0.67, 0.06, (1.0, 0.6, 0.22), 0.15),
    ),
}


def measure(render, image, repeats):
    render(image)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = render(image)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples), result


def depth_step_scene(rng, width, height):
    rgb = rng.random((height, width, 3), dtype=np.float32) * np.float32(0.25)
    points = rgb[2::16, 2::16]
    points[:] = rng.uniform(4.0, 32.0, points.shape)
    depth = np.full((height, width), 7.0, dtype=np.float32)
    depth[:, :width // 2] = 2.0
    return rgb, depth


def flare_ghost_scene(shape):
    height, width = shape
    source_x, source_y = GHOST_SCENE["source_xy_fraction"]
    source = (source_x * (width - 1), source_y * (height - 1))
    ghosts = tuple(Ghost(factor, radius * height, tint, intensity)
                   for factor, radius, tint, intensity in GHOST_SCENE["elements"])
    return source, GHOST_SCENE["source_rgb"], ghosts


def main():
    parser = argparse.ArgumentParser(description="Measure the standalone HDR, bokeh, or flare prototypes")
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--color-space", choices=LUMINANCE_WEIGHTS, default="ACEScg")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bokeh", action="store_true", help="Include geometric PSF and direct convolution")
    mode.add_argument("--defocus", action="store_true", help="Measure the depth-to-CoC pass")
    mode.add_argument("--depth-composite", action="store_true", help="Measure the full RGB + Z to RGB pipeline")
    mode.add_argument("--flare-ghosts", action="store_true", help="Render six ghosts from one off-screen source")
    parser.add_argument("--cat-eye", type=float, default=0.0, help="Cat-eye strength for bokeh or depth compositing (0–1)")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if not 0 <= args.cat_eye <= 1 or (args.cat_eye and not (args.bokeh or args.depth_composite)):
        parser.error("--cat-eye needs --bokeh or --depth-composite and a value between 0 and 1")

    rng = np.random.default_rng(42)
    with OpenCLHighlights() as renderer:
        if args.defocus:
            parameters = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8,
                              sensor_width_mm=36, max_radius_px=16)
            cpu_render = partial(circle_of_confusion_cpu, **parameters)
            gpu_render = partial(renderer.circle_of_confusion, **parameters)
        elif args.depth_composite:
            camera = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8, sensor_width_mm=36)
            parameters = dict(camera=camera, max_radius_px=8, blades=5, rotation=25,
                              roundness=0.25, cat_eye=args.cat_eye, low=1.0, high=2.0,
                              gain=1.0, depth_tolerance_m=0.0)
            settings = dict(color_space=args.color_space, **parameters)
            cpu_render = partial(render_depth_composite_cpu, **settings)
            gpu_render = partial(renderer.render_depth_composite, **settings)
        elif args.flare_ghosts:
            parameters = dict(GHOST_SCENE, element_fields=(
                "position_factor", "radius_fraction_of_height", "tint", "intensity",
            ))
            cpu_render = render_ghosts_cpu
            gpu_render = renderer.render_ghosts
        else:
            optics = dict(radius=4, blades=5, rotation=25, roundness=0.25, cat_eye=args.cat_eye) if args.bokeh else {}
            parameters = dict(low=1.0, high=2.0, gain=1.0, **optics)
            settings = dict(color_space=args.color_space, **parameters)
            cpu_render = partial(render_bokeh_cpu if args.bokeh else extract_cpu, **settings)
            gpu_render = partial(renderer.render_bokeh if args.bokeh else renderer.extract, **settings)
        results = []
        for width, height in ((1920, 1080), (3840, 2160)):
            if args.flare_ghosts:
                shape = (height, width)
                source, color, ghosts = flare_ghost_scene(shape)
                controls = dict(source_xy=source, source_rgb=color, ghosts=ghosts)
                cpu_ms, cpu = measure(partial(cpu_render, **controls), shape, args.repeats)
                gpu_ms, gpu = measure(partial(gpu_render, **controls), shape, args.repeats)
            elif args.depth_composite:
                rgb, depth = depth_step_scene(rng, width, height)
                cpu_ms, cpu = measure(partial(cpu_render, depth=depth), rgb, args.repeats)
                gpu_ms, gpu = measure(partial(gpu_render, depth=depth), rgb, args.repeats)
            else:
                shape = (height, width) if args.defocus else (height, width, 3)
                render_input = rng.random(shape, dtype=np.float32)
                if args.defocus:
                    render_input *= 9.5
                    render_input += 0.5
                else:
                    render_input *= 16
                    render_input -= 2
                cpu_ms, cpu = measure(cpu_render, render_input, args.repeats)
                gpu_ms, gpu = measure(gpu_render, render_input, args.repeats)
            result = {
                "resolution": [width, height],
                "cpu_ms": round(cpu_ms, 3),
                "opencl_round_trip_ms": round(gpu_ms, 3),
                "speedup": round(cpu_ms / gpu_ms, 3),
            }
            if not (args.bokeh or args.defocus or args.depth_composite or args.flare_ghosts):
                result["max_mask_error"] = float(np.max(np.abs(cpu[0] - gpu[0])))
                cpu, gpu = cpu[1], gpu[1]
            error_label = "max_radius_error_px" if args.defocus else "max_rgb_error"
            result[error_label] = float(np.max(np.abs(cpu - gpu)))
            results.append(result)
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        **({} if args.defocus else {"color_space": args.color_space}),
        "repeats": args.repeats,
        **({} if args.flare_ghosts else {"seed": 42}),
        **({"scene": "depth_step"} if args.depth_composite else {}),
        "parameters": parameters,
        "results": results,
    }, indent=2))


if __name__ == "__main__":
    main()
