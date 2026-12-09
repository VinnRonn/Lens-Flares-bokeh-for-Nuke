"""Compare geometric ray directions with monochromatic Fraunhofer diffraction."""

import json
import platform
from dataclasses import asdict
from functools import partial

import numpy as np

from aperture import geometric_psf
from benchmark import measure
from flare import Diffraction, Streak, render_diffraction_cpu
from opencl_backend import OpenCLHighlights


FFT_SIZE = 1024
APERTURE_RADIUS = 16
ROTATION = 11
REPEATS = 3


def wave_psf(blades):
    pupil = geometric_psf(APERTURE_RADIUS, blades=blades, rotation=ROTATION)
    amplitude = np.fft.fftshift(np.fft.fft2(pupil, s=(FFT_SIZE, FFT_SIZE), axes=(0, 1)))
    intensity = np.abs(amplitude) ** 2
    return intensity / intensity.max()


def wave_direction_comparison():
    coordinates = np.arange(FFT_SIZE) - FFT_SIZE // 2
    x, y = coordinates[None, :], coordinates[:, None]
    distance = np.hypot(x, y)
    annulus = (distance >= 70) & (distance <= 230)
    angle = np.rad2deg(np.arctan2(y, x))
    results = []
    for blades in (4, 5, 6, 7):
        intensity = wave_psf(blades)
        rays = blades if blades % 2 == 0 else 2 * blades
        spacing = 360 / rays
        first_normal = ROTATION + 180 / blades
        phase = np.remainder(angle - first_normal + spacing / 2, spacing) - spacing / 2
        near_normal = annulus & (np.abs(phase) <= 2.5)
        near_bisector = annulus & (spacing / 2 - np.abs(phase) <= 2.5)
        normal_energy = intensity[near_normal].mean()
        bisector_energy = intensity[near_bisector].mean()
        results.append({
            "blades": blades,
            "geometric_ray_count": rays,
            "wave_mean_near_normals": float(normal_energy),
            "wave_mean_near_bisectors": float(bisector_energy),
            "wave_normal_to_bisector_ratio": float(normal_energy / bisector_energy),
        })
    return results


def main():
    results = []
    with OpenCLHighlights() as renderer:
        for width, height in ((1920, 1080), (3840, 2160)):
            shape = (height, width)
            source = (0.67 * (width - 1), 0.37 * (height - 1))
            color = (24, 16, 8)
            diffraction = Diffraction(5, ROTATION, 0.24 * height, 0.006 * height, intensity=0.4)
            streak = Streak(-8, 0.42 * height, 0.003 * height, intensity=0.18,
                            falloff=1.5, tint=(0.2, 0.5, 1.0))
            controls = dict(source_xy=source, source_rgb=color, diffraction=diffraction, streak=streak)
            cpu_ms, cpu = measure(partial(render_diffraction_cpu, **controls), shape, REPEATS)
            gpu_ms, gpu = measure(partial(renderer.render_diffraction, **controls), shape, REPEATS)
            np.testing.assert_allclose(gpu, cpu, rtol=4e-6, atol=2e-6)
            results.append({
                "resolution": [width, height],
                "source_xy": source,
                "source_rgb": color,
                "diffraction": asdict(diffraction),
                "streak": asdict(streak),
                "cpu_ms": round(cpu_ms, 3),
                "opencl_round_trip_ms": round(gpu_ms, 3),
                "max_rgb_error": float(np.max(np.abs(gpu - cpu))),
            })
    print(json.dumps({
        "device": renderer.device_name,
        "driver": renderer.driver_version,
        "system": platform.platform(),
        "numpy": np.__version__,
        "color_space": "ACEScg",
        "repeats": REPEATS,
        "results": results,
        "wave_comparison": {
            "fft_size": FFT_SIZE,
            "aperture_radius_px": APERTURE_RADIUS,
            "aperture_rotation_deg": ROTATION,
            "annulus_frequency_bins": [70, 230],
            "angular_half_width_deg": 2.5,
            "results": wave_direction_comparison(),
        },
    }, indent=2))


if __name__ == "__main__":
    main()
