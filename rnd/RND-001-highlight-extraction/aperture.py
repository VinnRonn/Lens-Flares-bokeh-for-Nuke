"""CPU reference for a geometric, spatially invariant aperture PSF."""

import math
import operator

import numpy as np

from highlights import extract_cpu


SUBPIXELS = 8
MAX_RADIUS = 16


def aperture_settings(radius, blades, rotation, roundness):
    radius, rotation, roundness = map(float, (radius, rotation, roundness))
    blades = operator.index(blades)
    if not 0 <= radius <= MAX_RADIUS:
        raise ValueError(f"Expected a defocus radius between 0 and {MAX_RADIUS} pixels")
    if blades != 0 and not 3 <= blades <= 16:
        raise ValueError("Expected 0 blades for a circle or 3–16 for a polygon")
    if not math.isfinite(rotation) or not 0 <= roundness <= 1:
        raise ValueError("Expected finite rotation and roundness between 0 and 1")
    half_size = math.ceil(radius)
    angle = math.radians(rotation % 360)
    return radius, blades, angle, roundness, half_size


def geometric_psf(radius, *, blades=0, rotation=0.0, roundness=0.0):
    radius, blades, angle, roundness, half_size = aperture_settings(
        radius, blades, rotation, roundness
    )
    pixels = np.arange(-half_size, half_size + 1)
    offsets = (np.arange(SUBPIXELS) + 0.5) / SUBPIXELS - 0.5
    x = pixels[None, :, None, None] + offsets[None, None, None, :]
    y = pixels[:, None, None, None] + offsets[None, None, :, None]
    distance = np.hypot(x, y)
    boundary = radius
    if blades and roundness < 1:
        sector = 2 * math.pi / blades
        # A regular polygon vertex lies at the rotation angle.
        phase = np.remainder(np.arctan2(y, x) - angle, sector) - sector / 2
        polygon_radius = radius * math.cos(sector / 2) / np.cos(phase)
        boundary = polygon_radius + roundness * (radius - polygon_radius)
    coverage = np.mean(distance <= boundary + 1e-6, axis=(2, 3))
    total = coverage.sum()
    if total == 0:
        coverage[half_size, half_size] = 1
        total = 1
    return (coverage / total).astype(np.float32)


def render_bokeh_cpu(rgb, radius, *, blades=0, rotation=0.0, roundness=0.0,
                     low=1.0, high=2.0, gain=1.0, color_space="ACEScg"):
    """Convolve the highlight RGB with zero padding and a same-size output."""
    psf = geometric_psf(radius, blades=blades, rotation=rotation, roundness=roundness)
    _, highlights = extract_cpu(rgb, low, high, gain, color_space=color_space)
    half = psf.shape[0] // 2
    height, width = highlights.shape[:2]
    padded = np.pad(highlights, ((half, half), (half, half), (0, 0)))
    output = np.zeros_like(highlights)
    for row, col in zip(*np.nonzero(psf)):
        y = 2 * half - row
        x = 2 * half - col
        output += padded[y:y + height, x:x + width] * psf[row, col]
    return output
