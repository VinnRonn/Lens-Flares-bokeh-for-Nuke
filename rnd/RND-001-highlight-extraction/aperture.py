"""CPU reference for geometric aperture and field-dependent bokeh."""

import math
import operator

import numpy as np

from highlights import extract_cpu


SUBPIXELS = 8
MAX_RADIUS = 16
FIELD_GRID = 5
PUPIL_SHIFT = 0.6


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
    settings = aperture_settings(radius, blades, rotation, roundness)
    return _rasterize_psf(settings, 0.0, 0.0)


def field_grid_size(cat_eye):
    if not 0 <= cat_eye <= 1:
        raise ValueError("Expected cat-eye strength between 0 and 1")
    return FIELD_GRID if cat_eye else 1


def _rasterize_psf(settings, pupil_x, pupil_y):
    radius, blades, angle, roundness, half_size = settings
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
    inside = distance <= boundary + 1e-6
    if pupil_x or pupil_y:
        inside &= np.hypot(x - pupil_x, y - pupil_y) <= radius + 1e-6
    coverage = np.mean(inside, axis=(2, 3))
    total = coverage.sum()
    if total == 0:
        coverage[half_size, half_size] = 1
        total = 1
    return (coverage / total).astype(np.float32)


def render_bokeh_cpu(rgb, radius, *, blades=0, rotation=0.0, roundness=0.0,
                     cat_eye=0.0, low=1.0, high=2.0, gain=1.0, color_space="ACEScg"):
    """Spread each highlight with the aperture PSF at its source position."""
    settings = aperture_settings(radius, blades, rotation, roundness)
    grid_size = field_grid_size(cat_eye)
    _, highlights = extract_cpu(rgb, low, high, gain, color_space=color_space)
    if grid_size > 1:
        return _render_field_psf(highlights, settings, cat_eye, grid_size)
    psf = _rasterize_psf(settings, 0.0, 0.0)
    half = settings[-1]
    height, width = highlights.shape[:2]
    padded = np.pad(highlights, ((half, half), (half, half), (0, 0)))
    output = np.zeros_like(highlights)
    for row, col in zip(*np.nonzero(psf)):
        y = 2 * half - row
        x = 2 * half - col
        output += padded[y:y + height, x:x + width] * psf[row, col]
    return output


def _field_coordinates(length, grid_size):
    position = (np.linspace(0, grid_size - 1, length, dtype=np.float32) if length > 1
                else np.array([(grid_size - 1) / 2], dtype=np.float32))
    lower = np.minimum(position.astype(np.intp), grid_size - 2)
    return lower, (position - lower).astype(np.float32)


def _render_field_psf(highlights, settings, cat_eye, grid_size):
    shift = -PUPIL_SHIFT * settings[0] * cat_eye
    positions = np.linspace(-1, 1, grid_size)
    bank = np.array([[_rasterize_psf(settings, shift * x, shift * y) for x in positions]
                     for y in positions])
    height, width = highlights.shape[:2]
    ys, fy = _field_coordinates(height, grid_size)
    xs, fx = _field_coordinates(width, grid_size)
    output = np.zeros_like(highlights)
    half = settings[-1]
    for row, col in zip(*np.nonzero(np.any(bank, axis=(0, 1)))):
        dy, dx = row - half, col - half
        if abs(dy) >= height or abs(dx) >= width:
            continue
        src_y = slice(max(0, -dy), min(height, height - dy))
        src_x = slice(max(0, -dx), min(width, width - dx))
        dst_y = slice(src_y.start + dy, src_y.stop + dy)
        dst_x = slice(src_x.start + dx, src_x.stop + dx)
        gy, gx = ys[src_y, None], xs[None, src_x]
        ty, tx = fy[src_y, None], fx[None, src_x]
        top_left = bank[gy, gx, row, col]
        bottom_left = bank[gy + 1, gx, row, col]
        top = top_left + tx * (bank[gy, gx + 1, row, col] - top_left)
        bottom = bottom_left + tx * (bank[gy + 1, gx + 1, row, col] - bottom_left)
        weight = top + ty * (bottom - top)
        output[dst_y, dst_x] += highlights[src_y, src_x] * weight[..., None]
    return output
