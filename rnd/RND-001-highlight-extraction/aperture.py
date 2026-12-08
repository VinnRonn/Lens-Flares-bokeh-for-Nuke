"""CPU reference for geometric aperture and field-dependent bokeh."""

import math
import operator

import numpy as np

from defocus import _circle_of_confusion_cpu, prepare_defocus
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
    bank = _field_psf_bank(settings, cat_eye, grid_size)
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


def _field_psf_bank(settings, cat_eye, grid_size):
    if grid_size == 1:
        return _rasterize_psf(settings, 0.0, 0.0)[None, None]
    shift = -PUPIL_SHIFT * settings[0] * cat_eye
    positions = np.linspace(-1, 1, grid_size)
    return np.array([[_rasterize_psf(settings, shift * x, shift * y) for x in positions]
                     for y in positions])


def prepare_bokeh_depth(image_shape, *, depth, coc, camera, max_radius_px):
    if (depth is None) == (coc is None):
        raise ValueError("Provide either linear depth or a signed CoC map")
    if depth is not None:
        if camera is None:
            raise ValueError("Camera settings are required with linear depth")
        # A cropped map uses the source image width unless the camera supplies the full width.
        prepared = prepare_defocus(depth, **dict(camera, max_radius_px=max_radius_px))
        guide = prepared[0]
    else:
        if camera is not None:
            raise ValueError("Camera settings apply only to linear depth")
        prepared = None
        guide = np.ascontiguousarray(coc, dtype=np.float32)
    if guide.shape != image_shape:
        raise ValueError("Depth or CoC must have the same height and width as RGB")
    return guide, prepared


def render_depth_bokeh_cpu(rgb, *, depth=None, coc=None, camera=None,
                           max_radius_px=MAX_RADIUS, blades=0, rotation=0.0,
                           roundness=0.0, cat_eye=0.0, low=1.0, high=2.0, gain=1.0,
                           color_space="ACEScg"):
    """Return additive near/far layers using source-centered PSF splatting."""
    settings = aperture_settings(max_radius_px, blades, rotation, roundness)
    grid_size = field_grid_size(cat_eye)
    _, highlights = extract_cpu(rgb, low, high, gain, color_space=color_space)
    guide, prepared = prepare_bokeh_depth(highlights.shape[:2], depth=depth, coc=coc,
                                          camera=camera, max_radius_px=settings[0])
    radius_map = _circle_of_confusion_cpu(prepared) if prepared is not None else guide
    return _splat_depth_layers(highlights, radius_map, settings, cat_eye, grid_size)


def depth_composite_controls(camera, gain, depth_tolerance_m):
    gain = float(gain)
    tolerance = float(depth_tolerance_m) / float(camera.get("meters_per_unit", 1.0))
    maximum = np.finfo(np.float32).max
    if not 0 <= gain <= maximum or not 0 <= tolerance <= maximum:
        raise ValueError("Gain and depth tolerance must be finite, nonnegative and fit in float32")
    return np.float32(gain), np.float32(tolerance)


def render_depth_composite_cpu(rgb, depth, *, camera, max_radius_px=MAX_RADIUS,
                               blades=0, rotation=0.0, roundness=0.0, cat_eye=0.0,
                               low=1.0, high=2.0, gain=1.0, color_space="ACEScg",
                               depth_tolerance_m=0.0):
    """Replace out-of-focus highlights with their visible near and far contributions."""
    settings = aperture_settings(max_radius_px, blades, rotation, roundness)
    grid_size = field_grid_size(cat_eye)
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    _, highlights = extract_cpu(rgb, low, high, color_space=color_space)
    guide, prepared = prepare_bokeh_depth(highlights.shape[:2], depth=depth, coc=None,
                                          camera=camera, max_radius_px=settings[0])
    gain, tolerance = depth_composite_controls(camera, gain, depth_tolerance_m)
    radius_map = _circle_of_confusion_cpu(prepared)
    near, far = _splat_depth_layers(highlights, radius_map, settings, cat_eye, grid_size,
                                    visibility=(guide, prepared[1], tolerance))
    moved = np.where(radius_map[..., None] != 0, highlights, 0)
    return rgb + gain * ((near + far) - moved)


def _splat_depth_layers(highlights, radius_map, settings, cat_eye, grid_size, visibility=None):
    limit, *shape_settings, half = settings
    bank = [_field_psf_bank((radius, *shape_settings, half), cat_eye, grid_size)
            for radius in range(half + 1)]
    near, far = np.zeros_like(highlights), np.zeros_like(highlights)
    height, width = highlights.shape[:2]
    if grid_size > 1:
        ys, fy = _field_coordinates(height, grid_size)
        xs, fx = _field_coordinates(width, grid_size)

    active = (limit > 0) & np.isfinite(radius_map) & (radius_map != 0) & np.any(highlights != 0, axis=-1)
    for y, x in zip(*np.nonzero(active)):
        signed = float(radius_map[y, x])
        radius = min(abs(signed), limit)
        lower = math.floor(radius)
        upper = min(lower + 1, half)
        t = np.float32(radius - lower)
        profiles = bank[lower] + t * (bank[upper] - bank[lower])
        if grid_size == 1:
            psf = profiles[0, 0]
        else:
            gy, gx, ty, tx = ys[y], xs[x], fy[y], fx[x]
            top = profiles[gy, gx] + tx * (profiles[gy, gx + 1] - profiles[gy, gx])
            bottom = profiles[gy + 1, gx] + tx * (profiles[gy + 1, gx + 1] - profiles[gy + 1, gx])
            psf = top + ty * (bottom - top)
        y0, y1 = max(0, y - half), min(height, y + half + 1)
        x0, x1 = max(0, x - half), min(width, x + half + 1)
        cropped = psf[y0 - y + half:y1 - y + half, x0 - x + half:x1 - x + half]
        if visibility is not None:
            depth, focal_z, tolerance = visibility
            destination = depth[y0:y1, x0:x1]
            source_z = depth[y, x]
            closer = (destination > focal_z) & (destination < source_z)
            gap = np.zeros_like(destination)
            np.subtract(source_z, destination, out=gap, where=closer)
            cropped = np.where(gap > tolerance, 0, cropped)
        target = near if signed < 0 else far
        target[y0:y1, x0:x1] += highlights[y, x] * cropped[..., None]
    return near, far
