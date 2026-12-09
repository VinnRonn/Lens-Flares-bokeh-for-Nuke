"""RGB approximation of lateral scale and longitudinal defocus aberration."""

from dataclasses import dataclass

import numpy as np

from aperture import aperture_settings, geometric_psf
from distortion import TILE_ROWS, _sample_black, prepare_image


@dataclass(frozen=True)
class ChromaticAberration:
    scales_rgb: tuple[float, float, float] = (1.0, 1.0, 1.0)
    radii_rgb: tuple[float, float, float] = (0.0, 0.0, 0.0)
    center_xy: tuple[float, float] | None = None


def prepare_chromatic(shape, model):
    height, width = shape
    with np.errstate(over="ignore", divide="ignore"):
        scales = np.asarray(model.scales_rgb, dtype=np.float32)
        inverse = np.reciprocal(scales)
        center = np.asarray(model.center_xy if model.center_xy is not None
                            else ((width - 1) / 2, (height - 1) / 2), dtype=np.float32)
    if (scales.shape != (3,) or not np.isfinite(scales).all() or np.any(scales <= 0)
            or not np.isfinite(inverse).all() or center.shape != (2,) or not np.isfinite(center).all()):
        raise ValueError("Expected three finite positive RGB scales and a finite pixel center")
    if np.shape(model.radii_rgb) != (3,):
        raise ValueError("Expected three RGB blur radii")
    settings = tuple(aperture_settings(radius, 0, 0, 0) for radius in model.radii_rgb)
    return scales, inverse, center, settings


def apply_chromatic_cpu(rgb, model):
    """Blur each channel with a normalized circular PSF, then scale about the optical center."""
    rgb = prepare_image(rgb)
    scales, inverse, center, settings = prepare_chromatic(rgb.shape[:2], model)
    softened = np.empty_like(rgb)
    height, width = rgb.shape[:2]
    for channel, setting in enumerate(settings):
        half = setting[-1]
        psf = geometric_psf(setting[0])
        padded = np.pad(rgb[..., channel], half)
        result = np.zeros((height, width), dtype=np.float32)
        for row, col in zip(*np.nonzero(psf)):
            y, x = 2 * half - row, 2 * half - col
            result += padded[y:y + height, x:x + width] * psf[row, col]
        softened[..., channel] = result
    if np.all(scales == 1):
        return softened
    output = np.empty_like(rgb)
    x = np.arange(width, dtype=np.float32)[None, :]
    for start in range(0, height, TILE_ROWS):
        stop = min(start + TILE_ROWS, height)
        y = np.arange(start, stop, dtype=np.float32)[:, None]
        for channel in range(3):
            sx = (x - center[0]) * inverse[channel] + center[0]
            sy = (y - center[1]) * inverse[channel] + center[1]
            output[start:stop, :, channel] = _sample_black(softened, sx, sy)[..., channel]
    return output
