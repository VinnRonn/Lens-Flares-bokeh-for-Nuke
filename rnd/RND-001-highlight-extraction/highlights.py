"""Reference model for highlight extraction in scene-linear RGB."""

import numpy as np


LUMINANCE_WEIGHTS = {
    "ACEScg": (0.2722287168, 0.6740817658, 0.0536895174),
    "Rec.709": (0.2126, 0.7152, 0.0722),
}


def prepare(rgb, low, high, gain, color_space):
    if color_space not in LUMINANCE_WEIGHTS:
        raise ValueError(f"Unsupported linear RGB space: {color_space!r}")
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a non-empty image with shape (height, width, 3)")
    low, high, gain = map(np.float32, (low, high, gain))
    with np.errstate(over="ignore"):
        width = high - low
    if not np.isfinite([low, high, gain, width]).all() or width <= 0 or gain < 0:
        raise ValueError("Expected finite thresholds with low < high, and nonnegative gain")
    weights = tuple(map(np.float32, LUMINANCE_WEIGHTS[color_space]))
    return rgb, low, width, gain, weights


def extract_cpu(rgb, low=1.0, high=2.0, gain=1.0, *, color_space="ACEScg"):
    rgb, low, width, gain, (r, g, b) = prepare(rgb, low, high, gain, color_space)
    luminance = (rgb[..., 0] * r + rgb[..., 1] * g) + rgb[..., 2] * b
    t = np.clip((luminance - low) / width, 0, 1)
    mask = t * t * (3 - 2 * t)
    highlights = rgb * (mask * gain)[..., None]
    return mask, highlights
