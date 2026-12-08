"""Reference model for highlight extraction in scene-linear Rec.709 RGB."""

import numpy as np


REC709 = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)


def prepare(rgb, low, high, gain):
    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    if rgb.ndim != 3 or rgb.shape[-1] != 3 or not rgb.size:
        raise ValueError("Expected a non-empty image with shape (height, width, 3)")
    low, high, gain = map(np.float32, (low, high, gain))
    with np.errstate(over="ignore"):
        width = high - low
    if not np.isfinite([low, high, gain, width]).all() or width <= 0 or gain < 0:
        raise ValueError("Expected finite thresholds with low < high, and nonnegative gain")
    return rgb, low, width, gain


def extract_cpu(rgb, low=1.0, high=2.0, gain=1.0):
    rgb, low, width, gain = prepare(rgb, low, high, gain)
    luminance = (rgb[..., 0] * REC709[0] + rgb[..., 1] * REC709[1]) + rgb[..., 2] * REC709[2]
    t = np.clip((luminance - low) / width, 0, 1)
    mask = t * t * (3 - 2 * t)
    highlights = rgb * (mask * gain)[..., None]
    return mask, highlights
