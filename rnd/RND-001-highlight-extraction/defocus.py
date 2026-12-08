"""Signed sensor-plane circle-of-confusion radius for linear camera-space Z."""

import math
import operator

import numpy as np


def prepare_defocus(depth, *, focal_length_mm, focus_distance_m, f_stop, sensor_width_mm,
                    meters_per_unit=1.0, frame_width_px=None, max_radius_px=None):
    depth = np.ascontiguousarray(depth, dtype=np.float32)
    if depth.ndim != 2 or not depth.size:
        raise ValueError("Expected a non-empty (height, width) depth map")
    values = tuple(map(float, (focal_length_mm, focus_distance_m, f_stop,
                               sensor_width_mm, meters_per_unit)))
    if not all(math.isfinite(value) and value > 0 for value in values):
        raise ValueError("Camera settings and depth unit size must be finite and positive")
    focal_mm, focus_m, f_stop, sensor_mm, meters_per_unit = values
    focal_m = focal_mm / 1000
    if focus_m <= focal_m:
        raise ValueError("Focus distance must exceed the focal length")

    frame_width = depth.shape[1] if frame_width_px is None else operator.index(frame_width_px)
    if frame_width <= 0:
        raise ValueError("Frame width must be positive")
    limit = float(np.finfo(np.float32).max if max_radius_px is None else max_radius_px)
    if not math.isfinite(limit) or not 0 <= limit <= np.finfo(np.float32).max:
        raise ValueError("Radius limit must be finite, nonnegative and fit in float32")

    # f / f_stop is the pupil diameter; the factor of 1/2 converts diameter to radius.
    scale_px = (focal_mm / f_stop) * (focal_m / (focus_m - focal_m)) * (0.5 * frame_width / sensor_mm)
    with np.errstate(over="ignore", under="ignore"):
        focal_z, focus_z, scale_px = map(np.float32, (focal_m / meters_per_unit,
                                                     focus_m / meters_per_unit, scale_px))
    if (not np.isfinite([focal_z, focus_z, scale_px]).all() or not 0 < focal_z < focus_z
            or scale_px <= 0 or float(focus_z) / float(focal_z) > np.finfo(np.float32).max):
        raise ValueError("Camera settings exceed float32 precision or range")
    return depth, focal_z, focus_z, scale_px, np.float32(limit)


def circle_of_confusion_cpu(depth, **camera):
    """Return the signed radius in pixels. Negative is near, positive is far."""
    return _circle_of_confusion_cpu(prepare_defocus(depth, **camera))


def _circle_of_confusion_cpu(prepared):
    depth, focal_z, focus_z, scale, limit = prepared
    signed_radius = np.zeros_like(depth)
    finite_depth = np.isfinite(depth) & (depth > focal_z)
    z = depth[finite_depth].astype(np.float64)
    radius = scale * ((z - focus_z) / z)
    signed_radius[finite_depth] = np.clip(radius, -limit, limit)
    signed_radius[np.isposinf(depth)] = min(scale, limit)
    return signed_radius
