"""Geometric lens flare elements in scene-linear RGB."""

import math
import operator
from dataclasses import dataclass

import numpy as np

from distortion import distort_points_cpu, prepare_distortion, warp_distortion_cpu


@dataclass(frozen=True)
class Ghost:
    position_factor: float
    radius_px: float
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)
    intensity: float = 1.0


@dataclass(frozen=True)
class Diffraction:
    blades: int
    rotation: float
    length_px: float
    width_px: float
    intensity: float = 1.0
    falloff: float = 2.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class Streak:
    rotation: float
    length_px: float
    width_px: float
    intensity: float = 1.0
    falloff: float = 2.0
    tint: tuple[float, float, float] = (1.0, 1.0, 1.0)


def _vector(value, size, name):
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (size,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must contain {size} finite values")
    return vector


def _frame_shape(shape):
    height, width = map(operator.index, shape)
    if height <= 0 or width <= 0:
        raise ValueError("Expected positive frame height and width")
    return height, width


def prepare_ghosts(shape, source_xy, source_rgb, ghosts, optical_center_xy):
    height, width = _frame_shape(shape)
    source = _vector(source_xy, 2, "Source position")
    color = _vector(source_rgb, 3, "Source RGB")
    center = (_vector(optical_center_xy, 2, "Optical center") if optical_center_xy is not None
              else np.array([(width - 1) * 0.5, (height - 1) * 0.5]))

    rows = []
    with np.errstate(over="ignore", invalid="ignore"):
        for ghost in ghosts:
            controls = _vector((ghost.position_factor, ghost.radius_px, ghost.intensity), 3,
                               "Ghost controls")
            factor, radius, intensity = controls
            tint = _vector(ghost.tint, 3, "Ghost tint")
            if radius <= 0 or intensity < 0 or np.any(tint < 0):
                raise ValueError("Expected a positive radius and nonnegative tint and intensity")
            position = center + factor * (source - center)
            peak = color * intensity * tint
            rows.append((*position, radius, *peak))
        packed = np.asarray(rows, dtype=np.float32).reshape(-1, 6)
    if not np.isfinite(packed).all() or np.any(packed[:, 2] <= 0):
        raise ValueError("Ghost position, radius and peak RGB must fit in float32")
    return (height, width), packed


def prepare_ghost_render(shape, source_xy, source_rgb, ghosts, optical_center_xy, distortion, order):
    if order not in ("before_flare", "after_flare"):
        raise ValueError("Expected order='before_flare' or order='after_flare'")
    height, width = _frame_shape(shape)
    prepared_warp = None
    if distortion is not None:
        candidate = prepare_distortion((height, width), distortion)
        if np.any(candidate[0]):
            if order == "before_flare":
                if optical_center_xy is None:
                    optical_center_xy = ((width - 1) / 2, (height - 1) / 2)
                source_xy, optical_center_xy = distort_points_cpu(
                    (source_xy, optical_center_xy), (height, width), distortion,
                )
            else:
                prepared_warp = candidate
    shape, rows = prepare_ghosts((height, width), source_xy, source_rgb, ghosts, optical_center_xy)
    return shape, rows, prepared_warp


def render_ghosts_cpu(shape, source_xy, source_rgb, ghosts, *, optical_center_xy=None,
                      distortion=None, order="after_flare"):
    """Return the additive RGB layer for one source and its ghost elements."""
    (height, width), rows, warp = prepare_ghost_render(
        shape, source_xy, source_rgb, ghosts, optical_center_xy, distortion, order,
    )
    frame = np.zeros((height, width, 3), dtype=np.float32)
    for row in rows:
        center_x, center_y, radius = map(float, row[:3])
        x0, x1 = max(0, math.ceil(center_x - radius)), min(width, math.floor(center_x + radius) + 1)
        y0, y1 = max(0, math.ceil(center_y - radius)), min(height, math.floor(center_y + radius) + 1)
        if x0 >= x1 or y0 >= y1:
            continue
        x = (np.arange(x0, x1, dtype=np.float32) - row[0]) / row[2]
        y = (np.arange(y0, y1, dtype=np.float32) - row[1]) / row[2]
        weight = np.maximum(0, (1 - x[None, :] ** 2) - y[:, None] ** 2)
        frame[y0:y1, x0:x1] += (weight * weight)[..., None] * row[3:]
    return warp_distortion_cpu(frame, distortion) if warp is not None else frame


def _ray_rows(element, color, angles):
    controls = _vector((element.length_px, element.width_px, element.falloff, element.intensity),
                       4, "Ray controls")
    length, width, falloff, intensity = controls
    tint = _vector(element.tint, 3, "Ray tint")
    if min(length, width, falloff) <= 0 or intensity < 0 or np.any(tint < 0):
        raise ValueError("Expected positive length, width and falloff, and nonnegative intensity and tint")
    peak = color * intensity * tint
    return [(math.cos(angle), math.sin(angle), length, width, falloff, *peak) for angle in angles]


def _rotation_degrees(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Ray rotation must be finite")
    return value % 360


def prepare_diffraction(shape, source_xy, source_rgb, diffraction, streak):
    shape = _frame_shape(shape)
    color = _vector(source_rgb, 3, "Source RGB")
    with np.errstate(over="ignore", invalid="ignore"):
        source = _vector(source_xy, 2, "Source position").astype(np.float32)
        rows = []
        if diffraction is not None:
            blades = operator.index(diffraction.blades)
            if not 3 <= blades <= 16:
                raise ValueError("Diffraction expects 3 to 16 blades")
            sector = math.tau / blades
            start = math.radians(_rotation_degrees(diffraction.rotation)) + sector / 2
            count = blades // 2 if blades % 2 == 0 else blades
            rows = _ray_rows(diffraction, color, (start + index * sector for index in range(count)))
        spike_count = len(rows)
        if streak is not None:
            angle = math.radians(_rotation_degrees(streak.rotation))
            rows.extend(_ray_rows(streak, color, (angle,)))
        packed = np.asarray(rows, dtype=np.float32).reshape(-1, 8)
    if not np.isfinite(source).all() or not np.isfinite(packed).all() or np.any(packed[:, 2:5] <= 0):
        raise ValueError("Ray controls, source position and peak RGB must fit in float32")
    return shape, source, packed, spike_count


def _ray_weight(x, y, row):
    axis_x, axis_y, length, width, falloff = row[:5]
    with np.errstate(over="ignore", invalid="ignore"):
        u = np.abs(x * axis_x + y * axis_y) / length
        v = (y * axis_x - x * axis_y) / width
        longitudinal = np.maximum(0, 1 - u) ** falloff
        transverse = np.maximum(0, 1 - v * v)
    return (longitudinal * transverse) * transverse


def render_diffraction_cpu(shape, source_xy, source_rgb, *, diffraction=None, streak=None):
    """Return additive aperture spikes and an optional independent anamorphic streak."""
    (height, width), source, rows, spike_count = prepare_diffraction(
        shape, source_xy, source_rgb, diffraction, streak,
    )
    frame = np.zeros((height, width, 3), dtype=np.float32)
    if not len(rows):
        return frame
    support = float(np.hypot(rows[:, 2].astype(np.float64), rows[:, 3]).max())
    center_x, center_y = map(float, source)
    x0, x1 = max(0, math.ceil(center_x - support)), min(width, math.floor(center_x + support) + 1)
    y0, y1 = max(0, math.ceil(center_y - support)), min(height, math.floor(center_y + support) + 1)
    if x0 >= x1 or y0 >= y1:
        return frame
    x = np.arange(x0, x1, dtype=np.float32)[None, :] - source[0]
    y = np.arange(y0, y1, dtype=np.float32)[:, None] - source[1]
    region = frame[y0:y1, x0:x1]
    if spike_count:
        spikes = np.zeros(region.shape[:2], dtype=np.float32)
        for row in rows[:spike_count]:
            np.maximum(spikes, _ray_weight(x, y, row), out=spikes)
        region[:] = spikes[..., None] * rows[0, 5:]
    if spike_count < len(rows):
        row = rows[-1]
        region += _ray_weight(x, y, row)[..., None] * row[5:]
    return frame
