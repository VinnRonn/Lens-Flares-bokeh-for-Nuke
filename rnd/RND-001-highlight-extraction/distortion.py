"""Brown–Conrady lens distortion and inverse image sampling in scene-linear RGB."""

from dataclasses import dataclass
from operator import index

import numpy as np


INVERSE_STEPS = 12
INVERSE_TOLERANCE = np.float32(2e-7)
MIN_DETERMINANT = np.float32(1e-8)
TILE_ROWS = 64


@dataclass(frozen=True)
class LensDistortion:
    k1: float = 0.0
    k2: float = 0.0
    k3: float = 0.0
    p1: float = 0.0
    p2: float = 0.0
    anamorphic: float = 1.0
    center_xy: tuple[float, float] | None = None


def prepare_distortion(shape, model):
    height, width = map(index, shape)
    if height <= 0 or width <= 0:
        raise ValueError("Expected positive frame height and width")
    center = model.center_xy if model.center_xy is not None else ((width - 1) / 2, (height - 1) / 2)
    if np.shape(center) != (2,):
        raise ValueError("Distortion center must be an (x, y) pair")
    scale = max(1.0, (width - 1) / 2)
    with np.errstate(over="ignore", under="ignore", divide="ignore"):
        coefficients = np.asarray((model.k1, model.k2, model.k3, model.p1, model.p2), dtype=np.float32)
        scales = np.asarray((scale * float(model.anamorphic), scale), dtype=np.float32)
        geometry = np.asarray((*center, *scales, *np.reciprocal(scales)), dtype=np.float32)
    if not np.isfinite(coefficients).all() or not np.isfinite(geometry).all() or np.any(geometry[2:] <= 0):
        raise ValueError("Lens controls must be finite float32 values with a positive anamorphic factor")
    return coefficients, geometry


def inverse_sampling(direction):
    if direction not in ("distort", "undistort"):
        raise ValueError("Expected direction='distort' or direction='undistort'")
    return direction == "distort"


def prepare_image(rgb):
    image = np.ascontiguousarray(rgb, dtype=np.float32)
    if image.ndim != 3 or image.shape[-1] != 3 or not image.size:
        raise ValueError("Expected a non-empty image with shape (height, width, 3)")
    return image


def prepare_stmap(stmap):
    uv = np.ascontiguousarray(stmap, dtype=np.float32)
    if uv.ndim != 3 or uv.shape[-1] != 2 or not uv.size:
        raise ValueError("Expected a non-empty STMap with shape (height, width, 2)")
    return uv


def _polynomial(x, y, coefficients):
    k1, k2, k3, p1, p2 = coefficients
    xx, yy, xy = x * x, y * y, x * y
    r2 = xx + yy
    radial = ((k3 * r2 + k2) * r2 + k1) * r2 + 1
    fx = (x * radial + (2 * p1) * xy) + p2 * (r2 + 2 * xx)
    fy = (y * radial + p1 * (r2 + 2 * yy)) + (2 * p2) * xy
    return fx, fy, radial, r2


def _inverse(target_x, target_y, coefficients):
    k1, k2, k3, p1, p2 = coefficients
    x, y = np.broadcast_arrays(target_x, target_y)
    valid = np.ones(x.shape, dtype=bool)
    for _ in range(INVERSE_STEPS):
        fx, fy, radial, r2 = _polynomial(x, y, coefficients)
        ex, ey = fx - target_x, fy - target_y
        pending = valid & (np.maximum(np.abs(ex), np.abs(ey)) > INVERSE_TOLERANCE)
        if not pending.any():
            break
        slope = (3 * k3 * r2 + 2 * k2) * r2 + k1
        j00 = (radial + (2 * slope) * (x * x)) + ((2 * p1) * y + (6 * p2) * x)
        j01 = ((2 * slope) * (x * y) + (2 * p1) * x) + (2 * p2) * y
        j11 = (radial + (2 * slope) * (y * y)) + ((6 * p1) * y + (2 * p2) * x)
        det = j00 * j11 - j01 * j01
        can_step = pending & (det > MIN_DETERMINANT) & np.isfinite(det)
        valid &= ~pending | can_step
        safe_det = np.where(can_step, det, np.float32(1))
        x = np.where(can_step, x - (j11 * ex - j01 * ey) / safe_det, x)
        y = np.where(can_step, y - (j00 * ey - j01 * ex) / safe_det, y)
    fx, fy, _, _ = _polynomial(x, y, coefficients)
    valid &= np.maximum(np.abs(fx - target_x), np.abs(fy - target_y)) <= INVERSE_TOLERANCE
    return np.where(valid, x, np.nan), np.where(valid, y, np.nan)


def _map_pixels(x, y, prepared, inverse):
    coefficients, (cx, cy, sx, sy, ix, iy) = prepared
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        nx, ny = (x - cx) * ix, (y - cy) * iy
        if inverse:
            dx, dy = _inverse(nx, ny, coefficients)
        else:
            dx, dy, _, _ = _polynomial(nx, ny, coefficients)
        return dx * sx + cx, dy * sy + cy


def distort_points_cpu(points_xy, shape, model):
    """Map undistorted pixel centers to distorted pixel coordinates, including off-frame points."""
    points = np.asarray(points_xy, dtype=np.float32)
    if points.ndim == 0 or points.shape[-1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite (x, y) pixel coordinates")
    prepared = prepare_distortion(shape, model)
    if not np.any(prepared[0]):
        return points.copy()
    return np.stack(_map_pixels(points[..., 0], points[..., 1], prepared, False), axis=-1)


def _sample_black(rgb, x, y):
    height, width = rgb.shape[:2]
    valid = np.isfinite(x) & np.isfinite(y) & (x > -1) & (y > -1) & (x < width) & (y < height)
    x, y = np.where(valid, x, -1), np.where(valid, y, -1)
    ix, iy = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    tx = (x - ix.astype(np.float32))[..., None]
    ty = (y - iy.astype(np.float32))[..., None]

    def tap(dx, dy):
        col, row = ix + dx, iy + dy
        inside = valid & (col >= 0) & (col < width) & (row >= 0) & (row < height)
        sampled = rgb[np.clip(row, 0, height - 1), np.clip(col, 0, width - 1)]
        return np.where(inside[..., None], sampled, 0)

    top = tap(0, 0) * (1 - tx) + tap(1, 0) * tx
    bottom = tap(0, 1) * (1 - tx) + tap(1, 1) * tx
    return top * (1 - ty) + bottom * ty


def warp_distortion_cpu(rgb, model, *, direction="distort"):
    """Resample an RGB frame on the same canvas using the lens model."""
    rgb = prepare_image(rgb)
    height, width = rgb.shape[:2]
    inverse = inverse_sampling(direction)
    prepared = prepare_distortion((height, width), model)
    if not np.any(prepared[0]):
        return rgb.copy()
    result = np.empty_like(rgb)
    x = np.arange(width, dtype=np.float32)[None, :]
    for start in range(0, height, TILE_ROWS):
        stop = min(start + TILE_ROWS, height)
        y = np.arange(start, stop, dtype=np.float32)[:, None]
        result[start:stop] = _sample_black(rgb, *_map_pixels(x, y, prepared, inverse))
    return result


def warp_stmap_cpu(rgb, stmap):
    """Sample source UVs, with v=0 at the bottom and v=1 at the top."""
    rgb, uv = prepare_image(rgb), prepare_stmap(stmap)
    height, width = rgb.shape[:2]
    result = np.empty((*uv.shape[:2], 3), dtype=np.float32)
    with np.errstate(over="ignore", invalid="ignore"):
        for start in range(0, len(uv), TILE_ROWS):
            tile = uv[start:start + TILE_ROWS]
            x = tile[..., 0] * np.float32(width - 1)
            y = (1 - tile[..., 1]) * np.float32(height - 1)
            result[start:start + TILE_ROWS] = _sample_black(rgb, x, y)
    return result
