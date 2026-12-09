"""Output tile and region conventions for full-frame optical inputs."""

import operator

from aperture import render_bokeh_cpu, render_depth_composite_cpu
from distortion import prepare_image


def prepare_tiles(shape, tile_shape, roi):
    height, width = shape
    tile_height, tile_width = map(operator.index, tile_shape)
    if tile_height <= 0 or tile_width <= 0:
        raise ValueError("Expected positive tile height and width")
    bounds = (0, 0, width, height) if roi is None else tuple(map(operator.index, roi))
    if len(bounds) != 4:
        raise ValueError("Expected ROI (x0, y0, x1, y1)")
    x0, y0, x1, y1 = bounds
    if not (0 <= x0 <= x1 <= width and 0 <= y0 <= y1 <= height):
        raise ValueError("ROI must lie inside the full input frame")
    return tile_height, tile_width, bounds


def render_bokeh_region_cpu(rgb, radius, *, roi=None, **controls):
    """Reference an output ROI using the full image and full-frame field coordinates."""
    rgb = prepare_image(rgb)
    _, _, (x0, y0, x1, y1) = prepare_tiles(rgb.shape[:2], (1, 1), roi)
    return render_bokeh_cpu(rgb, radius, **controls)[y0:y1, x0:x1].copy()


def render_depth_composite_region_cpu(rgb, depth, *, roi=None, **controls):
    """Reference a depth-composited ROI using the complete RGB/Z scene."""
    rgb = prepare_image(rgb)
    _, _, (x0, y0, x1, y1) = prepare_tiles(rgb.shape[:2], (1, 1), roi)
    return render_depth_composite_cpu(rgb, depth, **controls)[y0:y1, x0:x1].copy()


def iter_tile_regions(shape, tile_shape, roi, halo):
    """Yield full-frame output and input rectangles, including a clipped source halo."""
    height, width = shape
    tile_height, tile_width, (x0, y0, x1, y1) = prepare_tiles(shape, tile_shape, roi)
    halo = operator.index(halo)
    if halo < 0:
        raise ValueError("Expected a nonnegative halo")
    for y in range(y0, y1, tile_height):
        for x in range(x0, x1, tile_width):
            output = (x, y, min(x + tile_width, x1), min(y + tile_height, y1))
            source = (max(0, x - halo), max(0, y - halo),
                      min(width, output[2] + halo), min(height, output[3] + halo))
            yield output, source
