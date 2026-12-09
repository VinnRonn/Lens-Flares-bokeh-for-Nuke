---
name: opticalfx-gpu-tiling
description: Extend OpticalFX tiled GPU rendering, output ROI, PSF cache lifetime or cancellation. Use when changing tile coordinates, source support, cache invalidation or device buffer ownership.
---

# Tile OpticalFX GPU rendering

Read AGENTS.md and the RND-014 prototype README section. Current entry points are `render_bokeh_tiled`, `render_bokeh_streamed` in `opencl_backend.py` and the reference in `tiling.py`.

Depth compositing uses `render_depth_composite_streamed`. It uploads matching RGB/Z halo rectangles and reads the composited RGB tile.

## Coordinates and source support

Keep the distinction between full-frame source coordinates, output ROI coordinates and tile-local work-item coordinates explicit. The ROI convention is `(x0, y0, x1, y1)` with exclusive upper bounds.

Cat-eye weights depend on the full-frame source position. Preserve source contributions across tile and ROI boundaries. The resident tiled path reads a full-frame highlight buffer. The streamed path uploads a source crop expanded by ceil(radius), clipped to the frame, and passes its origin plus full-frame dimensions to the shared pixel function.

Streamed extraction must use the crop dimensions for memory addressing and the original frame dimensions for field interpolation. Reuse device input, highlight and output buffers across tiles. Only the valid output tile is read back. Include exact per-tile transfer sizes and allocation bounds in tests.

Prepare camera/CoC scalars from the complete depth map once. Reuse them for every crop, including the original frame-width scale and depth unit conversion. Depth visibility needs destination Z and all contributing source Z values within the halo. Compare a foreground boundary and a source outside the requested ROI.

Reuse shared pixel evaluation when full-frame and tiled paths implement the same optics. Compare the tiled result with the full frame and its ROI crop. Include fractional radius, thin images, partial edge tiles and a source outside the requested ROI.

## Cache ownership

The PSF cache has one entry per renderer context. Its key contains normalized aperture settings, cat-eye, field-grid size and radius-profile count. Fixed-radius rendering uses one profile per field point. Depth rendering uses ceil(max_radius) + 1 profiles per field point, interpolated by absolute CoC. Input pixels, thresholds, camera settings, ROI and tile dimensions affect other work.

Build replacement resources before releasing a valid cache entry. Own device buffers with an ExitStack and release them when replacing the entry, explicitly clearing the cache or closing the renderer. Report cache bytes and hit/miss counts. Keep logical allocation estimates distinct from measured driver VRAM usage.

Preserve the existing public rendering methods and their transfer behavior when introducing another cached or tiled path. Renderer calls use shared mutable kernel arguments and are issued sequentially.

## Cancellation and validation

Check cancellation before expensive work, between completed tiles and before readback. A cancelled operation raises RenderAborted. Verify successful retry on the same renderer and retained cache consistency.

The resident callback path waits for each tile through OpenCL Finish. Streaming uses a blocking tile readback, so the preceding tile is complete at the next cancellation check. Cancellation can follow internal tile readbacks and still raises before returning the frame. Use existing tests to check retry and failed cache replacement.

Use opticalfx-validation for numerical comparisons and benchmarks. Measure cold PSF construction, warmed reuse and ROI separately. Record the full input footprint when it is retained on GPU.

For streaming, measure overlap upload volume, per-tile readback, packing and host assembly. Report allocated image buffers separately from the PSF and driver overhead. The full input and assembled output remain in host memory.
