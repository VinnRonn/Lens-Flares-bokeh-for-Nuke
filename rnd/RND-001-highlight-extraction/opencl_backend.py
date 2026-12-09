"""Windows OpenCL runner for the standalone R&D prototype."""

import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import numpy as np

from aperture import (
    MAX_RADIUS, PUPIL_SHIFT, SUBPIXELS, aperture_settings, depth_composite_controls,
    field_grid_size, prepare_bokeh_depth,
)
from defocus import prepare_defocus
from chromatic import prepare_chromatic
from distortion import (
    inverse_sampling, prepare_distortion, prepare_image, prepare_stmap,
)
from flare import prepare_diffraction, prepare_ghost_render
from highlights import prepare
from spectral import prepare_spectral
from tiling import iter_tile_regions, prepare_tiles


P, U, I, Z, B = c.c_void_p, c.c_uint, c.c_int, c.c_size_t, c.c_ulonglong

SIGNATURES = {
    "GetPlatformIDs": (I, U, P, P),
    "GetDeviceIDs": (I, P, B, U, P, P),
    "GetDeviceInfo": (I, P, U, Z, P, P),
    "CreateContext": (P, P, U, P, P, P, P),
    "CreateCommandQueue": (P, P, P, B, P),
    "CreateProgramWithSource": (P, P, U, P, P, P),
    "BuildProgram": (I, P, U, P, c.c_char_p, P, P),
    "GetProgramBuildInfo": (I, P, P, U, Z, P, P),
    "CreateKernel": (P, P, c.c_char_p, P),
    "CreateBuffer": (P, P, B, Z, P, P),
    "SetKernelArg": (I, P, U, Z, P),
    "EnqueueWriteBuffer": (I, P, P, U, Z, Z, P, U, P, P),
    "EnqueueNDRangeKernel": (I, P, P, U, P, P, P, U, P, P),
    "EnqueueReadBuffer": (I, P, P, U, Z, Z, P, U, P, P),
    "Finish": (I, P),
}
SIGNATURES.update({
    "Release" + name: (I, P)
    for name in ("Context", "CommandQueue", "Program", "Kernel", "MemObject")
})


class OpenCLError(RuntimeError):
    pass


class OpenCLUnavailable(OpenCLError):
    pass


class RenderAborted(OpenCLError):
    pass


class OpenCLHighlights:
    def __init__(self):
        try:
            library = c.WinDLL("OpenCL.dll")
        except (AttributeError, OSError) as exc:
            raise OpenCLUnavailable("Windows OpenCL loader is unavailable") from exc
        self.api = {}
        for name, (result, *arguments) in SIGNATURES.items():
            function = getattr(library, "cl" + name)
            function.restype = result
            function.argtypes = arguments
            self.api[name] = function

    def check(self, name, *args):
        status = self.api[name](*args)
        if status:
            raise OpenCLError(f"cl{name} returned {status}")

    def create(self, stack, name, release, *args):
        status = I()
        handle = self.api[name](*args, c.byref(status))
        if status.value:
            raise OpenCLError(f"cl{name} returned {status.value}")
        stack.callback(self.api["Release" + release], handle)
        return handle

    def __enter__(self):
        with ExitStack() as stack:
            count = U()
            status = self.api["GetPlatformIDs"](0, None, c.byref(count))
            if status == -1001 or (status == 0 and not count.value):
                raise OpenCLUnavailable("No OpenCL platform found")
            if status:
                raise OpenCLError(f"clGetPlatformIDs returned {status}")
            platforms = (P * count.value)()
            self.check("GetPlatformIDs", count.value, platforms, None)
            devices = []
            for platform in platforms:
                found = (P * 1)()
                status = self.api["GetDeviceIDs"](platform, 4, 1, found, None)
                if status == -1:
                    continue
                if status:
                    raise OpenCLError(f"clGetDeviceIDs returned {status}")
                label = c.create_string_buffer(256)
                self.check("GetDeviceInfo", found[0], 0x102B, len(label), label, None)
                devices.append((label.value.decode(errors="replace"), found[0]))
            if not devices:
                raise OpenCLUnavailable("No OpenCL GPU found")
            self.device_name, device = next(
                (item for item in devices if "NVIDIA" in item[0].upper()), devices[0]
            )
            driver = c.create_string_buffer(256)
            self.check("GetDeviceInfo", device, 0x102D, len(driver), driver, None)
            self.driver_version = driver.value.decode(errors="replace")
            device_ids = (P * 1)(device)
            self.context = self.create(stack, "CreateContext", "Context", None, 1, device_ids, None, None)
            self.queue = self.create(stack, "CreateCommandQueue", "CommandQueue", self.context, device, 0)
            source = (c.c_char_p * 7)(
                Path(__file__).with_name("highlights.cl").read_bytes(),
                Path(__file__).with_name("aperture.cl").read_bytes(),
                Path(__file__).with_name("defocus.cl").read_bytes(),
                Path(__file__).with_name("flare.cl").read_bytes(),
                Path(__file__).with_name("distortion.cl").read_bytes(),
                Path(__file__).with_name("chromatic.cl").read_bytes(),
                Path(__file__).with_name("spectral.cl").read_bytes(),
            )
            program = self.create(stack, "CreateProgramWithSource", "Program", self.context, len(source), source, None)
            try:
                self.check("BuildProgram", program, 1, device_ids, None, None, None)
            except OpenCLError as exc:
                length = Z()
                self.check("GetProgramBuildInfo", program, device, 0x1183, 0, None, c.byref(length))
                log = c.create_string_buffer(length.value)
                self.check("GetProgramBuildInfo", program, device, 0x1183, len(log), log, None)
                raise OpenCLError(log.value.decode(errors="replace")) from exc
            self.kernel = self.create(stack, "CreateKernel", "Kernel", program, b"extract_highlights")
            self.raster_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"rasterize_aperture")
            self.normalize_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"normalize_psf")
            self.convolve_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"convolve_highlights")
            self.tile_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"convolve_highlights_tile")
            self.region_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"convolve_highlights_region")
            self.depth_bokeh_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"convolve_depth_highlights")
            self.composite_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"composite_depth_bokeh")
            self.depth_region_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"composite_depth_region")
            self.defocus_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"circle_of_confusion")
            self.ghost_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"render_ghosts")
            self.diffraction_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"render_diffraction")
            self.warp_distortion_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"warp_distortion")
            self.warp_stmap_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"warp_stmap")
            self.chromatic_blur_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"chromatic_blur")
            self.chromatic_scale_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"chromatic_scale")
            self.spectral_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"accumulate_spectral_band")
            self._bokeh_psf_cache = None
            self._bokeh_cache_hits = 0
            self._bokeh_cache_misses = 0
            stack.callback(self.clear_bokeh_cache)
            self.resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.resources.close()

    def clear_bokeh_cache(self):
        """Release the single cached PSF bank."""
        if self._bokeh_psf_cache is not None:
            self._bokeh_psf_cache["resources"].close()
            self._bokeh_psf_cache = None

    def bokeh_cache_info(self):
        cache = self._bokeh_psf_cache
        return {
            "entries": int(cache is not None),
            "bytes": cache["bytes"] if cache is not None else 0,
            "hits": self._bokeh_cache_hits,
            "misses": self._bokeh_cache_misses,
        }

    def _cached_bokeh_psf(self, settings, cat_eye, grid_size, radius_count=1):
        key = (settings, float(cat_eye), grid_size, radius_count)
        if self._bokeh_psf_cache is not None and self._bokeh_psf_cache["key"] == key:
            self._bokeh_cache_hits += 1
            cache = self._bokeh_psf_cache
            return cache["psf"], cache["size"]
        with ExitStack() as resources:
            psf, size = self._psf_to_device(resources, settings, cat_eye, grid_size, radius_count)
            new_cache = dict(key=key, psf=psf, size=size,
                             bytes=size * size * grid_size * grid_size * radius_count * c.sizeof(c.c_float),
                             resources=resources.pop_all())
        self.clear_bokeh_cache()
        self._bokeh_psf_cache = new_cache
        self._bokeh_cache_misses += 1
        return psf, size

    def _buffer(self, stack, nbytes, flags=1):
        return self.create(stack, "CreateBuffer", "MemObject", self.context, flags, nbytes, None)

    def _download(self, buffer, array):
        self.check("EnqueueReadBuffer", self.queue, buffer, 1, 0, array.nbytes, array.ctypes.data, 0, None, None)

    def _upload(self, buffers, array):
        buffer = self._buffer(buffers, array.nbytes, flags=4)
        self._write(buffer, array)
        return buffer

    def _write(self, buffer, array):
        self.check("EnqueueWriteBuffer", self.queue, buffer, 1, 0, array.nbytes, array.ctypes.data, 0, None, None)

    def _dispatch(self, kernel, shape, *args):
        for index, value in enumerate(args):
            self.check("SetKernelArg", kernel, index, c.sizeof(value), c.byref(value))
        global_size = (Z * len(shape))(*shape)
        self.check("EnqueueNDRangeKernel", self.queue, kernel, len(shape), None, global_size, None, 0, None, None)

    def _extract_to_device(self, buffers, prepared, mask_buffer=None, source_buffer=None, highlight_buffer=None):
        rgb, low, width, gain, weights = prepared
        if source_buffer is None:
            source = self._upload(buffers, rgb)
        else:
            source = source_buffer
            self._write(source, rgb)
        highlights = self._buffer(buffers, rgb.nbytes) if highlight_buffer is None else highlight_buffer
        self._dispatch(
            self.kernel, (rgb.size // 3,), P(source), P(mask_buffer or highlights),
            P(highlights), *map(c.c_float, (low, width, gain, *weights)), I(mask_buffer is not None),
        )
        return source, highlights

    def extract(self, rgb, low=1.0, high=2.0, gain=1.0, *, color_space="ACEScg"):
        prepared = prepare(rgb, low, high, gain, color_space)
        rgb = prepared[0]
        mask = np.empty(rgb.shape[:2], dtype=np.float32)
        highlights = np.empty_like(rgb)
        with ExitStack() as buffers:
            mask_buffer = self._buffer(buffers, mask.nbytes, flags=2)
            _, highlight_buffer = self._extract_to_device(buffers, prepared, mask_buffer)
            self._download(mask_buffer, mask)
            self._download(highlight_buffer, highlights)
        return mask, highlights

    def circle_of_confusion(self, depth, **camera):
        """Return the signed radius map for diagnostics."""
        prepared = prepare_defocus(depth, **camera)
        result = np.empty_like(prepared[0])
        with ExitStack() as buffers:
            _, radius = self._circle_of_confusion_to_device(buffers, prepared)
            self._download(radius, result)
        return result

    def render_ghosts(self, shape, source_xy, source_rgb, ghosts, *, optical_center_xy=None,
                      distortion=None, order="after_flare"):
        """Return the additive ghost layer after one upload of the element parameters."""
        (height, width), rows, warp = prepare_ghost_render(
            shape, source_xy, source_rgb, ghosts, optical_center_xy, distortion, order,
        )
        if not len(rows):
            return np.zeros((height, width, 3), dtype=np.float32)
        result = np.empty((height, width, 3), dtype=np.float32)
        with ExitStack() as buffers:
            ghost_buffer = self._upload(buffers, rows)
            output = self._buffer(buffers, result.nbytes)
            self._dispatch(self.ghost_kernel, (width, height), P(ghost_buffer), U(len(rows)), P(output))
            if warp is not None:
                output = self._warp_distortion_to_device(buffers, output, (height, width), warp, True)
            self._download(output, result)
        return result

    def render_diffraction(self, shape, source_xy, source_rgb, *, diffraction=None, streak=None):
        """Return the additive layer with aperture spikes and an independent streak."""
        (height, width), source, rows, spike_count = prepare_diffraction(
            shape, source_xy, source_rgb, diffraction, streak,
        )
        if not len(rows):
            return np.zeros((height, width, 3), dtype=np.float32)
        result = np.empty((height, width, 3), dtype=np.float32)
        with ExitStack() as buffers:
            ray_buffer = self._upload(buffers, rows)
            output = self._buffer(buffers, result.nbytes, flags=2)
            self._dispatch(self.diffraction_kernel, (width, height), P(ray_buffer), U(spike_count),
                           U(spike_count < len(rows)), *map(c.c_float, source), P(output))
            self._download(output, result)
        return result

    def render_spectral(self, bands, wavelengths_nm, radii_px, band_to_rgb):
        """Defocus spectral bands on GPU and read only the projected RGB frame."""
        bands, settings, matrix = prepare_spectral(bands, wavelengths_nm, radii_px, band_to_rgb)
        height, width, count = bands.shape
        result = np.empty((height, width, 3), dtype=np.float32)
        with ExitStack() as buffers:
            source = self._upload(buffers, bands)
            output = self._buffer(buffers, result.nbytes)
            for band, setting in enumerate(settings):
                psf, size = self._psf_to_device(buffers, setting, 0.0, 1)
                self._dispatch(self.spectral_kernel, (width, height), P(source), P(psf), P(output),
                               I(count), I(band), I(size), *map(c.c_float, matrix[band]))
            self._download(output, result)
        return result

    def apply_chromatic(self, rgb, model):
        """Apply RGB defocus and magnification with intermediates on the device."""
        rgb = prepare_image(rgb)
        scales, inverse, center, settings = prepare_chromatic(rgb.shape[:2], model)
        height, width = rgb.shape[:2]
        result = np.empty_like(rgb)
        with ExitStack() as buffers:
            current = self._upload(buffers, rgb)
            if any(setting[0] > 0 for setting in settings):
                profiles = [self._psf_to_device(buffers, setting, 0.0, 1) for setting in settings]
                softened = self._buffer(buffers, rgb.nbytes)
                self._dispatch(self.chromatic_blur_kernel, (width, height), P(current), P(softened),
                               *(P(profile[0]) for profile in profiles),
                               *(I(profile[1]) for profile in profiles))
                current = softened
            if np.any(scales != 1):
                output = self._buffer(buffers, rgb.nbytes)
                self._dispatch(self.chromatic_scale_kernel, (width, height), P(current), P(output),
                               *map(c.c_float, (*center, *inverse)))
                current = output
            self._download(current, result)
        return result

    def warp_distortion(self, rgb, model, *, direction="distort"):
        """Resample an RGB frame on the same canvas using the lens model."""
        rgb = prepare_image(rgb)
        inverse = inverse_sampling(direction)
        prepared = prepare_distortion(rgb.shape[:2], model)
        if not np.any(prepared[0]):
            return rgb.copy()
        result = np.empty_like(rgb)
        with ExitStack() as buffers:
            source = self._upload(buffers, rgb)
            output = self._warp_distortion_to_device(buffers, source, rgb.shape[:2], prepared, inverse)
            self._download(output, result)
        return result

    def _warp_distortion_to_device(self, buffers, source, shape, prepared, inverse):
        height, width = shape
        coefficients, geometry = prepared
        output = self._buffer(buffers, height * width * 3 * c.sizeof(c.c_float))
        self._dispatch(self.warp_distortion_kernel, (width, height), P(source), P(output),
                       *map(c.c_float, (*coefficients, *geometry)), I(inverse))
        return output

    def warp_stmap(self, rgb, stmap):
        """Resample from a custom UV map with v=0 at the bottom of the source."""
        rgb, uv = prepare_image(rgb), prepare_stmap(stmap)
        height, width = rgb.shape[:2]
        result = np.empty((*uv.shape[:2], 3), dtype=np.float32)
        with ExitStack() as buffers:
            source = self._upload(buffers, rgb)
            map_buffer = self._upload(buffers, uv)
            output = self._buffer(buffers, result.nbytes, flags=2)
            self._dispatch(self.warp_stmap_kernel, (uv.size // 2,), P(source), P(map_buffer),
                           P(output), I(width), I(height))
            self._download(output, result)
        return result

    def _circle_of_confusion_to_device(self, buffers, prepared, depth_buffer=None, radius_buffer=None):
        depth, *settings = prepared
        if depth_buffer is None:
            depth_buffer = self._upload(buffers, depth)
        else:
            self._write(depth_buffer, depth)
        radius = self._buffer(buffers, depth.nbytes) if radius_buffer is None else radius_buffer
        self._dispatch(self.defocus_kernel, (depth.size,), P(depth_buffer), P(radius), *map(c.c_float, settings))
        return depth_buffer, radius

    def _psf_to_device(self, buffers, settings, cat_eye, grid_size, radius_count=1):
        radius, blades, angle, roundness, half = settings
        size = half * 2 + 1
        count = size * size
        profile_count = grid_size * grid_size * radius_count
        psf = self._buffer(buffers, count * profile_count * c.sizeof(c.c_float))
        self._dispatch(
            self.raster_kernel, (count * profile_count,), P(psf), I(size), c.c_float(radius),
            I(blades), c.c_float(angle), c.c_float(roundness), I(SUBPIXELS),
            I(grid_size), c.c_float(-PUPIL_SHIFT * cat_eye), I(radius_count),
        )
        self._dispatch(self.normalize_kernel, (profile_count,), P(psf), I(count))
        return psf, size

    def geometric_psf(self, radius, *, blades=0, rotation=0.0, roundness=0.0):
        """Read the PSF for diagnostics. Rendering uses the device buffer directly."""
        settings = aperture_settings(radius, blades, rotation, roundness)
        with ExitStack() as buffers:
            psf, size = self._psf_to_device(buffers, settings, 0.0, 1)
            result = np.empty((size, size), dtype=np.float32)
            self._download(psf, result)
        return result

    def render_depth_bokeh(self, rgb, *, depth=None, coc=None, camera=None,
                           max_radius_px=MAX_RADIUS, blades=0, rotation=0.0,
                           roundness=0.0, cat_eye=0.0, low=1.0, high=2.0, gain=1.0,
                           color_space="ACEScg"):
        """Return final near/far RGB layers while keeping all intermediate buffers on GPU."""
        settings = aperture_settings(max_radius_px, blades, rotation, roundness)
        grid_size = field_grid_size(cat_eye)
        prepared = prepare(rgb, low, high, gain, color_space)
        rgb = prepared[0]
        guide, depth_settings = prepare_bokeh_depth(rgb.shape[:2], depth=depth, coc=coc,
                                                    camera=camera, max_radius_px=settings[0])
        near, far = np.empty_like(rgb), np.empty_like(rgb)
        with ExitStack() as buffers:
            _, _, _, near_buffer, far_buffer = self._depth_layers_to_device(
                buffers, prepared, guide, depth_settings, settings, cat_eye, grid_size,
            )
            self._download(near_buffer, near)
            self._download(far_buffer, far)
        return near, far

    def render_depth_composite(self, rgb, depth, *, camera, max_radius_px=MAX_RADIUS,
                               blades=0, rotation=0.0, roundness=0.0, cat_eye=0.0,
                               low=1.0, high=2.0, gain=1.0, color_space="ACEScg",
                               depth_tolerance_m=0.0):
        """Composite visible near/far highlights onto the source and read only the result."""
        settings = aperture_settings(max_radius_px, blades, rotation, roundness)
        grid_size = field_grid_size(cat_eye)
        prepared = prepare(rgb, low, high, 1.0, color_space)
        rgb = prepared[0]
        guide, depth_settings = prepare_bokeh_depth(rgb.shape[:2], depth=depth, coc=None,
                                                    camera=camera, max_radius_px=settings[0])
        gain, tolerance = depth_composite_controls(camera, gain, depth_tolerance_m)
        result = np.empty_like(rgb)
        with ExitStack() as buffers:
            source, highlights, radius, near, far = self._depth_layers_to_device(
                buffers, prepared, guide, depth_settings, settings, cat_eye, grid_size, tolerance,
            )
            output = self._buffer(buffers, rgb.nbytes, flags=2)
            self._dispatch(
                self.composite_kernel, (rgb.size // 3,), P(source), P(highlights),
                P(radius), P(near), P(far), P(output), c.c_float(gain),
            )
            self._download(output, result)
        return result

    def _depth_layers_to_device(self, buffers, prepared, guide, depth_settings,
                                settings, cat_eye, grid_size, tolerance=None):
        rgb = prepared[0]
        height, width = rgb.shape[:2]
        source, highlights = self._extract_to_device(buffers, prepared)
        if depth_settings is None:
            radius = depth_buffer = self._upload(buffers, guide)
        else:
            depth_buffer, radius = self._circle_of_confusion_to_device(buffers, depth_settings)
        psf, size = self._psf_to_device(buffers, settings, cat_eye, grid_size, settings[-1] + 1)
        near = self._buffer(buffers, rgb.nbytes)
        far = self._buffer(buffers, rgb.nbytes)
        use_visibility = tolerance is not None
        self._dispatch(
            self.depth_bokeh_kernel, (width, height), P(highlights), P(radius), P(psf),
            P(depth_buffer), P(near), P(far), I(width), I(height), I(size),
            I(grid_size), c.c_float(settings[0]), I(use_visibility),
            c.c_float(depth_settings[1] if use_visibility else 0),
            c.c_float(tolerance if use_visibility else 0),
        )
        return source, highlights, radius, near, far

    def render_depth_composite_streamed(
        self, rgb, depth, *, camera, tile_shape=(256, 256), roi=None, abort=None,
        max_radius_px=MAX_RADIUS, blades=0, rotation=0.0, roundness=0.0, cat_eye=0.0,
        low=1.0, high=2.0, gain=1.0, color_space="ACEScg", depth_tolerance_m=0.0,
    ):
        """Stream RGB/Z halo tiles and composite visible depth bokeh on the device."""
        settings = aperture_settings(max_radius_px, blades, rotation, roundness)
        grid_size = field_grid_size(cat_eye)
        prepared = prepare(rgb, low, high, 1.0, color_space)
        rgb = prepared[0]
        height, width = rgb.shape[:2]
        guide, depth_settings = prepare_bokeh_depth(
            (height, width), depth=depth, coc=None, camera=camera, max_radius_px=settings[0],
        )
        gain, tolerance = depth_composite_controls(camera, gain, depth_tolerance_m)
        tile_height, tile_width, bounds = prepare_tiles((height, width), tile_shape, roi)
        x0, y0, x1, y1 = bounds
        if abort is not None and not callable(abort):
            raise ValueError("Expected an abort callback or None")
        if abort is not None and abort():
            raise RenderAborted("Depth render cancelled before upload")
        result = np.empty((y1 - y0, x1 - x0, 3), dtype=np.float32)
        if not result.size:
            return result
        max_height, max_width = min(tile_height, y1 - y0), min(tile_width, x1 - x0)
        halo = settings[-1]
        scalar_bytes = c.sizeof(c.c_float)
        input_bytes = min(height, max_height + 2 * halo) * min(width, max_width + 2 * halo) * scalar_bytes
        with ExitStack() as buffers:
            source = self._buffer(buffers, input_bytes * 3, flags=4)
            highlights = self._buffer(buffers, input_bytes * 3)
            depth_buffer = self._buffer(buffers, input_bytes, flags=4)
            radius = self._buffer(buffers, input_bytes)
            output = self._buffer(buffers, max_height * max_width * 3 * scalar_bytes, flags=2)
            psf, size = self._cached_bokeh_psf(settings, cat_eye, grid_size, halo + 1)
            for destination, region in iter_tile_regions((height, width), tile_shape, bounds, halo):
                if abort is not None and abort():
                    raise RenderAborted("Depth render cancelled between streamed tiles")
                dx0, dy0, dx1, dy1 = destination
                sx0, sy0, sx1, sy1 = region
                tile = np.ascontiguousarray(rgb[sy0:sy1, sx0:sx1])
                tile_depth = np.ascontiguousarray(guide[sy0:sy1, sx0:sx1])
                self._extract_to_device(
                    buffers, (tile, *prepared[1:]), source_buffer=source, highlight_buffer=highlights,
                )
                self._circle_of_confusion_to_device(
                    buffers, (tile_depth, *depth_settings[1:]), depth_buffer=depth_buffer, radius_buffer=radius,
                )
                self._dispatch(
                    self.depth_region_kernel, (dx1 - dx0, dy1 - dy0),
                    P(source), P(highlights), P(radius), P(psf), P(depth_buffer), P(output),
                    *map(I, (sx1 - sx0, sy1 - sy0, size, grid_size)),
                    *map(c.c_float, (settings[0], depth_settings[1], tolerance, gain)),
                    *map(I, (sx0, sy0, width, height, dx0, dy0)),
                )
                tile_result = np.empty((dy1 - dy0, dx1 - dx0, 3), dtype=np.float32)
                self._download(output, tile_result)
                result[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0] = tile_result
            if abort is not None and abort():
                raise RenderAborted("Depth render cancelled before returning the frame")
        return result

    def render_bokeh_streamed(self, rgb, radius, *, tile_shape=(256, 256), roi=None, abort=None,
                              blades=0, rotation=0.0, roundness=0.0, cat_eye=0.0,
                              low=1.0, high=2.0, gain=1.0, color_space="ACEScg"):
        """Stream halo-expanded source tiles through reusable device buffers."""
        settings = aperture_settings(radius, blades, rotation, roundness)
        grid_size = field_grid_size(cat_eye)
        prepared = prepare(rgb, low, high, gain, color_space)
        rgb = prepared[0]
        height, width = rgb.shape[:2]
        tile_height, tile_width, bounds = prepare_tiles((height, width), tile_shape, roi)
        x0, y0, x1, y1 = bounds
        if abort is not None and not callable(abort):
            raise ValueError("Expected an abort callback or None")
        if abort is not None and abort():
            raise RenderAborted("Bokeh render cancelled before upload")
        result = np.empty((y1 - y0, x1 - x0, 3), dtype=np.float32)
        if not result.size:
            return result
        max_height, max_width = min(tile_height, y1 - y0), min(tile_width, x1 - x0)
        halo = settings[-1]
        pixel_bytes = 3 * c.sizeof(c.c_float)
        input_bytes = min(height, max_height + 2 * halo) * min(width, max_width + 2 * halo) * pixel_bytes
        with ExitStack() as buffers:
            source = self._buffer(buffers, input_bytes, flags=4)
            highlights = self._buffer(buffers, input_bytes)
            output = self._buffer(buffers, max_height * max_width * pixel_bytes, flags=2)
            psf, size = self._cached_bokeh_psf(settings, cat_eye, grid_size)
            for destination, region in iter_tile_regions((height, width), tile_shape, bounds, halo):
                if abort is not None and abort():
                    raise RenderAborted("Bokeh render cancelled between streamed tiles")
                dx0, dy0, dx1, dy1 = destination
                sx0, sy0, sx1, sy1 = region
                tile = np.ascontiguousarray(rgb[sy0:sy1, sx0:sx1])
                self._extract_to_device(
                    buffers, (tile, *prepared[1:]), source_buffer=source, highlight_buffer=highlights,
                )
                self._dispatch(
                    self.region_kernel, (dx1 - dx0, dy1 - dy0), P(highlights), P(psf), P(output),
                    *map(I, (sx1 - sx0, sy1 - sy0, size, grid_size, sx0, sy0, width, height, dx0, dy0)),
                )
                tile_result = np.empty((dy1 - dy0, dx1 - dx0, 3), dtype=np.float32)
                self._download(output, tile_result)
                result[dy0 - y0:dy1 - y0, dx0 - x0:dx1 - x0] = tile_result
            if abort is not None and abort():
                raise RenderAborted("Bokeh render cancelled before returning the frame")
        return result

    def render_bokeh_tiled(self, rgb, radius, *, tile_shape=(128, 128), roi=None, abort=None,
                           blades=0, rotation=0.0, roundness=0.0, cat_eye=0.0,
                           low=1.0, high=2.0, gain=1.0, color_space="ACEScg"):
        """Render an output ROI in tiles, with full-frame input and one cached PSF bank."""
        settings = aperture_settings(radius, blades, rotation, roundness)
        grid_size = field_grid_size(cat_eye)
        prepared = prepare(rgb, low, high, gain, color_space)
        height, width = prepared[0].shape[:2]
        tile_height, tile_width, (x0, y0, x1, y1) = prepare_tiles((height, width), tile_shape, roi)
        if abort is not None and not callable(abort):
            raise ValueError("Expected an abort callback or None")
        if abort is not None and abort():
            raise RenderAborted("Bokeh render cancelled before upload")
        result = np.empty((y1 - y0, x1 - x0, 3), dtype=np.float32)
        if not result.size:
            return result
        with ExitStack() as buffers:
            _, highlights = self._extract_to_device(buffers, prepared)
            psf, size = self._cached_bokeh_psf(settings, cat_eye, grid_size)
            output = self._buffer(buffers, result.nbytes, flags=2)
            for tile_y in range(0, y1 - y0, tile_height):
                for tile_x in range(0, x1 - x0, tile_width):
                    if abort is not None and abort():
                        raise RenderAborted("Bokeh render cancelled between tiles")
                    shape = (min(tile_width, x1 - x0 - tile_x), min(tile_height, y1 - y0 - tile_y))
                    self._dispatch(
                        self.tile_kernel, shape, P(highlights), P(psf), P(output),
                        *map(I, (width, height, size, grid_size, x0, y0, x1 - x0, tile_x, tile_y)),
                    )
                    if abort is not None:
                        self.check("Finish", self.queue)
            if abort is not None and abort():
                raise RenderAborted("Bokeh render cancelled before readback")
            self._download(output, result)
        return result

    def render_bokeh(self, rgb, radius, *, blades=0, rotation=0.0, roundness=0.0,
                     cat_eye=0.0, low=1.0, high=2.0, gain=1.0, color_space="ACEScg"):
        settings = aperture_settings(radius, blades, rotation, roundness)
        grid_size = field_grid_size(cat_eye)
        prepared = prepare(rgb, low, high, gain, color_space)
        rgb = prepared[0]
        height, width = rgb.shape[:2]
        result = np.empty_like(rgb)
        with ExitStack() as buffers:
            _, highlights = self._extract_to_device(buffers, prepared)
            psf, size = self._psf_to_device(buffers, settings, cat_eye, grid_size)
            output = self._buffer(buffers, result.nbytes, flags=2)
            self._dispatch(
                self.convolve_kernel, (width, height), P(highlights), P(psf),
                P(output), I(width), I(height), I(size), I(grid_size),
            )
            self._download(output, result)
        return result
