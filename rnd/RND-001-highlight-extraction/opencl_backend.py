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
from highlights import prepare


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
}
SIGNATURES.update({
    "Release" + name: (I, P)
    for name in ("Context", "CommandQueue", "Program", "Kernel", "MemObject")
})


class OpenCLError(RuntimeError):
    pass


class OpenCLUnavailable(OpenCLError):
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
            source = (c.c_char_p * 3)(
                Path(__file__).with_name("highlights.cl").read_bytes(),
                Path(__file__).with_name("aperture.cl").read_bytes(),
                Path(__file__).with_name("defocus.cl").read_bytes(),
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
            self.depth_bokeh_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"convolve_depth_highlights")
            self.composite_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"composite_depth_bokeh")
            self.defocus_kernel = self.create(stack, "CreateKernel", "Kernel", program, b"circle_of_confusion")
            self.resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.resources.close()

    def _buffer(self, stack, nbytes, flags=1):
        return self.create(stack, "CreateBuffer", "MemObject", self.context, flags, nbytes, None)

    def _download(self, buffer, array):
        self.check("EnqueueReadBuffer", self.queue, buffer, 1, 0, array.nbytes, array.ctypes.data, 0, None, None)

    def _upload(self, buffers, array):
        buffer = self._buffer(buffers, array.nbytes, flags=4)
        self.check("EnqueueWriteBuffer", self.queue, buffer, 1, 0, array.nbytes, array.ctypes.data, 0, None, None)
        return buffer

    def _dispatch(self, kernel, shape, *args):
        for index, value in enumerate(args):
            self.check("SetKernelArg", kernel, index, c.sizeof(value), c.byref(value))
        global_size = (Z * len(shape))(*shape)
        self.check("EnqueueNDRangeKernel", self.queue, kernel, len(shape), None, global_size, None, 0, None, None)

    def _extract_to_device(self, buffers, prepared, mask_buffer=None):
        rgb, low, width, gain, weights = prepared
        source = self._upload(buffers, rgb)
        highlights = self._buffer(buffers, rgb.nbytes)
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

    def _circle_of_confusion_to_device(self, buffers, prepared):
        depth, *settings = prepared
        depth_buffer = self._upload(buffers, depth)
        radius = self._buffer(buffers, depth.nbytes)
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
