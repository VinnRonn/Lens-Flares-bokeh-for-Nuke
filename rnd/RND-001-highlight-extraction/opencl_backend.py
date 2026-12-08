"""Windows OpenCL runner for the standalone R&D prototype."""

import ctypes as c
from contextlib import ExitStack
from pathlib import Path

import numpy as np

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
            kernel_path = Path(__file__).with_name("highlights.cl")
            source = (c.c_char_p * 1)(kernel_path.read_bytes())
            program = self.create(stack, "CreateProgramWithSource", "Program", self.context, 1, source, None)
            try:
                self.check("BuildProgram", program, 1, device_ids, None, None, None)
            except OpenCLError as exc:
                length = Z()
                self.check("GetProgramBuildInfo", program, device, 0x1183, 0, None, c.byref(length))
                log = c.create_string_buffer(length.value)
                self.check("GetProgramBuildInfo", program, device, 0x1183, len(log), log, None)
                raise OpenCLError(log.value.decode(errors="replace")) from exc
            self.kernel = self.create(stack, "CreateKernel", "Kernel", program, b"extract_highlights")
            self.resources = stack.pop_all()
        return self

    def __exit__(self, *exc):
        self.resources.close()

    def extract(self, rgb, low=1.0, high=2.0, gain=1.0, *, color_space="ACEScg"):
        rgb, low, width, gain, weights = prepare(rgb, low, high, gain, color_space)
        mask = np.empty(rgb.shape[:2], dtype=np.float32)
        highlights = np.empty_like(rgb)
        with ExitStack() as buffers:
            source, mask_buffer, highlight_buffer = [
                self.create(buffers, "CreateBuffer", "MemObject", self.context, flags, array.nbytes, None)
                for flags, array in ((4, rgb), (2, mask), (2, highlights))
            ]
            self.check("EnqueueWriteBuffer", self.queue, source, 1, 0, rgb.nbytes, rgb.ctypes.data, 0, None, None)
            args = (P(source), P(mask_buffer), P(highlight_buffer), *map(c.c_float, (low, width, gain, *weights)))
            for index, value in enumerate(args):
                self.check("SetKernelArg", self.kernel, index, c.sizeof(value), c.byref(value))
            count = Z(mask.size)
            self.check("EnqueueNDRangeKernel", self.queue, self.kernel, 1, None, c.byref(count), None, 0, None, None)
            for buffer, array in ((mask_buffer, mask), (highlight_buffer, highlights)):
                self.check("EnqueueReadBuffer", self.queue, buffer, 1, 0, array.nbytes, array.ctypes.data, 0, None, None)
        return mask, highlights
