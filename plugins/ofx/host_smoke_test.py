r"""Run from NukeX Script Editor after selecting a connected OpticalFX Probe.

    exec(open(r"C:\path\to\host_smoke_test.py", encoding="utf-8").read())
"""

import math
import traceback

import nuke


def run(probe=None):
    print("OpticalFX Probe START: Nuke {}".format(
        getattr(nuke, "NUKE_VERSION_STRING", "unknown")), flush=True)
    probe = probe or nuke.selectedNode()
    required = ("cameraFov", "cameraFocusDistance", "cameraSource", "probeReport")
    missing = [name for name in required if probe.knob(name) is None]
    if missing:
        raise AssertionError("Selected node is not OpticalFX Probe; missing: " + ", ".join(missing))
    source = probe.input(0)
    if source is None:
        raise AssertionError("Connect a Constant or float EXR to OpticalFX Probe first")
    if source.width() < 2 or source.height() < 2:
        raise AssertionError("Source dimensions must be at least 2x2")

    probe["cameraFov"].setValue(47.25)
    probe["cameraFocusDistance"].setValue(3.75)
    probe["cameraSource"].setValue("OpticalFXSmokeCamera")

    points = ((0.5, 0.5), (source.width() / 2 + 0.5, source.height() / 2 + 0.5),
              (source.width() - 0.5, source.height() - 0.5))
    maximum_error = 0.0
    samples = 0
    for x, y in points:
        for channel in ("rgba.red", "rgba.green", "rgba.blue", "rgba.alpha"):
            expected = source.sample(channel, x, y, 1, 1)
            actual = probe.sample(channel, x, y, 1, 1)
            if not math.isfinite(expected) or not math.isfinite(actual):
                raise AssertionError("Nonfinite sample at {} ({}, {})".format(channel, x, y))
            error = abs(expected - actual)
            tolerance = 1e-5 * max(1.0, abs(expected))
            if error > tolerance:
                raise AssertionError("Pixel mismatch at {} ({}, {}): {} vs {}".format(
                    channel, x, y, actual, expected))
            maximum_error = max(maximum_error, error)
            samples += 1

    report = probe["probeReport"].value()
    for field in ("OpticalFX Probe report", "host OFX API:", "gpu:",
                  "cameraFov=47.250", "cameraFocusDistance=3.750",
                  'cameraSource="OpticalFXSmokeCamera"'):
        if field not in report:
            raise AssertionError("probeReport is missing {!r}; force a render and retry".format(field))

    print("OpticalFX Probe PASS: {} RGBA samples; max error {}".format(samples, maximum_error),
          flush=True)
    print(report)
    return report


try:
    run()
except Exception as error:
    print("OpticalFX Probe FAIL: {}: {}".format(type(error).__name__, error), flush=True)
    traceback.print_exc()
    raise
