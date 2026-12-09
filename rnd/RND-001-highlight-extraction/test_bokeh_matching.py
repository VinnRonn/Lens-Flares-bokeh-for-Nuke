import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from aperture import render_bokeh_cpu
from bokeh_matching import (
    BokehCalibrationFrame, BokehProfile, fit_bokeh_profile, load_bokeh_profile, save_bokeh_profile,
)


class BokehMatchingTests(unittest.TestCase):
    def test_recovers_radius_cat_eye_and_gain_and_roundtrips_profile(self):
        shape = (33, 49)
        truth = BokehProfile(shape, radius=3.7, cat_eye=0.68, gain=1.3, blades=5,
                             rotation=19, roundness=0.25)
        frames = []
        for x, y in ((12, 9), (38, 24)):
            rgb = np.zeros((*shape, 3), dtype=np.float32)
            rgb[y, x] = [24, -2, 8]
            frames.append(BokehCalibrationFrame(rgb, render_bokeh_cpu(rgb, **truth.render_settings())))
        initial = BokehProfile(shape, radius=4.5, cat_eye=0.4, blades=5, rotation=19, roundness=0.25)
        fitted, metrics = fit_bokeh_profile(frames, initial, radius_bounds=(2, 6), refinements=4)
        self.assertAlmostEqual(fitted.radius, truth.radius, delta=0.04)
        self.assertAlmostEqual(fitted.cat_eye, truth.cat_eye, delta=0.04)
        self.assertAlmostEqual(fitted.gain, truth.gain, delta=0.02)
        self.assertLess(metrics["relative_rmse"], 0.02)
        self.assertGreater(metrics["cat_eye_endpoint_relative_change"], 0.1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bokeh.json"
            save_bokeh_profile(path, fitted)
            self.assertEqual(load_bokeh_profile(path), fitted)
            content = json.loads(path.read_text())
            content["version"] = 2
            path.write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                load_bokeh_profile(path)

    def test_center_source_reports_zero_cat_eye_sensitivity(self):
        rgb = np.zeros((17, 25, 3), dtype=np.float32)
        rgb[8, 12] = 16
        initial = BokehProfile((17, 25), radius=2.5, cat_eye=0.5)
        frame = BokehCalibrationFrame(rgb, render_bokeh_cpu(rgb, **initial.render_settings()))
        _, metrics = fit_bokeh_profile([frame], initial, radius_bounds=(2, 3), refinements=0)
        self.assertEqual(metrics["cat_eye_endpoint_relative_change"], 0)

    def test_unobservable_and_invalid_calibration_raises(self):
        rgb = np.zeros((9, 13, 3), dtype=np.float32)
        initial = BokehProfile((9, 13), radius=2, cat_eye=0.5)
        for frames, controls in (
            ([], {}),
            ([BokehCalibrationFrame(rgb, rgb)], {}),
            ([BokehCalibrationFrame(rgb, np.ones_like(rgb))], {}),
            ([BokehCalibrationFrame(np.ones((5, 5, 3)), np.ones((5, 5, 3)))], {}),
            ([BokehCalibrationFrame(np.ones_like(rgb) * 4, np.ones_like(rgb))],
             {"cat_eye_bounds": (-1, 1)}),
        ):
            with self.subTest(controls=controls), self.assertRaises(ValueError):
                fit_bokeh_profile(frames, initial, **controls)

    def test_saved_profile_rejects_invalid_optical_settings(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_bokeh_profile(Path(directory) / "bokeh.json",
                                   BokehProfile((9, 13), radius=2, cat_eye=1.5))


if __name__ == "__main__":
    unittest.main()
