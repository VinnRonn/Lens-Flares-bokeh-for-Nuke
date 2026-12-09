import unittest
from unittest.mock import patch

import numpy as np

from flare import Diffraction, Streak, render_diffraction_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


class DiffractionReferenceTests(unittest.TestCase):
    def test_blade_count_and_rotation_control_ray_directions(self):
        size = 65
        x, y = np.meshgrid(np.arange(size) - 32, np.arange(size) - 32)
        ring = (np.hypot(x, y) >= 18) & (np.hypot(x, y) <= 23)
        for blades, expected_rays in ((4, 4), (5, 10), (6, 6), (7, 14)):
            with self.subTest(blades=blades):
                settings = Diffraction(blades, rotation=11, length_px=30, width_px=1.5)
                frame = render_diffraction_cpu((size, size), (32, 32), (1, 1, 1),
                                               diffraction=settings)
                support = ring & (frame[..., 0] > 0.01)
                first_ray = np.deg2rad(11 + 180 / blades)
                angles = np.arctan2(y[support], x[support])
                relative = ((angles - first_ray) * expected_rays / (2 * np.pi))
                directions = np.rint(relative).astype(int) % expected_rays
                self.assertEqual(len(np.unique(directions)), expected_rays)
                self.assertLess(float(np.max(np.abs(relative - np.rint(relative)))), 0.18)
        square = render_diffraction_cpu((size, size), (32, 32), (1, 1, 1),
                                        diffraction=Diffraction(4, 45, 28, 1))
        self.assertGreater(square[32, 50, 0], 0)
        self.assertEqual(square[44, 44, 0], 0)

    def test_streak_has_independent_falloff_tint_and_width(self):
        streak = Streak(0, length_px=8, width_px=2, intensity=0.5,
                        falloff=1, tint=(1, 0.5, 0.25))
        frame = render_diffraction_cpu((19, 19), (9, 9), (24, -4, 8), streak=streak)
        peak = np.array([12, -1, 1], dtype=np.float32)
        np.testing.assert_array_equal(frame[9, 9], peak)
        np.testing.assert_array_equal(frame[9, 13], peak * 0.5)
        np.testing.assert_array_equal(frame[10, 9], peak * 0.5625)
        np.testing.assert_array_equal(frame[11, 9], 0)
        np.testing.assert_array_equal(frame[9, 17], 0)

    def test_offscreen_tails_and_additive_combination(self):
        args = (17, 25), (-4, 8), (4, 2, 1)
        diffraction = Diffraction(4, 45, 12, 2)
        streak = Streak(0, 20, 1)
        spikes = render_diffraction_cpu(*args, diffraction=diffraction)
        tail = render_diffraction_cpu(*args, streak=streak)
        both = render_diffraction_cpu(*args, diffraction=diffraction, streak=streak)
        self.assertGreater(spikes[8, 0, 0], 0)
        self.assertGreater(tail[8, 10, 0], 0)
        np.testing.assert_array_equal(both, spikes + tail)
        np.testing.assert_array_equal(render_diffraction_cpu(*args), 0)

    def test_subpixel_motion_changes_ray_intensity_smoothly(self):
        controls = dict(diffraction=Diffraction(5, 11, 24, 2.5), streak=Streak(-8, 28, 2))
        first = render_diffraction_cpu((65, 65), (32.0, 32.0), (1, 1, 1), **controls)
        next_frame = render_diffraction_cpu((65, 65), (32.01, 31.99), (1, 1, 1), **controls)
        max_change = float(np.max(np.abs(next_frame - first)))
        self.assertGreater(max_change, 0)
        self.assertLess(max_change, 0.02)

    def test_invalid_controls(self):
        args = (5, 5), (2, 2), (1, 1, 1)
        for settings in (dict(diffraction=Diffraction(2, 0, 10, 2)),
                         dict(streak=Streak(np.inf, 10, 2)),
                         dict(streak=Streak(0, 10, 0)),
                         dict(streak=Streak(0, 10, 2, falloff=-1))):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                render_diffraction_cpu(*args, **settings)


class OpenCLDiffractionTests(unittest.TestCase):
    def test_offscreen_subpixel_streak_and_spikes_match_reference(self):
        args = (37, 49), (51.25, 16.125), (32, -2, 8)
        diffraction = Diffraction(5, 21, 21, 2.5, intensity=0.75)
        streak = Streak(-8, 35, 1.875, intensity=0.3, falloff=1.75, tint=(0.2, 0.5, 1))
        try:
            with OpenCLHighlights() as renderer:
                for settings in (dict(streak=streak), dict(diffraction=diffraction),
                                 dict(diffraction=diffraction, streak=streak)):
                    with self.subTest(settings=settings):
                        with patch.object(renderer, "check", wraps=renderer.check) as checked:
                            actual = renderer.render_diffraction(*args, **settings)
                        expected = render_diffraction_cpu(*args, **settings)
                        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=2e-6)
                        transfers = [call.args[0] for call in checked.call_args_list
                                     if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
                        self.assertEqual(transfers, ["EnqueueWriteBuffer", "EnqueueReadBuffer"])
                np.testing.assert_array_equal(renderer.render_diffraction(*args), 0)
        except OpenCLUnavailable as exc:
            self.skipTest(str(exc))


if __name__ == "__main__":
    unittest.main()
