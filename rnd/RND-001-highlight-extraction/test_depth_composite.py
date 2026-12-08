import unittest
from unittest.mock import patch

import numpy as np

from aperture import render_depth_composite_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


CAMERA = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8,
              sensor_width_mm=36, frame_width_px=1920)


def two_planes(foreground=3, background=7):
    rgb = np.full((21, 25, 3), 0.125, dtype=np.float32)
    depth = np.full(rgb.shape[:2], background, dtype=np.float32)
    depth[:, :12] = foreground
    rgb[10, 13] = [32, -2, 8]
    return rgb, depth


class DepthCompositeReferenceTests(unittest.TestCase):
    def test_foreground_blocks_far_highlight_even_when_both_depths_are_far(self):
        for foreground in (3, 5):
            with self.subTest(foreground=foreground):
                rgb, depth = two_planes(foreground)
                blocked = render_depth_composite_cpu(rgb, depth, camera=CAMERA, max_radius_px=5)
                unobstructed = render_depth_composite_cpu(
                    rgb, np.full_like(depth, 7), camera=CAMERA, max_radius_px=5,
                )
                np.testing.assert_array_equal(blocked[:, :12], rgb[:, :12])
                self.assertGreater(float(unobstructed[10, 11, 0]), float(rgb[10, 11, 0]))
                self.assertGreater(float(blocked[10, 12, 0]), float(rgb[10, 12, 0]))
                np.testing.assert_array_equal(blocked[:, 12:], unobstructed[:, 12:])

    def test_near_highlight_can_spread_onto_farther_surface(self):
        rgb, depth = two_planes(foreground=2, background=7)
        rgb[10, 13] = 0.125
        rgb[10, 10] = [24, 4, 8]
        result = render_depth_composite_cpu(rgb, depth, camera=CAMERA, max_radius_px=5)
        self.assertGreater(float(result[10, 12, 0]), float(rgb[10, 12, 0]))

    def test_unoccluded_composite_redistributes_instead_of_adding_energy(self):
        rgb, depth = two_planes(foreground=7, background=7)
        result = render_depth_composite_cpu(rgb, depth, camera=CAMERA, max_radius_px=5)
        np.testing.assert_allclose(result.sum(axis=(0, 1), dtype=np.float64),
                                   rgb.sum(axis=(0, 1), dtype=np.float64), atol=3e-6)
        self.assertLess(float(result[10, 13, 0]), float(rgb[10, 13, 0]))
        for settings in (dict(gain=0), dict(max_radius_px=0)):
            np.testing.assert_array_equal(render_depth_composite_cpu(rgb, depth, camera=CAMERA, **settings), rgb)
        focused = render_depth_composite_cpu(rgb, np.full_like(depth, 3), camera=CAMERA)
        np.testing.assert_array_equal(focused, rgb)

    def test_depth_tolerance_uses_meters_and_invalid_destination_has_no_occlusion(self):
        rgb, depth = two_planes(foreground=6.995, background=7)
        strict = render_depth_composite_cpu(rgb, depth, camera=CAMERA, max_radius_px=5)
        tolerant = render_depth_composite_cpu(
            rgb, depth * 100, camera=dict(CAMERA, meters_per_unit=0.01),
            max_radius_px=5, depth_tolerance_m=0.01,
        )
        self.assertEqual(float(strict[10, 11, 0]), float(rgb[10, 11, 0]))
        self.assertGreater(float(tolerant[10, 11, 0]), float(rgb[10, 11, 0]))
        depth[10, 11] = np.nan
        missing = render_depth_composite_cpu(rgb, depth, camera=CAMERA, max_radius_px=5)
        self.assertGreater(float(missing[10, 11, 0]), float(rgb[10, 11, 0]))


class OpenCLDepthCompositeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.renderer = OpenCLHighlights().__enter__()
        except OpenCLUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.addClassCleanup(cls.renderer.__exit__, None, None, None)

    def test_occlusion_and_gpu_transfers(self):
        rgb, depth = two_planes(background=np.inf)
        settings = dict(camera=CAMERA, max_radius_px=5, blades=5, rotation=19, cat_eye=0.75)
        with patch.object(self.renderer, "check", wraps=self.renderer.check) as checked:
            actual = self.renderer.render_depth_composite(rgb, depth, **settings)
        expected = render_depth_composite_cpu(rgb, depth, **settings)
        np.testing.assert_array_equal(actual[:, :12], rgb[:, :12])
        self.assertGreater(float(actual[10, 12, 0]), float(rgb[10, 12, 0]))
        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-6)

        calls = [call.args for call in checked.call_args_list]
        transfers = [(args[0], args[5]) for args in calls if args[0] in
                     ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
        self.assertEqual(transfers, [("EnqueueWriteBuffer", rgb.nbytes),
                                     ("EnqueueWriteBuffer", depth.nbytes),
                                     ("EnqueueReadBuffer", rgb.nbytes)])
        self.assertEqual([args[2] for args in calls if args[0] == "EnqueueNDRangeKernel"], [
            self.renderer.kernel, self.renderer.defocus_kernel, self.renderer.raster_kernel,
            self.renderer.normalize_kernel, self.renderer.depth_bokeh_kernel,
            self.renderer.composite_kernel,
        ])

    def test_matches_cpu_on_a_mixed_depth_and_hdr_scene(self):
        rng = np.random.default_rng(42)
        rgb = rng.uniform(-3, 20, (25, 42, 3)).astype(np.float32)[:, ::2]
        depth = rng.uniform(0.7, 9.0, rgb.shape[:2]).astype(np.float32)
        depth[1, :6] = [0, np.inf, np.nan, 3, 0.05, -np.inf]
        settings = dict(camera=CAMERA, max_radius_px=5.5, blades=7, roundness=0.2,
                        cat_eye=0.7, gain=0.75, depth_tolerance_m=0.005)
        expected = render_depth_composite_cpu(rgb, depth, **settings)
        actual = self.renderer.render_depth_composite(rgb, depth, **settings)
        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-6)
        np.testing.assert_array_equal(self.renderer.render_depth_composite(rgb, depth, **settings), actual)


if __name__ == "__main__":
    unittest.main()
