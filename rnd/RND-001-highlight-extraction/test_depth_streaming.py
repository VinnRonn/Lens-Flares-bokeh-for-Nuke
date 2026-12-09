import unittest
from unittest.mock import patch

import numpy as np

from aperture import render_depth_composite_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable, RenderAborted
from tiling import iter_tile_regions, render_depth_composite_region_cpu


CAMERA = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8,
              sensor_width_mm=36, frame_width_px=1920)
CONTROLS = dict(camera=CAMERA, max_radius_px=3.5, blades=5, rotation=19,
                roundness=0.25, cat_eye=0.8, depth_tolerance_m=0.005)


class DepthStreamingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.renderer = OpenCLHighlights().__enter__()
        except OpenCLUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.addClassCleanup(cls.renderer.__exit__, None, None, None)

    def setUp(self):
        self.renderer.clear_bokeh_cache()
        rng = np.random.default_rng(42)
        self.rgb = rng.uniform(-3, 24, (25, 66, 3)).astype(np.float32)[:, ::2]
        self.depth = rng.uniform(0.7, 9, (25, 66)).astype(np.float32)[:, ::2]
        self.depth[1, :6] = [np.nan, np.inf, -np.inf, 0, 0.05, 3]

    def test_strided_hdr_and_invalid_depth_match_full_frame_and_roi(self):
        renderer = self.renderer
        full = renderer.render_depth_composite(self.rgb, self.depth, **CONTROLS)
        for tiles in ((1, 1), (7, 11), (128, 128)):
            with self.subTest(tiles=tiles):
                actual = renderer.render_depth_composite_streamed(
                    self.rgb, self.depth, tile_shape=tiles, **CONTROLS,
                )
                np.testing.assert_array_equal(actual, full)
                roi = (4, 3, 29, 22)
                actual = renderer.render_depth_composite_streamed(
                    self.rgb, self.depth, tile_shape=tiles, roi=roi, **CONTROLS,
                )
                np.testing.assert_array_equal(actual, full[3:22, 4:29])
                expected = render_depth_composite_region_cpu(self.rgb, self.depth, roi=roi, **CONTROLS)
                np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-6)

    def test_occlusion_and_source_outside_roi_are_preserved(self):
        rgb = np.full((33, 49, 3), 0.125, dtype=np.float32)
        rgb[16, 26] = [32, -2, 8]
        depth = np.full((33, 49), 7, dtype=np.float32)
        depth[:, :24] = 3
        roi = (18, 9, 25, 24)
        controls = dict(CONTROLS, max_radius_px=5)
        actual = self.renderer.render_depth_composite_streamed(rgb, depth, roi=roi, tile_shape=(3, 3), **controls)
        expected = render_depth_composite_cpu(rgb, depth, **controls)[9:24, 18:25]
        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=4e-6)
        np.testing.assert_array_equal(actual[:, :6], rgb[9:24, 18:24])
        self.assertGreater(float(actual[7, 6, 0]), 0.125)

    def test_default_frame_width_and_centimeter_units_match_full_model(self):
        camera = dict(focal_length_mm=100, focus_distance_m=3, f_stop=0.4, sensor_width_mm=10)
        for scale in (1, 100):
            with self.subTest(scale=scale):
                controls = dict(CONTROLS, camera=dict(camera, meters_per_unit=1 / scale))
                depth = self.depth * scale
                actual = self.renderer.render_depth_composite_streamed(
                    self.rgb, depth, tile_shape=(7, 11), **controls,
                )
                np.testing.assert_array_equal(
                    actual, self.renderer.render_depth_composite(self.rgb, depth, **controls),
                )

    def test_thin_frames_zero_and_max_radius(self):
        for rgb, depth in ((self.rgb[:1], self.depth[:1]), (self.rgb[:, :1], self.depth[:, :1])):
            for radius in (0, 16):
                with self.subTest(shape=rgb.shape, radius=radius):
                    controls = dict(CONTROLS, max_radius_px=radius)
                    actual = self.renderer.render_depth_composite_streamed(
                        rgb, depth, tile_shape=(3, 5), **controls,
                    )
                    np.testing.assert_array_equal(actual, self.renderer.render_depth_composite(rgb, depth, **controls))

    def test_device_buffers_reused_with_rgb_depth_uploads_and_rgb_readback_only(self):
        renderer = self.renderer
        renderer.render_depth_composite_streamed(self.rgb, self.depth, **CONTROLS)
        with patch.object(renderer, "_buffer", wraps=renderer._buffer) as allocated:
            with patch.object(renderer, "check", wraps=renderer.check) as checked:
                renderer.render_depth_composite_streamed(
                    self.rgb, self.depth, tile_shape=(7, 11), **CONTROLS,
                )
        self.assertEqual([call.args[1] for call in allocated.call_args_list],
                         [3420, 3420, 1140, 1140, 924])
        expected = []
        for destination, region in iter_tile_regions(self.rgb.shape[:2], (7, 11), None, 4):
            dx0, dy0, dx1, dy1 = destination
            sx0, sy0, sx1, sy1 = region
            count = (sx1 - sx0) * (sy1 - sy0)
            expected.extend([("EnqueueWriteBuffer", count * 12), ("EnqueueWriteBuffer", count * 4),
                             ("EnqueueReadBuffer", (dx1 - dx0) * (dy1 - dy0) * 12)])
        actual = [(call.args[0], call.args[5]) for call in checked.call_args_list
                  if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
        self.assertEqual(actual, expected)

    def test_cache_distinguishes_fixed_psf_and_depth_radius_bank(self):
        renderer = self.renderer
        before = renderer.bokeh_cache_info()["misses"]
        renderer.render_bokeh_streamed(self.rgb, radius=3.5, cat_eye=0.8)
        self.assertEqual(renderer.bokeh_cache_info()["bytes"], 8100)
        controls = dict(CONTROLS, blades=0, rotation=0, roundness=0)
        renderer.render_depth_composite_streamed(self.rgb, self.depth, **controls)
        self.assertEqual(renderer.bokeh_cache_info()["misses"], before + 2)
        self.assertEqual(renderer.bokeh_cache_info()["bytes"], 40500)
        with patch.object(renderer, "check", wraps=renderer.check) as checked:
            renderer.render_depth_composite_streamed(
                self.rgb, self.depth, **dict(controls, camera=dict(CAMERA, focus_distance_m=4)),
            )
        self.assertFalse(any(call.args[0] == "EnqueueNDRangeKernel" and call.args[2] == renderer.raster_kernel
                             for call in checked.call_args_list))

    def test_cancel_retry_and_empty_region(self):
        renderer = self.renderer
        with patch.object(renderer, "check", wraps=renderer.check) as checked:
            empty = renderer.render_depth_composite_streamed(
                self.rgb, self.depth, roi=(0, 0, 0, 25), **CONTROLS,
            )
            with self.assertRaises(RenderAborted):
                renderer.render_depth_composite_streamed(self.rgb, self.depth, abort=lambda: True, **CONTROLS)
        self.assertEqual(empty.shape, (25, 0, 3))
        self.assertEqual(checked.call_count, 0)
        checks = 0

        def cancel():
            nonlocal checks
            checks += 1
            return checks == 3

        with self.assertRaises(RenderAborted):
            renderer.render_depth_composite_streamed(
                self.rgb, self.depth, tile_shape=(7, 11), abort=cancel, **CONTROLS,
            )
        actual = renderer.render_depth_composite_streamed(self.rgb, self.depth, **CONTROLS)
        np.testing.assert_array_equal(actual, renderer.render_depth_composite(self.rgb, self.depth, **CONTROLS))


if __name__ == "__main__":
    unittest.main()
