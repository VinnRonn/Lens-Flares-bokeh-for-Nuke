import unittest
from unittest.mock import patch

import numpy as np

from aperture import render_bokeh_cpu
from opencl_backend import OpenCLError, OpenCLHighlights, OpenCLUnavailable, RenderAborted
from tiling import iter_tile_regions, prepare_tiles, render_bokeh_region_cpu


CONTROLS = dict(radius=3.5, blades=5, rotation=19, roundness=0.25, cat_eye=0.8)


class TileReferenceTests(unittest.TestCase):
    def test_region_reference_retains_sources_outside_roi(self):
        rgb = np.zeros((25, 33, 3), dtype=np.float32)
        rgb[12, 14] = [24, -2, 8]
        roi = (16, 8, 24, 17)
        result = render_bokeh_region_cpu(rgb, roi=roi, **CONTROLS)
        full = render_bokeh_cpu(rgb, **CONTROLS)
        np.testing.assert_array_equal(result, full[8:17, 16:24])
        self.assertGreater(float(result[..., 0].sum()), 0)

    def test_tile_and_region_bounds(self):
        for tiles, roi in (((0, 4), None), ((4, 4), (-1, 0, 4, 4)),
                           ((4, 4), (0, 0, 34, 25)), ((4, 4), (5, 0, 4, 4))):
            with self.subTest(tiles=tiles, roi=roi), self.assertRaises(ValueError):
                prepare_tiles((25, 33), tiles, roi)
        self.assertEqual(prepare_tiles((25, 33), (4, 7), (0, 0, 0, 25))[-1], (0, 0, 0, 25))


class OpenCLTileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.renderer = OpenCLHighlights().__enter__()
        except OpenCLUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.addClassCleanup(cls.renderer.__exit__, None, None, None)

    def setUp(self):
        self.renderer.clear_bokeh_cache()
        self.rgb = np.random.default_rng(42).uniform(-3, 24, (25, 66, 3)).astype(np.float32)[:, ::2]

    def test_full_frame_and_roi_match_without_tile_seams(self):
        full = self.renderer.render_bokeh(self.rgb, **CONTROLS)
        for tile_shape in ((1, 1), (7, 11), (128, 128)):
            with self.subTest(tile_shape=tile_shape):
                tiled = self.renderer.render_bokeh_tiled(self.rgb, tile_shape=tile_shape, **CONTROLS)
                np.testing.assert_array_equal(tiled, full)
                roi = (4, 3, 29, 22)
                region = self.renderer.render_bokeh_tiled(self.rgb, roi=roi, tile_shape=tile_shape, **CONTROLS)
                np.testing.assert_array_equal(region, full[3:22, 4:29])
                np.testing.assert_allclose(region, render_bokeh_region_cpu(self.rgb, roi=roi, **CONTROLS),
                                           rtol=4e-6, atol=4e-6)

    def test_thin_frames_and_zero_radius_match_full_render(self):
        for rgb in (self.rgb[:1], self.rgb[:, :1]):
            for radius in (0, 16):
                with self.subTest(shape=rgb.shape, radius=radius):
                    controls = dict(CONTROLS, radius=radius)
                    actual = self.renderer.render_bokeh_tiled(rgb, tile_shape=(3, 5), **controls)
                    np.testing.assert_array_equal(actual, self.renderer.render_bokeh(rgb, **controls))

    def test_streamed_halo_preserves_global_field_coordinates_and_roi(self):
        full = self.renderer.render_bokeh(self.rgb, **CONTROLS)
        for tile_shape in ((1, 1), (7, 11), (128, 128)):
            with self.subTest(tile_shape=tile_shape):
                actual = self.renderer.render_bokeh_streamed(self.rgb, tile_shape=tile_shape, **CONTROLS)
                np.testing.assert_array_equal(actual, full)
                actual_roi = self.renderer.render_bokeh_streamed(
                    self.rgb, tile_shape=tile_shape, roi=(4, 3, 29, 22), **CONTROLS,
                )
                np.testing.assert_array_equal(actual_roi, full[3:22, 4:29])
                np.testing.assert_allclose(actual, render_bokeh_cpu(self.rgb, **CONTROLS),
                                           rtol=4e-6, atol=4e-6)

    def test_streamed_thin_images_and_maximum_radius(self):
        for rgb in (self.rgb[:1], self.rgb[:, :1]):
            for radius in (0, 16):
                with self.subTest(shape=rgb.shape, radius=radius):
                    controls = dict(CONTROLS, radius=radius)
                    actual = self.renderer.render_bokeh_streamed(rgb, tile_shape=(3, 5), **controls)
                    np.testing.assert_array_equal(actual, self.renderer.render_bokeh(rgb, **controls))

    def test_streamed_buffers_are_reused_and_only_halo_regions_are_transferred(self):
        renderer = self.renderer
        renderer.render_bokeh_streamed(self.rgb, **CONTROLS)
        with patch.object(renderer, "check", wraps=renderer.check) as checked:
            with patch.object(renderer, "_buffer", wraps=renderer._buffer) as allocated:
                renderer.render_bokeh_streamed(self.rgb, tile_shape=(7, 11), **CONTROLS)
        sizes = [call.args[1] for call in allocated.call_args_list]
        self.assertEqual(sizes, [15 * 19 * 12, 15 * 19 * 12, 7 * 11 * 12])
        expected = []
        for destination, region in iter_tile_regions(self.rgb.shape[:2], (7, 11), None, 4):
            dx0, dy0, dx1, dy1 = destination
            sx0, sy0, sx1, sy1 = region
            expected.extend([("EnqueueWriteBuffer", (sx1 - sx0) * (sy1 - sy0) * 12),
                             ("EnqueueReadBuffer", (dx1 - dx0) * (dy1 - dy0) * 12)])
        actual = [(call.args[0], call.args[5]) for call in checked.call_args_list
                  if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
        self.assertEqual(actual, expected)

    def test_streamed_roi_receives_highlight_from_outside_requested_region(self):
        rgb = np.zeros_like(self.rgb)
        rgb[12, 14] = [24, -2, 8]
        roi = (16, 8, 24, 17)
        actual = self.renderer.render_bokeh_streamed(rgb, roi=roi, tile_shape=(3, 3), **CONTROLS)
        np.testing.assert_array_equal(actual, self.renderer.render_bokeh(rgb, **CONTROLS)[8:17, 16:24])
        self.assertGreater(float(actual[..., 0].sum()), 0)

    def test_streamed_cancellation_and_retry(self):
        checks = 0

        def cancel():
            nonlocal checks
            checks += 1
            return checks == 3

        renderer = self.renderer
        with patch.object(renderer, "check", wraps=renderer.check) as checked:
            with self.assertRaises(RenderAborted):
                renderer.render_bokeh_streamed(self.rgb, tile_shape=(7, 11), abort=cancel, **CONTROLS)
        self.assertEqual(sum(call.args[0] == "EnqueueReadBuffer" for call in checked.call_args_list), 1)
        actual = renderer.render_bokeh_streamed(self.rgb, tile_shape=(7, 11), **CONTROLS)
        np.testing.assert_array_equal(actual, renderer.render_bokeh(self.rgb, **CONTROLS))

    def test_cache_survives_threshold_roi_and_tile_changes_and_invalidates_geometry(self):
        renderer = self.renderer
        before = renderer.bokeh_cache_info()
        renderer.render_bokeh_tiled(self.rgb, **CONTROLS)
        with patch.object(renderer, "check", wraps=renderer.check) as checked:
            actual = renderer.render_bokeh_tiled(
                self.rgb, roi=(4, 3, 20, 15), tile_shape=(7, 11), low=2, high=4, **CONTROLS,
            )
        kernels = [call.args[2] for call in checked.call_args_list if call.args[0] == "EnqueueNDRangeKernel"]
        self.assertNotIn(renderer.raster_kernel, kernels)
        self.assertNotIn(renderer.normalize_kernel, kernels)
        transfers = [(call.args[0], call.args[5]) for call in checked.call_args_list
                     if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
        self.assertEqual(transfers, [("EnqueueWriteBuffer", self.rgb.nbytes),
                                     ("EnqueueReadBuffer", actual.nbytes)])
        np.testing.assert_allclose(actual, render_bokeh_region_cpu(
            self.rgb, roi=(4, 3, 20, 15), low=2, high=4, **CONTROLS), rtol=4e-6, atol=4e-6)
        cache = renderer.bokeh_cache_info()
        self.assertEqual(cache["misses"] - before["misses"], 1)
        self.assertEqual(cache["hits"] - before["hits"], 1)
        self.assertEqual(cache["entries"], 1)
        self.assertEqual(cache["bytes"], 9 * 9 * 25 * 4)
        for changed in (dict(radius=4), dict(cat_eye=0.3), dict(blades=7),
                        dict(rotation=71), dict(roundness=0.8)):
            previous = renderer.bokeh_cache_info()["misses"]
            renderer.render_bokeh_tiled(self.rgb, **dict(CONTROLS, **changed))
            self.assertEqual(renderer.bokeh_cache_info()["misses"], previous + 1)
        renderer.clear_bokeh_cache()
        self.assertEqual(renderer.bokeh_cache_info()["bytes"], 0)

    def test_cancel_between_tiles_returns_no_partial_frame_and_allows_retry(self):
        checks = 0

        def cancel():
            nonlocal checks
            checks += 1
            return checks == 3

        renderer = self.renderer
        with patch.object(renderer, "check", wraps=renderer.check) as checked:
            with self.assertRaises(RenderAborted):
                renderer.render_bokeh_tiled(self.rgb, tile_shape=(7, 11), abort=cancel, **CONTROLS)
        calls = checked.call_args_list
        self.assertEqual(sum(call.args[0] == "Finish" for call in calls), 1)
        self.assertFalse(any(call.args[0] == "EnqueueReadBuffer" for call in calls))
        recovered = renderer.render_bokeh_tiled(self.rgb, **CONTROLS)
        np.testing.assert_array_equal(recovered, renderer.render_bokeh(self.rgb, **CONTROLS))

    def test_failed_psf_rebuild_preserves_previous_cache(self):
        renderer = self.renderer
        renderer.render_bokeh_tiled(self.rgb, **CONTROLS)
        previous = renderer.bokeh_cache_info()
        with patch.object(renderer, "_psf_to_device", side_effect=OpenCLError("Injected PSF failure")):
            with self.assertRaises(OpenCLError):
                renderer.render_bokeh_tiled(self.rgb, **dict(CONTROLS, radius=5))
        self.assertEqual(renderer.bokeh_cache_info(), previous)
        recovered = renderer.render_bokeh_tiled(self.rgb, **CONTROLS)
        np.testing.assert_array_equal(recovered, renderer.render_bokeh(self.rgb, **CONTROLS))

    def test_empty_region_and_preflight_abort_avoid_device_transfers(self):
        with patch.object(self.renderer, "check", wraps=self.renderer.check) as checked:
            for render in (self.renderer.render_bokeh_tiled, self.renderer.render_bokeh_streamed):
                empty = render(self.rgb, roi=(0, 0, 0, 25), **CONTROLS)
                self.assertEqual(empty.shape, (25, 0, 3))
                with self.assertRaises(RenderAborted):
                    render(self.rgb, abort=lambda: True, **CONTROLS)
        self.assertEqual(checked.call_count, 0)


if __name__ == "__main__":
    unittest.main()
