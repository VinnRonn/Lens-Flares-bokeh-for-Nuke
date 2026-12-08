import unittest
from unittest.mock import patch

import numpy as np

from aperture import geometric_psf, render_depth_bokeh_cpu
from defocus import circle_of_confusion_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


CAMERA = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8,
              sensor_width_mm=36, frame_width_px=1920)


class DepthBokehReferenceTests(unittest.TestCase):
    def test_signed_layers_and_fractional_psf(self):
        rgb = np.zeros((25, 30, 3), dtype=np.float32)
        coc = np.zeros(rgb.shape[:2], dtype=np.float32)
        rgb[8, 8], coc[8, 8] = [16, -2, 4], -2.25
        rgb[13, 12], coc[13, 12] = [5, 10, 0], 4
        rgb[18, 19] = [40, 40, 40]
        near, far = render_depth_bokeh_cpu(rgb, coc=coc, max_radius_px=4)

        psf_2 = np.pad(geometric_psf(2), 1)
        psf_3 = geometric_psf(3)
        expected_near = np.zeros_like(near)
        expected_near[5:12, 5:12] = (0.75 * psf_2 + 0.25 * psf_3)[..., None] * rgb[8, 8]
        expected_far = np.zeros_like(far)
        expected_far[9:18, 8:17] = geometric_psf(4)[..., None] * rgb[13, 12]
        np.testing.assert_allclose(near, expected_near, rtol=2e-6, atol=1e-8)
        np.testing.assert_allclose(far, expected_far, rtol=2e-6, atol=1e-8)
        np.testing.assert_allclose(near.sum(axis=(0, 1), dtype=np.float64), rgb[8, 8], atol=2e-6)
        np.testing.assert_allclose(far.sum(axis=(0, 1), dtype=np.float64), rgb[13, 12], atol=2e-6)
        self.assertTrue(np.any((near[..., 0] > 0) & (far[..., 0] > 0)))

    def test_input_validation_and_zero_cap(self):
        rgb = np.full((2, 3, 3), 8, dtype=np.float32)
        coc = np.full(rgb.shape[:2], 4, dtype=np.float32)
        for inputs in ({}, dict(coc=coc[:, :2]), dict(coc=coc, depth=coc), dict(depth=coc),
                       dict(coc=coc, camera=CAMERA), dict(coc=coc, max_radius_px=17)):
            with self.subTest(inputs=inputs.keys()), self.assertRaises(ValueError):
                render_depth_bokeh_cpu(rgb, **inputs)
        for layer in render_depth_bokeh_cpu(rgb, coc=coc, max_radius_px=0):
            np.testing.assert_array_equal(layer, 0)


class OpenCLDepthBokehTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.renderer = OpenCLHighlights().__enter__()
        except OpenCLUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.addClassCleanup(cls.renderer.__exit__, None, None, None)

    def test_depth_chain_matches_cpu_without_intermediate_transfers(self):
        rng = np.random.default_rng(42)
        rgb = rng.uniform(-3, 20, (27, 38, 3)).astype(np.float32)[:, ::2]
        depth = rng.uniform(0.7, 9.0, rgb.shape[:2]).astype(np.float32)
        depth[1, :5] = [0, np.inf, np.nan, 3, 0.05]
        controls = dict(max_radius_px=5.5, blades=5, rotation=19, roundness=0.25, cat_eye=0.8)
        with patch.object(self.renderer, "check", wraps=self.renderer.check) as checked:
            result = self.renderer.render_depth_bokeh(rgb, depth=depth, camera=CAMERA, **controls)
        expected = render_depth_bokeh_cpu(rgb, depth=depth, camera=CAMERA, **controls)
        for actual, reference in zip(result, expected):
            np.testing.assert_allclose(actual, reference, rtol=4e-6, atol=4e-6)

        calls = [call.args for call in checked.call_args_list]
        transfers = [(args[0], args[5]) for args in calls if args[0] in
                     ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
        self.assertEqual(transfers, [("EnqueueWriteBuffer", rgb.nbytes),
                                     ("EnqueueWriteBuffer", depth.nbytes),
                                     ("EnqueueReadBuffer", rgb.nbytes),
                                     ("EnqueueReadBuffer", rgb.nbytes)])
        self.assertEqual([args[2] for args in calls if args[0] == "EnqueueNDRangeKernel"], [
            self.renderer.kernel, self.renderer.defocus_kernel, self.renderer.raster_kernel,
            self.renderer.normalize_kernel, self.renderer.depth_bokeh_kernel,
        ])

        coc = circle_of_confusion_cpu(depth, max_radius_px=controls["max_radius_px"], **CAMERA)
        for actual, via_map in zip(result, self.renderer.render_depth_bokeh(rgb, coc=coc, **controls)):
            np.testing.assert_allclose(actual, via_map, rtol=4e-6, atol=4e-6)
        for actual, repeat in zip(result, self.renderer.render_depth_bokeh(rgb, depth=depth, camera=CAMERA, **controls)):
            np.testing.assert_array_equal(actual, repeat)

    def test_external_map_clipping_invalid_values_and_thin_images(self):
        rgb = np.full((1, 7, 3), 8, dtype=np.float32)
        coc = np.array([[-100, -0.5, -0.0, 1.25, np.nan, np.inf, 100]], dtype=np.float32)
        for settings in (dict(max_radius_px=3.25), dict(max_radius_px=0), dict(cat_eye=1, max_radius_px=3)):
            for actual, expected in zip(self.renderer.render_depth_bokeh(rgb, coc=coc, **settings),
                                        render_depth_bokeh_cpu(rgb, coc=coc, **settings)):
                np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
