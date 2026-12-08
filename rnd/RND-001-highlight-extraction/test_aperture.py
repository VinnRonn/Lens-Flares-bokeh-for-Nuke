import unittest
from unittest.mock import patch

import numpy as np

from aperture import MAX_RADIUS, geometric_psf, render_bokeh_cpu
from highlights import extract_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


def impulse_response(render, x, y, **optics):
    image = np.zeros((65, 81, 3), dtype=np.float32)
    image[y, x] = [16, -1, 4]
    output = render(image, radius=5, cat_eye=1, **optics)
    return output[y - 5:y + 6, x - 5:x + 6]


class ApertureReferenceTests(unittest.TestCase):
    def test_circle_symmetry_and_polygon_rotation(self):
        circle = geometric_psf(4.5)
        triangle = geometric_psf(4.5, blades=3)
        np.testing.assert_array_equal(circle, np.rot90(circle))
        np.testing.assert_array_equal(
            geometric_psf(4.5, blades=3, rotation=90), np.rot90(triangle, -1)
        )
        np.testing.assert_array_equal(geometric_psf(4.5, blades=3, roundness=1), circle)
        self.assertGreater(float(np.max(np.abs(circle - triangle))), 0.02)
        for psf in (circle, triangle):
            self.assertAlmostEqual(float(np.sum(psf, dtype=np.float64)), 1.0, places=7)
            self.assertGreaterEqual(float(psf.min()), 0)

    def test_centered_impulse_has_psf_shape_and_preserves_signed_hdr_energy(self):
        rgb = np.zeros((23, 27, 3), dtype=np.float32)
        color = np.array([18, -1, 7], dtype=np.float32)
        rgb[11, 13] = color
        optics = dict(blades=5, rotation=31, roundness=0.25)
        result = render_bokeh_cpu(rgb, 3.5, **optics)
        psf = geometric_psf(3.5, **optics)
        expected = np.zeros_like(rgb)
        expected[7:16, 9:18] = psf[..., None] * color
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_allclose(result.sum(axis=(0, 1)), color, rtol=2e-6)

    def test_zero_radius_and_invalid_settings(self):
        rgb = np.array([[[4, 2, -0.5], [0.1, 0.1, 0.1]]], dtype=np.float32)
        np.testing.assert_array_equal(render_bokeh_cpu(rgb, 0), extract_cpu(rgb)[1])
        np.testing.assert_array_equal(render_bokeh_cpu(rgb, 0, cat_eye=1), extract_cpu(rgb)[1])
        with self.assertRaises(ValueError):
            render_bokeh_cpu(rgb, 3, cat_eye=1.1)
        for bad in (dict(radius=-1), dict(radius=MAX_RADIUS + 1), dict(radius=3, blades=2),
                    dict(radius=3, roundness=1.1), dict(radius=3, rotation=np.inf)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                geometric_psf(**bad)

    def test_cat_eye_clips_aperture_towards_optical_axis(self):
        center = impulse_response(render_bokeh_cpu, 40, 32)
        edge = impulse_response(render_bokeh_cpu, 70, 32)
        other_edge = impulse_response(render_bokeh_cpu, 10, 32)
        corner = impulse_response(render_bokeh_cpu, 70, 54)
        for energy in (center, edge, other_edge, corner):
            np.testing.assert_allclose(energy.sum(axis=(0, 1), dtype=np.float64), [16, -1, 4], atol=8e-6)
        np.testing.assert_allclose(center[..., 0] / 16, geometric_psf(5), atol=1e-8)
        np.testing.assert_allclose(edge[:, ::-1], other_edge, atol=1e-7)
        x = np.arange(-5, 6)[None, :]
        y = np.arange(-5, 6)[:, None]
        self.assertLess(float((edge[..., 0] * x).sum() / 16), -0.8)
        self.assertLess(float((corner[..., 0] * y).sum() / 16), -0.6)

    def test_cat_eye_is_continuous_across_a_field_grid_boundary(self):
        responses = [impulse_response(render_bokeh_cpu, x, 32) for x in (59, 60, 61)]
        for before, after in zip(responses, responses[1:]):
            self.assertLess(float(np.abs(after[..., 0] - before[..., 0]).sum()) / 16, 0.06)


class OpenCLApertureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.renderer = OpenCLHighlights().__enter__()
        except OpenCLUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.addClassCleanup(cls.renderer.__exit__, None, None, None)

    def test_psf_matches_reference(self):
        cases = [
            dict(radius=0),
            dict(radius=0.01, blades=3),
            dict(radius=4.5),
            dict(radius=4.5, blades=3, rotation=90),
            dict(radius=6, blades=7, rotation=-31, roundness=0.35),
            dict(radius=MAX_RADIUS, blades=16, rotation=451.5, roundness=0.8),
        ]
        for case in cases:
            with self.subTest(case=case):
                reference = geometric_psf(**case)
                actual = self.renderer.geometric_psf(**case)
                np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=1e-8)
                self.assertAlmostEqual(float(actual.sum(dtype=np.float64)), 1.0, places=7)

    def test_gpu_chain_matches_cpu_without_intermediate_transfers(self):
        rgb = np.random.default_rng(42).uniform(-4, 16, (35, 29, 3)).astype(np.float32)
        rgb = rgb[:, ::2]
        controls = dict(radius=4.6, blades=5, rotation=53, roundness=0.45,
                        cat_eye=0.8, low=0.8, high=3.0, gain=1.2)
        with patch.object(self.renderer, "check", wraps=self.renderer.check) as checked:
            result = self.renderer.render_bokeh(rgb, **controls)
        expected = render_bokeh_cpu(rgb, **controls)
        np.testing.assert_allclose(result, expected, rtol=3e-6, atol=3e-6)
        np.testing.assert_array_equal(self.renderer.render_bokeh(rgb, **controls), result)

        calls = [call.args for call in checked.call_args_list]
        transfers = [(args[0], args[5]) for args in calls if args[0] in
                     ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
        self.assertEqual(transfers, [("EnqueueWriteBuffer", rgb.nbytes),
                                     ("EnqueueReadBuffer", result.nbytes)])
        self.assertEqual([args[2] for args in calls if args[0] == "EnqueueNDRangeKernel"], [
            self.renderer.kernel, self.renderer.raster_kernel,
            self.renderer.normalize_kernel, self.renderer.convolve_kernel,
        ])

    def test_edges_and_zero_radius_match_reference(self):
        rgb = np.zeros((2, 3, 3), dtype=np.float32)
        rgb[0, 0] = [32, -2, 8]
        for radius in (0, 4):
            with self.subTest(radius=radius):
                np.testing.assert_allclose(
                    self.renderer.render_bokeh(rgb, radius), render_bokeh_cpu(rgb, radius),
                    rtol=2e-6, atol=1e-7,
                )
        result = self.renderer.render_bokeh(rgb, 4)
        self.assertGreater(float(result[..., 0].sum()), 0)
        self.assertLess(float(result[..., 0].sum()), 32)

    def test_cat_eye_matches_impulses_across_field(self):
        for x, y in ((40, 32), (60, 32), (70, 32), (70, 54), (10, 10)):
            with self.subTest(x=x, y=y):
                settings = dict(blades=5, rotation=19, roundness=0.25)
                expected = impulse_response(render_bokeh_cpu, x, y, **settings)
                actual = impulse_response(self.renderer.render_bokeh, x, y, **settings)
                np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-7)

    def test_cat_eye_matches_single_row_and_column(self):
        for shape in ((1, 9, 3), (9, 1, 3)):
            with self.subTest(shape=shape):
                rgb = np.full(shape, 4, dtype=np.float32)
                expected = render_bokeh_cpu(rgb, 3, cat_eye=1)
                actual = self.renderer.render_bokeh(rgb, 3, cat_eye=1)
                np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
