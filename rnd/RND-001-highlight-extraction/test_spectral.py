import unittest
from unittest.mock import patch

import numpy as np

from chromatic import ChromaticAberration, apply_chromatic_cpu
from spectral import render_spectral_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


class SpectralReferenceTests(unittest.TestCase):
    def test_zero_defocus_matches_signed_linear_projection(self):
        bands = np.array([[[8, -2, 4], [1, 2, 3]]], dtype=np.float32)
        matrix = np.array([[1, 0.1, -0.1], [0, 1, 0], [0.2, 0, 1]], dtype=np.float32)
        result = render_spectral_cpu(bands, [450, 550, 650], [0, 0, 0], matrix)
        np.testing.assert_allclose(result, bands @ matrix, atol=1e-6)

    def test_three_bands_match_rgb_model_and_preserve_projected_energy(self):
        bands = np.zeros((25, 27, 3), dtype=np.float32)
        bands[12, 13] = [16, -2, 8]
        radii = [3.5, 0, 1.25]
        # Wavelength order is blue to red, while the output matrix names the RGB channels.
        matrix = np.eye(3, dtype=np.float32)[::-1].copy()
        result = render_spectral_cpu(bands, [450, 550, 650], radii, matrix)
        expected = apply_chromatic_cpu(bands[..., ::-1], ChromaticAberration(radii_rgb=tuple(radii[::-1])))
        np.testing.assert_array_equal(result, expected)
        np.testing.assert_allclose(result.sum(axis=(0, 1), dtype=np.float64), [8, -2, 16], atol=1e-6)
        edge = np.zeros_like(bands)
        edge[0, 0] = 4
        clipped = render_spectral_cpu(edge, [450, 550, 650], [3, 3, 3], matrix)
        self.assertLess(float(clipped.sum()), 12)

    def test_mixed_psfs_differ_from_one_average_radius(self):
        bands = np.zeros((19, 19, 2), dtype=np.float32)
        bands[9, 9] = 16
        matrix = np.full((2, 3), 0.5, dtype=np.float32)
        spectral = render_spectral_cpu(bands, [500, 600], [0, 4], matrix)
        rgb = bands @ matrix
        averaged = apply_chromatic_cpu(rgb, ChromaticAberration(radii_rgb=(2, 2, 2)))
        self.assertGreater(float(spectral[9, 9, 0] - averaged[9, 9, 0]), 6)
        np.testing.assert_allclose(spectral.sum(axis=(0, 1)), [16, 16, 16], atol=5e-6)

    def test_invalid_spectral_inputs_raise(self):
        bands = np.ones((3, 4, 2), dtype=np.float32)
        for wavelengths, radii, matrix in (
            ([600, 500], [0, 0], np.ones((2, 3))),
            ([500, 500], [0, 0], np.ones((2, 3))),
            ([500, 600], [0, 17], np.ones((2, 3))),
            ([500, 600], [0, 0], np.ones((3, 3))),
        ):
            with self.subTest(wavelengths=wavelengths, radii=radii), self.assertRaises(ValueError):
                render_spectral_cpu(bands, wavelengths, radii, matrix)


class OpenCLSpectralTests(unittest.TestCase):
    def test_many_bands_thin_frames_and_device_transfers(self):
        rng = np.random.default_rng(42)
        try:
            with OpenCLHighlights() as renderer:
                for shape in ((19, 34, 7), (1, 12, 1), (12, 2, 4)):
                    with self.subTest(shape=shape):
                        bands = rng.uniform(-2, 16, shape).astype(np.float32)[:, ::2]
                        count = shape[-1]
                        wavelengths = np.linspace(430, 680, count)
                        radii = np.linspace(0, 3.5, count)
                        matrix = rng.uniform(-0.2, 1, (count, 3)).astype(np.float32)
                        with patch.object(renderer, "check", wraps=renderer.check) as checked:
                            actual = renderer.render_spectral(bands, wavelengths, radii, matrix)
                        expected = render_spectral_cpu(bands, wavelengths, radii, matrix)
                        np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=5e-6)
                        transfers = [call.args[0] for call in checked.call_args_list
                                     if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
                        self.assertEqual(transfers, ["EnqueueWriteBuffer", "EnqueueReadBuffer"])
        except OpenCLUnavailable as exc:
            self.skipTest(str(exc))


if __name__ == "__main__":
    unittest.main()
