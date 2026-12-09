import unittest
from unittest.mock import patch

import numpy as np

from chromatic import ChromaticAberration, apply_chromatic_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


class ChromaticReferenceTests(unittest.TestCase):
    def test_identity_preserves_signed_hdr(self):
        rgb = np.random.default_rng(42).uniform(-4, 24, (9, 13, 3)).astype(np.float32)
        np.testing.assert_array_equal(apply_chromatic_cpu(rgb, ChromaticAberration()), rgb)

    def test_lateral_scale_moves_channels_about_center(self):
        rgb = np.zeros((25, 25, 3), dtype=np.float32)
        rgb[12, 16] = [16, -2, 8]
        result = apply_chromatic_cpu(rgb, ChromaticAberration(scales_rgb=(2, 1, 0.5)))
        self.assertEqual(result[12, 20, 0], 16)
        self.assertEqual(result[12, 16, 1], -2)
        self.assertEqual(result[12, 14, 2], 8)
        rgb[:] = 0
        rgb[12, 12] = 4
        np.testing.assert_array_equal(
            apply_chromatic_cpu(rgb, ChromaticAberration(scales_rgb=(2, 1, 0.5)))[12, 12], [4, 4, 4],
        )

    def test_longitudinal_radii_change_spread_and_preserve_signed_energy(self):
        rgb = np.zeros((25, 25, 3), dtype=np.float32)
        color = np.array([16, -2, 8], dtype=np.float32)
        rgb[12, 12] = color
        result = apply_chromatic_cpu(rgb, ChromaticAberration(radii_rgb=(4, 0, 2)))
        np.testing.assert_allclose(result.sum(axis=(0, 1), dtype=np.float64), color, atol=1e-6)
        self.assertEqual(result[12, 12, 1], -2)
        self.assertGreater(np.count_nonzero(result[..., 0]), np.count_nonzero(result[..., 2]))
        edge = np.zeros_like(rgb)
        edge[0, 0] = 16
        clipped = apply_chromatic_cpu(edge, ChromaticAberration(radii_rgb=(4, 4, 4)))
        self.assertLess(float(clipped[..., 0].sum()), 16)

    def test_invalid_controls(self):
        rgb = np.ones((3, 5, 3), dtype=np.float32)
        for model in (ChromaticAberration(scales_rgb=(1, 0, 1)),
                      ChromaticAberration(radii_rgb=(0, -1, 0)),
                      ChromaticAberration(radii_rgb=(0, 17, 0)),
                      ChromaticAberration(center_xy=(np.nan, 1)),
                      ChromaticAberration(scales_rgb=(1, 1))):
            with self.subTest(model=model), self.assertRaises(ValueError):
                apply_chromatic_cpu(rgb, model)


class OpenCLChromaticTests(unittest.TestCase):
    def test_hdr_thin_frames_and_device_transfers(self):
        rng = np.random.default_rng(42)
        try:
            with OpenCLHighlights() as renderer:
                for shape in ((19, 34, 3), (1, 18, 3), (17, 2, 3)):
                    rgb = rng.uniform(-3, 24, shape).astype(np.float32)[:, ::2]
                    for model in (ChromaticAberration(), ChromaticAberration(
                            scales_rgb=(1.03, 1, 0.97), radii_rgb=(3.5, 0, 1.25), center_xy=(5.25, 7.5))):
                        with self.subTest(shape=shape, model=model):
                            with patch.object(renderer, "check", wraps=renderer.check) as checked:
                                actual = renderer.apply_chromatic(rgb, model)
                            expected = apply_chromatic_cpu(rgb, model)
                            np.testing.assert_allclose(actual, expected, rtol=4e-6, atol=5e-6)
                            transfers = [call.args[0] for call in checked.call_args_list
                                         if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
                            self.assertEqual(transfers, ["EnqueueWriteBuffer", "EnqueueReadBuffer"])
        except OpenCLUnavailable as exc:
            self.skipTest(str(exc))


if __name__ == "__main__":
    unittest.main()
