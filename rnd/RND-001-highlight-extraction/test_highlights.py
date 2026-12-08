import unittest

import numpy as np

from highlights import extract_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


class HighlightsTests(unittest.TestCase):
    def test_thresholds_hdr_and_signed_channels(self):
        image = np.array([[
            [-2, -2, -2], [1, 1, 1], [1.25, 1.25, 1.25], [2, 2, 2],
            [64, -2, 4], [8, 6, 32], [8, 0, 0],
        ]], dtype=np.float32)
        mask, highlights = extract_cpu(image, gain=2)
        red_luminance = 8 * 0.2126
        t = red_luminance - 1
        expected_mask = [[0, 0, 0.15625, 1, 1, 1, t * t * (3 - 2 * t)]]
        np.testing.assert_allclose(mask, expected_mask, atol=1e-6)
        np.testing.assert_allclose(highlights, image * (2 * mask[..., None]), atol=1e-6)
        self.assertEqual(highlights[0, 4].tolist(), [128, -4, 8])

    def test_invalid_parameters(self):
        image = np.ones((1, 1, 3), dtype=np.float32)
        for args in [(1, 1, 1), (2, 1, 1), (0, 1, -1), (0, np.inf, 1)]:
            with self.subTest(args=args), self.assertRaises(ValueError):
                extract_cpu(image, *args)
        with self.assertRaises(ValueError):
            extract_cpu(image[..., :2])

    def test_gpu_matches_reference(self):
        image = np.random.default_rng(42).uniform(-4, 12, (65, 103, 3)).astype(np.float32)
        image = image[:, ::2]
        options = dict(low=0.25, high=2.5, gain=1.5)
        expected = extract_cpu(image, **options)
        try:
            with OpenCLHighlights() as renderer:
                first = renderer.extract(image, **options)
                second = renderer.extract(image, **options)
                print(f"GPU: {renderer.device_name}")
        except OpenCLUnavailable as exc:
            self.skipTest(str(exc))
        for reference, actual, repeat in zip(expected, first, second):
            np.testing.assert_allclose(actual, reference, rtol=2e-6, atol=2e-6)
            np.testing.assert_array_equal(actual, repeat)


if __name__ == "__main__":
    unittest.main()
