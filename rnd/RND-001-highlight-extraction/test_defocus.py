import unittest

import numpy as np

from defocus import circle_of_confusion_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


CAMERA = dict(focal_length_mm=50, focus_distance_m=3, f_stop=2.8,
              sensor_width_mm=36, frame_width_px=1920)


class DefocusReferenceTests(unittest.TestCase):
    def test_radius_matches_thin_lens_image_plane_geometry(self):
        depth = np.array([[1.0, 3.0, 5.0, np.inf]], dtype=np.float32)
        focal = 0.050
        film_plane = 1 / (1 / focal - 1 / CAMERA["focus_distance_m"])
        image_plane = 1 / (1 / focal - 1 / depth.astype(np.float64))
        signed_diameter_m = (focal / CAMERA["f_stop"]) * (film_plane / image_plane - 1)
        expected = 0.5 * signed_diameter_m * CAMERA["frame_width_px"] / 0.036
        actual = circle_of_confusion_cpu(depth, **CAMERA)
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
        self.assertLess(float(actual[0, 0]), 0)
        self.assertEqual(float(actual[0, 1]), 0)
        self.assertGreater(float(actual[0, 2]), 0)

    def test_scale_f_stop_and_full_frame_width(self):
        depth = np.array([[1.0, 3.0, 5.0]], dtype=np.float32)
        expected = circle_of_confusion_cpu(depth, **CAMERA)
        actual = circle_of_confusion_cpu(depth * 100, meters_per_unit=0.01, **CAMERA)
        np.testing.assert_allclose(actual, expected, rtol=2e-6)
        stopped_down = circle_of_confusion_cpu(depth, **dict(CAMERA, f_stop=5.6))
        np.testing.assert_allclose(stopped_down, expected / 2)
        wider_frame = circle_of_confusion_cpu(depth, **dict(CAMERA, frame_width_px=3840))
        np.testing.assert_allclose(wider_frame, expected * 2)
        cropped = circle_of_confusion_cpu(depth[:, 1:], **CAMERA)
        np.testing.assert_array_equal(cropped, expected[:, 1:])
        native_width = circle_of_confusion_cpu(depth, **dict(CAMERA, frame_width_px=None))
        np.testing.assert_allclose(native_width, expected * depth.shape[1] / CAMERA["frame_width_px"])

    def test_invalid_depth_and_signed_limit(self):
        depth = [[np.nan, -np.inf, -1.0, 0.0, 0.05, 0.2, 3.0, np.inf]]
        result = circle_of_confusion_cpu(depth, max_radius_px=2.5, **CAMERA)
        np.testing.assert_array_equal(result, [[0, 0, 0, 0, 0, -2.5, 0, 2.5]])

    def test_invalid_camera_and_map(self):
        depth = [[1.0, 2.0]]
        invalid = [dict(f_stop=0), dict(focus_distance_m=0.05), dict(sensor_width_mm=np.nan),
                   dict(meters_per_unit=-1), dict(frame_width_px=0), dict(max_radius_px=-1)]
        for overrides in invalid:
            with self.subTest(**overrides), self.assertRaises(ValueError):
                circle_of_confusion_cpu(depth, **dict(CAMERA, **overrides))
        with self.assertRaises(ValueError):
            circle_of_confusion_cpu([1.0], **CAMERA)


class OpenCLDefocusTests(unittest.TestCase):
    def test_ramp_and_special_values_match_reference(self):
        ramp = np.geomspace(5.001, 100000, 3600, dtype=np.float32).reshape(45, 80)
        ramp = ramp[:, ::2]
        ramp[0, :8] = [np.nan, -np.inf, 0, -1, 5, 299.999, 300, np.inf]
        camera = dict(CAMERA, meters_per_unit=0.01)
        try:
            with OpenCLHighlights() as renderer:
                for limit in (None, 0, 16):
                    with self.subTest(limit=limit):
                        expected = circle_of_confusion_cpu(ramp, max_radius_px=limit, **camera)
                        actual = renderer.circle_of_confusion(ramp, max_radius_px=limit, **camera)
                        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-7)
                        self.assertTrue(np.isfinite(actual).all())
        except OpenCLUnavailable as exc:
            self.skipTest(str(exc))


if __name__ == "__main__":
    unittest.main()
