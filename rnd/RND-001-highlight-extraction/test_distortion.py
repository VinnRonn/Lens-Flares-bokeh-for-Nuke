import unittest
from unittest.mock import patch

import numpy as np

from distortion import LensDistortion, distort_points_cpu, warp_distortion_cpu, warp_stmap_cpu
from flare import Ghost, render_ghosts_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


MODEL = LensDistortion(k1=0.28, k2=0.06, k3=0.015, p1=-0.018, p2=0.013,
                       anamorphic=1.3, center_xy=(24.25, 16.75))


class DistortionReferenceTests(unittest.TestCase):
    def test_radial_tangential_and_anamorphic_point_mapping(self):
        np.testing.assert_allclose(
            distort_points_cpu((20, 15), (21, 21), LensDistortion(k1=0.5, anamorphic=2)),
            [22.5, 16.25],
        )
        np.testing.assert_allclose(
            distort_points_cpu((20, 10), (21, 21), LensDistortion(p1=0.1, p2=-0.1)),
            [17, 11],
        )
        point = distort_points_cpu((30, 15), (21, 21), LensDistortion(k1=0.5))
        self.assertGreater(point[0], 30)

    def test_distort_and_undistort_use_opposite_sampling_directions(self):
        y, x = np.indices((21, 21), dtype=np.float32)
        grid = np.stack((x, y, x - y), axis=-1)
        model = LensDistortion(k1=0.8)
        distorted = warp_distortion_cpu(grid, model)
        undistorted = warp_distortion_cpu(grid, model, direction="undistort")
        np.testing.assert_allclose(distorted[10, 16], grid[10, 15], atol=2e-6)
        np.testing.assert_allclose(undistorted[10, 15], grid[10, 16], atol=2e-6)
        np.testing.assert_array_equal(undistorted[0, 0], 0)
        np.testing.assert_array_equal(warp_distortion_cpu(grid, LensDistortion()), grid)

    def test_stmap_uses_bottom_left_uv_and_black_extension(self):
        rgb = np.arange(12, dtype=np.float32).reshape(2, 2, 3) - 2
        uv = np.array([[[0, 0], [1, 1], [0.5, 0.5], [-0.5, 1], [np.nan, 0], [3, 0]]])
        frame = warp_stmap_cpu(rgb, uv)
        np.testing.assert_array_equal(frame[0, 0], rgb[1, 0])
        np.testing.assert_array_equal(frame[0, 1], rgb[0, 1])
        np.testing.assert_array_equal(frame[0, 2], rgb.mean(axis=(0, 1)))
        np.testing.assert_array_equal(frame[0, 3], rgb[0, 0] * 0.5)
        np.testing.assert_array_equal(frame[0, 4:], 0)

    def test_unsolved_inverse_samples_black_and_invalid_controls_raise(self):
        rgb = np.ones((21, 21, 3), dtype=np.float32)
        folded = warp_distortion_cpu(rgb, LensDistortion(k1=-1))
        np.testing.assert_array_equal(folded[10, 20], 0)
        np.testing.assert_array_equal(folded[10, 10], 1)
        with self.assertRaises(ValueError):
            warp_distortion_cpu(rgb, LensDistortion(anamorphic=0))
        with self.assertRaises(ValueError):
            warp_distortion_cpu(rgb, LensDistortion(), direction="bad")

    def test_flare_order_matches_explicit_pipeline(self):
        shape, source, color = (37, 53), (55.25, 13.75), (20, -2, 8)
        center = (26, 18)
        ghosts = [Ghost(-0.6, 8)]
        original = render_ghosts_cpu(shape, source, color, ghosts, optical_center_xy=center)
        after = render_ghosts_cpu(shape, source, color, ghosts, optical_center_xy=center,
                                 distortion=MODEL, order="after_flare")
        before = render_ghosts_cpu(shape, source, color, ghosts, optical_center_xy=center,
                                  distortion=MODEL, order="before_flare")
        mapped_source, mapped_center = distort_points_cpu((source, center), shape, MODEL)
        np.testing.assert_array_equal(after, warp_distortion_cpu(original, MODEL))
        np.testing.assert_array_equal(before, render_ghosts_cpu(
            shape, mapped_source, color, ghosts, optical_center_xy=mapped_center,
        ))
        self.assertGreater(float(np.max(np.abs(before - after))), 1)


class OpenCLDistortionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.renderer = OpenCLHighlights().__enter__()
        except OpenCLUnavailable as exc:
            raise unittest.SkipTest(str(exc)) from exc
        cls.addClassCleanup(cls.renderer.__exit__, None, None, None)

    def test_distortion_and_custom_map_match_cpu(self):
        rng = np.random.default_rng(42)
        rgb = rng.uniform(-3, 24, (37, 106, 3)).astype(np.float32)[:, ::2]
        for model in (MODEL, LensDistortion(k1=-0.15, p1=0.01), LensDistortion()):
            for direction in ("distort", "undistort"):
                with self.subTest(model=model, direction=direction):
                    actual = self.renderer.warp_distortion(rgb, model, direction=direction)
                    expected = warp_distortion_cpu(rgb, model, direction=direction)
                    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-4)
        folded = self.renderer.warp_distortion(np.ones((21, 21, 3), dtype=np.float32),
                                               LensDistortion(k1=-1))
        np.testing.assert_array_equal(folded[10, 20], 0)
        np.testing.assert_array_equal(folded[10, 10], 1)
        uv = rng.uniform(-0.05, 1.05, (21, 31, 2)).astype(np.float32)
        uv[0, :3] = [[np.nan, 0], [0, np.inf], [0.5, 0.5]]
        np.testing.assert_allclose(self.renderer.warp_stmap(rgb, uv), warp_stmap_cpu(rgb, uv),
                                   rtol=3e-6, atol=3e-6)

    def test_flare_keeps_intermediate_frame_on_gpu(self):
        args = (37, 53), (55.25, 13.75), (20, -2, 8), [Ghost(-0.6, 8)]
        for order in ("after_flare", "before_flare"):
            with self.subTest(order=order):
                settings = dict(distortion=MODEL, order=order)
                with patch.object(self.renderer, "check", wraps=self.renderer.check) as checked:
                    actual = self.renderer.render_ghosts(*args, **settings)
                expected = render_ghosts_cpu(*args, **settings)
                np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-5)
                transfers = [call.args[0] for call in checked.call_args_list
                             if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
                self.assertEqual(transfers, ["EnqueueWriteBuffer", "EnqueueReadBuffer"])
                kernels = [call.args[2] for call in checked.call_args_list
                           if call.args[0] == "EnqueueNDRangeKernel"]
                expected_kernels = [self.renderer.ghost_kernel]
                if order == "after_flare":
                    expected_kernels.append(self.renderer.warp_distortion_kernel)
                self.assertEqual(kernels, expected_kernels)


if __name__ == "__main__":
    unittest.main()
