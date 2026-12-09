import unittest
from unittest.mock import patch

import numpy as np

from flare import Ghost, render_ghosts_cpu
from opencl_backend import OpenCLHighlights, OpenCLUnavailable


class FlareReferenceTests(unittest.TestCase):
    def test_reflected_position_profile_and_signed_hdr_peak(self):
        source = (16, 10)
        color = (16, -2, 8)
        ghost = Ghost(-0.5, 4, tint=(1, 0.25, 0.25), intensity=0.5)
        frame = render_ghosts_cpu((19, 23), source, color, [ghost], optical_center_xy=(10, 8))
        peak = np.array([8, -0.25, 1], dtype=np.float32)
        np.testing.assert_array_equal(frame[7, 7], peak)
        np.testing.assert_array_equal(frame[7, 9], peak * 0.5625)
        np.testing.assert_array_equal(frame[7, 11], 0)
        np.testing.assert_array_equal(frame[10, 16], 0)

    def test_offscreen_source_can_reflect_into_frame_from_every_side(self):
        for delta_x, delta_y in ((-16, 0), (16, 0), (0, -16), (0, 16),
                                 (-16, -16), (-16, 16), (16, -16), (16, 16)):
            with self.subTest(offset=(delta_x, delta_y)):
                source = (12 + delta_x, 12 + delta_y)
                xy = (12 - delta_x // 2, 12 - delta_y // 2)
                layer = render_ghosts_cpu((25, 25), source, (8, 4, 2), [Ghost(-0.5, 2)])
                np.testing.assert_array_equal(layer[xy[1], xy[0]], [8, 4, 2])

    def test_overlap_is_additive_and_frame_clipping_preserves_visible_samples(self):
        color = (4, 2, 1)
        ghosts = [Ghost(0, 3), Ghost(0, 3, intensity=0.5)]
        full = render_ghosts_cpu((9, 9), (0, 0), color, ghosts)
        clipped = render_ghosts_cpu((9, 9), (0, 0), color, ghosts, optical_center_xy=(0, 4))
        np.testing.assert_array_equal(full[4, 4], [6, 3, 1.5])
        np.testing.assert_array_equal(clipped[:, :5], full[:, 4:])
        np.testing.assert_array_equal(clipped[:, 5:], 0)

    def test_empty_offscreen_and_invalid_elements(self):
        shape, source, color = (9, 9), (16, 4), (4, 2, 1)
        for ghosts in ([], [Ghost(1, 2)]):
            np.testing.assert_array_equal(render_ghosts_cpu(shape, source, color, ghosts), 0)
        for ghost in (Ghost(0, 0), Ghost(0, 1e-60), Ghost(np.nan, 2),
                      Ghost(0, 2, intensity=-1), Ghost(0, 2, tint=(1, -1, 1))):
            with self.subTest(ghost=ghost), self.assertRaises(ValueError):
                render_ghosts_cpu(shape, source, color, [ghost])


class OpenCLFlareTests(unittest.TestCase):
    def test_subpixel_offscreen_and_overlapping_ghosts_match_cpu(self):
        shape = (33, 47)
        source, color = (52.25, 19.125), (32, -2, 8)
        ghosts = [Ghost(-0.55, 7.25), Ghost(-0.5, 4.5, tint=(1, 0.5, 0.25), intensity=0.7),
                  Ghost(0.94, 9.5), Ghost(0.98, 1.5)]
        settings = dict(optical_center_xy=(21.5, 13.75))
        try:
            with OpenCLHighlights() as renderer:
                with patch.object(renderer, "check", wraps=renderer.check) as checked:
                    actual = renderer.render_ghosts(shape, source, color, ghosts, **settings)
                transfers = [call.args[0] for call in checked.call_args_list
                             if call.args[0] in ("EnqueueWriteBuffer", "EnqueueReadBuffer")]
                self.assertEqual(transfers, ["EnqueueWriteBuffer", "EnqueueReadBuffer"])
                np.testing.assert_array_equal(renderer.render_ghosts(shape, source, color, []), 0)
        except OpenCLUnavailable as exc:
            self.skipTest(str(exc))
        expected = render_ghosts_cpu(shape, source, color, ghosts, **settings)
        np.testing.assert_allclose(actual, expected, rtol=3e-6, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
