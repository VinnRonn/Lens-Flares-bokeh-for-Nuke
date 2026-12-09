import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from flare import Ghost, render_ghosts_cpu
from profile_matching import CalibrationFrame, GhostProfile, fit_ghost_profile, load_profile, save_profile


class ProfileMatchingTests(unittest.TestCase):
    def test_recovers_overlapping_ghosts_from_multiple_source_positions(self):
        shape = (33, 49)
        truth = (Ghost(-0.65, 5.5, (0.25, 0.6, 1), 0.4),
                 Ghost(-0.38, 4, (1, 0.3, 0.2), 0.25))
        frames = []
        for source in ((53, 10), (6, -8)):
            color = (24, -2, 8)
            rgb = render_ghosts_cpu(shape, source, color, truth)
            frames.append(CalibrationFrame(rgb, source, color))
        profile, metrics = fit_ghost_profile(
            frames, [Ghost(-0.59, 6), Ghost(-0.42, 3.5)],
            factor_bounds=(-1, 0), radius_bounds=(2, 8),
        )
        self.assertTrue(metrics["converged"])
        self.assertLess(metrics["relative_rmse"], 0.002)
        self.assertEqual(metrics["gain_design_rank_rgb"], [2, 2, 2])
        for fitted, original in zip(profile.ghosts, truth):
            self.assertAlmostEqual(fitted.position_factor, original.position_factor, delta=0.001)
            self.assertAlmostEqual(fitted.radius_px, original.radius_px, delta=0.015)
            np.testing.assert_allclose(np.array(fitted.tint) * fitted.intensity,
                                       np.array(original.tint) * original.intensity, atol=0.001)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            save_profile(path, profile)
            restored = load_profile(path)
            self.assertEqual(profile, restored)
            source = (58, 25)
            np.testing.assert_allclose(
                render_ghosts_cpu(shape, source, color, restored.ghosts),
                render_ghosts_cpu(shape, source, color, truth), atol=0.003, rtol=0.01,
            )

    def test_iteration_limit_is_reported(self):
        shape, source, color = (17, 25), (30, 2), (4, 2, 1)
        truth = [Ghost(-0.5, 3)]
        frame = CalibrationFrame(render_ghosts_cpu(shape, source, color, truth), source, color)
        _, metrics = fit_ghost_profile([frame], [Ghost(-0.4, 4)], max_sweeps=1)
        self.assertFalse(metrics["converged"])
        self.assertEqual(metrics["sweeps"], 1)

    def test_invalid_or_unobservable_calibration_raises(self):
        rgb = np.ones((9, 13, 3), dtype=np.float32)
        for frames, ghosts in (
            ([], [Ghost(-0.5, 2)]),
            ([CalibrationFrame(rgb, (6, 4), (4, 2, 1))], [Ghost(-0.5, 2)]),
            ([CalibrationFrame(rgb, (15, 4), (4, 0, 1))], [Ghost(-0.5, 2)]),
            ([CalibrationFrame(rgb, (100, 4), (4, 2, 1))], [Ghost(1, 2)]),
        ):
            with self.subTest(frames=len(frames)), self.assertRaises(ValueError):
                fit_ghost_profile(frames, ghosts)

    def test_profile_rejects_unknown_version_and_nonfinite_controls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            profile = GhostProfile((9, 13), (Ghost(-0.5, 2),))
            save_profile(path, profile)
            content = json.loads(path.read_text())
            content["version"] = 2
            path.write_text(json.dumps(content))
            with self.assertRaises(ValueError):
                load_profile(path)
            with self.assertRaises(ValueError):
                save_profile(path, GhostProfile((9, 13), (Ghost(np.nan, 2),)))


if __name__ == "__main__":
    unittest.main()
