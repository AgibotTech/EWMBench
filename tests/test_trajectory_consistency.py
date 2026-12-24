"""Run from the repository root with PYTHONPATH=EWMBench python -m unittest discover -s tests."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.distance import pdist

from trajectory_consistency import HAUSDORFF, eval_traj, farthest_distance


class TestTrajectorySelection(unittest.TestCase):
    def test_uses_original_column_after_skipping_invalid_ground_truth(self):
        path = np.array([[0., 0.], [4., 0.], [4., 3.], [0., 3.]])
        gt = np.stack([np.full_like(path, -1), path, path / 2], axis=1)
        pred = gt + [1., 0.]
        invalid = [True, False, False]
        score, index = HAUSDORFF(pred, gt, invalid, invalid)
        self.assertEqual(index, 1)
        self.assertEqual(score, 1.0)

    def test_diameter_matches_all_pairs(self):
        paths = [
            [[0, 0], [2, 0], [4, 2], [4, 4], [2, 4], [0, 2]],
            [[3, 0], [0, 4]],
            [[3, 0], [0, 4], [1.5, 2], [3, 0]],
            [[1, 2]] * 4,
        ]
        for path in paths:
            with self.subTest(path=path):
                points = np.asarray(path, dtype=float)
                self.assertAlmostEqual(farthest_distance(points), pdist(points).max())

    def test_exact_match_reaches_distance_score_caps(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trajectory.npy"
            np.save(path, np.array([[0., 0.], [4., 0.], [4., 3.], [0., 3.]])[:, None, :])
            result = eval_traj(path, path)
        self.assertEqual(result["hsd"], "1.000")
        self.assertEqual(result["ndtw"], "1.000")
