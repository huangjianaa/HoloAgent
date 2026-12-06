"""Validate shortest-path scoring against grid paths with corner constraints."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.score import shortest_path


class EvaluationPathTests(unittest.TestCase):
    def test_scores_zero_distance_when_already_at_valid_viewpoint(self):
        grid = np.ones((3, 3), dtype=bool)
        self.assertEqual(shortest_path(grid, (1, 1), {(1, 1), (1, 2)}, .1), 0.)

    def test_diagonal_through_two_blocked_corners_is_unreachable(self):
        grid = np.array([[True, False], [False, True]])
        self.assertIsNone(shortest_path(grid, (0, 0), {(1, 1)}, .1))

    def test_shortest_is_to_the_nearest_reachable_viewpoint(self):
        grid = np.array([[True, False, True], [True, True, True]])
        self.assertAlmostEqual(shortest_path(grid, (0, 0), {(0, 2), (1, 2)}, .1), .3)
