import unittest

import numpy as np

from eval.symmetry_score import transforms, stats


class TestSymmetryScore(unittest.TestCase):
    def test_complete_group(self):
        maps = list(transforms())
        self.assertEqual(len(maps), 8)
        self.assertEqual(len({tuple(x) for x in maps}), 8)
        self.assertEqual(len({x[1] for x in maps}), 8)
        for x in maps:
            self.assertEqual(x[112], "7,7")
            self.assertEqual(len(set(x)), 225)
        self.assertEqual(maps[0][1], "1,0")

    def test_variance_decomposition(self):
        x = np.array([[0., 1.]*4, [.5]*8])
        r = stats(x, np.array([.5, 1.]))
        self.assertAlmostEqual(r["orientation_mean_mse"], .25)
        self.assertAlmostEqual(r["ensemble_mse"], .125)
        self.assertAlmostEqual(r["mean_variance"], .125)
        with self.assertRaises(ValueError):
            stats(x[:, :4], np.array([0., 1.]))
