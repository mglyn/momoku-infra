import unittest

import numpy as np

from eval.s1_curve import metrics


class TestS1Curve(unittest.TestCase):
    def setUp(self):
        self.rows = [
            dict(bucket="opening", oracle_wdl_stm=[0., 1., 0.], oracle_mcts_policy=[["1,2", 1.]]),
            dict(bucket="midgame", oracle_wdl_stm=[1., 0., 0.], oracle_mcts_policy=[["0,0", 1.]]),
        ]
        self.wdl = np.array([[.5, .5, 0.], [1., 0., 0.]])
        self.pol = np.zeros((2, 225))
        self.pol[0, 31] = 1.
        self.pol[1, :2] = [.4, .6]

    def test_aggregate_and_bucket(self):
        result = metrics(self.rows, self.wdl, self.pol)
        self.assertAlmostEqual(result["opening"]["mse"], .25**2)
        self.assertAlmostEqual(result["all"]["mse"], .25**2/2)
        self.assertAlmostEqual(result["all"]["draw_bias"], -.25)
        self.assertEqual(result["all"]["top1"], .5)
        self.assertEqual(result["all"]["top3"], 1.)
        self.assertEqual(result["midgame"]["top1"], 0.)

    def test_reject_bad_predictions(self):
        for value in [float("nan"), -1., 2.]:
            p = self.pol.copy()
            p[1, 0] = value
            with self.assertRaises(ValueError):
                metrics(self.rows, self.wdl, p)
        with self.assertRaises(ValueError):
            metrics(self.rows, self.wdl[:1], self.pol)
