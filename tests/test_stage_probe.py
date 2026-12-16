import unittest

import numpy as np

from eval.sample_blend import terminal
from eval.stage_probe import boards
from eval.score_blend import scores
from eval.blend_overlap import index_batch, packed_keys


class TestStageProbe(unittest.TestCase):
    def test_exact_d4_overlap(self):
        boards = np.zeros((2, 2, 15, 15), dtype=np.uint8)
        boards[:, 0, 3, 4] = 1
        boards[:, 1, 5, 1] = 1
        lookup = {}
        index_batch(lookup, boards, 0)
        self.assertEqual(len(lookup), 8)
        view = np.rot90(boards[:, :, :, ::-1], 1, axes=(2, 3))
        x = np.packbits(view.reshape(2, 2, 225), axis=2)
        x[:, :, -1] |= 127
        self.assertEqual(lookup[packed_keys(x)[0]], [0, 1])
        self.assertNotIn(packed_keys(x[:, ::-1])[0], lookup)

    def test_stm(self):
        x = boards([{"moves": ["1,2"]}, {"moves": ["1,2", "3,4"]}])
        self.assertEqual(x[:, 2, 1].tolist(), [2, 1])
        self.assertEqual(x[:, 4, 3].tolist(), [0, 2])
        with self.assertRaises(ValueError):
            boards([{"moves": ["3,2", "3,2"]}])

    def test_five_at_border(self):
        for dx, dy in ((0, 1), (1, 0), (1, 1), (-1, 1)):
            x = np.zeros((15, 15), dtype=np.uint8)
            for t in range(5):
                x[14 - dy*t, (14 if dx >= 0 else 0) - dx*t] = 1
                self.assertEqual(terminal(x), t == 4)

    def test_wld_order(self):
        sample = dict(id="a", bucket="train_ab", moves=[], wld=[.7, .1, .2], policy_top=[16, 17, 18])
        ref = dict(sample, oracle_wdl_stm=[.7, .2, .1], oracle_mcts_policy=[["1,1", .9]])
        report = scores([sample], [ref], {})
        self.assertAlmostEqual(report["all"]["blend"]["oracle_mse"], 0)
        self.assertAlmostEqual(report["all"]["blend"]["top1"], 1)
        with self.assertRaises(ValueError):
            scores([sample], [dict(ref, id="b")], {})
