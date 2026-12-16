import tempfile
import unittest
from pathlib import Path

import numpy as np
from datagen.mix_terminal import mix, convert


class TestTerminalMix(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((6, 64), dtype=np.float32)
        self.x[:, 16:19] = [.25, .25, .5]
        self.x[:, :3] = [[1, 0, 0], [0, .5, .5], [0, 0, 0], [-1, 1, 1],
                         [.2, .3, .4], [np.nan, 0, 0]]

    def test_mix_or_preserve(self):
        a, valid = mix(self.x, .25)
        np.testing.assert_array_equal(valid, [True, True, False, False, False, False])
        np.testing.assert_array_equal(a[0, 16:19], [.4375, .1875, .375])
        np.testing.assert_array_equal(a[1, 16:19], [.1875, .3125, .5])
        np.testing.assert_equal(a[2:], self.x[2:])
        np.testing.assert_equal(a[:, :16], self.x[:, :16])
        np.testing.assert_equal(a[:, 19:], self.x[:, 19:])
        np.testing.assert_equal(mix(self.x, 0)[0], self.x)
        with self.assertRaises(ValueError):
            mix(self.x, -0.1)
        self.x[0, 16] = 0
        with self.assertRaises(ValueError):
            mix(self.x, .25)

    def test_sources(self):
        with tempfile.TemporaryDirectory() as dir:
            root = Path(dir)
            for group in ("ab_w1", "ab_w2", "vdata_mcts", "vdata_ab", "mcts_inc", "mcts_v5"):
                src = root/group/"s.npz"
                src.parent.mkdir()
                dst = src.with_name("out.npz")
                policy = np.arange(6*225).reshape(6, 225)
                np.savez_compressed(src, globalTargetsNC=self.x, policyTargetsNCMove=policy)
                row = convert((src, dst, .25))
                if group.startswith("mcts_"):
                    self.assertEqual(row["fallback"], 4)
                    self.assertEqual(row["changed"], 2)
                    with np.load(dst) as a:
                        np.testing.assert_array_equal(a["policyTargetsNCMove"], policy)
                else:
                    self.assertEqual(src.read_bytes(), dst.read_bytes())
