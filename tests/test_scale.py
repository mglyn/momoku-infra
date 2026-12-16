from pathlib import Path
import tempfile
import unittest

import numpy as np

from datagen.scale_subsets import selections, split
from eval.scale_curve import compare, errors
from training.scripts.scale_mix9 import configs


class ScaleTest(unittest.TestCase):
    def test_nested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "ab_w1/a.npz"
            src = root/name
            src.parent.mkdir()
            x = np.arange(101)
            np.savez(src, globalTargetsNC=x, other=x.astype("f")*2)
            for arm in ("quarter", "half"):
                (root/arm/src.parent.name).mkdir(parents=True)
            record = split((src, root, 13))
            self.assertEqual(record["full"]["rows"], len(x))
            sel = selections(101, name, 13)
            self.assertTrue(set(sel["quarter"]) < set(sel["half"]))
            self.assertFalse(np.array_equal(sel["half"], selections(101, name, 14)["half"]))
            for arm, size in (("quarter", 25), ("half", 50)):
                self.assertEqual(record[arm]["rows"], size)
                with np.load(root/arm/name) as data:
                    np.testing.assert_equal(data["globalTargetsNC"], sel[arm])
                    np.testing.assert_equal(data["other"], sel[arm]*2)
            with np.load(src) as data:
                np.testing.assert_equal(data["globalTargetsNC"], x)

    def test_schedule(self):
        source = Path("original")
        a, b = [configs(data, source, Path("out"))[0] for data in (Path("quarter"), source)]
        self.assertNotEqual(a.pop("train_datas"), b.pop("train_datas"))
        self.assertEqual(a, b)
        self.assertEqual(a["iterations"]*a["batch_size"], 33554432)
        self.assertNotIn("load_from", a)
        self.assertEqual(a["val_datas"], [str(source/k) for k in ("vdata_mcts", "vdata_ab")])

    def test_pair(self):
        rows = [dict(id=f"op_stc_{i}", oracle_wdl_stm=[1., 0., 0.],
                     oracle_mcts_policy=[["0,0", 1.]], bucket="open") for i in range(2)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i, arm in enumerate(("quarter", "half", "full")):
                file = root/arm/"curve"/"external-32768.npz"
                file.parent.mkdir(parents=True)
                np.savez(file, ids=[r["id"] for r in rows], wdl=[[i/2, 0., 1-i/2]]*2,
                         policy=np.eye(225)[[0, 0]])
            d = compare(rows, root, "external", 32768)["half_to_full"]
            self.assertEqual(d["mse"]["delta"], -.25)
            self.assertEqual(d["top1"]["delta"], 0.)
            with self.assertRaisesRegex(ValueError, "ID mismatch"):
                errors(rows[::-1], file)
