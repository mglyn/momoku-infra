import unittest
from pathlib import Path

from eval.oracle_audit import audit, require_valid
from training.scripts.b1024 import config


class TestOracleAudit(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="p1", bucket="mid", oracle_wdl_stm=[0.4, 0.2, 0.4],
                        draw_diag={"source": "moveInfos_weighted_drawrate"})

    def test_valid_mixed_draw(self):
        other = dict(self.row, id="p2", oracle_wdl_stm=[1, 0, 0])
        result = require_valid([self.row, other])
        self.assertEqual(result["buckets"]["mid"]["nonzero_draw"], 1)

    def test_zero_draw_and_missing_source(self):
        self.row["oracle_wdl_stm"] = [1, 0, 0]
        self.row.pop("draw_diag")
        self.assertEqual(len(audit([self.row])["errors"]), 2)
        with self.assertRaises(ValueError):
            require_valid([self.row])

    def test_invalid_wdl_or_duplicate(self):
        for wdl in ([0.4, 0.2], [1.1, 0, -0.1], [0.4, 0.3, 0.4], [float("nan"), 0, 0]):
            with self.assertRaises(ValueError):
                audit([dict(self.row, oracle_wdl_stm=wdl)])
        with self.assertRaises(ValueError):
            audit([self.row, self.row])


class TestB1024(unittest.TestCase):
    def test_screen(self):
        for stage, steps in ((1, 4096), (2, 1024)):
            cfg = config(Path("v7"), Path("screen"), stage, False, screen=True)
            self.assertEqual(cfg["iterations"], steps)
            self.assertEqual(cfg["save_interval"], steps)
            self.assertEqual(cfg["val_interval"], steps)

    def test_mapping_ablation(self):
        for stage in (1, 2):
            args = (Path("v7"), Path("run"), stage, False)
            candidate = config(*args, reversal_pool=True)
            self.assertTrue(candidate["model_args"].pop("reversal_pool"))
            self.assertEqual(candidate, config(*args))

    def test_exposure_and_ema(self):
        for stage, steps in enumerate((48000, 14000), 1):
            cfg = config(Path("v7"), Path("run"), stage, False)
            self.assertEqual(cfg["iterations"] * cfg["batch_size"], steps * 4096)
            self.assertAlmostEqual(cfg["ema_decay"] ** 4, 0.999)
            self.assertNotIn("load_from", cfg)
            self.assertFalse(set(cfg["train_datas"]) & set(cfg["val_datas"]))
        self.assertAlmostEqual(cfg["model_args"]["ema_decay"] ** 4, 0.995)

    def test_pilot_has_final_checkpoint(self):
        for stage in (1, 2):
            cfg = config(Path("v7"), Path("pilot"), stage, True)
            self.assertEqual(cfg["iterations"], cfg["save_interval"])
