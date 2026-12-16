import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from eval.terminal_audit import score
from training.models.mix9.terminal import compare_runs, decode_target


class TestTdPair(unittest.TestCase):
    def test_target_path(self):
        raw = np.zeros((2, 19), dtype=np.float32)
        raw[:, 18] = 1
        raw[0, 0] = 1
        for k in ("ab_w1", "ab_w2", "vdata_ab", "vdata_mcts"):
            self.assertIs(decode_target(f"/data/{k}/x.npz", raw, 4), raw)
        with patch.dict(os.environ, {"MOMOKU_TD_FRACTION": "0.25"}):
            for k in ("mcts_inc", "mcts_v5"):
                result = decode_target(f"/data/{k}/x.npz", raw, 4)
                np.testing.assert_equal(result[:, 16:19], [[.25, 0., .75], [0., 0., 1.]])
            with self.assertRaises(ValueError):
                decode_target("/data/unrecognized/x.npz", raw, 4)
            with self.assertRaises(ValueError):
                decode_target("/data/mcts_v5/x.npz", raw, 0)

    def test_reanalysis_order(self):
        rows = [{"id": i, "moves": ["7,7"], "bucket": "train_ab",
                 "oracle_wdl_stm": [1., 0., 0.]} for i in range(2)]
        targets = np.zeros((2, 19), dtype=np.float32)
        targets[:, 0] = 1
        targets[:, 18] = 1
        info = score(targets, rows, rows)["train_ab"]
        self.assertAlmostEqual(info["0.25"]["mse"], .375**2)
        self.assertAlmostEqual(info["1"]["mse"], 0.)
        with self.assertRaises(ValueError):
            score(targets, rows, rows[::-1])

    def test_trace_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            pair = Path(d)
            for a in ("control", "td25"):
                (pair/a).mkdir()
            row = dict(rows=1024, board_input="board", policy_target="policy", value_target="value")
            def save(arm, count=4096, **kwargs):
                item = json.dumps(dict(row, **kwargs))+"\n"
                (pair/arm/"batches.jsonl").write_text(item*count)
            save("control")
            save("td25", value_target="adjusted")
            self.assertEqual(compare_runs(pair)["value_target"], 4096)
            for opts in (dict(board_input="other"), dict(policy_target="other"), dict(count=4095)):
                save("td25", value_target="adjusted", **opts)
                with self.assertRaises(ValueError):
                    compare_runs(pair)
            save("td25")
            with self.assertRaises(ValueError):
                compare_runs(pair)
