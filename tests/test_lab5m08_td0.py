#!/usr/bin/env python3
"""Single-variable parity check for experiments/lab5m_08_td015 vs lab5m_00_base."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen import build_dataset as bd  # noqa: E402
from scripts import run_experiment as runner  # noqa: E402


class TestLab5m08Td015Spec(unittest.TestCase):
    def test_lab5m_08_td015_matches_lab5m_00_base_except_td0_weights(self):
        base_dir = ROOT / "experiments" / "lab5m_00_base"
        cand_dir = ROOT / "experiments" / "lab5m_08_td015"
        spec = runner.load_experiment_spec(cand_dir / "experiment.yaml")
        self.assertEqual(spec["experiment_id"], "lab5m_08_td015")

        base_ds = bd.load_yaml_strict((base_dir / "dataset.yaml").read_text(encoding="utf-8"))
        cand_ds = bd.load_yaml_strict((cand_dir / "dataset.yaml").read_text(encoding="utf-8"))
        self.assertEqual(cand_ds["mcts_td0_weight"], 0.15)
        self.assertEqual(cand_ds["ab_td0_weight"], 0.15)
        self.assertEqual(cand_ds["output_dir"], "${DATASETS_ROOT}/ds_lab5m_08_td015")
        self.assertEqual(cand_ds["shard_prefix"], "lab5m_08_td015")

        ignore = {"mcts_td0_weight", "ab_td0_weight", "output_dir", "shard_prefix"}
        self.assertEqual(
            {k: v for k, v in cand_ds.items() if k not in ignore},
            {k: v for k, v in base_ds.items() if k not in ignore},
        )

        for stage_file in ("stage1.yaml", "stage2.yaml"):
            s_base = bd.load_yaml_strict((base_dir / stage_file).read_text(encoding="utf-8"))
            s_cand = bd.load_yaml_strict((cand_dir / stage_file).read_text(encoding="utf-8"))
            self.assertEqual(s_cand["train_datas"], ["${DATASETS_ROOT}/ds_lab5m_08_td015"])
            self.assertEqual(
                {k: v for k, v in s_cand.items() if k != "train_datas"},
                {k: v for k, v in s_base.items() if k != "train_datas"},
            )


if __name__ == "__main__":
    unittest.main()
