#!/usr/bin/env python3
"""Unit tests for diagnostic offline NNUE Value relabeling, Momoku UCI WDL->WLD cross-check,
run_experiment value_relabel guards, and lab5m_09_offval100 spec parity."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen import build_dataset as bd  # noqa: E402
from datagen import nnue_value_relabel as vr  # noqa: E402
from scripts import run_experiment as runner  # noqa: E402


def _pack_board(own_cells: list[int], opp_cells: list[int]) -> np.ndarray:
    planes = np.zeros((3, bd.HW), dtype=np.uint8)
    planes[0, :] = 1
    if own_cells:
        planes[1, own_cells] = 1
    if opp_cells:
        planes[2, opp_cells] = 1
    return np.packbits(planes, axis=1, bitorder="big")


def _make_audited_source_dataset(ds_dir: Path, prefix: str = "src") -> dict:
    ds_dir.mkdir(parents=True, exist_ok=True)
    # 2 legal Freestyle boards: ply 2 (even: 1 own, 1 opp) and ply 3 (odd: 1 own, 2 opp)
    b0 = _pack_board([7 * 15 + 7], [7 * 15 + 8])
    b1 = _pack_board([7 * 15 + 8], [7 * 15 + 7, 8 * 15 + 7])
    bn = np.stack([b0, b1], axis=0)
    gi = np.array([[0], [1]], dtype=np.int8)
    gt = np.zeros((2, 27), dtype=np.float32)
    old_wld = np.array([[0.50, 0.30, 0.20], [0.20, 0.60, 0.20]], dtype=np.float32)
    for slot in vr.TD_VALUE_SLOTS:
        gt[:, slot : slot + 3] = old_wld
    gt[:, 25:27] = 1.0
    pt = np.zeros((2, 1, bd.HW + 1), dtype=np.int16)
    pt[0, 0, 8 * 15 + 7] = 20000
    pt[0, 0, 6 * 15 + 7] = 10000
    pt[1, 0, 8 * 15 + 8] = 30000

    shard_name = f"{prefix}_0000.npz"
    shard_path = ds_dir / shard_name
    np.savez(
        shard_path,
        binaryInputNCHWPacked=bn,
        globalInputNC=gi,
        globalTargetsNC=gt,
        policyTargetsNCMove=pt,
    )
    shard_sha = bd.sha256_file(shard_path)
    build_id = "20261225T000000Z_deadbeef"
    audit = {
        "schema_version": 1,
        "build_id": build_id,
        "pass": True,
        "violations": [],
        "total_rows": 2,
        "num_shards": 1,
        "shard_sha256s": {shard_name: shard_sha},
        "mean_wld": [0.35, 0.45, 0.20],
        "invariants": {"non_standard_parity_rows": 0},
    }
    manifest = {
        "schema_version": 1,
        "build_id": build_id,
        "config": {
            "output_dir": str(ds_dir),
            "shard_prefix": prefix,
            "total_rows": 2,
            "mcts_rows": 1,
            "ab_rows": 1,
            "mcts_parity_policy": "drop_invalid",
        },
        "audit_pass": True,
        "total_written": 2,
        "num_shards": 1,
        "mean_wld": [0.35, 0.45, 0.20],
    }
    (ds_dir / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class _FakeMomokuUci:
    """Mock Momoku UCI `eval` subprocess returning WDL=(win, draw, loss) in permille."""

    def __init__(self, wdl_by_ply: dict[int, tuple[int, int, int]]):
        self.wdl_by_ply = wdl_by_ply
        self._out: list[str] = []
        self._ply = 0

        class _Stdin:
            def __init__(self, parent):
                self.parent = parent

            def write(self, data: str):
                for ln in data.splitlines():
                    ln = ln.strip()
                    if ln == "isready":
                        self.parent._out.append("readyok\n")
                    elif ln.startswith("position startpos moves "):
                        self.parent._ply = len(ln.split("moves ", 1)[1].split())
                    elif ln == "eval":
                        w, d, l = self.parent.wdl_by_ply[self.parent._ply]
                        self.parent._out.append(f"info eval cp 0 wdl {w} {d} {l} nnue 1\n")

            def flush(self):
                pass

        self.stdin = _Stdin(self)

    @property
    def stdout(self):
        while self._out:
            yield self._out.pop(0)

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0

    def kill(self):
        pass


class TestNnueValueRelabel(unittest.TestCase):
    def test_relabel_preserves_boards_policy_bit_exact_and_blends_all_td_slots(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "ds_src"
            dst_dir = root / "ds_dst"
            w_path = root / "official.bin.lz4"
            w_path.write_bytes(b"fake-official-weight")
            _make_audited_source_dataset(src_dir)

            # Batch evaluator returns KataGo [W, L, D]
            nnue_wld = np.array([[0.80, 0.10, 0.10], [0.10, 0.20, 0.70]], dtype=np.float32)

            # Momoku UCI prints [W, D, L] in permille -> ply 2: (800, 100, 100), ply 3: (100, 700, 200)
            fake_uci = _FakeMomokuUci({2: (800, 100, 100), 3: (100, 700, 200)})
            with mock.patch.object(vr.subprocess, "Popen", return_value=fake_uci):
                mf = vr.relabel_dataset_values(
                    src_dataset=src_dir,
                    dst_dataset=dst_dir,
                    weight_path=w_path,
                    beta=0.5,
                    shard_prefix="rel",
                    evaluator=lambda x: nnue_wld,
                    engine_path=root / "fake_momoku",
                    crosscheck_samples=10,
                    overwrite=True,
                )

            self.assertTrue(mf["audit_pass"])
            self.assertTrue(mf["value_relabel"]["diagnostic_only"])
            self.assertEqual(mf["value_relabel"]["beta"], 0.5)
            self.assertEqual(mf["value_relabel"]["crosscheck"]["even_ply_checked"], 1)
            self.assertEqual(mf["value_relabel"]["crosscheck"]["odd_ply_checked"], 1)
            self.assertLessEqual(mf["value_relabel"]["crosscheck"]["max_abs_diff"], 1e-6)

            with np.load(src_dir / "src_0000.npz") as zs, np.load(dst_dir / "rel_0000.npz") as zd:
                np.testing.assert_array_equal(zd["binaryInputNCHWPacked"], zs["binaryInputNCHWPacked"])
                np.testing.assert_array_equal(zd["globalInputNC"], zs["globalInputNC"])
                np.testing.assert_array_equal(zd["policyTargetsNCMove"], zs["policyTargetsNCMove"])
                exp_wld = 0.5 * zs["globalTargetsNC"][:, 0:3] + 0.5 * nnue_wld
                for slot in vr.TD_VALUE_SLOTS:
                    np.testing.assert_allclose(zd["globalTargetsNC"][:, slot : slot + 3], exp_wld, atol=1e-6)

            # Swapped WDL/WLD in cross-check MUST fail closed!
            bad_uci = _FakeMomokuUci({2: (800, 100, 100), 3: (100, 200, 700)})  # D/L swapped at ply 3!
            with mock.patch.object(vr.subprocess, "Popen", return_value=bad_uci):
                with self.assertRaisesRegex(RuntimeError, "cross-check FAILED"):
                    vr.relabel_dataset_values(
                        src_dataset=src_dir,
                        dst_dataset=root / "ds_bad",
                        weight_path=w_path,
                        beta=1.0,
                        shard_prefix="bad",
                        evaluator=lambda x: nnue_wld,
                        engine_path=root / "fake_momoku",
                        crosscheck_samples=10,
                        overwrite=True,
                    )

    def test_fail_closed_guards_and_runner_reuse_isolation(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "ds_src"
            dst_dir = root / "ds_dst"
            w_path = root / "official.bin.lz4"
            w_path.write_bytes(b"fake-official-weight")
            _make_audited_source_dataset(src_dir)
            nnue_wld = np.array([[0.70, 0.20, 0.10], [0.30, 0.40, 0.30]], dtype=np.float32)

            # Overlap blocked
            with self.assertRaisesRegex(ValueError, "overlaps"):
                vr.relabel_dataset_values(
                    src_dataset=src_dir,
                    dst_dataset=src_dir,
                    weight_path=w_path,
                    beta=1.0,
                    shard_prefix="rel",
                    evaluator=lambda x: nnue_wld,
                    overwrite=True,
                )

            # Bad beta blocked
            for bad_b in (0.0, -0.1, 1.1, float("nan"), True):
                with self.assertRaises(ValueError):
                    vr.relabel_dataset_values(
                        src_dataset=src_dir,
                        dst_dataset=dst_dir,
                        weight_path=w_path,
                        beta=bad_b,
                        shard_prefix="rel",
                        evaluator=lambda x: nnue_wld,
                        overwrite=True,
                    )

            # Produce a valid relabeled dataset and verify runner reuse isolation
            vr.relabel_dataset_values(
                src_dataset=src_dir,
                dst_dataset=dst_dir,
                weight_path=w_path,
                beta=1.0,
                shard_prefix="rel",
                evaluator=lambda x: nnue_wld,
                engine_path=None,
                crosscheck_samples=0,
                overwrite=True,
            )

            # Non-relabel experiment MUST refuse reusing a diagnostic value_relabel dataset!
            with self.assertRaisesRegex(RuntimeError, "cannot be reused by a non-relabel experiment"):
                runner._verify_reusable_dataset(dst_dir, expected_cfg=None, verify_hashes=True, expected_value_relabel=None)

            # Matching value_relabel passes; beta or weight mismatch fails!
            runner._verify_reusable_dataset(
                dst_dir,
                expected_cfg=None,
                verify_hashes=True,
                expected_value_relabel={"diagnostic_only": True, "beta": 1.0, "weight": str(w_path)},
            )
            with self.assertRaisesRegex(RuntimeError, "value_relabel.beta"):
                runner._verify_reusable_dataset(
                    dst_dir,
                    expected_cfg=None,
                    verify_hashes=False,
                    expected_value_relabel={"diagnostic_only": True, "beta": 0.5, "weight": str(w_path)},
                )

    def test_lab5m_09_offval100_spec_parity(self):
        base_dir = ROOT / "experiments" / "lab5m_00_base"
        cand_dir = ROOT / "experiments" / "lab5m_09_offval100"
        spec = runner.load_experiment_spec(cand_dir / "experiment.yaml")
        self.assertEqual(spec["experiment_id"], "lab5m_09_offval100")
        self.assertEqual(spec["dataset_mode"], "value_relabel")
        self.assertTrue(spec["value_relabel"]["diagnostic_only"])
        self.assertEqual(spec["value_relabel"]["beta"], 1.0)
        self.assertEqual(spec["value_relabel"]["source_dataset"], "${DATASETS_ROOT}/ds_lab5m_00_base")

        base_ds = bd.load_yaml_strict((base_dir / "dataset.yaml").read_text(encoding="utf-8"))
        cand_ds = bd.load_yaml_strict((cand_dir / "dataset.yaml").read_text(encoding="utf-8"))
        ignore = {"output_dir", "shard_prefix"}
        self.assertEqual(
            {k: v for k, v in cand_ds.items() if k not in ignore},
            {k: v for k, v in base_ds.items() if k not in ignore},
        )
        for stage_file in ("stage1.yaml", "stage2.yaml"):
            s_base = bd.load_yaml_strict((base_dir / stage_file).read_text(encoding="utf-8"))
            s_cand = bd.load_yaml_strict((cand_dir / stage_file).read_text(encoding="utf-8"))
            self.assertEqual(s_cand["train_datas"], ["${DATASETS_ROOT}/ds_lab5m_09_offval100"])
            self.assertEqual(
                {k: v for k, v in s_cand.items() if k != "train_datas"},
                {k: v for k, v in s_base.items() if k != "train_datas"},
            )


if __name__ == "__main__":
    unittest.main()
