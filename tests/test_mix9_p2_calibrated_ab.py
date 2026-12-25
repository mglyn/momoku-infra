"""Unit & E2E tests for P2 calibrated Momoku AB dataset builder."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_ROOT = REPO_ROOT / "training" / "trainer"
for _p in (str(REPO_ROOT), str(TRAINER_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datagen.build_calibrated_ab_dataset import (  # noqa: E402
    build_calibrated_ab_dataset,
    extract_ab_positions,
    fit_sigmoid_temperature,
    load_holdout_d4_keys,
    quantize_policy_probs_i16,
    reconstruct_wld_preserving_draw,
)
from dataset.gpu_katago_tensor import _load_one_shard  # noqa: E402
from tests.test_mix9_vq_dictionary_l2sp import _build_synthetic_quantized_dict_model  # noqa: E402
from trainer.supervised import SupervisedTrainer  # noqa: E402
from utils.file_utils import save_torch_ckpt  # noqa: E402


def _make_valid_game(
    seed: int,
    *,
    n_moves: int = 16,
    op: int = 4,
    winner: str = "B",
    version: int = 2,
    extra_illegal: bool = False,
) -> dict:
    """Generate a legal, non-five-in-a-row 15x15 move sequence with v2 metadata."""
    rng = np.random.default_rng(seed)
    # Place stones on a sparse checkerboard grid (even coords only) so 5-in-a-row is impossible
    cells = [(x, y) for y in range(0, 15, 2) for x in range(0, 15, 2)]
    perm = rng.permutation(len(cells))
    chosen = [cells[int(i)] for i in perm[:n_moves]]
    if extra_illegal:
        chosen[-1] = chosen[0]  # duplicate move
    mv = [f"{x},{y}" for x, y in chosen]
    n_sc = n_moves - op
    sc = [int(rng.integers(-600, 601)) for _ in range(n_sc)]
    dp = [14] * n_sc
    bd = [""] * n_sc
    pt = [0] * n_sc
    if n_sc >= 3:
        bd[1] = "L"  # non-exact bound -> must be skipped
        pt[2] = 1  # perturbed -> must be skipped
    return {
        "v": version,
        "op": op,
        "w": winner,
        "end": "draw_cap" if winner == "D" else "five",
        "mv": mv,
        "sc": sc,
        "dp": dp,
        "bd": bd,
        "pt": pt,
    }


class TestP2CalibratedAbDataset(unittest.TestCase):
    def test_fit_sigmoid_temperature_exact_recovery(self):
        rng = np.random.default_rng(42)
        sc = rng.normal(0.0, 350.0, size=20000)
        t_true = 285.0
        q_true = 1.0 / (1.0 + np.exp(-sc / t_true))
        t_fit, bce = fit_sigmoid_temperature(sc, q_true)
        self.assertLess(abs(t_fit - t_true), 0.5, f"Expected T~{t_true}, got {t_fit}")
        self.assertGreater(bce, 0.0)

    def test_reconstruct_wld_invariants_and_identity(self):
        wld_off = np.array(
            [
                [0.25, 0.25, 0.50],  # balanced drawish (q=0.50, D=0.50)
                [0.70, 0.10, 0.20],  # winning (q=0.80, D=0.20)
                [0.10, 0.70, 0.20],  # losing (q=0.20, D=0.20)
                [0.30, 0.30, 0.40],  # mate case
            ],
            dtype=np.float32,
        )
        q_off = wld_off[:, 0] + 0.5 * wld_off[:, 2]
        is_mate = np.array([False, False, False, False])

        # Exact identity when q_target == q_off
        wld_id = reconstruct_wld_preserving_draw(q_off, wld_off, is_mate)
        self.assertTrue(np.allclose(wld_id, wld_off, atol=1e-6))

        # Strong shift & proven mate
        q_tgt = np.array([0.92, 0.50, 0.08, 0.998], dtype=np.float64)
        mate_flags = np.array([False, False, False, True])
        wld_new = reconstruct_wld_preserving_draw(q_tgt, wld_off, mate_flags)
        self.assertTrue(np.all(wld_new >= 0.0))
        self.assertTrue(np.allclose(wld_new.sum(axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(wld_new[:, 0] + 0.5 * wld_new[:, 2], q_tgt, atol=1e-4))
        self.assertEqual(float(wld_new[3, 2]), 0.0)  # mate has zero draw
        self.assertLess(float(wld_new[0, 2]), float(wld_off[0, 2]))  # sharper q reduces D

    def test_quantize_policy_probs_exact_sum(self):
        rng = np.random.default_rng(7)
        raw = rng.exponential(1.0, size=(10, 225))
        raw[:, 0] = 0.0
        q = quantize_policy_probs_i16(raw)
        self.assertEqual(q.shape, (10, 2, 226))
        self.assertEqual(q.dtype, np.int16)
        self.assertTrue(np.all(q[:, 0, :225].sum(axis=1) == 30000))
        self.assertTrue(np.all(q[:, 0, 225] == 0))

    def test_extract_filters_v1_illegal_bounds_holdout_and_caps_per_game(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ab_dir = td_p / "ab"
            ab_dir.mkdir()
            g_good = _make_valid_game(1, n_moves=20, op=4, winner="B")
            g_v1 = _make_valid_game(2, n_moves=14, op=4, version=1)
            g_ill = _make_valid_game(3, n_moves=14, op=4, extra_illegal=True)

            # Put ply-6 position of g_good into holdout JSONL -> must be excluded by D4 key!
            holdout_jsonl = td_p / "holdout.jsonl"
            holdout_jsonl.write_text(json.dumps({"moves": g_good["mv"][:6]}) + "\n", encoding="utf-8")
            holdout_keys = load_holdout_d4_keys(exclude_jsonl=[str(holdout_jsonl)])

            with gzip.open(ab_dir / "w00_s0000.jsonl.gz", "wt", encoding="utf-8") as gz:
                for g in (g_good, g_v1, g_ill):
                    gz.write(json.dumps(g) + "\n")

            arrays, stats = extract_ab_positions(
                [ab_dir],
                min_ply=6,
                max_ply=110,
                min_depth=8,
                max_rows_per_game=5,
                decided_keep_prob=1.0,
                holdout_keys=holdout_keys,
                seed=123,
            )
            self.assertEqual(stats["games_valid"], 1)
            self.assertEqual(stats["games_rejected_schema"], 1)
            self.assertEqual(stats["games_rejected_illegal"], 1)
            self.assertGreaterEqual(stats["rows_dropped_holdout"], 1)
            self.assertLessEqual(arrays["own"].shape[0], 5)

    def test_end_to_end_build_load_and_l2sp_train(self):
        model = _build_synthetic_quantized_dict_model(seed=55)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            off_pt = td_p / "official_dict.pt"
            save_torch_ckpt(str(off_pt), model.state_dict())

            ab_dir = td_p / "ab"
            ab_dir.mkdir()
            with gzip.open(ab_dir / "w00_s0000.jsonl.gz", "wt", encoding="utf-8") as gz:
                for gi in range(12):
                    g = _make_valid_game(
                        100 + gi,
                        n_moves=18,
                        op=4,
                        winner=("B", "W", "D")[gi % 3],
                    )
                    gz.write(json.dumps(g) + "\n")

            out_dir = td_p / "calibrated_ds"
            report = build_calibrated_ab_dataset(
                ab_dirs=[ab_dir],
                official_weight=off_pt,
                output_dir=out_dir,
                min_ply=6,
                max_ply=110,
                min_depth=8,
                max_rows_per_game=8,
                decided_keep_prob=1.0,
                cp_scale="auto-off",
                val_frac=0.20,
                rows_per_shard=64,
                batch_size=32,
                seed=777,
                use_cpu=True,
            )
            self.assertTrue((out_dir / "calibration_report.json").is_file())
            self.assertGreater(report["split"]["train_total_rows"], 0)
            self.assertGreater(report["split"]["val_ab_rows"], 0)

            # Verify every output shard decodes cleanly via real _load_one_shard for both td=0 and td=4
            tr_shard = out_dir / "tdata" / report["split"]["train_shards"][0]
            b0, stm0, v0, p0, _ = _load_one_shard(
                str(tr_shard),
                boardsizes=frozenset([(15, 15)]),
                value_td_level=0,
                expected_hw=225,
                expected_packed_bytes=29,
            )
            _, _, v4, _, _ = _load_one_shard(
                str(tr_shard),
                boardsizes=frozenset([(15, 15)]),
                value_td_level=4,
                expected_hw=225,
                expected_packed_bytes=29,
            )
            self.assertTrue(np.array_equal(v0, v4))
            self.assertTrue(np.allclose(v0.sum(axis=1), 1.0, atol=1e-5))
            self.assertTrue(np.all(p0.sum(axis=1) == 30000))

            # Verify SupervisedTrainer trains 2 L2-SP value_only steps directly on the built dataset
            rundir = td_p / "p2_smoke_run"
            tr = SupervisedTrainer(
                rundir=str(rundir),
                iterations=2,
                batch_size=4,
                use_cpu=True,
                performance_level=0,
                dataset_type="gpu_katago_tensor",
                train_datas=[str(out_dir / "tdata")],
                val_datas=[str(out_dir / "vdata")],
                dataset_args={"rules": ["freestyle"], "rule": "freestyle", "boardsizes": 15, "apply_symmetry": False, "value_td_level": 4},
                num_worker=0,
                model_type="mix9svq_dictionary",
                model_args={"freeze_mode": "value_only"},
                load_from=str(off_pt),
                optim_type="adamw",
                learning_rate=1e-3,
                weight_decay=0.0,
                l2sp_lambda=5.0,
                lr_scheduler_type="step",
                log_interval=1,
                show_interval=10,
                save_interval=2,
                temp_save_interval=2,
                val_interval=2,
                ema_decay=0.9,
            )
            tr.run()
            self.assertEqual(tr.state.iteration, 2)


if __name__ == "__main__":
    unittest.main()
