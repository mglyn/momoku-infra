"""Unit & E2E tests for P2 calibrated Momoku AB dataset builder."""

from __future__ import annotations

import gzip
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_ROOT = REPO_ROOT / "training" / "trainer"
for _p in (str(REPO_ROOT), str(TRAINER_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datagen.build_calibrated_ab_dataset import (  # noqa: E402
    _d4_keys_58_bytes,
    _load_replay_sample,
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
    winner: str = "D",
    version: int = 2,
    extra_illegal: bool = False,
) -> dict:
    """Generate a legal, non-five-in-a-row 15x15 move sequence with v2 metadata."""
    rng = np.random.default_rng(seed)
    cells = [(x, y) for y in range(0, 15, 2) for x in range(0, 15, 2)]
    perm = rng.permutation(len(cells))
    chosen = [cells[int(i)] for i in perm[:n_moves]]
    if extra_illegal:
        chosen[-1] = chosen[0]
    mv = [f"{x},{y}" for x, y in chosen]
    n_sc = n_moves - op
    sc = [int(rng.integers(-600, 601)) for _ in range(n_sc)]
    dp = [14] * n_sc
    bd = [""] * n_sc
    pt = [0] * n_sc
    if n_sc >= 3:
        bd[1] = "L"
        pt[2] = 1
    return {
        "v": version,
        "op": op,
        "w": winner,
        "end": "draw_cap",
        "mv": mv,
        "sc": sc,
        "dp": dp,
        "bd": bd,
        "pt": pt,
    }


def _make_five_in_a_row_game(*, extra_move_after_five: bool = False) -> dict:
    """Legal game where Black makes an exact 5-in-a-row on ply 8 (9th move)."""
    mv = [
        "7,7", "7,8",
        "8,7", "8,8",
        "9,7", "9,8",
        "10,7", "10,8",
        "11,7",  # Black 5-in-a-row on ply 8
    ]
    if extra_move_after_five:
        mv.append("0,0")  # illegal continuation after five-in-a-row
    op = 4
    n_sc = len(mv) - op
    return {
        "v": 2,
        "op": op,
        "w": "B",
        "end": "five",
        "mv": mv,
        "sc": [300] * n_sc,
        "dp": [14] * n_sc,
        "bd": [""] * n_sc,
        "pt": [0] * n_sc,
    }


def _write_compact_replay_shard(path: Path, n_rows: int, seed: int) -> None:
    """Write a compact-schema OFFICIAL-relabeled KataGo shard ([N,1], [N,1,226], [N,27])."""
    planes = np.zeros((n_rows, 3, 225), dtype=np.uint8)
    planes[:, 0, :] = 1
    p_tgt = np.zeros((n_rows, 1, 226), dtype=np.int16)
    for i in range(n_rows):
        own_c = (i * 7) % 225
        opp_c = (i * 7 + 1) % 225
        pol_c = (i * 7 + 2) % 225
        planes[i, 1, own_c] = 1
        planes[i, 2, opp_c] = 1
        p_tgt[i, 0, pol_c] = 30000
    packed = np.packbits(planes, axis=2, bitorder="big")
    # 2 stones on board (1 own, 1 opp) => Black to move (-1.0 in KataGo globalInputNC[:, 5])
    g_in = np.full((n_rows, 1), -1.0, dtype=np.float32)
    g_tgt = np.zeros((n_rows, 27), dtype=np.float32)
    for td in range(5):
        g_tgt[:, td * 4 : td * 4 + 3] = np.array([0.4, 0.3, 0.3], dtype=np.float32)
    np.savez_compressed(
        path,
        binaryInputNCHWPacked=packed,
        globalInputNC=g_in,
        policyTargetsNCMove=p_tgt,
        globalTargetsNC=g_tgt,
    )


class TestP2CalibratedAbDataset(unittest.TestCase):
    def test_fit_sigmoid_temperature_exact_recovery_and_unclipped_convexity(self):
        rng = np.random.default_rng(42)
        sc = rng.normal(0.0, 350.0, size=20000)
        t_true = 285.0
        q_true = 1.0 / (1.0 + np.exp(-sc / t_true))
        t_fit, bce = fit_sigmoid_temperature(sc, q_true)
        self.assertLess(abs(t_fit - t_true), 0.5, f"Expected T~{t_true}, got {t_fit}")
        self.assertGreater(bce, 0.0)

        # Extreme non-mate outlier must NOT distort convexity via [-40, 40] clipping (P2-02)
        sc_ext = np.array([100.0] * 99 + [10000.0], dtype=np.float64)
        q_ext = np.array([0.8] * 99 + [0.9], dtype=np.float64)
        t_ext, bce_ext = fit_sigmoid_temperature(sc_ext, q_ext)
        self.assertGreater(t_ext, 110.0)
        self.assertLess(t_ext, 130.0)
        self.assertAlmostEqual(bce_ext, 0.6056, places=3)

    def test_reconstruct_wld_invariants_identity_and_strict_draw_cap(self):
        wld_off = np.array(
            [
                [0.25, 0.25, 0.50],
                [0.70, 0.10, 0.20],
                [0.05, 0.05, 0.90],  # high-draw > 0.85 cap (P2-03)
                [0.0001, 0.9997, 0.0002],  # extreme low-draw identity (P2-03)
            ],
            dtype=np.float32,
        )
        q_off = wld_off[:, 0].astype(np.float64) + 0.5 * wld_off[:, 2].astype(np.float64)
        is_mate = np.array([False, False, False, False])

        # Exact identity when q_target == q_off (even for extreme low-draw & >0.85 rows)
        wld_id = reconstruct_wld_preserving_draw(q_off, wld_off, is_mate)
        self.assertTrue(np.allclose(wld_id, wld_off, atol=1e-6))

        # Default high-draw cap (0.9995) preserves late-game D -> 0.99 on quiet drawn boards
        q_tgt = np.array([0.92, 0.50, 0.495, 0.998], dtype=np.float64)
        mate_flags = np.array([False, False, False, True])
        wld_new = reconstruct_wld_preserving_draw(q_tgt, wld_off, mate_flags)
        self.assertTrue(np.all(wld_new >= 0.0))
        self.assertTrue(np.allclose(wld_new.sum(axis=1), 1.0, atol=1e-5))
        self.assertTrue(np.allclose(wld_new[:, 0] + 0.5 * wld_new[:, 2], q_tgt, atol=1e-4))
        self.assertGreater(float(wld_new[2, 2]), 0.89)
        self.assertEqual(float(wld_new[3, 2]), 0.0)

        # Explicit max_draw_cap=0.85 is strictly enforced when requested
        wld_cap = reconstruct_wld_preserving_draw(q_tgt, wld_off, mate_flags, max_draw_cap=0.85)
        self.assertLessEqual(float(wld_cap[2, 2]), 0.85 + 1e-6)
        self.assertEqual(float(wld_cap[3, 2]), 0.0)

    def test_quantize_policy_probs_exact_sum_and_zero_mask(self):
        rng = np.random.default_rng(7)
        raw = rng.exponential(1.0, size=(10, 225))
        raw[:, :20] = 0.0  # occupied cells must stay strictly 0 (P3-02)
        q = quantize_policy_probs_i16(raw)
        self.assertEqual(q.shape, (10, 2, 226))
        self.assertEqual(q.dtype, np.int16)
        self.assertTrue(np.all(q[:, 0, :225].sum(axis=1) == 30000))
        self.assertTrue(np.all(q[:, 0, :20] == 0))
        self.assertTrue(np.all(q[:, 0, 225] == 0))

    def test_extract_filters_v1_illegal_five_holdout_and_caps_per_game(self):
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            ab_dir = td_p / "ab"
            ab_dir.mkdir()
            g_good = _make_valid_game(1, n_moves=20, op=4, winner="D")
            g_five = _make_five_in_a_row_game(extra_move_after_five=False)
            g_after_five = _make_five_in_a_row_game(extra_move_after_five=True)
            g_v1 = _make_valid_game(2, n_moves=14, op=4, version=1)
            g_ill = _make_valid_game(3, n_moves=14, op=4, extra_illegal=True)

            # Holdout includes ply=7 of g_good (which is exact & non-perturbed!), plus empty board & coord-pair format (P1-05, P2-01)
            holdout_jsonl = td_p / "holdout.jsonl"
            holdout_jsonl.write_text(
                "\n".join(
                    [
                        json.dumps({"moves": g_good["mv"][:7]}),
                        json.dumps({"moves": []}),
                        json.dumps({"moves": [[7, 7], [7, 8]]}),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            holdout_keys = load_holdout_d4_keys(exclude_jsonl=[str(holdout_jsonl)])
            self.assertEqual(len(holdout_keys), 3)
            self.assertTrue(all(isinstance(k, bytes) and len(k) == 58 for k in holdout_keys))

            with gzip.open(ab_dir / "w00_s0000.jsonl.gz", "wt", encoding="utf-8") as gz:
                for g in (g_good, g_five, g_after_five, g_v1, g_ill):
                    gz.write(json.dumps(g) + "\n")

            # 1) Holdout test without per-game cap: ply=7 must be deterministically excluded
            arrays_all, stats_all = extract_ab_positions(
                [ab_dir],
                min_ply=6,
                max_ply=110,
                min_depth=8,
                max_rows_per_game=0,
                decided_keep_prob=1.0,
                holdout_keys=holdout_keys,
                seed=123,
            )
            self.assertEqual(stats_all["games_valid"], 2)  # g_good + g_five
            self.assertEqual(stats_all["games_rejected_schema"], 1)  # g_v1
            self.assertEqual(stats_all["games_rejected_illegal"], 2)  # g_ill + g_after_five
            self.assertEqual(stats_all["rows_dropped_holdout"], 1)
            out_keys = set(_d4_keys_58_bytes(arrays_all["own"], arrays_all["opp"]))
            self.assertTrue(out_keys.isdisjoint(holdout_keys))

            # 2) Per-game cap test
            arrays_cap, _ = extract_ab_positions(
                [ab_dir],
                min_ply=6,
                max_ply=110,
                min_depth=8,
                max_rows_per_game=5,
                decided_keep_prob=1.0,
                holdout_keys=holdout_keys,
                seed=123,
            )
            self.assertLessEqual(arrays_cap["own"].shape[0], 5 + 3)  # <=5 from g_good, <=3 from g_five

    def test_replay_two_pass_fill_and_compact_schema_normalization(self):
        with tempfile.TemporaryDirectory() as td:
            rep_dir = Path(td) / "replay"
            rep_dir.mkdir()
            _write_compact_replay_shard(rep_dir / "s0.npz", 100, seed=1)
            _write_compact_replay_shard(rep_dir / "s1.npz", 10, seed=2)
            sample = _load_replay_sample(rep_dir, 95, holdout_keys=set(), seed=42)
            self.assertEqual(sample["binaryInputNCHWPacked"].shape, (95, 3, 29))
            self.assertEqual(sample["globalInputNC"].shape, (95, 19))
            self.assertEqual(sample["policyTargetsNCMove"].shape, (95, 2, 226))
            self.assertEqual(sample["globalTargetsNC"].shape, (95, 64))

    def test_end_to_end_build_compact_replay_overwrite_guard_disjoint_games_and_l2sp_train(self):
        model = _build_synthetic_quantized_dict_model(seed=55)
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            off_pt = td_p / "official_dict.pt"
            save_torch_ckpt(str(off_pt), model.state_dict())

            ab_dir = td_p / "ab"
            ab_dir.mkdir()
            games = [
                _make_valid_game(100 + gi, n_moves=18, op=4, winner=("B", "W", "D")[gi % 3])
                for gi in range(10)
            ]
            # Deliberately duplicate games across records to prove content-based game grouping (P1-04)
            with gzip.open(ab_dir / "w00_s0000.jsonl.gz", "wt", encoding="utf-8") as gz:
                for g in games + games:
                    gz.write(json.dumps(g) + "\n")

            rep_dir = td_p / "replay"
            rep_dir.mkdir()
            _write_compact_replay_shard(rep_dir / "compact_0000.npz", 80, seed=9)

            out_dir = td_p / "calibrated_ds"
            report = build_calibrated_ab_dataset(
                ab_dirs=[ab_dir],
                official_weight=off_pt,
                output_dir=out_dir,
                min_ply=6,
                max_ply=110,
                min_depth=8,
                max_rows_per_game=6,
                decided_keep_prob=1.0,
                cp_scale="auto-off",
                ab_policy_blend=0.20,
                val_frac=0.20,
                replay_dir=rep_dir,
                replay_ratio=0.25,
                rows_per_shard=64,
                batch_size=32,
                seed=777,
                use_cpu=True,
            )
            self.assertEqual(report["split"]["unique_games"], 10)  # 20 records -> 10 unique games!
            self.assertGreater(report["split"]["replay_rows_added"], 0)
            self.assertTrue((out_dir / "calibration_report.json").is_file())

            # Reusing output_dir without --overwrite MUST fail (P1-03)
            with self.assertRaises(FileExistsError):
                build_calibrated_ab_dataset(
                    ab_dirs=[ab_dir],
                    official_weight=off_pt,
                    output_dir=out_dir,
                    max_rows_per_game=4,
                    val_frac=0.20,
                    use_cpu=True,
                    overwrite=False,
                )

            # Verify ALL train & val shards decode cleanly and occupied cells have 0 policy prob
            for split_name, key in (("tdata", "train_shards"), ("vdata", "val_shards")):
                for sname in report["split"][key]:
                    sp = out_dir / split_name / sname
                    b0, stm0, v0, p0, _ = _load_one_shard(
                        str(sp),
                        boardsizes=frozenset([(15, 15)]),
                        value_td_level=0,
                        expected_hw=225,
                        expected_packed_bytes=29,
                    )
                    _, _, v4, _, _ = _load_one_shard(
                        str(sp),
                        boardsizes=frozenset([(15, 15)]),
                        value_td_level=4,
                        expected_hw=225,
                        expected_packed_bytes=29,
                    )
                    self.assertTrue(np.array_equal(v0, v4))
                    self.assertTrue(np.allclose(v0.sum(axis=1), 1.0, atol=1e-5))
                    self.assertTrue(np.all(p0.sum(axis=1) == 30000))
                    # Explicitly verify zero policy mass on occupied cells & valid STM parity (P3-04)
                    own_u8 = np.unpackbits(b0[:, 0, :], axis=1, count=225, bitorder="big")
                    opp_u8 = np.unpackbits(b0[:, 1, :], axis=1, count=225, bitorder="big")
                    occ = (own_u8 != 0) | (opp_u8 != 0)
                    self.assertTrue(np.all(p0[occ] == 0))
                    n_stones = own_u8.sum(axis=1) + opp_u8.sum(axis=1)
                    expected_stm = np.where((n_stones % 2) == 0, -1.0, 1.0)
                    self.assertTrue(np.allclose(stm0.reshape(-1), expected_stm))

            # Verify SupervisedTrainer trains 2 L2-SP value_only steps directly on built shards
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
