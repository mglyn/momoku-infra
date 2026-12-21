"""Unit tests for eval/model_checkup.py (Track 1 anatomy/Oracle X-Ray & Track 2 white-box arena)."""
from __future__ import annotations

import hashlib
import json
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import lz4.frame
import numpy as np

from eval import model_checkup as mc


def _make_synthetic_weight(
    path: Path,
    *,
    magic: int = mc.MIX9SVQ_MAGIC,
    body_bytes: int = mc.EXPECTED_BODY_BYTES,
    m1_unique: int = 1000,
    m2_unique: int = 500,
    pol_bias: float = -1.25,
    pol_weight_val: float = 1.5e-7,
    val_l3_bias: tuple[int, int, int, int] = (16384, -8192, 4096, 0),
) -> Path:
    desc = b"model=mix9svq_basicns_64f32p64v_test\n"
    header = struct.pack("<5I", magic, 0x84E17EF6, 1, 16384, len(desc))
    body = bytearray(body_bytes)
    if body_bytes == mc.EXPECTED_BODY_BYTES:
        idx = np.zeros((2, mc.SHAPE_NUM), dtype="<u2")
        idx[0, :m1_unique] = np.arange(m1_unique, dtype="<u2")
        idx[1, :m2_unique] = np.arange(m2_unique, dtype="<u2")
        map_off = mc.PACKED_CODEBOOK_BYTES
        raw_idx = idx.tobytes()
        body[map_off : map_off + len(raw_idx)] = raw_idx

        pol_off = body_bytes - mc.POLICY_OUT_TRAILING_BYTES
        struct.pack_into("<16ff", body, pol_off, *([pol_weight_val] * 16), pol_bias)
        struct.pack_into("<4i", body, pol_off - 16, *val_l3_bias)

    compressed = lz4.frame.compress(header + desc + bytes(body))
    path.write_bytes(compressed)
    return path


def _make_oracle_file(path: Path) -> Path:
    rows = [
        {
            "id": "p0",
            "moves": ["7,7", "7,8", "8,8"],
            "oracle_wdl_stm": [0.70, 0.20, 0.10],
            "oracle_mcts_policy": [["8,7", 0.90], ["6,7", 0.10]],
            "oracle_raw_policy": [["8,7", 0.85], ["6,7", 0.15]],
        },
        {
            "id": "p1",
            "moves": ["7,7"] * 15,
            "oracle_wdl_stm": [0.40, 0.30, 0.30],
            "oracle_mcts_policy": [["5,5", 0.50], ["5,6", 0.30], ["6,5", 0.20]],
            "oracle_raw_policy": [["5,6", 0.60], ["5,5", 0.40]],
        },
        {
            "id": "p2",
            "moves": ["7,7"] * 35,
            "oracle_wdl_stm": [0.10, 0.20, 0.70],
            "oracle_mcts_policy": [["3,3", 0.85], ["3,4", 0.15]],
            "oracle_raw_policy": [["3,3", 0.80], ["3,4", 0.20]],
        },
        {
            "id": "p3",
            "moves": ["7,7"] * 50,
            "oracle_wdl_stm": [0.55, 0.30, 0.15],
            "oracle_mcts_policy": [["9,9", 0.45], ["9,8", 0.35], ["8,9", 0.20]],
            "oracle_raw_policy": [["9,9", 0.50], ["9,8", 0.50]],
        },
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class TestModelCheckup(unittest.TestCase):
    def test_rankdata_and_spearman_tie_handling(self) -> None:
        r = mc._rankdata_average(np.array([10.0, 20.0, 20.0, 30.0]))
        np.testing.assert_allclose(r, [0.0, 1.5, 1.5, 3.0])
        # Constant tie arrays yield 0.0, strictly monotonic arrays yield 1.0
        self.assertAlmostEqual(mc._safe_spearman(np.array([1.0, 2.0, 2.0, 4.0]), np.array([2.0, 5.0, 5.0, 9.0])), 1.0)
        self.assertEqual(mc._safe_spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])), 0.0)

    def test_inspect_weight_file_valid_and_malformed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            wp = _make_synthetic_weight(tdp / "ok.bin.lz4", m1_unique=62000, m2_unique=58000, pol_bias=-2.125)
            info = mc.inspect_weight_file(wp)
            self.assertEqual(info["mapping1_unused"], mc.CODEBOOK_ENTRIES - 62000)
            self.assertEqual(info["mapping2_unused"], mc.CODEBOOK_ENTRIES - 58000)
            self.assertEqual(info["unused_vq_total"], (mc.CODEBOOK_ENTRIES - 62000) + (mc.CODEBOOK_ENTRIES - 58000))
            self.assertAlmostEqual(info["policy_output_bias"], -2.125, places=4)
            self.assertEqual(info["value_l3_bias_wld"], [1.0, -0.5, 0.25])

            bad_magic = _make_synthetic_weight(tdp / "bad_magic.bin.lz4", magic=0x12345678)
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(bad_magic)

            bad_size = _make_synthetic_weight(tdp / "bad_size.bin.lz4", body_bytes=1024)
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(bad_size)

    def test_oracle_xray_metrics_and_nnue_fallback_detection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            oracle = _make_oracle_file(tdp / "oracle.jsonl")
            eng = tdp / "fake_engine"
            eng.write_text("dummy", encoding="utf-8")
            wp = _make_synthetic_weight(tdp / "cand.bin.lz4")

            fake_stdout = "\n".join(
                [
                    "readyok",
                    "info eval cp 200 wdl 650 250 100 nnue 1",
                    "info policy nnue 1 8,7:700 6,7:200 1,1:100",
                    "info eval cp 30 wdl 400 350 250 nnue 1",
                    "info policy nnue 1 5,6:500 5,5:350 6,5:150",
                    "info eval cp -220 wdl 100 200 700 nnue 1",
                    "info policy nnue 1 3,3:800 3,4:200",
                    "info eval cp 110 wdl 550 300 150 nnue 1",
                    "info policy nnue 1 1,1:400 2,2:300 3,3:150 4,4:100 9,9:50",
                ]
            )
            fake_proc = subprocess.CompletedProcess(args=[str(eng)], returncode=0, stdout=fake_stdout, stderr="")
            with mock.patch("eval.model_checkup.subprocess.run", return_value=fake_proc):
                res, top1_mvs = mc.run_oracle_xray(eng, wp, oracle, return_top1_moves=True)

            self.assertEqual(res["num_positions"], 4)
            self.assertEqual(res["nnue_active_frac"], 1.0)
            self.assertEqual(top1_mvs, ["8,7", "5,6", "3,3", "1,1"])
            # Top1 hits: p0 (8,7) and p2 (3,3) -> 2/4 = 0.50
            self.assertAlmostEqual(res["policy"]["top1_acc"], 0.5)
            # Top3 hits: p0, p1 (5,5 rank 2), p2 -> 3/4 = 0.75
            self.assertAlmostEqual(res["policy"]["top3_acc"], 0.75)
            # Top5 hits: all 4 (9,9 is rank 5) -> 1.0
            self.assertAlmostEqual(res["policy"]["top5_acc"], 1.0)
            # Only moves: p0 (0.90) & p2 (0.85), both hit top1 -> 1.0
            self.assertEqual(res["policy"]["only_move_count"], 2)
            self.assertAlmostEqual(res["policy"]["only_move_top1_acc"], 1.0)
            self.assertAlmostEqual(res["policy"]["only_move_miss_gt3_frac"], 0.0)
            # Median |cp| of [200, 30, 220, 110] -> median([30, 110, 200, 220]) = 155.0
            self.assertAlmostEqual(res["value"]["cp_median_abs"], 155.0)
            self.assertEqual(res["ply_bands"]["0-12"]["count"], 1)
            self.assertEqual(res["ply_bands"]["46+"]["count"], 1)

            # Verify nnue=0 fallback is caught by contract
            fallback_stdout = fake_stdout.replace("nnue 1", "nnue 0", 1)
            fake_proc2 = subprocess.CompletedProcess(args=[str(eng)], returncode=0, stdout=fallback_stdout, stderr="")
            with mock.patch("eval.model_checkup.subprocess.run", return_value=fake_proc2):
                res2 = mc.run_oracle_xray(eng, wp, oracle)
            self.assertLess(res2["nnue_active_frac"], 1.0)

    def test_calibration_and_contract_check(self) -> None:
        ref = {
            "label": "OFFICIAL",
            "weight": {"name": "off.bin.lz4", "sha256": "a" * 64, "unused_vq_total": 5000, "policy_output_bias": 3.74},
            "oracle": {
                "nnue_active_frac": 1.0,
                "value": {"spearman_v": 0.686, "cp_median_abs": 107.0},
                "policy": {
                    "top1_acc": 0.52,
                    "top3_acc": 0.77,
                    "only_move_top1_acc": 0.66,
                    "only_move_miss_gt3_frac": 0.11,
                    "mean_entropy": 1.76,
                    "miss_gt5_frac": 0.14,
                },
                "raw_logits": {"near_mean": 2.68},
            },
        }
        cand = {
            "label": "E2_nodraw",
            "weight": {"name": "e2.bin.lz4", "sha256": "b" * 64, "unused_vq_total": 10500, "policy_output_bias": -2.17},
            "oracle": {
                "nnue_active_frac": 1.0,
                "value": {"spearman_v": 0.679, "cp_median_abs": 167.5},
                "policy": {
                    "top1_acc": 0.51,
                    "top3_acc": 0.75,
                    "only_move_top1_acc": 0.65,
                    "only_move_miss_gt3_frac": 0.13,
                    "mean_entropy": 1.96,
                    "miss_gt5_frac": 0.15,
                },
                "raw_logits": {"near_mean": 4.23},
            },
        }
        cal = mc.compute_calibration_vs_reference(
            cand, ref, cand_top1_moves=["7,7", "8,8"], ref_top1_moves=["7,7", "6,6"]
        )
        self.assertEqual(cal["recommended_nnue_value_scale"], 64)
        self.assertAlmostEqual(cal["raw_logit_near_mean_shift"], 1.55, places=3)
        self.assertEqual(cal["recommended_policy_lmr_bias"], 525)
        self.assertAlmostEqual(cal["policy_top1_agree_with_ref"], 0.5)
        self.assertEqual(len(cal["warnings"]), 2)

        contract_path = Path(__file__).resolve().parents[1] / "eval" / "contracts" / "mix9_model_checkup.yaml"
        chk = mc.evaluate_contract(cand, contract_path)
        self.assertTrue(chk["pass"])
        self.assertEqual(chk["errors"], 0)
        self.assertEqual(chk["warns"], 1)  # cp_median_abs=167.5 > 140 warn

        # Force error violation
        cand["oracle"]["nnue_active_frac"] = 0.5
        chk_fail = mc.evaluate_contract(cand, contract_path)
        self.assertFalse(chk_fail["pass"])
        self.assertGreaterEqual(chk_fail["errors"], 1)

    def test_whitebox_arena_command_and_parse(self) -> None:
        cmd = mc.build_whitebox_match_command(
            momoku_repo=Path("/opt/momoku"),
            engine_path=Path("/opt/momoku/bin/momok"),
            base_weight=Path("/w/off.bin.lz4"),
            cand_weight=Path("/w/cand.bin.lz4"),
            openings_path=Path("/opt/momoku/bench/openings/stc_tune_256.json"),
            output_dir=Path("/tmp/arena"),
            nodes=50000,
            pairs=100,
            workers=12,
        )
        self.assertIn("--mode", cmd)
        self.assertIn("nodes", cmd)
        self.assertIn("50000", cmd)
        for k, v in mc.WHITEBOX_UCI_OPTIONS:
            self.assertIn(f"{k}={v}", cmd)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            gline = json.dumps(
                {
                    "game_cand_black": {
                        "end": "win_adjudicated_mate",
                        "opening_plies": 4,
                        "search": [{"depth": 12}, {"depth": 14}, {"depth": 13}, {"depth": 15}],
                    },
                    "game_cand_white": {
                        "end": "draw_adjudicated_score",
                        "opening_plies": 5,
                        "search": [{"depth": 16}, {"depth": 14}],
                    },
                }
            )
            (tdp / "games.jsonl").write_text(gline + "\n", encoding="utf-8")
            (tdp / "report.json").write_text(
                json.dumps(
                    {
                        "mode": "nodes",
                        "nodes": 50000,
                        "completed_pairs": 100,
                        "games_sha256": "deadbeef",
                        "openings_sha256": "cafebabe",
                        "run_errors": [],
                        "wdl": {"wins": 90, "draws": 20, "losses": 90},
                        "pentanomial": [15, 5, 60, 5, 15],
                        "sprt": {"elo": 0.0, "elo_err95": 32.5},
                    }
                ),
                encoding="utf-8",
            )
            (tdp / "audit.json").write_text(json.dumps({"status": "PASS", "games_sha256": "deadbeef"}), encoding="utf-8")
            parsed = mc.parse_arena_directory(tdp)
            self.assertTrue(parsed["audit_pass"])
            self.assertEqual(parsed["nodes"], 50000)
            self.assertEqual(parsed["games"], 200)
            self.assertAlmostEqual(parsed["score"], 0.5)
            # cand depths: game_cand_black idx 0 (12), idx 2 (13); game_cand_white opening_plies=5 (odd -> idx 0 is W=cand -> 16)
            self.assertAlmostEqual(parsed["avg_cand_depth"], (12 + 13 + 16) / 3.0, places=2)
            self.assertAlmostEqual(parsed["avg_base_depth"], (14 + 15 + 14) / 3.0, places=2)

            # Corrupt audit hash must fail closed
            (tdp / "audit.json").write_text(json.dumps({"status": "PASS", "games_sha256": "mismatch"}), encoding="utf-8")
            with self.assertRaises(RuntimeError):
                mc.parse_arena_directory(tdp)

    def test_html_report_escaping(self) -> None:
        prof = {
            "label": "<script>alert(1)</script>",
            "weight": {"name": "x.bin.lz4", "sha256": "1" * 64, "unused_vq_total": 100, "policy_output_bias": 0.0},
            "oracle": {
                "value": {"spearman_v": 0.68, "cp_median_abs": 110.0},
                "policy": {
                    "top1_acc": 0.51,
                    "top3_acc": 0.75,
                    "mrr": 0.65,
                    "only_move_top1_acc": 0.65,
                    "only_move_miss_gt3_frac": 0.12,
                    "mcts_cross_entropy": 1.70,
                    "mean_entropy": 1.85,
                },
                "ply_bands": {},
            },
            "whitebox_arena": {
                "nodes": 50000,
                "games": 200,
                "wins": 90,
                "draws": 20,
                "losses": 90,
                "score": 0.5,
                "elo": 0.0,
                "elo_ci95": 30.0,
                "avg_cand_depth": 14.2,
                "avg_base_depth": 14.5,
                "pentanomial": [15, 5, 60, 5, 15],
                "audit_pass": True,
            },
        }
        html_out = mc.render_html_report([prof], title="Test </script> Title")
        self.assertNotIn("<script>alert(1)</script>", html_out)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html_out)
        self.assertNotIn("Test </script> Title", html_out)


if __name__ == "__main__":
    unittest.main()
