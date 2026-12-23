"""Unit tests for eval/model_checkup.py (Track 1 anatomy/Oracle X-Ray & Track 2 white-box arena)."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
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
    arch_hash: int = mc.MIX9SVQ_ARCH_HASH,
    rule_mask: int = mc.FREESTYLE_RULE_BIT,
    boardsize_mask: int = mc.BOARDSIZE_15_BIT,
    body_bytes: int = mc.EXPECTED_BODY_BYTES,
    m1_unique: int = 1000,
    m2_unique: int = 500,
    pol_bias: float = -1.25,
    pol_weight_val: float = 1.5e-7,
    val_l3_bias: tuple[int, int, int, int] = (16384, -8192, 4096, 0),
) -> Path:
    desc = b"model=mix9svq_basicns_64f32p64v_test\n"
    header = struct.pack("<5I", magic, arch_hash, rule_mask, boardsize_mask, len(desc))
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


def _legal_non_winning_moves(count: int) -> list[str]:
    """Generate distinct, legal 15x15 coordinates that never form 5-in-a-row."""
    # Stepping across rows in 2x2 spaced stride guarantees no 5 stones align for either color.
    coords: list[str] = []
    for y in range(0, 15, 2):
        for x in range(0, 15, 2):
            coords.append(f"{x},{y}")
            if len(coords) >= count:
                return coords
    raise AssertionError(f"Requested too many spaced moves: {count}")


def _make_oracle_file(path: Path, *, with_is_only_flag: bool = True) -> Path:
    rows = [
        {
            "id": "p0",
            "moves": _legal_non_winning_moves(3),
            "oracle_wdl_stm": [0.70, 0.20, 0.10],
            "oracle_mcts_policy": [["1,1", 0.90], ["3,1", 0.10]],
            "oracle_raw_policy": [["1,1", 0.85], ["3,1", 0.15]],
        },
        {
            "id": "p1",
            "moves": _legal_non_winning_moves(15),
            "oracle_wdl_stm": [0.40, 0.30, 0.30],
            "oracle_mcts_policy": [["1,3", 0.50], ["3,3", 0.30], ["5,3", 0.20]],
            "oracle_raw_policy": [["3,3", 0.60], ["1,3", 0.40]],
        },
        {
            "id": "p2",
            "moves": _legal_non_winning_moves(35),
            "oracle_wdl_stm": [0.10, 0.20, 0.70],
            "oracle_mcts_policy": [["1,5", 0.78], ["3,5", 0.22]],
            "oracle_raw_policy": [["1,5", 0.80], ["3,5", 0.20]],
        },
        {
            "id": "p3",
            "moves": _legal_non_winning_moves(50),
            "oracle_wdl_stm": [0.55, 0.30, 0.15],
            "oracle_mcts_policy": [["1,7", 0.45], ["3,7", 0.35], ["5,7", 0.20]],
            "oracle_raw_policy": [["1,7", 0.50], ["3,7", 0.50]],
        },
    ]
    if with_is_only_flag:
        # p2 has top1=0.78 < 0.80 yet is_only_move=True to verify explicit flag precedence
        for r, flag in zip(rows, (True, False, True, False)):
            r["is_only_move"] = flag
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class TestModelCheckup(unittest.TestCase):
    def test_rankdata_and_integer_pm_spearman_tie_handling(self) -> None:
        r = mc._rankdata_average(np.array([10.0, 20.0, 20.0, 30.0]))
        np.testing.assert_allclose(r, [0.0, 1.5, 1.5, 3.0])
        # Exact integer per-mille ties: 500-400 == 400-300 == 100 (float subtraction breaks this!)
        v_pm = np.array([500 - 400, 400 - 300, 700 - 100], dtype=np.int32)
        t_val = np.array([0.1, 0.2, 0.8], dtype=np.float64)
        self.assertAlmostEqual(mc._safe_spearman(v_pm, t_val), 0.8660254, places=5)
        self.assertEqual(mc._safe_spearman(np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0])), 0.0)

    def test_inspect_weight_file_valid_and_header_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            wp = _make_synthetic_weight(tdp / "ok.bin.lz4", m1_unique=62000, m2_unique=58000, pol_bias=-2.125)
            info = mc.inspect_weight_file(wp)
            self.assertEqual(info["arch_hash"], f"0x{mc.MIX9SVQ_ARCH_HASH:08x}")
            self.assertEqual(info["rule_mask"], mc.FREESTYLE_RULE_BIT)
            self.assertEqual(info["boardsize_mask"], mc.BOARDSIZE_15_BIT)
            self.assertEqual(info["mapping1_unused"], mc.CODEBOOK_ENTRIES - 62000)
            self.assertEqual(info["mapping2_unused"], mc.CODEBOOK_ENTRIES - 58000)
            self.assertEqual(info["unused_vq_total"], (mc.CODEBOOK_ENTRIES - 62000) + (mc.CODEBOOK_ENTRIES - 58000))
            self.assertAlmostEqual(info["policy_output_bias"], -2.125, places=4)
            self.assertEqual(info["value_l3_bias_wld"], [1.0, -0.5, 0.25])

            bad_magic = _make_synthetic_weight(tdp / "bad_magic.bin.lz4", magic=0x12345678)
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(bad_magic)

            bad_arch = _make_synthetic_weight(tdp / "bad_arch.bin.lz4", arch_hash=0x11111111)
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(bad_arch)

            renju_only = _make_synthetic_weight(tdp / "renju.bin.lz4", rule_mask=4)
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(renju_only)

            wrong_board = _make_synthetic_weight(tdp / "b19.bin.lz4", boardsize_mask=(1 << 18))
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(wrong_board)

            bad_size = _make_synthetic_weight(tdp / "bad_size.bin.lz4", body_bytes=1024)
            with self.assertRaises(ValueError):
                mc.inspect_weight_file(bad_size)

    def test_oracle_xray_metrics_fail_closed_and_only_move_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            oracle = _make_oracle_file(tdp / "oracle.jsonl", with_is_only_flag=True)
            eng = tdp / "fake_engine"
            eng.write_text("dummy", encoding="utf-8")
            wp = _make_synthetic_weight(tdp / "cand.bin.lz4")

            fake_stdout = "\n".join(
                [
                    "readyok",
                    "info eval cp 200 wdl 650 250 100 nnue 1",
                    "info policy nnue 1 1,1:700 3,1:200 7,7:100",
                    "info eval cp 30 wdl 400 350 250 nnue 1",
                    "info policy nnue 1 3,3:500 1,3:350 5,3:150",
                    "info eval cp -220 wdl 100 200 700 nnue 1",
                    "info policy nnue 1 1,5:800 3,5:200",
                    "info eval cp 110 wdl 550 300 150 nnue 1",
                    "info policy nnue 1 7,7:400 7,9:300 9,7:150 9,9:100 1,7:50",
                ]
            )
            fake_proc = subprocess.CompletedProcess(args=[str(eng)], returncode=0, stdout=fake_stdout, stderr="")
            with mock.patch("eval.model_checkup.subprocess.run", return_value=fake_proc):
                res, top1_mvs = mc.run_oracle_xray(eng, wp, oracle, return_top1_moves=True)

            self.assertEqual(res["num_positions"], 4)
            self.assertEqual(res["nnue_active_frac"], 1.0)
            self.assertEqual(top1_mvs, ["1,1", "3,3", "1,5", "7,7"])
            self.assertAlmostEqual(res["policy"]["top1_acc"], 0.5)
            self.assertAlmostEqual(res["policy"]["top3_acc"], 0.75)
            self.assertAlmostEqual(res["policy"]["top5_acc"], 1.0)
            # Explicit is_only_move flag includes p2 even though p2 top1=0.78 < 0.80
            self.assertEqual(res["policy"]["only_move_source"], "oracle_is_only_move")
            self.assertEqual(res["policy"]["only_move_count"], 2)
            self.assertAlmostEqual(res["policy"]["only_move_top1_acc"], 1.0)
            self.assertAlmostEqual(res["policy"]["only_move_miss_gt3_frac"], 0.0)
            self.assertAlmostEqual(res["value"]["cp_median_abs"], 155.0)
            self.assertEqual(res["ply_bands"]["0-12"]["count"], 1)
            self.assertEqual(res["ply_bands"]["46+"]["count"], 1)
            self.assertEqual(set(res["diagnostic_slices"].keys()), {k for k, _ in mc.DIAGNOSTIC_SLICE_ORDER})
            # p1 has 15 moves and |v|=0.10 -> counted in bal_lt020 and mid13_30_bal
            self.assertEqual(res["diagnostic_slices"]["bal_lt020"]["count"], 1)
            self.assertEqual(res["diagnostic_slices"]["mid13_30_bal"]["count"], 1)
            self.assertEqual(res["diagnostic_slices"]["decisive_ge085"]["count"], 0)
            # _legal_non_winning_moves starts at (0,0), which has chebyshev distance 7 from (7,7)
            self.assertEqual(res["diagnostic_slices"]["cheb_ge5"]["count"], 4)
            self.assertEqual(res["diagnostic_slices"]["cheb_le4"]["count"], 0)

            # Fail-closed on eval nnue=0 fallback
            eval_fb = fake_stdout.replace("info eval cp 200 wdl 650 250 100 nnue 1", "info eval cp 200 wdl 650 250 100 nnue 0", 1)
            with mock.patch(
                "eval.model_checkup.subprocess.run",
                return_value=subprocess.CompletedProcess(args=[str(eng)], returncode=0, stdout=eval_fb, stderr=""),
            ):
                with self.assertRaisesRegex(RuntimeError, "NNUE fallback detected in `eval`"):
                    mc.run_oracle_xray(eng, wp, oracle)

            # Fail-closed on policy nnue=0 fallback
            pol_fb = fake_stdout.replace("info policy nnue 1 1,1:700", "info policy nnue 0 1,1:700", 1)
            with mock.patch(
                "eval.model_checkup.subprocess.run",
                return_value=subprocess.CompletedProcess(args=[str(eng)], returncode=0, stdout=pol_fb, stderr=""),
            ):
                with self.assertRaisesRegex(RuntimeError, "NNUE fallback detected in `policy`"):
                    mc.run_oracle_xray(eng, wp, oracle)

            # Fail-closed on UCI duplicate/illegal move protocol errors
            dup_err = "readyok\ninfo string duplicate move 7,7\n" + fake_stdout
            with mock.patch(
                "eval.model_checkup.subprocess.run",
                return_value=subprocess.CompletedProcess(args=[str(eng)], returncode=0, stdout=dup_err, stderr=""),
            ):
                with self.assertRaisesRegex(RuntimeError, "UCI protocol error"):
                    mc.run_oracle_xray(eng, wp, oracle)

    def test_duplicate_compare_slug_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "Duplicate output slug"):
            mc._validate_unique_compare_slugs(
                ("OFFICIAL", Path("off.bin.lz4")),
                [("model.bin", Path("run_e1/model.bin.lz4")), ("model.bin", Path("run_e2/model.bin.lz4"))],
            )
        with self.assertRaisesRegex(ValueError, "Duplicate output slug"):
            mc._validate_unique_compare_slugs(
                ("OFFICIAL", Path("off.bin.lz4")),
                [("E1_gold", Path("run_e1/model.bin.lz4")), ("e1_gold", Path("run_e2/model.bin.lz4"))],
            )
        ok = mc._validate_unique_compare_slugs(
            ("OFFICIAL", Path("off.bin.lz4")),
            [("E1_gold", Path("run_e1/model.bin.lz4")), ("E2_nodraw", Path("run_e2/model.bin.lz4"))],
        )
        self.assertEqual([x[2] for x in ok], ["OFFICIAL", "E1_gold", "E2_nodraw"])

    def test_calibration_and_contract_check(self) -> None:
        ref = {
            "label": "OFFICIAL",
            "weight": {"name": "off.bin.lz4", "sha256": "a" * 64, "unused_vq_total": 25620, "policy_output_bias": 3.74},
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
        chk_ref = mc.evaluate_contract(ref, contract_path)
        self.assertTrue(chk_ref["pass"])
        self.assertEqual(chk_ref["errors"], 0)
        self.assertEqual(chk_ref["warns"], 0)

        chk = mc.evaluate_contract(cand, contract_path)
        self.assertTrue(chk["pass"])
        self.assertEqual(chk["errors"], 0)
        self.assertEqual(chk["warns"], 1)  # cp_median_abs=167.5 > 140 warn

        cand["oracle"]["nnue_active_frac"] = 0.5
        chk_fail = mc.evaluate_contract(cand, contract_path)
        self.assertFalse(chk_fail["pass"])
        self.assertGreaterEqual(chk_fail["errors"], 1)

    def test_whitebox_arena_command_resolution_and_v3_parse(self) -> None:
        cmd = mc.build_whitebox_match_command(
            momoku_repo=Path("rel_momoku"),
            engine_path=Path("rel_eng"),
            base_weight=Path("rel_off.bin.lz4"),
            cand_weight=Path("rel_cand.bin.lz4"),
            openings_path=Path("rel_open.json"),
            output_dir=Path("rel_out"),
            nodes=50000,
            pairs=2,
            workers=12,
        )
        self.assertIn("--mode", cmd)
        self.assertIn("nodes", cmd)
        self.assertIn("50000", cmd)
        # All paths resolved to absolute so cwd=momoku_repo cannot misdirect relative paths
        out_idx = cmd.index("--output") + 1
        self.assertTrue(Path(cmd[out_idx]).is_absolute())
        base_idx = cmd.index("--base") + 1
        self.assertTrue(Path(cmd[base_idx]).is_absolute())
        for k, v in mc.WHITEBOX_UCI_OPTIONS:
            self.assertIn(f"{k}={v}", cmd)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            p1 = {
                "pair_idx": 0,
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
            p2 = {
                "pair_idx": 1,
                "game_cand_black": {"end": "win_adjudicated_mate", "opening_plies": 4, "search": [{"depth": 11}, {"depth": 13}]},
                "game_cand_white": {"end": "win_adjudicated_mate", "opening_plies": 4, "search": [{"depth": 12}, {"depth": 14}]},
            }
            games_path = tdp / "games.jsonl"
            games_path.write_text(json.dumps(p1) + "\n" + json.dumps(p2) + "\n", encoding="utf-8")
            real_sha = hashlib.sha256(games_path.read_bytes()).hexdigest()

            # Match real momoku_tune.py parse_kv_options() string serialization for CLI --base-opt/--cand-opt
            opts = {"Threads": 1, "Hash": 32, "NNUEFile": "/w/off.bin.lz4"}
            opts.update({k: str(v) for k, v in mc.WHITEBOX_UCI_OPTIONS})
            c_opts = dict(opts, NNUEFile="/w/cand.bin.lz4")

            # Real momoku-sprt-match-v3 schema (stats nested inside report["sprt"])
            rep = {
                "schema": "momoku-sprt-match-v3",
                "mode": "nodes",
                "nodes": 50000,
                "games_sha256": real_sha,
                "openings_sha256": "cafebabe",
                "base_options": opts,
                "cand_options": c_opts,
                "run_errors": [],
                "sprt": {
                    "pairs": 2,
                    "games": 4,
                    "wins": 2,
                    "draws": 1,
                    "losses": 1,
                    "pentanomial": [0, 0, 1, 1, 0],
                    "score": 0.625,
                    "elo": 88.74,
                    "elo_err95": 120.5,
                },
            }
            (tdp / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            (tdp / "audit.json").write_text(json.dumps({"status": "PASS", "games_sha256": real_sha}), encoding="utf-8")

            parsed = mc.parse_arena_directory(tdp)
            self.assertTrue(parsed["audit_pass"])
            self.assertEqual(parsed["nodes"], 50000)
            self.assertEqual(parsed["pairs"], 2)
            self.assertEqual(parsed["games"], 4)
            self.assertEqual((parsed["wins"], parsed["draws"], parsed["losses"]), (2, 1, 1))
            self.assertAlmostEqual(parsed["score"], 0.625)
            self.assertAlmostEqual(parsed["elo"], 88.74)
            self.assertEqual(parsed["pentanomial"], [0, 0, 1, 1, 0])
            self.assertEqual(parsed["games_sha256"], real_sha)

            # White-box option mismatch (both wrong string and invalid non-int) must fail closed
            bad_opts_rep = json.loads(json.dumps(rep))
            bad_opts_rep["cand_options"]["PolicyLmrMax"] = "500"
            (tdp / "report.json").write_text(json.dumps(bad_opts_rep), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "white-box option mismatch"):
                mc.parse_arena_directory(tdp)

            bad_opts_rep["cand_options"]["PolicyLmrMax"] = "invalid"
            (tdp / "report.json").write_text(json.dumps(bad_opts_rep), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "white-box option mismatch"):
                mc.parse_arena_directory(tdp)

            # Symlink arena directory must be rejected before rmtree
            with mock.patch("pathlib.Path.is_symlink", return_value=True):
                with self.assertRaisesRegex(ValueError, "Refusing to overwrite symlink"):
                    mc.run_whitebox_arena(
                        momoku_repo=tdp,
                        engine_path=tdp / "eng",
                        base_weight=tdp / "b.bin.lz4",
                        cand_weight=tdp / "c.bin.lz4",
                        openings_path=tdp / "o.json",
                        output_dir=tdp / "link_arena",
                        workers=1,
                        overwrite=True,
                    )

            # Missing games.jsonl must fail closed even when JSON hashes match
            (tdp / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            games_path.unlink()
            with self.assertRaisesRegex(RuntimeError, "games.jsonl missing"):
                mc.parse_arena_directory(tdp)

    def test_html_report_escaping_and_na_contract_status(self) -> None:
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
            "contract_check": None,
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
        # Missing contract_check must render muted N/A, never green PASS
        self.assertIn('<td class="muted">N/A</td>', html_out)

    def test_calibrate_policy_affine_roundtrip_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = _make_synthetic_weight(
                tdp / "src.bin.lz4",
                pol_bias=-2.0,
                pol_weight_val=0.25,
            )
            dst = tdp / "cal.bin.lz4"
            res = mc.calibrate_policy_affine(
                src,
                dst,
                from_gap15=4.48,
                target_gap15=3.65,
                from_near_mean=4.12,
                target_near_mean=2.68,
            )
            exp_scale = 3.65 / 4.48
            exp_bias_shift = 2.68 - exp_scale * 4.12
            self.assertAlmostEqual(res["scale"], exp_scale, places=5)
            self.assertAlmostEqual(res["bias_shift"], exp_bias_shift, places=5)
            self.assertEqual(res["policy_region_bytes"], 68)
            self.assertTrue(res["non_policy_bytes_identical"])
            self.assertNotEqual(res["input_sha256"], res["output_sha256"])

            # Verify every single non-policy byte is bit-identical and the 17 policy floats match
            raw_in = lz4.frame.decompress(src.read_bytes())
            raw_out = lz4.frame.decompress(dst.read_bytes())
            self.assertEqual(len(raw_in), len(raw_out))
            pol_off = len(raw_in) - mc.POLICY_OUT_TRAILING_BYTES
            self.assertEqual(raw_in[:pol_off], raw_out[:pol_off])
            self.assertEqual(raw_in[pol_off + 68 :], raw_out[pol_off + 68 :])
            expected_changed = sum(
                1 for a, b in zip(raw_in[pol_off : pol_off + 68], raw_out[pol_off : pol_off + 68]) if a != b
            )
            self.assertEqual(res["bytes_modified"], expected_changed)
            self.assertGreater(res["bytes_modified"], 0)
            self.assertLessEqual(res["bytes_modified"], 68)

            # Verify actual changed byte counts for identity (0B) and bias-only (<=4B, 0 weight bytes)
            id_res = mc.calibrate_policy_affine(src, tdp / "id.bin.lz4", scale=1.0, bias_shift=0.0)
            self.assertEqual(id_res["policy_region_bytes"], 68)
            self.assertEqual(id_res["bytes_modified"], 0)
            bias_res = mc.calibrate_policy_affine(src, tdp / "bias_only.bin.lz4", scale=1.0, bias_shift=0.37)
            self.assertEqual(bias_res["policy_region_bytes"], 68)
            self.assertEqual(bias_res["bytes_modified"], 4)
            out_vals = struct.unpack_from("<17f", raw_out, pol_off)
            for w in out_vals[:16]:
                self.assertAlmostEqual(w, 0.25 * exp_scale, places=5)
            self.assertAlmostEqual(out_vals[16], -2.0 * exp_scale + exp_bias_shift, places=5)

            # Existing output requires overwrite=True
            with self.assertRaises(FileExistsError):
                mc.calibrate_policy_affine(src, dst, scale=1.0, bias_shift=0.0, overwrite=False)

            # CLI subcommand roundtrip with --overwrite and --json-out
            meta_json = tdp / "cal_meta.json"
            rc = mc.main(
                [
                    "calibrate",
                    "--input",
                    str(src),
                    "--output",
                    str(dst),
                    "--scale",
                    "0.8",
                    "--bias-shift",
                    "-0.5",
                    "--overwrite",
                    "--json-out",
                    str(meta_json),
                ]
            )
            self.assertEqual(rc, 0)
            loaded = json.loads(meta_json.read_text(encoding="utf-8"))
            self.assertAlmostEqual(loaded["after"]["policy_output_bias"], -2.0 * 0.8 - 0.5, places=5)

            # Invalid parameter combinations & overflow guards
            with self.assertRaises(ValueError):
                mc.calibrate_policy_affine(src, tdp / "x1.bin.lz4", scale=0.0)
            with self.assertRaises(ValueError):
                mc.calibrate_policy_affine(src, tdp / "x2.bin.lz4", scale=1.0, from_gap15=4.0, target_gap15=3.5)
            with self.assertRaises(ValueError):
                mc.calibrate_policy_affine(src, tdp / "x3.bin.lz4", from_near_mean=4.0)
            with self.assertRaises(ValueError):
                mc.calibrate_policy_affine(src, tdp / "x4.bin.lz4", scale=1e39)
            # --json-out colliding with --input or --output must fail BEFORE writing anything
            src_bytes_before = src.read_bytes()
            fresh_out = tdp / "never_created.bin.lz4"
            with self.assertRaisesRegex(ValueError, "collides with input/output weight path"):
                mc.main(
                    [
                        "calibrate",
                        "--input",
                        str(src),
                        "--output",
                        str(fresh_out),
                        "--scale",
                        "0.8",
                        "--json-out",
                        str(src),
                    ]
                )
            self.assertEqual(src.read_bytes(), src_bytes_before)
            self.assertFalse(fresh_out.exists())

            with self.assertRaisesRegex(ValueError, "collides with input/output weight path"):
                mc.main(
                    [
                        "calibrate",
                        "--input",
                        str(src),
                        "--output",
                        str(fresh_out),
                        "--scale",
                        "0.8",
                        "--json-out",
                        str(fresh_out),
                    ]
                )
            self.assertFalse(fresh_out.exists())

            with mock.patch("pathlib.Path.is_symlink", return_value=True):
                with self.assertRaisesRegex(ValueError, "Refusing to overwrite symlink"):
                    mc.calibrate_policy_affine(src, tdp / "sym.bin.lz4", scale=1.0, overwrite=True)
            with mock.patch("os.path.isjunction", return_value=True, create=True):
                with self.assertRaisesRegex(ValueError, "Refusing to overwrite symlink/junction"):
                    mc.calibrate_policy_affine(src, tdp / "junc.bin.lz4", scale=1.0, overwrite=True)

    def test_calibration_tail_and_gap_diagnostics_and_clock_arena(self) -> None:
        ref = {
            "label": "OFFICIAL",
            "weight": {"name": "off.bin.lz4", "sha256": "a" * 64, "unused_vq_total": 25620, "policy_output_bias": 3.74},
            "oracle": {
                "value": {"spearman_v": 0.686, "cp_median_abs": 107.0, "cp_p90_abs": 692.0},
                "policy": {"top1_acc": 0.52, "top3_acc": 0.77},
                "raw_logits": {"near_mean": 2.68, "gap1_5": 3.65},
            },
        }
        cand = {
            "label": "P9_28M",
            "weight": {"name": "p9.bin.lz4", "sha256": "b" * 64, "unused_vq_total": 5600, "policy_output_bias": -1.53},
            "oracle": {
                "value": {"spearman_v": 0.681, "cp_median_abs": 127.0, "cp_p90_abs": 1003.0},
                "policy": {"top1_acc": 0.51, "top3_acc": 0.76},
                "raw_logits": {"near_mean": 4.12, "gap1_5": 4.48},
            },
        }
        cal = mc.compute_calibration_vs_reference(cand, ref)
        self.assertAlmostEqual(cal["cp_p90_ratio"], 1003.0 / 692.0, places=3)
        self.assertAlmostEqual(cal["raw_logit_gap1_5_ratio"], 4.48 / 3.65, places=3)
        self.assertAlmostEqual(cal["recommended_policy_affine"]["scale"], 3.65 / 4.48, places=5)
        self.assertAlmostEqual(
            cal["recommended_policy_affine"]["bias_shift"], 2.68 - (3.65 / 4.48) * 4.12, places=5
        )
        self.assertEqual(len(cal["warnings"]), 4)

        # Clock mode command construction (white-box vs default search)
        cmd_wb = mc.build_whitebox_match_command(
            momoku_repo=Path("rel_momoku"),
            engine_path=Path("rel_eng"),
            base_weight=Path("rel_off.bin.lz4"),
            cand_weight=Path("rel_cand.bin.lz4"),
            openings_path=Path("rel_open.json"),
            output_dir=Path("rel_out"),
            mode="clock",
            tc="20+0.2",
            whitebox=True,
            pairs=10,
            workers=4,
        )
        self.assertIn("--mode", cmd_wb)
        self.assertIn("clock", cmd_wb)
        self.assertIn("--tc", cmd_wb)
        self.assertIn("20+0.2", cmd_wb)
        self.assertNotIn("--nodes", cmd_wb)
        self.assertIn("PolicyLmrMax=0", cmd_wb)

        cmd_def = mc.build_whitebox_match_command(
            momoku_repo=Path("rel_momoku"),
            engine_path=Path("rel_eng"),
            base_weight=Path("rel_off.bin.lz4"),
            cand_weight=Path("rel_cand.bin.lz4"),
            openings_path=Path("rel_open.json"),
            output_dir=Path("rel_out"),
            mode="clock",
            tc="20+0.2",
            whitebox=False,
            pairs=10,
            workers=4,
        )
        self.assertNotIn("PolicyLmrMax=0", cmd_def)

        with self.assertRaises(ValueError):
            mc._validate_tc("bad_tc")
        with self.assertRaises(ValueError):
            mc._validate_tc("0+0.2")

        # Parse default-search clock arena with require_whitebox_options=False + HTML Track 1C/2 render
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Invalid clock tc must fail BEFORE deleting an existing arena directory (--overwrite)
            existing_arena = tdp / "keep_me"
            existing_arena.mkdir()
            sentinel = existing_arena / "sentinel.txt"
            sentinel.write_text("intact", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid --arena-tc"):
                mc.run_whitebox_arena(
                    momoku_repo=tdp,
                    engine_path=tdp / "eng",
                    base_weight=tdp / "b.bin.lz4",
                    cand_weight=tdp / "c.bin.lz4",
                    openings_path=tdp / "o.json",
                    output_dir=existing_arena,
                    mode="clock",
                    tc="invalid_tc",
                    workers=1,
                    overwrite=True,
                )
            self.assertTrue(sentinel.is_file())

            p1 = {
                "pair_idx": 0,
                "game_cand_black": {
                    "end": "win_adjudicated_mate",
                    "opening_plies": 4,
                    "search": [{"depth": 20}, {"depth": 18}],
                },
                "game_cand_white": {
                    "end": "draw_adjudicated_score",
                    "opening_plies": 4,
                    "search": [{"depth": 19}, {"depth": 19}],
                },
            }
            gp = tdp / "games.jsonl"
            gp.write_text(json.dumps(p1) + "\n", encoding="utf-8")
            sha = hashlib.sha256(gp.read_bytes()).hexdigest()
            rep = {
                "schema": "momoku-sprt-match-v3",
                "mode": "clock",
                "tc": "20+0.2",
                "nodes": 40000,  # Real momoku v3 clock reports retain the preset nodes value
                "games_sha256": sha,
                "openings_sha256": "deadbeef",
                "base_options": {"Threads": 1, "Hash": 32},
                "cand_options": {"Threads": 1, "Hash": 32},
                "run_errors": [],
                "sprt": {
                    "pairs": 1,
                    "games": 2,
                    "wins": 1,
                    "draws": 1,
                    "losses": 0,
                    "pentanomial": [0, 0, 0, 1, 0],
                    "score": 0.75,
                    "elo": 190.85,
                    "elo_err95": 300.0,
                },
            }
            (tdp / "report.json").write_text(json.dumps(rep), encoding="utf-8")
            (tdp / "audit.json").write_text(json.dumps({"status": "PASS", "games_sha256": sha}), encoding="utf-8")
            parsed = mc.parse_arena_directory(tdp, require_whitebox_options=False)
            self.assertEqual(parsed["mode"], "clock")
            self.assertEqual(parsed["tc"], "20+0.2")
            self.assertFalse(parsed["whitebox"])

            prof = {
                "label": "P9_28M",
                "weight": {"name": "p9.bin.lz4", "sha256": "2" * 64, "unused_vq_total": 5600, "policy_output_bias": -1.53},
                "oracle": {
                    "value": {"spearman_v": 0.681, "cp_median_abs": 127.0},
                    "policy": {"top1_acc": 0.51, "top3_acc": 0.76, "mrr": 0.66, "only_move_top1_acc": 0.64, "only_move_miss_gt3_frac": 0.12, "mcts_cross_entropy": 1.69, "mean_entropy": 1.75},
                    "ply_bands": {},
                    "diagnostic_slices": {
                        "open_5_12": {"count": 10, "policy": {"top3_acc": 0.82}, "value": {"spearman_v": 0.51}},
                        "mid13_30_vct": {"count": 0},
                    },
                },
                "contract_check": None,
                "whitebox_arena": parsed,
            }
            html_out = mc.render_html_report([prof])
            self.assertIn("Track 1C: 3-Gap Diagnostic Slices", html_out)
            self.assertIn("Default 20+0.2", html_out)
            self.assertNotIn("40,000n", html_out)


if __name__ == "__main__":
    unittest.main()
