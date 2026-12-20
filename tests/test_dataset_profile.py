"""Unit tests for datagen/dataset_profile.py (profiler, diff, contract gate, and HTML report)."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datagen import dataset_profile as dp  # noqa: E402


def _make_packed_board(own_cells: list[int], opp_cells: list[int]) -> np.ndarray:
    """Return (22, 29) uint8 packed KataGomo binaryInputNCHWPacked for one 15x15 board."""
    bn = np.zeros((22, 29), dtype=np.uint8)
    on_board = np.zeros(dp.HW, dtype=np.uint8)
    on_board[:] = 1
    own = np.zeros(dp.HW, dtype=np.uint8)
    opp = np.zeros(dp.HW, dtype=np.uint8)
    for c in own_cells:
        own[c] = 1
    for c in opp_cells:
        opp[c] = 1
    bn[0, :] = np.packbits(on_board, bitorder="big")
    bn[1, :] = np.packbits(own, bitorder="big")
    bn[2, :] = np.packbits(opp, bitorder="big")
    return bn


def _write_synthetic_npz(path: Path, rows: list[dict]) -> None:
    n = len(rows)
    bn = np.zeros((n, 22, 29), dtype=np.uint8)
    gt = np.zeros((n, 64), dtype=np.float32)
    pol = np.zeros((n, 2, dp.HW + 1), dtype=np.int16)
    for i, r in enumerate(rows):
        bn[i] = _make_packed_board(r["own"], r["opp"])
        w, l, d = r["wld"]
        gt[i, 16:19] = (w, l, d)
        if "td0" in r:
            gt[i, 0:3] = r["td0"]
        for cell, val in r["pol"].items():
            pol[i, 0, cell] = val
    np.savez_compressed(
        path,
        binaryInputNCHWPacked=bn,
        globalTargetsNC=gt,
        policyTargetsNCMove=pol,
    )


class TestDatasetProfile(unittest.TestCase):
    def test_exact_ply_value_policy_geometry_and_d4(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "ds"
            d.mkdir()
            # Row 0: ply 2 (center stones near 7,7 = cell 112), decisive win, only-move at 113 (dist 1)
            # Row 1: ply 2 (D4-equivalent rotation of Row 0!), soft draw, uniform 2-move policy
            # Row 2: ply 40 (in 36-45 fine band & 36-54 macro band), near-mate, policy move at edge
            # Row 3: ply 82 (in 80-94 fine band & 80+ macro band), dead draw (D=0.95)
            r0_own = [7 * 15 + 7]   # (7,7) center
            r0_opp = [7 * 15 + 8]   # (7,8) center
            # 90-degree rotation of r0: (7,7)->(7,7), (7,8)->(8,7)
            r1_own = [7 * 15 + 7]
            r1_opp = [8 * 15 + 7]
            # 40 stones around board (20 own, 20 opp) -> ply 40
            cells_40 = [r * 15 + c for r in range(4, 9) for c in range(4, 12)]  # 5*8=40
            r2_own = cells_40[0::2]
            r2_opp = cells_40[1::2]
            # 82 stones -> ply 82
            cells_82 = [r * 15 + c for r in range(0, 6) for c in range(0, 14)][:82]
            r3_own = cells_82[0::2]
            r3_opp = cells_82[1::2]

            _write_synthetic_npz(
                d / "shard_0000.npz",
                [
                    {
                        "own": r0_own,
                        "opp": r0_opp,
                        "wld": (0.90, 0.05, 0.05),
                        "td0": (1.0, 0.0, 0.0),
                        "pol": {7 * 15 + 6: 27000, 6 * 15 + 7: 3000},  # top1 = 0.90 (only_move), dist 1
                    },
                    {
                        "own": r1_own,
                        "opp": r1_opp,
                        "wld": (0.15, 0.15, 0.70),
                        "td0": (0.0, 0.0, 1.0),
                        "pol": {6 * 15 + 7: 15000, 7 * 15 + 6: 15000},  # top1 = 0.50, H = ln(2)
                    },
                    {
                        "own": r2_own,
                        "opp": r2_opp,
                        "wld": (0.995, 0.005, 0.0),
                        "td0": (1.0, 0.0, 0.0),
                        "pol": {0: 30000},  # corner (0,0), dist to [4..8, 4..11] is 4 (>2)
                    },
                    {
                        "own": r3_own,
                        "opp": r3_opp,
                        "wld": (0.025, 0.025, 0.95),
                        "td0": (0.0, 0.0, 1.0),
                        "pol": {10 * 15 + 0: 10000, 10 * 15 + 1: 10000, 10 * 15 + 2: 10000},  # dist > 2
                    },
                ],
            )

            prof = dp.profile_npz_dataset(d, name="synth", workers=1, exact_d4=True)
            self.assertEqual(prof["total_rows"], 4)
            self.assertEqual(prof["dataset_kind"], "katago_npz")
            # Ply summary
            self.assertAlmostEqual(prof["ply_summary"]["ply_lt55_frac"], 0.75, places=5)
            self.assertAlmostEqual(prof["ply_summary"]["ply_ge55_frac"], 0.25, places=5)
            self.assertAlmostEqual(prof["ply_summary"]["ply_ge80_frac"], 0.25, places=5)
            # Fine band 36-45 has Row 2 (near-mate)
            b36 = prof["ply_bands"]["36-45"]
            self.assertEqual(b36["count"], 1)
            self.assertAlmostEqual(b36["mean_abs_v"], 0.99, places=4)
            self.assertAlmostEqual(b36["near_mate_frac"], 1.0, places=5)
            self.assertAlmostEqual(b36["top1_dist_le2_frac"], 0.0, places=5)
            # Fine band 0-4 has Row 0 & Row 1 (D4 identical!)
            b0 = prof["ply_bands"]["0-4"]
            self.assertEqual(b0["count"], 2)
            self.assertAlmostEqual(b0["mean_d"], 0.375, places=4)
            self.assertAlmostEqual(b0["soft_draw_frac"], 0.5, places=4)
            self.assertAlmostEqual(b0["only_move_frac"], 0.5, places=4)
            self.assertAlmostEqual(b0["stone_center_frac"], 1.0, places=5)
            self.assertAlmostEqual(b0["top1_dist_le2_frac"], 1.0, places=5)
            # Exact D4 diversity: 4 rows -> 3 unique (Row 0 & Row 1 collapse under D4)
            self.assertEqual(prof["diversity"]["mode"], "exact")
            self.assertEqual(prof["diversity"]["unique_boards"], 3)
            self.assertAlmostEqual(prof["diversity"]["natural_dup_factor"], 4.0 / 3.0, places=4)
            # Integrity
            self.assertEqual(prof["integrity"]["bad_wld_rows"], 0)
            self.assertEqual(prof["integrity"]["zero_pol_rows"], 0)
            self.assertAlmostEqual(prof["integrity"]["top1_on_occ_frac"], 0.0, places=6)

    def test_teacher_npz_and_ab_jsonl_profiling(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # 1) Teacher evalraw npz
            tdir = Path(td) / "tea"
            tdir.mkdir()
            bn = np.stack([_make_packed_board([112], [113]), _make_packed_board([0], [1])], axis=0)
            twld = np.array([[0.6, 0.2, 0.2], [0.1, 0.1, 0.8]], dtype=np.float32)
            tpol = np.zeros((2, dp.HW), dtype=np.float32)
            tpol[0, 111] = 1.0
            tpol[1, 2] = 0.6
            tpol[1, 3] = 0.4
            np.savez_compressed(
                tdir / "t0.npz",
                binaryInputNCHWPacked=bn,
                teacher_wld=twld,
                teacher_pol=tpol,
                teacher_meta_json=json.dumps({"symmetries": 8, "vcf": 1}),
            )
            tprof = dp.profile_npz_dataset(tdir, workers=1, exact_d4=True)
            self.assertEqual(tprof["dataset_kind"], "teacher_npz")
            self.assertEqual(tprof["total_rows"], 2)
            self.assertAlmostEqual(tprof["global"]["mean_d"], 0.5, places=4)
            self.assertEqual(tprof["provenance"]["shard_teacher_meta"]["symmetries"], 8)

            # 2) Raw AB .jsonl.gz (including duplicate game and mate score)
            adir = Path(td) / "ab"
            adir.mkdir()
            g1 = {
                "v": 2, "op": 3, "w": "B", "end": "five",
                "mv": ["7,7", "7,8", "8,7", "8,8", "6,7"],
                "sc": [100, 25000], "dp": [14, 16], "bd": ["", "E"], "pt": [0, 0],
            }
            g2 = {
                "v": 2, "op": 3, "w": "D", "end": "draw_score",
                "mv": ["0,0", "0,1", "1,0", "1,1", "2,0"],
                "sc": [0, 5], "dp": [18, 20], "bd": ["", ""], "pt": [0, 0],
            }
            with gzip.open(adir / "ab_0000.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(g1) + "\n")
                fh.write(json.dumps(g1) + "\n")  # duplicate game
                fh.write(json.dumps(g2) + "\n")
            aprof = dp.profile_npz_dataset(adir, workers=1)
            self.assertEqual(aprof["dataset_kind"], "ab_jsonl_gz")
            self.assertEqual(aprof["total_games"], 3)
            self.assertEqual(aprof["unique_games"], 2)
            self.assertAlmostEqual(aprof["dup_game_frac"], 1.0 / 3.0, places=4)
            self.assertEqual(aprof["end_reason_hist"]["five"], 2)
            self.assertEqual(aprof["end_reason_hist"]["draw_score"], 1)
            self.assertAlmostEqual(aprof["ab_macro_bands"]["0-15"]["mate_frac"], 2.0 / 6.0, places=4)

    def test_contract_check_pass_fail_and_strict_schema(self) -> None:
        prof = {
            "schema_version": dp.PROFILE_SCHEMA_VERSION,
            "name": "cand",
            "global": {"mean_d": 0.366, "mean_abs_v": 0.49},
            "macro_bands": {"36-54": {"mean_d": 0.449, "mean_abs_v": 0.485}},
        }
        good_contract = {
            "schema_version": 1,
            "name": "gold_test",
            "rules": [
                {"metric": "global.mean_d", "min": 0.28, "max": 0.35, "severity": "error", "description": "Global draw cap"},
                {"metric": "macro_bands.36-54.mean_d", "max": 0.42, "severity": "error", "description": "Midgame draw cap"},
                {"metric": "macro_bands.36-54.mean_abs_v", "min": 0.50, "severity": "warn", "description": "Midgame sharpness"},
            ],
        }
        res = dp.check_profile_contract(prof, good_contract)
        self.assertFalse(res["pass"])
        self.assertEqual(res["error_count"], 2)
        self.assertEqual(res["warn_count"], 1)

        # Relax bounds -> PASS
        relaxed = {
            "schema_version": 1,
            "name": "relaxed",
            "rules": [
                {"metric": "global.mean_d", "min": 0.25, "max": 0.40, "severity": "error"},
                {"metric": "macro_bands.36-54.mean_abs_v", "min": 0.50, "severity": "warn"},
            ],
        }
        res_ok = dp.check_profile_contract(prof, relaxed)
        self.assertTrue(res_ok["pass"])
        self.assertEqual(res_ok["error_count"], 0)
        self.assertEqual(res_ok["warn_count"], 1)

        # Strict schema rejections: bool as number, inverted bounds, unknown key, missing min/max
        for bad in (
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "max": True}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "min": 0.5, "max": 0.3}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "max": 0.5, "bogus": 1}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d"}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "max": float("nan")}]},
            {"schema_version": 2, "rules": [{"metric": "global.mean_d", "max": 0.5}]},
        ):
            with self.assertRaises(ValueError):
                dp.validate_contract_schema(bad)

    def test_diff_cli_and_offline_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d1 = Path(td) / "base_ds"
            d2 = Path(td) / "cand_ds"
            d1.mkdir()
            d2.mkdir()
            # Base: sharp midgame; Cand: high dead-draw midgame -> triggers ALERT in diff
            cells = [r * 15 + c for r in range(4, 9) for c in range(4, 12)]  # 40 stones (36-45)
            _write_synthetic_npz(
                d1 / "s0.npz",
                [{"own": cells[0::2], "opp": cells[1::2], "wld": (0.75, 0.05, 0.20), "pol": {0: 20000, 1: 10000}}],
            )
            _write_synthetic_npz(
                d2 / "s0.npz",
                [{"own": cells[0::2], "opp": cells[1::2], "wld": (0.10, 0.10, 0.80), "pol": {0: 20000, 1: 10000}}],
            )
            p1 = Path(td) / "p1.json"
            p2 = Path(td) / "p2.json"
            html_out = Path(td) / "diff.html"
            diff_json = Path(td) / "diff.json"

            self.assertEqual(dp.main(["profile", "--dir", str(d1), "--name", "base<script>", "--out", str(p1), "--workers", "1"]), 0)
            self.assertEqual(dp.main(["profile", "--dir", str(d2), "--name", "cand", "--out", str(p2), "--workers", "1"]), 0)
            self.assertEqual(dp.main(["diff", str(p1), str(p2), "--json", str(diff_json), "--html", str(html_out)]), 0)

            dj = json.loads(diff_json.read_text(encoding="utf-8"))
            self.assertGreaterEqual(dj["alert_count"], 1)
            html_txt = html_out.read_text(encoding="utf-8")
            # HTML escaping & offline zero-CDN check
            self.assertIn("base&lt;script&gt;", html_txt)
            self.assertNotIn("<script>", html_txt)
            self.assertNotIn("https://", html_txt)
            self.assertNotIn("http://", html_txt)
            self.assertIn("<svg", html_txt)

            # Contract CLI fail-closed exit code 1
            contract_p = Path(td) / "c.yaml"
            contract_p.write_text(
                yaml.safe_dump({"schema_version": 1, "name": "strict", "rules": [{"metric": "global.mean_d", "max": 0.40}]}),
                encoding="utf-8",
            )
            self.assertEqual(dp.main(["check", "--profile", str(p1), "--contract", str(contract_p)]), 0)
            self.assertEqual(dp.main(["check", "--profile", str(p2), "--contract", str(contract_p)]), 1)

    def test_shipped_gold_contract_is_schema_valid(self) -> None:
        gold = REPO_ROOT / "datagen" / "contracts" / "mix9_freestyle_gold.yaml"
        self.assertTrue(gold.is_file(), f"Missing shipped contract: {gold}")
        raw = yaml.safe_load(gold.read_text(encoding="utf-8"))
        rules = dp.validate_contract_schema(raw)
        self.assertGreaterEqual(len(rules), 15)


if __name__ == "__main__":
    unittest.main()
