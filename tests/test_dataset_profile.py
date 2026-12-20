"""Unit tests for datagen/dataset_profile.py (profiler, diff, contract gate, and HTML report)."""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datagen import dataset_profile as dp  # noqa: E402


def _has_five_in_a_row(cells: list[int]) -> bool:
    board = np.zeros((dp.BOARD_SIZE, dp.BOARD_SIZE), dtype=np.int8)
    for c in cells:
        board[c // dp.BOARD_SIZE, c % dp.BOARD_SIZE] = 1
    for r in range(dp.BOARD_SIZE):
        for c in range(dp.BOARD_SIZE):
            if not board[r, c]:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                cnt = 1
                rr, cc = r + dr, c + dc
                while 0 <= rr < dp.BOARD_SIZE and 0 <= cc < dp.BOARD_SIZE and board[rr, cc]:
                    cnt += 1
                    rr += dr
                    cc += dc
                if cnt >= 5:
                    return True
    return False


def _make_non_terminal_cells(n_total: int) -> tuple[list[int], list[int]]:
    """Deterministically generate (own, opp) stone lists of total size `n_total` with zero 5-in-a-row."""
    own: list[int] = []
    opp: list[int] = []
    target_own = (n_total + 1) // 2
    target_opp = n_total // 2
    # Placing stones on even rows with alternating colors along columns guarantees max run length 1
    # in all four directions (horizontal alternates, vertical/diagonal hit empty odd rows) up to 120 stones.
    for r in range(0, dp.BOARD_SIZE, 2):
        for c in range(dp.BOARD_SIZE):
            cell = r * dp.BOARD_SIZE + c
            is_own = ((r // 2) + c) % 2 == 0
            if is_own and len(own) < target_own:
                own.append(cell)
            elif (not is_own) and len(opp) < target_opp:
                opp.append(cell)
            if len(own) == target_own and len(opp) == target_opp:
                break
        if len(own) == target_own and len(opp) == target_opp:
            break
    assert len(own) + len(opp) == n_total
    assert not _has_five_in_a_row(own) and not _has_five_in_a_row(opp)
    return own, opp


def _make_packed_board(own_cells: list[int], opp_cells: list[int]) -> np.ndarray:
    """Return (22, 29) uint8 packed KataGomo binaryInputNCHWPacked for one 15x15 board."""
    bn = np.zeros((22, 29), dtype=np.uint8)
    on_board = np.ones(dp.HW, dtype=np.uint8)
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


def _write_synthetic_npz(path: Path, rows: list[dict], include_policy: bool = True) -> None:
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
        if include_policy:
            for cell, val in r["pol"].items():
                pol[i, 0, cell] = val
    payload = {
        "binaryInputNCHWPacked": bn,
        "globalTargetsNC": gt,
    }
    if include_policy:
        payload["policyTargetsNCMove"] = pol
    np.savez_compressed(path, **payload)


class TestDatasetProfile(unittest.TestCase):
    def test_exact_ply_value_policy_geometry_and_d4_all_8_symmetries(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "ds"
            d.mkdir()
            # Row 0 & Row 1: D4-equivalent ply-2 center positions.
            r0_own, r0_opp = [7 * 15 + 7], [7 * 15 + 8]
            r1_own, r1_opp = [7 * 15 + 7], [8 * 15 + 7]
            # Row 2: verified non-terminal 40-stone position (band 36-45, stones on rows 0..4).
            # Place top-1 policy at far bottom-right corner cell 224 (Chebyshev dist = 10 > 2)
            # to verify the negative locality case (`top1_dist_le2_frac == 0.0`).
            r2_own, r2_opp = _make_non_terminal_cells(40)
            r2_occ = set(r2_own) | set(r2_opp)
            r2_pol_cell = 14 * 15 + 14  # cell 224
            self.assertNotIn(r2_pol_cell, r2_occ)
            # Row 3: verified non-terminal 82-stone position (band 80-94).
            r3_own, r3_opp = _make_non_terminal_cells(82)
            r3_occ = set(r3_own) | set(r3_opp)
            r3_empties = [c for c in range(dp.HW) if c not in r3_occ][:3]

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
                        "pol": {6 * 15 + 7: 15000, 7 * 15 + 6: 15000},  # top1 = 0.50, H = ln(2), eff = 2.0
                    },
                    {
                        "own": r2_own,
                        "opp": r2_opp,
                        "wld": (0.995, 0.005, 0.0),
                        "td0": (1.0, 0.0, 0.0),
                        "pol": {r2_pol_cell: 30000},
                    },
                    {
                        "own": r3_own,
                        "opp": r3_opp,
                        "wld": (0.025, 0.025, 0.95),
                        "td0": (0.0, 0.0, 1.0),
                        "pol": {r3_empties[0]: 10000, r3_empties[1]: 10000, r3_empties[2]: 10000},  # H = ln(3), eff = 3.0
                    },
                ],
            )
            # Also attach a sibling manifest.json using production plural key `phase1_teachers` (P3-02).
            (d / "manifest.json").write_text(
                json.dumps(
                    {
                        "build_id": "test_build_01",
                        "phase1_teachers": {
                            "evalraw_provenance": {"symmetries": 8, "vcf": 1, "model_sha256": "abc123"}
                        },
                    }
                ),
                encoding="utf-8",
            )

            prof = dp.profile_npz_dataset(d, name="synth", workers=1, exact_d4=True)
            self.assertEqual(prof["total_rows"], 4)
            self.assertEqual(prof["dataset_kind"], "katago_npz")
            self.assertFalse(prof["is_partial"])
            self.assertEqual(prof["shards_discovered"], 1)
            self.assertEqual(prof["provenance"]["manifest"]["evalraw_provenance"]["symmetries"], 8)

            self.assertAlmostEqual(prof["ply_summary"]["ply_lt55_frac"], 0.75, places=5)
            self.assertAlmostEqual(prof["ply_summary"]["ply_ge55_frac"], 0.25, places=5)
            self.assertAlmostEqual(prof["ply_summary"]["ply_ge80_frac"], 0.25, places=5)

            b36 = prof["ply_bands"]["36-45"]
            self.assertEqual(b36["count"], 1)
            self.assertAlmostEqual(b36["mean_abs_v"], 0.99, places=4)
            self.assertAlmostEqual(b36["near_mate_frac"], 1.0, places=5)
            self.assertAlmostEqual(b36["mean_entropy"], 0.0, places=5)
            self.assertAlmostEqual(b36["mean_eff_moves"], 1.0, places=4)
            self.assertAlmostEqual(b36["top1_dist_le2_frac"], 0.0, places=5)

            b80 = prof["ply_bands"]["80-94"]
            self.assertAlmostEqual(b80["mean_entropy"], math.log(3.0), places=4)
            self.assertAlmostEqual(b80["mean_eff_moves"], 3.0, places=3)

            b0 = prof["ply_bands"]["0-4"]
            self.assertEqual(b0["count"], 2)
            self.assertAlmostEqual(b0["mean_d"], 0.375, places=4)
            self.assertAlmostEqual(b0["soft_draw_frac"], 0.5, places=4)
            self.assertAlmostEqual(b0["only_move_frac"], 0.5, places=4)
            self.assertAlmostEqual(b0["stone_center_frac"], 1.0, places=5)
            self.assertAlmostEqual(b0["top1_dist_le2_frac"], 1.0, places=5)

            self.assertEqual(prof["diversity"]["mode"], "exact")
            self.assertEqual(prof["diversity"]["unique_boards"], 3)
            self.assertAlmostEqual(prof["diversity"]["natural_dup_factor"], 4.0 / 3.0, places=4)
            self.assertEqual(prof["integrity"]["bad_wld_rows"], 0)
            self.assertEqual(prof["integrity"]["zero_pol_rows"], 0)
            self.assertEqual(prof["integrity"]["missing_pol_rows"], 0)
            self.assertEqual(prof["integrity"]["top1_on_occ_rows"], 0)

            # Verify all 8 D4 symmetries of an asymmetric board collapse to 1 canonical key.
            own0 = np.zeros((1, dp.HW), dtype=np.uint8)
            opp0 = np.zeros((1, dp.HW), dtype=np.uint8)
            own0[0, 3 * 15 + 4] = 1
            own0[0, 5 * 15 + 9] = 1
            opp0[0, 2 * 15 + 11] = 1
            all8_own = np.concatenate([own0[:, dp._D4_PERMS[s]] for s in range(8)], axis=0)
            all8_opp = np.concatenate([opp0[:, dp._D4_PERMS[s]] for s in range(8)], axis=0)
            keys8 = dp._d4_canonical_keys_58(all8_own, all8_opp)
            self.assertEqual(len(np.unique(keys8)), 1)

    def test_shard_discovery_bracket_paths_mixed_subdirs_and_vdata_skip(self) -> None:
        """Regression test for P1-01: literal bracket paths + recursive mixed root/subdir discovery."""
        with tempfile.TemporaryDirectory() as td:
            root_bracket = Path(td) / "run[1]"
            sibling = Path(td) / "run1"
            (root_bracket / "worker_a").mkdir(parents=True)
            sibling.mkdir()

            row_sharp = {"own": [112], "opp": [113], "wld": (0.85, 0.05, 0.10), "pol": {111: 30000}}
            row_draw = {"own": [112], "opp": [114], "wld": (0.05, 0.05, 0.90), "pol": {111: 30000}}
            _write_synthetic_npz(root_bracket / "s_root.npz", [row_sharp])
            _write_synthetic_npz(root_bracket / "worker_a" / "s_sub.npz", [row_draw])
            # Sibling `run1` must NEVER be picked up when profiling `run[1]`.
            _write_synthetic_npz(sibling / "other.npz", [row_draw, row_draw, row_draw])

            prof = dp.profile_npz_dataset(root_bracket, workers=1, exact_d4=True)
            self.assertEqual(prof["num_shards"], 2)
            self.assertEqual(prof["total_rows"], 2)
            self.assertAlmostEqual(prof["global"]["mean_d"], 0.50, places=4)

            # Raw selfplay dir with sibling `tdata` and `vdata` must skip `vdata`.
            sp = Path(td) / "selfplay_out"
            (sp / "tdata").mkdir(parents=True)
            (sp / "vdata").mkdir(parents=True)
            _write_synthetic_npz(sp / "tdata" / "t0.npz", [row_sharp])
            _write_synthetic_npz(sp / "vdata" / "v0.npz", [row_draw])
            prof_sp = dp.profile_npz_dataset(sp, workers=1)
            self.assertEqual(prof_sp["num_shards"], 1)
            self.assertAlmostEqual(prof_sp["global"]["mean_d"], 0.10, places=4)

    def test_partial_max_shards_isolated_and_rejected_by_contract_gate(self) -> None:
        """Regression test for P1-02: --max-shards writes profile.partial.json and contract gate fails closed."""
        with tempfile.TemporaryDirectory() as td:
            ds = Path(td) / "ds"
            ds.mkdir()
            row_good = {"own": [112], "opp": [113], "wld": (0.80, 0.05, 0.15), "pol": {111: 30000}}
            row_bad = {"own": [112], "opp": [114], "wld": (0.05, 0.05, 0.90), "pol": {111: 30000}}
            _write_synthetic_npz(ds / "s0.npz", [row_good])
            _write_synthetic_npz(ds / "s1.npz", [row_bad])

            contract_p = Path(td) / "c.yaml"
            contract_p.write_text(
                "schema_version: 1\nname: draw_cap\nrules:\n  - metric: global.mean_d\n    max: 0.40\n",
                encoding="utf-8",
            )
            # Full profile writes profile.json and fails contract (mean_d = 0.525 > 0.40).
            self.assertEqual(dp.main(["profile", "--dir", str(ds), "--workers", "1"]), 0)
            self.assertTrue((ds / "profile.json").is_file())
            self.assertEqual(dp.main(["check", "--profile", str(ds), "--contract", str(contract_p)]), 1)

            # Partial smoke scan writes profile.partial.json and MUST NOT overwrite profile.json.
            self.assertEqual(dp.main(["profile", "--dir", str(ds), "--max-shards", "1", "--workers", "1"]), 0)
            self.assertTrue((ds / "profile.partial.json").is_file())
            # Full profile.json still fails contract.
            self.assertEqual(dp.main(["check", "--profile", str(ds), "--contract", str(contract_p)]), 1)
            # Checking partial profile directly MUST fail closed unless --allow-partial is passed.
            self.assertEqual(dp.main(["check", "--profile", str(ds / "profile.partial.json"), "--contract", str(contract_p)]), 1)
            self.assertEqual(
                dp.main(["check", "--profile", str(ds / "profile.partial.json"), "--contract", str(contract_p), "--allow-partial"]),
                0,
            )

    def test_yaml_contract_rejects_duplicate_keys_and_explicit_nulls(self) -> None:
        """Regression test for P1-03: duplicate YAML keys and explicit null bounds fail closed."""
        dup_yaml = """
schema_version: 1
name: dup_test
rules:
  - metric: global.mean_d
    max: 0.34
    max: 0.65
"""
        with self.assertRaises(ValueError):
            dp.load_yaml_strict(dup_yaml)

        null_bound_yaml = """
schema_version: 1
name: null_bound_test
rules:
  - metric: global.mean_d
    min: 0.26
    max:
"""
        parsed = dp.load_yaml_strict(null_bound_yaml)
        with self.assertRaises(ValueError):
            dp.validate_contract_schema(parsed)

    def test_integrity_missing_policy_wld_tol_nan_json_occ_count_and_empty_leading_shard(self) -> None:
        """Regression tests for P2-01, P2-02, P2-03, P2-04, P2-06."""
        with tempfile.TemporaryDirectory() as td:
            # P2-06: Leading empty shard must not force exact D4 sampling on subsequent shards.
            ds_emp = Path(td) / "empty_lead"
            ds_emp.mkdir()
            _write_synthetic_npz(ds_emp / "00_empty.npz", [])
            rows_100 = [
                {"own": [r * 15 + c], "opp": [112], "wld": (0.5, 0.3, 0.2), "pol": {111: 30000}}
                for r in range(10) for c in range(10) if r * 15 + c != 112
            ][:100]
            _write_synthetic_npz(ds_emp / "01_data.npz", rows_100)
            p_emp = dp.profile_npz_dataset(ds_emp, workers=1, d4_max_rows=10, seed=7)
            self.assertEqual(p_emp["diversity"]["mode"], "sampled")
            self.assertLess(p_emp["diversity"]["rows_scanned"], 100)

            # P2-01, P2-02, P2-03, P2-04: missing policy, W+L+D=0.99, NaN WLD, single-row top1_on_occ.
            ds_bad = Path(td) / "corrupt"
            ds_bad.mkdir()
            _write_synthetic_npz(
                ds_bad / "s0_bad.npz",
                [
                    {"own": [112], "opp": [113], "wld": (0.495, 0.297, 0.198), "pol": {112: 30000}},  # sum=0.99 AND top1 on occupied 112
                    {"own": [112], "opp": [114], "wld": (float("nan"), 0.2, 0.8), "pol": {111: 30000}},  # NaN WLD
                ],
                include_policy=True,
            )
            _write_synthetic_npz(
                ds_bad / "s1_nopol.npz",
                [{"own": [112], "opp": [115], "wld": (0.6, 0.2, 0.2)}],
                include_policy=False,
            )
            p_bad = dp.profile_npz_dataset(ds_bad, workers=1)
            self.assertEqual(p_bad["integrity"]["bad_wld_rows"], 2)  # both sum=0.99 and NaN caught
            self.assertEqual(p_bad["integrity"]["missing_pol_rows"], 1)
            self.assertEqual(p_bad["integrity"]["top1_on_occ_rows"], 1)
            # Strict RFC-8259 JSON serialization must succeed even with NaN input rows (P2-04).
            out_json = Path(td) / "corrupt_profile.json"
            dp._atomic_write_json(out_json, p_bad)
            reloaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertAlmostEqual(reloaded["global"]["mean_d"], 0.2, places=4)

            # P2-04: diff_profiles marks non-comparable metrics as N/A instead of OK.
            p_all_nan = dp.profile_npz_dataset(ds_bad, workers=1, max_shards=1)
            diff_na = dp.diff_profiles(p_bad, p_all_nan)
            mean_d_row = next(r for r in diff_na["global"] if r["metric"] == "global.mean_d")
            self.assertEqual(mean_d_row["level"], "N/A")
            self.assertIsNone(mean_d_row["delta"])

    def test_teacher_npz_and_ab_jsonl_diff_and_html(self) -> None:
        """Tests teacher NPZ profiling plus full AB .jsonl.gz diff and offline HTML (P2-05, P3-01)."""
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

            # 2) Raw AB .jsonl.gz with genuine 9-ply five-in-a-row win and AB diff/HTML (P2-05, P3-01).
            ab_base = Path(td) / "ab_base"
            ab_cand = Path(td) / "ab_cand"
            ab_base.mkdir()
            ab_cand.mkdir()
            # Genuine 9-ply game where Black plays (7,7)-(7,11) five-in-a-row.
            win_mvs = ["7,7", "8,7", "7,8", "8,8", "7,9", "8,9", "7,10", "8,10", "7,11"]
            g_win_high_mate = {
                "v": 2, "op": 3, "w": "B", "end": "five", "mv": win_mvs,
                "sc": [50, 200, 25000, 25000, 25000, 31999],
                "dp": [14, 15, 16, 17, 18, 20], "bd": ["", "", "", "", "", ""], "pt": [0] * 6,
            }
            g_win_low_mate = {
                "v": 2, "op": 3, "w": "B", "end": "five", "mv": win_mvs,
                "sc": [10, 20, 30, 40, 50, 31999],
                "dp": [14, 15, 16, 17, 18, 20], "bd": ["", "", "", "", "", ""], "pt": [0] * 6,
            }
            with gzip.open(ab_base / "ab_0000.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(g_win_high_mate) + "\n")
                fh.write(json.dumps(g_win_high_mate) + "\n")  # duplicate game
            with gzip.open(ab_cand / "ab_0000.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(g_win_low_mate) + "\n")

            p_ab1 = dp.profile_npz_dataset(ab_base, name="ab_base", workers=1)
            p_ab2 = dp.profile_npz_dataset(ab_cand, name="ab_cand", workers=1)
            self.assertEqual(p_ab1["dataset_kind"], "ab_jsonl_gz")
            self.assertEqual(p_ab1["total_games"], 2)
            self.assertEqual(p_ab1["unique_games"], 1)
            self.assertAlmostEqual(p_ab1["dup_game_frac"], 0.5, places=4)

            ab_diff = dp.diff_profiles(p_ab1, p_ab2)
            self.assertGreaterEqual(ab_diff["alert_count"], 1)
            mate_row = next(r for r in ab_diff["global"] if r["metric"] == "global_ab.mate_frac")
            self.assertEqual(mate_row["level"], "ALERT")
            self.assertAlmostEqual(mate_row["delta"], -0.5, places=4)

            ab_html = dp.render_html_report([p_ab1, p_ab2], title="AB Compare")
            self.assertIn("AB Tactical Mate Density", ab_html)
            self.assertIn("<polyline", ab_html)
            # Mixing AB and NPZ profiles must fail closed.
            with self.assertRaises(ValueError):
                dp.diff_profiles(p_ab1, tprof)
            with self.assertRaises(ValueError):
                dp.render_html_report([p_ab1, tprof])

    def test_contract_check_pass_fail_and_strict_schema(self) -> None:
        prof = {
            "schema_version": dp.PROFILE_SCHEMA_VERSION,
            "name": "cand",
            "is_partial": False,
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

        for bad in (
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "max": True}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "min": 0.5, "max": 0.3}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "max": 0.5, "bogus": 1}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d"}]},
            {"schema_version": 1, "rules": [{"metric": "global.mean_d", "min": 0.2, "max": None}]},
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
            own40, opp40 = _make_non_terminal_cells(40)
            occ40 = set(own40) | set(opp40)
            e0, e1 = [c for c in range(dp.HW) if c not in occ40][:2]
            _write_synthetic_npz(
                d1 / "s0.npz",
                [{"own": own40, "opp": opp40, "wld": (0.75, 0.05, 0.20), "pol": {e0: 20000, e1: 10000}}],
            )
            _write_synthetic_npz(
                d2 / "s0.npz",
                [{"own": own40, "opp": opp40, "wld": (0.10, 0.10, 0.80), "pol": {e0: 20000, e1: 10000}}],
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
            self.assertIn("base&lt;script&gt;", html_txt)
            self.assertNotIn("<script>", html_txt)
            self.assertNotIn("https://", html_txt)
            self.assertNotIn("http://", html_txt)
            self.assertIn("<svg", html_txt)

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
        raw = dp.load_yaml_strict(gold.read_text(encoding="utf-8"))
        rules = dp.validate_contract_schema(raw)
        self.assertGreaterEqual(len(rules), 15)

    def test_discover_shard_files_fails_closed_on_walk_and_stat_io_errors(self) -> None:
        """Regression for Astra R2-01: os.walk/os.stat OSError must abort rather than silently drop shards."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "cluster_ds"
            (root / "w1").mkdir(parents=True)
            (root / "w2").mkdir(parents=True)
            _write_synthetic_npz(
                root / "w1" / "s0.npz",
                [{"own": [112], "opp": [113], "wld": (0.8, 0.1, 0.1), "pol": {114: 30000}}],
            )
            _write_synthetic_npz(
                root / "w2" / "s1.npz",
                [{"own": [112], "opp": [113], "wld": (0.1, 0.1, 0.8), "pol": {114: 30000}}],
            )

            # 1. os.walk subdirectory read failure (scandir OSError) must propagate via onerror.
            real_scandir = os.scandir

            def flaky_scandir(path="."):
                if Path(path).name == "w2":
                    raise PermissionError(13, "simulated worker dir EACCES", str(path))
                return real_scandir(path)

            with mock.patch("os.scandir", side_effect=flaky_scandir):
                with self.assertRaises(PermissionError):
                    dp.discover_shard_files(root, ".npz")

            # 2. os.stat failure on a discovered shard must propagate rather than silently skipping it.
            real_stat = os.stat

            def flaky_stat(path, *args, **kwargs):
                if Path(path).name == "s1.npz":
                    raise OSError(5, "simulated shard EIO", str(path))
                return real_stat(path, *args, **kwargs)

            with mock.patch("os.stat", side_effect=flaky_stat):
                with self.assertRaises(OSError):
                    dp.discover_shard_files(root, ".npz")

    def test_wld_bounds_eps_aligned_with_clean_npz_1e_5(self) -> None:
        """Regression for Astra R2-02: (-5e-5, 0.50005, 0.5) must be flagged as bad_wld."""
        self.assertEqual(dp.WLD_BOUNDS_EPS, 1e-5)
        with tempfile.TemporaryDirectory() as td:
            d = Path(td) / "eps_ds"
            d.mkdir()
            _write_synthetic_npz(
                d / "s0.npz",
                [
                    {"own": [112], "opp": [113], "wld": (-5e-5, 0.50005, 0.5), "pol": {114: 30000}},
                    {"own": [112], "opp": [113], "wld": (-5e-6, 0.500005, 0.5), "pol": {114: 30000}},
                ],
            )
            prof = dp.profile_npz_dataset(d, workers=1, exact_d4=True)
            self.assertEqual(prof["integrity"]["bad_wld_rows"], 1)

    def test_load_yaml_strict_supports_merge_keys_while_rejecting_duplicates(self) -> None:
        """Regression for PR27-06: YAML `<<: *anchor` merge keys work while duplicate keys still fail closed."""
        merged = dp.load_yaml_strict(
            """
base: &base
  mode: evalraw_npz
  shared: 1
items:
  - <<: *base
    name: s0
    shared: 2
"""
        )
        self.assertEqual(merged["items"][0]["mode"], "evalraw_npz")
        self.assertEqual(merged["items"][0]["name"], "s0")
        self.assertEqual(merged["items"][0]["shared"], 2)

        # Multi-level anchor inheritance (`base -> regional -> item`) with legal overrides (PR27-14)
        multi = dp.load_yaml_strict(
            """
base: &b
  mode: evalraw_npz
  src_dir: default
regional: &r
  <<: *b
  src_dir: regional
teacher_sources:
  - <<: *r
    name: tea_ab
"""
        )
        self.assertEqual(multi["teacher_sources"][0]["mode"], "evalraw_npz")
        self.assertEqual(multi["teacher_sources"][0]["src_dir"], "regional")
        self.assertEqual(multi["teacher_sources"][0]["name"], "tea_ab")

        with self.assertRaisesRegex(ValueError, "Duplicate YAML"):
            dp.load_yaml_strict("a: 1\na: 2\n")
        with self.assertRaisesRegex(ValueError, "Duplicate YAML merge"):
            dp.load_yaml_strict("b1: &b1\n  x: 1\nb2: &b2\n  y: 2\nm:\n  <<: *b1\n  <<: *b2\n")
        with self.assertRaisesRegex(ValueError, "Duplicate YAML mapping key"):
            dp.load_yaml_strict("rules:\n  - <<: &dl\n      max: 0.34\n      max: 0.44\n    metric: global.mean_d\n")


if __name__ == "__main__":
    unittest.main()
