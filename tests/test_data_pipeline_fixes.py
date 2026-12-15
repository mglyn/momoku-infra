#!/usr/bin/env python3
"""Comprehensive non-tautological regression tests for hardened Stage A data-pipeline invariants.

Covers all P0/P1 findings from Astra Rounds 1–3:
  1. clean_npz.py: true heterogeneous D4 policy/value averaging (mutation-proof), all 64 pairs,
     exact canonical board byte check, stabilizer orbit averaging, singleton/multi illegal-policy
     rejection, strict WLD simplex validation (rejects [1.2,-0.2,0] and [0,0,0]), exact 30000
     largest-remainder quantization.
  2. momoku_ab_datagen.py: UCI score/bound/mate/info-string/multipv parsing, missing-score UNKNOWN,
     newer malformed/mate-0 downgrading stale exact, no-PV exact rejection, per-PV atomic fallback,
     strict draw_score exclusion for E/L/U/?/P, weight-existence & classical rejection before Popen.
  3. relabel_ab_to_npz.py: legacy missing-`bd` -> UNKNOWN, v2 missing `pt` / length mismatch rejected,
     whitelist exact AB fusion, STM sign Black=-1/White=+1, unified drawrate parsing matching Oracle.
  4. blend_teacher_npz.py: real production `load_authenticated_teacher_cache()` rejects unauthenticated
     fallback, rejects SHA256-mismatched swapped input shard, rejects per-shard length mismatch,
     `TeacherContentIndex` detects exact Policy conflict, D4 WLD conflict, missing row (`unverified > 0`),
     and accurately re-orients 90-deg rotated teacher policy.
  5. build_oracle_bench.py & nnue_bench.py: duplicate Oracle ID rejection, mandatory `currentPlayer`,
     occupied-move rejection, non-negative normalized KL (wr_kl, wld_kl_3class, pol_kl_with_other),
     and per-row `nnue 1` enforcement.
"""

import importlib.util
import io
import json
import os
import pathlib
import random
import sys
import tempfile
import unittest
from unittest import mock
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel_path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


clean_npz = _load_module("clean_npz", "katagomo/scripts/clean_npz.py")
ab_datagen = _load_module("momoku_ab_datagen", "datagen/momoku_ab_datagen.py")
relabel_ab = _load_module("relabel_ab_to_npz", "datagen/relabel_ab_to_npz.py")
blend_teacher = _load_module("blend_teacher_npz", "datagen/blend_teacher_npz.py")
oracle_bench = _load_module("build_oracle_bench", "eval/build_oracle_bench.py")
nnue_bench = _load_module("nnue_bench", "eval/nnue_bench.py")


def _pack_board(own_grid: np.ndarray, opp_grid: np.ndarray) -> np.ndarray:
    on_board = np.ones(225, dtype=np.uint8)
    planes = np.stack([on_board, own_grid.reshape(-1), opp_grid.reshape(-1)], axis=0)
    return np.packbits(planes, axis=1, bitorder="big")


def _apply_d4_grid(grid: np.ndarray, sym_idx: int) -> np.ndarray:
    k = sym_idx // 2
    flip = sym_idx % 2 == 1
    out = np.rot90(grid, k)
    if flip:
        out = np.fliplr(out)
    return out.copy()


class TestCleanNpzHardened(unittest.TestCase):
    def setUp(self):
        self.perms, self.inv_perms = clean_npz._build_d4_tables()

    def _make_asym_board(self):
        own = np.zeros((15, 15), dtype=np.uint8)
        opp = np.zeros((15, 15), dtype=np.uint8)
        own[3, 4] = 1
        own[5, 8] = 1
        opp[4, 4] = 1
        opp[6, 5] = 1
        return own, opp

    def test_d4_merge_averages_heterogeneous_rotated_policies_and_values(self):
        """Mutation-proof D4 merge test: two D4-equivalent boards have DIFFERENT canonical
        policies (X vs Y) and DIFFERENT WLD values; merged output MUST be their 50/50 average."""
        own0, opp0 = self._make_asym_board()
        pol_a = np.zeros((15, 15), dtype=np.float32)
        pol_a[3, 5] = 1.0  # legal cell X in frame 0
        pol_b_base = np.zeros((15, 15), dtype=np.float32)
        pol_b_base[6, 6] = 1.0  # different legal cell Y in frame 0

        sym_b = 2  # 90-degree rotation (non-self-inverse!)
        bin_arr = np.stack([
            _pack_board(own0, opp0),
            _pack_board(_apply_d4_grid(own0, sym_b), _apply_d4_grid(opp0, sym_b)),
        ], axis=0)
        pt_f = np.stack([
            pol_a.reshape(-1),
            _apply_d4_grid(pol_b_base, sym_b).reshape(-1),
        ], axis=0)
        gt_arr = np.zeros((2, 64), dtype=np.float32)
        gt_arr[0, 16:19] = [0.80, 0.10, 0.10]
        gt_arr[1, 16:19] = [0.20, 0.60, 0.20]

        _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
        self.assertEqual(hashes[0], hashes[1])
        keep, n_multi, n_dups = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
        )
        self.assertEqual(int(keep.sum()), 1)
        self.assertEqual((n_multi, n_dups), (1, 1))

        rep = int(np.flatnonzero(keep)[0])
        rep_sym = 0 if rep == 0 else sym_b
        expected_base = 0.5 * pol_a + 0.5 * pol_b_base
        expected_pol = _apply_d4_grid(expected_base, rep_sym).reshape(-1)
        np.testing.assert_allclose(pt_f[rep], expected_pol, atol=1e-6)
        np.testing.assert_allclose(gt_arr[rep, 16:19], [0.50, 0.35, 0.15], atol=1e-6)

    def test_all_64_two_member_pairs_heterogeneous(self):
        rng = np.random.default_rng(999)
        own0, opp0 = self._make_asym_board()
        pol_a = rng.random((15, 15)).astype(np.float32)
        pol_b = rng.random((15, 15)).astype(np.float32)
        for p in (pol_a, pol_b):
            p[(own0 + opp0) > 0] = 0.0
            p /= p.sum()
        expected_avg = 0.5 * (pol_a + pol_b)

        for sa in range(8):
            for sb in range(8):
                bin_arr = np.stack([
                    _pack_board(_apply_d4_grid(own0, sa), _apply_d4_grid(opp0, sa)),
                    _pack_board(_apply_d4_grid(own0, sb), _apply_d4_grid(opp0, sb)),
                ], axis=0)
                pt_f = np.stack([
                    _apply_d4_grid(pol_a, sa).reshape(-1),
                    _apply_d4_grid(pol_b, sb).reshape(-1),
                ], axis=0)
                gt_arr = np.zeros((2, 64), dtype=np.float32)
                gt_arr[:, 16:19] = [0.5, 0.3, 0.2]
                _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
                keep, _, _ = clean_npz.merge_d4_duplicate_groups(
                    bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
                )
                rep = int(np.flatnonzero(keep)[0])
                rep_s = sa if rep == 0 else sb
                expected = _apply_d4_grid(expected_avg, rep_s).reshape(-1)
                np.testing.assert_allclose(pt_f[rep], expected, atol=1e-5, err_msg=f"Failed pair ({sa},{sb})")

    def test_valid_wld_rejects_negative_gt1_and_zero_sum(self):
        wld = np.array([
            [0.5, 0.3, 0.2],       # valid
            [1.2, -0.2, 0.0],      # invalid: negative & >1
            [0.0, 0.0, 0.0],       # invalid: zero sum
            [0.5, 0.5, 0.5],       # invalid: sum 1.5
            [np.nan, 0.5, 0.5],    # invalid: NaN
            [1.0 + 1e-6, -1e-6, 0.0],  # valid within float tol
        ], dtype=np.float32)
        m = clean_npz.valid_wld_mask(wld)
        self.assertEqual(m.tolist(), [True, False, False, False, False, True])

    def test_stabilizer_orbit_averaging_on_symmetric_board(self):
        own0 = np.zeros((15, 15), dtype=np.uint8)
        opp0 = np.zeros((15, 15), dtype=np.uint8)
        own0[7, 7] = 1
        opp0[6, 7] = 1
        opp0[8, 7] = 1
        pol0 = np.zeros((15, 15), dtype=np.float32)
        pol0[7, 6] = 0.7
        pol0[7, 8] = 0.3

        bin_arr = np.stack([_pack_board(own0, opp0)], axis=0)
        gt_arr = np.zeros((1, 64), dtype=np.float32)
        pt_f = np.stack([pol0.reshape(-1)], axis=0)
        _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
        keep, _, _ = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms, stabilizer_avg=True
        )
        self.assertTrue(keep[0])
        grid = pt_f[0].reshape(15, 15)
        self.assertAlmostEqual(float(grid[7, 6]), 0.5, places=6)
        self.assertAlmostEqual(float(grid[7, 8]), 0.5, places=6)
        self.assertEqual(float(grid[7, 7]), 0.0)

    def test_singleton_and_multi_all_illegal_policy_rejected_never_cell0(self):
        own = np.zeros((15, 15), dtype=np.uint8)
        opp = np.zeros((15, 15), dtype=np.uint8)
        own[0, 0] = 1
        opp[7, 7] = 1
        bad_pol = np.zeros(225, dtype=np.float32)
        bad_pol[0] = 1.0

        bin1 = np.stack([_pack_board(own, opp)], axis=0)
        gt1 = np.zeros((1, 64), dtype=np.float32)
        pt1 = np.stack([bad_pol.copy()], axis=0)
        _, h1, s1 = clean_npz.d4_canonical_key_and_sym_from_packed(bin1)
        keep1, _, _ = clean_npz.merge_d4_duplicate_groups(bin1, gt1, pt1, h1, s1, self.perms, self.inv_perms)
        self.assertFalse(keep1[0])

        q1, v1 = clean_npz.clean_policy_batch(np.stack([bad_pol.copy()], axis=0), bin1, 0.0, 1.0, policy_sum=30000)
        self.assertFalse(v1[0])
        self.assertEqual(int(q1[0, 0]), 0)

        bin2 = np.stack([_pack_board(own, opp), _pack_board(own, opp)], axis=0)
        gt2 = np.zeros((2, 64), dtype=np.float32)
        pt2 = np.stack([bad_pol.copy(), bad_pol.copy()], axis=0)
        _, h2, s2 = clean_npz.d4_canonical_key_and_sym_from_packed(bin2)
        keep2, _, _ = clean_npz.merge_d4_duplicate_groups(bin2, gt2, pt2, h2, s2, self.perms, self.inv_perms)
        self.assertEqual(int(keep2.sum()), 0)

        part_pol = np.zeros(225, dtype=np.float32)
        part_pol[0] = 0.6
        part_pol[1] = 0.4
        q3, v3 = clean_npz.clean_policy_batch(np.stack([part_pol], axis=0), bin1, 0.0, 1.0, policy_sum=30000)
        self.assertTrue(v3[0])
        self.assertEqual(int(q3[0, 0]), 0)
        self.assertEqual(int(q3[0, 1]), 30000)
        self.assertEqual(int(q3[0].sum()), 30000)

    def test_quantize_largest_remainder_exact_30000(self):
        rng = np.random.default_rng(77)
        occ = np.zeros(225, dtype=bool)
        occ[[0, 112, 224]] = True
        p = rng.random(225).astype(np.float32)
        p[occ] = 0.0
        p /= p.sum()
        q, ok = clean_npz.quantize_policy_largest_remainder(p, occ, target_sum=30000)
        self.assertTrue(ok)
        self.assertEqual(int(q.sum()), 30000)
        self.assertEqual(int(q[occ].sum()), 0)
        self.assertGreaterEqual(int(q.min()), 0)

    def test_hash_collision_distinct_boards_not_merged(self):
        own1, opp1 = np.zeros((15, 15), dtype=np.uint8), np.zeros((15, 15), dtype=np.uint8)
        own1[3, 4], opp1[4, 4] = 1, 1
        own2, opp2 = np.zeros((15, 15), dtype=np.uint8), np.zeros((15, 15), dtype=np.uint8)
        own2[2, 2], opp2[9, 9] = 1, 1

        bin_arr = np.stack([_pack_board(own1, opp1), _pack_board(own2, opp2)], axis=0)
        gt_arr = np.zeros((2, 64), dtype=np.float32)
        pt_f = np.zeros((2, 225), dtype=np.float32)
        pt_f[0, 10] = 1.0
        pt_f[1, 20] = 1.0
        fake_hashes = np.array([123456, 123456], dtype=np.uint64)
        fake_syms = np.array([0, 0], dtype=np.uint8)
        keep, n_multi, n_dups = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, fake_hashes, fake_syms, self.perms, self.inv_perms
        )
        self.assertEqual(int(keep.sum()), 2)
        self.assertEqual((n_multi, n_dups), (0, 0))

    def test_valid_board_mask_rejects_incomplete_plane0(self):
        """Closes Astra Round 4 A-03: Trainer raw_npz.py requires all 225 bits of plane 0 == 1."""
        own, opp = self._make_asym_board()
        good = _pack_board(own, opp)
        bad = good.copy()
        bad[0, 0] &= 0xFE  # clear one on-board bit in plane 0
        bad_last = good.copy()
        bad_last[0, 28] &= 0x7F  # clear bit 224 (MSB of byte 28)
        arr = np.stack([good, bad, bad_last], axis=0)
        self.assertEqual(clean_npz.valid_board_mask(arr).tolist(), [True, False, False])

    def test_validate_npz_shard_schema_enforces_float_gt_stm_gi_and_226_pt(self):
        """Closes Astra Round 5 R5-04: rejects int globalTargetsNC, narrow globalInputNC, and 225-col policy."""
        own, opp = self._make_asym_board()
        bn = np.stack([_pack_board(own, opp)], axis=0)
        gi_ok = np.zeros((1, 19), dtype=np.float32)
        gt_ok = np.zeros((1, 64), dtype=np.float32)
        pt_ok = np.zeros((1, 2, 226), dtype=np.int16)
        clean_npz.validate_npz_shard_schema(bn, gi_ok, gt_ok, pt_ok, "ok")
        clean_npz.validate_npz_shard_schema(bn, np.zeros((1, 1), dtype=np.float32), gt_ok, pt_ok, "ok_1col")

        with self.assertRaises(TypeError):
            clean_npz.validate_npz_shard_schema(bn, gi_ok, np.zeros((1, 64), dtype=np.int32), pt_ok, "int_gt")
        with self.assertRaises(ValueError):
            clean_npz.validate_npz_shard_schema(bn, np.zeros((1, 2), dtype=np.float32), gt_ok, pt_ok, "narrow_gi")
        with self.assertRaises(ValueError):
            clean_npz.validate_npz_shard_schema(bn, gi_ok, gt_ok, np.zeros((1, 2, 225), dtype=np.int16), "short_pt")


class _FakeProc:
    def __init__(self, lines):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("\n".join(lines) + "\n")

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


class _ScriptedEngine:
    def __init__(self, scripted_results: list[dict]):
        self._results = list(scripted_results)
        self._idx = 0

    def new_game(self):
        pass

    def search_nodes(self, moves, nodes):
        res = self._results[self._idx]
        self._idx += 1
        return res


class TestAbDatagenHardened(unittest.TestCase):
    def test_parse_uci_info_line_exact_bounds_mate_and_ignores(self):
        e = ab_datagen.parse_uci_info_line("info depth 22 seldepth 26 score cp 45 nodes 30000 pv 7,7 8,8")
        self.assertEqual((e["depth"], e["seldepth"], e["score"], e["score_kind"], e["bound"], e["pv_first"]),
                         (22, 26, 45, "cp", None, "7,7"))
        self.assertIsNone(ab_datagen.parse_uci_info_line("info string depth 33 score cp 456 pv 7,7"))
        self.assertIsNone(ab_datagen.parse_uci_info_line("info depth 10 multipv 2 score cp -10 pv 6,6"))

        m_pos = ab_datagen.parse_uci_info_line("info depth 12 score mate 3 lowerbound pv 7,7")
        self.assertEqual((m_pos["score_kind"], m_pos["raw_mate"], m_pos["score"], m_pos["bound"]),
                         ("mate", 3, 31997, "lowerbound"))
        m_zero = ab_datagen.parse_uci_info_line("info depth 1 score mate 0 pv 7,7")
        self.assertTrue(m_zero["has_score_token"])
        self.assertIsNone(m_zero["score"])

    def test_newer_mate_zero_downgrades_stale_exact(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc([
            "info depth 5 seldepth 5 score cp 0 pv 7,7",
            "info depth 6 seldepth 6 score mate 0 pv 7,7",
            "bestmove 7,7",
        ])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertNotEqual(res["bound"], "")
        self.assertFalse(res["draw_eligible"])

    def test_deeper_scoreless_pv_downgrades_exact_while_progress_preserves_exact(self):
        """Closes Astra Round 4 P1: deeper scoreless PV downgrades exact; scoreless nodes progress does not."""
        eng1 = object.__new__(ab_datagen.PersistentMomoku)
        eng1.proc = _FakeProc([
            "info depth 5 score cp 0 pv 7,7",
            "info depth 8 pv 7,7",
            "bestmove 7,7",
        ])
        r1 = eng1.search_nodes(["7,8"], 50000)
        self.assertNotEqual(r1["bound"], "")
        self.assertFalse(r1["draw_eligible"])

        eng2 = object.__new__(ab_datagen.PersistentMomoku)
        eng2.proc = _FakeProc([
            "info depth 5 score cp 12 pv 7,7",
            "info depth 8 nodes 45000 nps 100000",
            "bestmove 7,7",
        ])
        r2 = eng2.search_nodes(["7,8"], 50000)
        self.assertEqual((r2["bound"], r2["score"], r2["draw_eligible"]), ("", 12, True))

    def test_missing_score_and_no_pv_exact_not_trusted(self):
        eng1 = object.__new__(ab_datagen.PersistentMomoku)
        eng1.proc = _FakeProc(["bestmove 7,7"])
        r1 = eng1.search_nodes(["7,8"], 50000)
        self.assertEqual((r1["bound"], r1["score_kind"], r1["draw_eligible"]), ("?", "UNKNOWN", False))

        eng2 = object.__new__(ab_datagen.PersistentMomoku)
        eng2.proc = _FakeProc(["info depth 10 score cp 0", "bestmove 7,7"])
        r2 = eng2.search_nodes(["7,8"], 50000)
        self.assertEqual((r2["bound"], r2["draw_eligible"]), ("?", False))

    def test_two_exacts_switching_pv_finds_matching_fallback_atomically(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc([
            "info depth 5 seldepth 9 score cp 2 pv 7,7",
            "info depth 6 seldepth 14 score cp 3 pv 3,3",
            "info depth 7 seldepth 20 score cp 8 upperbound pv 7,7",
            "bestmove 7,7",
        ])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertEqual((res["bound"], res["score"], res["depth"], res["seldepth"], res["draw_eligible"]),
                         ("E", 2, 5, 9, False))

    def test_shallow_zero_plus_deep_mate_bound_never_adjudicates_draw(self):
        eng = _ScriptedEngine([
            {"move": "7,7", "score": 0, "depth": 5, "seldepth": 5, "bound": "E",
             "raw_score": 31998, "raw_bound": "lowerbound", "draw_eligible": False},
            {"move": "0,0", "score": 0, "depth": 5, "seldepth": 5, "bound": "L",
             "raw_score": -100, "raw_bound": "lowerbound", "draw_eligible": False},
            {"move": "7,8", "score": 500, "depth": 5, "seldepth": 5, "bound": "", "raw_score": 500, "raw_bound": None, "draw_eligible": True},
            {"move": "0,1", "score": -500, "depth": 5, "seldepth": 5, "bound": "", "raw_score": -500, "raw_bound": None, "draw_eligible": True},
            {"move": "7,9", "score": 500, "depth": 5, "seldepth": 5, "bound": "", "raw_score": 500, "raw_bound": None, "draw_eligible": True},
            {"move": "0,2", "score": -500, "depth": 5, "seldepth": 5, "bound": "", "raw_score": -500, "raw_bound": None, "draw_eligible": True},
            {"move": "7,10", "score": 31999, "depth": 5, "seldepth": 5, "bound": "", "raw_score": 31999, "raw_bound": None, "draw_eligible": True},
            {"move": "0,3", "score": -31999, "depth": 5, "seldepth": 5, "bound": "", "raw_score": -31999, "raw_bound": None, "draw_eligible": True},
            {"move": "7,11", "score": 32000, "depth": 5, "seldepth": 5, "bound": "", "raw_score": 32000, "raw_bound": None, "draw_eligible": True},
        ])
        rec = ab_datagen.play_one_game(
            eng, eng, opening=[], nodes=1000, rng=random.Random(1),
            perturb_prob=0.0, perturb_max_ply=0, perturb_topk=4, perturb_max_top1=0.8,
            draw_min_ply=1, draw_consec=1, draw_max_cp=25, draw_max_ply=50, draw_grace_max_ply=60,
        )
        self.assertEqual((rec["v"], rec["end"], rec["w"], rec["bd"][0]), (2, "five", "B", "E"))

    def test_missing_nnue_and_classical_rejected_before_popen(self):
        with mock.patch.object(ab_datagen.subprocess, "Popen") as m_popen:
            with self.assertRaises(FileNotFoundError) as ctx:
                ab_datagen.PersistentMomoku("engine_bin", "/nonexistent/weight.bin.lz4")
            self.assertIn("weight.bin.lz4", str(ctx.exception))
            m_popen.assert_not_called()

            with self.assertRaises(ValueError):
                ab_datagen.PersistentMomoku("engine_bin", "<internal>")
            m_popen.assert_not_called()

        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.nnue_path = "fake.bin.lz4"
        eng.proc = _FakeProc([
            "info eval cp 0 wdl 250 500 250 nnue 0",
            "info policy nnue 0 7,7:100",
            "readyok",
        ])
        with self.assertRaises(RuntimeError):
            eng._verify_nnue_active([])


class TestRelabelAbHardened(unittest.TestCase):
    def test_legacy_missing_bd_becomes_unknown_and_v2_missing_pt_rejected(self):
        legacy_game = {"sc": [300, -250], "dp": [14, 14]}
        ver, bds, pts = relabel_ab.extract_game_bound_array(legacy_game)
        self.assertEqual((ver, bds, pts), (1, ["?", "?"], [0, 0]))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(ver, bds[0], 14, 0))

        # v2 missing `pt` or missing `mv`/`op`/`w` or float `pt=[0.9]` MUST be rejected (closes A-05 & Round 4!)
        v2_no_pt = {"v": 2, "op": 0, "mv": ["7,7"], "w": "B", "sc": [32000], "dp": [10], "bd": [""]}
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array(v2_no_pt)

        v2_float_pt = {"v": 2, "op": 0, "mv": ["7,7"], "w": "B", "sc": [32000], "dp": [10], "bd": [""], "pt": [0.9]}
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array(v2_float_pt)

        v2_no_mv = {"v": 2, "sc": [32000], "dp": [10], "bd": [""], "pt": [0]}
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array(v2_no_mv)

        # Malformed lengths rejected
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array({
                "v": 2, "op": 0, "mv": ["7,7", "7,8"], "w": "B", "sc": [1, 2], "dp": [10], "bd": ["", ""], "pt": [0, 0]
            })
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array({
                "v": 2, "op": 0, "mv": ["7,7", "7,8"], "w": "B", "sc": [1, 2], "dp": [10, 10], "bd": [""], "pt": [0, 0]
            })
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array({
                "v": 2, "op": 1, "mv": ["7,7"], "w": "B", "sc": [10], "dp": [10], "bd": [""], "pt": [0]
            })

    def test_exact_ab_fusion_whitelist(self):
        """Restored coverage: ONLY v2 exact non-perturbed depth>0 fuses AB cp into value target."""
        self.assertTrue(relabel_ab.is_trusted_exact_ab(2, "", 10, 0))
        for args in (
            (1, "", 10, 0),    # legacy v1
            (2, "?", 10, 0),   # unknown bound
            (2, "E", 10, 0),   # stale exact fallback
            (2, "L", 10, 0),   # lowerbound
            (2, "U", 10, 0),   # upperbound
            (2, "P", 10, 0),   # perturbed
            (2, "", 0, 0),     # zero depth
            (2, "", 10, 1),    # perturbed flag=1
        ):
            self.assertFalse(relabel_ab.is_trusted_exact_ab(*args), f"Should reject {args}")
        # Non-exact mate score must fall back to 0.85 MCTS + 0.15 outcome (not 0.70 AB!)
        bw, bl, bd = relabel_ab.fuse_ab_mcts_value(0.2, 0.7, 0.1, (0.0, 1.0, 0.0), 32000, 10, "L", 2, 0, 260.0)
        self.assertAlmostEqual(bw, 0.85 * 0.2, places=6)
        # Trusted exact mate fuses 0.70 AB + 0.30 MCTS
        bw2, bl2, bd2 = relabel_ab.fuse_ab_mcts_value(0.2, 0.7, 0.1, (0.0, 1.0, 0.0), 32000, 10, "", 2, 0, 260.0)
        self.assertAlmostEqual(bw2, 0.70 * 1.0 + 0.30 * 0.2, places=6)

    def test_stm_sign_and_unified_drawrate_matching_oracle(self):
        self.assertEqual(relabel_ab.stm_global_input_value(True), -1.0)
        self.assertEqual(relabel_ab.stm_global_input_value(False), 1.0)

        # Partial missing drawrate: 1 visit @ 0.8 + 3 visits missing -> BOTH relabel & oracle give 0.8!
        ri = {"currentPlayer": "B", "winrate": 0.50}
        mis = [{"move": "H6", "visits": 1, "drawrate": 0.8}, {"move": "H5", "visits": 3}]
        rw, rl, rd, rdiag = relabel_ab.parse_katagomo_wdl(ri, mis, "B")
        self.assertAlmostEqual(rd, 0.8, places=6)
        self.assertEqual(rdiag["missing_moves"], 1)

        src = {"id": "p1", "bucket": "mid", "moves": ["7,7", "7,8"]}
        ores = oracle_bench.parse_oracle_response(src, {"id": "p1", "rootInfo": ri, "moveInfos": mis})
        self.assertAlmostEqual(ores["oracle_wdl_stm"][1], rd, places=5)

        # Missing currentPlayer or winrate rejected
        with self.assertRaises(ValueError):
            relabel_ab.parse_katagomo_wdl({"winrate": 0.5}, mis, "B")
        with self.assertRaises(ValueError):
            relabel_ab.parse_katagomo_wdl({"currentPlayer": "B"}, mis, "B")

    def test_gpu_worker_fails_loudly_on_error_response_and_nonzero_exit(self):
        """Closes A-04: gpu_worker must NEVER report success on error response or non-zero exit."""
        import queue as _q

        class _MockKataProc:
            def __init__(self, stdout_lines, rc=0):
                self.stdin = io.StringIO()
                self.stdout = io.StringIO("\n".join(stdout_lines) + "\n")
                self._rc = rc
                self._polled = None

            def poll(self):
                return self._polled

            def wait(self, timeout=None):
                self._polled = self._rc
                return self._rc

            def terminate(self):
                self._polled = -15

            def kill(self):
                self._polled = -9

        item = (bytes([112, 113]), True, 50, 12, "", 2, 0, (1.0, 0.0, 0.0), 1)
        with tempfile.TemporaryDirectory() as td:
            args_d = {
                "batch_size": 8, "analysis_threads": 1, "nn_threads": 1, "shard_size": 10,
                "ab_cp_temp": 260.0, "raw_policy_weight": 0.0, "raw_policy_max_top1": 0.85,
                "policy_min_prob": 0.0, "policy_temp": 1.0, "policy_sum": 30000,
                "response_timeout": 5.0, "shard_prefix": "ab_test", "katago": "katago",
                "model": "m.bin.gz", "visits": 16, "output_dir": td,
            }
            # 1. KataGomo error JSON -> RuntimeError (NO empty shard written!)
            err_line = json.dumps({"id": "g0_s0_0", "error": "oops"})
            with mock.patch.object(relabel_ab.subprocess, "Popen", return_value=_MockKataProc([err_line], rc=0)):
                with self.assertRaises(RuntimeError):
                    relabel_ab.gpu_worker(0, [item], args_d, _q.Queue())
            self.assertEqual(os.listdir(td), [])

            # 2. Valid JSON response, but KataGomo exits with rc=7 -> RuntimeError AND ZERO published shards!
            ok_line = json.dumps({
                "id": "g0_s0_0",
                "rootInfo": {"currentPlayer": "B", "winrate": 0.55},
                "moveInfos": [{"move": "H6", "visits": 16, "drawrate": 0.1}],
            })
            with mock.patch.object(relabel_ab.subprocess, "Popen", return_value=_MockKataProc([ok_line], rc=7)):
                with self.assertRaises(RuntimeError) as ctx:
                    relabel_ab.gpu_worker(0, [item], args_d, _q.Queue())
            self.assertIn("non-zero code 7", str(ctx.exception))
            self.assertEqual([f for f in os.listdir(td) if f.endswith(".npz")], [])

            # 3. Trailing error JSON after final expected response -> RuntimeError AND ZERO published shards!
            trailing_err = json.dumps({"id": "extra", "error": "late crash"})
            with mock.patch.object(relabel_ab.subprocess, "Popen", return_value=_MockKataProc([ok_line, trailing_err], rc=0)):
                with self.assertRaises(RuntimeError):
                    relabel_ab.gpu_worker(0, [item], args_d, _q.Queue())
            self.assertEqual([f for f in os.listdir(td) if f.endswith(".npz")], [])

            # 4. Empty items and policy_sum=0 MUST fail loudly (closes Round 4 P0-4!)
            with self.assertRaises(ValueError):
                relabel_ab.gpu_worker(0, [], args_d, _q.Queue())
            bad_ps = dict(args_d, policy_sum=0)
            with self.assertRaises(ValueError):
                relabel_ab.gpu_worker(0, [item], bad_ps, _q.Queue())

            # 5. Reader OSError after final response with rc=0 MUST fail & publish ZERO shards (closes Round 5 R5-03!)
            class _ErrAfterOkStream:
                def __init__(self, first_line):
                    self._lines = [first_line + "\n"]
                    self._idx = 0

                def __iter__(self):
                    return self

                def __next__(self):
                    if self._idx < len(self._lines):
                        ln = self._lines[self._idx]
                        self._idx += 1
                        return ln
                    raise OSError("simulated broken stdout pipe")

            err_proc = _MockKataProc([], rc=0)
            err_proc.stdout = _ErrAfterOkStream(ok_line)
            with mock.patch.object(relabel_ab.subprocess, "Popen", return_value=err_proc):
                with self.assertRaises(RuntimeError) as ctx_r:
                    relabel_ab.gpu_worker(0, [item], args_d, _q.Queue())
            self.assertIn("stdout reader failed", str(ctx_r.exception))
            self.assertEqual([f for f in os.listdir(td) if f.endswith(".npz")], [])

            # 6. Mid-batch replace failure rolls back previously published shard (closes Round 5 R5-03!)
            s1 = os.path.join(td, "a.staged")
            s2 = os.path.join(td, "b.staged")
            d1 = os.path.join(td, "a.npz")
            d2 = os.path.join(td, "b.npz")
            with open(s1, "wb") as f:
                f.write(b"shard1")
            with open(s2, "wb") as f:
                f.write(b"shard2")
            real_replace = os.replace
            calls = {"n": 0}

            def _fail_second_replace(src, dst):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("disk full on 2nd shard")
                return real_replace(src, dst)

            with mock.patch.object(relabel_ab.os, "replace", side_effect=_fail_second_replace):
                with self.assertRaises(OSError):
                    relabel_ab._publish_staged_batch_with_rollback([(s1, d1), (s2, d2)])
            self.assertFalse(os.path.exists(d1))
            self.assertFalse(os.path.exists(d2))


class TestTeacherCacheHardened(unittest.TestCase):
    def setUp(self):
        self.perms, self.inv_perms = clean_npz._build_d4_tables()

    def _make_board(self, coords_own, coords_opp):
        own = np.zeros((15, 15), dtype=np.uint8)
        opp = np.zeros((15, 15), dtype=np.uint8)
        for r, c in coords_own:
            own[r, c] = 1
        for r, c in coords_opp:
            opp[r, c] = 1
        return own, opp

    def test_production_loader_rejects_unauthenticated_and_swapped_sha256(self):
        """Tests the REAL production loader `load_authenticated_teacher_cache` (closes A-01!)."""
        own1, opp1 = self._make_board([(3, 4), (5, 8)], [(4, 4), (6, 5)])
        own2, opp2 = self._make_board([(2, 2), (9, 10)], [(2, 3), (8, 8)])
        b_orig = np.stack([_pack_board(own1, opp1), _pack_board(own2, opp2)], axis=0)
        b_swap = np.stack([_pack_board(own2, opp2), _pack_board(own1, opp1)], axis=0)
        tw = np.array([[0.7, 0.2, 0.1], [0.2, 0.7, 0.1]], dtype=np.float32)
        tp = np.zeros((2, 225), dtype=np.float32)
        tp[0, 19] = 1.0
        tp[1, 20] = 1.0

        with tempfile.TemporaryDirectory() as td:
            in_path = os.path.join(td, "shard_0000.npz")
            cache_path = os.path.join(td, "cache_0000.npz")
            man_path = os.path.join(td, "manifest.json")
            np.savez(in_path, binaryInputNCHWPacked=b_orig)
            np.savez(cache_path, teacher_wld=tw, teacher_pol=tp)

            # 1. Without manifest and without embedded boards -> MUST FAIL!
            with self.assertRaises(ValueError):
                blend_teacher.load_authenticated_teacher_cache([cache_path], manifest_path="")

            # 2. Default write_teacher_manifest() produces post_hoc_unverified -> MUST FAIL (closes Round 5 R5-01!)
            default_man = os.path.join(td, "default_manifest.json")
            doc_def = blend_teacher.write_teacher_manifest(default_man, [(cache_path, in_path)])
            self.assertEqual(doc_def["provenance"], "post_hoc_unverified")
            with self.assertRaises(ValueError) as ctx_def:
                blend_teacher.load_authenticated_teacher_cache([cache_path], manifest_path=default_man)
            self.assertIn("provenance", str(ctx_def.exception))

            # 3. With explicit generated_during_inference SHA256 manifest -> PASSES!
            blend_teacher.write_teacher_manifest(
                man_path, [(cache_path, in_path)], provenance="generated_during_inference"
            )
            cb, cw, cp, info = blend_teacher.load_authenticated_teacher_cache([cache_path], manifest_path=man_path)
            self.assertEqual(len(cb), 2)
            self.assertEqual(info["auth_modes"]["manifest_sha256"], 1)

            # 4. Swap rows in input shard (reproducing Astra A-01!) -> SHA256 mismatch MUST FAIL!
            np.savez(in_path, binaryInputNCHWPacked=b_swap)
            with self.assertRaises(ValueError) as ctx:
                blend_teacher.load_authenticated_teacher_cache([cache_path], manifest_path=man_path)
            self.assertIn("SHA256 mismatch", str(ctx.exception))

            # 5. Per-shard length mismatch masked across 2 shards (1+1 == 2+0) -> MUST FAIL!
            c1 = os.path.join(td, "c1.npz")
            c2 = os.path.join(td, "c2.npz")
            np.savez(c1, binaryInputNCHWPacked=b_orig[:1], teacher_wld=tw, teacher_pol=tp)
            np.savez(c2, binaryInputNCHWPacked=b_orig[1:], teacher_wld=tw[:0], teacher_pol=tp[:0])
            with self.assertRaises(ValueError):
                blend_teacher.load_authenticated_teacher_cache([c1, c2])

    def test_blend_overwrite_overlap_and_foreign_dir_protection(self):
        """Closes Round 4 P0-2: blend --overwrite MUST NOT delete teacher cache or foreign .npz files."""
        own1, opp1 = self._make_board([(3, 4), (5, 8)], [(4, 4), (6, 5)])
        b = np.stack([_pack_board(own1, opp1)], axis=0)
        gi = np.zeros((1, 19), dtype=np.float32)
        gt = np.zeros((1, 64), dtype=np.float32)
        gt[0, 0:3] = [0.5, 0.3, 0.2]
        gt[0, 16:19] = [0.5, 0.3, 0.2]
        gt[0, 25] = 1.0
        gt[0, 26] = 1.0
        pt = np.zeros((1, 2, 226), dtype=np.int16)
        pt[0, 0, 19] = 30000
        tw = np.array([[0.6, 0.2, 0.2]], dtype=np.float32)
        tp = np.zeros((1, 225), dtype=np.float32)
        tp[0, 19] = 1.0

        with tempfile.TemporaryDirectory() as td:
            s_dir = os.path.join(td, "search")
            c_dir = os.path.join(td, "cache")
            foreign_dir = os.path.join(td, "foreign")
            os.makedirs(s_dir)
            os.makedirs(c_dir)
            os.makedirs(foreign_dir)
            np.savez(os.path.join(s_dir, "clean_0000.npz"),
                     binaryInputNCHWPacked=b, globalInputNC=gi, globalTargetsNC=gt, policyTargetsNCMove=pt)
            teacher_file = os.path.join(c_dir, "teacher.npz")
            np.savez(teacher_file, binaryInputNCHWPacked=b, teacher_wld=tw, teacher_pol=tp)
            foreign_file = os.path.join(foreign_dir, "unrelated.npz")
            np.savez(foreign_file, binaryInputNCHWPacked=b)

            # 1. output_dir == teacher_cache_dir with --overwrite MUST FAIL and keep teacher.npz intact!
            argv1 = ["blend", "--search-dir", s_dir, "--teacher-cache-dir", c_dir, "--output-dir", c_dir, "--overwrite"]
            with mock.patch.object(sys, "argv", argv1):
                with self.assertRaises(ValueError):
                    blend_teacher.main()
            self.assertTrue(os.path.isfile(teacher_file))

            # 2. output_dir has foreign .npz without blend_manifest.json -> --overwrite MUST FAIL!
            argv2 = ["blend", "--search-dir", s_dir, "--teacher-cache-dir", c_dir, "--output-dir", foreign_dir, "--overwrite"]
            with mock.patch.object(sys, "argv", argv2):
                with self.assertRaises(FileExistsError):
                    blend_teacher.main()
            self.assertTrue(os.path.isfile(foreign_file))

            # 3. Replacing a previously generated same-name shard with an external NPZ -> --overwrite MUST FAIL (closes Round 5 R5-02!)
            out_dir = os.path.join(td, "out")
            argv3 = ["blend", "--search-dir", s_dir, "--teacher-cache-dir", c_dir, "--output-dir", out_dir]
            with mock.patch.object(sys, "argv", argv3):
                blend_teacher.main()
            target_shard = os.path.join(out_dir, "clean_0000.npz")
            external_bytes = b"EXTERNAL_USER_DATA_DO_NOT_OVERWRITE"
            with open(target_shard, "wb") as ef:
                ef.write(external_bytes)
            with mock.patch.object(sys, "argv", argv3 + ["--overwrite"]):
                with self.assertRaises(FileExistsError) as ctx_sha:
                    blend_teacher.main()
            self.assertIn("SHA256 mismatch", str(ctx_sha.exception))
            with open(target_shard, "rb") as ef:
                self.assertEqual(ef.read(), external_bytes)

            # 4. Glob metacharacters in dir name (e.g. `v8[1]` next to sibling `v81`) MUST NOT bypass SHA256 check or touch sibling!
            bracket_dir = os.path.join(td, "v8[1]")
            sibling_dir = os.path.join(td, "v81")
            os.makedirs(sibling_dir)
            argv4 = ["blend", "--search-dir", s_dir, "--teacher-cache-dir", c_dir, "--output-dir", bracket_dir]
            with mock.patch.object(sys, "argv", argv4):
                blend_teacher.main()
            b_shard = os.path.join(bracket_dir, "clean_0000.npz")
            s_shard = os.path.join(sibling_dir, "clean_0000.npz")
            with open(b_shard, "rb") as bf, open(s_shard, "wb") as sf:
                sf.write(bf.read())
            with open(b_shard, "wb") as bf:
                bf.write(external_bytes)
            with mock.patch.object(sys, "argv", argv4 + ["--overwrite"]):
                with self.assertRaises(FileExistsError):
                    blend_teacher.main()
            with open(b_shard, "rb") as bf:
                self.assertEqual(bf.read(), external_bytes)
            self.assertTrue(os.path.isfile(s_shard))

    def test_teacher_index_order_independent_nan_and_low_mass_conflict_and_blend_alphas(self):
        """Closes Round 4 P0-3.2 & P0-3.3 + restores blend alpha/30000 quantization coverage."""
        own0, opp0 = self._make_board([(3, 4), (5, 8)], [(4, 4), (6, 5)])
        t_bin = np.stack([_pack_board(own0, opp0)], axis=0)
        b2 = np.concatenate([t_bin, t_bin], axis=0)
        w2 = np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]], dtype=np.float32)

        p_ok = np.zeros(225, dtype=np.float32)
        p_ok[0] = 1.0
        p_nan = p_ok.copy()
        p_nan[1] = np.nan
        # BOTH [valid, NaN] AND [NaN, valid] MUST raise ValueError!
        for pair in ([p_ok, p_nan], [p_nan, p_ok]):
            with self.assertRaises(ValueError):
                blend_teacher.TeacherContentIndex.build(b2, w2, np.stack(pair, axis=0), self.perms, self.inv_perms)

        # Two low-mass (0.0001) opposite policies MUST raise conflict in BOTH orders!
        p_lo0 = np.zeros(225, dtype=np.float32)
        p_lo0[0] = 0.0001
        p_lo2 = np.zeros(225, dtype=np.float32)
        p_lo2[2] = 0.0001
        for pair in ([p_lo0, p_lo2], [p_lo2, p_lo0]):
            with self.assertRaises(ValueError):
                blend_teacher.TeacherContentIndex.build(b2, w2, np.stack(pair, axis=0), self.perms, self.inv_perms)

        # Low-mass policy with 89% occupied mass (9e-6 occupied vs 1.1e-6 legal) MUST be rejected (closes Round 5 R5-06!)
        p_occ_hi = np.zeros(225, dtype=np.float32)
        p_occ_hi[3 * 15 + 4] = 9.0e-6  # occupied own stone at (3, 4)!
        p_occ_hi[0] = 1.1e-6           # legal empty cell
        with self.assertRaises(ValueError):
            blend_teacher.TeacherContentIndex.build(
                t_bin, np.array([[0.5, 0.3, 0.2]], dtype=np.float32), p_occ_hi[None, :], self.perms, self.inv_perms
            )

        # Integer search_gt MUST be rejected by blend_shard (prevents zero-sum WLD truncation, closes Round 5 R5-04!)
        gt_int = np.zeros((2, 64), dtype=np.int32)
        gt_int[:, 16] = 1
        sp0 = np.zeros((2, 225), dtype=np.float32)
        sp0[:, 0] = 1.0
        tp0 = np.zeros((2, 225), dtype=np.float32)
        tp0[:, 2] = 1.0
        with self.assertRaises(TypeError):
            blend_teacher.blend_shard(b2, gt_int, sp0, w2, tp0)

        # Invalid blend alphas (NaN, >1, <0) MUST raise ValueError!
        gt = np.zeros((2, 64), dtype=np.float32)
        gt[0, 16:19] = [0.60, 0.30, 0.10]  # midgame -> val_kd_alpha
        gt[1, 16:19] = [0.995, 0.005, 0.0]  # high-conf mate -> mate_val_kd_alpha=0.0
        sp = np.zeros((2, 225), dtype=np.float32)
        sp[:, 0] = 1.0
        tp = np.zeros((2, 225), dtype=np.float32)
        tp[:, 2] = 1.0
        tw = np.array([[0.20, 0.70, 0.10], [0.10, 0.80, 0.10]], dtype=np.float32)

        for bad_kw in (
            {"val_kd_alpha": float("nan")},
            {"val_kd_alpha": 2.0},
            {"mate_val_kd_alpha": -0.1},
            {"pol_kd_alpha": float("inf")},
        ):
            with self.assertRaises(ValueError):
                blend_teacher.blend_shard(b2, gt, sp, tw, tp, **bad_kw)

        # Restored coverage: exact blend alpha (non-mate vs high-conf protection) + exact 30000 quantization
        gt_out, pt_out, vmask = blend_teacher.blend_shard(
            b2, gt, sp, tw, tp, val_kd_alpha=0.10, mate_val_kd_alpha=0.0, pol_kd_alpha=0.70, policy_sum=30000
        )
        self.assertEqual(vmask.tolist(), [True, True])
        np.testing.assert_allclose(gt_out[0, 16:19], 0.90 * gt[0, 16:19] + 0.10 * tw[0], atol=1e-5)
        np.testing.assert_allclose(gt_out[1, 16:19], gt[1, 16:19], atol=1e-5)
        self.assertEqual(int(pt_out[0, 0, :225].sum()), 30000)
        self.assertEqual((int(pt_out[0, 0, 0]), int(pt_out[0, 0, 2])), (9000, 21000))

    def test_teacher_index_detects_conflicts_unverified_and_rotates_90deg(self):
        rng = np.random.default_rng(2026)
        own0, opp0 = self._make_board([(3, 4), (5, 8)], [(4, 4), (6, 5)])
        pol0 = rng.random((15, 15)).astype(np.float32)
        pol0[(own0 + opp0) > 0] = 0.0
        pol0 /= pol0.sum()

        sym_90 = 2
        c_bin = np.stack([_pack_board(_apply_d4_grid(own0, sym_90), _apply_d4_grid(opp0, sym_90))], axis=0)
        c_wld = np.array([[0.55, 0.25, 0.20]], dtype=np.float32)
        c_pol = np.stack([_apply_d4_grid(pol0, sym_90).reshape(-1)], axis=0)
        t_bin = np.stack([_pack_board(own0, opp0)], axis=0)

        idx = blend_teacher.TeacherContentIndex.build(c_bin, c_wld, c_pol, self.perms, self.inv_perms)
        out_wld, out_pol, stats = idx.lookup(t_bin)
        self.assertEqual((stats["exact_hits"], stats["d4_hits"], stats["unverified_teacher_rows"]), (0, 1, 0))
        np.testing.assert_allclose(out_wld[0], c_wld[0], atol=1e-6)
        np.testing.assert_allclose(out_pol[0], pol0.reshape(-1), atol=1e-6)

        # Unverified missing board MUST fail loudly
        own_x, opp_x = self._make_board([(1, 1)], [(12, 12)])
        with self.assertRaises(ValueError):
            idx.lookup(np.stack([_pack_board(own_x, opp_x)], axis=0))

        # Exact policy conflict (same board, same WLD, different policy) MUST fail!
        p1, p2 = np.zeros(225, dtype=np.float32), np.zeros(225, dtype=np.float32)
        p1[19], p2[20] = 1.0, 1.0
        with self.assertRaises(ValueError):
            blend_teacher.TeacherContentIndex.build(
                np.concatenate([t_bin, t_bin], axis=0),
                np.array([[0.5, 0.3, 0.2], [0.5, 0.3, 0.2]], dtype=np.float32),
                np.stack([p1, p2], axis=0),
                self.perms, self.inv_perms,
            )

        # D4 WLD conflict (same board rotated 90 deg, conflicting WLD) MUST fail!
        with self.assertRaises(ValueError):
            blend_teacher.TeacherContentIndex.build(
                np.concatenate([t_bin, c_bin], axis=0),
                np.array([[0.9, 0.05, 0.05], [0.1, 0.85, 0.05]], dtype=np.float32),
                np.stack([pol0.reshape(-1), _apply_d4_grid(pol0, sym_90).reshape(-1)], axis=0),
                self.perms, self.inv_perms,
            )


class TestOracleAndNnueBenchHardened(unittest.TestCase):
    def test_oracle_rejects_duplicate_ids_missing_stm_occupied_duplicate_and_empty_policy(self):
        # Restored coverage: load_unique_positions rejects duplicate IDs
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            tf.write(json.dumps({"id": "dup1", "bucket": "mid", "moves": ["7,7"]}) + "\n")
            tf.write(json.dumps({"id": "dup1", "bucket": "mid", "moves": ["7,8"]}) + "\n")
            dup_path = tf.name
        try:
            with self.assertRaises(ValueError):
                oracle_bench.load_unique_positions(dup_path)
        finally:
            os.unlink(dup_path)

        src = {"id": "p1", "bucket": "mid", "moves": ["7,7", "7,8"]}
        # Missing currentPlayer MUST fail
        with self.assertRaises(RuntimeError):
            oracle_bench.parse_oracle_response(
                src, {"id": "p1", "rootInfo": {"winrate": 0.5}, "moveInfos": [{"move": "H6", "visits": 10}]}
            )
        # Occupied move H8 (= 7,7!) MUST fail
        with self.assertRaises(ValueError):
            oracle_bench.parse_oracle_response(
                src, {"id": "p1", "rootInfo": {"currentPlayer": "B", "winrate": 0.5},
                      "moveInfos": [{"move": "H8", "visits": 10, "drawrate": 0.1}]}
            )
        # Duplicate move in moveInfos MUST fail
        with self.assertRaises(ValueError):
            oracle_bench.parse_oracle_response(
                src, {"id": "p1", "rootInfo": {"currentPlayer": "B", "winrate": 0.5},
                      "moveInfos": [
                          {"move": "H6", "visits": 5, "drawrate": 0.1},
                          {"move": "H6", "visits": 5, "drawrate": 0.1},
                      ]}
            )
        # Empty legal MCTS policy MUST fail
        with self.assertRaises(ValueError):
            oracle_bench.parse_oracle_response(
                src, {"id": "p1", "rootInfo": {"currentPlayer": "B", "winrate": 0.5}, "moveInfos": []}
            )
        # Invalid move Z9 with visits > 0 MUST NOT be silently skipped (closes Round 5 R5-06!)
        with self.assertRaises(ValueError):
            oracle_bench.parse_oracle_response(
                src, {"id": "p1", "rootInfo": {"currentPlayer": "B", "winrate": 0.5},
                      "moveInfos": [
                          {"move": "H6", "visits": 1, "drawrate": 0.1},
                          {"move": "Z9", "visits": 99, "drawrate": 0.1},
                      ]}
            )

    def test_nnue_bench_nonnegative_kl_and_strict_uci_validation(self):
        # Astra Round 3 negative-KL counterexamples must now be strictly >= 0.0!
        o_rows = [{
            "oracle_wdl_stm": [0.99998, 0.00002, 0.0],
            "oracle_mcts_policy": [["7,6", 0.5]],
            "is_only_move": False,
        }]
        preds = [{
            "cp": 500,
            "wdl": (1.0, 0.0, 0.0),
            "policy": [("7,6", 1.0)],
        }]
        res = nnue_bench.score_subset(o_rows, preds)
        self.assertGreaterEqual(res["wr_kl"], 0.0)
        self.assertGreaterEqual(res["wld_kl_3class"], 0.0)
        self.assertGreaterEqual(res["pol_kl_with_other"], 0.0)

        with tempfile.NamedTemporaryFile(suffix=".bin.lz4", delete=False) as tf:
            wpath = tf.name
        try:
            bad_cases = [
                # 1. Second row falling back to nnue 0 MUST fail
                (RuntimeError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 7,6:500\n"
                    "info eval cp 10 wdl 500 200 300 nnue 0\n"
                    "info policy nnue 0 7,6:500\n"
                ), [{"moves": ["7,7"]}, {"moves": ["7,8"]}]),
                # 2. nnue 10 MUST NOT pass as nnue 1
                (RuntimeError, (
                    "info eval cp 10 wdl 500 200 300 nnue 10\n"
                    "info policy nnue 10 7,6:500\n"
                ), [{"moves": ["7,7"]}]),
                # 3. Out-of-bounds policy coord, negative weight, empty policy, occupied move MUST fail
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 15,0:500\n"
                ), [{"moves": ["7,7"]}]),
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 7,6:-5\n"
                ), [{"moves": ["7,7"]}]),
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1\n"
                ), [{"moves": ["7,7"]}]),
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 7,7:500\n"
                ), [{"moves": ["7,7"]}]),
                # 4. Leading-zero occupied move ("07,7" vs "7,7"), pm > 1000, and garbage token MUST fail (closes Round 5 R5-06!)
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 7,7:1000\n"
                ), [{"moves": ["07,7"]}]),
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 7,6:1001\n"
                ), [{"moves": ["7,7"]}]),
                (ValueError, (
                    "info eval cp 10 wdl 500 200 300 nnue 1\n"
                    "info policy nnue 1 7,6:500 garbage\n"
                ), [{"moves": ["7,7"]}]),
            ]
            for exc_t, fake_stdout, pos_list in bad_cases:
                with mock.patch.object(nnue_bench.subprocess, "run") as m_run:
                    m_run.return_value = mock.Mock(stdout=fake_stdout)
                    with self.assertRaises(exc_t):
                        nnue_bench.probe_momoku_weight("momoku", wpath, pos_list)
        finally:
            os.unlink(wpath)


if __name__ == "__main__":
    unittest.main()
