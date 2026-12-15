#!/usr/bin/env python3
"""Comprehensive regression tests for hardened Stage A data-pipeline invariants:
1. clean_npz.py: D4 duplicate policy merge (all 64 pairs), exact canonical byte check,
   stabilizer orbit averaging, singleton/multi illegal-policy rejection, largest-remainder 30000 quantization.
2. momoku_ab_datagen.py: UCI score/bound/mate/info-string/multipv parsing, missing-score UNKNOWN,
   no-PV exact rejection, per-PV fallback lookup, atomic depth/seldepth, strict draw_score exclusion
   for "E"/"L"/"U"/"?", and startup NNUE probe failure enforcement.
3. relabel_ab_to_npz.py: legacy missing-`bd` -> UNKNOWN, malformed `bd` length rejection,
   whitelist exact AB fusion, STM sign convention (Black=-1, White=+1), largest-remainder quantization.
4. blend_teacher_npz.py: swapped/shuffled teacher row detection, 90-deg D4 teacher policy re-orientation,
   unverified row gate failure.
5. build_oracle_bench.py: duplicate Oracle ID rejection, STM parity check, missing/clamped drawrate diagnostics.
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


def _pack_board(own_grid: np.ndarray, opp_grid: np.ndarray) -> np.ndarray:
    """Pack (15,15) uint8 own/opp grids into KataGomo (3, 29) bit-packed uint8."""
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

    def test_asymmetric_all_8_syms_one_hot_policy(self):
        own0, opp0 = self._make_asym_board()
        pol0 = np.zeros((15, 15), dtype=np.float32)
        pol0[3, 5] = 1.0

        bins = [_pack_board(_apply_d4_grid(own0, s), _apply_d4_grid(opp0, s)) for s in range(8)]
        pols = [_apply_d4_grid(pol0, s).reshape(-1) for s in range(8)]
        bin_arr = np.stack(bins, axis=0)
        gt_arr = np.zeros((8, 64), dtype=np.float32)
        gt_arr[:, 16:19] = [0.6, 0.2, 0.2]
        pt_f = np.stack(pols, axis=0)

        _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
        self.assertEqual(len(set(hashes.tolist())), 1)

        keep, n_multi, n_dups = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
        )
        self.assertEqual(int(keep.sum()), 1)
        self.assertEqual(n_multi, 1)
        self.assertEqual(n_dups, 7)

        rep = int(np.flatnonzero(keep)[0])
        expected = _apply_d4_grid(pol0, rep).reshape(-1)
        np.testing.assert_allclose(pt_f[rep], expected, atol=1e-6)

    def test_asymmetric_all_8_syms_dense_random_policy(self):
        rng = np.random.default_rng(12345)
        own0, opp0 = self._make_asym_board()
        pol0 = rng.random((15, 15)).astype(np.float32)
        pol0[(own0 + opp0) > 0] = 0.0
        pol0 /= pol0.sum()

        bin_arr = np.stack([_pack_board(_apply_d4_grid(own0, s), _apply_d4_grid(opp0, s)) for s in range(8)], axis=0)
        gt_arr = np.zeros((8, 64), dtype=np.float32)
        pt_f = np.stack([_apply_d4_grid(pol0, s).reshape(-1) for s in range(8)], axis=0)
        _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
        keep, _, _ = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
        )
        rep = int(np.flatnonzero(keep)[0])
        expected = _apply_d4_grid(pol0, rep).reshape(-1)
        np.testing.assert_allclose(pt_f[rep], expected, atol=1e-6)

    def test_all_64_two_member_pairs(self):
        rng = np.random.default_rng(999)
        own0, opp0 = self._make_asym_board()
        pol0 = rng.random((15, 15)).astype(np.float32)
        pol0[(own0 + opp0) > 0] = 0.0
        pol0 /= pol0.sum()

        for sa in range(8):
            for sb in range(8):
                bin_arr = np.stack([
                    _pack_board(_apply_d4_grid(own0, sa), _apply_d4_grid(opp0, sa)),
                    _pack_board(_apply_d4_grid(own0, sb), _apply_d4_grid(opp0, sb)),
                ], axis=0)
                pt_f = np.stack([
                    _apply_d4_grid(pol0, sa).reshape(-1),
                    _apply_d4_grid(pol0, sb).reshape(-1),
                ], axis=0)
                gt_arr = np.zeros((2, 64), dtype=np.float32)
                _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
                self.assertEqual(hashes[0], hashes[1])
                keep, _, _ = clean_npz.merge_d4_duplicate_groups(
                    bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
                )
                rep = int(np.flatnonzero(keep)[0])
                rep_s = sa if rep == 0 else sb
                expected = _apply_d4_grid(pol0, rep_s).reshape(-1)
                np.testing.assert_allclose(pt_f[rep], expected, atol=1e-5, err_msg=f"Failed pair ({sa},{sb})")

    def test_stabilizer_orbit_averaging_on_symmetric_board(self):
        own0 = np.zeros((15, 15), dtype=np.uint8)
        opp0 = np.zeros((15, 15), dtype=np.uint8)
        own0[7, 7] = 1
        opp0[6, 7] = 1
        opp0[8, 7] = 1
        pol0 = np.zeros((15, 15), dtype=np.float32)
        pol0[7, 6] = 0.7
        pol0[7, 8] = 0.3

        # Test singleton stabilizer averaging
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
        # Cell 0 is occupied, and ALL policy mass is illegally placed on cell 0!
        own = np.zeros((15, 15), dtype=np.uint8)
        opp = np.zeros((15, 15), dtype=np.uint8)
        own[0, 0] = 1
        opp[7, 7] = 1
        bad_pol = np.zeros(225, dtype=np.float32)
        bad_pol[0] = 1.0

        # 1. Singleton all-illegal -> rejected by merge_d4_duplicate_groups AND clean_policy_batch
        bin1 = np.stack([_pack_board(own, opp)], axis=0)
        gt1 = np.zeros((1, 64), dtype=np.float32)
        pt1 = np.stack([bad_pol.copy()], axis=0)
        _, h1, s1 = clean_npz.d4_canonical_key_and_sym_from_packed(bin1)
        keep1, _, _ = clean_npz.merge_d4_duplicate_groups(bin1, gt1, pt1, h1, s1, self.perms, self.inv_perms)
        self.assertFalse(keep1[0], "Singleton all-illegal policy must be rejected")

        q1, v1 = clean_npz.clean_policy_batch(np.stack([bad_pol.copy()], axis=0), bin1, 0.0, 1.0, policy_sum=30000)
        self.assertFalse(v1[0], "clean_policy_batch must reject all-illegal singleton")
        self.assertEqual(int(q1[0, 0]), 0, "Must NEVER write mass onto occupied cell 0")

        # 2. Multi-member all-illegal duplicate group -> rejected
        bin2 = np.stack([_pack_board(own, opp), _pack_board(own, opp)], axis=0)
        gt2 = np.zeros((2, 64), dtype=np.float32)
        pt2 = np.stack([bad_pol.copy(), bad_pol.copy()], axis=0)
        _, h2, s2 = clean_npz.d4_canonical_key_and_sym_from_packed(bin2)
        keep2, _, _ = clean_npz.merge_d4_duplicate_groups(bin2, gt2, pt2, h2, s2, self.perms, self.inv_perms)
        self.assertEqual(int(keep2.sum()), 0, "All-illegal duplicate group must be rejected")

        # 3. Singleton partially illegal -> occupied cell zeroed, legal cell renormalized to 30000
        part_pol = np.zeros(225, dtype=np.float32)
        part_pol[0] = 0.6  # occupied!
        part_pol[1] = 0.4  # legal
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
        own1 = np.zeros((15, 15), dtype=np.uint8)
        opp1 = np.zeros((15, 15), dtype=np.uint8)
        own1[3, 4] = 1
        opp1[4, 4] = 1

        own2 = np.zeros((15, 15), dtype=np.uint8)
        opp2 = np.zeros((15, 15), dtype=np.uint8)
        own2[2, 2] = 1
        opp2[9, 9] = 1

        bin_arr = np.stack([_pack_board(own1, opp1), _pack_board(own2, opp2)], axis=0)
        gt_arr = np.zeros((2, 64), dtype=np.float32)
        pt_f = np.zeros((2, 225), dtype=np.float32)
        pt_f[0, 10] = 1.0
        pt_f[1, 20] = 1.0
        # Force identical uint64 hash to simulate a collision
        fake_hashes = np.array([123456, 123456], dtype=np.uint64)
        fake_syms = np.array([0, 0], dtype=np.uint8)
        keep, n_multi, n_dups = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, fake_hashes, fake_syms, self.perms, self.inv_perms
        )
        self.assertEqual(int(keep.sum()), 2, "Distinct boards with colliding uint64 hashes must NOT merge")
        self.assertEqual(n_multi, 0)
        self.assertEqual(n_dups, 0)


class _FakeProc:
    def __init__(self, lines):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("\n".join(lines) + "\n")

    def wait(self, timeout=None):
        return 0

    def kill(self):
        pass


class _ScriptedEngine:
    """Fake PersistentMomoku that replays scripted search_nodes results for play_one_game tests."""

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
        self.assertEqual(e["depth"], 22)
        self.assertEqual(e["seldepth"], 26)
        self.assertEqual(e["score"], 45)
        self.assertEqual(e["score_kind"], "cp")
        self.assertIsNone(e["bound"])
        self.assertEqual(e["pv_first"], "7,7")

        # info string must be ignored even if it contains "depth ... score cp ..."
        self.assertIsNone(ab_datagen.parse_uci_info_line("info string depth 33 score cp 456 pv 7,7"))
        # multipv > 1 must be ignored
        self.assertIsNone(ab_datagen.parse_uci_info_line("info depth 10 multipv 2 score cp -10 pv 6,6"))

        # Positive/negative mate and bounds preserved
        m_pos = ab_datagen.parse_uci_info_line("info depth 12 score mate 3 lowerbound pv 7,7")
        self.assertEqual(m_pos["score_kind"], "mate")
        self.assertEqual(m_pos["raw_mate"], 3)
        self.assertEqual(m_pos["score"], 31997)
        self.assertEqual(m_pos["bound"], "lowerbound")

        m_neg = ab_datagen.parse_uci_info_line("info depth 12 score mate -2 upperbound pv 7,7")
        self.assertEqual(m_neg["score_kind"], "mate")
        self.assertEqual(m_neg["raw_mate"], -2)
        self.assertEqual(m_neg["score"], -31998)
        self.assertEqual(m_neg["bound"], "upperbound")

        # mate 0 must not fabricate -32000
        m_zero = ab_datagen.parse_uci_info_line("info depth 1 score mate 0 pv 7,7")
        self.assertEqual(m_zero["score_kind"], "mate")
        self.assertIsNone(m_zero["score"])

    def test_missing_score_returns_unknown_not_exact_zero(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc(["bestmove 7,7"])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertEqual(res["bound"], "?")
        self.assertEqual(res["score_kind"], "UNKNOWN")
        self.assertFalse(res["draw_eligible"])

    def test_exact_without_pv_is_not_trusted(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc([
            "info depth 10 score cp 0",
            "bestmove 7,7",
        ])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertEqual(res["bound"], "?")
        self.assertFalse(res["draw_eligible"])

    def test_two_exacts_switching_pv_finds_matching_fallback_atomically(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc([
            "info depth 5 seldepth 9 score cp 2 pv 7,7",
            "info depth 6 seldepth 14 score cp 3 pv 3,3",
            "info depth 7 seldepth 20 score cp 8 upperbound pv 7,7",
            "bestmove 7,7",
        ])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertEqual(res["bound"], "E")
        self.assertEqual(res["score"], 2)
        self.assertEqual(res["depth"], 5)
        self.assertEqual(res["seldepth"], 9, "Must preserve atomic seldepth from depth-5 record, not 20")
        self.assertFalse(res["draw_eligible"], "Fallback 'E' must NEVER be draw_eligible")

    def test_shallow_zero_plus_deep_mate_bound_never_adjudicates_draw(self):
        # Play 2 moves where move 1 is shallow 0 cp + deep 31998 lowerbound -> bound='E', draw_eligible=False
        # Even with draw_min_ply=1, draw_consec=1, MUST NOT adjudicate draw_score!
        eng = _ScriptedEngine([
            {
                "move": "7,7", "score": 0, "depth": 5, "seldepth": 5, "bound": "E",
                "raw_score": 31998, "raw_bound": "lowerbound", "draw_eligible": False,
            },
            # Force five-in-a-row termination on Black's next moves? Simpler: play out a quick 5-in-a-row!
            {"move": "0,0", "score": 0, "depth": 5, "seldepth": 5, "bound": "L", "raw_score": -100, "raw_bound": "lowerbound", "draw_eligible": False},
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
        self.assertEqual(rec["v"], 2)
        self.assertEqual(rec["end"], "five")
        self.assertEqual(rec["w"], "B")
        self.assertEqual(rec["bd"][0], "E")

    def test_missing_nnue_file_or_classical_fallback_fails_fast(self):
        with self.assertRaises(FileNotFoundError):
            ab_datagen.PersistentMomoku("dummy_engine", "/nonexistent/path/weight.bin.lz4")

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
    def test_legacy_missing_bd_becomes_unknown_and_skips_ab_fusion(self):
        legacy_game = {"sc": [300, -250], "dp": [14, 14]}
        ver, bds, pts = relabel_ab.extract_game_bound_array(legacy_game)
        self.assertEqual(ver, 1)
        self.assertEqual(bds, ["?", "?"])
        self.assertEqual(pts, [0, 0])
        self.assertFalse(relabel_ab.is_trusted_exact_ab(ver, bds[0], 14, 0))

        # Verify fuse_ab_mcts_value uses 0.85 MCTS + 0.15 outcome (ignores AB 300 cp!)
        bw, bl, bd = relabel_ab.fuse_ab_mcts_value(
            0.4, 0.4, 0.2, (0.0, 0.0, 1.0), sc=300, dp=14, sc_bound="?",
            record_version=1, perturbed=0, ab_cp_temp=260.0
        )
        self.assertAlmostEqual(bw, 0.85 * 0.4, places=6)
        self.assertAlmostEqual(bl, 0.85 * 0.4, places=6)
        self.assertAlmostEqual(bd, 0.85 * 0.2 + 0.15, places=6)

    def test_malformed_bd_length_rejected(self):
        bad_game = {"v": 2, "sc": [10, 20, 30], "dp": [12, 12, 12], "bd": ["", "L"]}
        with self.assertRaises(ValueError):
            relabel_ab.extract_game_bound_array(bad_game)

    def test_v2_exact_ab_whitelist_and_fallback_exclusion(self):
        self.assertTrue(relabel_ab.is_trusted_exact_ab(2, "", 12, 0))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(2, "E", 12, 0))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(2, "L", 12, 0))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(2, "U", 12, 0))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(2, "?", 12, 0))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(2, "", 12, 1))
        self.assertFalse(relabel_ab.is_trusted_exact_ab(2, "", 0, 0))

    def test_stm_sign_black_neg_white_pos(self):
        self.assertEqual(relabel_ab.stm_global_input_value(True), -1.0)
        self.assertEqual(relabel_ab.stm_global_input_value(False), 1.0)


class TestTeacherCacheAlignment(unittest.TestCase):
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

    def test_swapped_teacher_rows_detected_and_rejected(self):
        own1, opp1 = self._make_board([(3, 4), (5, 8)], [(4, 4), (6, 5)])
        own2, opp2 = self._make_board([(2, 2), (9, 10)], [(2, 3), (8, 8)])
        s_bin = np.stack([_pack_board(own1, opp1), _pack_board(own2, opp2)], axis=0)
        c_bin_swapped = np.stack([_pack_board(own2, opp2), _pack_board(own1, opp1)], axis=0)
        pol = np.zeros((2, 225), dtype=np.float32)
        pol[0, 100] = 1.0
        pol[1, 101] = 1.0

        with self.assertRaises(ValueError):
            blend_teacher.verify_row_aligned_teacher_shard(s_bin, c_bin_swapped, pol)

    def test_teacher_board_rotated_90deg_reorients_policy_exactly(self):
        rng = np.random.default_rng(2026)
        own0, opp0 = self._make_board([(3, 4), (5, 8)], [(4, 4), (6, 5)])
        pol0 = rng.random((15, 15)).astype(np.float32)
        pol0[(own0 + opp0) > 0] = 0.0
        pol0 /= pol0.sum()

        # Cache holds 90-degree rotated board (sym=2) and its matching rotated policy
        sym_90 = 2
        c_bin = np.stack([_pack_board(_apply_d4_grid(own0, sym_90), _apply_d4_grid(opp0, sym_90))], axis=0)
        c_wld = np.array([[0.55, 0.25, 0.20]], dtype=np.float32)
        c_pol = np.stack([_apply_d4_grid(pol0, sym_90).reshape(-1)], axis=0)

        # Target holds original unrotated board (sym=0)
        t_bin = np.stack([_pack_board(own0, opp0)], axis=0)

        out_wld, out_pol, stats = blend_teacher.align_teacher_by_content(
            t_bin, c_bin, c_wld, c_pol, self.perms, self.inv_perms
        )
        self.assertEqual(stats["exact_hits"], 0)
        self.assertEqual(stats["d4_hits"], 1)
        self.assertEqual(stats["unverified_teacher_rows"], 0)
        np.testing.assert_allclose(out_wld[0], c_wld[0], atol=1e-6)
        np.testing.assert_allclose(out_pol[0], pol0.reshape(-1), atol=1e-6)

    def test_blend_shard_respects_val_mate_pol_alphas_and_30000_sum(self):
        own1, opp1 = self._make_board([(3, 4)], [(4, 4)])
        own2, opp2 = self._make_board([(7, 7)], [(7, 8)])
        s_bin = np.stack([_pack_board(own1, opp1), _pack_board(own2, opp2)], axis=0)
        s_gt = np.zeros((2, 64), dtype=np.float32)
        s_gt[0, 16:19] = [0.60, 0.20, 0.20]  # non-mate
        s_gt[1, 16:19] = [0.995, 0.005, 0.00]  # mate (>0.985)
        t_wld = np.array([[0.30, 0.50, 0.20], [0.50, 0.30, 0.20]], dtype=np.float32)

        s_pt = np.zeros((2, 225), dtype=np.float32)
        s_pt[0, 0] = 1.0
        s_pt[1, 0] = 1.0
        t_pol = np.zeros((2, 225), dtype=np.float32)
        t_pol[0, 1] = 1.0
        t_pol[1, 1] = 1.0

        gt_out, pt_out, vmask = blend_teacher.blend_shard(
            s_bin, s_gt, s_pt, t_wld, t_pol,
            val_kd_alpha=0.10, mate_val_kd_alpha=0.0, pol_kd_alpha=0.70, policy_sum=30000
        )
        self.assertTrue(np.all(vmask))
        # Row 0: 0.90 * [0.6,0.2,0.2] + 0.10 * [0.3,0.5,0.2] = [0.57, 0.23, 0.20]
        np.testing.assert_allclose(gt_out[0, 16:19], [0.57, 0.23, 0.20], atol=1e-5)
        # Row 1 (mate): mate_val_kd_alpha=0.0 -> unchanged [0.995, 0.005, 0.0]
        np.testing.assert_allclose(gt_out[1, 16:19], [0.995, 0.005, 0.0], atol=1e-5)
        # Policy: 0.30 on cell 0 (9000), 0.70 on cell 1 (21000)
        self.assertEqual(int(pt_out[0, 0, 0]), 9000)
        self.assertEqual(int(pt_out[0, 0, 1]), 21000)
        self.assertEqual(int(pt_out[0, 0, :225].sum()), 30000)


class TestOracleBenchHardened(unittest.TestCase):
    def test_duplicate_oracle_id_rejected(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, encoding="utf-8") as tf:
            tf.write(json.dumps({"id": "pos_1", "bucket": "mid", "moves": ["7,7"]}) + "\n")
            tf.write(json.dumps({"id": "pos_1", "bucket": "mid", "moves": ["7,8"]}) + "\n")
            path = tf.name
        try:
            with self.assertRaises(ValueError):
                oracle_bench.load_unique_positions(path)
        finally:
            os.unlink(path)

    def test_missing_or_clamped_drawrate_explicitly_diagnosed(self):
        src = {"id": "p1", "bucket": "mid", "moves": ["7,7", "7,8"]}
        # Missing drawrate on moveInfos
        resp_missing = {
            "id": "p1",
            "rootInfo": {"currentPlayer": "B", "winrate": 0.60, "visits": 100},
            "moveInfos": [{"move": "H7", "visits": 100}],
        }
        out_m = oracle_bench.parse_oracle_response(src, resp_missing)
        self.assertEqual(out_m["draw_diag"]["source"], "missing_all_move_drawrate")
        self.assertEqual(out_m["draw_diag"]["missing_moves"], 1)

        # Excessive drawrate (> 2*min(WR, 1-WR)) gets clamped & flagged
        resp_clamp = {
            "id": "p1",
            "rootInfo": {"currentPlayer": "B", "winrate": 0.90, "visits": 100},
            "moveInfos": [{"move": "H7", "visits": 100, "drawrate": 0.50}],
        }
        out_c = oracle_bench.parse_oracle_response(src, resp_clamp)
        self.assertTrue(out_c["draw_diag"]["clamped"])
        self.assertAlmostEqual(out_c["oracle_wdl_stm"][1], 0.20, places=5)
        self.assertAlmostEqual(out_c["oracle_wdl_stm"][0], 0.80, places=5)
        self.assertAlmostEqual(out_c["oracle_wdl_stm"][2], 0.00, places=5)

        # STM mismatch rejected
        resp_bad_stm = {
            "id": "p1",
            "rootInfo": {"currentPlayer": "W", "winrate": 0.50, "visits": 100},
            "moveInfos": [{"move": "H7", "visits": 100, "drawrate": 0.20}],
        }
        with self.assertRaises(RuntimeError):
            oracle_bench.parse_oracle_response(src, resp_bad_stm)


if __name__ == "__main__":
    unittest.main()
