#!/usr/bin/env python3
"""Regression tests for P0 data-pipeline bugfixes:
1. clean_npz.py D4 duplicate policy merge permutation direction (90°/270° & all 64 pairs) + zero illegal mass.
2. momoku_ab_datagen.py UCI aspiration lowerbound/upperbound score handling & draw adjudication safety.
"""

import importlib.util
import io
import pathlib
import sys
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


class TestCleanNpzD4Merge(unittest.TestCase):
    def setUp(self):
        self.perms, self.inv_perms = clean_npz._build_d4_tables()

    def _make_asym_board(self):
        # Strictly asymmetric 4-stone board (trivial stabilizer subgroup)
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
        pol0[3, 5] = 1.0  # empty cell adjacent to (3,4)

        bins, pols = [], []
        for s in range(8):
            bins.append(_pack_board(_apply_d4_grid(own0, s), _apply_d4_grid(opp0, s)))
            pols.append(_apply_d4_grid(pol0, s).reshape(-1))

        bin_arr = np.stack(bins, axis=0)
        gt_arr = np.zeros((8, 64), dtype=np.float32)
        gt_arr[:, 16:19] = [0.6, 0.2, 0.2]
        pt_f = np.stack(pols, axis=0)

        _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
        self.assertEqual(len(set(hashes.tolist())), 1, "All 8 D4 symmetries must hash identically")

        keep, n_multi, n_dups = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
        )
        self.assertEqual(int(keep.sum()), 1)
        self.assertEqual(n_multi, 1)
        self.assertEqual(n_dups, 7)

        rep = int(np.flatnonzero(keep)[0])
        # Expected policy in rep's exact orientation is _apply_d4_grid(pol0, rep)
        expected = _apply_d4_grid(pol0, rep).reshape(-1)
        np.testing.assert_allclose(pt_f[rep], expected, atol=1e-6)

    def test_asymmetric_all_8_syms_dense_random_policy(self):
        rng = np.random.default_rng(12345)
        own0, opp0 = self._make_asym_board()
        pol0 = rng.random((15, 15)).astype(np.float32)
        pol0[(own0 + opp0) > 0] = 0.0
        pol0 /= pol0.sum()

        bins, pols = [], []
        for s in range(8):
            bins.append(_pack_board(_apply_d4_grid(own0, s), _apply_d4_grid(opp0, s)))
            pols.append(_apply_d4_grid(pol0, s).reshape(-1))

        bin_arr = np.stack(bins, axis=0)
        gt_arr = np.zeros((8, 64), dtype=np.float32)
        pt_f = np.stack(pols, axis=0)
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

    def test_symmetric_board_zero_illegal_occupied_mass(self):
        # Center-symmetric board (non-trivial stabilizer)
        own0 = np.zeros((15, 15), dtype=np.uint8)
        opp0 = np.zeros((15, 15), dtype=np.uint8)
        own0[7, 7] = 1
        opp0[6, 7] = 1
        opp0[8, 7] = 1
        pol0 = np.zeros((15, 15), dtype=np.float32)
        pol0[7, 6] = 0.7
        pol0[7, 8] = 0.3

        bins = [_pack_board(_apply_d4_grid(own0, s), _apply_d4_grid(opp0, s)) for s in range(8)]
        pols = [_apply_d4_grid(pol0, s).reshape(-1) for s in range(8)]
        bin_arr = np.stack(bins, axis=0)
        gt_arr = np.zeros((8, 64), dtype=np.float32)
        pt_f = np.stack(pols, axis=0)
        _, hashes, syms = clean_npz.d4_canonical_key_and_sym_from_packed(bin_arr)
        keep, _, _ = clean_npz.merge_d4_duplicate_groups(
            bin_arr, gt_arr, pt_f, hashes, syms, self.perms, self.inv_perms
        )
        rep = int(np.flatnonzero(keep)[0])
        occ = np.unpackbits(bin_arr[rep, 1, :] | bin_arr[rep, 2, :], bitorder="big")[:225].astype(bool)
        self.assertEqual(float(pt_f[rep][occ].sum()), 0.0)
        self.assertAlmostEqual(float(pt_f[rep].sum()), 1.0, places=5)


class _FakeProc:
    def __init__(self, lines):
        self.stdin = io.StringIO()
        self.stdout = io.StringIO("\n".join(lines) + "\n")


class TestAbDatagenBounds(unittest.TestCase):
    def test_parse_uci_info_line_exact_and_bounds(self):
        e = ab_datagen.parse_uci_info_line("info depth 22 seldepth 26 score cp 45 nodes 30000 pv 7,7 8,8")
        self.assertEqual(e["depth"], 22)
        self.assertEqual(e["seldepth"], 26)
        self.assertEqual(e["score"], 45)
        self.assertIsNone(e["bound"])
        self.assertEqual(e["pv_first"], "7,7")

        lb = ab_datagen.parse_uci_info_line("info depth 24 seldepth 28 score cp -9 lowerbound nodes 50000 pv 7,7")
        self.assertEqual(lb["score"], -9)
        self.assertEqual(lb["bound"], "lowerbound")
        self.assertEqual(lb["pv_first"], "7,7")

        ub = ab_datagen.parse_uci_info_line("info depth 24 score cp 120 upperbound pv 6,6")
        self.assertEqual(ub["score"], 120)
        self.assertEqual(ub["bound"], "upperbound")
        self.assertEqual(ub["pv_first"], "6,6")

    def test_search_nodes_prefers_last_exact_matching_bestmove(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc([
            "info depth 20 seldepth 22 score cp 62 pv 7,7 8,8",
            "info depth 22 seldepth 25 score cp -9 lowerbound pv 7,7 8,8",
            "bestmove 7,7",
        ])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertEqual(res["move"], "7,7")
        self.assertEqual(res["score"], 62)
        self.assertEqual(res["depth"], 20)
        self.assertEqual(res["bound"], "E")
        self.assertEqual(res["raw_score"], -9)
        self.assertEqual(res["raw_bound"], "lowerbound")

    def test_search_nodes_flags_unresolved_bound_when_pv_changed(self):
        eng = object.__new__(ab_datagen.PersistentMomoku)
        eng.proc = _FakeProc([
            "info depth 20 score cp 62 pv 6,6 8,8",
            "info depth 22 score cp 140 lowerbound pv 7,7 8,8",
            "bestmove 7,7",
        ])
        res = eng.search_nodes(["7,8"], 50000)
        self.assertEqual(res["move"], "7,7")
        self.assertEqual(res["score"], 140)
        self.assertEqual(res["bound"], "L")


if __name__ == "__main__":
    unittest.main()
