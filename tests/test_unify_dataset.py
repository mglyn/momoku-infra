#!/usr/bin/env python3
"""Comprehensive unit & integration tests for `datagen/unify_dataset.py`.

Covers:
  1. All 4 source harmonization modes (`mcts`, `ab_fast`, `ab_legacy_relabel`, `preblended`),
     exact numerical Value & Policy formulas, AB mate policy injection & occupied-cell guard,
     and legacy mate recovery (heuristic + raw_ab_dir `.jsonl.gz` + partial raw_ab_dir fallback).
  2. Exact 58-byte canonical D4 board dedup across MCTS 39-col zero-STM and AB 19-col STM shards
     (P0-1) + policy & board plane alignment across all 64 D4 rotation/reflection pairs.
  3. Streaming `teacher_mode="paired_shard"` with real `teacher_b24_8sym` schema
     (`teacher_val` float32 + `teacher_pol` float16), embedded-board mismatch rejection, and
     opt-in `teacher_mode="content_index"` (P0-2).
  4. Compact `BUCKET_DTYPE.itemsize <= 560` bytes, `--temp-dir`, vectorized Pass 1/Pass 2,
     and multi-bucket/multi-worker bit-identical equivalence (P0-3).
  5. Exact-mate priority merging (proven mate never diluted by non-mate) & mate-sign conflict
     accounting and priority resolution.
  6. Held-out opening book D4 leakage exclusion (including rotated/reflected matches) verified
     inside bucket workers (P1-2).
  7. Long-draw endgame tail filter (`stones > min_stones & |W-L| < max_margin & not mate`).
  8. YAML/JSON config parsing, CLI execution, balance warning flag, strict output validation,
     symmetric stabilizer averaging, and end-to-end loading with `GpuKatagoTensorDataset`.
"""

from __future__ import annotations

import gzip
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TRAINER_DIR = ROOT / "training" / "trainer"
if str(TRAINER_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINER_DIR))

try:
    import torch
except ImportError:  # pragma: no cover - optional in minimal local Python envs
    torch = None

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, str(ROOT / rel_path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


clean_npz = _load_module("clean_npz", "katagomo/scripts/clean_npz.py")
unify = _load_module("unify_dataset", "datagen/unify_dataset.py")


def _pack_board(own_grid: np.ndarray, opp_grid: np.ndarray) -> np.ndarray:
    on_board = np.ones(225, dtype=np.uint8)
    planes = np.stack([on_board, own_grid.reshape(-1), opp_grid.reshape(-1)], axis=0)
    return np.packbits(planes, axis=1, bitorder="big")


def _apply_d4_grid(grid: np.ndarray, sym_idx: int) -> np.ndarray:
    k = sym_idx // 2
    flip = (sym_idx % 2) == 1
    out = np.rot90(grid, k)
    if flip:
        out = np.fliplr(out)
    return out.copy()


def _make_asym_board(seed: int = 0, n_own: int = 3, n_opp: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 1000)
    cells = rng.choice(225, size=n_own + n_opp, replace=False)
    own = np.zeros(225, dtype=np.uint8)
    opp = np.zeros(225, dtype=np.uint8)
    own[cells[:n_own]] = 1
    opp[cells[n_own:]] = 1
    return own.reshape(15, 15), opp.reshape(15, 15)


def _write_katago_shard(
    path: str,
    bins: np.ndarray,
    stms: np.ndarray,
    td0_wlds: np.ndarray,
    td4_wlds: np.ndarray,
    pols_f: np.ndarray,
    *,
    gi_cols: int = 19,
    quantize_sum: int = 30000,
) -> None:
    n = len(bins)
    if gi_cols == 1:
        gi = stms.reshape(n, 1).astype(np.int8)
    else:
        gi = np.zeros((n, gi_cols), dtype=np.float32)
        gi[:, 5] = stms.astype(np.float32)
    gt = np.zeros((n, 64), dtype=np.float32)
    gt[:, 0:3] = td0_wlds
    gt[:, 16:19] = td4_wlds
    gt[:, 25] = 1.0
    gt[:, 26] = 1.0
    pt = np.zeros((n, 2, 226), dtype=np.int16)
    for i in range(n):
        own_i, opp_i = clean_npz.unpack_own_opp(bins[i])
        occ_i = (own_i | opp_i).astype(bool)
        q, ok = clean_npz.quantize_policy_largest_remainder(pols_f[i], occ_i, target_sum=quantize_sum)
        assert ok, f"Failed to quantize test policy at row {i}"
        pt[i, 0, :225] = q
    np.savez_compressed(
        path,
        binaryInputNCHWPacked=bins,
        globalInputNC=gi,
        globalTargetsNC=gt,
        policyTargetsNCMove=pt,
    )


def _write_teacher_cache(
    path: str,
    bins: np.ndarray | None,
    wlds: np.ndarray,
    pols: np.ndarray,
    *,
    val_key: str = "teacher_wld",
    pol_dtype=np.float32,
) -> None:
    payload = {
        val_key: wlds.astype(np.float32),
        "teacher_pol": pols.astype(pol_dtype),
    }
    if bins is not None:
        payload["binaryInputNCHWPacked"] = bins.astype(np.uint8)
    np.savez_compressed(path, **payload)


def _load_all_unified_rows(out_dir: str) -> dict[bytes, tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Load every emitted shard in `out_dir` into a dict keyed by exact 58-byte canonical board."""
    rows: dict[bytes, tuple[int, np.ndarray, np.ndarray, np.ndarray]] = {}
    shards = sorted(f for f in os.listdir(out_dir) if f.endswith(".npz"))
    for fn in shards:
        with np.load(os.path.join(out_dir, fn), allow_pickle=False) as d:
            bn = d["binaryInputNCHWPacked"]
            gi = d["globalInputNC"]
            gt = d["globalTargetsNC"]
            pt = d["policyTargetsNCMove"]
            for i in range(len(bn)):
                k = bn[i, 1:3].tobytes()
                assert k not in rows, f"Duplicate canonical key in unified output {fn} row {i}"
                rows[k] = (
                    int(gi[i, 0]),
                    gt[i, 0:3].copy(),
                    gt[i, 16:19].copy(),
                    pt[i, 0, :225].copy(),
                )
    return rows


def _canonical_key_for_board(own_grid: np.ndarray, opp_grid: np.ndarray, inv_perms) -> tuple[bytes, int]:
    b3 = _pack_board(own_grid, opp_grid)[None, :, :]
    cb, _, _, syms = unify.canonicalize_boards_and_policies(
        b3, np.ones((1, 225), dtype=np.float32) / 225.0, inv_perms
    )
    return cb[0].tobytes(), int(syms[0])


class TestUnifyDatasetPipeline(unittest.TestCase):
    def setUp(self):
        self.perms, self.inv_perms = clean_npz._build_d4_tables()

    def test_bucket_dtype_compact_size(self):
        """P0-3: BUCKET_DTYPE must be <= 560 bytes/row (uint16 policy scaled to 60000)."""
        self.assertLessEqual(unify.BUCKET_DTYPE.itemsize, 560)
        self.assertEqual(unify.BUCKET_DTYPE.itemsize, 552)

    def test_p0_1_mcts_39col_zero_stm_merges_with_ab_19col_stm_and_emits_plus1(self):
        """P0-1: MCTS 39-col all-zero col5 and AB 19-col col5=+1 on same Black-to-move board MUST merge with stm=+1."""
        # Black-to-move position: own_cnt == opp_cnt == 4
        own_b, opp_b = _make_asym_board(501, 4, 4)
        # White-to-move position: own_cnt (3) != opp_cnt (4) -> MCTS zero col5 must derive stm=-1
        own_w, opp_w = _make_asym_board(502, 3, 4)

        sym_rot = 2  # 90-degree rotation for cross-batch duplicate
        occ_b = (own_b | opp_b).reshape(-1).astype(bool)
        occ_w = (own_w | opp_w).reshape(-1).astype(bool)
        eb = np.flatnonzero(~occ_b)
        ew = np.flatnonzero(~occ_w)

        with tempfile.TemporaryDirectory() as tmp:
            mcts_src = os.path.join(tmp, "mcts_src")
            mcts_tea = os.path.join(tmp, "mcts_tea")
            ab_src = os.path.join(tmp, "ab_src")
            ab_meta = os.path.join(tmp, "ab_meta.npz")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(mcts_src)
            os.makedirs(mcts_tea)
            os.makedirs(ab_src)

            # MCTS shard: 39-col globalInputNC with col5 == 0.0 for EVERY row!
            bins_m = np.stack([_pack_board(own_b, opp_b), _pack_board(own_w, opp_w)], axis=0)
            stms_zero = np.zeros(2, dtype=np.float32)
            wld_m = np.array([[0.60, 0.30, 0.10], [0.40, 0.50, 0.10]], dtype=np.float32)
            pol_m = np.zeros((2, 225), dtype=np.float32)
            pol_m[0, eb[0]] = 1.0
            pol_m[1, ew[0]] = 1.0
            _write_katago_shard(
                os.path.join(mcts_src, "s0.npz"), bins_m, stms_zero, wld_m, wld_m, pol_m, gi_cols=39
            )
            _write_teacher_cache(
                os.path.join(mcts_tea, "s0.npz"), None, wld_m, pol_m, val_key="teacher_val", pol_dtype=np.float16
            )

            # AB shard: 19-col globalInputNC with col5 == +1.0 for rotated copy of own_b/opp_b!
            own_b_rot = _apply_d4_grid(own_b, sym_rot)
            opp_b_rot = _apply_d4_grid(opp_b, sym_rot)
            pol_b_grid = np.zeros((15, 15), dtype=np.float32)
            pol_b_grid.reshape(-1)[eb[1]] = 1.0
            pol_ab = _apply_d4_grid(pol_b_grid, sym_rot).reshape(1, 225)
            wld_ab = np.array([[0.40, 0.50, 0.10]], dtype=np.float32)
            _write_katago_shard(
                os.path.join(ab_src, "a0.npz"),
                _pack_board(own_b_rot, opp_b_rot)[None, :, :],
                np.array([1.0], dtype=np.float32),
                wld_ab,
                wld_ab,
                pol_ab,
                gi_cols=19,
            )
            np.savez_compressed(
                ab_meta,
                ab_sc=np.array([0], dtype=np.int32),
                ab_exact=np.array([0], dtype=np.int8),
                ab_pt=np.array([0], dtype=np.int8),
                ply=np.array([8], dtype=np.int16),
            )

            cfg = unify.UnifyConfig(
                output_dir=out_dir,
                sources=[
                    unify.SourceSpec(name="mcts", kind="mcts", src_dir=mcts_src, teacher_dir=mcts_tea),
                    unify.SourceSpec(name="ab", kind="ab_fast", src_dir=ab_src, meta_npz=ab_meta),
                ],
                num_buckets=4,
                workers=2,
                stabilizer_avg=False,
            )
            man = unify.unify_dataset(cfg)
            self.assertEqual(man["totals"]["raw_rows"], 3)
            self.assertEqual(man["totals"]["total_unique_kept"], 2)
            self.assertEqual(man["totals"]["cross_source_d4_merges"], 1)

            rows = _load_all_unified_rows(out_dir)
            kb, sym_b = _canonical_key_for_board(own_b, opp_b, self.inv_perms)
            kw, _ = _canonical_key_for_board(own_w, opp_w, self.inv_perms)

            stm_b_got, _, wld_b_got, pol_b_got = rows[kb]
            stm_w_got, _, _, _ = rows[kw]
            self.assertEqual(stm_b_got, 1)
            self.assertEqual(stm_w_got, -1)
            # Merged policy has 50% on eb[0] and 50% on eb[1]
            self.assertEqual(int(pol_b_got[self.perms[sym_b][eb[0]]]), 15000)
            self.assertEqual(int(pol_b_got[self.perms[sym_b][eb[1]]]), 15000)
            np.testing.assert_allclose(wld_b_got, 0.5 * (wld_m[0] + wld_ab[0]), atol=1e-5)

    def test_p0_2_paired_shard_teacher_val_fp16_board_mismatch_and_content_index(self):
        """P0-2: Test paired_shard (teacher_val f32 + teacher_pol f16), embedded-board mismatch, and content_index."""
        own0, opp0 = _make_asym_board(601, 4, 4)
        own1, opp1 = _make_asym_board(602, 5, 4)
        bins = np.stack([_pack_board(own0, opp0), _pack_board(own1, opp1)], axis=0)
        stms = np.array([1, -1], dtype=np.int8)
        wld_s = np.array([[0.60, 0.30, 0.10], [0.40, 0.50, 0.10]], dtype=np.float32)
        wld_t = np.array([[0.20, 0.50, 0.30], [0.70, 0.20, 0.10]], dtype=np.float32)
        pol_s = np.zeros((2, 225), dtype=np.float32)
        pol_t = np.zeros((2, 225), dtype=np.float32)
        for i, (o, p) in enumerate(((own0, opp0), (own1, opp1))):
            e = np.flatnonzero(~(o | p).reshape(-1).astype(bool))
            pol_s[i, e[0]] = 1.0
            pol_t[i, e[1]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "src")
            tea_fp16_dir = os.path.join(tmp, "tea_fp16")
            tea_bad_dir = os.path.join(tmp, "tea_bad")
            tea_ci_dir = os.path.join(tmp, "tea_ci")
            os.makedirs(src_dir)
            os.makedirs(tea_fp16_dir)
            os.makedirs(tea_bad_dir)
            os.makedirs(tea_ci_dir)

            _write_katago_shard(os.path.join(src_dir, "clean_0000.npz"), bins, stms, wld_s, wld_s, pol_s)

            # (a) Real teacher_b24_8sym schema: teacher_val float32 + teacher_pol float16, no embedded board
            _write_teacher_cache(
                os.path.join(tea_fp16_dir, "clean_0000.npz"),
                None,
                wld_t,
                pol_t,
                val_key="teacher_val",
                pol_dtype=np.float16,
            )
            out_a = os.path.join(tmp, "out_paired")
            man_a = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_a,
                    sources=[
                        unify.SourceSpec(
                            name="mcts_paired",
                            kind="mcts",
                            src_dir=src_dir,
                            teacher_dir=tea_fp16_dir,
                            teacher_mode="paired_shard",
                        )
                    ],
                    num_buckets=2,
                    stabilizer_avg=False,
                )
            )
            self.assertEqual(man_a["totals"]["total_unique_kept"], 2)
            self.assertEqual(man_a["sources"]["mcts_paired"]["teacher_mode"], "paired_shard")
            self.assertEqual(man_a["sources"]["mcts_paired"]["details"]["teacher_paired_rows"], 2)
            rows_a = _load_all_unified_rows(out_a)
            k0, _ = _canonical_key_for_board(own0, opp0, self.inv_perms)
            np.testing.assert_allclose(rows_a[k0][2], 0.60 * wld_t[0] + 0.40 * wld_s[0], atol=1e-4)

            # (b) Embedded-board mismatch in paired_shard mode MUST raise ValueError!
            swapped_bins = bins[::-1].copy()
            _write_teacher_cache(
                os.path.join(tea_bad_dir, "clean_0000.npz"),
                swapped_bins,
                wld_t,
                pol_t,
                val_key="teacher_val",
                pol_dtype=np.float16,
            )
            with self.assertRaisesRegex(ValueError, "embedded board planes mismatch"):
                unify.unify_dataset(
                    unify.UnifyConfig(
                        output_dir=os.path.join(tmp, "out_bad"),
                        sources=[
                            unify.SourceSpec(
                                name="mcts_bad",
                                kind="mcts",
                                src_dir=src_dir,
                                teacher_dir=tea_bad_dir,
                                teacher_mode="paired_shard",
                            )
                        ],
                        num_buckets=1,
                    )
                )

            # (c) Opt-in teacher_mode="content_index" with different basename & reversed row order + teacher_val!
            _write_teacher_cache(
                os.path.join(tea_ci_dir, "renamed_cache.npz"),
                bins[::-1],
                wld_t[::-1],
                pol_t[::-1],
                val_key="teacher_val",
                pol_dtype=np.float16,
            )
            out_c = os.path.join(tmp, "out_ci")
            man_c = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_c,
                    sources=[
                        unify.SourceSpec(
                            name="mcts_ci",
                            kind="mcts",
                            src_dir=src_dir,
                            teacher_dir=tea_ci_dir,
                            teacher_mode="content_index",
                        )
                    ],
                    num_buckets=2,
                    stabilizer_avg=False,
                )
            )
            self.assertEqual(man_c["totals"]["total_unique_kept"], 2)
            self.assertEqual(man_c["sources"]["mcts_ci"]["teacher_mode"], "content_index")
            rows_c = _load_all_unified_rows(out_c)
            np.testing.assert_allclose(rows_c[k0][2], rows_a[k0][2], atol=1e-4)

    def test_mcts_harmonization_formulas_normal_and_mate(self):
        """Verify MCTS normal (0.60*b24 + 0.40*search), mate (0.15*b24 + 0.85*search), and 0.70/0.30 policy."""
        own0, opp0 = _make_asym_board(1, 4, 4)
        own1, opp1 = _make_asym_board(2, 5, 4)
        bins = np.stack([_pack_board(own0, opp0), _pack_board(own1, opp1)], axis=0)
        stms = np.array([-1, 1], dtype=np.int8)

        td0 = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
        s_wld = np.array([[0.60, 0.30, 0.10], [0.995, 0.005, 0.000]], dtype=np.float32)
        t_wld = np.array([[0.20, 0.50, 0.30], [0.40, 0.40, 0.20]], dtype=np.float32)

        occ0 = (own0 | opp0).reshape(-1).astype(bool)
        occ1 = (own1 | opp1).reshape(-1).astype(bool)
        empty0 = np.flatnonzero(~occ0)
        empty1 = np.flatnonzero(~occ1)

        s_pol = np.zeros((2, 225), dtype=np.float32)
        t_pol = np.zeros((2, 225), dtype=np.float32)
        s_pol[0, empty0[0]] = 1.0
        t_pol[0, empty0[1]] = 1.0
        s_pol[1, empty1[0]] = 1.0
        t_pol[1, empty1[1]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "mcts_src")
            tea_dir = os.path.join(tmp, "mcts_tea")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(src_dir)
            os.makedirs(tea_dir)

            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, td0, s_wld, s_pol)
            _write_teacher_cache(os.path.join(tea_dir, "s0.npz"), bins, t_wld, t_pol)

            cfg = unify.UnifyConfig(
                output_dir=out_dir,
                sources=[unify.SourceSpec(name="mcts_v5", kind="mcts", src_dir=src_dir, teacher_dir=tea_dir)],
                num_buckets=2,
                stabilizer_avg=False,
            )
            man = unify.unify_dataset(cfg)
            self.assertEqual(man["totals"]["total_unique_kept"], 2)
            self.assertEqual(man["totals"]["exact_mate_kept"], 1)
            self.assertEqual(man["sources"]["mcts_v5"]["details"]["mcts_exact_mate_rows"], 1)
            self.assertEqual(man["sources"]["mcts_v5"]["details"]["mcts_normal_rows"], 1)

            rows = _load_all_unified_rows(out_dir)

            k0, sym0 = _canonical_key_for_board(own0, opp0, self.inv_perms)
            _, _, got_wld0, got_pol0 = rows[k0]
            exp_wld0 = 0.60 * t_wld[0] + 0.40 * s_wld[0]
            np.testing.assert_allclose(got_wld0, exp_wld0, atol=1e-5)
            self.assertEqual(int(got_pol0[self.perms[sym0][empty0[0]]]), 9000)
            self.assertEqual(int(got_pol0[self.perms[sym0][empty0[1]]]), 21000)
            self.assertEqual(int(got_pol0.sum()), 30000)

            k1, sym1 = _canonical_key_for_board(own1, opp1, self.inv_perms)
            _, _, got_wld1, got_pol1 = rows[k1]
            exp_wld1 = 0.15 * t_wld[1] + 0.85 * s_wld[1]
            np.testing.assert_allclose(got_wld1, exp_wld1, atol=1e-5)
            self.assertEqual(int(got_pol1[self.perms[sym1][empty1[0]]]), 9000)
            self.assertEqual(int(got_pol1[self.perms[sym1][empty1[1]]]), 21000)

    def test_ab_fast_harmonization_exact_mate_policy_injection_occupied_guard_and_nonmate(self):
        """Verify all 3 ab_fast branches + winning-only ab_move injection + occupied guard."""
        own0, opp0 = _make_asym_board(10, 4, 4)
        own1, opp1 = _make_asym_board(11, 4, 4)
        own2, opp2 = _make_asym_board(12, 4, 4)
        own3, opp3 = _make_asym_board(13, 4, 4)
        own4, opp4 = _make_asym_board(14, 4, 4)
        bins = np.stack([
            _pack_board(own0, opp0),
            _pack_board(own1, opp1),
            _pack_board(own2, opp2),
            _pack_board(own3, opp3),
            _pack_board(own4, opp4),
        ], axis=0)
        stms = np.array([1, 1, 1, 1, 1], dtype=np.int8)

        b24_wld = np.array([
            [0.40, 0.40, 0.20],
            [0.35, 0.45, 0.20],
            [0.70, 0.20, 0.10],
            [0.50, 0.30, 0.20],
            [0.30, 0.50, 0.20],
        ], dtype=np.float32)
        outcomes = np.array([
            [1.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.float32)

        occs = [
            (o | p).reshape(-1).astype(bool)
            for o, p in ((own0, opp0), (own1, opp1), (own2, opp2), (own3, opp3), (own4, opp4))
        ]
        empties = [np.flatnonzero(~oc) for oc in occs]
        occ_cells_1 = np.flatnonzero(occs[1])

        b24_pol = np.zeros((5, 225), dtype=np.float32)
        for i in range(5):
            b24_pol[i, empties[i][0]] = 0.80
            b24_pol[i, empties[i][1]] = 0.20

        legal_win_mv = int(empties[0][2])
        occupied_win_mv = int(occ_cells_1[0])
        legal_loss_mv = int(empties[2][2])

        # Row 0: winning mate + legal move -> inject
        # Row 1: winning mate + occupied move -> skip (occupied guard)
        # Row 2: losing mate + legal move -> skip (winning-mate-only policy injection!)
        # Row 3: exact non-mate
        # Row 4: non-exact
        ab_sc = np.array([29990, 28000, -25000, 260, 29999], dtype=np.int32)
        ab_exact = np.array([1, 1, 1, 1, 0], dtype=np.int8)
        ab_move = np.array(
            [legal_win_mv, occupied_win_mv, legal_loss_mv, int(empties[3][2]), int(empties[4][2])],
            dtype=np.int32,
        )
        ply = np.array([8, 8, 8, 8, 8], dtype=np.int16)

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "ab_src")
            meta_path = os.path.join(tmp, "ab_meta.npz")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(src_dir)

            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, outcomes, b24_wld, b24_pol)
            np.savez_compressed(meta_path, ab_sc=ab_sc, ab_exact=ab_exact, ab_move=ab_move, ply=ply)

            cfg = unify.UnifyConfig(
                output_dir=out_dir,
                sources=[unify.SourceSpec(name="ab_fast", kind="ab_fast", src_dir=src_dir, meta_npz=meta_path)],
                num_buckets=2,
                stabilizer_avg=False,
            )
            man = unify.unify_dataset(cfg)
            det = man["sources"]["ab_fast"]["details"]
            self.assertEqual(det["ab_exact_mate_rows"], 3)
            self.assertEqual(det["ab_exact_nonmate_rows"], 1)
            self.assertEqual(det["ab_nonexact_rows"], 1)
            self.assertEqual(det["ab_mate_policy_injected"], 1)
            self.assertEqual(det["ab_mate_policy_skipped"], 2)

            rows = _load_all_unified_rows(out_dir)

            k0, sym0 = _canonical_key_for_board(own0, opp0, self.inv_perms)
            _, _, w0, p0 = rows[k0]
            np.testing.assert_allclose(w0, 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * b24_wld[0], atol=1e-5)
            self.assertEqual(int(p0[self.perms[sym0][empties[0][0]]]), 12000)
            self.assertEqual(int(p0[self.perms[sym0][empties[0][1]]]), 3000)
            self.assertEqual(int(p0[self.perms[sym0][legal_win_mv]]), 15000)

            k1, sym1 = _canonical_key_for_board(own1, opp1, self.inv_perms)
            _, _, w1, p1 = rows[k1]
            np.testing.assert_allclose(w1, 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * b24_wld[1], atol=1e-5)
            self.assertEqual(int(p1[self.perms[sym1][occupied_win_mv]]), 0)
            self.assertEqual(int(p1[self.perms[sym1][empties[1][0]]]), 24000)
            self.assertEqual(int(p1[self.perms[sym1][empties[1][1]]]), 6000)

            # Losing mate MUST NOT inject legal_loss_mv into policy!
            k2, sym2 = _canonical_key_for_board(own2, opp2, self.inv_perms)
            _, _, w2, p2 = rows[k2]
            np.testing.assert_allclose(w2, 0.85 * np.array([0.0, 1.0, 0.0]) + 0.15 * b24_wld[2], atol=1e-5)
            self.assertEqual(int(p2[self.perms[sym2][legal_loss_mv]]), 0)
            self.assertEqual(int(p2[self.perms[sym2][empties[2][0]]]), 24000)
            self.assertEqual(int(p2[self.perms[sym2][empties[2][1]]]), 6000)

            k3, sym3 = _canonical_key_for_board(own3, opp3, self.inv_perms)
            _, _, w3, p3 = rows[k3]
            ab_w, ab_l, ab_d = unify.compute_ab_cp_wld(260.0, float(b24_wld[3, 2]), 260.0)
            exp_w3 = 0.65 * b24_wld[3] + 0.25 * np.array([ab_w, ab_l, ab_d]) + 0.10 * outcomes[3]
            np.testing.assert_allclose(w3, exp_w3, atol=1e-5)
            self.assertEqual(int(p3[self.perms[sym3][empties[3][0]]]), 24000)

            k4, _ = _canonical_key_for_board(own4, opp4, self.inv_perms)
            _, _, w4, _ = rows[k4]
            exp_w4 = 0.85 * b24_wld[4] + 0.15 * outcomes[4]
            np.testing.assert_allclose(w4, exp_w4, atol=1e-5)

    def test_ab_legacy_relabel_partial_raw_ab_dir_and_heuristic_fallback(self):
        """P1-1 + P0-3: Partial raw_ab_dir falls back to tightened 0.95/0.95/0.05 heuristic (not 0.68 false positives)."""
        # Verify tightened defaults on UnifyConfig
        default_cfg = unify.UnifyConfig(output_dir="/tmp/unused", sources=[])
        self.assertEqual(default_cfg.drop_long_draw_min_stones, 0)
        self.assertAlmostEqual(default_cfg.legacy_mate_margin, 0.95)
        self.assertAlmostEqual(default_cfg.legacy_mate_min_wl, 0.95)
        self.assertAlmostEqual(default_cfg.legacy_mate_max_draw, 0.05)

        # Mate 0: covered by raw_ab_dir `.jsonl.gz` (even with MCTS disagreeing: [0.70, 0.30, 0.0], margin 0.40)
        mvs = ["7,7", "7,8", "8,7", "8,8", "9,7"]
        b_grid = np.zeros((15, 15), dtype=np.uint8)
        w_grid = np.zeros((15, 15), dtype=np.uint8)
        for idx_m, sq in enumerate(mvs[:4]):
            x, y = map(int, sq.split(","))
            if idx_m % 2 == 0:
                b_grid[y, x] = 1
            else:
                w_grid[y, x] = 1
        sym_r = 2  # rotated 90 deg in shard
        own_rot = _apply_d4_grid(b_grid, sym_r)
        opp_rot = _apply_d4_grid(w_grid, sym_r)
        win_move_grid = np.zeros((15, 15), dtype=np.uint8)
        win_move_grid[7, 9] = 1
        rot_win_cell = int(np.flatnonzero(_apply_d4_grid(win_move_grid, sym_r).reshape(-1))[0])

        # Mate 1: NOT in raw_ab_dir, detectable by tightened default heuristic ([0.98, 0.02, 0.00])
        own1, opp1 = _make_asym_board(20, 4, 4)
        # Row 2: strong non-mate ([0.85, 0.15, 0.00]) — would falsely trigger old 0.68 heuristic, MUST stay non-mate under 0.95!
        own2, opp2 = _make_asym_board(21, 4, 4)
        # Row 3: normal non-mate ([0.55, 0.35, 0.10])
        own3, opp3 = _make_asym_board(22, 4, 4)

        bins = np.stack(
            [_pack_board(own_rot, opp_rot), _pack_board(own1, opp1), _pack_board(own2, opp2), _pack_board(own3, opp3)],
            axis=0,
        )
        stms = np.array([1, 1, 1, 1], dtype=np.int8)
        td0 = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        src_wld = np.array([
            [0.70, 0.30, 0.00],  # raw_ab_dir hit
            [0.98, 0.02, 0.00],  # tightened heuristic fallback hit (margin=0.96 >= 0.95)
            [0.85, 0.15, 0.00],  # strong non-mate (margin=0.70 < 0.95 -> NOT hardened!)
            [0.55, 0.35, 0.10],  # normal non-mate
        ], dtype=np.float32)
        t_wld = np.array([
            [0.20, 0.60, 0.20],
            [0.40, 0.40, 0.20],
            [0.35, 0.45, 0.20],
            [0.25, 0.55, 0.20],
        ], dtype=np.float32)

        src_pol = np.zeros((4, 225), dtype=np.float32)
        tea_pol = np.zeros((4, 225), dtype=np.float32)
        occ0 = (own_rot | opp_rot).reshape(-1).astype(bool)
        other_empty0 = [c for c in np.flatnonzero(~occ0) if c != rot_win_cell][0]
        src_pol[0, other_empty0] = 1.0
        tea_pol[0, other_empty0] = 1.0
        for i, (o, p) in enumerate(((own1, opp1), (own2, opp2), (own3, opp3)), start=1):
            e = np.flatnonzero(~(o | p).reshape(-1).astype(bool))
            src_pol[i, e[0]] = 1.0
            tea_pol[i, e[1]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "src")
            tea_dir = os.path.join(tmp, "tea")
            raw_dir = os.path.join(tmp, "raw_ab")
            os.makedirs(src_dir)
            os.makedirs(tea_dir)
            os.makedirs(raw_dir)
            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, td0, src_wld, src_pol)
            _write_teacher_cache(os.path.join(tea_dir, "s0.npz"), bins, t_wld, tea_pol)
            rec = {"v": 2, "mv": mvs, "op": 4, "w": "B", "sc": [29995], "dp": [10], "bd": [""], "pt": [0]}
            with gzip.open(os.path.join(raw_dir, "g0.jsonl.gz"), "wt", encoding="utf-8") as gf:
                gf.write(json.dumps(rec) + "\n")

            # (1) Default tightened thresholds (0.95/0.95/0.05) recover row 0 + row 1 ONLY (row 2 stays non-mate!)
            out_fb = os.path.join(tmp, "out_fb")
            man_fb = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_fb,
                    sources=[
                        unify.SourceSpec(
                            name="leg_partial",
                            kind="ab_legacy_relabel",
                            src_dir=src_dir,
                            teacher_dir=tea_dir,
                            raw_ab_dir=raw_dir,
                            legacy_heuristic_fallback=True,
                        )
                    ],
                    num_buckets=1,
                    stabilizer_avg=False,
                )
            )
            det_fb = man_fb["sources"]["leg_partial"]["details"]
            self.assertEqual(det_fb["legacy_mates_from_raw_ab"], 1)
            self.assertEqual(det_fb["legacy_mates_from_heuristic"], 1)
            self.assertEqual(det_fb["legacy_mates_recovered"], 2)
            self.assertEqual(det_fb["legacy_nonmate_rows"], 2)

            rows_fb = _load_all_unified_rows(out_fb)
            k0, sym0 = _canonical_key_for_board(own_rot, opp_rot, self.inv_perms)
            _, _, w0, p0 = rows_fb[k0]
            np.testing.assert_allclose(w0, 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * t_wld[0], atol=1e-5)
            self.assertEqual(int(p0[self.perms[sym0][rot_win_cell]]), 15000)
            self.assertEqual(int(p0[self.perms[sym0][other_empty0]]), 15000)

            k1, _ = _canonical_key_for_board(own1, opp1, self.inv_perms)
            np.testing.assert_allclose(rows_fb[k1][2], 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * t_wld[1], atol=1e-5)

            k2, _ = _canonical_key_for_board(own2, opp2, self.inv_perms)
            np.testing.assert_allclose(rows_fb[k2][2], 0.40 * t_wld[2] + 0.60 * src_wld[2], atol=1e-5)

            k3, _ = _canonical_key_for_board(own3, opp3, self.inv_perms)
            np.testing.assert_allclose(rows_fb[k3][2], 0.40 * t_wld[3] + 0.60 * src_wld[3], atol=1e-5)

            # (2) Explicit threshold override (0.68/0.70/0.15) still works when intentionally requested
            out_ov = os.path.join(tmp, "out_ov")
            man_ov = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_ov,
                    sources=[
                        unify.SourceSpec(
                            name="leg_override",
                            kind="ab_legacy_relabel",
                            src_dir=src_dir,
                            teacher_dir=tea_dir,
                            raw_ab_dir=raw_dir,
                            legacy_mate_margin=0.68,
                            legacy_mate_min_wl=0.70,
                            legacy_mate_max_draw=0.15,
                        )
                    ],
                    num_buckets=1,
                    stabilizer_avg=False,
                )
            )
            det_ov = man_ov["sources"]["leg_override"]["details"]
            self.assertEqual(det_ov["legacy_mates_from_heuristic"], 2)
            self.assertEqual(det_ov["legacy_mates_recovered"], 3)

            # (3) legacy_heuristic_fallback=False recovers ONLY raw_ab_dir hit (mate 1 treated as non-mate)
            out_nofb = os.path.join(tmp, "out_nofb")
            man_nofb = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_nofb,
                    sources=[
                        unify.SourceSpec(
                            name="leg_nofb",
                            kind="ab_legacy_relabel",
                            src_dir=src_dir,
                            teacher_dir=tea_dir,
                            raw_ab_dir=raw_dir,
                            legacy_heuristic_fallback=False,
                        )
                    ],
                    num_buckets=1,
                    stabilizer_avg=False,
                )
            )
            det_nofb = man_nofb["sources"]["leg_nofb"]["details"]
            self.assertEqual(det_nofb["legacy_mates_from_raw_ab"], 1)
            self.assertEqual(det_nofb["legacy_mates_from_heuristic"], 0)
            self.assertEqual(det_nofb["legacy_mates_recovered"], 1)
            rows_nofb = _load_all_unified_rows(out_nofb)
            np.testing.assert_allclose(rows_nofb[k1][2], 0.40 * t_wld[1] + 0.60 * src_wld[1], atol=1e-5)

    def test_d4_policy_and_board_alignment_all_64_pairs(self):
        """Prove merging any (sa, sb) D4-rotated pair aligns BOTH policy masses onto exact board squares."""
        own0 = np.zeros((15, 15), dtype=np.uint8)
        opp0 = np.zeros((15, 15), dtype=np.uint8)
        own0[2, 3] = 1
        own0[4, 9] = 1
        own0[7, 5] = 1
        opp0[3, 3] = 1
        opp0[6, 8] = 1
        opp0[10, 4] = 1

        pol_a = np.zeros((15, 15), dtype=np.float32)
        pol_a[2, 4] = 1.0
        pol_b = np.zeros((15, 15), dtype=np.float32)
        pol_b[11, 12] = 1.0

        _, sym_ref = _canonical_key_for_board(own0, opp0, self.inv_perms)
        exp_canon_pol = (0.5 * pol_a + 0.5 * pol_b).reshape(-1)[self.inv_perms[sym_ref]]
        exp_canon_own = own0.reshape(-1)[self.inv_perms[sym_ref]]
        exp_canon_opp = opp0.reshape(-1)[self.inv_perms[sym_ref]]

        for sa in range(8):
            for sb in range(8):
                bins = np.stack([
                    _pack_board(_apply_d4_grid(own0, sa), _apply_d4_grid(opp0, sa)),
                    _pack_board(_apply_d4_grid(own0, sb), _apply_d4_grid(opp0, sb)),
                ], axis=0)
                pols = np.stack([
                    _apply_d4_grid(pol_a, sa).reshape(-1),
                    _apply_d4_grid(pol_b, sb).reshape(-1),
                ], axis=0)
                cb, cp, _, _ = unify.canonicalize_boards_and_policies(bins, pols, self.inv_perms)
                self.assertEqual(cb[0].tobytes(), cb[1].tobytes(), f"Board mismatch for ({sa},{sb})")
                unp0 = np.unpackbits(cb[0], axis=1, count=225, bitorder="big")
                np.testing.assert_array_equal(unp0[0], exp_canon_own)
                np.testing.assert_array_equal(unp0[1], exp_canon_opp)

                recs = np.empty(2, dtype=unify.BUCKET_DTYPE)
                recs["board"] = cb
                recs["stm"] = np.array([1, 1], dtype=np.int8)
                recs["is_mate"] = 0
                recs["mate_sign"] = 0
                recs["source_kind"] = unify.SOURCE_KIND_TO_ID["preblended"]
                recs["source_id"] = np.array([0, 1], dtype=np.uint16)
                recs["priority"] = 5
                recs["row_seq"] = np.array([0, 1], dtype=np.uint64)
                recs["weight"] = 1.0
                recs["td0"] = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
                recs["wld"] = np.array([[0.80, 0.10, 0.10], [0.20, 0.60, 0.20]], dtype=np.float32)
                recs["pol_u16"] = np.rint(cp * float(unify.BUCKET_POL_SCALE)).astype(np.uint16)

                arrays, st = unify._dedup_bucket_records(
                    recs,
                    perms=self.perms,
                    stabilizer_avg=False,
                    policy_sum=30000,
                    drop_long_draw_min_stones=0,
                    drop_long_draw_max_margin=0.15,
                    seed=7,
                )
                self.assertEqual(st["unique_kept"], 1)
                self.assertEqual(st["cross_source_d4_merges"], 1)
                got_p = arrays["qpol"][0].astype(np.float64) / 30000.0
                np.testing.assert_allclose(got_p, exp_canon_pol, atol=1e-4, err_msg=f"Policy misaligned for ({sa},{sb})")
                np.testing.assert_allclose(arrays["wld"][0], [0.50, 0.35, 0.15], atol=1e-6)
                occ_c = (exp_canon_own | exp_canon_opp).astype(bool)
                self.assertEqual(int(arrays["qpol"][0][occ_c].max()), 0)

    def test_exact_mate_priority_merging_and_sign_conflict_accounting(self):
        """Proven mate must NOT be diluted by non-mate duplicate; conflicting mates record anomaly & respect priority."""
        own0, opp0 = _make_asym_board(30, 5, 5)
        own1, opp1 = _make_asym_board(31, 5, 5)

        sym_rot = 4
        occ0 = (own0 | opp0).reshape(-1).astype(bool)
        occ1 = (own1 | opp1).reshape(-1).astype(bool)
        e0 = np.flatnonzero(~occ0)
        e1 = np.flatnonzero(~occ1)

        with tempfile.TemporaryDirectory() as tmp:
            ab_src = os.path.join(tmp, "ab_src")
            ab_meta = os.path.join(tmp, "ab_meta.npz")
            os.makedirs(ab_src)
            bins_ab = np.stack([_pack_board(own0, opp0), _pack_board(own1, opp1)], axis=0)
            b24_wld_ab = np.array([[0.50, 0.40, 0.10], [0.40, 0.40, 0.20]], dtype=np.float32)
            out_ab = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
            pol_ab = np.zeros((2, 225), dtype=np.float32)
            pol_ab[0, e0[0]] = 1.0
            pol_ab[1, e1[0]] = 1.0
            _write_katago_shard(os.path.join(ab_src, "a0.npz"), bins_ab, np.array([1, 1], dtype=np.int8), out_ab, b24_wld_ab, pol_ab)
            np.savez_compressed(
                ab_meta,
                ab_sc=np.array([29995, 29990], dtype=np.int32),
                ab_exact=np.array([1, 1], dtype=np.int8),
                ab_move=np.array([int(e0[1]), int(e1[1])], dtype=np.int32),
                ply=np.array([10, 10], dtype=np.int16),
            )

            pb_src = os.path.join(tmp, "pb_src")
            os.makedirs(pb_src)
            bins_pb = np.stack([
                _pack_board(_apply_d4_grid(own0, sym_rot), _apply_d4_grid(opp0, sym_rot)),
                _pack_board(_apply_d4_grid(own1, sym_rot), _apply_d4_grid(opp1, sym_rot)),
            ], axis=0)
            wld_pb = np.array([[0.45, 0.45, 0.10], [0.00, 1.00, 0.00]], dtype=np.float32)
            pol0_grid = np.zeros((15, 15), dtype=np.float32)
            pol0_grid.reshape(-1)[e0[2]] = 1.0
            pol1_grid = np.zeros((15, 15), dtype=np.float32)
            pol1_grid.reshape(-1)[e1[2]] = 1.0
            pol_pb = np.stack([
                _apply_d4_grid(pol0_grid, sym_rot).reshape(-1),
                _apply_d4_grid(pol1_grid, sym_rot).reshape(-1),
            ], axis=0)
            _write_katago_shard(os.path.join(pb_src, "p0.npz"), bins_pb, np.array([1, 1], dtype=np.int8), wld_pb, wld_pb, pol_pb)

            out_dir = os.path.join(tmp, "out")
            cfg = unify.UnifyConfig(
                output_dir=out_dir,
                sources=[
                    unify.SourceSpec(name="ab_fast", kind="ab_fast", src_dir=ab_src, meta_npz=ab_meta),
                    unify.SourceSpec(name="other_pb", kind="preblended", src_dir=pb_src),
                ],
                num_buckets=2,
                stabilizer_avg=False,
            )
            man = unify.unify_dataset(cfg)
            self.assertEqual(man["totals"]["total_unique_kept"], 2)
            self.assertEqual(man["totals"]["cross_source_d4_merges"], 2)
            self.assertEqual(man["totals"]["exact_mate_kept"], 2)
            self.assertEqual(man["totals"]["mate_sign_conflicts"], 1)

            rows = _load_all_unified_rows(out_dir)

            k0, sym0 = _canonical_key_for_board(own0, opp0, self.inv_perms)
            _, _, w0, p0 = rows[k0]
            np.testing.assert_allclose(w0, 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * b24_wld_ab[0], atol=1e-5)
            self.assertEqual(int(p0[self.perms[sym0][e0[2]]]), 0)
            self.assertEqual(int(p0[self.perms[sym0][e0[0]]]), 15000)
            self.assertEqual(int(p0[self.perms[sym0][e0[1]]]), 15000)

            k1, _ = _canonical_key_for_board(own1, opp1, self.inv_perms)
            _, _, w1, _ = rows[k1]
            np.testing.assert_allclose(w1, 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * b24_wld_ab[1], atol=1e-5)

    def test_heldout_opening_book_d4_leakage_exclusion(self):
        """Exclude exact AND D4-rotated/reflected matches of held-out opening books."""
        book_moves = ["7,7", "7,8", "8,7", "9,9"]
        b3 = np.zeros((15, 15), dtype=np.uint8)
        w3 = np.zeros((15, 15), dtype=np.uint8)
        b3[7, 7] = 1
        w3[8, 7] = 1
        b3[7, 8] = 1

        b4 = b3.copy()
        w4 = w3.copy()
        w4[9, 9] = 1

        own2, opp2 = _make_asym_board(40, 5, 5)
        bins = np.stack([
            _pack_board(b4, w4),
            _pack_board(_apply_d4_grid(w3, 3), _apply_d4_grid(b3, 3)),
            _pack_board(own2, opp2),
        ], axis=0)
        stms = np.array([1, -1, 1], dtype=np.int8)
        wlds = np.array([[0.5, 0.4, 0.1], [0.4, 0.5, 0.1], [0.6, 0.3, 0.1]], dtype=np.float32)
        pols = np.zeros((3, 225), dtype=np.float32)
        for i in range(3):
            o, p = clean_npz.unpack_own_opp(bins[i])
            pols[i, np.flatnonzero(~(o | p).astype(bool))[0]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "src")
            out_dir = os.path.join(tmp, "out")
            book_path = os.path.join(tmp, "holdout.json")
            os.makedirs(src_dir)
            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, wlds, wlds, pols)
            with open(book_path, "w", encoding="utf-8") as bf:
                json.dump({"openings": [{"id": "h1", "moves": book_moves}]}, bf)

            cfg = unify.UnifyConfig(
                output_dir=out_dir,
                sources=[unify.SourceSpec(name="pb", kind="preblended", src_dir=src_dir)],
                exclude_books=[book_path],
                shard_size=1,  # exercises staged_full worker validation path (P1-2)
                num_buckets=2,
            )
            man = unify.unify_dataset(cfg)
            self.assertEqual(man["totals"]["leak_excluded"], 2)
            self.assertEqual(man["totals"]["total_unique_kept"], 1)
            self.assertTrue(man["totals"]["final_leakage_verified_zero"])

            rows = _load_all_unified_rows(out_dir)
            k2, _ = _canonical_key_for_board(own2, opp2, self.inv_perms)
            self.assertEqual(set(rows.keys()), {k2})

    def test_long_draw_tail_filter_preserves_midgame_decisive_and_mates(self):
        """Drop ONLY stones > 80 & |W-L| < 0.15 & not exact mate."""
        own_ld, opp_ld = _make_asym_board(50, 43, 42)
        own_dec, opp_dec = _make_asym_board(51, 43, 42)
        own_mate, opp_mate = _make_asym_board(52, 43, 42)
        own_mid, opp_mid = _make_asym_board(53, 20, 20)

        bins = np.stack([
            _pack_board(own_ld, opp_ld),
            _pack_board(own_dec, opp_dec),
            _pack_board(own_mate, opp_mate),
            _pack_board(own_mid, opp_mid),
        ], axis=0)
        stms = np.array([-1, -1, -1, 1], dtype=np.int8)
        wlds = np.array([
            [0.35, 0.30, 0.35],
            [0.80, 0.10, 0.10],
            [0.995, 0.005, 0.0],
            [0.30, 0.30, 0.40],
        ], dtype=np.float32)
        pols = np.zeros((4, 225), dtype=np.float32)
        for i in range(4):
            o, p = clean_npz.unpack_own_opp(bins[i])
            pols[i, np.flatnonzero(~(o | p).astype(bool))[0]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "src")
            out_on = os.path.join(tmp, "out_on")
            out_off = os.path.join(tmp, "out_off")
            os.makedirs(src_dir)
            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, wlds, wlds, pols)

            man_on = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_on,
                    sources=[unify.SourceSpec(name="pb", kind="preblended", src_dir=src_dir)],
                    drop_long_draw_min_stones=80,
                    drop_long_draw_max_margin=0.15,
                    num_buckets=2,
                )
            )
            self.assertEqual(man_on["totals"]["long_draw_dropped"], 1)
            self.assertEqual(man_on["totals"]["total_unique_kept"], 3)
            rows_on = _load_all_unified_rows(out_on)
            k_ld, _ = _canonical_key_for_board(own_ld, opp_ld, self.inv_perms)
            self.assertNotIn(k_ld, rows_on)

            man_default = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_off,
                    sources=[unify.SourceSpec(name="pb", kind="preblended", src_dir=src_dir)],
                    num_buckets=2,
                )
            )
            self.assertEqual(man_default["config"]["drop_long_draw_min_stones"], 0)
            self.assertEqual(man_default["totals"]["long_draw_dropped"], 0)
            self.assertEqual(man_default["totals"]["total_unique_kept"], 4)

    def test_bucketed_multipass_equivalence_1_vs_4_buckets_and_workers(self):
        """num_buckets=1 (workers=1) and num_buckets=4 (workers=2) must produce bit-identical canonical rows."""
        rng = np.random.default_rng(777)
        n_unique = 36
        boards = [_make_asym_board(100 + i, 4 + (i % 6), 4 + ((i + 1) % 5)) for i in range(n_unique)]

        idx_a = list(range(26)) + [0, 5, 10, 15]
        bins_a, stms_a, wlds_a, pols_a = [], [], [], []
        for j, bi in enumerate(idx_a):
            sym = (j * 3) % 8
            o, p = _apply_d4_grid(boards[bi][0], sym), _apply_d4_grid(boards[bi][1], sym)
            bins_a.append(_pack_board(o, p))
            stms_a.append(1 if (bi % 2 == 0) else -1)
            w = rng.dirichlet([2.0, 2.0, 1.0]).astype(np.float32)
            wlds_a.append(w)
            occ = (o | p).reshape(-1).astype(bool)
            pf = rng.random(225).astype(np.float32)
            pf[occ] = 0.0
            pf /= pf.sum()
            pols_a.append(pf)

        idx_b = list(range(16, 36))
        bins_b, stms_b, wlds_b, pols_b = [], [], [], []
        for j, bi in enumerate(idx_b):
            sym = (j * 5 + 1) % 8
            o, p = _apply_d4_grid(boards[bi][0], sym), _apply_d4_grid(boards[bi][1], sym)
            bins_b.append(_pack_board(o, p))
            stms_b.append(1 if (bi % 2 == 0) else -1)
            w = rng.dirichlet([2.0, 2.0, 1.0]).astype(np.float32)
            wlds_b.append(w)
            occ = (o | p).reshape(-1).astype(bool)
            pf = rng.random(225).astype(np.float32)
            pf[occ] = 0.0
            pf /= pf.sum()
            pols_b.append(pf)

        with tempfile.TemporaryDirectory() as tmp:
            dir_a = os.path.join(tmp, "src_a")
            dir_b = os.path.join(tmp, "src_b")
            out_1 = os.path.join(tmp, "out_b1")
            out_4 = os.path.join(tmp, "out_b4")
            custom_tmp = os.path.join(tmp, "custom_scratch")
            os.makedirs(dir_a)
            os.makedirs(dir_b)
            # Split source A into 2 shards to exercise parallel Pass 1 across shards!
            _write_katago_shard(
                os.path.join(dir_a, "a0.npz"),
                np.stack(bins_a[:15]),
                np.array(stms_a[:15], dtype=np.int8),
                np.stack(wlds_a[:15]),
                np.stack(wlds_a[:15]),
                np.stack(pols_a[:15]),
            )
            _write_katago_shard(
                os.path.join(dir_a, "a1.npz"),
                np.stack(bins_a[15:]),
                np.array(stms_a[15:], dtype=np.int8),
                np.stack(wlds_a[15:]),
                np.stack(wlds_a[15:]),
                np.stack(pols_a[15:]),
            )
            _write_katago_shard(
                os.path.join(dir_b, "b0.npz"),
                np.stack(bins_b),
                np.array(stms_b, dtype=np.int8),
                np.stack(wlds_b),
                np.stack(wlds_b),
                np.stack(pols_b),
            )

            sources = [
                unify.SourceSpec(name="src_a", kind="preblended", src_dir=dir_a),
                unify.SourceSpec(name="src_b", kind="preblended", src_dir=dir_b),
            ]
            man1 = unify.unify_dataset(
                unify.UnifyConfig(output_dir=out_1, sources=sources, shard_size=7, num_buckets=1, workers=1, seed=123)
            )
            man4 = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_4,
                    temp_dir=custom_tmp,
                    sources=sources,
                    shard_size=7,
                    num_buckets=4,
                    workers=2,
                    seed=123,
                )
            )
            # Verify temp_dir was created and cleaned up cleanly
            self.assertTrue(os.path.isdir(custom_tmp))
            self.assertEqual(os.listdir(custom_tmp), [])

            self.assertEqual(man1["totals"]["total_unique_kept"], n_unique)
            self.assertEqual(man4["totals"]["total_unique_kept"], n_unique)
            self.assertEqual(man1["totals"]["intra_source_d4_merges"], man4["totals"]["intra_source_d4_merges"])
            self.assertEqual(man1["totals"]["cross_source_d4_merges"], man4["totals"]["cross_source_d4_merges"])
            self.assertEqual(man1["stats"]["stones"], man4["stats"]["stones"])
            self.assertEqual(man1["stats"]["wld_td4"], man4["stats"]["wld_td4"])

            rows1 = _load_all_unified_rows(out_1)
            rows4 = _load_all_unified_rows(out_4)
            self.assertEqual(set(rows1.keys()), set(rows4.keys()))
            for k in rows1:
                stm1, td0_1, wld_1, pol_1 = rows1[k]
                stm4, td0_4, wld_4, pol_4 = rows4[k]
                self.assertEqual(stm1, stm4)
                np.testing.assert_array_equal(td0_1, td0_4)
                np.testing.assert_array_equal(wld_1, wld_4)
                np.testing.assert_array_equal(pol_1, pol_4)

    def test_cli_yaml_config_balance_warning_and_strict_output_validation(self):
        """Test CLI with YAML/JSON config, --temp-dir, balance_warning flag, and validate_output_shard rejections."""
        boards = [_make_asym_board(200 + i, 4, 4) for i in range(10)]
        bins_m = np.stack([_pack_board(o, p) for o, p in boards[:8]], axis=0)
        bins_a = np.stack([_pack_board(o, p) for o, p in boards[8:]], axis=0)
        wld_m = np.tile(np.array([[0.55, 0.35, 0.10]], dtype=np.float32), (8, 1))
        wld_a = np.tile(np.array([[0.45, 0.45, 0.10]], dtype=np.float32), (2, 1))
        pol_m = np.zeros((8, 225), dtype=np.float32)
        pol_a = np.zeros((2, 225), dtype=np.float32)
        for i in range(8):
            o, p = clean_npz.unpack_own_opp(bins_m[i])
            pol_m[i, np.flatnonzero(~(o | p).astype(bool))[0]] = 1.0
        for i in range(2):
            o, p = clean_npz.unpack_own_opp(bins_a[i])
            pol_a[i, np.flatnonzero(~(o | p).astype(bool))[0]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            m_src = os.path.join(tmp, "m_src")
            m_tea = os.path.join(tmp, "m_tea")
            a_src = os.path.join(tmp, "a_src")
            a_meta = os.path.join(tmp, "a_meta.npz")
            out_dir = os.path.join(tmp, "out")
            tmp_dir = os.path.join(tmp, "scratch")
            os.makedirs(m_src)
            os.makedirs(m_tea)
            os.makedirs(a_src)

            _write_katago_shard(os.path.join(m_src, "m0.npz"), bins_m, np.full(8, 1, dtype=np.int8), wld_m, wld_m, pol_m)
            _write_teacher_cache(os.path.join(m_tea, "m0.npz"), bins_m, wld_m, pol_m)
            _write_katago_shard(os.path.join(a_src, "a0.npz"), bins_a, np.full(2, 1, dtype=np.int8), wld_a, wld_a, pol_a)
            np.savez_compressed(
                a_meta,
                ab_sc=np.array([100, -100], dtype=np.int32),
                ab_exact=np.array([1, 1], dtype=np.int8),
                ab_pt=np.array([0, 1], dtype=np.int8),
                ply=np.array([8, 8], dtype=np.int16),
            )

            cfg_doc = {
                "output_dir": out_dir,
                "num_buckets": 2,
                "shard_size": 100,
                "sources": [
                    {"name": "mcts_8", "kind": "mcts", "src_dir": m_src, "teacher_dir": m_tea},
                    {"name": "ab_2", "kind": "ab_fast", "src_dir": a_src, "meta_npz": a_meta},
                ],
            }
            cfg_ext = ".yaml" if yaml is not None else ".json"
            cfg_path = os.path.join(tmp, f"unify{cfg_ext}")
            with open(cfg_path, "w", encoding="utf-8") as cf:
                if yaml is not None:
                    yaml.safe_dump(cfg_doc, cf)
                else:
                    json.dump(cfg_doc, cf)

            rc = unify.main(["--config", cfg_path, "--seed", "99", "--temp-dir", tmp_dir])
            self.assertEqual(rc, 0)
            with open(os.path.join(out_dir, "manifest.json"), "r", encoding="utf-8") as mf:
                man = json.load(mf)
            self.assertEqual(man["bucket_record_bytes"], 552)
            self.assertTrue(man["composition"]["both_mcts_and_ab_present"])
            self.assertAlmostEqual(man["composition"]["mcts_fraction"], 0.80, places=5)
            self.assertAlmostEqual(man["composition"]["ab_fraction"], 0.20, places=5)
            self.assertTrue(man["composition"]["balance_warning"])
            self.assertEqual(len(man["shards"]), 1)
            self.assertEqual(len(man["shards"][0]["sha256"]), 64)

            with np.load(os.path.join(out_dir, man["shards"][0]["filename"]), allow_pickle=False) as d:
                bn = d["binaryInputNCHWPacked"].copy()
                gi = d["globalInputNC"].copy()
                gt = d["globalTargetsNC"].copy()
                pt = d["policyTargetsNCMove"].copy()

            bad_gi = gi.copy()
            bad_gi[0, 0] = 2
            with self.assertRaisesRegex(ValueError, r"outside \{-1, 0, 1\}"):
                unify.validate_output_shard(bn, bad_gi, gt, pt, policy_sum=30000)

            bad_gt = gt.copy()
            bad_gt[0, 16:19] = [0.5, 0.5, 0.5]
            with self.assertRaisesRegex(ValueError, "deviate from 1.0"):
                unify.validate_output_shard(bn, gi, bad_gt, pt, policy_sum=30000)

            bad_pt = pt.copy()
            o0, p0 = clean_npz.unpack_own_opp(bn[0])
            occ_idx = int(np.flatnonzero((o0 | p0).astype(bool))[0])
            legal_idx = int(np.flatnonzero(bad_pt[0, 0, :225] > 0)[0])
            bad_pt[0, 0, occ_idx] = 1
            bad_pt[0, 0, legal_idx] -= 1
            with self.assertRaisesRegex(ValueError, "occupied"):
                unify.validate_output_shard(bn, gi, gt, bad_pt, policy_sum=30000)

            with self.assertRaises(FileExistsError):
                unify.main(["--config", cfg_path])

    def test_symmetric_board_stabilizer_avg_and_multishard_ab_fast_meta_dir(self):
        """Verify symmetric board stabilizer orbit averaging and per-shard meta_npz directory support."""
        own_sym = np.zeros((15, 15), dtype=np.uint8)
        opp_sym = np.zeros((15, 15), dtype=np.uint8)
        own_sym[7, 7] = 1
        opp_sym[6, 7] = 1
        opp_sym[8, 7] = 1
        pol_sym = np.zeros((15, 15), dtype=np.float32)
        pol_sym[7, 6] = 0.8
        pol_sym[7, 8] = 0.2

        own_a, opp_a = _make_asym_board(310, 4, 4)
        pol_a = np.zeros(225, dtype=np.float32)
        pol_a[np.flatnonzero(~(own_a | opp_a).reshape(-1).astype(bool))[0]] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "ab_shards")
            meta_dir = os.path.join(tmp, "ab_metas")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(src_dir)
            os.makedirs(meta_dir)

            w0 = np.array([[0.5, 0.3, 0.2]], dtype=np.float32)
            _write_katago_shard(
                os.path.join(src_dir, "part_0000.npz"),
                _pack_board(own_sym, opp_sym)[None, :, :],
                np.array([-1], dtype=np.int8),
                w0,
                w0,
                pol_sym.reshape(1, 225),
            )
            np.savez_compressed(
                os.path.join(meta_dir, "part_0000_meta.npz"),
                ab_sc=np.array([0], dtype=np.int32),
                ab_exact=np.array([0], dtype=np.int8),
                ab_pt=np.array([0], dtype=np.int8),
                ply=np.array([3], dtype=np.int16),
            )
            _write_katago_shard(
                os.path.join(src_dir, "part_0001.npz"),
                _pack_board(own_a, opp_a)[None, :, :],
                np.array([1], dtype=np.int8),
                w0,
                w0,
                pol_a[None, :],
            )
            np.savez_compressed(
                os.path.join(meta_dir, "part_0001_meta.npz"),
                ab_sc=np.array([0], dtype=np.int32),
                ab_exact=np.array([0], dtype=np.int8),
                ab_pt=np.array([1], dtype=np.int8),
                ply=np.array([8], dtype=np.int16),
            )

            man = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_dir,
                    sources=[unify.SourceSpec(name="ab_multi", kind="ab_fast", src_dir=src_dir, meta_npz=meta_dir)],
                    num_buckets=2,
                    stabilizer_avg=True,
                )
            )
            self.assertEqual(man["totals"]["total_unique_kept"], 2)
            rows = _load_all_unified_rows(out_dir)
            k_sym, sym_id = _canonical_key_for_board(own_sym, opp_sym, self.inv_perms)
            _, _, _, p_sym = rows[k_sym]
            c_left = int(self.perms[sym_id][7 * 15 + 6])
            c_right = int(self.perms[sym_id][7 * 15 + 8])
            self.assertEqual(int(p_sym[c_left]), 15000)
            self.assertEqual(int(p_sym[c_right]), 15000)

    def test_p0_1_ab_pt_boolean_flag_never_injects_corner_move(self):
        """P0-1 regression: `ab_pt` (0/1 perturbed flag) must NEVER be read as a move index or inject onto corner (0,0)."""
        own0 = np.zeros((15, 15), dtype=np.uint8)
        opp0 = np.zeros((15, 15), dtype=np.uint8)
        # Keep corners (0,0) [idx 0] and (1,0) [idx 1] empty; place stones near center
        own0[7, 7] = 1
        own0[7, 8] = 1
        own0[8, 6] = 1
        opp0[6, 7] = 1
        opp0[8, 8] = 1
        opp0[9, 7] = 1

        own1 = own0.copy()
        opp1 = opp0.copy()
        own1[6, 8] = 1
        opp1[9, 8] = 1

        bins = np.stack([_pack_board(own0, opp0), _pack_board(own1, opp1)], axis=0)
        stms = np.array([1, 1], dtype=np.int8)
        b24_wld = np.array([[0.45, 0.40, 0.15], [0.50, 0.35, 0.15]], dtype=np.float32)
        outcomes = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)

        center_move_0 = 7 * 15 + 9  # empty center cell
        center_move_1 = 6 * 15 + 6  # empty center cell
        b24_pol = np.zeros((2, 225), dtype=np.float32)
        b24_pol[0, center_move_0] = 1.0
        b24_pol[1, center_move_1] = 1.0

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "ab_src")
            meta_pt_only = os.path.join(tmp, "meta_pt_only.npz")
            meta_best_mv = os.path.join(tmp, "meta_best_mv.npz")
            raw_npz = os.path.join(tmp, "raw_ab_pt.npz")
            os.makedirs(src_dir)

            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, outcomes, b24_wld, b24_pol)
            # Production schema: `ab_pt` is 0/1 perturbed flag, NO `ab_move` / `ab_best_move`
            np.savez_compressed(
                meta_pt_only,
                ab_sc=np.array([29995, 29990], dtype=np.int32),
                ab_exact=np.array([1, 1], dtype=np.int8),
                ab_pt=np.array([0, 1], dtype=np.int8),
                ply=np.array([6, 8], dtype=np.int16),
            )

            out_pt = os.path.join(tmp, "out_pt")
            man_pt = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_pt,
                    sources=[unify.SourceSpec(name="ab_w3", kind="ab_fast", src_dir=src_dir, meta_npz=meta_pt_only)],
                    num_buckets=1,
                    stabilizer_avg=False,
                )
            )
            det = man_pt["sources"]["ab_w3"]["details"]
            self.assertEqual(det["ab_exact_mate_rows"], 2)
            self.assertEqual(det["ab_mate_policy_injected"], 0)
            self.assertEqual(det["ab_mate_policy_skipped"], 2)

            rows_pt = _load_all_unified_rows(out_pt)
            for own_g, opp_g, c_mv, bw in ((own0, opp0, center_move_0, b24_wld[0]), (own1, opp1, center_move_1, b24_wld[1])):
                k, sym = _canonical_key_for_board(own_g, opp_g, self.inv_perms)
                _, _, got_w, got_p = rows_pt[k]
                np.testing.assert_allclose(got_w, 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * bw, atol=1e-5)
                # Corners (0,0) and (1,0) MUST have zero policy mass; b24 policy stays 100% on center_move!
                self.assertEqual(int(got_p[self.perms[sym][0]]), 0)
                self.assertEqual(int(got_p[self.perms[sym][1]]), 0)
                self.assertEqual(int(got_p[self.perms[sym][c_mv]]), 30000)

            # `load_raw_ab_mate_lookup()` on `.npz` with `ab_pt` only must also ignore `ab_pt` (canon_move == -1)
            np.savez_compressed(
                raw_npz,
                binaryInputNCHWPacked=bins,
                ab_sc=np.array([29995, 29990], dtype=np.int32),
                ab_exact=np.array([1, 1], dtype=np.int8),
                ab_pt=np.array([0, 1], dtype=np.int8),
            )
            lookup = unify.load_raw_ab_mate_lookup(raw_npz, self.inv_perms, self.perms)
            self.assertEqual(len(lookup), 2)
            for sign, c_mv in lookup.values():
                self.assertEqual(sign, 1)
                self.assertEqual(c_mv, -1)

            # Explicit `ab_best_move` (alongside `ab_pt` 0/1 flag) MUST inject onto `ab_best_move`, ignoring `ab_pt`
            alt_mv_0 = 8 * 15 + 7
            alt_mv_1 = 5 * 15 + 7
            np.savez_compressed(
                meta_best_mv,
                ab_sc=np.array([29995, 29990], dtype=np.int32),
                ab_exact=np.array([1, 1], dtype=np.int8),
                ab_pt=np.array([0, 1], dtype=np.int8),
                ab_best_move=np.array([alt_mv_0, alt_mv_1], dtype=np.int32),
            )
            out_bm = os.path.join(tmp, "out_bm")
            man_bm = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_bm,
                    sources=[unify.SourceSpec(name="ab_bm", kind="ab_fast", src_dir=src_dir, meta_npz=meta_best_mv)],
                    num_buckets=1,
                    stabilizer_avg=False,
                )
            )
            self.assertEqual(man_bm["sources"]["ab_bm"]["details"]["ab_mate_policy_injected"], 2)
            rows_bm = _load_all_unified_rows(out_bm)
            k0, sym0 = _canonical_key_for_board(own0, opp0, self.inv_perms)
            _, _, _, p0_bm = rows_bm[k0]
            self.assertEqual(int(p0_bm[self.perms[sym0][0]]), 0)
            self.assertEqual(int(p0_bm[self.perms[sym0][center_move_0]]), 15000)
            self.assertEqual(int(p0_bm[self.perms[sym0][alt_mv_0]]), 15000)

    def test_p0_1_ab_move_policy_injection_winning_mates_only(self):
        """P0-1 regression: policy injection happens ONLY on winning mates (+20000), NEVER on losing mates (-20000)."""
        own_w, opp_w = _make_asym_board(701, 4, 4)
        own_l, opp_l = _make_asym_board(702, 4, 4)
        bins = np.stack([_pack_board(own_w, opp_w), _pack_board(own_l, opp_l)], axis=0)
        ew = np.flatnonzero(~(own_w | opp_w).reshape(-1).astype(bool))
        el = np.flatnonzero(~(own_l | opp_l).reshape(-1).astype(bool))

        b24_wld = np.array([[0.40, 0.40, 0.20], [0.40, 0.40, 0.20]], dtype=np.float32)
        outcomes = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
        b24_pol = np.zeros((2, 225), dtype=np.float32)
        b24_pol[0, ew[0]] = 1.0
        b24_pol[1, el[0]] = 1.0

        # 1) harmonize_ab_fast_arrays: row 0 winning mate (+20000), row 1 losing mate (-20000)
        _, wld_f, pol_f, mate_f, sign_f, valid_f, diag_f = unify.harmonize_ab_fast_arrays(
            bins,
            b24_wld,
            b24_pol,
            outcomes,
            ab_sc=np.array([20000, -20000], dtype=np.int32),
            ab_exact=np.array([1, 1], dtype=np.int8),
            ab_move=np.array([int(ew[1]), int(el[1])], dtype=np.int32),
        )
        self.assertTrue(bool(np.all(valid_f)))
        self.assertTrue(bool(np.all(mate_f)))
        np.testing.assert_array_equal(sign_f, [1, -1])
        self.assertEqual(diag_f["ab_mate_policy_injected"], 1)
        self.assertEqual(diag_f["ab_mate_policy_skipped"], 1)
        np.testing.assert_allclose(wld_f[0], 0.85 * np.array([1.0, 0.0, 0.0]) + 0.15 * b24_wld[0], atol=1e-5)
        np.testing.assert_allclose(wld_f[1], 0.85 * np.array([0.0, 1.0, 0.0]) + 0.15 * b24_wld[1], atol=1e-5)
        self.assertAlmostEqual(float(pol_f[0, ew[0]]), 0.50, places=5)
        self.assertAlmostEqual(float(pol_f[0, ew[1]]), 0.50, places=5)
        # Losing mate keeps 100% b24 policy (zero mass injected onto el[1])
        self.assertAlmostEqual(float(pol_f[1, el[0]]), 1.00, places=5)
        self.assertAlmostEqual(float(pol_f[1, el[1]]), 0.00, places=5)

        # 2) harmonize_ab_legacy_arrays: even if raw_ab_mates carries a legal move for a losing mate, NEVER inject it!
        kw, sym_w = _canonical_key_for_board(own_w, opp_w, self.inv_perms)
        kl, sym_l = _canonical_key_for_board(own_l, opp_l, self.inv_perms)
        raw_mates = {
            kw: (1, int(self.perms[sym_w][ew[1]])),
            kl: (-1, int(self.perms[sym_l][el[1]])),
        }
        gt = np.zeros((2, 64), dtype=np.float32)
        gt[:, 0:3] = outcomes
        gt[:, 16:19] = b24_wld
        _, wld_l, pol_l, mate_l, sign_l, valid_l, diag_l = unify.harmonize_ab_legacy_arrays(
            bins,
            gt,
            b24_pol,
            b24_wld,
            b24_pol,
            inv_perms=self.inv_perms,
            raw_ab_mates=raw_mates,
        )
        self.assertTrue(bool(np.all(valid_l)))
        self.assertTrue(bool(np.all(mate_l)))
        np.testing.assert_array_equal(sign_l, [1, -1])
        self.assertEqual(diag_l["legacy_mates_from_raw_ab"], 2)
        self.assertAlmostEqual(float(pol_l[0, ew[0]]), 0.50, places=5)
        self.assertAlmostEqual(float(pol_l[0, ew[1]]), 0.50, places=5)
        self.assertAlmostEqual(float(pol_l[1, el[0]]), 1.00, places=5)
        self.assertAlmostEqual(float(pol_l[1, el[1]]), 0.00, places=5)

        # 3) load_raw_ab_mate_lookup() on `.npz` also omits move (-1) on losing mates
        with tempfile.TemporaryDirectory() as tmp:
            raw_npz = os.path.join(tmp, "raw.npz")
            np.savez_compressed(
                raw_npz,
                binaryInputNCHWPacked=bins,
                ab_sc=np.array([25000, -25000], dtype=np.int32),
                ab_exact=np.array([1, 1], dtype=np.int8),
                ab_move=np.array([int(ew[1]), int(el[1])], dtype=np.int32),
            )
            lk = unify.load_raw_ab_mate_lookup(raw_npz, self.inv_perms, self.perms)
            self.assertEqual(lk[kw], (1, int(self.perms[sym_w][ew[1]])))
            self.assertEqual(lk[kl], (-1, -1))

    def test_p0_1_boolean_ab_move_guard_raises_value_error(self):
        """P0-1 regression: boolean-only `ab_move` / `ab_best_move` on >=100 mate rows MUST raise ValueError."""
        n = 120
        own0, opp0 = _make_asym_board(710, 4, 4)
        b0 = _pack_board(own0, opp0)
        bins = np.repeat(b0[None, :, :], n, axis=0)
        e0 = int(np.flatnonzero(~(own0 | opp0).reshape(-1).astype(bool))[0])
        b24_wld = np.tile(np.array([[0.40, 0.40, 0.20]], dtype=np.float32), (n, 1))
        outcomes = np.tile(np.array([[1.0, 0.0, 0.0]], dtype=np.float32), (n, 1))
        b24_pol = np.zeros((n, 225), dtype=np.float32)
        b24_pol[:, e0] = 1.0
        ab_sc = np.full(n, 29990, dtype=np.int32)
        ab_exact = np.ones(n, dtype=np.int8)

        # (a) 0/1 int8 array on 120 mate rows raises ValueError in harmonize_ab_fast_arrays
        bool_like_01 = np.array([i % 2 for i in range(n)], dtype=np.int8)
        with self.assertRaisesRegex(ValueError, "boolean flag"):
            unify.harmonize_ab_fast_arrays(bins, b24_wld, b24_pol, outcomes, ab_sc, ab_exact, bool_like_01)

        # (b) All-zeros int32 array on 120 mate rows also raises ValueError
        all_zeros = np.zeros(n, dtype=np.int32)
        with self.assertRaisesRegex(ValueError, "boolean flag"):
            unify.harmonize_ab_fast_arrays(bins, b24_wld, b24_pol, outcomes, ab_sc, ab_exact, all_zeros)

        # (c) Boolean dtype raises ValueError even on a small batch
        with self.assertRaisesRegex(ValueError, "boolean"):
            unify.harmonize_ab_fast_arrays(
                bins[:4], b24_wld[:4], b24_pol[:4], outcomes[:4], ab_sc[:4], ab_exact[:4], np.zeros(4, dtype=bool)
            )

        # (d) All -1 sentinel (unset moves) is allowed and does NOT raise
        all_unset = np.full(n, -1, dtype=np.int32)
        _, _, _, _, _, valid_u, diag_u = unify.harmonize_ab_fast_arrays(
            bins, b24_wld, b24_pol, outcomes, ab_sc, ab_exact, all_unset
        )
        self.assertEqual(int(valid_u.sum()), n)
        self.assertEqual(diag_u["ab_mate_policy_injected"], 0)

        # (e) Guard also triggers in `load_raw_ab_mate_lookup()` and `unify_dataset()` meta_npz
        with tempfile.TemporaryDirectory() as tmp:
            raw_npz = os.path.join(tmp, "bad_raw.npz")
            np.savez_compressed(
                raw_npz,
                binaryInputNCHWPacked=bins,
                ab_sc=ab_sc,
                ab_exact=ab_exact,
                ab_best_move=bool_like_01,
            )
            with self.assertRaisesRegex(ValueError, "boolean flag"):
                unify.load_raw_ab_mate_lookup(raw_npz, self.inv_perms, self.perms)

            src_dir = os.path.join(tmp, "src")
            meta_npz = os.path.join(tmp, "bad_meta.npz")
            os.makedirs(src_dir)
            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, np.ones(n, dtype=np.int8), outcomes, b24_wld, b24_pol)
            np.savez_compressed(meta_npz, ab_sc=ab_sc, ab_exact=ab_exact, ab_move=bool_like_01)
            with self.assertRaisesRegex(ValueError, "boolean flag"):
                unify.unify_dataset(
                    unify.UnifyConfig(
                        output_dir=os.path.join(tmp, "out"),
                        sources=[unify.SourceSpec(name="bad_ab", kind="ab_fast", src_dir=src_dir, meta_npz=meta_npz)],
                        num_buckets=1,
                    )
                )

    def test_p1_chunked_pass2_singleton_path_identical_across_chunk_boundaries(self):
        """P1 regression: chunked Pass-2 singleton path (`SINGLETON_CHUNK_ROWS`) matches unchunked bit-for-bit."""
        self.assertEqual(unify.SINGLETON_CHUNK_ROWS, 65536)

        rng = np.random.default_rng(20261218)
        n_single = 135  # non-multiple of chunk size 17 -> exercises 8 full + 1 partial chunk
        boards = [_make_asym_board(800 + i, 4 + (i % 7), 4 + ((i + 2) % 6)) for i in range(n_single)]

        # Include a symmetric board in the middle of a chunk and at a chunk boundary for stabilizer_avg=True
        sym_own = np.zeros((15, 15), dtype=np.uint8)
        sym_opp = np.zeros((15, 15), dtype=np.uint8)
        sym_own[7, 7] = 1
        sym_opp[6, 7] = 1
        sym_opp[8, 7] = 1
        boards[16] = (sym_own, sym_opp)

        sym_own2 = sym_own.copy()
        sym_opp2 = sym_opp.copy()
        sym_own2[7, 6] = 1
        sym_own2[7, 8] = 1
        boards[34] = (sym_own2, sym_opp2)

        # Also add 4 duplicate records (2 multi-member groups) to verify singleton+multi concatenation
        rec_boards = list(boards) + [boards[0], boards[1], boards[0], boards[5]]
        total_recs = len(rec_boards)
        bins_all = np.stack([_pack_board(o, p) for o, p in rec_boards], axis=0)
        pols_raw = np.zeros((total_recs, 225), dtype=np.float32)
        for i, (o, p) in enumerate(rec_boards):
            occ = (o | p).reshape(-1).astype(bool)
            pf = rng.random(225).astype(np.float32)
            pf[occ] = 0.0
            pf /= pf.sum()
            pols_raw[i] = pf

        canon_b, canon_p, _, _ = unify.canonicalize_boards_and_policies(bins_all, pols_raw, self.inv_perms)
        recs = np.empty(total_recs, dtype=unify.BUCKET_DTYPE)
        recs["board"] = canon_b
        recs["stm"] = np.array([1 if (i % 2 == 0) else -1 for i in range(total_recs)], dtype=np.int8)
        recs["is_mate"] = np.array([1 if (i % 11 == 0) else 0 for i in range(total_recs)], dtype=np.uint8)
        recs["mate_sign"] = np.where(recs["is_mate"] == 1, 1, 0).astype(np.int8)
        recs["source_kind"] = np.array([i % 4 for i in range(total_recs)], dtype=np.uint8)
        recs["source_id"] = np.array([i % 2 for i in range(total_recs)], dtype=np.uint16)
        recs["priority"] = 10
        recs["row_seq"] = np.arange(total_recs, dtype=np.uint64)
        recs["weight"] = np.float32(1.0)
        wlds = rng.dirichlet([2.0, 2.0, 1.0], size=total_recs).astype(np.float32)
        recs["td0"] = wlds
        recs["wld"] = wlds
        recs["pol_u16"] = np.rint(np.clip(canon_p, 0.0, 1.0) * float(unify.BUCKET_POL_SCALE)).astype(np.uint16)

        # Inject a couple of invalid rows (zero WLD) across chunk boundaries to exercise drop accounting
        recs["wld"][17] = 0.0
        recs["pol_u16"][51] = 0

        orig_chunk = unify.SINGLETON_CHUNK_ROWS
        try:
            unify.SINGLETON_CHUNK_ROWS = 65536
            arr_full, st_full = unify._dedup_bucket_records(
                recs,
                perms=self.perms,
                stabilizer_avg=True,
                policy_sum=30000,
                drop_long_draw_min_stones=0,
                drop_long_draw_max_margin=0.15,
                seed=42,
            )

            unify.SINGLETON_CHUNK_ROWS = 17
            arr_chunked, st_chunked = unify._dedup_bucket_records(
                recs,
                perms=self.perms,
                stabilizer_avg=True,
                policy_sum=30000,
                drop_long_draw_min_stones=0,
                drop_long_draw_max_margin=0.15,
                seed=42,
            )
        finally:
            unify.SINGLETON_CHUNK_ROWS = orig_chunk

        for k in ("board", "stm", "td0", "wld", "qpol", "is_mate", "source_kind"):
            np.testing.assert_array_equal(arr_chunked[k], arr_full[k], err_msg=f"Mismatch in {k}")

        for sk in (
            "bucket_in",
            "unique_kept",
            "merged_groups",
            "intra_source_d4_merges",
            "cross_source_d4_merges",
            "exact_mate_kept",
            "mate_sign_conflicts",
            "post_merge_long_draw_dropped",
            "post_merge_invalid_dropped",
            "kind_counts",
            "pol_nonzeros_sum",
        ):
            self.assertEqual(st_chunked[sk], st_full[sk], f"Mismatch in stats[{sk!r}]")
        for hk in ("stones_hist", "pol_top1_hist", "pol_ent_hist"):
            np.testing.assert_array_equal(st_chunked[hk], st_full[hk], err_msg=f"Mismatch in stats[{hk!r}]")
        for fk in ("wld_td4_sum", "wld_td0_sum"):
            np.testing.assert_allclose(st_chunked[fk], st_full[fk], atol=1e-12)
        self.assertAlmostEqual(st_chunked["pol_top1_sum"], st_full["pol_top1_sum"], places=12)
        self.assertAlmostEqual(st_chunked["pol_ent_sum"], st_full["pol_ent_sum"], places=12)

    @unittest.skipIf(torch is None, "PyTorch is required for GpuKatagoTensorDataset integration test")
    def test_end_to_end_load_with_gpu_katago_tensor_dataset(self):
        """Verify emitted shards load cleanly into GpuKatagoTensorDataset and yield valid training batches."""
        from dataset.gpu_katago_tensor import GpuKatagoTensorDataset

        boards = [_make_asym_board(300 + i, 5, 5) for i in range(16)]
        bins = np.stack([_pack_board(o, p) for o, p in boards], axis=0)
        stms = np.array([1 if (i % 2 == 0) else -1 for i in range(16)], dtype=np.int8)
        wlds = np.tile(np.array([[0.50, 0.35, 0.15]], dtype=np.float32), (16, 1))
        pols = np.zeros((16, 225), dtype=np.float32)
        for i in range(16):
            o, p = clean_npz.unpack_own_opp(bins[i])
            empties = np.flatnonzero(~(o | p).astype(bool))
            pols[i, empties[0]] = 0.7
            pols[i, empties[1]] = 0.3

        with tempfile.TemporaryDirectory() as tmp:
            src_dir = os.path.join(tmp, "src")
            out_dir = os.path.join(tmp, "out")
            os.makedirs(src_dir)
            _write_katago_shard(os.path.join(src_dir, "s0.npz"), bins, stms, wlds, wlds, pols)

            man = unify.unify_dataset(
                unify.UnifyConfig(
                    output_dir=out_dir,
                    sources=[unify.SourceSpec(name="pb", kind="preblended", src_dir=src_dir)],
                    shard_size=8,
                    num_buckets=2,
                    seed=7,
                )
            )
            shard_paths = [os.path.join(out_dir, s["filename"]) for s in man["shards"]]
            self.assertEqual(len(shard_paths), 2)

            ds = GpuKatagoTensorDataset(
                file_list=shard_paths,
                boardsizes={(15, 15)},
                apply_symmetry=True,
                value_td_level=4,
                rule="freestyle",
                batch_size=8,
                shuffle=True,
                drop_last=False,
            )
            self.assertEqual(ds.num_rows, 16)
            batches = list(ds)
            self.assertEqual(len(batches), 2)
            for batch in batches:
                self.assertEqual(tuple(batch["board_input"].shape), (8, 2, 15, 15))
                self.assertEqual(tuple(batch["policy_target"].shape), (8, 15, 15))
                self.assertEqual(tuple(batch["value_target"].shape), (8, 3))
                self.assertEqual(tuple(batch["stm_input"].shape), (8, 1))
                pol_sum = batch["policy_target"].sum(dim=(1, 2)).cpu().numpy()
                np.testing.assert_allclose(pol_sum, np.ones(8), atol=1e-5)
                occ = (batch["board_input"][:, 0] + batch["board_input"][:, 1]) > 0
                self.assertEqual(float(batch["policy_target"][occ].max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
