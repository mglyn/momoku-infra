#!/usr/bin/env python3
"""Unit & parity tests for datagen/build_dataset.py."""

from __future__ import annotations

import gzip
import json
import math
import os
from pathlib import Path
import random
import sys
import tempfile
from typing import Any
import unittest

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(REPO_ROOT / "datagen"), str(REPO_ROOT / "katagomo" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_dataset as bod  # noqa: E402
from clean_npz import _build_d4_tables  # noqa: E402
from momoku_ab_datagen import check_five  # noqa: E402


def _make_strictly_non_terminal_moves(n_moves: int, seed: int) -> list[tuple[int, int]]:
    """Generate legal 15x15 move sequence verified via check_five() to have ZERO premature 5-in-a-row."""
    rng = random.Random(seed)
    cells = list(range(225))
    rng.shuffle(cells)
    board = [0] * 225
    coords: list[tuple[int, int]] = []
    for idx in cells:
        y, x = divmod(idx, 15)
        color = 1 if (len(coords) % 2 == 0) else 2
        board[idx] = color
        if check_five(board, x, y, color):
            board[idx] = 0
            continue
        coords.append((x, y))
        if len(coords) == n_moves:
            return coords
    raise RuntimeError(f"Could not construct {n_moves} non-terminal moves for seed={seed}")


def _pack_board_from_moves(moves: list[tuple[int, int]]) -> tuple[np.ndarray, int]:
    """Return packed (3, 29) board in STM-relative planes + stm (-1 Black, +1 White)."""
    planes = np.zeros((3, 225), dtype=np.uint8)
    planes[0, :] = 1
    b_cells = [y * 15 + x for x, y in moves[0::2]]
    w_cells = [y * 15 + x for x, y in moves[1::2]]
    stm_is_b = (len(moves) % 2) == 0
    own = b_cells if stm_is_b else w_cells
    opp = w_cells if stm_is_b else b_cells
    if own:
        planes[1, own] = 1
    if opp:
        planes[2, opp] = 1
    packed = np.packbits(planes, axis=1, bitorder="big")
    stm = -1 if stm_is_b else 1
    return packed, stm


def _apply_d4_to_packed_board(bn: np.ndarray, sym: int, inv_perms: np.ndarray) -> np.ndarray:
    unp = np.unpackbits(bn[1:3, :], axis=1, bitorder="big")[:, :225]
    inv_p = inv_perms[sym]
    out_planes = np.zeros((3, 225), dtype=np.uint8)
    out_planes[0, :] = 1
    out_planes[1, :] = unp[0, inv_p]
    out_planes[2, :] = unp[1, inv_p]
    return np.packbits(out_planes, axis=1, bitorder="big")


def _write_npz_shard(
    path: Path,
    boards: list[np.ndarray],
    stms: list[int],
    wlds: list[list[float]],
    pols: list[np.ndarray],
    *,
    policy_dtype=np.float32,
    target_weights: list[tuple[float, float]] | None = None,
) -> None:
    n = len(boards)
    bn = np.stack(boards, axis=0).astype(np.uint8)
    gi = np.array(stms, dtype=np.int8).reshape(n, 1)
    gt = np.zeros((n, 27), dtype=np.float32)
    w_arr = np.array(wlds, dtype=np.float32)
    for slot in (0, 4, 8, 12, 16):
        gt[:, slot:slot + 3] = w_arr
    if target_weights is None:
        gt[:, 25:27] = 1.0
    else:
        gt[:, 25:27] = np.array(target_weights, dtype=np.float32)
    pt = np.zeros((n, 1, 226), dtype=policy_dtype)
    pt[:, 0, :225] = np.stack(pols, axis=0).astype(policy_dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        binaryInputNCHWPacked=bn,
        globalInputNC=gi,
        globalTargetsNC=gt,
        policyTargetsNCMove=pt,
    )


def _write_evalraw_teacher(
    path: Path,
    boards: list[np.ndarray],
    wlds: list[list[float]],
    pols: list[np.ndarray],
    *,
    teacher_meta: dict | None = None,
) -> None:
    bn = np.stack(boards, axis=0).astype(np.uint8)
    tv = np.array(wlds, dtype=np.float32)
    tp = np.stack(pols, axis=0).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    kwargs = {"binaryInputNCHWPacked": bn, "teacher_val": tv, "teacher_pol": tp}
    if teacher_meta is not None:
        kwargs["teacher_meta_json"] = np.asarray(json.dumps(teacher_meta, sort_keys=True))
    np.savez_compressed(path, **kwargs)


class TestOfficialDatasetBuilder(unittest.TestCase):
    def test_ab_dynamic_value_lambda_matches_15m_formula_and_bd_policies(self):
        # 1. v2 exact empty bd="" at step=0 of 11 -> stage=0.0 -> lam=0.75
        rw, rl, rd, wmc = bod.compute_ab_dynamic_wld(
            sc=200, dp=10, pt=0, bd="", ver=2, step=0, n_sc=11,
            winner="B", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        ew = 1.0 / (1.0 + math.exp(-1.0))
        self.assertAlmostEqual(rw, 0.25 * 1.0 + 0.75 * ew, places=6)
        self.assertAlmostEqual(rl, 0.75 * (1.0 - ew), places=6)
        self.assertAlmostEqual(rd, 0.0, places=6)
        self.assertEqual(wmc, -1)

        # 2. v2 winning mate >= 20000 returns played_cell; losing mate <= -20000 returns -1
        rw_m, _, _, wmc_m = bod.compute_ab_dynamic_wld(
            sc=25000, dp=10, pt=0, bd="", ver=2, step=5, n_sc=11,
            winner="B", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        self.assertAlmostEqual(rw_m, 1.0, places=6)
        self.assertEqual(wmc_m, 112)

        _, _, _, wmc_loss = bod.compute_ab_dynamic_wld(
            sc=-25000, dp=10, pt=0, bd="", ver=2, step=5, n_sc=11,
            winner="W", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        self.assertEqual(wmc_loss, -1)

        # 3. v2 bd="E" differs strictly between strict_empty (15M parity) and include_fallback_e
        _, _, rd_strict, _ = bod.compute_ab_dynamic_wld(
            sc=200, dp=10, pt=0, bd="E", ver=2, step=0, n_sc=11,
            winner="D", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        self.assertAlmostEqual(rd_strict, 1.0, places=6)

        rw_inc, _, rd_inc, _ = bod.compute_ab_dynamic_wld(
            sc=200, dp=10, pt=0, bd="E", ver=2, step=0, n_sc=11,
            winner="D", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="include_fallback_e",
        )
        self.assertAlmostEqual(rd_inc, 0.25, places=6)
        self.assertAlmostEqual(rw_inc, 0.75 * ew, places=6)

        # 4. v1 uses lam = 0.50 * (1 - stage) & default_version=1 for historical unversioned shards (R1-03 / R2-05)
        rw_v1, rl_v1, rd_v1, _ = bod.compute_ab_dynamic_wld(
            sc=0, dp=10, pt=0, bd="?", ver=1, step=0, n_sc=11,
            winner="D", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        self.assertAlmostEqual(rw_v1, 0.25, places=6)
        self.assertAlmostEqual(rl_v1, 0.25, places=6)
        self.assertAlmostEqual(rd_v1, 0.50, places=6)
        self.assertEqual(bod.RawAbSourceSpec(name="ab_v1", src_dir="/tmp").default_version, 1)

    def test_end_to_end_non_terminal_build_duplicates_vdata_pruning_legacy_v1_and_audit(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _, inv_perms = _build_d4_tables()

            mcts_boards, mcts_stms, mcts_wlds, mcts_pols = [], [], [], []
            tea_boards, tea_wlds, tea_pols = [], [], []

            # 20 unique non-terminal midgame MCTS boards + 4 exact duplicates (proves NO hard D4 dedup)
            dup_mvs = _make_strictly_non_terminal_moves(10, seed=1000)
            dup_bn, dup_stm = _pack_board_from_moves(dup_mvs)
            dup_occ = {y * 15 + x for x, y in dup_mvs}
            dup_leg = [c for c in range(225) if c not in dup_occ]
            dup_mp = np.zeros(225, dtype=np.float32)
            dup_mp[dup_leg[0]] = 1.0
            dup_tp = np.zeros(225, dtype=np.float32)
            dup_tp[dup_leg[0]] = 0.2
            dup_tp[dup_leg[1]] = 0.8
            for _ in range(5):
                mcts_boards.append(dup_bn)
                mcts_stms.append(dup_stm)
                mcts_wlds.append([0.8, 0.1, 0.1])
                mcts_pols.append(dup_mp)
            tea_boards.append(dup_bn)
            tea_wlds.append([0.4, 0.4, 0.2])
            tea_pols.append(dup_tp)

            for idx in range(19):
                mvs = _make_strictly_non_terminal_moves(8 + (idx % 14), seed=2000 + idx)
                bn, stm = _pack_board_from_moves(mvs)
                occ = {y * 15 + x for x, y in mvs}
                leg = [c for c in range(225) if c not in occ]
                mpol = np.zeros(225, dtype=np.float32)
                mpol[leg[0]] = 0.6
                mpol[leg[1]] = 0.4
                tpol = np.zeros(225, dtype=np.float32)
                tpol[leg[0]] = 0.2
                tpol[leg[1]] = 0.8
                mcts_boards.append(bn)
                mcts_stms.append(stm)
                mcts_wlds.append([0.8, 0.1, 0.1])
                mcts_pols.append(mpol)
                tea_boards.append(bn)
                tea_wlds.append([0.4, 0.4, 0.2])
                tea_pols.append(tpol)

            for idx in range(6):
                mvs = _make_strictly_non_terminal_moves(56 + (idx % 4), seed=3000 + idx)
                bn, stm = _pack_board_from_moves(mvs)
                occ = {y * 15 + x for x, y in mvs}
                leg = [c for c in range(225) if c not in occ]
                mpol = np.zeros(225, dtype=np.float32)
                mpol[leg[0]] = 1.0
                tpol = np.zeros(225, dtype=np.float32)
                tpol[leg[0]] = 0.5
                tpol[leg[1]] = 0.5
                mcts_boards.append(bn)
                mcts_stms.append(stm)
                mcts_wlds.append([0.2, 0.2, 0.6])
                mcts_pols.append(mpol)
                tea_boards.append(bn)
                tea_wlds.append([0.3, 0.3, 0.4])
                tea_pols.append(tpol)

            # Valid, distinct, teacher-backed vdata shard (proves pruning — not invalid WLD — excludes vdata!)
            val_mvs = _make_strictly_non_terminal_moves(12, seed=4001)
            val_bn, val_stm = _pack_board_from_moves(val_mvs)
            val_occ = {y * 15 + x for x, y in val_mvs}
            val_leg = [c for c in range(225) if c not in val_occ]
            val_pol = np.zeros(225, dtype=np.float32)
            val_pol[val_leg[0]] = 1.0
            tea_boards.append(val_bn)
            tea_wlds.append([0.9, 0.05, 0.05])
            tea_pols.append(val_pol)

            # Holdout position included in MCTS to verify build-time exclusion
            holdout_mvs = _make_strictly_non_terminal_moves(10, seed=5001)
            h_bn, h_stm = _pack_board_from_moves(holdout_mvs)
            h_occ = {y * 15 + x for x, y in holdout_mvs}
            h_leg = [c for c in range(225) if c not in h_occ]
            h_pol = np.zeros(225, dtype=np.float32)
            h_pol[h_leg[0]] = 1.0
            mcts_boards.append(h_bn)
            mcts_stms.append(h_stm)
            mcts_wlds.append([0.5, 0.5, 0.0])
            mcts_pols.append(h_pol)
            tea_boards.append(h_bn)
            tea_wlds.append([0.5, 0.5, 0.0])
            tea_pols.append(h_pol)

            mcts_dir = tdp / "raw_mcts"
            _write_npz_shard(mcts_dir / "tdata" / "s0.npz", mcts_boards, mcts_stms, mcts_wlds, mcts_pols)
            _write_npz_shard(mcts_dir / "vdata" / "val_valid.npz", [val_bn], [val_stm], [[0.9, 0.05, 0.05]], [val_pol])

            # AB source 1: REAL historical v1 format (NO `v`, NO `bd`!) using default_version=1 (R1-03)
            ab_v1_dir = tdp / "ab_v1"
            ab_v2_dir = tdp / "ab_v2"
            ab_v1_dir.mkdir()
            ab_v2_dir.mkdir()
            for s_idx, (ab_dir, is_legacy_v1) in enumerate([(ab_v1_dir, True), (ab_v2_dir, False)]):
                games = []
                for g_i in range(2):
                    mvs = _make_strictly_non_terminal_moves(62, seed=6000 + s_idx * 100 + g_i)
                    op = 4
                    n_sc = len(mvs) - op
                    mv_strs = [f"{x},{y}" for x, y in mvs]
                    scs = [120] * n_sc
                    dps = [10] * n_sc
                    rec = {
                        "op": op, "mv": mv_strs, "sc": scs, "dp": dps,
                        "w": "D", "end": "draw_cap" if g_i == 1 else "draw_score",
                    }
                    if not is_legacy_v1:
                        rec["v"] = 2
                        rec["bd"] = ["" if (k % 2 == 0) else "E" for k in range(n_sc)]
                        rec["pt"] = [0] * n_sc
                    games.append(rec)
                    for step in range(n_sc):
                        ply = op + step
                        b_p, _ = _pack_board_from_moves(mvs[:ply])
                        occ = {y * 15 + x for x, y in mvs[:ply]}
                        leg = [c for c in range(225) if c not in occ]
                        tp = np.zeros(225, dtype=np.float32)
                        tp[leg[0]] = 0.7
                        tp[leg[1]] = 0.3
                        tea_boards.append(b_p)
                        tea_wlds.append([0.55, 0.25, 0.20])
                        tea_pols.append(tp)
                with gzip.open(ab_dir / "w00_s0000.jsonl.gz", "wt", encoding="utf-8") as gz:
                    for g in games:
                        gz.write(json.dumps(g) + "\n")

            tea_dir = tdp / "teacher_evalraw"
            _write_evalraw_teacher(tea_dir / "t0.npz", tea_boards, tea_wlds, tea_pols)

            holdout_jsonl = tdp / "holdout.jsonl"
            holdout_jsonl.write_text(
                json.dumps({"moves": [f"{x},{y}" for x, y in holdout_mvs]}) + "\n",
                encoding="utf-8",
            )

            out_dir = tdp / "out_ds"
            cfg = bod.DatasetBuildConfig(
                output_dir=str(out_dir),
                teacher_sources=[bod.TeacherSourceSpec(name="tea_all", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="mcts_gold", src_dir=str(mcts_dir))],
                raw_ab_sources=[
                    bod.RawAbSourceSpec(name="ab_v1", src_dir=str(ab_v1_dir)),  # default_version=1!
                    bod.RawAbSourceSpec(name="ab_v2", src_dir=str(ab_v2_dir)),
                ],
                exclude_jsonl_bench=[str(holdout_jsonl)],
                shard_size=12,
                num_buckets=4,
                total_rows=48,
                mcts_rows=24,
                ab_rows=24,
                ply_lt55_frac=0.89,
                ply_ge55_frac=0.11,
                min_source_frac=0.10,
                max_row_deficit=0,
                            )
            manifest = bod.run_build(cfg)
            self.assertTrue(manifest["audit_pass"])
            self.assertEqual(manifest["total_written"], 48)
            self.assertEqual(manifest["mcts"]["total_kept"], 24)
            self.assertEqual(manifest["ab"]["total_kept"], 24)
            # Duplicate MCTS board preserved (NO global hard D4 dedup)
            self.assertGreater(manifest["mcts"]["natural_dup_factor"], 1.0)
            # Both AB sources are represented (no silent 0% drop) (R2-05)
            self.assertGreater(manifest["ab"]["per_source_kept"]["ab_v1"], 0)
            self.assertGreater(manifest["ab"]["per_source_kept"]["ab_v2"], 0)
            # vdata valid board was NEVER ingested (mcts raw_in == 31, not 32)
            self.assertEqual(manifest["phase2a_mcts"]["raw_rows"], 31)
            self.assertEqual(manifest["phase2a_mcts"]["leak_excluded"], 1)

            # Verify valid CLI audit passes
            self.assertEqual(bod.main(["audit", "--dir", str(out_dir), "--exclude-jsonl", str(holdout_jsonl)]), 0)

            # R1-06: removing shard_sha256s from audit.json MUST fail CLI audit!
            aud_path = out_dir / bod.AUDIT_FILENAME
            aud_obj = json.loads(aud_path.read_text(encoding="utf-8"))
            aud_no_sha = dict(aud_obj)
            aud_no_sha.pop("shard_sha256s")
            aud_path.write_text(json.dumps(aud_no_sha), encoding="utf-8")
            self.assertEqual(bod.main(["audit", "--dir", str(out_dir)]), 2)
            aud_path.write_text(json.dumps(aud_obj), encoding="utf-8")

            # Verify output shards set valid sample weights gt[:, 25:27] == 1.0 (P2-02)
            first_npz = sorted(out_dir.glob("*.npz"))[0]
            with np.load(first_npz) as zchk:
                self.assertTrue(np.allclose(zchk["globalTargetsNC"][:, 25:27], 1.0))

            # Tampering with a shard fails CLI audit via SHA-256 mismatch
            first_npz.write_bytes(first_npz.read_bytes() + b"\x00")
            self.assertEqual(bod.main(["audit", "--dir", str(out_dir)]), 2)

            # Missing audit.json MUST fail CLI audit (R2-05)
            aud_path.unlink()
            self.assertEqual(bod.main(["audit", "--dir", str(out_dir)]), 2)

    def test_reload_from_disk_audit_catches_all_8_d4_holdout_orientations(self):
        """Regression test for R1-01: audit_dataset_from_disk must match 58-byte canonical D4 keys across all 8 symmetries."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _, inv_perms = _build_d4_tables()
            mvs = _make_strictly_non_terminal_moves(10, seed=7777)
            base_bn, stm = _pack_board_from_moves(mvs)
            boards, stms, wlds, pols = [], [], [], []
            for s in range(8):
                rot_bn = _apply_d4_to_packed_board(base_bn, s, inv_perms)
                unp = np.unpackbits(rot_bn[1:3, :], axis=1, bitorder="big")[:, :225]
                occ = (unp[0] | unp[1]).astype(bool)
                leg = int(np.nonzero(~occ)[0][0])
                qpol = np.zeros(225, dtype=np.int16)
                qpol[leg] = 30000
                boards.append(rot_bn)
                stms.append(stm)
                wlds.append([0.5, 0.3, 0.2])
                pols.append(qpol)
            ds_dir = tdp / "leaked_ds"
            _write_npz_shard(ds_dir / "mix9_ds_0000.npz", boards, stms, wlds, pols, policy_dtype=np.int16)

            excl_jsonl = tdp / "oracle.jsonl"
            excl_jsonl.write_text(json.dumps({"moves": [f"{x},{y}" for x, y in mvs]}) + "\n", encoding="utf-8")
            excl_keys = bod.load_all_excluded_keys([], [str(excl_jsonl)], inv_perms)
            res = bod.audit_dataset_from_disk(ds_dir, expected_total_rows=8, exclude_keys=excl_keys)
            self.assertFalse(res["pass"])
            self.assertEqual(res["invariants"]["leak_hits"], 8)

            # P1-01: Empty-board Oracle JSONL (`moves: []`) MUST generate canonical empty key & catch leakage!
            oracle_jsonl = tdp / "oracle_empty.jsonl"
            oracle_jsonl.write_text(
                json.dumps({"moves": []}) + "\n" + json.dumps({"moves": ["7,7", "7,8"]}) + "\n",
                encoding="utf-8",
            )
            excl_empty = bod.load_all_excluded_keys([], [str(oracle_jsonl)], inv_perms)
            self.assertIn(bod.d4_canonical_board_key_58([], [], inv_perms), excl_empty)
            self.assertEqual(len(excl_empty), 2)

            empty_ds = tdp / "empty_board_ds"
            eb, estm = _pack_board_from_moves([])
            eqpol = np.zeros(225, dtype=np.int16)
            eqpol[112] = 30000
            _write_npz_shard(empty_ds / "mix9_ds_0000.npz", [eb], [estm], [[0.5, 0.3, 0.2]], [eqpol], policy_dtype=np.int16)
            res_empty = bod.audit_dataset_from_disk(empty_ds, expected_total_rows=1, exclude_keys=excl_empty)
            self.assertFalse(res_empty["pass"])
            self.assertEqual(res_empty["invariants"]["leak_hits"], 1)

            # P2-01: Overlapping black+white stones on same cell MUST fail reload audit!
            ov_ds = tdp / "overlap_ds"
            ob = eb.copy()
            ob[1, 0] |= 0x80
            ob[2, 0] |= 0x80
            _write_npz_shard(ov_ds / "mix9_ds_0000.npz", [ob], [estm], [[0.5, 0.3, 0.2]], [eqpol], policy_dtype=np.int16)
            res_ov = bod.audit_dataset_from_disk(ov_ds, expected_total_rows=1)
            self.assertFalse(res_ov["pass"])
            self.assertEqual(res_ov["invariants"]["bad_board_rows"], 1)

    def test_paired_teacher_rejects_mismatched_boards_and_filenames(self):
        """Regression test for R1-02."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _, inv_perms = _build_d4_tables()
            m1 = _make_strictly_non_terminal_moves(8, seed=8001)
            m2 = _make_strictly_non_terminal_moves(8, seed=8002)
            b1, s1 = _pack_board_from_moves(m1)
            b2, _ = _pack_board_from_moves(m2)
            p = np.zeros(225, dtype=np.float32)
            p[0] = 1.0

            src_dir = tdp / "src"
            tea_dir = tdp / "tea"
            _write_npz_shard(src_dir / "shard_0000.npz", [b1], [s1], [[1.0, 0.0, 0.0]], [p])
            # Embedded board in teacher shard does NOT match src shard!
            _write_evalraw_teacher(tea_dir / "shard_0000.npz", [b2], [[0.0, 1.0, 0.0]], [p])

            cfg = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out"),
                teacher_sources=[
                    bod.TeacherSourceSpec(name="bad_pair", src_dir=str(src_dir), teacher_dir=str(tea_dir), mode="paired_teacher")
                ],
                raw_mcts_sources=[],
                raw_ab_sources=[],
                total_rows=1, mcts_rows=1, ab_rows=0, num_buckets=2,
            )
            work = tdp / "work"
            work.mkdir()
            with self.assertRaises(bod.DatasetAuditError) as ctx:
                bod._phase1_index_teachers(cfg, work, inv_perms)
            self.assertIn("paired board mismatch", str(ctx.exception))

            # Unmatched teacher filename also fails closed
            tea_dir2 = tdp / "tea2"
            _write_evalraw_teacher(tea_dir2 / "completely_other.npz", [b1], [[0.0, 1.0, 0.0]], [p])
            with self.assertRaises(bod.DatasetAuditError) as ctx2:
                bod._pair_teacher_files(
                    bod.TeacherSourceSpec(name="bad_name", src_dir=str(src_dir), teacher_dir=str(tea_dir2), mode="paired_teacher")
                )
            self.assertIn("cannot unambiguously match", str(ctx2.exception))

            # R2-01 / R3-01 / R3-02: Boardless teacher WITHOUT manifest fails closed; post_hoc_unverified manifest fails closed;
            # string "false" for allow_unverified_legacy_teacher fails closed; ONLY generated_during_inference passes!
            import blend_teacher_npz as btn

            tea_boardless = tdp / "tea_boardless"
            tea_boardless.mkdir()
            tb_file = tea_boardless / "shard_0000.npz"
            np.savez_compressed(tb_file, teacher_wld=np.array([[0.6, 0.2, 0.2]], dtype=np.float32), teacher_pol=p.reshape(1, 225))

            with self.assertRaises(ValueError):
                bod.TeacherSourceSpec(
                    name="bl", src_dir=str(src_dir), teacher_dir=str(tea_boardless),
                    mode="paired_teacher", allow_unverified_legacy_teacher="false",
                )

            cfg_no_man = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_bl"),
                teacher_sources=[
                    bod.TeacherSourceSpec(name="bl", src_dir=str(src_dir), teacher_dir=str(tea_boardless), mode="paired_teacher")
                ],
                raw_mcts_sources=[], raw_ab_sources=[], total_rows=1, mcts_rows=1, ab_rows=0, num_buckets=2,
            )
            work2 = tdp / "work2"
            work2.mkdir()
            with self.assertRaises(bod.DatasetAuditError) as ctx_bl:
                bod._phase1_index_teachers(cfg_no_man, work2, inv_perms)
            self.assertIn("lacks embedded binaryInputNCHWPacked", str(ctx_bl.exception))

            # R3-01: real write_teacher_manifest() default provenance="post_hoc_unverified" MUST be rejected!
            man_path = tea_boardless / "manifest.json"
            btn.write_teacher_manifest(str(man_path), [(str(tb_file), str(src_dir / "shard_0000.npz"))])
            with self.assertRaises(bod.DatasetAuditError) as ctx_posthoc:
                bod._phase1_index_teachers(cfg_no_man, work2, inv_perms)
            self.assertIn("generated_during_inference", str(ctx_posthoc.exception))

            # Explicit provenance="generated_during_inference" with matching SHA-256 + rows passes!
            btn.write_teacher_manifest(
                str(man_path),
                [(str(tb_file), str(src_dir / "shard_0000.npz"))],
                provenance="generated_during_inference",
            )
            res_p1 = bod._phase1_index_teachers(cfg_no_man, work2, inv_perms)
            self.assertEqual(res_p1["total_indexed"], 1)

            # Mutating src shard (e.g. reshuffling rows) invalidates input_sha256 and MUST fail closed!
            _write_npz_shard(src_dir / "shard_0000.npz", [b2], [s1], [[1.0, 0.0, 0.0]], [p])
            with self.assertRaises(bod.DatasetAuditError) as ctx_sha:
                bod._pair_teacher_files(
                    bod.TeacherSourceSpec(name="bl", src_dir=str(src_dir), teacher_dir=str(tea_boardless), mode="paired_teacher")
                )
            self.assertIn("SHA-256 differs", str(ctx_sha.exception))

    def test_guards_bool_strings_nested_overwrite_vdata_root_rollback_and_prefix(self):
        """Regression tests for R1-04, R1-05, R1-07, R1-09, R1-10, R1-11."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea = tdp / "tea"
            mcts = tdp / "mcts"
            ab = tdp / "ab"
            for d in (tea, mcts, ab):
                d.mkdir()

            # R1-04: string "false" for boolean fields MUST raise ValueError (never silently coerce to True!)
            bad_yaml = tdp / "bad_bool.yaml"
            bad_yaml.write_text(
                yaml.safe_dump({
                    "output_dir": str(tdp / "out"),
                    "overwrite": "false",
                    "teacher_sources": [{"name": "t", "src_dir": str(tea), "mode": "evalraw_npz"}],
                    "raw_mcts_sources": [{"name": "m", "src_dir": str(mcts)}],
                    "raw_ab_sources": [{"name": "a", "src_dir": str(ab)}],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx_bool:
                bod.load_build_config(bad_yaml)
            self.assertIn("YAML boolean", str(ctx_bool.exception))

            # R1-05: overwrite into directory with nested .npz MUST be refused without deleting existing files!
            out_nested = tdp / "out_nested"
            (out_nested / "old_ab").mkdir(parents=True)
            nested_f = out_nested / "old_ab" / "old.npz"
            nested_f.write_bytes(b"nested")
            top_f = out_nested / "mix9_ds_0000.npz"
            top_f.write_bytes(b"top")
            # Put minimal dummy files in sources so preflight reaches output dir check
            _write_evalraw_teacher(tea / "t0.npz", [_pack_board_from_moves(_make_strictly_non_terminal_moves(6, 9001))[0]], [[0.5, 0.3, 0.2]], [np.ones(225, dtype=np.float32) / 225])
            _write_npz_shard(mcts / "s0.npz", [_pack_board_from_moves(_make_strictly_non_terminal_moves(6, 9001))[0]], [-1], [[0.5, 0.3, 0.2]], [np.ones(225, dtype=np.float32) / 225])
            cfg_ow = bod.DatasetBuildConfig(
                output_dir=str(out_nested),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[],
                total_rows=10, mcts_rows=10, ab_rows=0, overwrite=True,
            )
            with self.assertRaises(bod.DatasetAuditError) as ctx_nest:
                bod._preflight_inputs_and_output_dir(cfg_ow, out_nested)
            self.assertIn("foreign or nested data shards", str(ctx_nest.exception))
            self.assertTrue(top_f.is_file())
            self.assertTrue(nested_f.is_file())

            # R1-09: pointing MCTS src_dir directly at a vdata/ dir MUST fail closed
            vdata_root = tdp / "run" / "vdata"
            vdata_root.mkdir(parents=True)
            with self.assertRaises(bod.DatasetAuditError):
                bod.discover_mcts_train_npz_files(str(vdata_root))

            # Path-traversal shard_prefix MUST fail closed
            cfg_pfx = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_pfx"),
                shard_prefix="../escape",
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[],
                total_rows=10, mcts_rows=10, ab_rows=0,
            )
            with self.assertRaises(ValueError) as ctx_pfx:
                bod.validate_build_config(cfg_pfx)
            self.assertIn("shard_prefix", str(ctx_pfx.exception))

            # R1-07: proportional bucket apportionment yields exact total even under heavy bucket skew!
            skewed_avail = [3257, 361, 373, 527, 473, 418, 462, 403, 524, 399, 426, 435, 501, 492, 500, 449]
            alloc = bod._apportion_quotas_by_availability(9000, skewed_avail)
            self.assertEqual(sum(alloc), 9000)
            for a_i, c_i in zip(alloc, skewed_avail):
                self.assertLessEqual(a_i, c_i)

            # R2-03: non-numeric same-prefix backup file MUST NOT be treated as managed on overwrite!
            out_bak = tdp / "out_bak"
            out_bak.mkdir()
            bak_f = out_bak / "mix9_ds_backup_0000.npz"
            bak_f.write_bytes(b"backup")
            cfg_bak = bod.DatasetBuildConfig(
                output_dir=str(out_bak),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[], total_rows=10, mcts_rows=10, ab_rows=0, overwrite=True,
            )
            with self.assertRaises(bod.DatasetAuditError) as ctx_bak:
                bod._preflight_inputs_and_output_dir(cfg_bak, out_bak)
            self.assertIn("mix9_ds_backup_0000.npz", str(ctx_bak.exception))

            # R2-04: temp_root inside output_dir MUST be rejected!
            cfg_tmp_in = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_tmp"),
                temp_root=str(tdp / "out_tmp" / "scratch"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[], total_rows=10, mcts_rows=10, ab_rows=0,
            )
            with self.assertRaises(ValueError):
                bod.validate_build_config(cfg_tmp_in)

            # R2-02: publish rollback restores ALL original shards + audit.json on mid-publish failure!
            pub_out = tdp / "pub_out"
            pub_out.mkdir()
            orig0 = pub_out / "mix9_ds_0000.npz"
            orig1 = pub_out / "mix9_ds_0001.npz"
            orig_aud = pub_out / bod.AUDIT_FILENAME
            orig0.write_bytes(b"orig-0")
            orig1.write_bytes(b"orig-1")
            orig_aud.write_text(json.dumps({"pass": True, "shard_sha256s": {"mix9_ds_0000.npz": "a", "mix9_ds_0001.npz": "b"}}), encoding="utf-8")

            stg = tdp / "stg"
            stg.mkdir()
            (stg / "mix9_ds_0000.npz").write_bytes(b"new-0")
            (stg / "mix9_ds_0001.npz").write_bytes(b"new-1")
            shas = {
                "mix9_ds_0000.npz": bod.sha256_file(stg / "mix9_ds_0000.npz"),
                "mix9_ds_0001.npz": bod.sha256_file(stg / "mix9_ds_0001.npz"),
            }
            real_replace = bod.os.replace
            calls = {"n": 0}

            def _flaky_replace(src, dst):
                # Allow backup moves (into .backup_pub_*) to succeed, fail on 2nd publish move into pub_out!
                if Path(dst).parent == pub_out:
                    calls["n"] += 1
                    if calls["n"] == 2:
                        raise OSError("simulated ENOSPC")
                return real_replace(src, dst)

            from unittest import mock
            with mock.patch.object(bod.os, "replace", side_effect=_flaky_replace):
                with self.assertRaises(OSError):
                    bod._publish_staged_with_rollback(
                        stg, pub_out, build_id="testfail", shard_prefix="mix9_ds",
                        expected_shas=shas, audit_payload={"pass": True}, manifest_payload={}, overwrite=True,
                    )
            self.assertEqual(orig0.read_bytes(), b"orig-0")
            self.assertEqual(orig1.read_bytes(), b"orig-1")
            self.assertTrue(orig_aud.is_file())

            # R3-03: Persistent target error on mix9_ds_0001.npz during BOTH publish AND rollback MUST preserve backup dir!
            def _persistent_fail_replace(src, dst):
                if Path(dst) == orig1:
                    raise OSError("persistent target EIO")
                return real_replace(src, dst)

            with mock.patch.object(bod.os, "replace", side_effect=_persistent_fail_replace):
                with self.assertRaises(OSError):
                    bod._publish_staged_with_rollback(
                        stg, pub_out, build_id="persistfail", shard_prefix="mix9_ds",
                        expected_shas=shas, audit_payload={"pass": True}, manifest_payload={}, overwrite=True,
                    )
            preserved_bak = pub_out.parent / ".backup_pub_persistfail" / "mix9_ds_0001.npz"
            self.assertTrue(preserved_bak.is_file())
            self.assertEqual(preserved_bak.read_bytes(), b"orig-1")
            # Restore manually so subsequent checks see clean pub_out
            bod.os.replace(preserved_bak, orig1)

            # R3-04: Missing staged shard vs expected_shas MUST abort BEFORE touching out_dir!
            shas_missing = dict(shas)
            shas_missing["mix9_ds_0002.npz"] = "deadbeef"
            with self.assertRaises(bod.DatasetAuditError):
                bod._publish_staged_with_rollback(
                    stg, pub_out, build_id="missing_stg", shard_prefix="mix9_ds",
                    expected_shas=shas_missing, audit_payload={"pass": True}, manifest_payload={}, overwrite=True,
                )
            self.assertEqual(orig0.read_bytes(), b"orig-0")
            self.assertEqual(orig1.read_bytes(), b"orig-1")

            # R3-02: YAML string "false" for teacher_sources[].allow_unverified_legacy_teacher MUST raise ValueError!
            bad_tea_yaml = tdp / "bad_tea_bool.yaml"
            bad_tea_yaml.write_text(
                yaml.safe_dump({
                    "output_dir": str(tdp / "out_tb"),
                    "teacher_sources": [{
                        "name": "t", "src_dir": str(tea), "teacher_dir": str(tea),
                        "mode": "paired_teacher", "allow_unverified_legacy_teacher": "false",
                    }],
                    "raw_mcts_sources": [{"name": "m", "src_dir": str(mcts)}],
                    "raw_ab_sources": [{"name": "a", "src_dir": str(ab)}],
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                bod.load_build_config(bad_tea_yaml)

            # Verified default recipe values live directly on DatasetBuildConfig
            cfg_def = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_d"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[bod.RawAbSourceSpec(name="a", src_dir=str(ab))],
            )
            bod.validate_build_config(cfg_def)
            self.assertAlmostEqual(cfg_def.kd_alpha, 0.75)
            self.assertAlmostEqual(cfg_def.ab_cp_temp, 200.0)
            self.assertEqual(cfg_def.ab_mate_thresh, 20000)
            self.assertAlmostEqual(cfg_def.ply_ge55_frac, 0.11)

            res_drop = bod.audit_dataset_from_disk(
                tdp / "empty_dir", expected_total_rows=100,
                ab_per_source_kept={"ab_main": 100, "ab_v1": 0}, min_source_frac=0.01,
            )
            self.assertFalse(res_drop["pass"])
            self.assertTrue(any("ab_v1" in v for v in res_drop["violations"]))

            # P2-05: Direct Python API rejects stringified booleans on DatasetBuildConfig
            with self.assertRaises(ValueError):
                bod.DatasetBuildConfig(
                    output_dir=str(tdp / "out_bstr"),
                    teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                    raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                    raw_ab_sources=[],
                    overwrite="false",
                )

            # P2-03: Bracketed directory names like v8[1] are treated literally (never glob-expanded to v81)
            br_good = tdp / "v8[1]"
            br_sib = tdp / "v81"
            br_good.mkdir()
            br_sib.mkdir()
            (br_sib / "wrong.npz").write_bytes(b"sib")
            (br_good / "right.npz").write_bytes(b"good")
            self.assertEqual(
                [Path(x).name for x in bod._list_files_literal(str(br_good), ".npz")],
                ["right.npz"],
            )

            locked_dir = tdp / "locked_out"
            with bod._build_lock(locked_dir):
                with self.assertRaises(bod.DatasetAuditError):
                    with bod._build_lock(locked_dir):
                        pass

    def test_vectorized_policy_quantization_bit_exact_and_direct_ab_stream_100pct_hit(self):
        from datagen.label_teacher_stream import load_ab_jsonl_gz_boards_3ch

        # 1. Bit-exact parity between vectorized batch quantizer and scalar clean_npz quantizer
        rng = np.random.default_rng(20261219)
        n_rows = 512
        pols = rng.random((n_rows, 225), dtype=np.float32)
        occ = rng.random((n_rows, 225)) < 0.25
        # Inject edge cases: exact ties, 1-legal-cell, sparse, all-zero, all-occupied, NaN, Inf, negative
        pols[0] = 1.0
        pols[1] = 0.0
        pols[1, 17] = 1.0
        occ[1, 17] = False
        pols[2] = 0.0
        occ[3] = True
        pols[4, 10] = np.nan
        pols[5, 20] = np.inf
        pols[6, 30] = -1e-4
        occ[6, 30] = True  # negative even on occupied cell must fail like scalar sanitize_policy_row
        pols[7] = 0.0
        pols[7, [0, 1, 2]] = np.float32(1.0 / 3.0)
        occ[7, [0, 1, 2]] = False
        pols[8] = 0.0
        occ[8] = True
        occ[8, 112] = False
        pols[8, 112] = 1e-7

        q_batch, ok_batch = bod.quantize_policy_largest_remainder_batch(pols, occ, 30000)
        q_scalar = np.zeros_like(q_batch)
        ok_scalar = np.zeros(n_rows, dtype=bool)
        for i in range(n_rows):
            q_i, ok_i = bod.quantize_policy_largest_remainder(pols[i], occ[i], 30000)
            q_scalar[i] = q_i
            ok_scalar[i] = ok_i
        self.assertTrue(np.array_equal(ok_batch, ok_scalar))
        self.assertTrue(np.array_equal(q_batch, q_scalar))

        # 2. Direct AB .jsonl.gz -> load_ab_jsonl_gz_boards_3ch -> evalraw_npz -> build_dataset achieves 100% hit
        #    and rejects out-of-bounds wraparound coordinates (15, 0) / (-1, 1)
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ab_dir = tdp / "ab_raw"
            ab_dir.mkdir()
            tea_dir = tdp / "tea_ab"
            tea_dir.mkdir()
            games = []
            for gi in range(6):
                mvs = _make_strictly_non_terminal_moves(65, seed=9100 + gi)
                op = 5
                n_sc = len(mvs) - op
                games.append({
                    "v": 2, "op": op, "w": "B" if gi % 2 == 0 else "W", "end": "five",
                    "mv": [f"{x},{y}" for x, y in mvs],
                    "sc": [50 if k % 2 == 0 else -50 for k in range(n_sc)],
                    "dp": [12] * n_sc, "pt": [0] * n_sc, "bd": [""] * n_sc,
                })
            # Inject an out-of-bounds wraparound coordinate game that MUST be ignored by both labeler & builder
            games.append({
                "v": 2, "op": 3, "w": "B", "end": "five",
                "mv": ["7,7", "15,0", "8,8", "-1,1"],
                "sc": [10], "dp": [10], "pt": [0], "bd": [""],
            })
            gz_path = ab_dir / "w00_s0000.jsonl.gz"
            with gzip.open(gz_path, "wt", encoding="utf-8") as fh:
                for g in games:
                    fh.write(json.dumps(g) + "\n")

            packed = load_ab_jsonl_gz_boards_3ch(gz_path)
            n_u = len(packed)
            self.assertGreater(n_u, 100)
            unp = np.unpackbits(packed[:, 1:3, :], axis=2, bitorder="big")[:, :, :225]
            occ_u = (unp[:, 0, :] | unp[:, 1, :]).astype(bool)
            t_pol = (~occ_u).astype(np.float32)
            t_pol /= t_pol.sum(axis=1, keepdims=True)
            t_wld = np.tile(np.array([[0.45, 0.35, 0.20]], dtype=np.float32), (n_u, 1))
            np.savez_compressed(
                tea_dir / "w00_s0000.npz",
                binaryInputNCHWPacked=packed,
                teacher_wld=t_wld,
                teacher_pol=t_pol.astype(np.float16),
            )

            cfg = bod.DatasetBuildConfig(
                output_dir=str(tdp / "ds_ab_direct"),
                teacher_sources=[bod.TeacherSourceSpec(name="tea_ab", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[],
                raw_ab_sources=[bod.RawAbSourceSpec(name="ab_main", src_dir=str(ab_dir))],
                total_rows=100, mcts_rows=0, ab_rows=100, shard_size=25, num_buckets=4, seed=123,
            )
            man = bod.run_build(cfg)
            self.assertTrue(man["audit_pass"])
            self.assertEqual(man["ab"]["hit_rate"], 1.0)
            self.assertEqual(man["phase2b_ab"]["games"], 6)
            self.assertEqual(man["total_written"], 100)

    def test_pr23_hardening_provenance_mcts_filter_parity_cleanup_and_hardlink(self):
        from unittest import mock

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _, inv_perms = _build_d4_tables()

            # Build 8 clean boards + 4 malformed MCTS rows (wt25=0, wt26=0, neg pol, NaN pol)
            boards, stms, wlds, pols, weights = [], [], [], [], []
            for idx in range(12):
                mvs = _make_strictly_non_terminal_moves(8 + (idx % 6), seed=8100 + idx)
                bn, stm = _pack_board_from_moves(mvs)
                occ = {y * 15 + x for x, y in mvs}
                leg = [c for c in range(225) if c not in occ]
                pol = np.zeros(225, dtype=np.float32)
                pol[leg[0]] = 0.7
                pol[leg[1]] = 0.3
                w_pair = (1.0, 1.0)
                if idx == 8:
                    w_pair = (0.0, 1.0)  # cheapSearchTargetWeight == 0
                elif idx == 9:
                    w_pair = (1.0, 0.0)  # hasPolicyTarget0 == 0
                elif idx == 10:
                    pol[leg[2]] = -0.1   # negative policy
                elif idx == 11:
                    pol[leg[2]] = np.nan  # NaN policy
                boards.append(bn)
                stms.append(stm)
                wlds.append([0.6, 0.3, 0.1])
                pols.append(pol)
                weights.append(w_pair)

            mcts_dir = tdp / "mcts_run" / "tdata"
            _write_npz_shard(mcts_dir / "s0.npz", boards, stms, wlds, pols, target_weights=weights)

            # 1. Interrupted *.tmp.npz must fail closed in both MCTS and teacher dirs
            tmp_bad_m = mcts_dir / "interrupted.tmp.npz"
            tmp_bad_m.write_bytes(b"partial")
            with self.assertRaises(bod.DatasetAuditError):
                bod.discover_mcts_train_npz_files(str(mcts_dir))
            tmp_bad_m.unlink()

            tea_dir = tdp / "tea_ok"
            meta_v1 = {"model_sha256": "aaa111", "symmetries": 8, "vcf": 1, "shortcircuit": True, "fastcuda_mode": ""}
            meta_v2 = {"model_sha256": "bbb222", "symmetries": 8, "vcf": 1, "shortcircuit": True, "fastcuda_mode": ""}
            clean_pols = []
            for bn in boards[:8]:
                unp = np.unpackbits(bn[1:3, :], axis=1, bitorder="big")[:, :225]
                occ_b = (unp[0] | unp[1]).astype(bool)
                tp = (~occ_b).astype(np.float32)
                tp /= tp.sum()
                clean_pols.append(tp)
            _write_evalraw_teacher(tea_dir / "t0.npz", boards[:4], wlds[:4], clean_pols[:4], teacher_meta=meta_v1)
            _write_evalraw_teacher(tea_dir / "t1.npz", boards[4:8], wlds[4:8], clean_pols[4:8], teacher_meta=meta_v1)

            tmp_bad_t = tea_dir / "partial.tmp.npz"
            tmp_bad_t.write_bytes(b"partial")
            with self.assertRaises(bod.DatasetAuditError):
                bod._pair_teacher_files(bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz"))
            tmp_bad_t.unlink()

            # 2. Mismatched teacher_meta_json across shards must fail closed
            tea_mismatch = tdp / "tea_mismatch"
            _write_evalraw_teacher(tea_mismatch / "t0.npz", boards[:4], wlds[:4], clean_pols[:4], teacher_meta=meta_v1)
            _write_evalraw_teacher(tea_mismatch / "t1.npz", boards[4:8], wlds[4:8], clean_pols[4:8], teacher_meta=meta_v2)
            cfg_mm = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_mm"),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_mismatch), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                raw_ab_sources=[], total_rows=8, mcts_rows=8, ab_rows=0, ply_lt55_frac=1.0, ply_ge55_frac=0.0,
            )
            with self.assertRaisesRegex(bod.DatasetAuditError, "provenance mismatch"):
                bod.run_build(cfg_mm)

            # 3. Mixing metadata-verified shard with metadata-less shard must fail closed
            tea_mixed = tdp / "tea_mixed"
            _write_evalraw_teacher(tea_mixed / "t0.npz", boards[:4], wlds[:4], clean_pols[:4], teacher_meta=meta_v1)
            _write_evalraw_teacher(tea_mixed / "t1.npz", boards[4:8], wlds[4:8], clean_pols[4:8], teacher_meta=None)
            cfg_mx = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_mx"),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_mixed), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                raw_ab_sources=[], total_rows=8, mcts_rows=8, ab_rows=0, ply_lt55_frac=1.0, ply_ge55_frac=0.0,
            )
            with self.assertRaisesRegex(bod.DatasetAuditError, "Mixed teacher_meta_json"):
                bod.run_build(cfg_mx)

            # 4. Valid run filters out all 4 malformed MCTS rows, records evalraw_provenance,
            #    and unlinks per-bucket work .bin files during Phase 3
            work_probe = tdp / "work_probe"
            work_probe.mkdir()
            p1 = bod._phase1_index_teachers(
                bod.DatasetBuildConfig(
                    output_dir=str(tdp / "out_ok"),
                    teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                    raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                    raw_ab_sources=[], total_rows=8, mcts_rows=8, ab_rows=0,
                    ply_lt55_frac=1.0, ply_ge55_frac=0.0, num_buckets=4,
                ),
                work_probe,
                inv_perms,
            )
            self.assertEqual(p1["evalraw_provenance"], meta_v1)
            cfg_ok = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_ok"),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                raw_ab_sources=[], total_rows=8, mcts_rows=8, ab_rows=0,
                ply_lt55_frac=1.0, ply_ge55_frac=0.0, shard_size=8, num_buckets=4,
            )
            p2a = bod._phase2a_ingest_mcts(cfg_ok, work_probe, set(), inv_perms)
            self.assertEqual(p2a["raw_rows"], 12)
            self.assertEqual(p2a["kept_rows"], 8)  # dropped wt25=0, wt26=0, neg pol, NaN pol
            bod._phase3_and_4_blend_and_write(cfg_ok, work_probe, work_probe / "stage_out")
            self.assertEqual(list(work_probe.glob("tea_b*.bin")), [])
            self.assertEqual(list(work_probe.glob("raw_mcts_b*.bin")), [])
            self.assertEqual(list(work_probe.glob("raw_ab_b*.bin")), [])

            # 5. Same-FS publish uses zero-copy os.link when allow_hardlink=True, copies when allow_hardlink=False
            #    (keep_temp=True isolation), and falls back cleanly on EXDEV
            import errno
            import os as _os
            pub_a = tdp / "pub_link"
            pub_a.mkdir()
            stg_dir = work_probe / "stage_out"
            shard_p = next(stg_dir.glob("*.npz"))
            exp_shas = {shard_p.name: bod.sha256_file(shard_p)}
            bod._publish_staged_with_rollback(
                stg_dir, pub_a, build_id="linktest", shard_prefix="mix9_ds",
                expected_shas=exp_shas, audit_payload={"pass": True}, manifest_payload={}, overwrite=False,
                allow_hardlink=True,
            )
            self.assertEqual(bod.sha256_file(pub_a / shard_p.name), exp_shas[shard_p.name])
            # Verify samefile on filesystems supporting hardlinks
            probe_link = tdp / "probe_hl"
            try:
                _os.link(str(shard_p), str(probe_link))
                probe_link.unlink()
                self.assertTrue(_os.path.samefile(pub_a / shard_p.name, shard_p))
            except OSError:
                pass

            pub_iso = tdp / "pub_keep_temp"
            pub_iso.mkdir()
            bod._publish_staged_with_rollback(
                stg_dir, pub_iso, build_id="isotest", shard_prefix="mix9_ds",
                expected_shas=exp_shas, audit_payload={"pass": True}, manifest_payload={}, overwrite=False,
                allow_hardlink=False,
            )
            self.assertEqual(bod.sha256_file(pub_iso / shard_p.name), exp_shas[shard_p.name])
            self.assertFalse(_os.path.samefile(pub_iso / shard_p.name, shard_p))

            pub_b = tdp / "pub_fallback"
            pub_b.mkdir()
            with mock.patch.object(bod.os, "link", side_effect=OSError(errno.EXDEV, "simulated EXDEV")):
                bod._publish_staged_with_rollback(
                    stg_dir, pub_b, build_id="copytest", shard_prefix="mix9_ds",
                    expected_shas=exp_shas, audit_payload={"pass": True}, manifest_payload={}, overwrite=False,
                    allow_hardlink=True,
                )
            self.assertEqual(bod.sha256_file(pub_b / shard_p.name), exp_shas[shard_p.name])
            self.assertFalse(_os.path.samefile(pub_b / shard_p.name, shard_p))

            # 6. audit_dataset_from_disk detects global own/opp plane swap (odd-stone own > opp > 25%)
            #    while permitting minority KataGomo startPoses/pass rows (opp - own in {-1, +2})
            bad_parity_dir = tdp / "bad_parity"
            planes = np.zeros((1, 3, 225), dtype=np.uint8)
            planes[0, 0, :] = 1
            planes[0, 1, [0, 1]] = 1  # own=2, opp=1 at ply=3 -> 100% own > opp
            planes[0, 2, [2]] = 1
            bn_bad = np.packbits(planes, axis=2, bitorder="big")
            pol_bad = np.zeros((1, 225), dtype=np.int16)
            pol_bad[0, 10] = 30000
            _write_npz_shard(
                bad_parity_dir / "mix9_ds_0000.npz",
                [bn_bad[0]], [1], [[0.5, 0.3, 0.2]], [pol_bad[0]], policy_dtype=np.int16,
            )
            aud_bad = bod.audit_dataset_from_disk(bad_parity_dir, expected_total_rows=1)
            self.assertFalse(aud_bad["pass"])
            self.assertTrue(any("own/opp plane swap" in v for v in aud_bad["violations"]))
            self.assertEqual(aud_bad["invariants"]["odd_own_gt_opp_rows"], 1)

            # Real KataGomo MCTS has ~6-9% odd-stone rows with own=opp+1 (diff=-1) alongside >90% standard rows
            kata_parity_dir = tdp / "kata_parity"
            kp_boards, kp_stms, kp_wlds, kp_pols = [], [], [], []
            for k in range(10):
                pl = np.zeros((3, 225), dtype=np.uint8)
                pl[0, :] = 1
                if k == 0:
                    # 10% KataGomo pass/startPoses minority (own=2, opp=1 at ply=3)
                    pl[1, [0, 1]] = 1
                    pl[2, [2]] = 1
                else:
                    # 90% standard odd-stone boards (own=1, opp=2 at ply=3)
                    pl[1, [0]] = 1
                    pl[2, [1, 2]] = 1
                kp_boards.append(np.packbits(pl, axis=1, bitorder="big"))
                kp_stms.append(1)
                kp_wlds.append([0.5, 0.3, 0.2])
                p_k = np.zeros(225, dtype=np.int16)
                p_k[10] = 30000
                kp_pols.append(p_k)
            _write_npz_shard(
                kata_parity_dir / "mix9_ds_0000.npz",
                kp_boards, kp_stms, kp_wlds, kp_pols, policy_dtype=np.int16,
            )
            aud_kata = bod.audit_dataset_from_disk(kata_parity_dir, expected_total_rows=10)
            self.assertTrue(aud_kata["pass"], aud_kata["violations"])
            self.assertEqual(aud_kata["invariants"]["non_standard_parity_rows"], 1)
            self.assertEqual(aud_kata["invariants"]["odd_own_gt_opp_rows"], 1)
            self.assertAlmostEqual(aud_kata["invariants"]["odd_own_gt_opp_frac"], 0.1, places=4)

            # Mixed odd/even boundary cases: denominator must be odd_stone_rows (not total_rows)
            # and threshold must be strict (> 0.25), plus 0 odd-stone rows with opp-own=+2 must pass.
            def _make_board(n_own: int, n_opp: int) -> np.ndarray:
                pl = np.zeros((3, 225), dtype=np.uint8)
                pl[0, :] = 1
                if n_own:
                    pl[1, list(range(n_own))] = 1
                if n_opp:
                    pl[2, list(range(n_own, n_own + n_opp))] = 1
                return np.packbits(pl, axis=1, bitorder="big")

            def _audit_boards(name: str, pairs: list[tuple[int, int]]) -> dict:
                d = tdp / name
                bs = [_make_board(o, p) for o, p in pairs]
                pols = []
                for _ in pairs:
                    pk = np.zeros(225, dtype=np.int16)
                    pk[20] = 30000
                    pols.append(pk)
                _write_npz_shard(
                    d / "mix9_ds_0000.npz",
                    bs,
                    [-1 if ((o + p) & 1) == 0 else 1 for o, p in pairs],
                    [[0.5, 0.3, 0.2]] * len(pairs),
                    pols,
                    policy_dtype=np.int16,
                )
                return bod.audit_dataset_from_disk(d, expected_total_rows=len(pairs))

            # Exact 25% odd-stone own>opp (1/4) + 2 even rows -> PASS (strict > 0.25)
            aud_b1 = _audit_boards("boundary_25pct", [(2, 1), (1, 2), (1, 2), (1, 2), (2, 2), (1, 3)])
            self.assertTrue(aud_b1["pass"], aud_b1["violations"])
            self.assertEqual(aud_b1["invariants"]["odd_stone_rows"], 4)
            self.assertEqual(aud_b1["invariants"]["odd_own_gt_opp_rows"], 1)
            self.assertEqual(aud_b1["invariants"]["non_standard_parity_rows"], 2)  # (2,1) and (1,3)
            self.assertAlmostEqual(aud_b1["invariants"]["odd_own_gt_opp_frac"], 0.25, places=6)

            # 1/3 odd-stone own>opp (33.3% > 25%) diluted by 2 even rows (1/5 = 20% of total) -> FAIL
            aud_b2 = _audit_boards("boundary_33pct", [(2, 1), (1, 2), (1, 2), (2, 2), (2, 2)])
            self.assertFalse(aud_b2["pass"])
            self.assertTrue(any("own/opp plane swap" in v for v in aud_b2["violations"]))
            self.assertEqual(aud_b2["invariants"]["odd_stone_rows"], 3)

            # 0 odd-stone rows (all even, including opp-own=+2) -> PASS, frac=0.0
            aud_b3 = _audit_boards("boundary_zero_odd", [(2, 2), (1, 3)])
            self.assertTrue(aud_b3["pass"], aud_b3["violations"])
            self.assertEqual(aud_b3["invariants"]["odd_stone_rows"], 0)
            self.assertEqual(aud_b3["invariants"]["non_standard_parity_rows"], 1)
            self.assertEqual(aud_b3["invariants"]["odd_own_gt_opp_frac"], 0.0)

    def test_ab_min_max_ply_bounds_filtering_and_validation(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            ab_dir = tdp / "ab"
            tea_dir = tdp / "tea"
            ab_dir.mkdir()
            tea_dir.mkdir()

            # One 16-move non-terminal AB game starting at op=3 -> search plies 3..15 (13 records)
            moves = _make_strictly_non_terminal_moves(16, seed=777)
            rec = {
                "v": 2,
                "op": 3,
                "w": "D",
                "end": "draw_cap",
                "mv": [f"{x},{y}" for x, y in moves],
                "sc": [50] * 13,
                "dp": [14] * 13,
                "bd": [""] * 13,
                "pt": [0] * 13,
            }
            with gzip.open(ab_dir / "w00_s0000.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            # Build matching evalraw teacher for all 13 plies (3..15)
            bns, wlds, pols = [], [], []
            for ply in range(3, 16):
                bn, _ = _pack_board_from_moves(moves[:ply])
                bns.append(bn)
                wlds.append([0.55, 0.25, 0.20])
                p = np.zeros(225, dtype=np.float32)
                x, y = moves[ply]
                p[y * 15 + x] = 1.0
                pols.append(p)
            _write_evalraw_teacher(
                tea_dir / "w00_s0000.npz",
                bns,
                wlds,
                pols,
                teacher_meta={"model_sha256": "abc123", "symmetries": 8, "vcf": 1, "shortcircuit": True},
            )

            # Filter strictly to 5 <= ply <= 12 (8 kept; 5 dropped: plies 3,4,13,14,15)
            out_dir = tdp / "out_ab_bounds"
            cfg = bod.DatasetBuildConfig(
                output_dir=str(out_dir),
                teacher_sources=[bod.TeacherSourceSpec(name="tea_ab", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[],
                raw_ab_sources=[bod.RawAbSourceSpec(name="ab0", src_dir=str(ab_dir), default_version=2)],
                shard_prefix="mix9_ply",
                shard_size=100,
                num_buckets=2,
                total_rows=8,
                mcts_rows=0,
                ab_rows=8,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_min_ply=5,
                ab_max_ply=12,
            )
            man = bod.run_build(cfg)
            self.assertTrue(man["audit_pass"])
            self.assertEqual(man["total_written"], 8)
            self.assertEqual(man["phase2b_ab"]["dropped_ply_bounds_rows"], 5)
            self.assertEqual(man["ply_bands"]["ply_0_4"], 0)
            with np.load(out_dir / "mix9_ply_0000.npz") as z:
                unp = np.unpackbits(z["binaryInputNCHWPacked"][:, 1:3, :], axis=2, bitorder="big")[:, :, :225]
                stones = (unp[:, 0, :] | unp[:, 1, :]).sum(axis=1)
                self.assertEqual(int(stones.min()), 5)
                self.assertEqual(int(stones.max()), 12)

            # Validation rejects inverted, out-of-range, and non-int (bool/float) bounds
            for bad_min, bad_max in [(10, 5), (-1, 80), (5, 225), (True, 80), (5, 80.5)]:
                bad_cfg = bod.DatasetBuildConfig(
                    output_dir=str(tdp / "out_bad"),
                    teacher_sources=[bod.TeacherSourceSpec(name="tea_ab", src_dir=str(tea_dir), mode="evalraw_npz")],
                    raw_mcts_sources=[],
                    raw_ab_sources=[bod.RawAbSourceSpec(name="ab0", src_dir=str(ab_dir), default_version=2)],
                    total_rows=8,
                    mcts_rows=0,
                    ab_rows=8,
                    ply_lt55_frac=1.0,
                    ply_ge55_frac=0.0,
                    ab_min_ply=bad_min,
                    ab_max_ply=bad_max,
                )
                with self.assertRaises(ValueError):
                    bod.validate_build_config(bad_cfg)

            # YAML loader rejects bool/float/null ab_min_ply/ab_max_ply via _strict_int
            for bad_payload in (
                {"output_dir": str(tdp / "x"), "ab_min_ply": True},
                {"output_dir": str(tdp / "x"), "ab_max_ply": None},
            ):
                bad_yaml = tdp / "bad_bounds.yaml"
                bad_yaml.write_text(yaml.safe_dump(bad_payload), encoding="utf-8")
                with self.assertRaises(ValueError):
                    bod.load_build_config(bad_yaml)

    def test_pr27_shaping_validation_and_duplicate_yaml_keys(self) -> None:
        """PR #27: strict config validation rejects bool/null/NaN/unknown bands/dup keys/bad contracts."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea_dir = tdp / "tea"
            mcts_dir = tdp / "mcts"
            tea_dir.mkdir()
            mcts_dir.mkdir()
            mv = _make_strictly_non_terminal_moves(10, seed=401)
            bn, stm = _pack_board_from_moves(mv)
            pol = np.zeros(225, dtype=np.float32)
            occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
            pol[int(np.where(~occ)[0][0])] = 1.0
            _write_evalraw_teacher(tea_dir / "t0.npz", [bn], [[0.7, 0.2, 0.1]], [pol])
            _write_npz_shard(mcts_dir / "m0.npz", [bn], [stm], [[0.7, 0.2, 0.1]], [pol])

            def _base_cfg(**overrides):
                kw = dict(
                    output_dir=str(tdp / "out"),
                    teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea_dir), mode="evalraw_npz")],
                    raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                    raw_ab_sources=[],
                    total_rows=1,
                    mcts_rows=1,
                    ab_rows=0,
                    ply_lt55_frac=1.0,
                    ply_ge55_frac=0.0,
                )
                kw.update(overrides)
                return bod.DatasetBuildConfig(**kw)

            for bad_kw in (
                {"mcts_min_ply": 20, "mcts_max_ply": 10},
                {"mcts_min_ply": True},
                {"mcts_max_ply": 225},
                {"mcts_draw_keep_prob": True},
                {"mcts_draw_keep_prob": -0.01},
                {"mcts_draw_keep_prob": 1.01},
                {"mcts_draw_keep_prob": float("nan")},
                {"ab_draw_keep_prob": False},
                {"ab_draw_keep_prob": float("inf")},
                {"draw_threshold": 0.0},
                {"draw_threshold": 1.0},
                {"mcts_draw_keep_by_ply_band": {"35-45": 0.5}},
                {"mcts_draw_keep_by_ply_band": {"36-45": True}},
                {"ab_draw_keep_by_ply_band": {"36-45": 1.2}},
                {"contract_path": str(tdp / "c.yaml"), "auto_profile": False},
            ):
                with self.assertRaises(ValueError, msg=f"Expected ValueError for {bad_kw}"):
                    bod.validate_build_config(_base_cfg(**bad_kw))

            # Missing contract file raises FileNotFoundError before work begins
            with self.assertRaises(FileNotFoundError):
                bod.validate_build_config(_base_cfg(contract_path=str(tdp / "no_such_contract.yaml")))

            # Duplicate YAML keys in build config fail closed via load_yaml_strict
            dup_yaml = tdp / "dup.yaml"
            dup_yaml.write_text(
                f"output_dir: {str(tdp / 'out')}\nmcts_draw_keep_prob: 0.5\nmcts_draw_keep_prob: 1.0\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                bod.load_build_config(dup_yaml)

            # PR27-06: YAML merge keys (<<: *anchor) remain supported in build configs
            merge_yaml = tdp / "merge.yaml"
            merge_yaml.write_text(
                f"""
base_tea: &base_tea
  mode: evalraw_npz
output_dir: {str(tdp / 'out')}
teacher_sources:
  - <<: *base_tea
    name: t0
    src_dir: {str(tea_dir)}
raw_mcts_sources:
  - name: m0
    src_dir: {str(mcts_dir)}
raw_ab_sources: []
total_rows: 1
mcts_rows: 1
ab_rows: 0
ply_lt55_frac: 1.0
ply_ge55_frac: 0.0
""",
                encoding="utf-8",
            )
            cfg_merged = bod.load_build_config(merge_yaml)
            self.assertEqual(cfg_merged.teacher_sources[0].mode, "evalraw_npz")
            self.assertEqual(cfg_merged.teacher_sources[0].name, "t0")

    def test_pr27_mcts_ab_draw_shaping_ply_bounds_and_per_band_overrides(self) -> None:
        """PR #27: MCTS TD0 priority/fallback, AB legal 5-in-a-row/draw shaping, ply bounds, and per-band overrides."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea_dir = tdp / "tea"
            mcts_dir = tdp / "mcts"
            ab_dir = tdp / "ab"
            tea_dir.mkdir()
            mcts_dir.mkdir()
            ab_dir.mkdir()

            all_boards: list[np.ndarray] = []
            all_tea_wlds: list[list[float]] = []
            all_tea_pols: list[np.ndarray] = []

            m_boards: list[np.ndarray] = []
            m_stms: list[int] = []
            m_wlds: list[list[float]] = []
            m_td0s: list[list[float]] = []
            m_pols: list[np.ndarray] = []

            def _add_mcts(n_rows: int, ply: int, wld: list[float], td0: list[float], seed_base: int):
                for i in range(n_rows):
                    mv = _make_strictly_non_terminal_moves(ply, seed=seed_base + i)
                    bn, stm = _pack_board_from_moves(mv)
                    occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
                    pol = np.zeros(225, dtype=np.float32)
                    pol[int(np.where(~occ)[0][0])] = 1.0
                    m_boards.append(bn)
                    m_stms.append(stm)
                    m_wlds.append(wld)
                    m_td0s.append(td0)
                    m_pols.append(pol)
                    all_boards.append(bn)
                    all_tea_wlds.append(wld)
                    all_tea_pols.append(pol)

            # 1) Opposite TD0 vs WLD (PR27-08):
            # - 4 rows ply 20: TD0=[1,0,0] (decisive), WLD=[0.10,0.10,0.80] -> MUST BE KEPT when draw_keep=0
            # - 4 rows ply 20: TD0=[0,0,1] (draw), WLD=[0.85,0.10,0.05] -> MUST BE DROPPED when band draw_keep=0
            # - 2 rows ply 20: TD0=[0.25,0.25,0.50] (exactly == threshold 0.5) -> strictly > 0.5, so KEPT
            # - 2 rows ply 20: TD0=[0,0,0] (invalid) with WLD=[0.10,0.10,0.80] -> fallback to WLD -> DROPPED
            # - 2 rows ply 20: TD0=[NaN,0,0] (invalid) with WLD=[0.10,0.10,0.80] -> fallback to WLD -> DROPPED
            # - 6 rows ply 40: TD0=[0,0,1] (band 36-45) -> DROPPED when 36-45 draw_keep=0
            # - 4 rows ply 120: decisive, above mcts_max_ply=110 -> DROPPED by ply bounds
            _add_mcts(4, 20, [0.10, 0.10, 0.80], [1.0, 0.0, 0.0], 500)
            _add_mcts(4, 20, [0.85, 0.10, 0.05], [0.0, 0.0, 1.0], 550)
            _add_mcts(2, 20, [0.40, 0.10, 0.50], [0.25, 0.25, 0.50], 580)
            _add_mcts(2, 20, [0.10, 0.10, 0.80], [0.0, 0.0, 0.0], 600)
            _add_mcts(2, 20, [0.10, 0.10, 0.80], [float("nan"), 0.0, 0.0], 620)
            _add_mcts(6, 40, [0.10, 0.10, 0.80], [0.0, 0.0, 1.0], 700)
            _add_mcts(4, 120, [0.90, 0.05, 0.05], [1.0, 0.0, 0.0], 800)

            n_m = len(m_boards)
            gt_m = np.zeros((n_m, 27), dtype=np.float32)
            gt_m[:, 0:3] = np.array(m_td0s, dtype=np.float32)
            gt_m[:, 16:19] = np.array(m_wlds, dtype=np.float32)
            gt_m[:, 25:27] = 1.0
            pt_m = np.zeros((n_m, 1, 226), dtype=np.float32)
            pt_m[:, 0, :225] = np.stack(m_pols, axis=0)
            np.savez_compressed(
                mcts_dir / "mcts_0000.npz",
                binaryInputNCHWPacked=np.stack(m_boards, axis=0).astype(np.uint8),
                globalInputNC=np.array(m_stms, dtype=np.int8).reshape(n_m, 1),
                globalTargetsNC=gt_m,
                policyTargetsNCMove=pt_m,
            )

            # 2) Genuine legal AB games (PR27-08):
            # - Game A: legal 9-ply Black 5-in-a-row win (`w="B", end="five"`, Black on (3..7,7), White on (3..6,8))
            win_moves = [(3, 7), (3, 8), (4, 7), (4, 8), (5, 7), (5, 8), (6, 7), (6, 8), (7, 7)]
            b_chk = [0] * 225
            for idx_m, (mx, my) in enumerate(win_moves):
                col = 1 if (idx_m % 2 == 0) else 2
                b_chk[my * 15 + mx] = col
                if idx_m < len(win_moves) - 1:
                    self.assertFalse(check_five(b_chk, mx, my, col))
                else:
                    self.assertTrue(check_five(b_chk, mx, my, col))
            # - Game B: genuine non-terminal 44-move draw_cap game spanning ply 16..43 (covers both 16-25 and 36-45)
            draw_moves = _make_strictly_non_terminal_moves(44, seed=905)

            ab_games = [
                {
                    "v": 2,
                    "op": 3,
                    "w": "B",
                    "end": "five",
                    "mv": [f"{x},{y}" for x, y in win_moves],
                    "sc": [400] * 6,
                    "dp": [10] * 6,
                    "pt": [0] * 6,
                    "bd": [""] * 6,
                },
                {
                    "v": 2,
                    "op": 16,
                    "w": "D",
                    "end": "draw_cap",
                    "mv": [f"{x},{y}" for x, y in draw_moves],
                    "sc": [0] * 28,
                    "dp": [10] * 28,
                    "pt": [0] * 28,
                    "bd": [""] * 28,
                },
            ]
            for g in ab_games:
                op = g["op"]
                mvs_xy = [tuple(map(int, s.split(","))) for s in g["mv"]]
                for step in range(len(g["sc"])):
                    ply = op + step
                    bn, _ = _pack_board_from_moves(mvs_xy[:ply])
                    occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
                    pol = np.zeros(225, dtype=np.float32)
                    pol[int(np.where(~occ)[0][0])] = 1.0
                    all_boards.append(bn)
                    all_tea_wlds.append([0.85, 0.10, 0.05] if g["w"] == "B" else [0.10, 0.10, 0.80])
                    all_tea_pols.append(pol)
            with gzip.open(ab_dir / "ab_0000.jsonl.gz", "wt", encoding="utf-8") as fh:
                for g in ab_games:
                    fh.write(json.dumps(g) + "\n")

            _write_evalraw_teacher(tea_dir / "tea_0000.npz", all_boards, all_tea_wlds, all_tea_pols)

            # Drop all MCTS draws (`mcts_draw_keep_prob=0.0`):
            # - 4 ply-120 dropped by mcts_max_ply=110
            # - 4 (TD0 draw) + 2 (TD0=0 fallback) + 2 (TD0=NaN fallback) + 6 (ply 40 TD0 draw) = 14 dropped by shaping
            # - 4 (TD0 decisive despite WLD_D=0.80) + 2 (TD0_D == 0.5 exact boundary) = 6 MCTS rows KEPT!
            # AB draw shaping: `ab_draw_keep_prob=0.0` with per-band override `{"16-25": 1.0}`:
            # - 6 decisive win rows (ply 3..8) KEPT
            # - 10 draw rows in band 16-25 KEPT, 18 draw rows in 26-35/36-45 (ply 26..43) DROPPED!
            out_dir = tdp / "out_shaped"
            cfg = bod.DatasetBuildConfig(
                output_dir=str(out_dir),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                raw_ab_sources=[bod.RawAbSourceSpec(name="a0", src_dir=str(ab_dir), default_version=2)],
                shard_prefix="shaped",
                shard_size=100,
                num_buckets=2,
                total_rows=22,
                mcts_rows=6,
                ab_rows=16,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                mcts_max_ply=110,
                mcts_draw_keep_prob=0.0,
                ab_draw_keep_prob=0.0,
                ab_draw_keep_by_ply_band={"16-25": 1.0},
                seed=77,
            )
            man = bod.run_build(cfg)
            self.assertTrue(man["audit_pass"])
            self.assertEqual(man["total_written"], 22)
            self.assertEqual(man["phase2a_mcts"]["dropped_ply_bounds_rows"], 4)
            self.assertEqual(man["phase2a_mcts"]["dropped_draw_shaping_rows"], 14)
            self.assertEqual(man["phase2b_ab"]["dropped_draw_shaping_rows"], 18)
            prof = json.loads((out_dir / "profile.json").read_text(encoding="utf-8"))
            self.assertEqual(prof["ply_bands"]["36-45"]["count"], 0)
            self.assertEqual(prof["ply_bands"]["111+"]["count"], 0)
            self.assertEqual(prof["ply_bands"]["16-25"]["count"], 16)
            # PR27-12: verify TD0-decisive rows (WLD_D=0.80, NOT WLD_D=0.05) were kept!
            # Kept 16-25 rows = 4 MCTS (WLD_D=0.80) + 2 MCTS (WLD_D=0.50) + 10 AB draw (~0.66 D) -> mean_d > 0.65
            # (If WLD were mistakenly used instead of TD0, MCTS 16-25 D would be 0.05*4+0.50*2 and band mean_d < 0.50.)
            self.assertGreater(prof["ply_bands"]["16-25"]["mean_d"], 0.65)

            # Verify MCTS per-ply-band override (`mcts_draw_keep_by_ply_band={"36-45": 0.0}` with base 1.0)
            cfg_mband = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_mband"),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                raw_ab_sources=[],
                total_rows=14,
                mcts_rows=14,
                ab_rows=0,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                mcts_max_ply=110,
                mcts_draw_keep_prob=1.0,
                mcts_draw_keep_by_ply_band={"36-45": 0.0},
                seed=77,
            )
            dr_mband = bod.run_build(cfg_mband, dry_run=True)
            self.assertTrue(dr_mband["pass"])
            self.assertEqual(dr_mband["phase2a_mcts"]["dropped_draw_shaping_rows"], 6)
            self.assertEqual(dr_mband["profile"]["ply_bands"]["36-45"]["count"], 0)
            self.assertEqual(dr_mband["profile"]["ply_bands"]["16-25"]["count"], 14)

            # Fractional keep prob is 100% deterministic for a fixed seed across two dry-runs
            cfg_frac = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_frac"),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                raw_ab_sources=[bod.RawAbSourceSpec(name="a0", src_dir=str(ab_dir), default_version=2)],
                total_rows=10,
                mcts_rows=5,
                ab_rows=5,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                mcts_max_ply=110,
                mcts_draw_keep_prob=0.5,
                ab_draw_keep_prob=0.5,
                max_row_deficit=10,
                seed=1234,
            )
            dr1 = bod.run_build(cfg_frac, dry_run=True)
            dr2 = bod.run_build(cfg_frac, dry_run=True)
            self.assertEqual(dr1["phase2a_mcts"]["dropped_draw_shaping_rows"], dr2["phase2a_mcts"]["dropped_draw_shaping_rows"])
            self.assertEqual(dr1["phase2b_ab"]["dropped_draw_shaping_rows"], dr2["phase2b_ab"]["dropped_draw_shaping_rows"])
            self.assertEqual(dr1["profile"]["global"], dr2["profile"]["global"])

    def test_pr27_auto_profile_contract_gate_rollback_and_dry_run_parity(self) -> None:
        """PR #27: multi-shard oversubscribed dry-run parity (PR27-01), empty --contract fail-closed (PR27-02), and odd-parity audit (PR27-03)."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea_dir = tdp / "tea"
            mcts_dir = tdp / "mcts"
            ab_dir = tdp / "ab"
            tea_dir.mkdir()
            mcts_dir.mkdir()
            ab_dir.mkdir()

            # Build 80 heterogeneous MCTS candidates (non-uniform WLD spanning 0.05..0.85, plies 18..42)
            # + 40 heterogeneous AB candidates across 4 buckets -> sample 60 rows across 4 shards (shard_size=15).
            # This oversubscribed multi-shard setup directly catches PR27-01 RNG drift!
            all_boards: list[np.ndarray] = []
            all_tea_wlds: list[list[float]] = []
            all_tea_pols: list[np.ndarray] = []

            m_boards: list[np.ndarray] = []
            m_stms: list[int] = []
            m_wlds: list[list[float]] = []
            m_pols: list[np.ndarray] = []
            for i in range(80):
                ply = 18 + (i % 25)
                mv = _make_strictly_non_terminal_moves(ply, seed=1100 + i)
                bn, stm = _pack_board_from_moves(mv)
                occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
                pol = np.zeros(225, dtype=np.float32)
                pol[int(np.where(~occ)[0][0])] = 1.0
                d_val = round(0.05 + 0.80 * ((i * 7) % 19) / 18.0, 4)
                w_val = round((1.0 - d_val) * (0.85 if i % 2 == 0 else 0.15), 4)
                l_val = round(1.0 - d_val - w_val, 4)
                wld = [w_val, l_val, d_val]
                m_boards.append(bn)
                m_stms.append(stm)
                m_wlds.append(wld)
                m_pols.append(pol)
                all_boards.append(bn)
                all_tea_wlds.append(wld)
                all_tea_pols.append(pol)
            _write_npz_shard(mcts_dir / "m0.npz", m_boards, m_stms, m_wlds, m_pols)

            # 2 AB draw_cap games yielding 40 heterogeneous candidate plies (20 each)
            ab_games = []
            for g_idx in range(2):
                mvs = _make_strictly_non_terminal_moves(36, seed=1500 + g_idx)
                op = 16
                n_sc = 20
                for step in range(n_sc):
                    ply = op + step
                    bn, _ = _pack_board_from_moves(mvs[:ply])
                    occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
                    pol = np.zeros(225, dtype=np.float32)
                    pol[int(np.where(~occ)[0][0])] = 1.0
                    d_val = 0.15 if g_idx == 0 else 0.70
                    wld = [round(0.6 * (1.0 - d_val), 4), round(0.4 * (1.0 - d_val), 4), d_val]
                    all_boards.append(bn)
                    all_tea_wlds.append(wld)
                    all_tea_pols.append(pol)
                ab_games.append(
                    {
                        "v": 2,
                        "op": op,
                        "w": "D",
                        "end": "draw_cap",
                        "mv": [f"{x},{y}" for x, y in mvs],
                        "sc": [200 if g_idx == 0 else 0] * n_sc,
                        "dp": [10] * n_sc,
                        "pt": [0] * n_sc,
                        "bd": [""] * n_sc,
                    }
                )
            with gzip.open(ab_dir / "ab0.jsonl.gz", "wt", encoding="utf-8") as fh:
                for g in ab_games:
                    fh.write(json.dumps(g) + "\n")

            _write_evalraw_teacher(tea_dir / "t0.npz", all_boards, all_tea_wlds, all_tea_pols)

            pass_contract = tdp / "pass.yaml"
            pass_contract.write_text(
                yaml.safe_dump({"schema_version": 1, "name": "ok_draw", "rules": [{"metric": "global.mean_d", "max": 0.90}]}),
                encoding="utf-8",
            )
            fail_contract = tdp / "fail.yaml"
            fail_contract.write_text(
                yaml.safe_dump({"schema_version": 1, "name": "tight_draw", "rules": [{"metric": "global.mean_d", "max": 0.05}]}),
                encoding="utf-8",
            )

            out_dir = tdp / "ds_out"
            cfg_yaml = tdp / "build.yaml"
            cfg_yaml.write_text(
                yaml.safe_dump(
                    {
                        "output_dir": str(out_dir),
                        "teacher_sources": [{"name": "t", "src_dir": str(tea_dir), "mode": "evalraw_npz"}],
                        "raw_mcts_sources": [{"name": "m", "src_dir": str(mcts_dir)}],
                        "raw_ab_sources": [{"name": "a", "src_dir": str(ab_dir), "default_version": 2}],
                        "shard_prefix": "mix9_pr27",
                        "shard_size": 15,
                        "num_buckets": 4,
                        "total_rows": 60,
                        "mcts_rows": 40,
                        "ab_rows": 20,
                        "ply_lt55_frac": 1.0,
                        "ply_ge55_frac": 0.0,
                        "contract_path": str(pass_contract),
                        "seed": 42,
                    }
                ),
                encoding="utf-8",
            )

            # 1. PR27-02: explicit empty/whitespace --contract MUST fail closed (exit 2) instead of disabling YAML contract
            for empty_arg in ("", "   "):
                rc_empty = bod.main(["build", "--config", str(cfg_yaml), "--contract", empty_arg, "--dry-run"])
                self.assertEqual(rc_empty, 2)
                self.assertFalse(out_dir.exists())

            # 2. CLI --dry-run (PASS) must NOT create output_dir
            rc_dry_pass = bod.main(["build", "--config", str(cfg_yaml), "--dry-run"])
            self.assertEqual(rc_dry_pass, 0)
            self.assertFalse(out_dir.exists())

            # 3. CLI --dry-run (FAIL contract) returns exit code 2 and does NOT create output_dir
            rc_dry_fail = bod.main(["build", "--config", str(cfg_yaml), "--contract", str(fail_contract), "--dry-run"])
            self.assertEqual(rc_dry_fail, 2)
            self.assertFalse(out_dir.exists())

            # 4. PR27-01: oversubscribed multi-shard dry-run profile MUST match real build profile bit-for-bit!
            cfg_obj = bod.load_build_config(cfg_yaml)
            dry_man = bod.run_build(cfg_obj, dry_run=True)
            real_man = bod.run_build(cfg_obj, dry_run=False)
            self.assertTrue(dry_man["pass"])
            self.assertTrue(real_man["audit_pass"])
            self.assertTrue(real_man["contract_check"]["pass"])
            self.assertEqual(real_man["num_shards"], 4)
            self.assertTrue((out_dir / "profile.json").is_file())
            self.assertTrue((out_dir / "dataset_report.html").is_file())

            real_prof = json.loads((out_dir / "profile.json").read_text(encoding="utf-8"))
            self.assertEqual(real_prof["dataset_dir"], str(out_dir.resolve()))
            self.assertNotIn("staged_out", real_prof["dataset_dir"])
            self.assertEqual(dry_man["profile"]["global"], real_prof["global"])
            self.assertEqual(dry_man["profile"]["ply_bands"], real_prof["ply_bands"])
            self.assertEqual(dry_man["profile"]["geometry"], real_prof["geometry"])
            self.assertEqual(dry_man["profile"]["integrity"], real_prof["integrity"])
            self.assertEqual(dry_man["mcts"]["unique_boards"], real_man["mcts"]["unique_boards"])
            self.assertEqual(dry_man["ab"]["unique_boards"], real_man["ab"]["unique_boards"])
            html_txt = (out_dir / "dataset_report.html").read_text(encoding="utf-8")
            self.assertIn("<svg", html_txt)
            self.assertNotIn("https://", html_txt)

            # 5. Real build with failing contract & overwrite=True must leave existing out_dir completely untouched!
            orig_audit = (out_dir / "audit.json").read_text(encoding="utf-8")
            orig_prof = (out_dir / "profile.json").read_text(encoding="utf-8")
            cfg_fail = bod.load_build_config(cfg_yaml)
            cfg_fail.overwrite = True
            cfg_fail.contract_path = str(fail_contract)
            with self.assertRaisesRegex(bod.DatasetAuditError, "distribution contract"):
                bod.run_build(cfg_fail)
            self.assertEqual((out_dir / "audit.json").read_text(encoding="utf-8"), orig_audit)
            self.assertEqual((out_dir / "profile.json").read_text(encoding="utf-8"), orig_prof)

            # 6. Overwrite with auto_profile=False removes stale profile.json & dataset_report.html
            cfg_no_prof = bod.load_build_config(cfg_yaml)
            cfg_no_prof.overwrite = True
            cfg_no_prof.auto_profile = False
            cfg_no_prof.contract_path = ""
            bod.run_build(cfg_no_prof)
            self.assertFalse((out_dir / "profile.json").exists())
            self.assertFalse((out_dir / "dataset_report.html").exists())

            # 7. PR27-03: dry-run catches swapped own/opp planes (odd_own_gt_opp_frac > 0.25) matching formal audit!
            bad_mcts_dir = tdp / "bad_mcts"
            bad_tea_dir = tdp / "bad_tea"
            bad_mcts_dir.mkdir()
            bad_tea_dir.mkdir()
            sw_boards, sw_stms, sw_wlds, sw_pols = [], [], [], []
            for i in range(10):
                mv = _make_strictly_non_terminal_moves(11, seed=1800 + i)
                bn, stm = _pack_board_from_moves(mv)
                if i < 4:  # 40% odd-stone rows have own/opp swapped -> own > opp
                    bn = bn.copy()
                    bn[1], bn[2] = bn[2].copy(), bn[1].copy()
                occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
                pol = np.zeros(225, dtype=np.float32)
                pol[int(np.where(~occ)[0][0])] = 1.0
                sw_boards.append(bn)
                sw_stms.append(stm)
                sw_wlds.append([0.6, 0.2, 0.2])
                sw_pols.append(pol)
            _write_npz_shard(bad_mcts_dir / "sw0.npz", sw_boards, sw_stms, sw_wlds, sw_pols)
            _write_evalraw_teacher(bad_tea_dir / "swt0.npz", sw_boards, sw_wlds, sw_pols)
            cfg_sw = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out_sw"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(bad_tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(bad_mcts_dir))],
                raw_ab_sources=[],
                total_rows=10,
                mcts_rows=10,
                ab_rows=0,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                num_buckets=2,
            )
            dry_sw = bod.run_build(cfg_sw, dry_run=True)
            self.assertFalse(dry_sw["pass"])
            self.assertTrue(any("plane swap" in v for v in dry_sw["violations"]))

    def test_pr27_katago_sha256_provenance_consistency_and_mismatch_fail_closed(self) -> None:
        """PR #27: build_dataset records katago_sha256 provenance and fails closed on binary mismatch."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            _, inv_perms = _build_d4_tables()
            mv = _make_strictly_non_terminal_moves(10, seed=1300)
            bn, _ = _pack_board_from_moves(mv)
            occ = np.unpackbits(bn[1] | bn[2], count=225, bitorder="big").astype(bool)
            pol = np.zeros(225, dtype=np.float32)
            pol[int(np.where(~occ)[0][0])] = 1.0

            base_meta = {"model_sha256": "m_aaa", "symmetries": 8, "vcf": 1, "shortcircuit": True, "fastcuda_mode": ""}

            # 1. Both shards share same katago_sha256 -> coverage 2/2
            d_ok = tdp / "tea_ok"
            _write_evalraw_teacher(d_ok / "s0.npz", [bn], [[0.6, 0.3, 0.1]], [pol], teacher_meta={**base_meta, "katago_sha256": "k_111"})
            _write_evalraw_teacher(d_ok / "s1.npz", [bn], [[0.6, 0.3, 0.1]], [pol], teacher_meta={**base_meta, "katago_sha256": "k_111"})
            cfg_ok = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out1"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(d_ok), mode="evalraw_npz")],
                raw_mcts_sources=[],
                raw_ab_sources=[],
                num_buckets=2,
            )
            w1 = tdp / "w1"
            w1.mkdir()
            p1 = bod._phase1_index_teachers(cfg_ok, w1, inv_perms)
            self.assertEqual(p1["evalraw_provenance"]["katago_sha256"], "k_111")
            self.assertEqual(p1["evalraw_provenance"]["katago_sha256_coverage"], "2/2")

            # 2. Legacy shard (no katago_sha256) + new shard (k_111) -> allowed with explicit partial coverage 1/2
            d_mix = tdp / "tea_mix"
            _write_evalraw_teacher(d_mix / "s0.npz", [bn], [[0.6, 0.3, 0.1]], [pol], teacher_meta=base_meta)
            _write_evalraw_teacher(d_mix / "s1.npz", [bn], [[0.6, 0.3, 0.1]], [pol], teacher_meta={**base_meta, "katago_sha256": "k_111"})
            cfg_mix = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out2"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(d_mix), mode="evalraw_npz")],
                raw_mcts_sources=[],
                raw_ab_sources=[],
                num_buckets=2,
            )
            w2 = tdp / "w2"
            w2.mkdir()
            p2 = bod._phase1_index_teachers(cfg_mix, w2, inv_perms)
            self.assertEqual(p2["evalraw_provenance"]["katago_sha256"], "k_111")
            self.assertEqual(p2["evalraw_provenance"]["katago_sha256_coverage"], "1/2")

            # 3. Conflicting katago_sha256 (k_111 vs k_222) -> FAIL CLOSED
            d_bad = tdp / "tea_bad"
            _write_evalraw_teacher(d_bad / "s0.npz", [bn], [[0.6, 0.3, 0.1]], [pol], teacher_meta={**base_meta, "katago_sha256": "k_111"})
            _write_evalraw_teacher(d_bad / "s1.npz", [bn], [[0.6, 0.3, 0.1]], [pol], teacher_meta={**base_meta, "katago_sha256": "k_222"})
            cfg_bad = bod.DatasetBuildConfig(
                output_dir=str(tdp / "out3"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(d_bad), mode="evalraw_npz")],
                raw_mcts_sources=[],
                raw_ab_sources=[],
                num_buckets=2,
            )
            w3 = tdp / "w3"
            w3.mkdir()
            with self.assertRaisesRegex(bod.DatasetAuditError, "katago_sha256 mismatch"):
                bod._phase1_index_teachers(cfg_bad, w3, inv_perms)

    def test_decoupled_kd_phase_policy_and_temperature_validation(self) -> None:
        """Validate strict fail-closed parsing and numerically safe temperature scaling."""
        # 1. Numerically safe temperature scaling (including extreme T=0.05 without underflow)
        p_tiny = np.zeros((2, bod.HW), dtype=np.float32)
        p_tiny[0, 10] = 2e-10
        p_tiny[0, 11] = 1e-10
        p_tiny[1, 20] = 0.6
        p_tiny[1, 21] = 0.4
        # T=1.0 fast-path identity
        out_id = bod._apply_policy_temperature(p_tiny, 1.0)
        np.testing.assert_array_equal(out_id, p_tiny)
        # Extreme T=0.05: max-scaled power prevents underflow and preserves exact zeros
        out_sharp = bod._apply_policy_temperature(p_tiny, 0.05)
        self.assertTrue(np.all(np.isfinite(out_sharp)))
        self.assertAlmostEqual(float(out_sharp[0].sum()), 1.0, places=5)
        self.assertGreater(float(out_sharp[0, 10]), 0.99999)
        self.assertEqual(float(out_sharp[0, 0]), 0.0)
        # T=0.65 exact closed-form check on row 1
        out_065 = bod._apply_policy_temperature(p_tiny, 0.65)
        w0 = 0.6 ** (1.0 / 0.65)
        w1 = 0.4 ** (1.0 / 0.65)
        self.assertAlmostEqual(float(out_065[1, 20]), w0 / (w0 + w1), places=5)
        self.assertAlmostEqual(float(out_065[1, 21]), w1 / (w0 + w1), places=5)

        # 2. Strict validation on a valid baseline config rejects silent no-ops, bools, NaN/Inf, out-of-range values
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea_d = tdp / "dummy_tea"
            mcts_d = tdp / "dummy_mcts"
            tea_d.mkdir()
            mcts_d.mkdir()
            base_kwargs = dict(
                output_dir=str(tdp / "out_val"),
                teacher_sources=[bod.TeacherSourceSpec(name="t0", src_dir=str(tea_d), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_d))],
                raw_ab_sources=[],
                total_rows=10,
                mcts_rows=10,
                ab_rows=0,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
            )
            # Confirm baseline itself passes full validation (eliminates false positives)
            bod.validate_build_config(bod.DatasetBuildConfig(**base_kwargs))

            # Fail closed when early alpha or early temp is set without mcts_pol_early_max_ply
            with self.assertRaisesRegex(ValueError, "mcts_pol_kd_alpha_early requires mcts_pol_early_max_ply"):
                bod.validate_build_config(bod.DatasetBuildConfig(**base_kwargs, mcts_pol_kd_alpha_early=0.60))
            with self.assertRaisesRegex(ValueError, "mcts_pol_early_temp != 1.0 requires mcts_pol_early_max_ply"):
                bod.validate_build_config(bod.DatasetBuildConfig(**base_kwargs, mcts_pol_early_temp=0.65))

            # Reject non-positive / non-finite temps, out-of-range alphas/plies, and bools (matching exact key name)
            for key_name, bad_val in (
                ("ab_policy_temp", 0.0),
                ("ab_policy_temp", -0.5),
                ("ab_policy_temp", float("nan")),
                ("ab_policy_temp", float("inf")),
                ("ab_policy_temp", True),
                ("mcts_pol_late_temp", 0.0),
                ("mcts_val_kd_alpha", 1.2),
                ("mcts_pol_kd_alpha", -0.1),
                ("ab_val_kd_alpha", True),
                ("ab_wm_kd_alpha", float("nan")),
                ("mcts_pol_early_max_ply", -1),
                ("mcts_pol_early_max_ply", bod.HW),
                ("mcts_pol_early_max_ply", True),
            ):
                with self.assertRaisesRegex(ValueError, key_name, msg=f"Should reject {key_name}={bad_val!r}"):
                    bod.validate_build_config(bod.DatasetBuildConfig(**base_kwargs, **{key_name: bad_val}))

            # Valid phase-split YAML round-trips via load_build_config and rejects YAML bools
            ok_yaml = tdp / "ok.yaml"
            ok_yaml.write_text(
                "\n".join(
                    [
                        "output_dir: out_ok",
                        "total_rows: 10",
                        "mcts_rows: 10",
                        "ab_rows: 0",
                        "ply_lt55_frac: 1.0",
                        "ply_ge55_frac: 0.0",
                        "kd_alpha: 0.75",
                        "mcts_val_kd_alpha: 0.80",
                        "mcts_pol_kd_alpha: 0.20",
                        "mcts_pol_early_max_ply: 12",
                        "mcts_pol_kd_alpha_early: 0.60",
                        "mcts_pol_early_temp: 0.65",
                        "mcts_pol_late_temp: 1.0",
                        "ab_val_kd_alpha: 0.35",
                        "ab_wm_kd_alpha: 0.55",
                        "ab_policy_temp: 0.65",
                        "teacher_sources:",
                        "  - name: t0",
                        f"    src_dir: {tea_d.as_posix()}",
                        "    mode: evalraw_npz",
                        "raw_mcts_sources:",
                        "  - name: m0",
                        f"    src_dir: {mcts_d.as_posix()}",
                        "raw_ab_sources: []",
                    ]
                ),
                encoding="utf-8",
            )
            cfg = bod.load_build_config(ok_yaml)
            bod.validate_build_config(cfg)
            self.assertEqual(cfg.mcts_pol_early_max_ply, 12)
            self.assertAlmostEqual(cfg.mcts_pol_kd_alpha, 0.20)
            self.assertAlmostEqual(cfg.mcts_pol_kd_alpha_early, 0.60)
            self.assertAlmostEqual(cfg.mcts_pol_early_temp, 0.65)
            self.assertAlmostEqual(cfg.ab_policy_temp, 0.65)

            bad_yaml = tdp / "bad_bool.yaml"
            bad_yaml.write_text(
                ok_yaml.read_text(encoding="utf-8").replace("mcts_pol_early_max_ply: 12", "mcts_pol_early_max_ply: true"),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "mcts_pol_early_max_ply"):
                bod.load_build_config(bad_yaml)

    def test_decoupled_kd_phase_policy_and_ab_temperature_end_to_end(self) -> None:
        """Verify exact MCTS ply=12/13 phase-split, pairwise-distinct decoupled AB value/wm alphas, full 225-cell D4 policy vectors, and provenance."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea_dir = tdp / "tea"
            mcts_dir = tdp / "mcts"
            ab_dir = tdp / "ab"
            tea_dir.mkdir()
            mcts_dir.mkdir()
            ab_dir.mkdir()

            from datagen.momoku_ab_datagen import check_five

            _, inv_perms = _build_d4_tables()

            def _canon_pol(bn_3ch: np.ndarray, pol_225: np.ndarray) -> np.ndarray:
                _, _, syms = bod.d4_canonical_key_and_sym_from_packed(bn_3ch[None, :, :])
                return pol_225[inv_perms[int(syms[0])]]

            all_boards: list[np.ndarray] = []
            all_tea_wlds: list[list[float]] = []
            all_tea_pols: list[np.ndarray] = []

            # 2 MCTS rows at adjacent boundary plies: ply=12 (<=12 early) and ply=13 (>12 late)
            m_boards, m_stms, m_wlds, m_pols = [], [], [], []
            mcts_expected: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
            for idx, ply in enumerate((12, 13)):
                mvs = _make_strictly_non_terminal_moves(ply, seed=2100 + idx)
                bn, stm = _pack_board_from_moves(mvs)
                occ = np.unpackbits(bn[1] | bn[2], count=bod.HW, bitorder="big").astype(bool)
                empties = np.where(~occ)[0]
                c0, c1, c2 = int(empties[0]), int(empties[1]), int(empties[2])
                tea_pol = np.zeros(bod.HW, dtype=np.float32)
                tea_pol[c0], tea_pol[c1], tea_pol[c2] = 0.50, 0.30, 0.20
                raw_pol = np.zeros(bod.HW, dtype=np.float32)
                raw_pol[c0], raw_pol[c1], raw_pol[c2] = 0.10, 0.80, 0.10
                tea_wld = [0.60, 0.20, 0.20]
                raw_wld = [0.20, 0.70, 0.10]
                m_boards.append(bn)
                m_stms.append(stm)
                m_wlds.append(raw_wld)
                m_pols.append(raw_pol)
                all_boards.append(bn)
                all_tea_wlds.append(tea_wld)
                all_tea_pols.append(tea_pol)
                mcts_expected[ply] = (bn, np.array(tea_wld), np.array(raw_wld), tea_pol, raw_pol)
            _write_npz_shard(mcts_dir / "m0.npz", m_boards, m_stms, m_wlds, m_pols)

            # Construct a true 16-ply AB game: plies 0..14 strictly non-terminal, move 16 (white) completes exact 5-in-a-row!
            # White plays (2,2),(3,2),(4,2),(5,2) on plies 1,3,5,7, and completes (6,2) on ply 15 (16th move).
            # Black & other white moves placed far apart with no 5-in-a-row.
            ab_mvs = [
                (0, 0), (2, 2),  # ply 0 B, 1 W
                (0, 2), (3, 2),  # ply 2 B, 3 W
                (0, 4), (4, 2),  # ply 4 B, 5 W
                (0, 6), (5, 2),  # ply 6 B, 7 W
                (2, 8), (10, 10),  # ply 8 B, 9 W
                (4, 8), (10, 12),  # ply 10 B, 11 W
                (6, 8), (12, 10),  # ply 12 B, 13 W
                (8, 8), (6, 2),  # ply 14 B, 15 W -> exact horizontal 5-in-a-row on row 2!
            ]
            # Verify exact terminal semantics via real momoku_ab_datagen.check_five()
            board_chk = [0] * bod.HW
            for mi, (mx, my) in enumerate(ab_mvs):
                color = 1 if (mi % 2 == 0) else 2
                board_chk[my * bod.BOARD_SIZE + mx] = color
                if mi < 15:
                    self.assertFalse(check_five(board_chk, mx, my, color), f"Unexpected early five at ply {mi}")
                else:
                    self.assertTrue(check_five(board_chk, mx, my, color), "Final white move must complete five")

            ab_expected: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray, int | None]] = {}
            for ply, sc in ((14, 100), (15, 25000)):
                bn, _ = _pack_board_from_moves(ab_mvs[:ply])
                occ = np.unpackbits(bn[1] | bn[2], count=bod.HW, bitorder="big").astype(bool)
                empties = np.where(~occ)[0]
                next_x, next_y = ab_mvs[ply]
                wm_cell = next_y * bod.BOARD_SIZE + next_x if sc >= 20000 else None
                others = [int(c) for c in empties if int(c) != wm_cell][:2]
                tea_pol = np.zeros(bod.HW, dtype=np.float32)
                if wm_cell is not None:
                    tea_pol[wm_cell] = 0.20
                    tea_pol[others[0]] = 0.50
                    tea_pol[others[1]] = 0.30
                else:
                    tea_pol[others[0]] = 0.70
                    tea_pol[others[1]] = 0.30
                tea_wld = [0.50, 0.30, 0.20]
                all_boards.append(bn)
                all_tea_wlds.append(tea_wld)
                all_tea_pols.append(tea_pol)
                ab_expected[ply] = (bn, np.array(tea_wld), tea_pol, wm_cell)

            ab_game = {
                "v": 2,
                "op": 14,
                "w": "W",
                "end": "five",
                "mv": [f"{x},{y}" for x, y in ab_mvs],
                "sc": [100, 25000],
                "dp": [10, 10],
                "pt": [0, 0],
                "bd": ["", ""],
            }
            with gzip.open(ab_dir / "ab0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(ab_game) + "\n")

            _write_evalraw_teacher(tea_dir / "t0.npz", all_boards, all_tea_wlds, all_tea_pols)

            # All 6 alpha weights are pairwise distinct (0.75, 0.80, 0.60, 0.20, 0.35, 0.55) to catch any accidental fallback!
            out_dir = tdp / "out_decoupled"
            cfg = bod.DatasetBuildConfig(
                output_dir=str(out_dir),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                raw_ab_sources=[bod.RawAbSourceSpec(name="a0", src_dir=str(ab_dir), default_version=2)],
                total_rows=4,
                mcts_rows=2,
                ab_rows=2,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                num_buckets=2,
                shard_size=10,
                kd_alpha=0.75,
                mcts_val_kd_alpha=0.80,
                mcts_pol_early_max_ply=12,
                mcts_pol_kd_alpha_early=0.60,
                mcts_pol_early_temp=0.65,
                mcts_pol_kd_alpha=0.20,
                mcts_pol_late_temp=1.0,
                ab_val_kd_alpha=0.35,
                ab_wm_kd_alpha=0.55,
                ab_policy_temp=0.65,
                seed=42,
            )
            man = bod.run_build(cfg)
            self.assertTrue(man["audit_pass"])
            self.assertEqual(man["total_written"], 4)

            # Check provenance surfaced in profile.json
            prof = json.loads((out_dir / "profile.json").read_text(encoding="utf-8"))
            prov_m = prof["provenance"]["manifest"]
            self.assertEqual(prov_m["mcts_pol_early_max_ply"], 12)
            self.assertAlmostEqual(prov_m["mcts_pol_kd_alpha_early"], 0.60)
            self.assertAlmostEqual(prov_m["mcts_pol_kd_alpha"], 0.20)
            self.assertAlmostEqual(prov_m["mcts_val_kd_alpha"], 0.80)
            self.assertAlmostEqual(prov_m["ab_val_kd_alpha"], 0.35)
            self.assertAlmostEqual(prov_m["ab_wm_kd_alpha"], 0.55)
            self.assertAlmostEqual(prov_m["ab_policy_temp"], 0.65)

            # Reload shards and verify full 225-cell D4-canonicalized policy vector & exact WLD on every row!
            with np.load(out_dir / "mix9_ds_0000.npz") as z:
                bn = z["binaryInputNCHWPacked"].copy()
                gt = z["globalTargetsNC"][:, 16:19].copy()
                pt = z["policyTargetsNCMove"][:, 0, :bod.HW].astype(np.float64) / float(bod.DEFAULT_POLICY_SUM)
            plys = np.unpackbits(bn[:, 1:3, :], axis=2, bitorder="big")[:, :, :bod.HW].sum(axis=(1, 2))

            by_ply = {int(plys[i]): (gt[i], pt[i]) for i in range(len(plys))}
            self.assertEqual(set(by_ply.keys()), {12, 13, 14, 15})

            # MCTS ply=12 (inclusive early boundary): val=0.80, pol=(0.60*tea+0.40*raw)^(1/0.65)
            bn12, tw12, rw12, tp12, rp12 = mcts_expected[12]
            np.testing.assert_allclose(by_ply[12][0], 0.80 * tw12 + 0.20 * rw12, atol=2e-3)
            exp_p12 = _canon_pol(bn12, bod._apply_policy_temperature((0.60 * tp12 + 0.40 * rp12)[None, :], 0.65)[0])
            np.testing.assert_allclose(by_ply[12][1], exp_p12, atol=2e-3)

            # MCTS ply=13 (adjacent late boundary): val=0.80, pol=0.20*tea+0.80*raw (temp=1.0)
            bn13, tw13, rw13, tp13, rp13 = mcts_expected[13]
            np.testing.assert_allclose(by_ply[13][0], 0.80 * tw13 + 0.20 * rw13, atol=2e-3)
            exp_p13 = _canon_pol(bn13, (0.20 * tp13 + 0.80 * rp13).astype(np.float32))
            np.testing.assert_allclose(by_ply[13][1], exp_p13, atol=2e-3)

            # AB ply=14 (non-mate): pol = tea_pol^(1/0.65)
            bn14, _, tp14, _ = ab_expected[14]
            exp_p14 = _canon_pol(bn14, bod._apply_policy_temperature(tp14[None, :], 0.65)[0])
            np.testing.assert_allclose(by_ply[14][1], exp_p14, atol=2e-3)

            # AB ply=15 (winning mate): value uses ab_val_kd_alpha=0.35, while win_mate_cell policy MUST use
            # ab_wm_kd_alpha=0.55 (distinct from both kd_alpha=0.75 and ab_val_kd_alpha=0.35!), then temp=0.65!
            bn15, tw15, tp15, wm15 = ab_expected[15]
            assert wm15 is not None
            exp_v15 = 0.35 * tw15 + 0.65 * np.array([1.0, 0.0, 0.0])
            np.testing.assert_allclose(by_ply[15][0], exp_v15, atol=2e-3)
            p15_mix = tp15.copy() * 0.55
            p15_mix[wm15] += 0.45
            exp_p15 = _canon_pol(bn15, bod._apply_policy_temperature(p15_mix[None, :], 0.65)[0])
            np.testing.assert_allclose(by_ply[15][1], exp_p15, atol=2e-3)

            # Verify P3-02 inheritance rule: when mcts_pol_early_max_ply=12 and mcts_pol_kd_alpha_early=None,
            # ply<=12 inherits global kd_alpha (0.75), while ply>12 uses mcts_pol_kd_alpha (0.0).
            out_inherit = tdp / "out_inherit"
            cfg_inh = bod.DatasetBuildConfig(
                output_dir=str(out_inherit),
                teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                raw_ab_sources=[],
                total_rows=2,
                mcts_rows=2,
                ab_rows=0,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                num_buckets=2,
                shard_size=10,
                kd_alpha=0.75,
                mcts_pol_early_max_ply=12,
                mcts_pol_kd_alpha_early=None,
                mcts_pol_kd_alpha=0.0,
                seed=42,
            )
            man_inh = bod.run_build(cfg_inh)
            self.assertTrue(man_inh["audit_pass"])
            with np.load(out_inherit / "mix9_ds_0000.npz") as z2:
                bn2 = z2["binaryInputNCHWPacked"].copy()
                pt2 = z2["policyTargetsNCMove"][:, 0, :bod.HW].astype(np.float64) / float(bod.DEFAULT_POLICY_SUM)
            plys2 = np.unpackbits(bn2[:, 1:3, :], axis=2, bitorder="big")[:, :, :bod.HW].sum(axis=(1, 2))
            by_ply2 = {int(plys2[i]): pt2[i] for i in range(len(plys2))}
            np.testing.assert_allclose(by_ply2[12], _canon_pol(bn12, (0.75 * tp12 + 0.25 * rp12).astype(np.float32)), atol=2e-3)
            np.testing.assert_allclose(by_ply2[13], _canon_pol(bn13, rp13.astype(np.float32)), atol=2e-3)

    def test_fast_build_parallel_and_serial_bit_exact_with_shaping_and_exclusions(self) -> None:
        """Parallel workers=4 must be 100% bit-exact with serial workers=1 even with draw shaping & holdout exclusions."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mcts_dir = tdp / "mcts_raw"
            ab_dir = tdp / "ab_raw"
            tea_dir = tdp / "tea_evalraw"
            mcts_dir.mkdir()
            ab_dir.mkdir()
            tea_dir.mkdir()

            # Build 3 multi-shard MCTS files and 3 multi-shard AB files with both decisive and draw games
            all_tea_bn: list[np.ndarray] = []
            all_tea_wld: list[np.ndarray] = []
            all_tea_pol: list[np.ndarray] = []
            excl_moves: list[list[str]] = []

            def _valid_pol(seq: list[tuple[int, int]]) -> np.ndarray:
                occ = {y * 15 + x for x, y in seq}
                p = np.zeros(bod.HW, dtype=np.float32)
                free = [c for c in range(bod.HW) if c not in occ]
                p[free[0]] = 0.7
                p[free[1]] = 0.3
                return p

            for fidx in range(3):
                m_bns, m_wlds, m_td0s, m_pols = [], [], [], []
                for gidx in range(12):
                    seq = _make_strictly_non_terminal_moves(8 + (gidx % 10), seed=1000 + fidx * 100 + gidx)
                    if fidx == 0 and gidx == 0:
                        excl_moves.append([f"{x},{y}" for x, y in seq])
                    bn, _ = _pack_board_from_moves(seq)
                    is_draw = (gidx % 2 == 0)
                    wld = np.array([0.2, 0.2, 0.6], dtype=np.float32) if is_draw else np.array([0.7, 0.2, 0.1], dtype=np.float32)
                    td0 = np.array([0.0, 0.0, 1.0], dtype=np.float32) if is_draw else np.array([1.0, 0.0, 0.0], dtype=np.float32)
                    pol = _valid_pol(seq)
                    m_bns.append(bn)
                    m_wlds.append(wld)
                    m_td0s.append(td0)
                    m_pols.append(pol)
                    all_tea_bn.append(bn)
                    all_tea_wld.append(np.array([0.35, 0.35, 0.30], dtype=np.float32))
                    all_tea_pol.append(pol)
                gt = np.zeros((len(m_bns), 27), dtype=np.float32)
                gt[:, 0:3] = np.stack(m_td0s)
                gt[:, 16:19] = np.stack(m_wlds)
                gt[:, 25:27] = 1.0
                pt = np.zeros((len(m_bns), 2, bod.HW + 1), dtype=np.float32)
                pt[:, 0, :bod.HW] = np.stack(m_pols)
                np.savez_compressed(
                    mcts_dir / f"m_{fidx:02d}.npz",
                    binaryInputNCHWPacked=np.stack(m_bns),
                    globalTargetsNC=gt,
                    policyTargetsNCMove=pt,
                )

                ab_records = []
                for gidx in range(6):
                    is_draw = (gidx % 2 == 0)
                    if is_draw:
                        seq = _make_strictly_non_terminal_moves(12, seed=2000 + fidx * 100 + gidx)
                        if fidx == 1 and gidx == 0:
                            excl_moves.append([f"{x},{y}" for x, y in seq[:6]])
                        ab_records.append(
                            {
                                "v": 2,
                                "op": 3,
                                "w": "D",
                                "end": "draw_score",
                                "mv": [f"{x},{y}" for x, y in seq],
                                "sc": [0] * (len(seq) - 3),
                                "dp": [10] * (len(seq) - 3),
                                "bd": [""] * (len(seq) - 3),
                            }
                        )
                    else:
                        # Legal Black 5-in-a-row terminal game on final (11th, 0-indexed 10) move
                        row_b = 2 + (gidx + fidx * 2) % 10
                        row_w = (row_b + 3) % 14
                        col0 = 2 + (fidx + gidx) % 7
                        seq = [
                            (col0 + 0, row_b), (col0 + 0, row_w),
                            (col0 + 1, row_b), (col0 + 1, row_w),
                            (col0 + 2, row_b), (col0 + 2, row_w),
                            (col0 + 3, row_b), (col0 + 3, row_w),
                            (0, (row_b + 6) % 14), (1, (row_w + 6) % 14),
                            (col0 + 4, row_b),  # Black 5th-in-a-row!
                        ]
                        board_chk = [0] * 225
                        for mi, (mx, my) in enumerate(seq):
                            col = 1 if (mi % 2 == 0) else 2
                            board_chk[my * 15 + mx] = col
                            if mi < len(seq) - 1:
                                self.assertFalse(check_five(board_chk, mx, my, col))
                            else:
                                self.assertTrue(check_five(board_chk, mx, my, col))
                        ab_records.append(
                            {
                                "v": 2,
                                "op": 3,
                                "w": "B",
                                "end": "five",
                                "mv": [f"{x},{y}" for x, y in seq],
                                "sc": [150] * (len(seq) - 3),
                                "dp": [10] * (len(seq) - 3),
                                "bd": [""] * (len(seq) - 3),
                            }
                        )
                    for step in range(3, len(seq)):
                        bn_a, _ = _pack_board_from_moves(seq[:step])
                        pol_a = _valid_pol(seq[:step])
                        all_tea_bn.append(bn_a)
                        all_tea_wld.append(np.array([0.4, 0.3, 0.3], dtype=np.float32))
                        all_tea_pol.append(pol_a)
                with gzip.open(ab_dir / f"ab_{fidx:02d}.jsonl.gz", "wt", encoding="utf-8") as fh:
                    for rec in ab_records:
                        fh.write(json.dumps(rec) + "\n")

            # Split teacher into 3 shards to exercise parallel Phase 1
            n_tea = len(all_tea_bn)
            for ti in range(3):
                lo = (ti * n_tea) // 3
                hi = ((ti + 1) * n_tea) // 3
                np.savez_compressed(
                    tea_dir / f"tea_{ti:02d}.npz",
                    binaryInputNCHWPacked=np.stack(all_tea_bn[lo:hi]),
                    teacher_val=np.stack(all_tea_wld[lo:hi]),
                    teacher_pol=np.stack(all_tea_pol[lo:hi]),
                )

            excl_json = tdp / "excl.json"
            excl_json.write_text(
                json.dumps([{"id": f"e{i}", "moves": m} for i, m in enumerate(excl_moves)]),
                encoding="utf-8",
            )

            def _make_cfg(out_sub: str, *, workers: int, compress_level: int) -> bod.DatasetBuildConfig:
                return bod.DatasetBuildConfig(
                    output_dir=str(tdp / out_sub),
                    teacher_sources=[bod.TeacherSourceSpec(name="tea", src_dir=str(tea_dir), mode="evalraw_npz")],
                    raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                    raw_ab_sources=[bod.RawAbSourceSpec(name="a0", src_dir=str(ab_dir), default_version=2)],
                    exclude_json_books=[str(excl_json)],
                    total_rows=40,
                    mcts_rows=20,
                    ab_rows=20,
                    ply_lt55_frac=1.0,
                    ply_ge55_frac=0.0,
                    num_buckets=4,
                    shard_size=15,
                    mcts_draw_keep_prob=0.65,
                    ab_draw_keep_prob=0.65,
                    workers=workers,
                    npz_compress_level=compress_level,
                    auto_profile=True,
                    seed=12345,
                )

            man1 = bod.run_build(_make_cfg("out_w1_l1", workers=1, compress_level=1))
            man4 = bod.run_build(_make_cfg("out_w4_l1", workers=4, compress_level=1))
            man4_l0 = bod.run_build(_make_cfg("out_w4_l0", workers=4, compress_level=0))
            man4_l6 = bod.run_build(_make_cfg("out_w4_l6", workers=4, compress_level=6))

            self.assertTrue(man1["audit_pass"])
            self.assertTrue(man4["audit_pass"])
            self.assertTrue(man4_l0["audit_pass"])
            self.assertTrue(man4_l6["audit_pass"])
            self.assertEqual(man1["phase2a_mcts"]["dropped_draw_shaping_rows"], man4["phase2a_mcts"]["dropped_draw_shaping_rows"])
            self.assertEqual(man1["phase2b_ab"]["dropped_draw_shaping_rows"], man4["phase2b_ab"]["dropped_draw_shaping_rows"])
            self.assertEqual(man1["phase2a_mcts"]["leak_excluded"], man4["phase2a_mcts"]["leak_excluded"])
            self.assertEqual(man1["phase2b_ab"]["leak_excluded"], man4["phase2b_ab"]["leak_excluded"])
            self.assertGreater(man1["phase2a_mcts"]["leak_excluded"], 0)
            self.assertGreater(man1["phase2b_ab"]["leak_excluded"], 0)

            # Bit-exact shard arrays across workers=1 vs workers=4 AND compress_level 0 / 1 / 6!
            aud1 = json.loads((tdp / "out_w1_l1" / bod.AUDIT_FILENAME).read_text(encoding="utf-8"))
            aud4 = json.loads((tdp / "out_w4_l1" / bod.AUDIT_FILENAME).read_text(encoding="utf-8"))
            self.assertNotIn("_profile_chunks", aud1)
            self.assertNotIn("_profile_chunks", aud4)
            self.assertEqual(aud1["shard_sha256s"], aud4["shard_sha256s"])
            for sname in sorted(aud1["shard_sha256s"].keys()):
                with np.load(tdp / "out_w1_l1" / sname) as z1, np.load(tdp / "out_w4_l0" / sname) as z0, np.load(tdp / "out_w4_l6" / sname) as z6:
                    for key in ("binaryInputNCHWPacked", "globalInputNC", "globalTargetsNC", "policyTargetsNCMove"):
                        np.testing.assert_array_equal(z1[key], z0[key])
                        np.testing.assert_array_equal(z1[key], z6[key])

            # Single-pass auto_profile must match standalone profile_npz_dataset()!
            prof_single = json.loads((tdp / "out_w4_l1" / bod.PROFILE_FILENAME).read_text(encoding="utf-8"))
            prof_standalone = bod.profile_npz_dataset(tdp / "out_w4_l1", name="out_w4_l1", workers=2, seed=12345)
            self.assertEqual(prof_single["global"], prof_standalone["global"])
            self.assertEqual(prof_single["ply_bands"], prof_standalone["ply_bands"])
            self.assertEqual(prof_single["diversity"], prof_standalone["diversity"])

    def test_teacher_cache_hit_first_occurrence_dedup_corruption_rebuild_and_invalidation(self) -> None:
        """Teacher cache must deduplicate preserving first-occurrence precedence, hit identically, rebuild on corruption, and invalidate on source change."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mcts_dir = tdp / "mcts"
            tea1_dir = tdp / "tea1"
            tea2_dir = tdp / "tea2"
            cache_dir = tdp / "tea_cache"
            mcts_dir.mkdir()
            tea1_dir.mkdir()
            tea2_dir.mkdir()

            bns, m_wlds, m_pols = [], [], []
            t1_wlds, t2_wlds = [], []
            for i in range(16):
                seq = _make_strictly_non_terminal_moves(10, seed=3000 + i)
                bn_i, _ = _pack_board_from_moves(seq)
                bns.append(bn_i)
                m_wlds.append(np.array([0.5, 0.3, 0.2], dtype=np.float32))
                occ = {y * 15 + x for x, y in seq}
                p = np.zeros(bod.HW, dtype=np.float32)
                free = [c for c in range(bod.HW) if c not in occ]
                p[free[0]] = 0.75
                p[free[1]] = 0.25
                m_pols.append(p)
                # Source 1 vs Source 2 give DISTINCT WLD for the exact same boards — Source 1 must win!
                t1_wlds.append(np.array([0.90, 0.05, 0.05], dtype=np.float32))
                t2_wlds.append(np.array([0.10, 0.80, 0.10], dtype=np.float32))

            gt = np.zeros((16, 27), dtype=np.float32)
            gt[:, 0:3] = np.stack(m_wlds)
            gt[:, 16:19] = np.stack(m_wlds)
            gt[:, 25:27] = 1.0
            pt = np.zeros((16, 2, bod.HW + 1), dtype=np.float32)
            pt[:, 0, :bod.HW] = np.stack(m_pols)
            np.savez_compressed(mcts_dir / "m0.npz", binaryInputNCHWPacked=np.stack(bns), globalTargetsNC=gt, policyTargetsNCMove=pt)
            np.savez_compressed(tea1_dir / "t1.npz", binaryInputNCHWPacked=np.stack(bns), teacher_val=np.stack(t1_wlds), teacher_pol=np.stack(m_pols))
            np.savez_compressed(tea2_dir / "t2.npz", binaryInputNCHWPacked=np.stack(bns), teacher_val=np.stack(t2_wlds), teacher_pol=np.stack(m_pols))

            def _cfg(out_name: str, use_cache: bool) -> bod.DatasetBuildConfig:
                return bod.DatasetBuildConfig(
                    output_dir=str(tdp / out_name),
                    teacher_cache_dir=str(cache_dir) if use_cache else "",
                    teacher_sources=[
                        bod.TeacherSourceSpec(name="t1", src_dir=str(tea1_dir), mode="evalraw_npz"),
                        bod.TeacherSourceSpec(name="t2", src_dir=str(tea2_dir), mode="evalraw_npz"),
                    ],
                    raw_mcts_sources=[bod.RawMctsSourceSpec(name="m0", src_dir=str(mcts_dir))],
                    raw_ab_sources=[],
                    total_rows=16,
                    mcts_rows=16,
                    ab_rows=0,
                    ply_lt55_frac=1.0,
                    ply_ge55_frac=0.0,
                    num_buckets=4,
                    shard_size=16,
                    kd_alpha=1.0,
                    workers=2,
                    seed=7,
                )

            man_nocache = bod.run_build(_cfg("out_nocache", False))
            man_miss = bod.run_build(_cfg("out_miss", True))
            self.assertFalse(man_miss["phase1_teachers"]["cache_hit"])
            self.assertEqual(man_miss["phase1_teachers"]["total_indexed"], 32)
            self.assertEqual(man_miss["phase1_teachers"]["unique_indexed"], 16)

            # Cached buckets must still exist after keep_temp=False build!
            entry_dir = Path(man_miss["phase1_teachers"]["cache_dir"])
            for b in range(4):
                self.assertTrue((entry_dir / f"tea_b{b:02d}.bin").is_file())

            # Second build hits cache EVEN from a different CWD (P2-01 regression) and matches uncached bit-for-bit!
            alt_cwd = tdp / "alt_cwd"
            alt_cwd.mkdir()
            old_cwd = os.getcwd()
            try:
                os.chdir(alt_cwd)
                man_hit = bod.run_build(_cfg("out_hit", True))
            finally:
                os.chdir(old_cwd)
            self.assertTrue(man_hit["phase1_teachers"]["cache_hit"])
            self.assertEqual(man_hit["phase1_teachers"]["cache_fingerprint"], man_miss["phase1_teachers"]["cache_fingerprint"])
            aud_nc = json.loads((tdp / "out_nocache" / bod.AUDIT_FILENAME).read_text(encoding="utf-8"))
            aud_hit = json.loads((tdp / "out_hit" / bod.AUDIT_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(aud_nc["shard_sha256s"], aud_hit["shard_sha256s"])
            with np.load(tdp / "out_hit" / "mix9_ds_0000.npz") as zh:
                np.testing.assert_allclose(zh["globalTargetsNC"][:, 16], 0.90, atol=1e-5)

            # Corrupt a cached bucket byte -> must fail SHA-256 verification and cleanly rebuild!
            corrupt_target = next(entry_dir / f"tea_b{b:02d}.bin" for b in range(4) if (entry_dir / f"tea_b{b:02d}.bin").stat().st_size > 0)
            orig_bytes = bytearray(corrupt_target.read_bytes())
            orig_bytes[0] ^= 0xFF
            corrupt_target.write_bytes(bytes(orig_bytes))
            man_rebuilt = bod.run_build(_cfg("out_rebuilt", True))
            self.assertFalse(man_rebuilt["phase1_teachers"]["cache_hit"])
            aud_reb = json.loads((tdp / "out_rebuilt" / bod.AUDIT_FILENAME).read_text(encoding="utf-8"))
            self.assertEqual(aud_nc["shard_sha256s"], aud_reb["shard_sha256s"])

            # Replace Source 1 teacher file with SAME size and SAME mtime_ns (P2-03 regression: head/tail ZIP CRC32 invalidates!)
            orig_st = (tea1_dir / "t1.npz").stat()
            t1_new_wlds = [np.array([0.70, 0.20, 0.10], dtype=np.float32) for _ in range(16)]
            np.savez(tea1_dir / "t1.npz", binaryInputNCHWPacked=np.stack(bns), teacher_val=np.stack(t1_new_wlds), teacher_pol=np.stack(m_pols))
            os.utime(tea1_dir / "t1.npz", ns=(orig_st.st_atime_ns, orig_st.st_mtime_ns))
            man_inv = bod.run_build(_cfg("out_invalidated", True))
            self.assertFalse(man_inv["phase1_teachers"]["cache_hit"])
            self.assertNotEqual(man_inv["phase1_teachers"]["cache_fingerprint"], man_miss["phase1_teachers"]["cache_fingerprint"])
            with np.load(tdp / "out_invalidated" / "mix9_ds_0000.npz") as zi:
                np.testing.assert_allclose(zi["globalTargetsNC"][:, 16], 0.70, atol=1e-5)

            # Also verify equal-size + equal-mtime uncompressed replacement triggers cache invalidation
            st_uncomp = (tea1_dir / "t1.npz").stat()
            t1_same_sz_wlds = [np.array([0.60, 0.30, 0.10], dtype=np.float32) for _ in range(16)]
            np.savez(tea1_dir / "t1.npz", binaryInputNCHWPacked=np.stack(bns), teacher_val=np.stack(t1_same_sz_wlds), teacher_pol=np.stack(m_pols))
            os.utime(tea1_dir / "t1.npz", ns=(st_uncomp.st_atime_ns, st_uncomp.st_mtime_ns))
            self.assertEqual((tea1_dir / "t1.npz").stat().st_size, st_uncomp.st_size)
            self.assertEqual((tea1_dir / "t1.npz").stat().st_mtime_ns, st_uncomp.st_mtime_ns)
            man_eqsz = bod.run_build(_cfg("out_eqsz", True))
            self.assertFalse(man_eqsz["phase1_teachers"]["cache_hit"])
            with np.load(tdp / "out_eqsz" / "mix9_ds_0000.npz") as ze:
                np.testing.assert_allclose(ze["globalTargetsNC"][:, 16], 0.60, atol=1e-5)

    def test_fast_build_config_and_cli_validation_guards(self) -> None:
        """Fail-closed validation for workers, npz_compress_level, and teacher_cache_dir collisions."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea_dir = tdp / "tea"
            mcts_dir = tdp / "mcts"
            out_dir = tdp / "out"
            tea_dir.mkdir()
            mcts_dir.mkdir()
            reg_file = tdp / "not_a_dir.txt"
            reg_file.write_text("x", encoding="utf-8")

            def _base(**kw: Any) -> bod.DatasetBuildConfig:
                params: dict[str, Any] = dict(
                    output_dir=str(out_dir),
                    teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea_dir), mode="evalraw_npz")],
                    raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                    raw_ab_sources=[],
                    total_rows=10,
                    mcts_rows=10,
                    ab_rows=0,
                )
                params.update(kw)
                return bod.DatasetBuildConfig(**params)

            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(workers=-1))
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(workers=True))  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(npz_compress_level=-1))
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(npz_compress_level=10))
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(npz_compress_level=False))  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(teacher_cache_dir="   "))
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(teacher_cache_dir=str(reg_file)))
            # Overlap between teacher_cache_dir and output_dir or input source dir must fail closed!
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(teacher_cache_dir=str(out_dir)))
            with self.assertRaises(ValueError):
                bod.validate_build_config(_base(teacher_cache_dir=str(tea_dir)))

            # Empty --teacher-cache-dir CLI override must fail closed (exit 2)
            cfg_yaml = tdp / "cfg.yaml"
            cfg_yaml.write_text(
                yaml.safe_dump(
                    {
                        "output_dir": str(out_dir),
                        "teacher_sources": [{"name": "t", "src_dir": str(tea_dir), "mode": "evalraw_npz"}],
                        "raw_mcts_sources": [{"name": "m", "src_dir": str(mcts_dir)}],
                        "raw_ab_sources": [],
                        "total_rows": 10,
                        "mcts_rows": 10,
                        "ab_rows": 0,
                    }
                ),
                encoding="utf-8",
            )
            self.assertEqual(bod.main(["build", "--config", str(cfg_yaml), "--teacher-cache-dir", ""]), 2)


if __name__ == "__main__":
    unittest.main()
