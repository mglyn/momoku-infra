#!/usr/bin/env python3
"""Unit & parity tests for datagen/build_official_dataset.py (PR 2/4)."""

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
for _p in (str(REPO_ROOT / "datagen"), str(REPO_ROOT / "katagomo" / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_official_dataset as bod  # noqa: E402
from clean_npz import _build_d4_tables, d4_canonical_key_and_sym_from_packed  # noqa: E402
import provenance as prov  # noqa: E402
from unify_dataset import ON_BOARD_PACKED  # noqa: E402


def _make_non_terminal_moves(n_moves: int, offset: int = 0) -> list[tuple[int, int]]:
    """Generate legal non-five-in-a-row 15x15 move coordinates using checkerboard spacing."""
    # Place black and white on scattered non-collinear patterns so no 5-in-a-row occurs
    coords: list[tuple[int, int]] = []
    # Stride (3, 1) across 15x15 visits cells with spacing that avoids 5-in-a-row for up to 70 moves
    for k in range(n_moves):
        idx = (offset + k * 7) % 225
        y, x = divmod(idx, 15)
        # Ensure uniqueness
        while (x, y) in coords:
            idx = (idx + 1) % 225
            y, x = divmod(idx, 15)
        coords.append((x, y))
    return coords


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


def _write_npz_shard(path: Path, boards: list[np.ndarray], stms: list[int], wlds: list[list[float]], pols: list[np.ndarray]) -> None:
    n = len(boards)
    bn = np.stack(boards, axis=0).astype(np.uint8)
    gi = np.array(stms, dtype=np.int8).reshape(n, 1)
    gt = np.zeros((n, 27), dtype=np.float32)
    w_arr = np.array(wlds, dtype=np.float32)
    for slot in (0, 4, 8, 12, 16):
        gt[:, slot:slot + 3] = w_arr
    pt = np.zeros((n, 1, 226), dtype=np.float32)
    pt[:, 0, :225] = np.stack(pols, axis=0).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        binaryInputNCHWPacked=bn,
        globalInputNC=gi,
        globalTargetsNC=gt,
        policyTargetsNCMove=pt,
    )


def _write_evalraw_teacher(path: Path, boards: list[np.ndarray], wlds: list[list[float]], pols: list[np.ndarray]) -> None:
    bn = np.stack(boards, axis=0).astype(np.uint8)
    tv = np.array(wlds, dtype=np.float32)
    tp = np.stack(pols, axis=0).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, binaryInputNCHWPacked=bn, teacher_val=tv, teacher_pol=tp)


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
        rw_m, rl_m, rd_m, wmc_m = bod.compute_ab_dynamic_wld(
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
        rw_strict, rl_strict, rd_strict, _ = bod.compute_ab_dynamic_wld(
            sc=200, dp=10, pt=0, bd="E", ver=2, step=0, n_sc=11,
            winner="D", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        self.assertAlmostEqual(rd_strict, 1.0, places=6)

        rw_inc, rl_inc, rd_inc, _ = bod.compute_ab_dynamic_wld(
            sc=200, dp=10, pt=0, bd="E", ver=2, step=0, n_sc=11,
            winner="D", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="include_fallback_e",
        )
        self.assertAlmostEqual(rd_inc, 0.25, places=6)
        self.assertAlmostEqual(rw_inc, 0.75 * ew, places=6)

        # 4. v1 uses lam = 0.50 * (1 - stage)
        rw_v1, rl_v1, rd_v1, _ = bod.compute_ab_dynamic_wld(
            sc=0, dp=10, pt=0, bd="?", ver=1, step=0, n_sc=11,
            winner="D", stm_is_b=True, played_cell=112,
            ab_cp_temp=200.0, ab_mate_thresh=20000, ab_bd_policy="strict_empty",
        )
        self.assertAlmostEqual(rw_v1, 0.25, places=6)
        self.assertAlmostEqual(rl_v1, 0.25, places=6)
        self.assertAlmostEqual(rd_v1, 0.50, places=6)

    def test_end_to_end_build_disk_audit_vdata_isolation_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            # Prepare synthetic boards: midgame (ply 8..20) + endgame (ply 56..60)
            mcts_boards, mcts_stms, mcts_wlds, mcts_pols = [], [], [], []
            tea_boards, tea_wlds, tea_pols = [], [], []

            # Add 24 midgame + 6 endgame MCTS rows (including an intentional duplicate to verify NO hard D4 dedup)
            for idx in range(24):
                mvs = _make_non_terminal_moves(8 + (idx % 12), offset=(idx % 18) * 3)
                bn, stm = _pack_board_from_moves(mvs)
                occ = {y * 15 + x for x, y in mvs}
                legal = [c for c in range(225) if c not in occ]
                mpol = np.zeros(225, dtype=np.float32)
                mpol[legal[0]] = 0.6
                mpol[legal[1]] = 0.4
                tpol = np.zeros(225, dtype=np.float32)
                tpol[legal[0]] = 0.2
                tpol[legal[1]] = 0.8
                mcts_boards.append(bn)
                mcts_stms.append(stm)
                mcts_wlds.append([0.8, 0.1, 0.1])
                mcts_pols.append(mpol)
                tea_boards.append(bn)
                tea_wlds.append([0.4, 0.4, 0.2])
                tea_pols.append(tpol)

            for idx in range(6):
                mvs = _make_non_terminal_moves(56 + (idx % 4), offset=100 + idx * 5)
                bn, stm = _pack_board_from_moves(mvs)
                occ = {y * 15 + x for x, y in mvs}
                legal = [c for c in range(225) if c not in occ]
                mpol = np.zeros(225, dtype=np.float32)
                mpol[legal[0]] = 1.0
                tpol = np.zeros(225, dtype=np.float32)
                tpol[legal[0]] = 0.5
                tpol[legal[1]] = 0.5
                mcts_boards.append(bn)
                mcts_stms.append(stm)
                mcts_wlds.append([0.2, 0.2, 0.6])
                mcts_pols.append(mpol)
                tea_boards.append(bn)
                tea_wlds.append([0.3, 0.3, 0.4])
                tea_pols.append(tpol)

            # Create a held-out position (ply 10) and include it in MCTS & holdout jsonl to verify 0-leakage exclusion!
            holdout_mvs = _make_non_terminal_moves(10, offset=200)
            h_bn, h_stm = _pack_board_from_moves(holdout_mvs)
            h_occ = {y * 15 + x for x, y in holdout_mvs}
            h_legal = [c for c in range(225) if c not in h_occ]
            h_pol = np.zeros(225, dtype=np.float32)
            h_pol[h_legal[0]] = 1.0
            mcts_boards.append(h_bn)
            mcts_stms.append(h_stm)
            mcts_wlds.append([0.5, 0.5, 0.0])
            mcts_pols.append(h_pol)
            tea_boards.append(h_bn)
            tea_wlds.append([0.5, 0.5, 0.0])
            tea_pols.append(h_pol)

            mcts_dir = tdp / "raw_mcts"
            _write_npz_shard(mcts_dir / "tdata" / "s0.npz", mcts_boards, mcts_stms, mcts_wlds, mcts_pols)
            # Put a poisonous vdata shard with invalid WLD to prove vdata/ is pruned and NEVER ingested!
            _write_npz_shard(mcts_dir / "vdata" / "val_poison.npz", [h_bn], [h_stm], [[99.0, -5.0, 0.0]], [h_pol])

            # Prepare 2 AB sources (v1 and v2) with both midgame and >=55 endgame plies
            ab_w1_dir = tdp / "ab_w1"
            ab_w2_dir = tdp / "ab_w2"
            ab_w1_dir.mkdir()
            ab_w2_dir.mkdir()
            for s_idx, (ab_dir, ver) in enumerate([(ab_w1_dir, 1), (ab_w2_dir, 2)]):
                games = []
                for g_i in range(2):
                    mvs = _make_non_terminal_moves(62, offset=30 + s_idx * 50 + g_i * 19)
                    op = 4
                    n_sc = len(mvs) - op
                    mv_strs = [f"{x},{y}" for x, y in mvs]
                    scs = [120 if (k % 3 != 0) else 25000 for k in range(n_sc)]
                    dps = [10] * n_sc
                    bds = ["" if (k % 2 == 0) else "E" for k in range(n_sc)]
                    pts = [0] * n_sc
                    games.append({
                        "v": ver, "op": op, "mv": mv_strs, "sc": scs, "dp": dps,
                        "bd": bds, "pt": pts, "w": "B", "end": "draw_cap" if g_i == 1 else "five",
                    })
                    # Add every AB board into evalraw teacher cache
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
            cfg = bod.OfficialBuildConfig(
                output_dir=str(out_dir),
                teacher_sources=[bod.TeacherSourceSpec(name="tea_all", src_dir=str(tea_dir), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="mcts_gold", src_dir=str(mcts_dir))],
                raw_ab_sources=[
                    bod.RawAbSourceSpec(name="ab_w1", src_dir=str(ab_w1_dir), default_version=1),
                    bod.RawAbSourceSpec(name="ab_w2", src_dir=str(ab_w2_dir), default_version=2),
                ],
                exclude_jsonl_bench=[str(holdout_jsonl)],
                shard_size=10,
                num_buckets=2,
                total_rows=40,
                mcts_rows=20,
                ab_rows=20,
                ply_lt55_frac=0.89,
                ply_ge55_frac=0.11,
                min_source_frac=0.10,
                max_row_deficit=0,
                require_clean_git=False,
            )
            manifest = bod.run_build(cfg, repo_root=REPO_ROOT)
            self.assertTrue(manifest["audit_pass"])
            self.assertEqual(manifest["total_written"], 40)
            self.assertEqual(manifest["mcts"]["total_kept"], 20)
            self.assertEqual(manifest["ab"]["total_kept"], 20)
            # Both AB sources are represented (no silent 0% drop!)
            self.assertGreater(manifest["ab"]["per_source_kept"]["ab_w1"], 0)
            self.assertGreater(manifest["ab"]["per_source_kept"]["ab_w2"], 0)
            # Holdout position excluded
            self.assertEqual(manifest["phase2a_mcts"]["leak_excluded"], 1)

            # Independent CLI audit passes
            rc_ok = bod.main(["audit", "--dir", str(out_dir), "--exclude-jsonl", str(holdout_jsonl)])
            self.assertEqual(rc_ok, 0)

            # Tampering with a shard on disk MUST fail CLI audit via SHA-256 mismatch
            first_npz = sorted(out_dir.glob("*.npz"))[0]
            first_npz.write_bytes(first_npz.read_bytes() + b"\x00")
            rc_tamper = bod.main(["audit", "--dir", str(out_dir)])
            self.assertEqual(rc_tamper, 2)

            # Missing audit.json MUST fail CLI audit
            (out_dir / bod.AUDIT_FILENAME).unlink()
            rc_no_audit = bod.main(["audit", "--dir", str(out_dir)])
            self.assertEqual(rc_no_audit, 2)

    def test_fail_closed_formula_drift_source_manifest_and_silent_source_drop(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            tea = tdp / "tea"
            mcts = tdp / "mcts"
            ab = tdp / "ab"
            for d in (tea, mcts, ab):
                d.mkdir()

            # 1. Formula drift rejected without allow_preset_override; multi-variable rejected even with it
            base_cfg = bod.OfficialBuildConfig(
                output_dir=str(tdp / "out"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[bod.RawAbSourceSpec(name="a", src_dir=str(ab))],
                total_rows=100, mcts_rows=50, ab_rows=50,
                kd_alpha=0.60,
                require_clean_git=False,
            )
            with self.assertRaises(bod.DatasetAuditError) as ctx_drift:
                bod.validate_build_config(base_cfg, repo_root=REPO_ROOT)
            self.assertIn("kd_alpha", str(ctx_drift.exception))

            base_cfg.allow_preset_override = True
            bod.validate_build_config(base_cfg, repo_root=REPO_ROOT)

            base_cfg.ab_cp_temp = 260.0
            with self.assertRaises(bod.DatasetAuditError) as ctx_multi:
                bod.validate_build_config(base_cfg, repo_root=REPO_ROOT)
            self.assertIn("at most 1 logical formula override", str(ctx_multi.exception))

            # 2. require_source_manifests rejects drifted c50 MCTS source manifest!
            (mcts / prov.MANIFEST_FILENAME).write_text(
                json.dumps({"kind": "mcts_selfplay", "params": {"cheapSearchProb": 0.50, "maxMovesPerGame": 110}}),
                encoding="utf-8",
            )
            strict_cfg = bod.OfficialBuildConfig(
                output_dir=str(tdp / "out2"),
                teacher_sources=[bod.TeacherSourceSpec(name="t", src_dir=str(tea), mode="evalraw_npz")],
                raw_mcts_sources=[bod.RawMctsSourceSpec(name="m", src_dir=str(mcts))],
                raw_ab_sources=[],
                total_rows=50, mcts_rows=50, ab_rows=0,
                require_source_manifests=True,
                require_clean_git=False,
            )
            with self.assertRaises(bod.DatasetAuditError) as ctx_src:
                bod.validate_build_config(strict_cfg, repo_root=REPO_ROOT)
            self.assertIn("drifted", str(ctx_src.exception))

            # 3. Silent 0% source drop (like ds_v9_30m ab_w1/w2=0%) MUST fail audit!
            res = bod.audit_dataset_from_disk(
                tdp / "empty_dir",
                expected_total_rows=100,
                ab_per_source_kept={"ab_v9offb": 100, "ab_w1": 0},
                min_source_frac=0.01,
            )
            self.assertFalse(res["pass"])
            self.assertTrue(any("ab_w1" in v for v in res["violations"]))

            # 4. Concurrent build lock rejects overlapping build into same output_dir
            locked_dir = tdp / "locked_out"
            with bod._build_lock(locked_dir):
                with self.assertRaises(bod.DatasetAuditError) as ctx_lock:
                    with bod._build_lock(locked_dir):
                        pass
            self.assertIn("holds lock", str(ctx_lock.exception))


if __name__ == "__main__":
    unittest.main()
