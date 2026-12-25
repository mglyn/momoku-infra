#!/usr/bin/env python3
"""Unit & integration tests for AB dual-teacher tri-blend (target_scope='ab_aux'),
strict dual-hit semantics, 3-scope teacher cache isolation, provenance/reusability,
and lab5m_06_ctrl_s350_0v / lab5m_07_ab400v_triblend single-variable specs."""
from __future__ import annotations

import gzip
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen import build_dataset as bd  # noqa: E402
from datagen import dataset_profile as dp  # noqa: E402
from datagen import lineage  # noqa: E402
from scripts import run_experiment as runner  # noqa: E402


def _pack_board(own_cells: list[int], opp_cells: list[int]) -> np.ndarray:
    planes = np.zeros((3, bd.HW), dtype=np.uint8)
    planes[0, :] = 1
    if own_cells:
        planes[1, own_cells] = 1
    if opp_cells:
        planes[2, opp_cells] = 1
    return np.packbits(planes, axis=1, bitorder="big")


def _write_evalraw_teacher(
    path: Path,
    boards: list[tuple[list[int], list[int]]],
    wlds: list[tuple[float, float, float]],
    pols: list[np.ndarray],
) -> None:
    n = len(boards)
    bn = np.zeros((n, 3, bd.PACKED_BYTES), dtype=np.uint8)
    for i, (own_c, opp_c) in enumerate(boards):
        bn[i] = _pack_board(own_c, opp_c)
    meta = json.dumps(
        {
            "schema_version": 1,
            "model_sha256": "e53c8a5a24655b654a3d29b4fe2471475d228b65e731e3371d80dedb34bf5f7e",
            "symmetries": 8,
            "vcf": 1,
            "shortcircuit": True,
            "fastcuda_mode": "",
            "katago_sha256": "test_katago_sha",
        }
    )
    np.savez(
        path,
        binaryInputNCHWPacked=bn,
        teacher_wld=np.asarray(wlds, dtype=np.float32),
        teacher_pol=np.asarray(pols, dtype=np.float16),
        teacher_meta_json=np.array(meta),
    )


def _write_pure_b24_teacher(
    path: Path,
    boards: list[tuple[list[int], list[int]]],
    wlds: list[tuple[float, float, float]],
    pols: list[np.ndarray],
) -> None:
    n = len(boards)
    bn = np.zeros((n, 3, bd.PACKED_BYTES), dtype=np.uint8)
    gt = np.zeros((n, 27), dtype=np.float32)
    pt = np.zeros((n, 1, bd.HW + 1), dtype=np.int16)
    for i, ((own_c, opp_c), (w, l, d), pol) in enumerate(zip(boards, wlds, pols)):
        bn[i] = _pack_board(own_c, opp_c)
        for slot in (0, 4, 8, 12, 16):
            gt[i, slot : slot + 3] = (w, l, d)
        gt[i, 25:27] = 1.0
        q = np.round(pol / pol.sum() * 30000.0).astype(np.int32)
        diff = 30000 - int(q.sum())
        q[int(np.argmax(q))] += diff
        pt[i, 0, : bd.HW] = q.astype(np.int16)
    np.savez(
        path,
        binaryInputNCHWPacked=bn,
        globalTargetsNC=gt,
        policyTargetsNCMove=pt,
    )


def _write_mcts_shard(
    path: Path,
    boards: list[tuple[list[int], list[int]]],
    wlds: list[tuple[float, float, float]],
    pol_cells: list[int],
) -> None:
    n = len(boards)
    bn = np.zeros((n, 22, bd.PACKED_BYTES), dtype=np.uint8)
    gt = np.zeros((n, 39), dtype=np.float32)
    pt = np.zeros((n, 2, bd.HW + 1), dtype=np.float32)
    for i, ((own_c, opp_c), (w, l, d), pc) in enumerate(zip(boards, wlds, pol_cells)):
        bn[i, :3, :] = _pack_board(own_c, opp_c)
        gt[i, 0:3] = (w, l, d)
        gt[i, 16:19] = (w, l, d)
        gt[i, 25:27] = 1.0
        pt[i, 0, pc] = 1.0
    np.savez(path, binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt)


def _write_ab_shard(path: Path, games: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for g in games:
            gz.write(json.dumps(g) + "\n")


def _cell(x: int, y: int) -> int:
    return y * bd.BOARD_SIZE + x


def _rot90_cell(c: int) -> int:
    y, x = divmod(c, bd.BOARD_SIZE)
    nx, ny = bd.BOARD_SIZE - 1 - y, x
    return ny * bd.BOARD_SIZE + nx


def _ab_boards_for_game(moves: list[str], op: int) -> list[tuple[list[int], list[int]]]:
    """Return (own_cells, opp_cells) for each searched ply from op..len(moves)-1."""
    b_cells: list[int] = []
    w_cells: list[int] = []
    out: list[tuple[list[int], list[int]]] = []
    for idx, mv in enumerate(moves):
        x_s, y_s = mv.split(",")
        c = _cell(int(x_s), int(y_s))
        if idx >= op:
            if idx % 2 == 0:
                out.append((list(b_cells), list(w_cells)))
            else:
                out.append((list(w_cells), list(b_cells)))
        if idx % 2 == 0:
            b_cells.append(c)
        else:
            w_cells.append(c)
    return out


class TestAbTriBlend(unittest.TestCase):
    def test_exact_triblend_value_and_policy_math_and_d4_alignment(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab"
            tea_pri_dir = root / "tea_0v"
            tea_aux_dir = root / "tea_400v"
            out_dir = root / "out"
            for d in (ab_dir, tea_pri_dir, tea_aux_dir):
                d.mkdir()

            # Legal 9-ply Black five-in-a-row (row 7: x=7..11) with op=7 -> 2 searched plies:
            # ply 7 (W to move): normal non-mate credible bestmove at moves[7] = (10,8)
            # ply 8 (B to move): winning mate at moves[8] = (11,7) (sc=25000 >= 20000)
            moves = ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"]
            game = {
                "v": 2,
                "mv": moves,
                "op": 7,
                "sc": [0, 25000],  # ply 7: cp=0 -> raw_eval=[0.5,0.5,0]; ply 8: win_mate -> raw_eval=[1,0,0]
                "dp": [14, 14],
                "bd": ["", ""],
                "pt": [0, 0],
                "w": "B",
                "end": "five",
            }
            _write_ab_shard(ab_dir / "ab_0000.jsonl.gz", [game])
            boards = _ab_boards_for_game(moves, op=7)

            # Distinct legal move cells per ply (neither occupied nor bestmove)
            c_pri_0, c_aux_0, c_bm_0 = _cell(2, 2), _cell(3, 3), _cell(10, 8)
            c_pri_1, c_aux_1, c_wm_1 = _cell(4, 4), _cell(5, 5), _cell(11, 7)

            pol_pri_0 = np.zeros(bd.HW, dtype=np.float32)
            pol_pri_0[c_pri_0] = 0.80
            pol_pri_0[c_aux_0] = 0.20
            pol_aux_0 = np.zeros(bd.HW, dtype=np.float32)
            pol_aux_0[c_pri_0] = 0.20
            pol_aux_0[c_aux_0] = 0.80

            pol_pri_1 = np.zeros(bd.HW, dtype=np.float32)
            pol_pri_1[c_pri_1] = 0.60
            pol_pri_1[c_aux_1] = 0.40
            pol_aux_1 = np.zeros(bd.HW, dtype=np.float32)
            pol_aux_1[c_pri_1] = 0.20
            pol_aux_1[c_aux_1] = 0.80

            wld_pri = [(0.30, 0.30, 0.40), (0.60, 0.10, 0.30)]
            wld_aux = [(0.60, 0.30, 0.10), (0.90, 0.00, 0.10)]

            _write_evalraw_teacher(tea_pri_dir / "t0.npz", boards, wld_pri, [pol_pri_0, pol_pri_1])

            # Store aux teacher under a 90-degree D4 rotation to prove D4 canonical alignment!
            rot_boards = [([_rot90_cell(c) for c in own], [_rot90_cell(c) for c in opp]) for own, opp in boards]
            rot_pols = []
            for p in (pol_aux_0, pol_aux_1):
                rp = np.zeros_like(p)
                for c in range(bd.HW):
                    if p[c] > 0:
                        rp[_rot90_cell(c)] = p[c]
                rot_pols.append(rp)
            _write_pure_b24_teacher(tea_aux_dir / "a0.npz", rot_boards, wld_aux, rot_pols)

            cfg = bd.DatasetBuildConfig(
                output_dir=str(out_dir),
                shard_prefix="tri",
                teacher_sources=[
                    bd.TeacherSourceSpec(name="pri_0v", src_dir=str(tea_pri_dir), mode="evalraw_npz", target_scope="ab"),
                    bd.TeacherSourceSpec(name="aux_400v", src_dir=str(tea_aux_dir), mode="pure_b24_npz", target_scope="ab_aux"),
                ],
                raw_mcts_sources=[],
                raw_ab_sources=[bd.RawAbSourceSpec(name="ab", src_dir=str(ab_dir), default_version=2)],
                total_rows=2,
                mcts_rows=0,
                ab_rows=2,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_val_kd_alpha=0.75,
                ab_wm_kd_alpha=0.75,
                ab_aux_val_weight=1.0 / 3.0,  # 0.50*0v + 0.25*400v + 0.25*AB_raw
                ab_aux_pol_weight=0.25,       # 0.75*0v + 0.25*400v before T=0.65 & bm=0.10
                ab_bestmove_policy_weight=0.10,
                ab_policy_temp=0.65,
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            mf = bd.run_build(cfg)
            self.assertTrue(mf["audit_pass"])
            self.assertEqual(mf["ab"]["teacher_hit"], 2)
            self.assertEqual(mf["ab"]["primary_teacher_hit"], 2)
            self.assertEqual(mf["ab"]["aux_teacher_hit"], 2)
            self.assertEqual(mf["ab"]["bestmove_applied_rows"], 1)

            # Verify manifest WLD means match exact 0v, 400v, combined teacher, and final blend
            exp_pri_mean = np.mean(wld_pri, axis=0)
            exp_aux_mean = np.mean(wld_aux, axis=0)
            exp_tea_mean = (2.0 / 3.0) * exp_pri_mean + (1.0 / 3.0) * exp_aux_mean
            np.testing.assert_allclose(mf["ab"]["primary_teacher_mean_wld"], exp_pri_mean, atol=2e-4)
            np.testing.assert_allclose(mf["ab"]["aux_teacher_mean_wld"], exp_aux_mean, atol=2e-4)
            np.testing.assert_allclose(mf["ab"]["teacher_mean_wld"], exp_tea_mean, atol=2e-4)

            # Inspect emitted shard row by row (match by stone count: 7 stones = ply 7, 8 stones = ply 8)
            with np.load(out_dir / "tri_0000.npz") as d:
                bn = d["binaryInputNCHWPacked"].copy()
                gt = d["globalTargetsNC"].copy()
                pt = d["policyTargetsNCMove"][:, 0, : bd.HW].astype(np.float64) / 30000.0
            unp = np.unpackbits(bn[:, 1:3, :], axis=2, bitorder="big")[:, :, : bd.HW]
            plys = unp.sum(axis=(1, 2))
            self.assertEqual(set(plys.tolist()), {7, 8})

            # Expected raw AB WLD for ply 7 (W to move, sc=0, outcome B win -> opp win -> [0,1,0]):
            # prog = (7-7)/max(8-7, 1) = 0 -> lam = 0.75*(1-0) = 0.75 -> raw = 0.25*[0,1,0] + 0.75*[0.5,0.5,0] = [0.375, 0.625, 0]
            raw_0 = np.array([0.375, 0.625, 0.0], dtype=np.float64)
            exp_wld_0 = 0.50 * np.array(wld_pri[0]) + 0.25 * np.array(wld_aux[0]) + 0.25 * raw_0
            # Expected raw AB WLD for ply 8 (B to move, sc=25000 >= mate -> [1,0,0], outcome B win -> [1,0,0]):
            raw_1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)
            exp_wld_1 = 0.50 * np.array(wld_pri[1]) + 0.25 * np.array(wld_aux[1]) + 0.25 * raw_1

            # Expected canonicalized policies using exact canonicalize_boards_and_policies
            _perm, inv_perm = bd._build_d4_tables()
            bn_orig = np.stack([_pack_board(*boards[0]), _pack_board(*boards[1])], axis=0)
            p_mix_0 = 0.75 * pol_pri_0 + 0.25 * pol_aux_0
            p_sh_0 = bd._apply_policy_temperature(p_mix_0[None, :], 0.65)[0]
            p_exp_0 = 0.90 * p_sh_0
            p_exp_0[c_bm_0] += 0.10

            p_mix_1 = 0.75 * pol_pri_1 + 0.25 * pol_aux_1
            p_wm_1 = 0.75 * p_mix_1
            p_wm_1[c_wm_1] += 0.25
            p_exp_1 = bd._apply_policy_temperature(p_wm_1[None, :], 0.65)[0]

            _, canon_pols, _, _ = bd.canonicalize_boards_and_policies(
                bn_orig, np.stack([p_exp_0, p_exp_1], axis=0).astype(np.float32), inv_perm
            )
            for row_i in range(2):
                ply = int(plys[row_i])
                if ply == 7:
                    np.testing.assert_allclose(gt[row_i, 0:3], exp_wld_0, atol=2e-4)
                    np.testing.assert_allclose(pt[row_i], canon_pols[0], atol=5e-4)
                else:
                    np.testing.assert_allclose(gt[row_i, 0:3], exp_wld_1, atol=2e-4)
                    np.testing.assert_allclose(pt[row_i], canon_pols[1], atol=5e-4)

            # Dry-run parity check with ab_aux enabled
            out_dry = root / "out_dry"
            cfg_dry = bd.DatasetBuildConfig(
                output_dir=str(out_dry),
                shard_prefix="tri",
                teacher_sources=cfg.teacher_sources,
                raw_mcts_sources=[],
                raw_ab_sources=cfg.raw_ab_sources,
                total_rows=2,
                mcts_rows=0,
                ab_rows=2,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_val_kd_alpha=0.75,
                ab_wm_kd_alpha=0.75,
                ab_aux_val_weight=1.0 / 3.0,
                ab_aux_pol_weight=0.25,
                ab_bestmove_policy_weight=0.10,
                ab_policy_temp=0.65,
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            mf_dry = bd.run_build(cfg_dry, dry_run=True)
            self.assertTrue(mf_dry["dry_run"])
            self.assertTrue(mf_dry["pass"])
            self.assertEqual(mf_dry["ab"]["teacher_hit"], 2)
            self.assertEqual(mf_dry["ab"]["primary_teacher_hit"], 2)
            self.assertEqual(mf_dry["ab"]["aux_teacher_hit"], 2)
            np.testing.assert_allclose(mf_dry["ab"]["primary_teacher_mean_wld"], exp_pri_mean, atol=2e-4)
            np.testing.assert_allclose(mf_dry["ab"]["aux_teacher_mean_wld"], exp_aux_mean, atol=2e-4)

    def test_strict_dual_hit_refuses_silent_0v_fallback_when_aux_misses(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab"
            tea_pri_dir = root / "tea_0v"
            tea_aux_dir = root / "tea_400v"
            out_dir = root / "out"
            for d in (ab_dir, tea_pri_dir, tea_aux_dir):
                d.mkdir()

            moves = ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"]
            game = {
                "v": 2,
                "mv": moves,
                "op": 7,
                "sc": [0, 50],
                "dp": [14, 14],
                "bd": ["", ""],
                "pt": [0, 0],
                "w": "B",
                "end": "five",
            }
            _write_ab_shard(ab_dir / "ab_0000.jsonl.gz", [game])
            boards = _ab_boards_for_game(moves, op=7)

            p0 = np.zeros(bd.HW, dtype=np.float32)
            p0[_cell(1, 1)] = 1.0
            p1 = np.zeros(bd.HW, dtype=np.float32)
            p1[_cell(2, 2)] = 1.0
            # Primary covers BOTH boards; aux covers ONLY board 0!
            _write_evalraw_teacher(tea_pri_dir / "t0.npz", boards, [(0.4, 0.4, 0.2), (0.5, 0.3, 0.2)], [p0, p1])
            _write_pure_b24_teacher(tea_aux_dir / "a0.npz", [boards[0]], [(0.7, 0.2, 0.1)], [p0])

            cfg = bd.DatasetBuildConfig(
                output_dir=str(out_dir),
                shard_prefix="dualhit",
                teacher_sources=[
                    bd.TeacherSourceSpec(name="pri_0v", src_dir=str(tea_pri_dir), mode="evalraw_npz", target_scope="ab"),
                    bd.TeacherSourceSpec(name="aux_400v", src_dir=str(tea_aux_dir), mode="pure_b24_npz", target_scope="ab_aux"),
                ],
                raw_mcts_sources=[],
                raw_ab_sources=[bd.RawAbSourceSpec(name="ab", src_dir=str(ab_dir), default_version=2)],
                total_rows=1,
                mcts_rows=0,
                ab_rows=1,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_val_kd_alpha=0.75,
                ab_aux_val_weight=0.5,
                ab_aux_pol_weight=0.5,
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            mf = bd.run_build(cfg)
            self.assertTrue(mf["audit_pass"])
            self.assertEqual(mf["ab"]["raw_in"], 2)
            self.assertEqual(mf["ab"]["primary_teacher_hit"], 2)
            self.assertEqual(mf["ab"]["aux_teacher_hit"], 1)
            self.assertEqual(mf["ab"]["teacher_hit"], 1)  # joint hit only, NO silent fallback!
            self.assertAlmostEqual(mf["ab"]["hit_rate"], 0.5, places=6)

            # Requesting 2 rows with max_row_deficit=0 must fail audit (only 1 dual-hit row exists)
            cfg_strict = bd.DatasetBuildConfig(
                output_dir=str(root / "out_strict"),
                shard_prefix="dualhit_fail",
                teacher_sources=cfg.teacher_sources,
                raw_mcts_sources=[],
                raw_ab_sources=cfg.raw_ab_sources,
                total_rows=2,
                mcts_rows=0,
                ab_rows=2,
                max_row_deficit=0,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_val_kd_alpha=0.75,
                ab_aux_val_weight=0.5,
                ab_aux_pol_weight=0.5,
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            with self.assertRaises(bd.DatasetAuditError):
                bd.run_build(cfg_strict)

    def test_three_scope_cache_hit_isolates_mcts_ab_and_ab_aux_on_same_board(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcts_dir = root / "mcts"
            ab_dir = root / "ab"
            tea_mcts_dir = root / "tea_mcts"
            tea_ab_dir = root / "tea_ab"
            tea_aux_dir = root / "tea_aux"
            cache_dir = root / "cache"
            for d in (mcts_dir, ab_dir, tea_mcts_dir, tea_ab_dir, tea_aux_dir, cache_dir):
                d.mkdir()

            # Legal 9-ply Black five-in-a-row; op=8 yields exact shared 8-stone board (ply 8, B to move)
            moves = ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"]
            shared_board = _ab_boards_for_game(moves, op=8)[0]

            c_mcts, c_ab, c_aux = _cell(0, 0), _cell(1, 1), _cell(2, 2)
            p_mcts = np.zeros(bd.HW, dtype=np.float32)
            p_mcts[c_mcts] = 1.0
            p_ab = np.zeros(bd.HW, dtype=np.float32)
            p_ab[c_ab] = 1.0
            p_aux = np.zeros(bd.HW, dtype=np.float32)
            p_aux[c_aux] = 1.0

            _write_mcts_shard(mcts_dir / "m0.npz", [shared_board], [(0.50, 0.50, 0.0)], [c_mcts])
            _write_ab_shard(
                ab_dir / "ab_0000.jsonl.gz",
                [{"v": 2, "mv": moves, "op": 8, "sc": [0], "dp": [14], "bd": [""], "pt": [0], "w": "B", "end": "five"}],
            )
            _write_evalraw_teacher(tea_mcts_dir / "tm.npz", [shared_board], [(0.10, 0.80, 0.10)], [p_mcts])
            _write_evalraw_teacher(tea_ab_dir / "ta.npz", [shared_board], [(0.80, 0.10, 0.10)], [p_ab])
            _write_pure_b24_teacher(tea_aux_dir / "tx.npz", [shared_board], [(0.20, 0.20, 0.60)], [p_aux])

            def _make_cfg(out_sub: str) -> bd.DatasetBuildConfig:
                return bd.DatasetBuildConfig(
                    output_dir=str(root / out_sub),
                    shard_prefix="iso3",
                    teacher_sources=[
                        bd.TeacherSourceSpec(name="tm", src_dir=str(tea_mcts_dir), mode="evalraw_npz", target_scope="mcts"),
                        bd.TeacherSourceSpec(name="ta", src_dir=str(tea_ab_dir), mode="evalraw_npz", target_scope="ab"),
                        bd.TeacherSourceSpec(name="tx", src_dir=str(tea_aux_dir), mode="pure_b24_npz", target_scope="ab_aux"),
                    ],
                    raw_mcts_sources=[bd.RawMctsSourceSpec(name="m", src_dir=str(mcts_dir))],
                    raw_ab_sources=[bd.RawAbSourceSpec(name="a", src_dir=str(ab_dir), default_version=2)],
                    total_rows=2,
                    mcts_rows=1,
                    ab_rows=1,
                    ply_lt55_frac=1.0,
                    ply_ge55_frac=0.0,
                    kd_alpha=1.0,
                    mcts_val_kd_alpha=1.0,
                    mcts_pol_kd_alpha=1.0,
                    mcts_pol_late_temp=1.0,
                    ab_val_kd_alpha=1.0,
                    ab_aux_val_weight=0.5,
                    ab_aux_pol_weight=0.4,
                    ab_policy_temp=1.0,
                    ab_bestmove_policy_weight=0.0,
                    teacher_cache_dir=str(cache_dir),
                    min_ab_record_version=2,
                    workers=1,
                    overwrite=True,
                    auto_profile=False,
                )

            mf1 = bd.run_build(_make_cfg("out1"))
            self.assertFalse(mf1["phase1_teachers"]["cache_hit"])
            mf2 = bd.run_build(_make_cfg("out2"))
            self.assertTrue(mf2["phase1_teachers"]["cache_hit"])

            perms, inv_perms = bd._build_d4_tables()
            bn_one = _pack_board(*shared_board)[None, :, :]
            _, _, _, syms = bd.canonicalize_boards_and_policies(bn_one, np.zeros((1, bd.HW), dtype=np.float32), inv_perms)
            sym = int(syms[0])
            p_mcts_c = int(perms[sym][c_mcts])
            p_ab_c = int(perms[sym][c_ab])
            p_aux_c = int(perms[sym][c_aux])

            for mf, out_sub in ((mf1, "out1"), (mf2, "out2")):
                np.testing.assert_allclose(mf["mcts"]["teacher_mean_wld"], [0.10, 0.80, 0.10], atol=2e-4)
                np.testing.assert_allclose(mf["ab"]["primary_teacher_mean_wld"], [0.80, 0.10, 0.10], atol=2e-4)
                np.testing.assert_allclose(mf["ab"]["aux_teacher_mean_wld"], [0.20, 0.20, 0.60], atol=2e-4)
                np.testing.assert_allclose(mf["ab"]["teacher_mean_wld"], [0.50, 0.15, 0.35], atol=2e-4)
                with np.load(root / out_sub / "iso3_0000.npz") as d:
                    gt = d["globalTargetsNC"][:, 0:3].copy()
                    pt = d["policyTargetsNCMove"][:, 0, : bd.HW].astype(np.float64) / 30000.0
                # Identify MCTS row vs AB row by WLD
                mcts_rows = [i for i in range(2) if abs(gt[i, 1] - 0.80) < 0.01]
                ab_rows = [i for i in range(2) if abs(gt[i, 2] - 0.35) < 0.01]
                self.assertEqual(len(mcts_rows), 1)
                self.assertEqual(len(ab_rows), 1)
                self.assertAlmostEqual(pt[mcts_rows[0], p_mcts_c], 1.0, places=3)
                self.assertAlmostEqual(pt[ab_rows[0], p_ab_c], 0.60, places=3)
                self.assertAlmostEqual(pt[ab_rows[0], p_aux_c], 0.40, places=3)

    def test_validate_build_config_ab_aux_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            t_pri = root / "t_pri"
            t_aux = root / "t_aux"
            m_dir = root / "m"
            a_dir = root / "a"
            for d in (t_pri, t_aux, m_dir, a_dir):
                d.mkdir()

            def _base(**kw) -> bd.DatasetBuildConfig:
                defaults = dict(
                    output_dir=str(root / "out"),
                    teacher_sources=[
                        bd.TeacherSourceSpec(name="pri", src_dir=str(t_pri), mode="evalraw_npz", target_scope="ab"),
                    ],
                    raw_mcts_sources=[],
                    raw_ab_sources=[bd.RawAbSourceSpec(name="ab", src_dir=str(a_dir), default_version=2)],
                    total_rows=10,
                    mcts_rows=0,
                    ab_rows=10,
                    ply_lt55_frac=1.0,
                    ply_ge55_frac=0.0,
                )
                defaults.update(kw)
                return bd.DatasetBuildConfig(**defaults)

            # Weight > 0 without ab_aux teacher
            with self.assertRaisesRegex(ValueError, "target_scope='ab_aux'"):
                bd.validate_build_config(_base(ab_aux_val_weight=0.25))
            with self.assertRaisesRegex(ValueError, "target_scope='ab_aux'"):
                bd.validate_build_config(_base(ab_aux_pol_weight=0.25))

            # ab_aux teacher with both weights 0 (silent no-op refused)
            with self.assertRaisesRegex(ValueError, "refusing silent no-op"):
                bd.validate_build_config(
                    _base(
                        teacher_sources=[
                            bd.TeacherSourceSpec(name="pri", src_dir=str(t_pri), mode="evalraw_npz", target_scope="ab"),
                            bd.TeacherSourceSpec(name="aux", src_dir=str(t_aux), mode="pure_b24_npz", target_scope="ab_aux"),
                        ],
                        ab_aux_val_weight=0.0,
                        ab_aux_pol_weight=0.0,
                    )
                )

            # ab_aux with ab_rows == 0
            with self.assertRaisesRegex(ValueError, "requires ab_rows > 0"):
                bd.validate_build_config(
                    _base(
                        teacher_sources=[
                            bd.TeacherSourceSpec(name="m", src_dir=str(t_pri), mode="evalraw_npz", target_scope="both"),
                            bd.TeacherSourceSpec(name="aux", src_dir=str(t_aux), mode="pure_b24_npz", target_scope="ab_aux"),
                        ],
                        raw_mcts_sources=[bd.RawMctsSourceSpec(name="m", src_dir=str(m_dir))],
                        raw_ab_sources=[],
                        mcts_rows=10,
                        ab_rows=0,
                        ab_aux_val_weight=0.25,
                    )
                )

            # ab_aux without primary AB teacher (only mcts + ab_aux)
            with self.assertRaisesRegex(ValueError, "primary AB teacher_source"):
                bd.validate_build_config(
                    _base(
                        teacher_sources=[
                            bd.TeacherSourceSpec(name="m", src_dir=str(t_pri), mode="evalraw_npz", target_scope="mcts"),
                            bd.TeacherSourceSpec(name="aux", src_dir=str(t_aux), mode="pure_b24_npz", target_scope="ab_aux"),
                        ],
                        ab_aux_val_weight=0.25,
                    )
                )

            # Out-of-range / NaN / bool weights
            for bad_w in (-0.1, 1.1, float("nan"), True):
                with self.assertRaises(ValueError):
                    bd.validate_build_config(
                        _base(
                            teacher_sources=[
                                bd.TeacherSourceSpec(name="pri", src_dir=str(t_pri), mode="evalraw_npz", target_scope="ab"),
                                bd.TeacherSourceSpec(name="aux", src_dir=str(t_aux), mode="pure_b24_npz", target_scope="ab_aux"),
                            ],
                            ab_aux_val_weight=bad_w,
                        )
                    )

    def test_provenance_forwarding_and_reusable_dataset_verification(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab"
            t_pri = root / "t_pri"
            t_aux = root / "t_aux"
            out_dir = root / "out"
            for d in (ab_dir, t_pri, t_aux):
                d.mkdir()

            moves = ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"]
            _write_ab_shard(
                ab_dir / "ab_0000.jsonl.gz",
                [{"v": 2, "mv": moves, "op": 8, "sc": [0], "dp": [14], "bd": [""], "pt": [0], "w": "B", "end": "five"}],
            )
            boards = _ab_boards_for_game(moves, op=8)
            p = np.zeros(bd.HW, dtype=np.float32)
            p[_cell(1, 1)] = 1.0
            _write_evalraw_teacher(t_pri / "p.npz", boards, [(0.4, 0.4, 0.2)], [p])
            _write_pure_b24_teacher(t_aux / "a.npz", boards, [(0.6, 0.2, 0.2)], [p])

            cfg = bd.DatasetBuildConfig(
                output_dir=str(out_dir),
                shard_prefix="prov",
                teacher_sources=[
                    bd.TeacherSourceSpec(name="pri", src_dir=str(t_pri), mode="evalraw_npz", target_scope="ab"),
                    bd.TeacherSourceSpec(name="aux", src_dir=str(t_aux), mode="pure_b24_npz", target_scope="ab_aux"),
                ],
                raw_mcts_sources=[],
                raw_ab_sources=[bd.RawAbSourceSpec(name="ab", src_dir=str(ab_dir), default_version=2)],
                total_rows=1,
                mcts_rows=0,
                ab_rows=1,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_aux_val_weight=1.0 / 3.0,
                ab_aux_pol_weight=0.25,
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            mf = bd.run_build(cfg)

            # dataset_profile.extract_manifest_provenance
            prov = dp.extract_manifest_provenance(mf)
            self.assertAlmostEqual(prov["ab_aux_val_weight"], 1.0 / 3.0, places=9)
            self.assertAlmostEqual(prov["ab_aux_pol_weight"], 0.25, places=9)

            # lineage.build_model_lineage
            fake_model = root / "test_tri.bin.lz4"
            fake_model.write_bytes(b"fake-weight")
            lin = lineage.build_model_lineage(
                model_path=fake_model,
                dataset_dir=out_dir,
                model_label="test_tri",
            )
            self.assertAlmostEqual(lin["dataset"]["transforms"]["ab_aux_val_weight"], 1.0 / 3.0, places=9)
            self.assertAlmostEqual(lin["dataset"]["transforms"]["ab_aux_pol_weight"], 0.25, places=9)

            # run_experiment._verify_reusable_dataset exact match, mismatch, and legacy compatibility
            exp_cfg = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["config"]
            runner._verify_reusable_dataset(out_dir, expected_cfg=exp_cfg, verify_hashes=True)

            bad_val = json.loads(json.dumps(exp_cfg))
            bad_val["ab_aux_val_weight"] = 0.5
            with self.assertRaisesRegex(RuntimeError, "ab_aux_val_weight"):
                runner._verify_reusable_dataset(out_dir, expected_cfg=bad_val, verify_hashes=False)

            bad_pol = json.loads(json.dumps(exp_cfg))
            bad_pol["ab_aux_pol_weight"] = 0.5
            with self.assertRaisesRegex(RuntimeError, "ab_aux_pol_weight"):
                runner._verify_reusable_dataset(out_dir, expected_cfg=bad_pol, verify_hashes=False)

            # Realistic legacy single-teacher manifest (no ab_aux teacher, lacking ab_aux_* keys)
            # must match expected_cfg with 0.0 AND reject non-zero expected ab_aux_* weights.
            out_legacy = root / "out_legacy"
            cfg_leg = bd.DatasetBuildConfig(
                output_dir=str(out_legacy),
                shard_prefix="leg",
                teacher_sources=[
                    bd.TeacherSourceSpec(name="pri", src_dir=str(t_pri), mode="evalraw_npz", target_scope="both"),
                ],
                raw_mcts_sources=[],
                raw_ab_sources=[bd.RawAbSourceSpec(name="ab", src_dir=str(ab_dir), default_version=2)],
                total_rows=1,
                mcts_rows=0,
                ab_rows=1,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            bd.run_build(cfg_leg)
            mf_leg_path = out_legacy / "manifest.json"
            mf_leg = json.loads(mf_leg_path.read_text(encoding="utf-8"))
            leg_exp = json.loads(json.dumps(mf_leg["config"]))
            mf_leg["config"].pop("ab_aux_val_weight", None)
            mf_leg["config"].pop("ab_aux_pol_weight", None)
            mf_leg_path.write_text(json.dumps(mf_leg), encoding="utf-8")
            runner._verify_reusable_dataset(out_legacy, expected_cfg=leg_exp, verify_hashes=True)

            leg_nonzero = json.loads(json.dumps(leg_exp))
            leg_nonzero["ab_aux_val_weight"] = 0.25
            with self.assertRaisesRegex(RuntimeError, "ab_aux_val_weight"):
                runner._verify_reusable_dataset(out_legacy, expected_cfg=leg_nonzero, verify_hashes=False)

    def test_lab5m_06_and_07_single_variable_spec_parity(self):
        base_dir = ROOT / "experiments" / "lab5m_00_base"
        ab400_dir = ROOT / "experiments" / "lab5m_05_ab400v"
        ctrl_dir = ROOT / "experiments" / "lab5m_06_ctrl_s350_0v"
        tri_dir = ROOT / "experiments" / "lab5m_07_ab400v_triblend"

        base_ds = bd.load_yaml_strict((base_dir / "dataset.yaml").read_text(encoding="utf-8"))
        ab400_ds = bd.load_yaml_strict((ab400_dir / "dataset.yaml").read_text(encoding="utf-8"))
        ctrl_ds = bd.load_yaml_strict((ctrl_dir / "dataset.yaml").read_text(encoding="utf-8"))
        tri_ds = bd.load_yaml_strict((tri_dir / "dataset.yaml").read_text(encoding="utf-8"))

        self.assertEqual(runner.load_experiment_spec(ctrl_dir / "experiment.yaml")["experiment_id"], "lab5m_06_ctrl_s350_0v")
        self.assertEqual(runner.load_experiment_spec(tri_dir / "experiment.yaml")["experiment_id"], "lab5m_07_ab400v_triblend")

        # Shared scalar hyperparams across 00, 05, 06, 07
        shared_keys = (
            "total_rows", "mcts_rows", "ab_rows", "ply_lt55_frac", "ply_ge55_frac", "kd_alpha",
            "mcts_val_kd_alpha", "mcts_pol_kd_alpha", "mcts_pol_late_temp", "mcts_td0_weight",
            "mcts_max_ply", "mcts_parity_policy", "mcts_draw_keep_prob", "ab_wm_kd_alpha",
            "ab_val_kd_alpha", "ab_td0_weight", "ab_bestmove_policy_weight", "ab_policy_temp",
            "ab_cp_temp", "ab_mate_thresh", "ab_bd_policy", "ab_max_ply", "ab_draw_cap_policy",
            "ab_draw_keep_prob", "min_ab_record_version", "seed", "raw_mcts_sources",
        )
        for k in shared_keys:
            self.assertEqual(ctrl_ds[k], base_ds[k], f"lab5m_06 mismatch vs 00_base on {k}")
            self.assertEqual(tri_ds[k], ctrl_ds[k], f"lab5m_07 mismatch vs 06_ctrl on {k}")

        # Exact matched [0, 350) AB slice across 05, 06, 07
        self.assertEqual(ctrl_ds["raw_ab_sources"], ab400_ds["raw_ab_sources"])
        self.assertEqual(tri_ds["raw_ab_sources"], ab400_ds["raw_ab_sources"])
        self.assertEqual(ctrl_ds["raw_ab_sources"][0]["shard_start"], 0)
        self.assertEqual(ctrl_ds["raw_ab_sources"][0]["shard_end"], 350)

        # lab5m_06 has 0.0 aux weights & 0v AB teacher (target_scope='ab')
        self.assertEqual(ctrl_ds["ab_aux_val_weight"], 0.0)
        self.assertEqual(ctrl_ds["ab_aux_pol_weight"], 0.0)
        self.assertEqual(len(ctrl_ds["teacher_sources"]), 5)
        self.assertEqual([t["target_scope"] for t in ctrl_ds["teacher_sources"]], ["mcts", "mcts", "mcts", "mcts", "ab"])
        self.assertEqual(ctrl_ds["teacher_sources"][-1]["pool_id"], "TEACHER-ab-v4-wide-b24")

        # lab5m_07 matches lab5m_06 teachers + adds TEACHER-ab-v4-400v-s350 as ab_aux
        self.assertEqual(tri_ds["teacher_sources"][:5], ctrl_ds["teacher_sources"])
        self.assertEqual(len(tri_ds["teacher_sources"]), 6)
        aux_t = tri_ds["teacher_sources"][5]
        self.assertEqual(aux_t["pool_id"], "TEACHER-ab-v4-400v-s350")
        self.assertEqual(aux_t["mode"], "pure_b24_npz")
        self.assertEqual(aux_t["target_scope"], "ab_aux")
        self.assertTrue(math.isclose(tri_ds["ab_aux_val_weight"], 1.0 / 3.0, rel_tol=1e-9))
        self.assertEqual(tri_ds["ab_aux_pol_weight"], 0.25)

        # S1 & S2 training configs match lab5m_00_base identically except train_datas
        for stage_file in ("stage1.yaml", "stage2.yaml"):
            s_base = bd.load_yaml_strict((base_dir / stage_file).read_text(encoding="utf-8"))
            for spec_dir, exp_ds in (
                (ctrl_dir, "${DATASETS_ROOT}/ds_lab5m_06_ctrl_s350_0v"),
                (tri_dir, "${DATASETS_ROOT}/ds_lab5m_07_ab400v_triblend"),
            ):
                s_cand = bd.load_yaml_strict((spec_dir / stage_file).read_text(encoding="utf-8"))
                self.assertEqual(s_cand["train_datas"], [exp_ds])
                s_cand_cmp = {k: v for k, v in s_cand.items() if k != "train_datas"}
                s_base_cmp = {k: v for k, v in s_base.items() if k != "train_datas"}
                self.assertEqual(s_cand_cmp, s_base_cmp, f"{spec_dir.name}/{stage_file} differs from lab5m_00_base")


if __name__ == "__main__":
    unittest.main()
