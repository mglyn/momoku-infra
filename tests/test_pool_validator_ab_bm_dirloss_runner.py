#!/usr/bin/env python3
"""Unit & integration tests for pool validation, strict stone parity, AB bestmove policy, WLD direction loss, and versioned experiment runner."""
from __future__ import annotations

import gzip
import json
import math
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datagen.build_dataset import (  # noqa: E402
    BOARD_SIZE,
    DatasetAuditError,
    HW,
    PACKED_BYTES,
    _apply_policy_temperature,
    _build_d4_tables,
    d4_canonical_key_and_sym_from_packed,
    load_build_config,
    run_build,
    valid_stone_parity_mask,
    validate_build_config,
)
from datagen.dataset_profile import profile_npz_arrays  # noqa: E402
from datagen.validate_pool import (  # noqa: E402
    _reconstruct_moves_from_planes,
    has_five_in_a_row_batch,
    validate_pool,
)
from scripts.run_experiment import (  # noqa: E402
    _find_latest_ema_ckpt,
    _resolve_placeholders,
    check_git_clean,
    load_experiment_spec,
    run_experiment,
)

try:
    import torch

    TRAINER_ROOT = REPO_ROOT / "training" / "trainer"
    if str(TRAINER_ROOT) not in sys.path:
        sys.path.insert(0, str(TRAINER_ROOT))
    from trainer.loss.supervised import (  # noqa: E402
        compute_supervised_loss_statistics,
        compute_supervised_losses,
        value_direction_loss,
    )

    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _pack_board(own_cells: list[int], opp_cells: list[int]) -> np.ndarray:
    planes = np.zeros((3, HW), dtype=np.uint8)
    planes[0, :] = 1
    if own_cells:
        planes[1, own_cells] = 1
    if opp_cells:
        planes[2, opp_cells] = 1
    return np.packbits(planes, axis=1, bitorder="big")


def _write_mcts_shard(
    path: Path,
    boards: list[tuple[list[int], list[int]]],
    wlds: list[tuple[float, float, float]],
    pol_cells: list[int],
) -> None:
    n = len(boards)
    bn = np.zeros((n, 22, PACKED_BYTES), dtype=np.uint8)
    gt = np.zeros((n, 39), dtype=np.float32)
    pt = np.zeros((n, 2, HW + 1), dtype=np.float32)
    for i, ((own_c, opp_c), (w, l, d), pc) in enumerate(zip(boards, wlds, pol_cells)):
        bn[i, :3, :] = _pack_board(own_c, opp_c)
        gt[i, 0:3] = (w, l, d)
        gt[i, 16:19] = (w, l, d)
        gt[i, 25] = 1.0
        gt[i, 26] = 1.0
        pt[i, 0, pc] = 1.0
    np.savez(path, binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt)


def _write_teacher_shard(
    path: Path,
    boards: list[tuple[list[int], list[int]]],
    wlds: list[tuple[float, float, float]],
    pols: list[np.ndarray],
) -> None:
    n = len(boards)
    bn = np.zeros((n, 3, PACKED_BYTES), dtype=np.uint8)
    wld_arr = np.asarray(wlds, dtype=np.float32)
    pol_arr = np.asarray(pols, dtype=np.float16)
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
        teacher_wld=wld_arr,
        teacher_pol=pol_arr,
        teacher_meta_json=np.array(meta),
    )


class TestPoolValidatorAndParity(unittest.TestCase):
    def test_has_five_in_a_row_all_directions(self) -> None:
        # Empty, 4-in-a-row, horizontal 5, vertical 5, diag-DR 5, diag-DL 5
        planes = np.zeros((6, HW), dtype=np.uint8)
        for c in (0, 1, 2, 3):
            planes[1, c] = 1
        for x in range(5, 10):
            planes[2, 7 * BOARD_SIZE + x] = 1
        for y in range(2, 7):
            planes[3, y * BOARD_SIZE + 4] = 1
        for k in range(5):
            planes[4, (3 + k) * BOARD_SIZE + (3 + k)] = 1
        for k in range(5):
            planes[5, (3 + k) * BOARD_SIZE + (10 - k)] = 1
        got = has_five_in_a_row_batch(planes).tolist()
        self.assertEqual(got, [False, False, True, True, True, True])

    def test_validate_pool_blocks_handicap_parity_and_five_in_a_row(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1) Clean legal-parity MCTS shard -> PASS
            clean_dir = root / "clean_mcts"
            clean_dir.mkdir()
            clean_boards = [
                ([112, 113], [97, 98]),  # even ply=4, own==opp (legal)
                ([112], [97, 98]),       # odd ply=3, own==opp-1 (legal)
            ] * 30
            _write_mcts_shard(
                clean_dir / "s0.npz",
                clean_boards,
                [(0.45, 0.35, 0.20)] * len(clean_boards),
                [114] * len(clean_boards),
            )
            res_ok = validate_pool(clean_dir, kind="mcts")
            self.assertTrue(res_ok["pass"], res_ok["violations"])
            self.assertEqual(res_ok["stats"]["invalid_stone_parity_rows"], 0)
            self.assertEqual(res_ok["stats"]["terminal_five_rows"], 0)

            # 2) Corrupted KataGomo PL[W] 2-stone handicap shard -> FAIL fail-closed
            bad_dir = root / "handicap_mcts"
            bad_dir.mkdir()
            bad_boards = [
                ([112, 113, 127], [97, 98]),   # own=3, opp=2 (illegal +1!)
                ([97, 98], [112, 113, 127, 128]),  # own=2, opp=4 (illegal -2!)
            ] * 30
            _write_mcts_shard(
                bad_dir / "s0.npz",
                bad_boards,
                [(0.99, 0.01, 0.00), (0.01, 0.99, 0.00)] * 30,
                [114] * len(bad_boards),
            )
            res_bad = validate_pool(bad_dir, kind="mcts")
            self.assertFalse(res_bad["pass"])
            self.assertEqual(res_bad["stats"]["invalid_stone_parity_rows"], 60)
            self.assertGreater(res_bad["stats"]["early_ply_1_6_near_mate_frac"], 0.95)
            self.assertTrue(any("Illegal Freestyle stone parity" in v for v in res_bad["violations"]))
            self.assertTrue(any("near-mate rate" in v for v in res_bad["violations"]))

            # 3) Terminal 5-in-a-row board -> FAIL fail-closed
            five_dir = root / "five_mcts"
            five_dir.mkdir()
            five_boards = [([105, 106, 107, 108, 109], [0, 1, 2, 3, 4])]
            _write_mcts_shard(five_dir / "s0.npz", five_boards, [(1.0, 0.0, 0.0)], [114])
            res_five = validate_pool(five_dir, kind="mcts")
            self.assertFalse(res_five["pass"])
            self.assertEqual(res_five["stats"]["terminal_five_rows"], 1)

    def test_validate_pool_ab_coordinates_and_post_terminal_five(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            legal_mvs = ["7,7", "7,8", "8,7", "6,5", "9,7", "8,8", "10,7", "5,5", "11,7"]

            # 1) Legal 9-ply Black 5-in-a-row ending immediately -> PASS
            d_ok = root / "ab_ok"
            d_ok.mkdir()
            rec_ok = {
                "v": 2,
                "op": 3,
                "w": "B",
                "end": "five",
                "mv": legal_mvs,
                "sc": [10, 20, 30, 40, 50, 31000],
                "bd": [""] * 6,
            }
            with gzip.open(d_ok / "g0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_ok) + "\n")
            res_ok = validate_pool(d_ok, kind="ab")
            self.assertTrue(res_ok["pass"], res_ok["violations"])
            self.assertEqual(res_ok["stats"]["terminal_five_rows"], 0)
            self.assertEqual(res_ok["stats"]["bad_schema_games"], 0)

            # 2) Post-terminal moves continuing after 5-in-a-row -> FAIL
            d_post = root / "ab_post_five"
            d_post.mkdir()
            rec_post = {
                "v": 2,
                "op": 3,
                "w": "B",
                "end": "five",
                "mv": legal_mvs + ["0,0", "1,0"],
                "sc": [10, 20, 30, 40, 50, 31000, -31000, 31000],
                "bd": [""] * 8,
            }
            with gzip.open(d_post / "g0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_post) + "\n")
            res_post = validate_pool(d_post, kind="ab")
            self.assertFalse(res_post["pass"])
            self.assertEqual(res_post["stats"]["terminal_five_rows"], 2)
            self.assertTrue(any("5-in-a-row" in v for v in res_post["violations"]))

            # 3) Out-of-range coordinate "15,7" -> FAIL
            d_oob = root / "ab_oob"
            d_oob.mkdir()
            rec_oob = {
                "v": 2,
                "op": 3,
                "w": "B",
                "end": "five",
                "mv": legal_mvs[:-1] + ["15,7"],
                "sc": [10] * 6,
                "bd": [""] * 6,
            }
            with gzip.open(d_oob / "g0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec_oob) + "\n")
            res_oob = validate_pool(d_oob, kind="ab")
            self.assertFalse(res_oob["pass"])
            self.assertEqual(res_oob["stats"]["bad_schema_games"], 1)
            self.assertTrue(any("malformed AB games" in v for v in res_oob["violations"]))

    def test_validate_pool_npz_row_count_mismatch_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_dir = root / "bad_ds"
            ds_dir.mkdir()
            bn = np.zeros((2, 22, PACKED_BYTES), dtype=np.uint8)
            bn[0, :3, :] = _pack_board([112, 113], [97, 98])
            bn[1, :3, :] = _pack_board([112], [97, 98])
            # Mismatched globalTargetsNC row count (1 instead of 2)
            gt = np.zeros((1, 39), dtype=np.float32)
            gt[0, 0:3] = (0.4, 0.3, 0.3)
            gt[0, 16:19] = (0.4, 0.3, 0.3)
            pt = np.zeros((2, 2, HW + 1), dtype=np.float32)
            pt[:, 0, 114] = 1.0
            np.savez(ds_dir / "bad_0000.npz", binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt)
            with self.assertRaises(ValueError) as ctx:
                validate_pool(ds_dir, kind="dataset")
            self.assertIn("globalTargetsNC shape", str(ctx.exception))

    def test_validate_pool_raw_mcts_pass_only_vs_built_dataset(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 101 legal non-terminal rows + 1 raw KataGomo pass-only row (pass slot index HW=225 > 0, board sum == 0)
            pool_dir = root / "mcts_pass"
            pool_dir.mkdir()
            n = 102
            bn = np.zeros((n, 22, PACKED_BYTES), dtype=np.uint8)
            gt = np.zeros((n, 39), dtype=np.float32)
            pt = np.zeros((n, 2, HW + 1), dtype=np.float32)
            for i in range(n - 1):
                bn[i, :3, :] = _pack_board([112, 113], [97, 98])
                gt[i, 0:3] = (0.45, 0.35, 0.20)
                gt[i, 16:19] = (0.45, 0.35, 0.20)
                pt[i, 0, 114] = 1.0
            # Row n-1: pass-only row (0 mass on 0..224, 399 visits on pass index 225)
            bn[n - 1, :3, :] = _pack_board([0, 112], [1, 97])
            gt[n - 1, 0:3] = (0.0, 0.0, 1.0)
            gt[n - 1, 16:19] = (0.0, 0.0, 1.0)
            pt[n - 1, 0, HW] = 399.0
            np.savez(pool_dir / "s0.npz", binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt)

            # Raw MCTS pool: pass-only row (<1%) is tracked separately and does NOT fail as bad_pol_rows
            res_mcts = validate_pool(pool_dir, kind="mcts")
            self.assertTrue(res_mcts["pass"], res_mcts["violations"])
            self.assertEqual(res_mcts["stats"]["bad_pol_rows"], 0)
            self.assertEqual(res_mcts["stats"]["pass_only_pol_rows"], 1)
            self.assertEqual(res_mcts["stats"]["top1_on_occ_rows"], 0)

            # Built dataset: MUST STILL reject pass-only row at 0 tolerance!
            res_ds = validate_pool(pool_dir, kind="dataset")
            self.assertFalse(res_ds["pass"])
            self.assertEqual(res_ds["stats"]["bad_pol_rows"], 1)

            # Raw MCTS with all-zero policy (including pass=0) -> MUST FAIL as bad_pol_rows!
            zero_dir = root / "mcts_zero"
            zero_dir.mkdir()
            pt_zero = pt.copy()
            pt_zero[n - 1, 0, HW] = 0.0
            np.savez(zero_dir / "s0.npz", binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt_zero)
            res_zero = validate_pool(zero_dir, kind="mcts")
            self.assertFalse(res_zero["pass"])
            self.assertEqual(res_zero["stats"]["bad_pol_rows"], 1)

    def test_validate_pool_momoku_crosscheck_detects_sign_flip_and_transpose(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pool_dir = root / "mcts"
            pool_dir.mkdir()
            boards, wlds, pols = [], [], []
            for i in range(24):
                b_extra = (2 + (i // 6)) * BOARD_SIZE + (2 + (i % 6))
                w_extra = (12 - (i // 6)) * BOARD_SIZE + (12 - (i % 6))
                boards.append(([112, b_extra], [96, w_extra]))
                if i % 2 == 0:
                    wlds.append((0.92, 0.04, 0.04))
                else:
                    wlds.append((0.04, 0.92, 0.04))
                pols.append(1 * BOARD_SIZE + 10)  # (x=10, y=1)
            _write_mcts_shard(pool_dir / "s0.npz", boards, wlds, pols)

            dummy_w = root / "official.bin.lz4"
            dummy_w.write_bytes(b"dummy")

            def _make_mock_engine(mode: str) -> Path:
                py_impl = root / f"mock_{mode}.py"
                py_impl.write_text(
                    f"""import sys
mode = {mode!r}
for raw in sys.stdin:
    ln = raw.strip()
    if ln == "isready":
        print("readyok", flush=True)
    elif ln.startswith("position "):
        parts = ln.split()
        mvs = parts[parts.index("moves")+1:] if "moves" in parts else []
        ev = 0
        for mv in mvs:
            x, y = map(int, mv.split(","))
            if 2 <= x <= 7 and 2 <= y <= 5:
                ev = (y - 2) * 6 + (x - 2)
        sign = 1 if (ev % 2 == 0) else -1
        if mode == "flip":
            sign = -sign
    elif ln == "eval":
        nn = 0 if mode == "fallback" else 1
        if sign > 0:
            print(f"info eval cp 400 wdl 900 50 50 nnue {{nn}}", flush=True)
        else:
            print(f"info eval cp -400 wdl 50 50 900 nnue {{nn}}", flush=True)
    elif ln == "policy":
        nn = 0 if mode == "fallback" else 1
        mv = "1,10" if mode == "transpose" else "10,1"
        print(f"info policy nnue {{nn}} {{mv}}:800 11,1:100 12,1:50 13,1:30 14,1:20", flush=True)
    elif ln == "quit":
        break
""",
                    encoding="utf-8",
                )
                if os.name == "nt":
                    wrapper = root / f"mock_{mode}.cmd"
                    wrapper.write_text(f'@"{sys.executable}" "{py_impl}"\r\n', encoding="utf-8")
                else:
                    wrapper = root / f"mock_{mode}.sh"
                    wrapper.write_text(f'#!/usr/bin/env bash\nexec "{sys.executable}" "{py_impl}"\n', encoding="utf-8")
                    wrapper.chmod(wrapper.stat().st_mode | stat.S_IXUSR)
                return wrapper

            ok_res = validate_pool(
                pool_dir, kind="mcts", engine_path=_make_mock_engine("ok"), weight_path=dummy_w, momoku_samples=24
            )
            self.assertTrue(ok_res["pass"], ok_res["violations"])
            self.assertEqual(ok_res["momoku_crosscheck"]["strong_value_sign_agree"], 1.0)
            self.assertEqual(ok_res["momoku_crosscheck"]["policy_top1_in_momoku_top5"], 1.0)

            flip_res = validate_pool(
                pool_dir, kind="mcts", engine_path=_make_mock_engine("flip"), weight_path=dummy_w, momoku_samples=24
            )
            self.assertFalse(flip_res["pass"])
            self.assertTrue(any("sign agreement" in v for v in flip_res["violations"]))

            tr_res = validate_pool(
                pool_dir, kind="mcts", engine_path=_make_mock_engine("transpose"), weight_path=dummy_w, momoku_samples=24
            )
            self.assertFalse(tr_res["pass"])
            self.assertTrue(any("policy top1-in-top5" in v for v in tr_res["violations"]))

            fb_res = validate_pool(
                pool_dir, kind="mcts", engine_path=_make_mock_engine("fallback"), weight_path=dummy_w, momoku_samples=24
            )
            self.assertFalse(fb_res["pass"])
            self.assertTrue(any("NNUE fallback" in v for v in fb_res["violations"]))

    def test_profile_npz_arrays_tracks_invalid_stone_parity(self) -> None:
        b1 = _pack_board([112, 113], [97, 98])
        b2 = _pack_board([112, 113, 127], [97, 98])  # invalid own-opp=+1
        own_p = np.stack([b1[1], b2[1]], axis=0)
        opp_p = np.stack([b1[2], b2[2]], axis=0)
        wld = np.array([[0.4, 0.3, 0.3], [0.99, 0.01, 0.0]], dtype=np.float32)
        pol = np.zeros((2, HW), dtype=np.float32)
        pol[:, 114] = 1.0
        res = profile_npz_arrays(own_p, opp_p, wld, pol)
        self.assertEqual(res["invalid_stone_parity_rows"], 1)


class TestBuildDatasetParityAndAbBestmove(unittest.TestCase):
    def test_mcts_parity_drop_invalid_and_reject_modes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcts_dir = root / "mcts"
            tea_dir = root / "tea"
            mcts_dir.mkdir()
            tea_dir.mkdir()

            legal_boards = [
                ([112, 113 + i], [97, 98 + i]) for i in range(12)
            ]
            bad_boards = [
                ([112, 113, 127 + i], [97, 98]) for i in range(4)
            ]
            all_boards = legal_boards + bad_boards
            all_wlds = [(0.45, 0.35, 0.20)] * len(all_boards)
            all_pol_cells = [10] * len(all_boards)
            _write_mcts_shard(mcts_dir / "m0.npz", all_boards, all_wlds, all_pol_cells)

            tea_pols = []
            for _ in all_boards:
                p = np.zeros(HW, dtype=np.float32)
                p[10] = 0.7
                p[11] = 0.3
                tea_pols.append(p)
            _write_teacher_shard(tea_dir / "t0.npz", all_boards, all_wlds, tea_pols)

            # Mode 1: drop_invalid retains only the 12 legal rows and passes strict audit
            cfg_drop = {
                "output_dir": str(root / "out_drop"),
                "shard_prefix": "drop_test",
                "shard_size": 100,
                "num_buckets": 2,
                "total_rows": 12,
                "mcts_rows": 12,
                "ab_rows": 0,
                "ply_lt55_frac": 1.0,
                "ply_ge55_frac": 0.0,
                "mcts_parity_policy": "drop_invalid",
                "auto_profile": True,
                "overwrite": True,
                "workers": 1,
                "teacher_sources": [{"name": "t0", "src_dir": str(tea_dir), "mode": "evalraw_npz"}],
                "raw_mcts_sources": [{"name": "m0", "src_dir": str(mcts_dir)}],
                "raw_ab_sources": [],
            }
            cfg_p = root / "cfg_drop.yaml"
            cfg_p.write_text(yaml.safe_dump(cfg_drop), encoding="utf-8")
            mf = run_build(load_build_config(cfg_p))
            self.assertTrue(mf["audit_pass"])
            self.assertEqual(mf["total_written"], 12)
            self.assertEqual(mf["phase2a_mcts"]["dropped_invalid_parity_rows"], 4)
            aud = json.loads((root / "out_drop" / "audit.json").read_text(encoding="utf-8"))
            self.assertEqual(aud["invariants"]["non_standard_parity_rows"], 0)

            # Mode 2: reject raises DatasetAuditError immediately
            cfg_rej = dict(cfg_drop)
            cfg_rej["output_dir"] = str(root / "out_rej")
            cfg_rej["mcts_parity_policy"] = "reject"
            cfg_rej_p = root / "cfg_rej.yaml"
            cfg_rej_p.write_text(yaml.safe_dump(cfg_rej), encoding="utf-8")
            with self.assertRaises(DatasetAuditError):
                run_build(load_build_config(cfg_rej_p))

    def test_ab_bestmove_soft_policy_blend_exact_d4_cell_and_gated(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab"
            tea_dir = root / "tea"
            ab_dir.mkdir()
            tea_dir.mkdir()

            # Legal 9-ply Freestyle game where Black completes 5-in-a-row on move 9 (ply 8: 11,7):
            #   Black: (7,7), (8,7), (9,7), (10,7), (11,7)
            #   White: (7,8), (6,5), (8,8), (5,5)
            # Starting from 3-ply opening ["7,7", "7,8", "8,7"] (asymmetric under all 8 D4 transforms):
            #   step 0 (ply=3, White plays "6,5"=cell 81): credible non-mate -> MUST blend 0.10 onto exact D4 cell
            #   step 1 (ply=4, Black plays "9,7"): pt=1 -> MUST NOT blend
            #   step 2 (ply=5, White plays "8,8"): bd="L" -> MUST NOT blend
            #   step 3 (ply=6, Black plays "10,7"): losing/mate sc=-31000 -> MUST NOT blend
            #   step 4 (ply=7, White plays "5,5"): dp=0 -> MUST NOT blend
            #   step 5 (ply=8, Black plays "11,7" winning 5): winning mate sc=+31000 -> mate path, not ab_bestmove
            mvs = ["7,7", "7,8", "8,7", "6,5", "9,7", "8,8", "10,7", "5,5", "11,7"]
            rec = {
                "v": 2,
                "op": 3,
                "w": "B",
                "end": "five",
                "mv": mvs,
                "sc": [40, 30, 20, -31000, 15, 31000],
                "dp": [12, 12, 12, 12, 0, 12],
                "bd": ["", "", "L", "", "", ""],
                "pt": [0, 1, 0, 0, 0, 0],
            }
            with gzip.open(ab_dir / "ab0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

            idxs = [int(s.split(",")[1]) * BOARD_SIZE + int(s.split(",")[0]) for s in mvs]
            boards, wlds, tea_pols = [], [], []
            b_pts, w_pts = idxs[0:3:2], idxs[1:3:2]
            for step in range(6):
                ply = 3 + step
                if step > 0:
                    prev = ply - 1
                    (b_pts if (prev & 1) == 0 else w_pts).append(idxs[prev])
                stm_b = (ply & 1) == 0
                own_l = list(b_pts if stm_b else w_pts)
                opp_l = list(w_pts if stm_b else b_pts)
                boards.append((own_l, opp_l))
                wlds.append((0.40, 0.30, 0.30))
                p = np.zeros(HW, dtype=np.float32)
                p[0] = 0.80  # (0, 0)
                p[1] = 0.20  # (1, 0)
                tea_pols.append(p)
            _write_teacher_shard(tea_dir / "t0.npz", boards, wlds, tea_pols)

            # Compute exact expected D4-canonicalized cells for step 0 (ply=3)
            perms, _inv_perms = _build_d4_tables()
            ply3_packed = _pack_board(boards[0][0], boards[0][1])[None, :, :]
            _, _, syms = d4_canonical_key_and_sym_from_packed(ply3_packed)
            sym0 = int(syms[0])
            expected_bm_cell = int(perms[sym0][idxs[3]])      # canonical index of "6,5" (cell 81)
            expected_t0_cell = int(perms[sym0][0])            # canonical index of (0,0)
            expected_t1_cell = int(perms[sym0][1])            # canonical index of (1,0)
            self.assertEqual(len({expected_bm_cell, expected_t0_cell, expected_t1_cell}), 3)

            cfg_d = {
                "output_dir": str(root / "out_bm"),
                "shard_prefix": "ab_bm",
                "shard_size": 100,
                "num_buckets": 2,
                "total_rows": 6,
                "mcts_rows": 0,
                "ab_rows": 6,
                "ply_lt55_frac": 1.0,
                "ply_ge55_frac": 0.0,
                "ab_policy_temp": 0.65,
                "ab_bestmove_policy_weight": 0.10,
                "min_ab_record_version": 2,
                "auto_profile": True,
                "overwrite": True,
                "workers": 1,
                "teacher_sources": [{"name": "t0", "src_dir": str(tea_dir), "mode": "evalraw_npz"}],
                "raw_mcts_sources": [],
                "raw_ab_sources": [{"name": "ab0", "src_dir": str(ab_dir), "default_version": 2}],
            }
            cfg_p = root / "cfg_bm.yaml"
            cfg_p.write_text(yaml.safe_dump(cfg_d), encoding="utf-8")
            mf = run_build(load_build_config(cfg_p))
            self.assertTrue(mf["audit_pass"])
            # ONLY step 0 (ply=3) qualifies as credible non-mate AB bestmove!
            self.assertEqual(mf["ab"]["bestmove_applied_rows"], 1)

            with np.load(root / "out_bm" / "ab_bm_0000.npz") as z:
                bn = z["binaryInputNCHWPacked"][:, 1:3, :]
                plys = np.unpackbits(bn, axis=2, bitorder="big")[:, :, :HW].sum(axis=(1, 2))
                pt = z["policyTargetsNCMove"][:, 0, :HW]
                base_p = _apply_policy_temperature(np.array([[0.80, 0.20]], dtype=np.float32), 0.65)[0]
                for i in range(6):
                    probs = pt[i].astype(np.float64) / 30000.0
                    nz = set(np.flatnonzero(pt[i] > 0).tolist())
                    ply_i = int(plys[i])
                    if ply_i == 3:
                        # Exact D4 canonical cell verification (NOT just sorted probs!)
                        self.assertEqual(nz, {expected_bm_cell, expected_t0_cell, expected_t1_cell})
                        self.assertAlmostEqual(probs[expected_bm_cell], 0.10, delta=0.002)
                        self.assertAlmostEqual(probs[expected_t0_cell], 0.90 * float(base_p[0]), delta=0.002)
                        self.assertAlmostEqual(probs[expected_t1_cell], 0.90 * float(base_p[1]), delta=0.002)
                    elif ply_i in (4, 5, 6, 7):
                        # Non-credible / losing-mate rows remain unmodified sharpened teacher (2 cells)
                        self.assertEqual(len(nz), 2)
                        s_vals = sorted(probs[list(nz)].tolist())
                        self.assertAlmostEqual(s_vals[0], float(base_p[1]), delta=0.002)
                        self.assertAlmostEqual(s_vals[1], float(base_p[0]), delta=0.002)


@unittest.skipUnless(HAS_TORCH, "PyTorch required for supervised.py directional loss tests")
class TestValueDirectionLoss(unittest.TestCase):
    def test_directional_loss_exact_formula_and_train_eval_parity(self) -> None:
        vt = torch.tensor(
            [
                [0.40, 0.40, 0.20],
                [0.00, 0.00, 1.00],
                [0.24, 0.16, 0.60],
                [0.06, 0.04, 0.90],
            ],
            dtype=torch.float32,
        )
        v_logits = torch.tensor(
            [
                [0.5, 0.5, 0.0],
                [2.0, -2.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            dtype=torch.float32,
            requires_grad=True,
        )
        per_row = value_direction_loss(v_logits, vt, min_decisive=0.25, reduction="none")
        self.assertAlmostEqual(float(per_row[0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(per_row[1].item()), 0.0, places=6)
        exp_kl = 0.6 * math.log(0.6 / 0.5) + 0.4 * math.log(0.4 / 0.5)
        self.assertAlmostEqual(float(per_row[2].item()), exp_kl, places=6)
        self.assertAlmostEqual(float(per_row[3].item()), 0.4 * exp_kl, places=6)

        pol = torch.zeros((4, 1, 15, 15), dtype=torch.float32, requires_grad=True)
        pt = torch.full((4, 1, 15, 15), 1.0 / 225.0, dtype=torch.float32)
        data = {"value_target": vt, "policy_target": pt}
        results = {"value": v_logits, "policy": pol}
        total_tr, ld_tr, _ = compute_supervised_losses(
            "KL+KL",
            data,
            results,
            policy_reg_lambda=0.001,
            value_policy_ratio=2,
            value_direction_lambda=0.10,
            value_direction_min_decisive=0.25,
        )
        total_tr.backward()
        self.assertIsNotNone(v_logits.grad)
        self.assertIn("value_dir_loss", ld_tr)

        ld_ev, _ = compute_supervised_loss_statistics(
            "KL+KL",
            data,
            {"value": v_logits.detach(), "policy": pol.detach()},
            policy_reg_lambda=0.001,
            value_policy_ratio=2,
            value_direction_lambda=0.10,
            value_direction_min_decisive=0.25,
        )
        self.assertIn("value_dir_loss", ld_ev)
        ev_dir_mean = float((ld_ev["value_dir_loss"].sum / ld_ev["value_dir_loss"].count).item())
        self.assertAlmostEqual(float(ld_tr["value_dir_loss"].item()), ev_dir_mean, places=6)

        # Validation guards including NaN / Inf / bool (P3-03)
        for bad_lam in (-0.1, float("nan"), float("inf"), float("-inf"), True):
            with self.assertRaises(ValueError):
                compute_supervised_losses("KL+KL", data, results, value_direction_lambda=bad_lam)
        for bad_md in (0.0, -0.5, float("nan"), float("inf"), False):
            with self.assertRaises(ValueError):
                value_direction_loss(v_logits, vt, min_decisive=bad_md)
            with self.assertRaises(ValueError):
                compute_supervised_losses(
                    "KL+KL", data, results, value_direction_lambda=0.1, value_direction_min_decisive=bad_md
                )


class TestVersionedExperimentSpecsAndRunner(unittest.TestCase):
    def _make_mock_layout(self, root: Path) -> None:
        for rel in (
            "pools/teacher_b24/mcts_v3_gold",
            "pools/teacher_b24/mcts_v5_tight/w1",
            "pools/teacher_b24/mcts_v5_tight/w2",
            "pools/teacher_b24/mcts_v5_tight/w3",
            "pools/teacher_b24/ab_v4_wide_50k",
            "pools/teacher_b24/ab_v4_400v_s350",
            "pools/mcts_v3_gold",
            "pools/mcts_v5_tight/w1",
            "pools/mcts_v5_tight/w2",
            "pools/mcts_v5_tight/w3",
            "pools/ab_v4_wide_50k",
            "pools/vdata/vdata_mcts",
            "pools/vdata/vdata_ab",
            "assets",
        ):
            (root / rel).mkdir(parents=True, exist_ok=True)
        for fn in ("stc_tune_256.json", "ltc_validate_256.json", "oracle_bench_1600.jsonl"):
            (root / "assets" / fn).write_text("[]", encoding="utf-8")
        (root / "assets" / "mix9svqfreestyle_bsmix.bin.lz4").write_bytes(b"mock-official-weight")

    def test_placeholder_resolution_fails_closed_on_unknown_and_lowercase_vars(self) -> None:
        self.assertEqual(_resolve_placeholders("${A}/x", {"A": "/root"}), "/root/x")
        with self.assertRaises(ValueError):
            _resolve_placeholders("${MISSING}/x", {"A": "/root"})
        with self.assertRaises(ValueError):
            _resolve_placeholders("${pools_root}/x", {"POOLS_ROOT": "/root"})
        with self.assertRaises(ValueError):
            _resolve_placeholders("${}/x", {"POOLS_ROOT": "/root"})

    def test_all_committed_experiment_specs_resolve_validate_and_dry_run_is_isolated(self) -> None:
        exp_root = REPO_ROOT / "experiments"
        specs = sorted(exp_root.glob("*/experiment.yaml"))
        self.assertGreaterEqual(len(specs), 3)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mock_layout(root)
            for sp in specs:
                spec = load_experiment_spec(sp)
                exp_id = spec["experiment_id"]
                formal_run = root / "runs" / exp_id
                formal_run.mkdir(parents=True, exist_ok=True)
                formal_rec = formal_run / "experiment_record.json"
                formal_rec.write_text(json.dumps({"status": "COMPLETED", "sentinel": 123}), encoding="utf-8")

                rec = run_experiment(
                    sp,
                    pools_root=root / "pools",
                    datasets_root=root / "datasets",
                    runs_root=root / "runs",
                    assets_root=root / "assets",
                    engine_path=None,
                    python_bin=sys.executable,
                    accelerate_bin=None,
                    use_canhazgpu=False,
                    stages=["validate", "build", "train", "checkup", "archive"],
                    allow_dirty=True,
                    reuse_dataset=False,
                    momoku_samples=10,
                    dry_run=True,
                )
                self.assertEqual(rec["status"], "DRY_RUN_OK")
                # P2-02: formal COMPLETED record must remain untouched!
                self.assertEqual(json.loads(formal_rec.read_text(encoding="utf-8"))["status"], "COMPLETED")
                self.assertFalse((formal_run / "resolved_configs").exists())
                resolved_ds = formal_run / "dry_run" / "resolved_configs" / "dataset.yaml"
                self.assertTrue(resolved_ds.is_file())
                cfg = load_build_config(resolved_ds)
                validate_build_config(cfg)
                self.assertEqual(cfg.mcts_parity_policy, "drop_invalid")
                self.assertFalse(cfg.allow_deprecated_pools)
                self.assertFalse(cfg.allow_quarantined_pools)
                self.assertEqual(cfg.min_ab_record_version, 2)

    def test_runner_reuse_only_export_checkup_archive_and_resume_contracts(self) -> None:
        """Non-dry-run mocked integration test covering P1-01, P1-02, P1-03, P1-04, P1-05, P2-04."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._make_mock_layout(root)

            # 1) Build a genuine tiny audited dataset so manifest/audit/shard SHA-256s are real
            mcts_dir = root / "pools" / "mcts_tiny"
            tea_dir = root / "pools" / "tea_tiny"
            mcts_dir.mkdir()
            tea_dir.mkdir()
            boards = [([112, 113 + i], [97, 98 + i]) for i in range(8)]
            wlds = [(0.45, 0.35, 0.20)] * 8
            _write_mcts_shard(mcts_dir / "m0.npz", boards, wlds, [10] * 8)
            tea_pols = []
            for _ in boards:
                p = np.zeros(HW, dtype=np.float32)
                p[10] = 0.7
                p[11] = 0.3
                tea_pols.append(p)
            _write_teacher_shard(tea_dir / "t0.npz", boards, wlds, tea_pols)

            ds_dir = root / "datasets" / "ds_tiny_reuse"
            ds_yaml_dict = {
                "output_dir": "${DATASETS_ROOT}/ds_tiny_reuse",
                "shard_prefix": "tiny",
                "shard_size": 100,
                "num_buckets": 2,
                "total_rows": 8,
                "mcts_rows": 8,
                "ab_rows": 0,
                "ply_lt55_frac": 1.0,
                "ply_ge55_frac": 0.0,
                "mcts_parity_policy": "drop_invalid",
                "ab_bestmove_policy_weight": 0.10,
                "auto_profile": True,
                "overwrite": True,
                "workers": 1,
                "teacher_sources": [{"name": "t0", "src_dir": "${POOLS_ROOT}/tea_tiny", "mode": "evalraw_npz"}],
                "raw_mcts_sources": [{"name": "m0", "src_dir": "${POOLS_ROOT}/mcts_tiny"}],
                "raw_ab_sources": [],
            }
            spec_dir = root / "exp_spec"
            spec_dir.mkdir()
            (spec_dir / "dataset.yaml").write_text(yaml.safe_dump(ds_yaml_dict, sort_keys=False), encoding="utf-8")

            s1_yaml = {
                "rundir": "${RUN_DIR}/mix9s",
                "model_type": "mix9s",
                "model_args": {"dim_middle": 128, "dim_feature": 64, "dim_policy": 32, "dim_value": 64, "dim_dwconv": 32, "input_type": "basicns"},
                "data_pipelines": {},
                "dataset_type": "gpu_katago_tensor",
                "train_datas": ["${DATASETS_ROOT}/ds_tiny_reuse"],
                "dataset_args": {"rules": ["freestyle"], "rule": "freestyle", "boardsizes": 15, "apply_symmetry": True, "value_td_level": 4},
                "val_datas": ["${POOLS_ROOT}/vdata/vdata_mcts"],
                "val_dataset_type": "batched_katago_numpy",
                "val_dataset_args": {"rules": ["freestyle"], "rule": "freestyle", "boardsizes": 15, "apply_symmetry": False, "value_td_level": 4},
                "cuda_prefetch_batches": 0,
                "num_worker": 0,
                "loss_type": "KL+KL",
                "loss_args": {"policy_reg_lambda": 0.001, "value_policy_ratio": 2, "value_direction_lambda": 0.10},
                "batch_size": 2048,
                "iterations": 1000,
                "val_interval": 1000,
                "save_interval": 1000,
                "ema_decay": 0.9999,
                "random_seed": 42,
            }
            s2_yaml = dict(s1_yaml)
            s2_yaml.update({
                "rundir": "${RUN_DIR}/mix9svq",
                "model_type": "mix9svq",
                "model_args": {
                    "dim_middle": 128, "dim_feature": 64, "dim_policy": 32, "dim_value": 64, "dim_dwconv": 32,
                    "input_type": "basicns", "codebook_size": 65536, "num_codebooks": 1,
                    "kmeans_init": True, "ema_update": True, "rotation_trick": False, "accelerated_search": True,
                },
                "batch_size": 8192,
                "iterations": 500,
                "val_interval": 500,
                "save_interval": 500,
            })
            (spec_dir / "stage1.yaml").write_text(yaml.safe_dump(s1_yaml, sort_keys=False), encoding="utf-8")
            (spec_dir / "stage2.yaml").write_text(yaml.safe_dump(s2_yaml, sort_keys=False), encoding="utf-8")
            spec_path = spec_dir / "experiment.yaml"
            spec_path.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "experiment_id": "exp_mock_reuse",
                        "hypothesis": "Mock runner integration verification",
                        "dataset_mode": "reuse_only",
                        "dataset_config": "dataset.yaml",
                        "stage1_config": "stage1.yaml",
                        "stage2_config": "stage2.yaml",
                        "pool_validations": [],
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            fake_engine = root / "momoku_engine"
            fake_engine.write_bytes(b"mock-engine")

            # P1-04: dataset_mode=reuse_only MUST fail closed when dataset does not exist (never rebuild!)
            with self.assertRaises(RuntimeError) as ctx_missing:
                run_experiment(
                    spec_path,
                    pools_root=root / "pools",
                    datasets_root=root / "datasets",
                    runs_root=root / "runs",
                    assets_root=root / "assets",
                    engine_path=fake_engine,
                    python_bin=sys.executable,
                    accelerate_bin="accelerate",
                    use_canhazgpu=False,
                    stages=["build"],
                    allow_dirty=True,
                    reuse_dataset=False,
                    momoku_samples=10,
                    dry_run=False,
                )
            self.assertIn("does not exist", str(ctx_missing.exception))

            # Build the real dataset now
            resolved_build_cfg = dict(ds_yaml_dict)
            resolved_build_cfg["output_dir"] = str(ds_dir)
            resolved_build_cfg["teacher_sources"] = [{"name": "t0", "src_dir": str(tea_dir), "mode": "evalraw_npz"}]
            resolved_build_cfg["raw_mcts_sources"] = [{"name": "m0", "src_dir": str(mcts_dir)}]
            real_cfg_p = root / "real_build.yaml"
            real_cfg_p.write_text(yaml.safe_dump(resolved_build_cfg), encoding="utf-8")
            run_build(load_build_config(real_cfg_p))

            # P1-03 & R2-02: Corrupt manifest recipe fields (ab_bestmove_policy_weight, ab_cp_temp,
            # ab_bd_policy, exclude_json_books, exclude_jsonl_bench) -> ALL MUST fail closed!
            mf_p = ds_dir / "manifest.json"
            orig_mf = json.loads(mf_p.read_text(encoding="utf-8"))
            for field_name, bad_val in (
                ("ab_bestmove_policy_weight", 0.0),
                ("ab_cp_temp", 160.0),
                ("ab_bd_policy", "include_fallback_e"),
                ("exclude_json_books", ["extra_book.json"]),
                ("exclude_jsonl_bench", ["extra_bench.jsonl"]),
            ):
                bad_mf = json.loads(json.dumps(orig_mf))
                bad_mf["config"][field_name] = bad_val
                mf_p.write_text(json.dumps(bad_mf), encoding="utf-8")
                with self.assertRaises(RuntimeError, msg=f"Expected recipe mismatch on {field_name}") as ctx_recipe:
                    run_experiment(
                        spec_path,
                        pools_root=root / "pools",
                        datasets_root=root / "datasets",
                        runs_root=root / "runs",
                        assets_root=root / "assets",
                        engine_path=fake_engine,
                        python_bin=sys.executable,
                        accelerate_bin="accelerate",
                        use_canhazgpu=False,
                        stages=["build"],
                        allow_dirty=True,
                        reuse_dataset=False,
                        momoku_samples=10,
                        dry_run=False,
                    )
                self.assertIn("recipe mismatch", str(ctx_recipe.exception))
            mf_p.write_text(json.dumps(orig_mf), encoding="utf-8")

            # P1-01 + P1-02 + P1-03 + P2-04: Full mocked build(reuse)->train->checkup->archive
            captured_cmds: list[list[str]] = []

            def _fake_run_cmd(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, log_path: Path | None = None) -> None:
                captured_cmds.append(list(cmd))
                if "train.py" in cmd:
                    cfg_p = Path(cmd[cmd.index("-c") + 1])
                    c = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
                    rdir = Path(c["rundir"])
                    (rdir / "ckpts").mkdir(parents=True, exist_ok=True)
                    (rdir / "run_config.yaml").write_text(yaml.safe_dump(c), encoding="utf-8")
                    mt = c["model_type"]
                    it = int(c["iterations"])
                    ema = c["ema_decay"]
                    (rdir / "ckpts" / f"ckpt_ema{ema}_{mt}_128_64_32_64_32_{it:07d}.pt").write_bytes(b"ckpt-bytes-" + mt.encode())
                    (rdir / "ckpts" / f"state_{it:07d}.pt").write_bytes(b"state-bytes")
                elif "export.py" in cmd:
                    out_p = Path(cmd[cmd.index("-o") + 1])
                    out_p.parent.mkdir(parents=True, exist_ok=True)
                    out_p.write_bytes(b"exported-lz4-weight")
                elif any(str(tok).endswith("model_checkup.py") for tok in cmd):
                    out_dir = Path(cmd[cmd.index("--output") + 1])
                    out_dir.mkdir(parents=True, exist_ok=True)
                    # Real model_checkup.py writes a JSON LIST in comparison.json + model_checkup_report.html!
                    (out_dir / "comparison.json").write_text(
                        json.dumps([{"label": "OFFICIAL", "global": {}}, {"label": "exp_mock_reuse", "global": {}}]),
                        encoding="utf-8",
                    )
                    (out_dir / "model_checkup_report.html").write_text("<html>report</html>", encoding="utf-8")

            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd):
                rec = run_experiment(
                    spec_path,
                    pools_root=root / "pools",
                    datasets_root=root / "datasets",
                    runs_root=root / "runs",
                    assets_root=root / "assets",
                    engine_path=fake_engine,
                    python_bin=sys.executable,
                    accelerate_bin="accelerate",
                    use_canhazgpu=False,
                    stages=["build", "train", "checkup", "archive"],
                    allow_dirty=True,
                    reuse_dataset=False,
                    momoku_samples=10,
                    dry_run=False,
                )

            self.assertEqual(rec["status"], "COMPLETED")
            self.assertEqual(rec["stages"]["build"]["status"], "REUSED_VERIFIED")
            self.assertEqual(rec["stages"]["train"]["status"], "DONE")
            self.assertEqual(rec["stages"]["checkup"]["status"], "PASS")
            self.assertIsInstance(rec["stages"]["checkup"]["models"], list)
            self.assertEqual(len(rec["stages"]["checkup"]["models"]), 2)
            self.assertTrue(rec["stages"]["checkup"]["report_html"].endswith("model_checkup_report.html"))

            # Verify P2-04 (both stages reduce-overhead) and P1-01 (export.py --export_type & --export_args)
            train_cmds = [c for c in captured_cmds if "train.py" in c]
            self.assertEqual(len(train_cmds), 2)
            for tc in train_cmds:
                self.assertEqual(tc[tc.index("--dynamo_mode") + 1], "reduce-overhead")
            export_cmds = [c for c in captured_cmds if "export.py" in c]
            self.assertEqual(len(export_cmds), 1)
            ec = export_cmds[0]
            self.assertIn("--export_type", ec)
            self.assertEqual(ec[ec.index("--export_type") + 1], "bin-lz4")
            self.assertIn("--export_args", ec)
            self.assertEqual(ec[ec.index("--export_args") + 1], "{rules: [freestyle], boardsizes: [15]}")

            # P1-05: Re-running train on existing checkpoints without --resume MUST fail closed!
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd):
                with self.assertRaises(RuntimeError) as ctx_res:
                    run_experiment(
                        spec_path,
                        pools_root=root / "pools",
                        datasets_root=root / "datasets",
                        runs_root=root / "runs",
                        assets_root=root / "assets",
                        engine_path=fake_engine,
                        python_bin=sys.executable,
                        accelerate_bin="accelerate",
                        use_canhazgpu=False,
                        stages=["train"],
                        allow_dirty=True,
                        reuse_dataset=False,
                        momoku_samples=10,
                        dry_run=False,
                        resume=False,
                    )
            self.assertIn("silently auto-resume", str(ctx_res.exception))

            # P1-05: Explicit --resume with matching stamp SUCCEEDS
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd):
                rec_res = run_experiment(
                    spec_path,
                    pools_root=root / "pools",
                    datasets_root=root / "datasets",
                    runs_root=root / "runs",
                    assets_root=root / "assets",
                    engine_path=fake_engine,
                    python_bin=sys.executable,
                    accelerate_bin="accelerate",
                    use_canhazgpu=False,
                    stages=["train"],
                    allow_dirty=True,
                    reuse_dataset=False,
                    momoku_samples=10,
                    dry_run=False,
                    resume=True,
                )
            self.assertTrue(rec_res["stages"]["train"]["resumed"])

            # R2-01: dataset_mode=build with FULL default stages + --resume MUST reuse existing dataset
            # (NEVER invoke build_dataset.py or overwrite build_id) and succeed cleanly!
            build_mode_spec = spec_dir / "experiment_build_mode.yaml"
            build_mode_spec.write_text(
                yaml.safe_dump(
                    {
                        "schema_version": 1,
                        "experiment_id": "exp_mock_reuse",
                        "hypothesis": "R2-01 resume with dataset_mode=build and full stages",
                        "dataset_mode": "build",
                        "dataset_config": "dataset.yaml",
                        "stage1_config": "stage1.yaml",
                        "stage2_config": "stage2.yaml",
                        "pool_validations": [],
                    },
                    sort_keys=False,
                ),
                encoding="utf-8",
            )
            resume_cmds: list[list[str]] = []

            def _fake_run_cmd_track(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, log_path: Path | None = None) -> None:
                resume_cmds.append(list(cmd))
                _fake_run_cmd(cmd, cwd=cwd, env=env, log_path=log_path)

            # Without --resume, full stages on existing checkpoints MUST fail BEFORE build_dataset.py runs!
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd_track):
                with self.assertRaises(RuntimeError) as ctx_pre:
                    run_experiment(
                        build_mode_spec,
                        pools_root=root / "pools",
                        datasets_root=root / "datasets",
                        runs_root=root / "runs",
                        assets_root=root / "assets",
                        engine_path=fake_engine,
                        python_bin=sys.executable,
                        accelerate_bin="accelerate",
                        use_canhazgpu=False,
                        stages=["validate", "build", "train", "checkup", "archive"],
                        allow_dirty=True,
                        reuse_dataset=False,
                        momoku_samples=10,
                        dry_run=False,
                        resume=False,
                    )
            self.assertIn("silently auto-resume", str(ctx_pre.exception))
            self.assertEqual(resume_cmds, [])  # Failed pre-flight before running any command!

            # With --resume, full stages on dataset_mode=build MUST reuse existing dataset & complete!
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd_track):
                rec_full_res = run_experiment(
                    build_mode_spec,
                    pools_root=root / "pools",
                    datasets_root=root / "datasets",
                    runs_root=root / "runs",
                    assets_root=root / "assets",
                    engine_path=fake_engine,
                    python_bin=sys.executable,
                    accelerate_bin="accelerate",
                    use_canhazgpu=False,
                    stages=["validate", "build", "train", "checkup", "archive"],
                    allow_dirty=True,
                    reuse_dataset=False,
                    momoku_samples=10,
                    dry_run=False,
                    resume=True,
                )
            self.assertEqual(rec_full_res["status"], "COMPLETED")
            self.assertEqual(rec_full_res["stages"]["build"]["status"], "REUSED_VERIFIED")
            self.assertTrue(rec_full_res["stages"]["train"]["resumed"])
            self.assertFalse(any("build_dataset.py" in str(tok) for c in resume_cmds for tok in c))

            # R2-03: Standalone --stages train and --stages checkup MUST succeed even when raw POOLS_ROOT is absent!
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd):
                rec_no_pools = run_experiment(
                    build_mode_spec,
                    pools_root=root / "nonexistent_pools_dir",
                    datasets_root=root / "datasets",
                    runs_root=root / "runs",
                    assets_root=root / "assets",
                    engine_path=fake_engine,
                    python_bin=sys.executable,
                    accelerate_bin="accelerate",
                    use_canhazgpu=False,
                    stages=["train", "checkup", "archive"],
                    allow_dirty=True,
                    reuse_dataset=False,
                    momoku_samples=10,
                    dry_run=False,
                    resume=True,
                )
            self.assertEqual(rec_no_pools["status"], "COMPLETED")

            # P1-05: Explicit --resume MUST fail closed if Stage 1 ckpt provenance changes!
            s2_stamp_p = root / "runs" / "exp_mock_reuse" / "mix9svq" / "resume_stamp.json"
            s2_stamp = json.loads(s2_stamp_p.read_text(encoding="utf-8"))
            s2_stamp["stage1_ckpt_sha256"] = "0" * 64
            s2_stamp_p.write_text(json.dumps(s2_stamp), encoding="utf-8")
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd):
                with self.assertRaises(RuntimeError) as ctx_s1sha:
                    run_experiment(
                        spec_path,
                        pools_root=root / "pools",
                        datasets_root=root / "datasets",
                        runs_root=root / "runs",
                        assets_root=root / "assets",
                        engine_path=fake_engine,
                        python_bin=sys.executable,
                        accelerate_bin="accelerate",
                        use_canhazgpu=False,
                        stages=["train"],
                        allow_dirty=True,
                        reuse_dataset=False,
                        momoku_samples=10,
                        dry_run=False,
                        resume=True,
                    )
            self.assertIn("stage1_ckpt_sha256", str(ctx_s1sha.exception))

            # P1-03: Standalone --stages train MUST reject missing/tampered .npz shard!
            (ds_dir / "tiny_0000.npz").unlink()
            with mock.patch("scripts.run_experiment._run_cmd", side_effect=_fake_run_cmd):
                with self.assertRaises(RuntimeError) as ctx_shard:
                    run_experiment(
                        spec_path,
                        pools_root=root / "pools",
                        datasets_root=root / "datasets",
                        runs_root=root / "runs",
                        assets_root=root / "assets",
                        engine_path=fake_engine,
                        python_bin=sys.executable,
                        accelerate_bin="accelerate",
                        use_canhazgpu=False,
                        stages=["train"],
                        allow_dirty=True,
                        reuse_dataset=False,
                        momoku_samples=10,
                        dry_run=False,
                        resume=True,
                    )
            self.assertIn("Dataset audit verification failed", str(ctx_shard.exception))


class TestDrawRateTrackingAndGates(unittest.TestCase):
    def test_validate_pool_mcts_splits_legal_vs_handicap_draw_and_enforces_caps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcts_dir = root / "mcts_mixed"
            mcts_dir.mkdir()
            # 20 legal ply=4 rows (td4 D=0.70, td0 D=0.80 -> soft_draw=1.0)
            # + 10 illegal 2-stone handicap ply=4 rows (own-opp=+2, td4 D=0.02, |v|=0.96)
            # + 10 legal ply=18 rows (td4 D=0.30, |v|=0.50 -> soft_draw=0.0)
            n = 40
            bn = np.zeros((n, 22, PACKED_BYTES), dtype=np.uint8)
            gt = np.zeros((n, 39), dtype=np.float32)
            pt = np.zeros((n, 2, HW + 1), dtype=np.float32)
            for i in range(20):
                bn[i, :3, :] = _pack_board([112, 113], [97, 98])
                gt[i, 0:3] = (0.10, 0.10, 0.80)
                gt[i, 16:19] = (0.15, 0.15, 0.70)
                gt[i, 25:27] = 1.0
                pt[i, 0, 114] = 1.0
            for i in range(20, 30):
                # 2-stone handicap: own=3, opp=1 -> diff=+2 (illegal parity)
                bn[i, :3, :] = _pack_board([112, 113, 127], [97])
                gt[i, 0:3] = (0.98, 0.00, 0.02)
                gt[i, 16:19] = (0.98, 0.00, 0.02)
                gt[i, 25:27] = 1.0
                pt[i, 0, 114] = 1.0
            # ply=18 non-five legal boards: 9 own + 9 opp spread without 5-in-a-row
            own18 = [0, 2, 4, 6, 8, 30, 32, 34, 36]
            opp18 = [1, 3, 5, 7, 9, 31, 33, 35, 37]
            for i in range(30, 40):
                bn[i, :3, :] = _pack_board(own18, opp18)
                gt[i, 0:3] = (0.60, 0.10, 0.30)
                gt[i, 16:19] = (0.60, 0.10, 0.30)
                gt[i, 25:27] = 1.0
                pt[i, 0, 114] = 1.0
            np.savez(mcts_dir / "s0.npz", binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt)

            res = validate_pool(
                mcts_dir,
                kind="mcts",
                max_invalid_parity_frac=0.30,
                max_early_near_mate_frac=0.50,
            )
            self.assertTrue(res["pass"], res["violations"])
            st = res["stats"]
            self.assertEqual(st["wld_source"], "td4")
            self.assertEqual(st["legal_rows"], 30)
            self.assertAlmostEqual(st["legal_frac"], 0.75, places=4)
            # Legal td4 mean_d = (20*0.70 + 10*0.30) / 30 = 17/30 = 0.56667
            self.assertAlmostEqual(st["legal_mean_d"], 17.0 / 30.0, places=4)
            # Legal td0 mean_d = (20*0.80 + 10*0.30) / 30 = 19/30 = 0.63333
            self.assertAlmostEqual(st["legal_td0_mean_d"], 19.0 / 30.0, places=4)
            # Legal soft_draw_frac = 20 / 30
            self.assertAlmostEqual(st["legal_soft_draw_frac"], 20.0 / 30.0, places=4)
            # Dropped handicap mean_d = 0.02
            self.assertEqual(st["dropped_parity_val_rows"], 10)
            self.assertAlmostEqual(st["dropped_parity_mean_d"], 0.02, places=4)
            # Ply band breakdown
            self.assertEqual(st["legal_ply_bands"]["0-15"]["rows"], 20)
            self.assertAlmostEqual(st["legal_ply_bands"]["0-15"]["mean_d"], 0.70, places=4)
            self.assertEqual(st["legal_ply_bands"]["16-35"]["rows"], 10)
            self.assertAlmostEqual(st["legal_ply_bands"]["16-35"]["mean_d"], 0.30, places=4)

            # Fail-closed draw caps
            res_cap_d = validate_pool(
                mcts_dir,
                kind="mcts",
                max_invalid_parity_frac=0.30,
                max_early_near_mate_frac=0.50,
                max_legal_mean_d=0.50,
            )
            self.assertFalse(res_cap_d["pass"])
            self.assertTrue(any("max_legal_mean_d" in v for v in res_cap_d["violations"]))

            res_cap_sd = validate_pool(
                mcts_dir,
                kind="mcts",
                max_invalid_parity_frac=0.30,
                max_early_near_mate_frac=0.50,
                max_legal_soft_draw_frac=0.50,
            )
            self.assertFalse(res_cap_sd["pass"])
            self.assertTrue(any("max_legal_soft_draw_frac" in v for v in res_cap_sd["violations"]))

            with self.assertRaises(ValueError):
                validate_pool(mcts_dir, kind="mcts", max_legal_mean_d=1.2)

            # R1-04: unrounded exact comparison must reject 0.480004 > 0.48
            edge_dir = root / "mcts_edge"
            edge_dir.mkdir()
            _write_mcts_shard(
                edge_dir / "s0.npz",
                [([112, 113], [97, 98])],
                [(0.259998, 0.259998, 0.480004)],
                [114],
            )
            res_edge = validate_pool(edge_dir, kind="mcts", max_legal_mean_d=0.48)
            self.assertFalse(res_edge["pass"])
            self.assertTrue(any("max_legal_mean_d" in v for v in res_edge["violations"]))

            # R1-03: 0 legal rows under relaxed parity must still fail closed when draw cap is set
            all_bad_dir = root / "mcts_all_bad"
            all_bad_dir.mkdir()
            _write_mcts_shard(
                all_bad_dir / "s0.npz",
                [([112, 113, 127], [97])],
                [(0.98, 0.0, 0.02)],
                [114],
            )
            res_none = validate_pool(
                all_bad_dir,
                kind="mcts",
                max_invalid_parity_frac=1.0,
                max_early_near_mate_frac=1.0,
                max_legal_mean_d=0.50,
            )
            self.assertFalse(res_none["pass"])
            self.assertTrue(any("unavailable" in v for v in res_none["violations"]))

            # R1-01: mixing TD4 and TD0-only shards marks wld_source='mixed' and fails closed under draw cap
            mix_dir = root / "mcts_mixed_src"
            mix_dir.mkdir()
            _write_mcts_shard(mix_dir / "s0_td4.npz", [([112, 113], [97, 98])], [(0.1, 0.1, 0.8)], [114])
            bn_td0 = np.zeros((1, 22, PACKED_BYTES), dtype=np.uint8)
            bn_td0[0, :3, :] = _pack_board([112, 114], [97, 98])
            gt_td0 = np.zeros((1, 3), dtype=np.float32)
            gt_td0[0] = (0.45, 0.45, 0.10)
            pt_td0 = np.zeros((1, 2, HW + 1), dtype=np.float32)
            pt_td0[0, 0, 115] = 1.0
            np.savez(mix_dir / "s1_td0.npz", binaryInputNCHWPacked=bn_td0, globalTargetsNC=gt_td0, policyTargetsNCMove=pt_td0)
            res_mix = validate_pool(mix_dir, kind="mcts", max_legal_mean_d=0.50)
            self.assertEqual(res_mix["stats"]["wld_source"], "mixed")
            self.assertFalse(res_mix["pass"])
            self.assertTrue(any("wld_source='mixed'" in v for v in res_mix["violations"]))

    def test_validate_pool_ab_tracks_draw_rates_and_enforces_cap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab_pool"
            ab_dir.mkdir()
            g_five = {
                "v": 2,
                "mv": ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"],
                "op": 3,
                "sc": [20, 40, 60, 120, 200, 20000],
                "dp": [12] * 6,
                "bd": [""] * 6,
                "pt": [0] * 6,
                "w": "B",
                "end": "five",
            }
            g_draw = {
                "v": 2,
                "mv": ["0,0", "0,1", "2,0", "2,1", "4,0", "4,1", "6,0", "6,1", "8,0", "8,1", "10,0", "10,1"],
                "op": 3,
                "sc": [0] * 9,
                "dp": [12] * 9,
                "bd": [""] * 9,
                "pt": [0] * 9,
                "w": "D",
                "end": "draw_score",
            }
            with gzip.open(ab_dir / "s0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(g_five) + "\n")
                fh.write(json.dumps(g_draw) + "\n")

            res = validate_pool(ab_dir, kind="ab")
            self.assertTrue(res["pass"], res["violations"])
            st = res["stats"]
            self.assertEqual(st["valid_games"], 2)
            self.assertEqual(st["end_reason_hist"]["five"], 1)
            self.assertEqual(st["end_reason_hist"]["draw_score"], 1)
            self.assertAlmostEqual(st["game_draw_frac"], 0.50, places=4)
            # 9 draw rows out of 15 total rows = 0.60
            self.assertAlmostEqual(st["row_draw_game_frac"], 0.60, places=4)
            self.assertEqual(st["legal_ply_bands"]["0-15"]["rows"], 15)

            res_fail = validate_pool(ab_dir, kind="ab", max_legal_mean_d=0.40)
            self.assertFalse(res_fail["pass"])
            self.assertTrue(any("row_draw_game_frac" in v for v in res_fail["violations"]))

    def test_build_dataset_emits_per_half_raw_teacher_blended_wld(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcts_dir = root / "mcts"
            ab_dir = root / "ab"
            tea_dir = root / "tea"
            out_dir = root / "out_ds"
            for d in (mcts_dir, ab_dir, tea_dir):
                d.mkdir()

            # Build 4 legal MCTS boards (raw WLD = [0.2, 0.2, 0.6], teacher WLD = [0.4, 0.4, 0.2])
            # With kd_alpha=0.75: blended = 0.75*[0.4,0.4,0.2] + 0.25*[0.2,0.2,0.6] = [0.35, 0.35, 0.30]
            mcts_boards = [
                ([112, 113], [97, 98]),
                ([112, 114], [97, 98]),
                ([112, 115], [97, 98]),
                ([112, 116], [97, 98]),
            ]
            _write_mcts_shard(
                mcts_dir / "m0.npz",
                mcts_boards,
                [(0.2, 0.2, 0.6)] * 4,
                [120, 121, 122, 123],
            )
            # 1 genuinely non-five legal AB draw game (op=3, 4 searched plies -> 4 boards;
            # spread across even columns so zero 5-in-a-row and zero D4 collision with center MCTS boards).
            ab_game = {
                "v": 2,
                "mv": ["0,0", "0,2", "2,0", "2,2", "4,0", "4,2", "6,0"],
                "op": 3,
                "sc": [0, 0, 0, 0],
                "dp": [12] * 4,
                "bd": [""] * 4,
                "pt": [0] * 4,
                "w": "D",
                "end": "draw_score",
            }
            with gzip.open(ab_dir / "a0.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(ab_game) + "\n")

            # Collect AB boards for teacher shard (stm-oriented own/opp)
            ab_boards: list[tuple[list[int], list[int]]] = []
            b_cells: list[int] = []
            w_cells: list[int] = []
            for p_idx, sq in enumerate(ab_game["mv"]):
                x, y = (int(t) for t in sq.split(","))
                if p_idx >= ab_game["op"]:
                    if (p_idx & 1) == 0:
                        ab_boards.append((list(b_cells), list(w_cells)))
                    else:
                        ab_boards.append((list(w_cells), list(b_cells)))
                (b_cells if (p_idx & 1) == 0 else w_cells).append(y * BOARD_SIZE + x)

            all_boards = mcts_boards + ab_boards
            tea_wlds = [(0.4, 0.4, 0.2)] * len(mcts_boards) + [(0.5, 0.4, 0.1)] * len(ab_boards)
            tea_pols = []
            for own_c, opp_c in all_boards:
                p = np.zeros(HW, dtype=np.float32)
                occ = set(own_c) | set(opp_c)
                for c in range(HW):
                    if c not in occ:
                        p[c] = 1.0
                        break
                tea_pols.append(p)
            _write_teacher_shard(tea_dir / "t0.npz", all_boards, tea_wlds, tea_pols)

            cfg_p = root / "build.yaml"
            cfg_p.write_text(
                yaml.safe_dump(
                    {
                        "output_dir": str(out_dir),
                        "shard_prefix": "halfwld",
                        "shard_size": 100,
                        "num_buckets": 2,
                        "seed": 42,
                        "total_rows": 8,
                        "mcts_rows": 4,
                        "ab_rows": 4,
                        "ply_lt55_frac": 1.0,
                        "ply_ge55_frac": 0.0,
                        "kd_alpha": 0.75,
                        "ab_bd_policy": "strict_empty",
                        "ab_draw_cap_policy": "drop_all",
                        "mcts_parity_policy": "drop_invalid",
                        "min_ab_record_version": 2,
                        "auto_profile": False,
                        "workers": 1,
                        "overwrite": True,
                        "teacher_sources": [{"name": "t0", "src_dir": str(tea_dir), "mode": "evalraw_npz"}],
                        "raw_mcts_sources": [{"name": "m0", "src_dir": str(mcts_dir)}],
                        "raw_ab_sources": [{"name": "a0", "src_dir": str(ab_dir), "default_version": 2}],
                    }
                ),
                encoding="utf-8",
            )
            cfg = load_build_config(cfg_p)
            manifest = run_build(cfg)
            m_st = manifest["mcts"]
            a_st = manifest["ab"]
            self.assertEqual(m_st["raw_mean_wld"], [0.2, 0.2, 0.6])
            self.assertEqual(m_st["teacher_mean_wld"], [0.4, 0.4, 0.2])
            self.assertEqual(m_st["blended_mean_wld"], [0.35, 0.35, 0.3])
            self.assertAlmostEqual(m_st["blended_soft_draw_frac"], 0.0, places=5)
            # For AB draw game with sc=0 on all 4 searched plies (step=[0,1,2,3], t=step/3, lam=0.75*(1-t)):
            # at sc=0, WinrateModel(0, T=200) -> [0.5, 0.5, 0.0]; outcome w='D' -> [0.0, 0.0, 1.0].
            # Mean lambda = mean([0.75, 0.50, 0.25, 0.0]) = 0.375 ->
            # raw AB mean WLD = [0.5*0.375, 0.5*0.375, 1.0 - 0.375] = [0.1875, 0.1875, 0.625]
            # blended = 0.75*[0.5, 0.4, 0.1] + 0.25*[0.1875, 0.1875, 0.625] = [0.421875, 0.346875, 0.23125]
            self.assertEqual(a_st["teacher_mean_wld"], [0.5, 0.4, 0.1])
            self.assertAlmostEqual(a_st["raw_mean_wld"][0], 0.1875, places=4)
            self.assertAlmostEqual(a_st["raw_mean_wld"][1], 0.1875, places=4)
            self.assertAlmostEqual(a_st["raw_mean_wld"][2], 0.625, places=4)
            self.assertAlmostEqual(a_st["blended_mean_wld"][0], 0.42188, places=4)
            self.assertAlmostEqual(a_st["blended_mean_wld"][1], 0.34688, places=4)
            self.assertAlmostEqual(a_st["blended_mean_wld"][2], 0.23125, places=4)
            # Global mean_d must equal exact 50/50 average of MCTS blended D and AB blended D
            expected_global_d = 0.5 * (m_st["blended_mean_wld"][2] + a_st["blended_mean_wld"][2])
            self.assertAlmostEqual(manifest["mean_wld"][2], expected_global_d, places=4)

    def test_gold_contract_enforces_midgame_16_35_draw_and_global_warn(self) -> None:
        from datagen.dataset_profile import check_profile_contract, load_yaml_strict

        gold_path = REPO_ROOT / "datagen" / "contracts" / "mix9_freestyle_gold.yaml"
        contract = load_yaml_strict(gold_path.read_text(encoding="utf-8"))
        metrics = [(r["metric"], r.get("severity", "error")) for r in contract["rules"]]
        for expected in (
            ("global.mean_d", "error"),
            ("global.mean_d", "warn"),
            ("ply_bands.16-25.mean_d", "error"),
            ("ply_bands.16-25.mean_abs_v", "error"),
            ("ply_bands.16-25.soft_draw_frac", "error"),
            ("ply_bands.26-35.mean_d", "error"),
            ("ply_bands.26-35.mean_abs_v", "error"),
            ("ply_bands.26-35.soft_draw_frac", "error"),
        ):
            self.assertIn(expected, metrics)

        # Synthetic profile passing hard error bounds (global.mean_d=0.3414) but failing 16-25 draw flood
        prof = {
            "is_partial": False,
            "integrity": {
                "bad_wld_rows": 0,
                "zero_pol_rows": 0,
                "missing_pol_rows": 0,
                "top1_on_occ_rows": 0,
                "invalid_stone_parity_rows": 0,
                "odd_own_gt_opp_frac": 0.0,
            },
            "global": {
                "top1_dist_le2_frac": 0.99,
                "mean_d": 0.3414,
                "mean_abs_v": 0.535,
                "soft_draw_frac": 0.205,
                "near_mate_frac": 0.218,
                "only_move_frac": 0.28,
            },
            "ply_summary": {"ply_ge55_frac": 0.11, "ply_ge80_frac": 0.018, "ply_ge95_frac": 0.001},
            "ply_bands": {
                "16-25": {"mean_d": 0.38, "mean_abs_v": 0.55, "soft_draw_frac": 0.20},
                "26-35": {"mean_d": 0.33, "mean_abs_v": 0.57, "soft_draw_frac": 0.22},
                "36-45": {"mean_d": 0.37, "mean_abs_v": 0.55, "soft_draw_frac": 0.27},
                "46-54": {"mean_d": 0.41, "mean_abs_v": 0.54, "soft_draw_frac": 0.31},
                "55-69": {"mean_d": 0.46, "mean_abs_v": 0.50},
                "70-79": {"mean_d": 0.47, "mean_abs_v": 0.51},
            },
            "geometry": {"ply_le15_edge_frac": 0.18},
            "diversity": {"natural_dup_factor": 1.18},
        }
        chk = check_profile_contract(prof, contract)
        self.assertFalse(chk["pass"])
        failed_errors = [r["metric"] for r in chk["results"] if r["status"] == "FAIL" and r["severity"] == "error"]
        failed_warns = [r["metric"] for r in chk["results"] if r["status"] == "WARN" and r["severity"] == "warn"]
        self.assertEqual(failed_errors, ["ply_bands.16-25.mean_d"])
        self.assertIn("global.mean_d", failed_warns)

    def test_mcts_and_ab_td0_weight_exact_blend_and_shaping_parity(self) -> None:
        """PR #42: verify per-row STM orientation (B-win/W-win/draw), invalid TD0 fallback, shaping drop parity, dry-run parity, and lineage."""
        import gzip
        import yaml
        from datagen.build_dataset import (
            BOARD_SIZE,
            HW,
            PACKED_BYTES,
            _build_d4_tables,
            _canonical_keys_58_from_packed,
            load_build_config,
            run_build,
            validate_build_config,
        )
        from datagen.dataset_profile import extract_manifest_provenance
        from datagen.lineage import build_model_lineage
        from datagen.validate_pool import _has_five_single

        _, inv_perms = _build_d4_tables()

        def _row_key(own_c: list[int], opp_c: list[int]) -> bytes:
            bn1 = np.zeros((1, 3, PACKED_BYTES), dtype=np.uint8)
            bn1[0] = _pack_board(own_c, opp_c)
            return _canonical_keys_58_from_packed(bn1, inv_perms)[0].tobytes()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcts_all_dir = root / "mcts_all"
            mcts_nodraw_dir = root / "mcts_nodraw"
            ab_all_dir = root / "ab_all"
            ab_nodraw_dir = root / "ab_nodraw"
            tea_dir = root / "tea"
            for d in (mcts_all_dir, mcts_nodraw_dir, ab_all_dir, ab_nodraw_dir, tea_dir):
                d.mkdir()

            # 6 interleaved MCTS positions: win, draw (dropped under keep=0), loss, draw (dropped), invalid NaN td0, invalid 0-sum td0
            mcts_specs = [
                ([112, 113], [97, 98], (1.0, 0.0, 0.0), (0.2, 0.2, 0.6), False),
                ([112, 114], [97, 98], (0.0, 0.0, 1.0), (0.1, 0.1, 0.8), True),
                ([112, 115], [97, 98], (0.0, 1.0, 0.0), (0.2, 0.2, 0.6), False),
                ([112, 116], [97, 98], (0.0, 0.0, 1.0), (0.1, 0.1, 0.8), True),
                ([112, 117], [97, 98], (float("nan"), 0.0, 0.0), (0.6, 0.2, 0.2), False),
                ([112, 118], [97, 98], (0.0, 0.0, 0.0), (0.2, 0.6, 0.2), False),
            ]

            def _write_mcts_npz(
                dst: Path,
                rows: list[tuple[list[int], list[int], tuple[float, float, float], tuple[float, float, float], bool]],
            ) -> None:
                bn = np.zeros((len(rows), 22, PACKED_BYTES), dtype=np.uint8)
                gt = np.zeros((len(rows), 39), dtype=np.float32)
                pt = np.zeros((len(rows), 2, HW + 1), dtype=np.float32)
                for i, (oc, pc, td0, td4, _) in enumerate(rows):
                    bn[i, :3, :] = _pack_board(oc, pc)
                    gt[i, 0:3] = td0
                    gt[i, 16:19] = td4
                    gt[i, 25:27] = 1.0
                    pt[i, 0, 150 + i] = 1.0
                np.savez(dst, binaryInputNCHWPacked=bn, globalTargetsNC=gt, policyTargetsNCMove=pt)

            _write_mcts_npz(mcts_all_dir / "m0.npz", mcts_specs)
            _write_mcts_npz(mcts_nodraw_dir / "m0.npz", [r for r in mcts_specs if not r[4]])

            # 3 legal AB games:
            # 1) Black wins with genuine 5-in-a-row ONLY on final move (index 8: 6,2 completing (2..6,2))
            ab_bwin = {
                "v": 2,
                "mv": ["2,2", "2,5", "3,2", "3,5", "4,2", "4,5", "5,2", "5,5", "6,2"],
                "op": 5,
                "sc": [0, 0, 0, 0],
                "dp": [12] * 4,
                "bd": [""] * 4,
                "pt": [0] * 4,
                "w": "B",
                "end": "five",
            }
            # 2) White wins with genuine 5-in-a-row ONLY on final move (index 9: 6,10 completing (2..6,10))
            ab_wwin = {
                "v": 2,
                "mv": ["2,8", "2,10", "3,8", "3,10", "4,8", "4,10", "6,8", "5,10", "7,8", "6,10"],
                "op": 6,
                "sc": [0, 0, 0, 0],
                "dp": [12] * 4,
                "bd": [""] * 4,
                "pt": [0] * 4,
                "w": "W",
                "end": "five",
            }
            # 3) Legal draw_score game (no five at any ply)
            ab_draw = {
                "v": 2,
                "mv": ["10,1", "10,3", "12,1", "12,3", "14,1", "14,3"],
                "op": 4,
                "sc": [0, 0],
                "dp": [12, 12],
                "bd": ["", ""],
                "pt": [0, 0],
                "w": "D",
                "end": "draw_score",
            }

            # Verify fixtures obey real Gomoku terminal legality (no premature five; terminal five on final move for five games)
            for g in (ab_bwin, ab_wwin, ab_draw):
                occ_b: list[int] = []
                occ_w: list[int] = []
                for idx, sq in enumerate(g["mv"]):
                    x, y = (int(t) for t in sq.split(","))
                    cell = y * BOARD_SIZE + x
                    (occ_b if (idx & 1) == 0 else occ_w).append(cell)
                    has_five = _has_five_single(occ_b) or _has_five_single(occ_w)
                    if idx < len(g["mv"]) - 1:
                        self.assertFalse(has_five, f"Premature five at ply {idx} in fixture {g['w']}")
                    else:
                        self.assertEqual(has_five, g["end"] == "five")

            with gzip.open(ab_all_dir / "a0.jsonl.gz", "wt", encoding="utf-8") as fh:
                for g in (ab_bwin, ab_wwin, ab_draw):
                    fh.write(json.dumps(g) + "\n")
            with gzip.open(ab_nodraw_dir / "a0.jsonl.gz", "wt", encoding="utf-8") as fh:
                for g in (ab_bwin, ab_wwin):
                    fh.write(json.dumps(g) + "\n")

            ab_boards: list[tuple[list[int], list[int]]] = []
            ab_expected_wld_by_key: dict[bytes, tuple[float, float, float]] = {}
            tea_wld = (0.4, 0.4, 0.2)
            for g in (ab_bwin, ab_wwin, ab_draw):
                b_cells: list[int] = []
                w_cells: list[int] = []
                n_mv = len(g["mv"])
                op = g["op"]
                for p_idx, sq in enumerate(g["mv"]):
                    x, y = (int(t) for t in sq.split(","))
                    if p_idx >= op:
                        is_black_stm = (p_idx & 1) == 0
                        oc, pc = (list(b_cells), list(w_cells)) if is_black_stm else (list(w_cells), list(b_cells))
                        ab_boards.append((oc, pc))
                        if g["w"] == "D":
                            ow = np.array([0.0, 0.0, 1.0], dtype=np.float64)
                        elif (g["w"] == "B" and is_black_stm) or (g["w"] == "W" and not is_black_stm):
                            ow = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                        else:
                            ow = np.array([0.0, 1.0, 0.0], dtype=np.float64)
                        t_prog = (p_idx - op) / max(1, n_mv - op - 1)
                        lam = 0.75 * (1.0 - t_prog)
                        ew = np.array([0.5, 0.5, 0.0], dtype=np.float64)
                        aw = (1.0 - lam) * ow + lam * ew
                        wld_s = 0.75 * np.array(tea_wld, dtype=np.float64) + 0.25 * aw
                        wld_b = 0.80 * wld_s + 0.20 * ow
                        ab_expected_wld_by_key[_row_key(oc, pc)] = tuple(float(v) for v in wld_b)
                    (b_cells if (p_idx & 1) == 0 else w_cells).append(y * BOARD_SIZE + x)

            mcts_expected_wld_by_key: dict[bytes, tuple[float, float, float]] = {}
            for oc, pc, td0, td4, _ in mcts_specs:
                td0_arr = np.array(td0, dtype=np.float64)
                td4_arr = np.array(td4, dtype=np.float64)
                td0_eff = td0_arr if (np.isfinite(td0_arr).all() and td0_arr.sum() > 0.5) else td4_arr
                wld_s = 0.75 * np.array(tea_wld, dtype=np.float64) + 0.25 * td4_arr
                wld_b = 0.80 * wld_s + 0.20 * td0_eff
                mcts_expected_wld_by_key[_row_key(oc, pc)] = tuple(float(v) for v in wld_b)

            all_boards = [(r[0], r[1]) for r in mcts_specs] + ab_boards
            tea_wlds = [tea_wld] * len(all_boards)
            tea_pols = []
            for own_c, opp_c in all_boards:
                p = np.zeros(HW, dtype=np.float32)
                occ = set(own_c) | set(opp_c)
                for c in range(HW):
                    if c not in occ:
                        p[c] = 1.0
                        break
                tea_pols.append(p)
            _write_teacher_shard(tea_dir / "t0.npz", all_boards, tea_wlds, tea_pols)

            def _make_cfg(name: str, m_dir: Path, a_dir: Path, m_rows: int, a_rows: int, m_dk: float, a_dk: float) -> Path:
                p = root / f"{name}.yaml"
                p.write_text(
                    yaml.safe_dump(
                        {
                            "output_dir": str(root / f"out_{name}"),
                            "shard_prefix": name,
                            "shard_size": 100,
                            "num_buckets": 2,
                            "seed": 42,
                            "total_rows": m_rows + a_rows,
                            "mcts_rows": m_rows,
                            "ab_rows": a_rows,
                            "ply_lt55_frac": 1.0,
                            "ply_ge55_frac": 0.0,
                            "kd_alpha": 0.75,
                            "mcts_draw_keep_prob": m_dk,
                            "ab_draw_keep_prob": a_dk,
                            "mcts_td0_weight": 0.20,
                            "ab_td0_weight": 0.20,
                            "ab_bd_policy": "strict_empty",
                            "ab_draw_cap_policy": "drop_all",
                            "mcts_parity_policy": "drop_invalid",
                            "min_ab_record_version": 2,
                            "auto_profile": False,
                            "workers": 1,
                            "overwrite": True,
                            "teacher_sources": [{"name": "t0", "src_dir": str(tea_dir), "mode": "evalraw_npz"}],
                            "raw_mcts_sources": [{"name": "m0", "src_dir": str(m_dir)}],
                            "raw_ab_sources": [{"name": "a0", "src_dir": str(a_dir), "default_version": 2}],
                        }
                    ),
                    encoding="utf-8",
                )
                return p

            def _read_emitted_wld_by_key(out_dir: Path) -> dict[bytes, tuple[float, float, float]]:
                out_map: dict[bytes, tuple[float, float, float]] = {}
                for npz_p in sorted(out_dir.glob("*.npz")):
                    with np.load(npz_p) as z:
                        bn = z["binaryInputNCHWPacked"][:, :3, :]
                        gt = z["globalTargetsNC"][:, 16:19]
                        keys = _canonical_keys_58_from_packed(bn, inv_perms)
                        for i in range(len(keys)):
                            out_map[keys[i].tobytes()] = tuple(float(v) for v in gt[i])
                return out_map

            # 1) Full build keeping all 6 MCTS + all 10 AB rows (B-win, W-win, Draw) -> verify EVERY row's exact WLD
            cfg_all_p = _make_cfg("all_keep", mcts_all_dir, ab_all_dir, 6, 10, 1.0, 1.0)
            cfg_all = load_build_config(cfg_all_p)
            dry_all = run_build(cfg_all, dry_run=True)
            real_all = run_build(cfg_all, dry_run=False)
            self.assertEqual(dry_all["mcts"]["blended_mean_wld"], real_all["mcts"]["blended_mean_wld"])
            self.assertEqual(dry_all["ab"]["blended_mean_wld"], real_all["ab"]["blended_mean_wld"])
            emitted_all = _read_emitted_wld_by_key(root / "out_all_keep")
            self.assertEqual(len(emitted_all), 16)
            expected_all = {**mcts_expected_wld_by_key, **ab_expected_wld_by_key}
            for k, exp_wld in expected_all.items():
                self.assertIn(k, emitted_all)
                for c in range(3):
                    self.assertAlmostEqual(emitted_all[k][c], exp_wld[c], places=4)

            # 2) Deferred shaping drop (keep_prob=0.0 on 6 MCTS + 10 AB) vs Fast path (keep_prob=1.0 on 4 MCTS + 8 AB)
            cfg_defer_p = _make_cfg("defer_drop", mcts_all_dir, ab_all_dir, 4, 8, 0.0, 0.0)
            cfg_fast_p = _make_cfg("fast_nodraw", mcts_nodraw_dir, ab_nodraw_dir, 4, 8, 1.0, 1.0)
            mf_defer = run_build(load_build_config(cfg_defer_p), dry_run=False)
            mf_fast = run_build(load_build_config(cfg_fast_p), dry_run=False)
            self.assertEqual(mf_defer["phase2a_mcts"]["dropped_draw_shaping_rows"], 2)
            self.assertEqual(mf_defer["phase2b_ab"]["dropped_draw_shaping_rows"], 2)
            self.assertEqual(mf_defer["mcts"]["blended_mean_wld"], mf_fast["mcts"]["blended_mean_wld"])
            self.assertEqual(mf_defer["ab"]["blended_mean_wld"], mf_fast["ab"]["blended_mean_wld"])
            emitted_defer = _read_emitted_wld_by_key(root / "out_defer_drop")
            emitted_fast = _read_emitted_wld_by_key(root / "out_fast_nodraw")
            self.assertEqual(set(emitted_defer.keys()), set(emitted_fast.keys()))
            self.assertEqual(len(emitted_defer), 12)
            for k in emitted_fast:
                for c in range(3):
                    self.assertAlmostEqual(emitted_defer[k][c], emitted_fast[k][c], places=6)

            # 3) Verify BOTH dataset_profile provenance AND real build_model_lineage() forward new fields
            prov = extract_manifest_provenance(mf_defer)
            self.assertAlmostEqual(prov["mcts_td0_weight"], 0.20, places=6)
            self.assertAlmostEqual(prov["ab_td0_weight"], 0.20, places=6)
            dummy_model = root / "dummy.bin.lz4"
            dummy_model.write_bytes(b"fake-weight")
            lineage = build_model_lineage(
                model_path=dummy_model,
                dataset_dir=root / "out_defer_drop",
                model_label="td0_test",
            )
            tr = lineage["dataset"]["transforms"]
            self.assertAlmostEqual(tr["mcts_td0_weight"], 0.20, places=6)
            self.assertAlmostEqual(tr["ab_td0_weight"], 0.20, places=6)
            self.assertAlmostEqual(tr["mcts_draw_keep_prob"], 0.0, places=6)
            self.assertAlmostEqual(tr["ab_draw_keep_prob"], 0.0, places=6)

            # 4) Invalid weights must fail closed
            for bad_field, bad_val in (("mcts_td0_weight", 1.5), ("ab_td0_weight", -0.1), ("mcts_td0_weight", True)):
                bad_cfg = load_build_config(cfg_all_p)
                setattr(bad_cfg, bad_field, bad_val)
                with self.assertRaises(ValueError):
                    validate_build_config(bad_cfg)

    def test_reusable_dataset_legacy_manifest_td0_defaults_compat(self) -> None:
        """PR #42 P1-01 regression: legacy manifests lacking td0 keys reuse cleanly when expected=0.0, fail when expected>0 or manifest=None."""
        from dataclasses import asdict
        from datagen.build_dataset import DatasetBuildConfig
        from scripts.run_experiment import _verify_reusable_dataset

        with tempfile.TemporaryDirectory() as td:
            ds_dir = Path(td) / "ds_legacy"
            ds_dir.mkdir()
            dummy_shard = ds_dir / "legacy_0000.npz"
            dummy_shard.write_bytes(b"dummy-shard")
            base_cfg = asdict(
                DatasetBuildConfig(
                    output_dir=str(ds_dir),
                    teacher_sources=[],
                    raw_mcts_sources=[],
                    raw_ab_sources=[],
                )
            )
            legacy_cfg = dict(base_cfg)
            legacy_cfg.pop("mcts_td0_weight", None)
            legacy_cfg.pop("ab_td0_weight", None)
            (ds_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "build_id": "legacy_bid_1",
                        "total_written": 100,
                        "audit_pass": True,
                        "config": legacy_cfg,
                    }
                ),
                encoding="utf-8",
            )
            (ds_dir / "audit.json").write_text(
                json.dumps(
                    {
                        "build_id": "legacy_bid_1",
                        "total_rows": 100,
                        "pass": True,
                        "shard_sha256s": {"legacy_0000.npz": "0" * 64},
                        "invariants": {"non_standard_parity_rows": 0},
                    }
                ),
                encoding="utf-8",
            )
            # 1) Reuse succeeds when expected config has default 0.0 TD0 weights
            _verify_reusable_dataset(ds_dir, expected_cfg=base_cfg, verify_hashes=False)

            # 2) Reuse MUST fail when expected config requests non-zero TD0 weight
            for field in ("mcts_td0_weight", "ab_td0_weight"):
                exp_nonzero = dict(base_cfg)
                exp_nonzero[field] = 0.20
                with self.assertRaisesRegex(RuntimeError, field):
                    _verify_reusable_dataset(ds_dir, expected_cfg=exp_nonzero, verify_hashes=False)

            # 3) Explicit null in manifest must NOT be masked as legacy 0.0
            null_cfg = dict(base_cfg)
            null_cfg["mcts_td0_weight"] = None
            (ds_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "build_id": "legacy_bid_1",
                        "total_written": 100,
                        "audit_pass": True,
                        "config": null_cfg,
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "mcts_td0_weight"):
                _verify_reusable_dataset(ds_dir, expected_cfg=base_cfg, verify_hashes=False)


if __name__ == "__main__":
    unittest.main()
