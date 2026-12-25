#!/usr/bin/env python3
"""Unit & bit-exactness tests for eval/policy_gauge_analysis.py."""
from __future__ import annotations

import json
import struct
import tempfile
import unittest
from pathlib import Path

import lz4.frame
import numpy as np

from eval.model_checkup import (
    BOARDSIZE_15_BIT,
    CODEBOOK_ENTRIES,
    DWCONV_BIAS_BYTES,
    DWCONV_WEIGHT_BYTES,
    FEATURE_DIM,
    FREESTYLE_RULE_BIT,
    HEAD_BUCKET_BYTES,
    MAPPING_INDEX_BYTES,
    MIX9SVQ_ARCH_HASH,
    MIX9SVQ_MAGIC,
    PACKED_CODEBOOK_BYTES,
    POLICY_OUT_TRAILING_BYTES,
    SHAPE_NUM,
)
from eval.policy_gauge_analysis import (
    L1_OUT_DIM,
    L2_OUT_DIM,
    Mix9sVQPolicyModel,
    POLICY_DIM,
    POLICY_PWCONV_DIM,
    _EMPTY_BORDER_TABLE,
    _momoku_integer_move_scores,
    _momoku_lmr_reduction_halfplies,
    _momoku_policy_prune_mask,
    build_excluded_d4_keys,
    compute_empty_lse,
    encode_lines_batch_numpy,
    extract_feature_matrix,
    fit_ridge_closed_form,
    main as cli_main,
    moves_to_own_opp,
    pack_own_opp_boards,
    predict_ridge,
    unpack_codebook_10bit,
    unpack_packed_boards,
)

try:
    import torch
except ImportError:
    torch = None


def _pack_codebook_10bit(cb: np.ndarray) -> bytes:
    """Inverse of unpack_codebook_10bit for int16[2, 65536, 64] in [-512, 511]."""
    flat = cb.reshape(-1, 4).astype(np.int32)
    u10 = ((flat + 512) ^ 512).astype(np.uint64)
    bits = u10[:, 0] | (u10[:, 1] << np.uint64(10)) | (u10[:, 2] << np.uint64(20)) | (u10[:, 3] << np.uint64(30))
    out = np.empty((flat.shape[0], 5), dtype=np.uint8)
    for k in range(5):
        out[:, k] = ((bits >> np.uint64(8 * k)) & np.uint64(0xFF)).astype(np.uint8)
    return out.tobytes()


def _make_synthetic_mix9svq(path: Path, seed: int = 1234, *, bias_offset: float = 0.0) -> dict[str, np.ndarray]:
    """Create a valid synthetic Freestyle 15x15 Mix9sVQ .bin.lz4 weight file."""
    rng = np.random.default_rng(seed)
    cb = np.zeros((2, CODEBOOK_ENTRIES, FEATURE_DIM), dtype=np.int16)
    # Populate first 64 codebook entries with small signed 10-bit values [-256, 255]
    cb[:, :64, :] = rng.integers(-256, 256, size=(2, 64, FEATURE_DIM), dtype=np.int16)

    mapping_idx = rng.integers(0, 64, size=(2, SHAPE_NUM), dtype=np.uint16)
    dw_w = rng.integers(-4096, 4096, size=(9, POLICY_DIM), dtype=np.int16)
    dw_b = rng.integers(-128, 128, size=(POLICY_DIM,), dtype=np.int16)

    bucket = bytearray(HEAD_BUCKET_BYTES)
    l1_w = rng.integers(-32, 32, size=(L1_OUT_DIM, FEATURE_DIM), dtype=np.int8)
    l1_b = rng.integers(-2000, 2000, size=(L1_OUT_DIM,), dtype=np.int32)
    l2_w = rng.integers(-32, 32, size=(L2_OUT_DIM, L1_OUT_DIM), dtype=np.int8)
    l2_b = rng.integers(-2000, 2000, size=(L2_OUT_DIM,), dtype=np.int32)
    pol_w = (rng.normal(0.0, 1e-6, size=(POLICY_PWCONV_DIM,))).astype(np.float32)
    pol_b = np.float32(2.5 + bias_offset)

    off = 0
    bucket[off : off + l1_w.nbytes] = l1_w.tobytes()
    off += l1_w.nbytes
    bucket[off : off + l1_b.nbytes] = l1_b.tobytes()
    off += l1_b.nbytes
    bucket[off : off + l2_w.nbytes] = l2_w.tobytes()
    off += l2_w.nbytes
    bucket[off : off + l2_b.nbytes] = l2_b.tobytes()

    pol_off = HEAD_BUCKET_BYTES - POLICY_OUT_TRAILING_BYTES
    struct.pack_into("<16ff", bucket, pol_off, *pol_w.tolist(), float(pol_b))

    desc = b"synthetic_mix9svq_test"
    header = struct.pack(
        "<5I",
        MIX9SVQ_MAGIC,
        MIX9SVQ_ARCH_HASH,
        FREESTYLE_RULE_BIT,
        BOARDSIZE_15_BIT,
        len(desc),
    )
    raw = (
        header
        + desc
        + _pack_codebook_10bit(cb)
        + mapping_idx.astype("<u2").tobytes()
        + dw_w.astype("<i2").tobytes()
        + dw_b.astype("<i2").tobytes()
        + bytes(bucket)
    )
    path.write_bytes(lz4.frame.compress(raw))
    return {
        "cb": cb,
        "mapping_idx": mapping_idx,
        "dw_w": dw_w,
        "dw_b": dw_b,
        "l1_w": l1_w,
        "l1_b": l1_b,
        "l2_w": l2_w,
        "l2_b": l2_b,
        "pol_w": pol_w,
        "pol_b": np.array([pol_b], dtype=np.float32),
    }


def _scalar_reference_single(w: dict[str, np.ndarray], own: np.ndarray, opp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Direct scalar port of Momoku backend_scalar.cpp for 1 board."""
    dx = (1, 0, 1, 1)
    dy = (0, 1, -1, 1)
    pow3 = [3**i for i in range(16)]
    idx_tbl = _EMPTY_BORDER_TABLE.copy()
    for y in range(15):
        for x in range(15):
            if own[y, x]:
                dp = 1
            elif opp[y, x]:
                dp = 2
            else:
                continue
            for d in range(4):
                idx_tbl[y, x, d] += dp * pow3[5]
                for dist in range(-5, 6):
                    if dist == 0:
                        continue
                    xi = x + dist * dx[d]
                    yi = y + dist * dy[d]
                    if 0 <= xi < 15 and 0 <= yi < 15:
                        idx_tbl[yi, xi, d] += dp * pow3[dist + 5]

    ms = np.zeros((15, 15, 64), dtype=np.int16)
    mc = np.broadcast_to(w["dw_b"].astype(np.int16), (15, 15, 32)).copy()
    with np.errstate(over="ignore"):
        for y in range(15):
            for x in range(15):
                s = np.zeros(64, dtype=np.uint16)
                for d in range(4):
                    m = d // 2
                    cb_idx = int(w["mapping_idx"][m, int(idx_tbl[y, x, d])])
                    s = s + w["cb"][m, cb_idx].view(np.uint16)
                ms_xy = s.view(np.int16)
                ms[y, x] = ms_xy
                cin = (np.maximum(ms_xy[:32], 0).view(np.uint16) << np.uint16(2)).view(np.int16)
                for ky in range(3):
                    for kx in range(3):
                        oy = y + ky - 1
                        ox = x + kx - 1
                        if 0 <= oy < 15 and 0 <= ox < 15:
                            w_idx = 8 - ky * 3 - kx
                            prod = ((w["dw_w"][w_idx].astype(np.int32) * cin.astype(np.int32)) >> 16).astype(np.int16)
                            mc[oy, ox] = (mc[oy, ox].view(np.uint16) + prod.view(np.uint16)).view(np.int16)

    gsum = np.zeros(64, dtype=np.int32)
    gsum[:32] = np.maximum(mc, 0).astype(np.int32).sum(axis=(0, 1))
    gsum[32:] = np.maximum(ms[:, :, 32:], 0).astype(np.int32).sum(axis=(0, 1))

    l0 = np.clip(np.clip(gsum, -32768, 32767) >> 8, -128, 127).astype(np.int8)
    l1_i32 = (l0.view(np.uint8).astype(np.int32) @ w["l1_w"].astype(np.int32).T + w["l1_b"]).astype(np.int32)
    l1 = np.maximum(np.clip(np.clip(l1_i32, -32768, 32767) >> 7, -128, 127), 0).astype(np.int8)
    l2_i32 = (l1.view(np.uint8).astype(np.int32) @ w["l2_w"].astype(np.int32).T + w["l2_b"]).astype(np.int32)
    pw_w = np.clip(l2_i32[:512], -32768, 32767).astype(np.int16).reshape(16, 32)
    pw_b = ((l2_i32[512:].view(np.uint32)) << np.uint32(7)).view(np.int32)

    logits = np.zeros(225, dtype=np.float32)
    for y in range(15):
        for x in range(15):
            feat = np.maximum(mc[y, x], 0).astype(np.int32)
            acc = (pw_w.astype(np.int32) @ feat + pw_b).astype(np.int32)
            p = np.maximum(acc, 0).astype(np.float32) * w["pol_w"]
            s8 = p[:8] + p[8:]
            s4 = s8[:4] + s8[4:]
            logits[y * 15 + x] = ((s4[0] + s4[2]) + (s4[1] + s4[3])) + w["pol_b"][0]
    return gsum, l0, l1, logits


class TestPolicyGaugeAnalysis(unittest.TestCase):
    def test_10bit_codebook_roundtrip(self) -> None:
        rng = np.random.default_rng(7)
        cb = rng.integers(-512, 512, size=(2, CODEBOOK_ENTRIES, FEATURE_DIM), dtype=np.int16)
        packed = _pack_codebook_10bit(cb)
        self.assertEqual(len(packed), PACKED_CODEBOOK_BYTES)
        unpacked = unpack_codebook_10bit(packed)
        np.testing.assert_array_equal(unpacked, cb)

    def test_bit_exact_parity_against_scalar_reference(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            wp = Path(td) / "syn.bin.lz4"
            raw_w = _make_synthetic_mix9svq(wp, seed=42)
            model = Mix9sVQPolicyModel(wp)

            move_seqs = [
                ["7,7", "7,8", "8,8", "6,6", "0,0", "14,14", "0,14", "14,0", "1,2"],
                ["7,7", "8,7", "7,8", "6,8", "9,6", "5,9", "10,5", "4,10"],
                ["0,0", "0,1", "1,0", "1,1", "2,2"],
            ]
            owns = np.stack([moves_to_own_opp(m)[0] for m in move_seqs], axis=0)
            opps = np.stack([moves_to_own_opp(m)[1] for m in move_seqs], axis=0)
            got = model.forward_policy_numpy(owns, opps)

            for i in range(len(move_seqs)):
                ref_gs, ref_l0, ref_l1, ref_lg = _scalar_reference_single(raw_w, owns[i], opps[i])
                np.testing.assert_array_equal(got["global_sum"][i], ref_gs)
                np.testing.assert_array_equal(got["layer0"][i], ref_l0)
                np.testing.assert_array_equal(got["layer1"][i], ref_l1)
                np.testing.assert_array_equal(got["raw_logits"][i], ref_lg)

            if torch is not None:
                got_t = model.forward_policy_torch(owns, opps, device="cpu")
                np.testing.assert_array_equal(got_t["global_sum"], got["global_sum"])
                np.testing.assert_array_equal(got_t["layer0"], got["layer0"])
                np.testing.assert_array_equal(got_t["layer1"], got["layer1"])
                np.testing.assert_allclose(got_t["raw_logits"], got["raw_logits"], atol=1e-6, rtol=0.0)

    def test_momoku_integer_policy_prune_and_lmr_boundaries(self) -> None:
        # Exact boundaries from origin/master src/search.cpp:
        # d=2 -> min passing 527; d=4 -> 449; d=8 -> 293
        scores = np.array([[526, 527, 448, 449, 292, 293]], dtype=np.int64)
        self.assertEqual(_momoku_policy_prune_mask(scores, 2)[0, :2].tolist(), [True, False])
        self.assertEqual(_momoku_policy_prune_mask(scores, 4)[0, 2:4].tolist(), [True, False])
        self.assertEqual(_momoku_policy_prune_mask(scores, 8)[0, 4:6].tolist(), [True, False])

        # Verify integer truncation matches C++ static_cast<int>(float(z) * 52.0f)
        z = np.array([[10.1345, 10.1347, -1.99]], dtype=np.float32)
        m = _momoku_integer_move_scores(z)
        self.assertEqual(m[0].tolist(), [526, 527, -103])

        # Verify zero-history PolicyLmr matches origin/master src/search.cpp
        # (including compute_history_lmr_delta_ply(0, 0, depth) = +3108 / denom):
        # depth=8 (denom=11472), moveCount=3: scores 532 and 552 both quantize to 3.50 half-plies
        r_d8 = _momoku_lmr_reduction_halfplies(np.array([532, 552, 0], dtype=np.int64), depth=8, move_count=3)
        self.assertEqual(r_d8[:2].tolist(), [3.5, 3.5])
        self.assertAlmostEqual(float(r_d8[2]), 8.75, places=6)
        # depth=12 > 10.6 uses denom=15568 (histDeltaPly = 3108 / 15568)
        r_d12 = _momoku_lmr_reduction_halfplies(np.array([532, 572], dtype=np.int64), depth=12, move_count=3)
        self.assertEqual(r_d12.tolist(), [3.75, 3.5])

    def test_unpack_packed_boards_supports_3ch_production_and_2ch_legacy(self) -> None:
        o, p = moves_to_own_opp(["7,7", "8,6", "9,5"])
        ob, pb = pack_own_opp_boards(o[None], p[None])
        ones_bits = np.packbits(
            np.concatenate([np.ones((1, 225), dtype=np.uint8), np.zeros((1, 7), dtype=np.uint8)], axis=1),
            axis=1,
            bitorder="big",
        )
        # 3-channel production KataGo layout: [board_mask, own, opp]
        packed_3ch = np.stack([ones_bits, ob, pb], axis=1)
        o3, p3 = unpack_packed_boards(packed_3ch)
        np.testing.assert_array_equal(o3[0], o)
        np.testing.assert_array_equal(p3[0], p)
        # 2-channel legacy layout: [own, opp]
        packed_2ch = np.stack([ob, pb], axis=1)
        o2, p2 = unpack_packed_boards(packed_2ch)
        np.testing.assert_array_equal(o2[0], o)
        np.testing.assert_array_equal(p2[0], p)

    def test_d4_symmetry_exclusion_catches_all_8_transforms(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            # Asymmetric 4-ply opening whose 8 D4 transforms produce 8 distinct boards
            asym_moves = ["7,7", "8,6", "9,5", "6,5"]
            book_p = Path(td) / "book.json"
            book_p.write_text(json.dumps({"openings": [{"moves": asym_moves + ["10,8"]}]}), encoding="utf-8")
            ora_rows = [{"moves": ["3,4", "5,6"], "oracle_wdl_stm": [0.5, 0.3, 0.2], "oracle_mcts_policy": [["7,7", 1.0]]}]
            excluded = build_excluded_d4_keys(ora_rows, [book_p])

            o0, p0 = moves_to_own_opp(asym_moves)
            distinct_boards = set()
            from datagen.dataset_profile import _d4_canonical_keys_58

            for k in range(4):
                for flip in (False, True):
                    ot = np.rot90(o0, k)
                    pt = np.rot90(p0, k)
                    if flip:
                        ot = np.fliplr(ot)
                        pt = np.fliplr(pt)
                    distinct_boards.add((ot.tobytes(), pt.tobytes()))
                    key = bytes(
                        _d4_canonical_keys_58(
                            (ot.reshape(1, 225) != 0).astype(np.uint8),
                            (pt.reshape(1, 225) != 0).astype(np.uint8),
                        )[0]
                    )
                    self.assertIn(key, excluded)
            self.assertEqual(len(distinct_boards), 8)

    def test_ridge_recovers_exact_planted_linear_gauge_and_cli_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            w_student = root / "student.bin.lz4"
            w_teacher = root / "teacher.bin.lz4"
            _make_synthetic_mix9svq(w_student, seed=101, bias_offset=0.0)
            _make_synthetic_mix9svq(w_teacher, seed=101, bias_offset=1.25)

            model_s = Mix9sVQPolicyModel(w_student)
            model_t = Mix9sVQPolicyModel(w_teacher)

            # Build 2 synthetic 3-channel production shards (200 rows each) with planted linear dLSE = X_l0 @ w_true + b_true
            rng = np.random.default_rng(999)
            w_true = rng.normal(0.0, 0.5, size=(64,)).astype(np.float64)
            b_true = 1.25

            ds_dir = root / "ds"
            ds_dir.mkdir()
            (ds_dir / "manifest.json").write_text(
                json.dumps({"build_id": "test_build_001", "value_relabel": {"weight_sha256": model_t.sha256}}),
                encoding="utf-8",
            )

            # Oracle: 24 boards (ply 2..10), plus include 1 rotated oracle board inside shard 0 to verify D4 exclusion
            oracle_path = root / "oracle.jsonl"
            oracle_rows = []
            ora_owns, ora_opps = [], []
            for i in range(24):
                n_stones = 2 + (i % 9)
                cells = rng.choice(225, size=n_stones + 1, replace=False)
                mvs = [f"{int(c % 15)},{int(c // 15)}" for c in cells[:-1]]
                t1 = f"{int(cells[-1] % 15)},{int(cells[-1] // 15)}"
                oracle_rows.append(
                    {
                        "moves": mvs,
                        "is_only_move": (i % 2 == 0),
                        "oracle_wdl_stm": [0.4, 0.3, 0.3],
                        "oracle_mcts_policy": [[t1, 0.85]],
                    }
                )
                o, p = moves_to_own_opp(mvs)
                ora_owns.append(o)
                ora_opps.append(p)
            oracle_path.write_text("\n".join(json.dumps(r) for r in oracle_rows) + "\n", encoding="utf-8")

            book_path = root / "book.json"
            book_path.write_text(json.dumps({"openings": [{"moves": ["7,7", "7,8", "8,8"]}]}), encoding="utf-8")

            for s_idx in range(2):
                n_rows = 200
                owns = np.zeros((n_rows, 15, 15), dtype=np.uint8)
                opps = np.zeros((n_rows, 15, 15), dtype=np.uint8)
                for r in range(n_rows):
                    if s_idx == 0 and r == 0:
                        # Ply-0 empty board (must be skipped as invalid)
                        continue
                    if s_idx == 0 and r == 1:
                        # Rotated Oracle[0] (must be excluded via D4)
                        owns[r] = np.rot90(ora_owns[0], 1)
                        opps[r] = np.rot90(ora_opps[0], 1)
                        continue
                    k = int(rng.integers(2, 20))
                    cs = rng.choice(225, size=k, replace=False)
                    mvs_r = [f"{int(c % 15)},{int(c // 15)}" for c in cs]
                    owns[r], opps[r] = moves_to_own_opp(mvs_r)
                out_s = model_s.forward_policy_numpy(owns, opps)
                occ = (owns.reshape(n_rows, 225) != 0) | (opps.reshape(n_rows, 225) != 0)
                empty = ~occ
                raw_lse = compute_empty_lse(out_s["raw_logits"], empty)
                X_l0 = extract_feature_matrix(out_s["layer0"], out_s["layer1"], "layer0_i8_div128")
                tgt_lse = (raw_lse + X_l0 @ w_true + b_true).astype(np.float32)

                ob, pb = pack_own_opp_boards(owns, opps)
                ones_bits = np.packbits(
                    np.concatenate([np.ones((n_rows, 225), dtype=np.uint8), np.zeros((n_rows, 7), dtype=np.uint8)], axis=1),
                    axis=1,
                    bitorder="big",
                )
                # Production 3-channel KataGo layout: [board_mask, own, opp]
                packed = np.stack([ones_bits, ob, pb], axis=1)
                np.savez(ds_dir / f"shard_{s_idx:04d}.npz", binaryInputNCHWPacked=packed, policyLseN=tgt_lse)

            # Test counterfactual CLI
            cf_out = root / "cf.json"
            rc1 = cli_main(
                [
                    "counterfactual",
                    "--teacher", str(w_teacher),
                    "--student", str(w_student),
                    "--oracle", str(oracle_path),
                    "--output", str(cf_out),
                ]
            )
            self.assertEqual(rc1, 0)
            cf_data = json.loads(cf_out.read_text(encoding="utf-8"))
            self.assertAlmostEqual(cf_data["global_near_shift"], -1.25, places=4)
            self.assertEqual(len(cf_data["counterfactuals"]), 6)

            # Test fit-gauge CLI
            fit_dir = root / "fit_out"
            rc2 = cli_main(
                [
                    "fit-gauge",
                    "--student", str(w_student),
                    "--teacher", str(w_teacher),
                    "--dataset", str(ds_dir),
                    "--oracle", str(oracle_path),
                    "--exclude-openings", str(book_path),
                    "--max-samples", "500",
                    "--max-per-shard", "0",
                    "--output-dir", str(fit_dir),
                ]
            )
            self.assertEqual(rc2, 0)
            rep = json.loads((fit_dir / "fit_gauge_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["dataset"]["split_mode"], "shard_grouped")
            self.assertEqual(rep["dataset"]["label_teacher_weight_sha256"], model_t.sha256)
            self.assertGreaterEqual(rep["dataset"]["excluded_d4_matches"], 1)
            self.assertGreaterEqual(rep["dataset"]["skipped_invalid_rows"], 1)

            # Teacher SHA mismatch must fail closed unless --allow-cross-teacher is passed
            with self.assertRaises(ValueError):
                cli_main(
                    [
                        "fit-gauge",
                        "--student", str(w_student),
                        "--teacher", str(w_student),
                        "--dataset", str(ds_dir),
                        "--oracle", str(oracle_path),
                        "--max-samples", "500",
                        "--output-dir", str(root / "fit_mismatch"),
                    ]
                )

            # Small --max-samples <= --max-per-shard on >=2 shards must still stay shard_grouped
            small_dir = root / "fit_small"
            rc_small = cli_main(
                [
                    "fit-gauge",
                    "--student", str(w_student),
                    "--teacher", str(w_teacher),
                    "--dataset", str(ds_dir),
                    "--oracle", str(oracle_path),
                    "--max-samples", "120",
                    "--max-per-shard", "10000",
                    "--output-dir", str(small_dir),
                ]
            )
            self.assertEqual(rc_small, 0)
            rep_small = json.loads((small_dir / "fit_gauge_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep_small["dataset"]["split_mode"], "shard_grouped")
            self.assertGreaterEqual(len(rep_small["dataset"]["shards_used"]), 2)

            # Linear l0 model should recover the exact planted linear relationship on val shard
            l0_res = rep["fitted_models"]["layer0_i8_div128"]
            self.assertLess(l0_res["val_rmse"], 1e-2)
            self.assertLess(l0_res["lossless_checks"]["max_abs_empty_logp_diff"], 1e-12)
            self.assertTrue(l0_res["lossless_checks"]["int_group_a_relative_order_exact"])

            # Verify sidecar SHA-256 binding
            sc = json.loads(Path(l0_res["sidecar_path"]).read_text(encoding="utf-8"))
            self.assertEqual(sc["base_weight_sha256"], model_s.sha256)
            self.assertEqual(sc["param_count"], 65)
            self.assertEqual(len(sc["weights"]), 64)

            # Direct closed-form ridge unit sanity check
            X = rng.normal(size=(500, 8))
            wt = np.arange(1, 9, dtype=np.float64) * 0.25
            bt = -0.75
            y = X @ wt + bt
            wh, bh = fit_ridge_closed_form(X, y, alpha=1e-6)
            pred = predict_ridge(X, wh, bh)
            self.assertLess(float(np.max(np.abs(pred - y))), 1e-3)


if __name__ == "__main__":
    unittest.main()
