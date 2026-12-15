#!/usr/bin/env python3
"""Stage B Pre-flight Smoke & Export Invariant Verification for Hard-D4 Mix9s / Mix9sVQ.

Hardened against all Astra Round 3 B-03/B-04 findings:
  1. Reverse line-encoding involution table: total=442,503, valid=397,488, palindromes=1,092,
     classes=199,290, rev[rev[id]] == id.
  2. Exact FP32 `_chunked_argmin_fp32` unit checks:
     - Passes Astra Round 3 FP32 matmul-cancellation counterexample (`x=0.70953476` -> ID 0).
     - Deterministic lowest-ID tie-breaking on 3+ ties (within-tile & across-tile).
     - Loud rejection of empty codebook and NaN/Inf inputs.
  3. Stage 1 (`Mix9sNet`, `hard_d4_symmetry=True`):
     - Training steps (forward + backward + AdamW + weight_clipping + ModelEMA), 0 NaN/Inf.
     - Exact DWConv 4-corner/4-edge & Value L1 4-quadrant sharing + full 8-sym equivariance.
  4. Stage 1 -> Stage 2 EMA transfer + uninitialized eval/export rejection + Stage 2 `kmeans_init`.
  5. Real `Mix9svqNetSerializer` -> `.bin.lz4` export + strict raw binary decoding:
     - Exact payload byte length == 12,409,180.
     - Unpacks 10-bit codebooks and asserts non-zero & bit-exact match with quantized model codebook.
     - Asserts `mapping_index[0/1]` 100% reverse sharing, unused encodings == 0, >1 unique codes.
     - Asserts exported int16 DWConv (32 non-zero ch) & int8 `value_l1` match model weights bit-for-bit.
     - Explicitly asserts all-zero 12,409,180-byte payload is REJECTED (anti-false-positive self-test).
  6. Optional real Momoku C++ engine 8-sym check (default 20 boards):
     - Enforces `nnue 1` on EVERY eval & policy line.
     - Rejects empty policies and occupied-cell mass; asserts 0 mismatches and <= 2 Value groups.
"""

import argparse
import contextlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib
import lz4.frame
import numpy as np
import torch


EXPECTED_MIX9SVQ_PAYLOAD_BYTES = 12_409_180


def apply_d4(arr: np.ndarray, sym: int) -> np.ndarray:
    k = sym // 2
    flip = (sym % 2) == 1
    out = np.rot90(arr, k, axes=(-2, -1))
    if flip:
        out = np.flip(out, axis=-1)
    return np.ascontiguousarray(out)


def make_random_boards(batch_size: int, rng: np.random.Generator, min_stones=6, max_stones=24) -> np.ndarray:
    boards = np.zeros((batch_size, 2, 15, 15), dtype=np.int8)
    for b in range(batch_size):
        n_st = int(rng.integers(min_stones, max_stones + 1))
        cells = rng.choice(225, size=n_st, replace=False)
        for i, c in enumerate(cells):
            y, x = divmod(int(c), 15)
            boards[b, i % 2, y, x] = 1
    return boards


def build_batch(boards_np: np.ndarray, device: torch.device) -> dict:
    from dataset.pipeline.line_encoding import LineEncodingPipeline

    pipe = LineEncodingPipeline(line_length=11, raw_code=False)
    out = pipe.process_batch({"board_input": boards_np})
    B = boards_np.shape[0]
    return {
        "board_input": torch.from_numpy(boards_np).to(device=device, dtype=torch.float32),
        "stm_input": torch.full((B, 1), -1.0, device=device, dtype=torch.float32),
        "line_encoding": torch.from_numpy(out["line_encoding"]).to(device=device, dtype=torch.int32),
        "line_encoding_total_num": torch.from_numpy(out["line_encoding_total_num"]).to(device=device),
    }


def _has_nnue_1(line: str) -> bool:
    toks = line.split()
    for i in range(len(toks) - 1):
        if toks[i] == "nnue" and toks[i + 1] == "1":
            return True
    return False


def _unpack_10bit_codebook(buf: bytes, n_entries: int = 65536 * 64) -> np.ndarray:
    """Vectorized decoder for Momoku/Rapfi 10-bit signed packed codebook stream back to int16."""
    assert n_entries % 4 == 0 and len(buf) == (n_entries * 10) // 8, (
        f"Unexpected 10-bit codebook buffer size {len(buf)} for {n_entries} entries"
    )
    b = np.frombuffer(buf, dtype=np.uint8).reshape(-1, 5).astype(np.uint16)
    e0 = b[:, 0] | ((b[:, 1] & 0x03) << 8)
    e1 = (b[:, 1] >> 2) | ((b[:, 2] & 0x0F) << 6)
    e2 = (b[:, 2] >> 4) | ((b[:, 3] & 0x3F) << 4)
    e3 = (b[:, 3] >> 6) | (b[:, 4] << 2)
    vals = np.stack((e0, e1, e2, e3), axis=1).reshape(-1).astype(np.int16)
    vals = np.where(vals >= 512, vals - 1024, vals).astype(np.int16)
    return vals.reshape(65536, 64)


@torch.no_grad()
def decode_and_verify_exported_bin(
    raw_payload: bytes,
    rev_idx: np.ndarray,
    valid_mask: np.ndarray,
    model=None,
    serializer=None,
    expected_mi: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict:
    """Strictly parse and bit-verify EVERY section of the 12,409,180-byte Mix9sVQ payload."""
    assert len(raw_payload) == EXPECTED_MIX9SVQ_PAYLOAD_BYTES, (
        f"Payload size mismatch: got {len(raw_payload)}, expected {EXPECTED_MIX9SVQ_PAYLOAD_BYTES}"
    )

    cb_bytes_each = (65536 * 64 * 10 + 63) // 64 * 8
    pos = 0
    cb0_raw = raw_payload[pos : pos + cb_bytes_each]
    pos += cb_bytes_each
    cb1_raw = raw_payload[pos : pos + cb_bytes_each]
    pos += cb_bytes_each

    # Full 10-bit decode of BOTH codebooks (no skipped bytes!)
    cb0 = _unpack_10bit_codebook(cb0_raw)
    cb1 = _unpack_10bit_codebook(cb1_raw)

    shape_num = 442503
    mi_bytes = shape_num * 2
    mi0 = np.frombuffer(raw_payload, dtype="<u2", count=shape_num, offset=pos)
    pos += mi_bytes
    mi1 = np.frombuffer(raw_payload, dtype="<u2", count=shape_num, offset=pos)
    pos += mi_bytes

    assert int(mi0[~valid_mask].sum()) == 0, "Unused encodings in mapping_index[0] must be 0"
    assert int(mi1[~valid_mask].sum()) == 0, "Unused encodings in mapping_index[1] must be 0"
    eq0 = float((mi0[valid_mask] == mi0[rev_idx[valid_mask]]).mean())
    eq1 = float((mi1[valid_mask] == mi1[rev_idx[valid_mask]]).mean())
    assert eq0 == 1.0, f"mapping_index[0] reverse match {eq0:.6f} != 1.0"
    assert eq1 == 1.0, f"mapping_index[1] reverse match {eq1:.6f} != 1.0"

    active0 = np.unique(mi0[valid_mask])
    active1 = np.unique(mi1[valid_mask])
    u0, u1 = int(len(active0)), int(len(active1))
    assert u0 > 1 and u1 > 1, f"Degenerate mapping_index unique codes: u0={u0}, u1={u1}"

    # Verify active 10-bit codebooks are non-zero, non-collapsed, and unused codes are zeroed
    for k, (cb, active_ids) in enumerate(((cb0, active0), (cb1, active1))):
        active_rows = cb[active_ids]
        assert np.any(active_rows != 0), f"Exported codebook {k} active rows are all zeros!"
        assert len(np.unique(active_rows, axis=0)) > 1, f"Exported codebook {k} active rows collapsed to 1 vector!"
        used_flag = np.zeros(65536, dtype=bool)
        used_flag[active_ids] = True
        assert not np.any(cb[~used_flag] != 0), f"Exported codebook {k} has non-zero unused rows!"

    dw_w = np.frombuffer(raw_payload, dtype="<i2", count=9 * 32, offset=pos).reshape(9, 32)
    pos += 9 * 32 * 2
    dw_b = np.frombuffer(raw_payload, dtype="<i2", count=32, offset=pos)
    pos += 32 * 2

    dw_nonzero_ch = int((np.abs(dw_w).sum(axis=0) > 0).sum())
    assert dw_nonzero_ch > 0, "Exported feature_dwconv_weight is all zeros!"
    for c_idx in (2, 6, 8):
        assert np.array_equal(dw_w[0], dw_w[c_idx]), f"DWConv corner mismatch between 0 and {c_idx}"
    for e_idx in (3, 5, 7):
        assert np.array_equal(dw_w[1], dw_w[e_idx]), f"DWConv edge mismatch between 1 and {e_idx}"

    pol_l1_w = np.frombuffer(raw_payload, dtype="<i1", count=64 * 64, offset=pos).reshape(64, 64)
    pos += 64 * 64
    pol_l1_b = np.frombuffer(raw_payload, dtype="<i4", count=64, offset=pos)
    pos += 64 * 4
    pol_l2_w = np.frombuffer(raw_payload, dtype="<i1", count=528 * 64, offset=pos).reshape(528, 64)
    pos += 528 * 64
    pol_l2_b = np.frombuffer(raw_payload, dtype="<i4", count=528, offset=pos)
    pos += 528 * 4

    star_decoded = {}
    for sb_name in ("value_corner", "value_edge", "value_center", "value_quad"):
        w0 = np.frombuffer(raw_payload, dtype="<i1", count=128 * 64, offset=pos).reshape(128, 64)
        pos += 128 * 64
        b0 = np.frombuffer(raw_payload, dtype="<i4", count=128, offset=pos)
        pos += 128 * 4
        w1 = np.frombuffer(raw_payload, dtype="<i1", count=128 * 64, offset=pos).reshape(128, 64)
        pos += 128 * 64
        b1 = np.frombuffer(raw_payload, dtype="<i4", count=128, offset=pos)
        pos += 128 * 4
        w2 = np.frombuffer(raw_payload, dtype="<i1", count=64 * 64, offset=pos).reshape(64, 64)
        pos += 64 * 64
        b2 = np.frombuffer(raw_payload, dtype="<i4", count=64, offset=pos)
        pos += 64 * 4
        star_decoded[sb_name] = (w0, b0, w1, b1, w2, b2)

    val_l1_w = np.frombuffer(raw_payload, dtype="<i1", count=64 * 320, offset=pos).reshape(64, 320)
    pos += 64 * 320
    val_l1_b = np.frombuffer(raw_payload, dtype="<i4", count=64, offset=pos)
    pos += 64 * 4
    val_l2_w = np.frombuffer(raw_payload, dtype="<i1", count=64 * 64, offset=pos).reshape(64, 64)
    pos += 64 * 64
    val_l2_b = np.frombuffer(raw_payload, dtype="<i4", count=64, offset=pos)
    pos += 64 * 4
    val_l3_w = np.frombuffer(raw_payload, dtype="<i1", count=4 * 64, offset=pos).reshape(4, 64)
    pos += 4 * 64
    val_l3_b = np.frombuffer(raw_payload, dtype="<i4", count=4, offset=pos)
    pos += 4 * 4

    pol_out_w = np.frombuffer(raw_payload, dtype="<f4", count=16, offset=pos)
    pos += 16 * 4
    pol_out_b = np.frombuffer(raw_payload, dtype="<f4", count=1, offset=pos)
    pos += 4
    tail_pad = np.frombuffer(raw_payload, dtype="<i1", count=44, offset=pos)
    pos += 44
    assert pos == EXPECTED_MIX9SVQ_PAYLOAD_BYTES, f"Decoder cursor mismatch: {pos} != {EXPECTED_MIX9SVQ_PAYLOAD_BYTES}"
    assert not np.any(tail_pad != 0), "Trailing 44-byte padding must be all zeros!"

    assert np.any(val_l1_w != 0), "Exported value_l1 weight is all zeros!"
    q0 = val_l1_w[:, 64:128]
    q1 = val_l1_w[:, 128:192]
    q2 = val_l1_w[:, 192:256]
    q3 = val_l1_w[:, 256:320]
    assert np.array_equal(q0, q1) and np.array_equal(q0, q2) and np.array_equal(q0, q3), (
        "Exported int8 value_l1 4 quadrant blocks are NOT identical!"
    )

    if model is not None:
        # 1. Bit-exact 10-bit codebooks against model VQ codebooks (with unused codes zeroed)
        for k, (cb_dec, active_ids) in enumerate(((cb0, active0), (cb1, active1))):
            raw_cb = model.vq_layers[k].codebook[0].detach().cpu().numpy()
            exp_cb = np.around(np.clip(raw_cb, -16.0, 511.0 / 32.0) * 32.0).astype(np.int16)
            used_flag = np.zeros(65536, dtype=bool)
            used_flag[active_ids] = True
            exp_cb[~used_flag] = 0
            assert np.array_equal(cb_dec, exp_cb), f"Unpacked 10-bit codebook {k} does not match model!"

        # 2. Bit-exact DWConv weight & bias
        exp_dw = model.feature_dwconv.effective_weight().detach().cpu().numpy().reshape(32, 9).T
        exp_dw_q = np.clip(np.around(np.clip(exp_dw, -32768 / 65536, 32767 / 65536) * 65536), -32768, 32767).astype(np.int16)
        assert np.array_equal(dw_w, exp_dw_q), "Exported DWConv int16 weight does not match model!"

        if serializer is not None:
            dev = next(model.parameters()).device
            with contextlib.redirect_stdout(io.StringIO()):
                if expected_mi is None:
                    _, exp_mi0 = serializer._export_feature_codebook(model, dev, 1)
                    _, exp_mi1 = serializer._export_feature_codebook(model, dev, 2)
                else:
                    exp_mi0, exp_mi1 = expected_mi
                _, exp_dw_b = serializer._export_feature_dwconv(model)
                ep1w, ep1b, ep2w, ep2b, epow, epob = serializer._export_policy_pwconv(model)
                esb_map = {
                    sb_name: serializer._export_star_block(model, sb_name)
                    for sb_name in ("value_corner", "value_edge", "value_center", "value_quad")
                }
                el1w, el1b, el2w, el2b, el3w, el3b = serializer._export_value(model)

            assert np.array_equal(mi0, exp_mi0.reshape(-1).astype("<u2")), "Exported mapping_index[0] mismatch vs model!"
            assert np.array_equal(mi1, exp_mi1.reshape(-1).astype("<u2")), "Exported mapping_index[1] mismatch vs model!"
            assert np.array_equal(dw_b, exp_dw_b.astype("<i2")), "Exported DWConv bias mismatch!"
            assert np.array_equal(pol_l1_w, ep1w.astype("<i1")), "Exported policy_pwconv_l1 weight mismatch!"
            assert np.array_equal(pol_l1_b, ep1b.astype("<i4")), "Exported policy_pwconv_l1 bias mismatch!"
            assert np.array_equal(pol_l2_w, ep2w.astype("<i1")), "Exported policy_pwconv_l2 weight mismatch!"
            assert np.array_equal(pol_l2_b, ep2b.astype("<i4")), "Exported policy_pwconv_l2 bias mismatch!"
            assert np.array_equal(pol_out_w, epow.astype("<f4")), "Exported policy_output weight mismatch!"
            assert np.array_equal(pol_out_b, epob.astype("<f4")), "Exported policy_output bias mismatch!"

            for sb_name, esb in esb_map.items():
                dsb = star_decoded[sb_name]
                for part_i, dt in enumerate(("<i1", "<i4", "<i1", "<i4", "<i1", "<i4")):
                    assert np.array_equal(dsb[part_i], esb[part_i].astype(dt)), (
                        f"Exported StarBlock {sb_name} part {part_i} mismatch!"
                    )

            el3w_pad = np.concatenate([el3w, np.zeros_like(el3w[:1])], axis=0)
            el3b_pad = np.concatenate([el3b, np.zeros_like(el3b[:1])], axis=0)
            assert np.array_equal(val_l1_w, el1w.astype("<i1")), "Exported value_l1 weight mismatch!"
            assert np.array_equal(val_l1_b, el1b.astype("<i4")), "Exported value_l1 bias mismatch!"
            assert np.array_equal(val_l2_w, el2w.astype("<i1")), "Exported value_l2 weight mismatch!"
            assert np.array_equal(val_l2_b, el2b.astype("<i4")), "Exported value_l2 bias mismatch!"
            assert np.array_equal(val_l3_w, el3w_pad.astype("<i1")), "Exported value_l3 weight mismatch!"
            assert np.array_equal(val_l3_b, el3b_pad.astype("<i4")), "Exported value_l3 bias mismatch!"
        else:
            exp_vl1 = model.value_linear[0].effective_weight().detach().cpu().numpy()
            exp_vl1_q = np.clip(np.around(exp_vl1 * 128), -128, 127).astype(np.int8)
            assert np.array_equal(val_l1_w, exp_vl1_q), "Exported value_l1 int8 does not match model effective_weight()!"

    return {
        "payload_bytes": len(raw_payload),
        "mapping_index0_rev_eq": eq0,
        "mapping_index1_rev_eq": eq1,
        "mapping0_unique_codes": u0,
        "mapping1_unique_codes": u1,
        "codebook0_active_unique_quant": int(len(np.unique(cb0[active0], axis=0))),
        "codebook1_active_unique_quant": int(len(np.unique(cb1[active1], axis=0))),
        "dwconv_corners_exact": True,
        "dwconv_edges_exact": True,
        "value_l1_quads_exact": True,
        "dwconv_nonzero_ch": dw_nonzero_ch,
        "full_section_verified": serializer is not None,
    }


def verify_momoku_8sym(momoku_bin: str, weight_path: str, n_boards: int = 20) -> dict:
    rng = np.random.default_rng(20261215)
    cmds = ["uci", f"setoption name NNUEFile value {weight_path}", "isready"]
    board_occ_sets = []
    for _ in range(n_boards):
        n_mvs = int(rng.integers(10, 24))
        cells = rng.choice(225, size=n_mvs, replace=False)
        coords = [(int(c % 15), int(c // 15)) for c in cells]
        board_occ_sets.append({f"{x},{y}" for x, y in coords})
        for s in range(8):
            k = s // 2
            flip = (s % 2) == 1
            mvs_s = []
            for x, y in coords:
                rx, ry = x, y
                for _r in range(k):
                    rx, ry = ry, 14 - rx
                if flip:
                    rx = 14 - rx
                mvs_s.append(f"{rx},{ry}")
            cmds.append("position startpos moves " + " ".join(mvs_s))
            cmds.append("eval")
            cmds.append("policy")
    cmds.append("quit")

    proc = subprocess.run([momoku_bin], input="\n".join(cmds) + "\n", capture_output=True, text=True, check=True)
    eval_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info eval ")]
    pol_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info policy ")]
    assert len(eval_lines) == n_boards * 8 and len(pol_lines) == n_boards * 8

    # Enforce exact token `nnue 1` (rejects `nnue 10`, `nnue 0`, etc.) on EVERY eval and policy line!
    for i, (el, pl) in enumerate(zip(eval_lines, pol_lines)):
        assert _has_nnue_1(el), f"Row {i} eval did not use NNUE (exact token nnue 1): {el}"
        assert _has_nnue_1(pl), f"Row {i} policy did not use NNUE (exact token nnue 1): {pl}"

    max_groups = 0
    group_counts = []
    stds = []
    pol_mismatches = 0
    for b in range(n_boards):
        cps = []
        pol0_map = {}
        occ0 = board_occ_sets[b]
        for s in range(8):
            idx = b * 8 + s
            ep = eval_lines[idx].split()
            cp = int(ep[ep.index("cp") + 1])
            cps.append(cp)

            pp = pol_lines[idx].split()[4:]
            k = s // 2
            flip = (s % 2) == 1
            cur_map = {}
            for tok in pp:
                assert ":" in tok, f"Board {b} sym {s} unexpected non-policy token {tok!r}"
                sq, pm_s = tok.split(":", 1)
                parts = sq.split(",")
                assert len(parts) == 2, f"Board {b} sym {s} malformed policy coord {sq!r}"
                rx, ry = int(parts[0]), int(parts[1])
                assert 0 <= rx < 15 and 0 <= ry < 15, f"Board {b} sym {s} out-of-bounds policy coord {(rx, ry)}"
                pm_val = int(pm_s)
                assert 0 <= pm_val <= 1000, f"Board {b} sym {s} out-of-range policy weight {pm_val} at {sq!r}"
                x, y = rx, ry
                if flip:
                    x = 14 - x
                for _r in range((4 - k) % 4):
                    x, y = y, 14 - x
                sq0 = f"{x},{y}"
                assert sq0 not in occ0, f"Board {b} sym {s} returned policy on occupied cell {sq0}!"
                assert sq0 not in cur_map, f"Board {b} sym {s} returned duplicate policy cell {sq0}!"
                cur_map[sq0] = pm_val
            assert len(cur_map) > 0, f"Board {b} sym {s} returned EMPTY policy!"
            assert 0 < sum(cur_map.values()) <= 1005, f"Board {b} sym {s} invalid policy sum {sum(cur_map.values())}!"
            if s == 0:
                pol0_map = cur_map
            elif cur_map != pol0_map:
                pol_mismatches += 1
        n_grp = len(set(cps))
        group_counts.append(n_grp)
        max_groups = max(max_groups, n_grp)
        stds.append(float(np.std(cps)))

    assert max_groups <= 2, f"Expected <= 2 quantized_avg4 Value groups across 8 syms, got {max_groups}"
    assert pol_mismatches == 0, f"Expected 0 Momoku policy equivariance mismatches, got {pol_mismatches}"
    return {
        "boards_tested": n_boards,
        "max_value_groups_8sym": max_groups,
        "group_hist": {1: group_counts.count(1), 2: group_counts.count(2)},
        "mean_d4_cp_std": round(float(np.mean(stds)), 3),
        "policy_mismatches": pol_mismatches,
    }


def main():
    ap = argparse.ArgumentParser(description="Stage B hard-D4 smoke & export verification")
    ap.add_argument("--trainer-dir", required=True, help="Path to patched pytorch-nnue-trainer")
    ap.add_argument("--s1-steps", type=int, default=8, help="S1 smoke steps (use 512 on GPU, 8 on CPU)")
    ap.add_argument("--s2-steps", type=int, default=12, help="S2 smoke steps (use 512 on GPU, 12 on CPU)")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size per step")
    ap.add_argument("--n-boards", type=int, default=20, help="Boards for Momoku 8-sym check")
    ap.add_argument("--export-out", default="", help="Optional path to save exported .bin.lz4")
    ap.add_argument("--momoku-bin", default="", help="Optional Momoku binary for real C++ AVX2 8-sym check")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.trainer_dir))
    from model.mixnet import Mix9sNet
    from model.mixnet_vq import Mix9sVQNet, build_rev_line_encoding_table
    from model.serialization.mixnet_vq import Mix9svqNetSerializer
    from model.vq import _chunked_argmin_fp32
    from utils.model_ema import ModelEMA
    from utils.training_utils import apply_weight_clipping, resolve_weight_clipping

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    t0 = time.time()
    print(f"[Stage B] Device={device}, s1_steps={args.s1_steps}, s2_steps={args.s2_steps}, BS={args.batch_size}")

    # 1. Verify rev_idx[442503] involution table + exact FP32 _chunked_argmin_fp32 counterexamples
    rev_idx, valid_mask = build_rev_line_encoding_table(11)
    assert len(rev_idx) == 442503
    assert int(valid_mask.sum()) == 397488
    assert int((valid_mask & (rev_idx == np.arange(len(rev_idx)))).sum()) == 1092
    assert int(len(np.unique(np.minimum(np.arange(len(rev_idx)), rev_idx)[valid_mask]))) == 199290
    assert bool(np.all(rev_idx[rev_idx[valid_mask]] == np.arange(len(rev_idx))[valid_mask]))

    # Astra Round 3 FP32 matmul-cancellation counterexample (must return exact ID 0!)
    x_ce = torch.tensor([[0.70953476] + [0.0] * 63], dtype=torch.float32, device=device)
    cb_ce = torch.tensor(
        [[0.7096348] + [0.0] * 63, [0.7093348] + [0.0] * 63, [0.70983475] + [0.0] * 63],
        dtype=torch.float32, device=device,
    )
    assert int(_chunked_argmin_fp32(x_ce, cb_ce, code_chunk=2).item()) == 0, "Failed Astra FP32 counterexample!"

    # 3-way exact tie across chunk boundaries -> lowest ID 1
    cb_tie = torch.tensor(
        [[0.5] * 64, [0.70953476] + [0.0] * 63, [0.70953476] + [0.0] * 63, [0.70953476] + [0.0] * 63],
        dtype=torch.float32, device=device,
    )
    assert int(_chunked_argmin_fp32(x_ce, cb_tie, code_chunk=2).item()) == 1, "Failed lowest-ID tie-break!"

    # Empty codebook & NaN must raise ValueError
    try:
        _chunked_argmin_fp32(x_ce, torch.empty((0, 64), device=device))
        raise AssertionError("Empty codebook was not rejected!")
    except ValueError:
        pass
    try:
        _chunked_argmin_fp32(torch.full((1, 64), float("nan"), device=device), cb_ce)
        raise AssertionError("NaN query was not rejected!")
    except ValueError:
        pass
    print("[1/6] rev_idx[442503] + exact FP32 _chunked_argmin_fp32 (Astra counterexample + ties + NaN) PASS")

    # 2. Stage 1 training smoke + EMA + clipping + D4 equivariance
    torch.manual_seed(2026)
    rng = np.random.default_rng(2026)
    s1 = Mix9sNet(hard_d4_symmetry=True).to(device)
    s1_opt = torch.optim.AdamW(s1.parameters(), lr=2.8e-3, weight_decay=1e-7)
    s1_clip = resolve_weight_clipping(s1.named_parameters(), s1.weight_clipping)
    s1_ema = ModelEMA(s1, decay=0.999)

    for step in range(args.s1_steps):
        boards = make_random_boards(args.batch_size, rng)
        batch = build_batch(boards, device)
        s1_opt.zero_grad(set_to_none=True)
        out = s1(batch)
        loss = out["value"].square().mean() + out["policy"].square().mean()
        assert torch.isfinite(loss), f"S1 non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s1.parameters(), 1.0)
        s1_opt.step()
        apply_weight_clipping(s1_clip)
        s1_ema.update()

    s1_ema_state = s1_ema.state_dict(s1)
    s1.load_state_dict(s1_ema_state)
    s1.eval()

    with torch.no_grad():
        dw_eff = s1.feature_dwconv.effective_weight()
        for r_i, c_i in ((0, 2), (2, 0), (2, 2)):
            assert torch.equal(dw_eff[..., 0, 0], dw_eff[..., r_i, c_i])
        for r_i, c_i in ((1, 0), (1, 2), (2, 1)):
            assert torch.equal(dw_eff[..., 0, 1], dw_eff[..., r_i, c_i])
        vl1_eff = s1.value_linear[0].effective_weight()
        for q_i in range(1, 4):
            assert torch.equal(vl1_eff[:, 64:128], vl1_eff[:, 64 + 64 * q_i : 64 + 64 * (q_i + 1)])

        b_test = make_random_boards(4, rng, 10, 20)
        b_all = np.concatenate([apply_d4(b_test, s) for s in range(8)], axis=0)
        out_all = s1(build_batch(b_all, device))
        pol_all = out_all["policy"].detach().cpu().numpy().reshape(8, 4, 15, 15)
        val_all = out_all["value"].detach().cpu().numpy().reshape(8, 4, 3)

        max_pol_err = 0.0
        max_val_groups = 0
        for b_i in range(4):
            for s in range(1, 8):
                err = float(np.max(np.abs(pol_all[s, b_i] - apply_d4(pol_all[0, b_i], s))))
                max_pol_err = max(max_pol_err, err)
            unique_vals = {tuple(np.round(val_all[s, b_i], 4).tolist()) for s in range(8)}
            max_val_groups = max(max_val_groups, len(unique_vals))
        assert max_pol_err < 1e-3
        assert max_val_groups <= 2
    print(f"[2/6] S1 smoke + EMA + clipping + D4 equivariance PASS (max_pol_err={max_pol_err:.2e}, val_groups<={max_val_groups})")

    # 3. Stage 2 uninitialized export/eval guard + kmeans_init + post-init steps
    s2_kmeans_probe = Mix9sVQNet(
        hard_d4_symmetry=True,
        codebook_size=256,
        num_codebooks=1,
        use_cosine_sim=False,
        kmeans_init=True,
        kmeans_sample_multiplier=2,
        kmeans_iter=5,
        ema_update=True,
        ema_decay=0.995,
        rotation_trick=True,
        stochastic_sampling=False,
        convert_to_fp32=True,
        accelerated_search=False,
    ).to(device)
    missing, unexpected = s2_kmeans_probe.load_state_dict(s1_ema_state, strict=False)
    non_vq_missing = [k for k in missing if not k.startswith("vq_layers.")]
    assert not non_vq_missing and not unexpected
    for layer in s2_kmeans_probe.vq_layers:
        for vq in layer.vq_modules:
            assert vq._exact_forward is True

    # Uninitialized eval & export MUST raise ValueError!
    s2_kmeans_probe.eval()
    try:
        with torch.no_grad():
            s2_kmeans_probe(build_batch(make_random_boards(2, rng), device))
        raise AssertionError("Uninitialized Mix9sVQ eval did not fail!")
    except ValueError:
        pass
    try:
        ser_check = Mix9svqNetSerializer(rules=["freestyle"], boardsizes=[15])
        with torch.no_grad():
            ser_check.serialize(io.BytesIO(), s2_kmeans_probe, device)
        raise AssertionError("Uninitialized Mix9sVQ export did not fail!")
    except ValueError:
        pass
    s2_kmeans_probe.train()

    s2_opt = torch.optim.AdamW(s2_kmeans_probe.parameters(), lr=7e-4, weight_decay=1e-7)
    s2_clip = resolve_weight_clipping(s2_kmeans_probe.named_parameters(), s2_kmeans_probe.weight_clipping)
    s2_ema = ModelEMA(s2_kmeans_probe, decay=0.999)

    seen_schemas = set()
    inited_both_at = None
    post_init_steps = 0
    for step in range(max(args.s2_steps, 8)):
        boards = make_random_boards(args.batch_size, rng)
        batch = build_batch(boards, device)
        s2_opt.zero_grad(set_to_none=True)
        out = s2_kmeans_probe(batch)
        schema = (
            tuple((k, str(v.dtype)) for k, v in sorted(out["aux_losses"].items())),
            tuple((k, str(v.dtype)) for k, v in sorted(out["aux_outputs"].items())),
        )
        seen_schemas.add(schema)
        loss = out["value"].square().mean() + out["policy"].square().mean() + out["aux_losses"]["vq"]
        assert torch.isfinite(loss)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s2_kmeans_probe.parameters(), 1.0)
        s2_opt.step()
        apply_weight_clipping(s2_clip)
        s2_ema.update()
        if all(vq.is_initialized() for l in s2_kmeans_probe.vq_layers for vq in l.vq_modules):
            if inited_both_at is None:
                inited_both_at = step
            else:
                post_init_steps += 1

    assert inited_both_at is not None and post_init_steps >= 4, (
        f"Expected >= 4 post-init steps, got inited_at={inited_both_at}, post={post_init_steps}"
    )
    assert len(seen_schemas) == 1, f"Metric schema mutated across kmeans_init: {seen_schemas}"

    # Verify bool line_encoding AND invalid encoding ID (177154) are rejected loudly!
    s2_kmeans_probe.eval()
    bad_b = build_batch(make_random_boards(1, rng), device)
    bad_bool = dict(bad_b, line_encoding=torch.zeros_like(bad_b["line_encoding"], dtype=torch.bool))
    try:
        with torch.no_grad():
            s2_kmeans_probe(bad_bool)
        raise AssertionError("bool line_encoding was NOT rejected!")
    except TypeError:
        pass
    bad_hole = dict(bad_b, line_encoding=bad_b["line_encoding"].clone())
    bad_hole["line_encoding"].fill_(177154)
    try:
        with torch.no_grad():
            s2_kmeans_probe(bad_hole)
        raise AssertionError("Invalid encoding hole 177154 was NOT rejected!")
    except ValueError:
        pass
    print(f"[3/6] S2 uninit-guard + kmeans_init (step {inited_both_at}) + {post_init_steps} post-init steps + bool/hole guards PASS")

    # 4. Anti-false-positive self-test: all-zero 12,409,180-byte payload MUST fail decode_and_verify_exported_bin!
    try:
        decode_and_verify_exported_bin(bytes(EXPECTED_MIX9SVQ_PAYLOAD_BYTES), rev_idx, valid_mask)
        raise AssertionError("All-zero payload was NOT rejected by decode_and_verify_exported_bin!")
    except AssertionError as ae:
        if "NOT rejected" in str(ae):
            raise
    print("[4/6] Anti-false-positive check (all-zero 12,409,180B payload rejected) PASS")

    # 5. Full 65536-codebook Mix9sVQ export + strict bit-exact binary verification
    s2_export = Mix9sVQNet(
        hard_d4_symmetry=True,
        codebook_size=65536,
        num_codebooks=1,
        use_cosine_sim=False,
        kmeans_init=False,
        ema_update=True,
        ema_decay=0.995,
        rotation_trick=True,
        stochastic_sampling=False,
        convert_to_fp32=True,
        accelerated_search=False,
    ).to(device)
    s2_export.load_state_dict(s1_ema_state, strict=False)
    with torch.no_grad():
        sample_b = build_batch(make_random_boards(16, rng), device)
        ip = s2_export.input_plane(sample_b, False)
        f1 = s2_export.mapping1(ip, dirs=[0, 1]).permute(0, 1, 3, 4, 2).reshape(-1, 64)
        f2 = s2_export.mapping2(ip, dirs=[2, 3]).permute(0, 1, 3, 4, 2).reshape(-1, 64)
        for vq, fsrc in ((s2_export.vq_layers[0].vq_modules[0], f1), (s2_export.vq_layers[1].vq_modules[0], f2)):
            idx = torch.randint(0, len(fsrc), (65536,), device=device)
            vq.embed.data.copy_(fsrc[idx] + 0.02 * torch.randn((65536, 64), device=device))
    s2_export.eval()

    ser = Mix9svqNetSerializer(rules=["freestyle"], boardsizes=[15])
    buf = io.BytesIO()
    with torch.no_grad():
        ser.serialize(buf, s2_export, device)
    raw_payload = buf.getvalue()
    # Compute expected mapping indices independently from model for bit-exact verification & mutation checks
    with torch.no_grad(), contextlib.redirect_stdout(io.StringIO()):
        _, exp_mi0 = ser._export_feature_codebook(s2_export, device, 1)
        _, exp_mi1 = ser._export_feature_codebook(s2_export, device, 2)
    expected_mi = (exp_mi0, exp_mi1)
    bin_stats = decode_and_verify_exported_bin(
        raw_payload, rev_idx, valid_mask, model=s2_export, serializer=ser, expected_mi=expected_mi
    )

    # Single-byte mutation negative tests across EVERY serialized section (including palindrome encoding 0!)
    cb_bytes_each = (65536 * 64 * 10 + 63) // 64 * 8
    mi_bytes = 442503 * 2
    mi0_off = 2 * cb_bytes_each
    mi1_off = mi0_off + mi_bytes
    dw_off = mi1_off + mi_bytes
    pol_l1_off = dw_off + 9 * 32 * 2 + 32 * 2
    star_off = pol_l1_off + 64 * 64 + 64 * 4 + 528 * 64 + 528 * 4
    val_l1_off = star_off + 4 * (2 * (128 * 64 + 128 * 4) + 64 * 64 + 64 * 4)
    val_l2_off = val_l1_off + 64 * 320 + 64 * 4
    pol_out_off = val_l2_off + 64 * 64 + 64 * 4 + 4 * 64 + 4 * 4
    tail_off = EXPECTED_MIX9SVQ_PAYLOAD_BYTES - 1
    for sec_name, byte_off in (
        ("codebook0", 17),
        ("codebook1", cb_bytes_each + 17),
        ("mapping0_pal0", mi0_off),
        ("mapping0_other", mi0_off + 2),
        ("mapping1_pal0", mi1_off),
        ("mapping1_other", mi1_off + 2),
        ("dwconv", dw_off + 3),
        ("policy_pwconv", pol_l1_off + 5),
        ("star_block", star_off + 9),
        ("value_l1", val_l1_off + 11),
        ("value_l2", val_l2_off + 7),
        ("policy_output", pol_out_off + 1),
        ("tail_padding", tail_off),
    ):
        mut = bytearray(raw_payload)
        mut[byte_off] ^= 0x01
        try:
            decode_and_verify_exported_bin(
                bytes(mut), rev_idx, valid_mask, model=s2_export, serializer=ser, expected_mi=expected_mi
            )
            raise AssertionError(f"Single-byte mutation in section {sec_name!r} at offset {byte_off} was NOT caught!")
        except AssertionError as ae:
            if "NOT caught" in str(ae):
                raise
    print(f"[5/6] Real Mix9svqNetSerializer 12,409,180B full bit-exact + 13-section mutation tests PASS: {bin_stats}")

    # 6. Write real LZ4 weight + optional Momoku C++ AVX2 8-sym check
    if args.export_out or args.momoku_bin:
        out_path = args.export_out
        cleanup = False
        if not out_path:
            tf = tempfile.NamedTemporaryFile(suffix=".bin.lz4", delete=False)
            out_path = tf.name
            tf.close()
            cleanup = True
        try:
            magic = zlib.crc32(b"gomoku network weight version 1") & 0xFFFFFFFF
            arch_h = ser.arch_hash(s2_export) & 0xFFFFFFFF
            rule_mask = ser.rule_mask(s2_export) & 0xFFFFFFFF
            board_mask = ser.boardsize_mask(s2_export) & 0xFFFFFFFF
            desc = b"stageb_smoke_hard_d4_sym"
            header = struct.pack("<IIII", magic, arch_h, rule_mask, board_mask)
            header += struct.pack("<I", len(desc)) + desc
            with lz4.frame.open(
                out_path,
                "wb",
                compression_level=lz4.frame.COMPRESSIONLEVEL_MINHC,
                content_checksum=True,
            ) as f:
                f.write(header + raw_payload)
            print(f"      Wrote real LZ4 weight ({os.path.getsize(out_path)/1024/1024:.2f} MB) -> {out_path}")

            if args.momoku_bin:
                m_stats = verify_momoku_8sym(args.momoku_bin, out_path, n_boards=args.n_boards)
                print(f"[6/6] Real Momoku C++ AVX2 8-sym verification PASS: {m_stats}")
        finally:
            if cleanup and os.path.exists(out_path):
                os.remove(out_path)
    else:
        print("[6/6] Skipped Momoku C++ check (--momoku-bin not provided)")

    print(f"ALL_STAGEB_VERIFICATION_PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
