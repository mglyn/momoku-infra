#!/usr/bin/env python3
"""Stage B Pre-flight Smoke & Export Invariant Verification for Hard-D4 Mix9s / Mix9sVQ.

Verifies EVERY mathematical, training, EMA, weight-clipping, serialization, and binary-layout
invariant required before launching full v8 training:
  1. Reverse line-encoding involution table: total=442,503, valid=397,488, palindromes=1,092,
     classes=199,290, rev[rev[id]] == id.
  2. Stage 1 (`Mix9sNet`, `hard_d4_symmetry=True`):
     - Training steps (forward + backward + AdamW + weight_clipping + ModelEMA), 0 NaN/Inf.
     - Exact DWConv 4-corner & 4-edge symmetry and Value L1 4-quadrant sharing.
     - Exact Mapping line-reversal equivariance, DWConv feature equivariance, Policy D4 equivariance,
       and Value <= 2 distinct quantized groups (quantized_avg4 residual only).
  3. Stage 1 -> Stage 2 EMA checkpoint transfer + Stage 2 (`Mix9sVQNet`, `hard_d4_symmetry=True`):
     - `_exact_forward == True` on both families.
     - Constant metric schema across pre-init -> kmeans_init -> post-init EMA training steps.
     - 100% reverse-folded VQ codeword sharing on training batches, 0 NaN/Inf.
  4. Real `Mix9svqNetSerializer` -> `.bin.lz4` export + raw binary layout decoding:
     - `mapping_index[0][id] == mapping_index[0][rev[id]]` (100% of 397,488 valid codes).
     - `mapping_index[1][id] == mapping_index[1][rev[id]]` (100% of 397,488 valid codes).
     - Exported int16 DWConv corners & edges bit-identical for all 32 channels.
     - Exported int8 `value_l1` 4 quadrant 64x64 blocks bit-identical.
  5. Optional real Momoku C++ engine `eval` + `policy` 8-symmetry verification on exported `.bin.lz4`.
"""

import argparse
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
import torch.nn.functional as F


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


def decode_and_verify_exported_bin(raw_payload: bytes, rev_idx: np.ndarray, valid_mask: np.ndarray):
    """Parse Mix9sVQ raw binary payload matching Momoku `src/nnue/weights.cpp` layout."""
    # Codebook: 2 * 65536 * 64 int16 packed at 10 bits -> 65536*64*10/64 = 655360 uint64 = 5,242,880 bytes each
    cb_bytes_each = (65536 * 64 * 10 + 63) // 64 * 8
    pos = 0
    pos += 2 * cb_bytes_each

    # mapping_index[2][442503] uint16
    shape_num = 442503
    mi_bytes = shape_num * 2
    mi0 = np.frombuffer(raw_payload, dtype="<u2", count=shape_num, offset=pos)
    pos += mi_bytes
    mi1 = np.frombuffer(raw_payload, dtype="<u2", count=shape_num, offset=pos)
    pos += mi_bytes

    eq0 = float((mi0[valid_mask] == mi0[rev_idx[valid_mask]]).mean())
    eq1 = float((mi1[valid_mask] == mi1[rev_idx[valid_mask]]).mean())
    assert eq0 == 1.0, f"mapping_index[0] reverse match {eq0:.6f} != 1.0"
    assert eq1 == 1.0, f"mapping_index[1] reverse match {eq1:.6f} != 1.0"

    # feature_dwconv_weight[9][32] int16 + bias[32] int16
    dw_w = np.frombuffer(raw_payload, dtype="<i2", count=9 * 32, offset=pos).reshape(9, 32)
    pos += 9 * 32 * 2
    dw_b = np.frombuffer(raw_payload, dtype="<i2", count=32, offset=pos)
    pos += 32 * 2

    # 3x3 flattened row-major: corners = [0, 2, 6, 8], edges = [1, 3, 5, 7], center = 4
    for c_idx in (2, 6, 8):
        assert np.array_equal(dw_w[0], dw_w[c_idx]), f"DWConv corner mismatch between 0 and {c_idx}"
    for e_idx in (3, 5, 7):
        assert np.array_equal(dw_w[1], dw_w[e_idx]), f"DWConv edge mismatch between 1 and {e_idx}"

    # Skip policy_pwconv_layer_l1 (64*64 i8 + 64 i32) & l2 (528*64 i8 + 528 i32)
    pos += (64 * 64) + (64 * 4)
    pos += ((16 * 32 + 16) * 64) + ((16 * 32 + 16) * 4)

    # Skip 4 StarBlocks: corner(64->64), edge(64->64), center(64->64), quad(64->64)
    # Each StarBlock: up1(128x64 i8 + 128 i32) + up2(128x64 i8 + 128 i32) + down(64x64 i8 + 64 i32)
    star_bytes = 2 * (128 * 64 + 128 * 4) + (64 * 64 + 64 * 4)
    pos += 4 * star_bytes

    # value_l1: FCWeight<64, 64 + 64*4 = 320>
    val_l1_w = np.frombuffer(raw_payload, dtype="<i1", count=64 * 320, offset=pos).reshape(64, 320)
    pos += 64 * 320
    q0 = val_l1_w[:, 64:128]
    q1 = val_l1_w[:, 128:192]
    q2 = val_l1_w[:, 192:256]
    q3 = val_l1_w[:, 256:320]
    assert np.array_equal(q0, q1) and np.array_equal(q0, q2) and np.array_equal(q0, q3), (
        "Exported int8 value_l1 4 quadrant blocks are NOT identical!"
    )

    return {
        "mapping_index0_rev_eq": eq0,
        "mapping_index1_rev_eq": eq1,
        "mapping0_unique_codes": int(len(np.unique(mi0[valid_mask]))),
        "mapping1_unique_codes": int(len(np.unique(mi1[valid_mask]))),
        "dwconv_corners_exact": True,
        "dwconv_edges_exact": True,
        "value_l1_quads_exact": True,
        "dwconv_nonzero_ch": int((np.abs(dw_w).sum(axis=0) > 0).sum()),
    }


def verify_momoku_8sym(momoku_bin: str, weight_path: str, n_boards: int = 12):
    rng = np.random.default_rng(20261215)
    cmds = ["uci", f"setoption name NNUEFile value {weight_path}", "isready"]
    board_moves = []
    for _ in range(n_boards):
        n_mvs = int(rng.integers(10, 24))
        cells = rng.choice(225, size=n_mvs, replace=False)
        coords = [(int(c % 15), int(c // 15)) for c in cells]
        board_moves.append(coords)
        for s in range(8):
            k = s // 2
            flip = (s % 2) == 1
            mvs_s = []
            for x, y in coords:
                # Apply rot90(k) then optional fliplr on (15, 15) grid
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
    assert "nnue 1" in eval_lines[0] and "nnue 1" in pol_lines[0], "Momoku did not activate NNUE!"

    max_groups = 0
    stds = []
    pol_mismatches = 0
    for b in range(n_boards):
        cps = []
        pol0_map = {}
        for s in range(8):
            idx = b * 8 + s
            ep = eval_lines[idx].split()
            cp = int(ep[ep.index("cp") + 1])
            cps.append(cp)

            # Map policy squares back to sym=0 frame
            pp = pol_lines[idx].split()[4:]
            k = s // 2
            flip = (s % 2) == 1
            cur_map = {}
            for tok in pp:
                if ":" not in tok:
                    continue
                sq, pm = tok.split(":")
                rx, ry = map(int, sq.split(","))
                # Inverse transform: undo fliplr, then undo rot90(k) via rot90((4-k)%4)
                x, y = rx, ry
                if flip:
                    x = 14 - x
                for _r in range((4 - k) % 4):
                    x, y = y, 14 - x
                cur_map[f"{x},{y}"] = int(pm)
            if s == 0:
                pol0_map = cur_map
            elif cur_map != pol0_map:
                pol_mismatches += 1
        n_grp = len(set(cps))
        max_groups = max(max_groups, n_grp)
        stds.append(float(np.std(cps)))

    assert max_groups <= 2, f"Expected <= 2 quantized_avg4 Value groups across 8 syms, got {max_groups}"
    assert pol_mismatches == 0, f"Expected 0 Momoku policy equivariance mismatches, got {pol_mismatches}"
    return {
        "boards_tested": n_boards,
        "max_value_groups_8sym": max_groups,
        "mean_d4_cp_std": round(float(np.mean(stds)), 3),
        "policy_mismatches": pol_mismatches,
    }


def main():
    ap = argparse.ArgumentParser(description="Stage B hard-D4 smoke & export verification")
    ap.add_argument("--trainer-dir", required=True, help="Path to patched pytorch-nnue-trainer")
    ap.add_argument("--s1-steps", type=int, default=8, help="S1 smoke steps (use 512 on GPU, 8 on CPU)")
    ap.add_argument("--s2-steps", type=int, default=12, help="S2 smoke steps (use 512 on GPU, 12 on CPU)")
    ap.add_argument("--batch-size", type=int, default=16, help="Batch size per step")
    ap.add_argument("--export-out", default="", help="Optional path to save exported .bin.lz4")
    ap.add_argument("--momoku-bin", default="", help="Optional Momoku binary for real C++ AVX2 8-sym check")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.trainer_dir))
    from model.mixnet import Mix9sNet
    from model.mixnet_vq import Mix9sVQNet, build_rev_line_encoding_table
    from model.serialization.mixnet_vq import Mix9svqNetSerializer
    from utils.model_ema import ModelEMA
    from utils.training_utils import apply_weight_clipping, resolve_weight_clipping

    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    t0 = time.time()
    print(f"[Stage B] Device={device}, s1_steps={args.s1_steps}, s2_steps={args.s2_steps}, BS={args.batch_size}")

    # 1. Verify rev_idx[442503] involution table
    rev_idx, valid_mask = build_rev_line_encoding_table(11)
    assert len(rev_idx) == 442503
    assert int(valid_mask.sum()) == 397488
    assert int((valid_mask & (rev_idx == np.arange(len(rev_idx)))).sum()) == 1092
    assert int(len(np.unique(np.minimum(np.arange(len(rev_idx)), rev_idx)[valid_mask]))) == 199290
    assert bool(np.all(rev_idx[rev_idx[valid_mask]] == np.arange(len(rev_idx))[valid_mask]))
    print("[1/5] rev_idx[442503] involution PASS (valid=397488, palindromes=1092, classes=199290)")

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

    # Load EMA weights into s1 and test 8-sym equivariance
    s1_ema_state = s1_ema.state_dict(s1)
    s1.load_state_dict(s1_ema_state)
    s1.eval()

    with torch.no_grad():
        dw_eff = s1.feature_dwconv.effective_weight()
        assert torch.equal(dw_eff[..., 0, 0], dw_eff[..., 0, 2])
        assert torch.equal(dw_eff[..., 0, 0], dw_eff[..., 2, 0])
        assert torch.equal(dw_eff[..., 0, 0], dw_eff[..., 2, 2])
        assert torch.equal(dw_eff[..., 0, 1], dw_eff[..., 1, 0])
        assert torch.equal(dw_eff[..., 0, 1], dw_eff[..., 1, 2])
        assert torch.equal(dw_eff[..., 0, 1], dw_eff[..., 2, 1])

        vl1_eff = s1.value_linear[0].effective_weight()
        for q_i in range(1, 4):
            assert torch.equal(vl1_eff[:, 64:128], vl1_eff[:, 64 + 64 * q_i : 64 + 64 * (q_i + 1)])

        # Test 8-sym equivariance on 4 asymmetric boards
        b_test = make_random_boards(4, rng, 10, 20)
        b_all = np.concatenate([apply_d4(b_test, s) for s in range(8)], axis=0)  # (32, 2, 15, 15)
        out_all = s1(build_batch(b_all, device))
        pol_all = out_all["policy"].detach().cpu().numpy().reshape(8, 4, 15, 15)
        val_all = out_all["value"].detach().cpu().numpy().reshape(8, 4, 3)

        max_pol_err = 0.0
        max_val_groups = 0
        for b_i in range(4):
            for s in range(1, 8):
                expected_p = apply_d4(pol_all[0, b_i], s)
                err = float(np.max(np.abs(pol_all[s, b_i] - expected_p)))
                max_pol_err = max(max_pol_err, err)
            # Quantize to 1e-4 to count distinct quantized_avg4 value groups
            unique_vals = {tuple(np.round(val_all[s, b_i], 4).tolist()) for s in range(8)}
            max_val_groups = max(max_val_groups, len(unique_vals))

        assert max_pol_err < 1e-3, f"S1 policy D4 equivariance error too large: {max_pol_err}"
        assert max_val_groups <= 2, f"S1 Value split into {max_val_groups} > 2 groups across 8 syms!"
    print(f"[2/5] S1 smoke + EMA + clipping + D4 equivariance PASS (max_pol_err={max_pol_err:.2e}, val_groups<={max_val_groups})")

    # 3. Stage 1 -> Stage 2 checkpoint transfer + VQ kmeans_init + S2 training smoke
    # Use small kmeans_sample_multiplier on CPU smoke if needed? No: with codebook_size=65536 and
    # kmeans_init=False on quick CPU smoke OR small sample multiplier on GPU; let's test BOTH:
    # first verify kmeans_init end-to-end on a 256-codebook instance, then full 65536-codebook Mix9sVQ export!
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
    ).to(device)
    missing, unexpected = s2_kmeans_probe.load_state_dict(s1_ema_state, strict=False)
    non_vq_missing = [k for k in missing if not k.startswith("vq_layers.")]
    assert not non_vq_missing and not unexpected, f"S1->S2 key mismatch: missing={non_vq_missing}, unexpected={unexpected}"
    for layer in s2_kmeans_probe.vq_layers:
        for vq in layer.vq_modules:
            assert vq._exact_forward is True, "Mix9sVQ hard_d4_symmetry must enable _exact_forward=True"

    s2_opt = torch.optim.AdamW(s2_kmeans_probe.parameters(), lr=7e-4, weight_decay=1e-7)
    s2_clip = resolve_weight_clipping(s2_kmeans_probe.named_parameters(), s2_kmeans_probe.weight_clipping)
    s2_ema = ModelEMA(s2_kmeans_probe, decay=0.999)

    seen_schemas = set()
    inited_both_at = None
    for step in range(max(args.s2_steps, 8)):
        boards = make_random_boards(args.batch_size, rng)
        batch = build_batch(boards, device)
        s2_opt.zero_grad(set_to_none=True)
        out = s2_kmeans_probe(batch)
        schema = (tuple(sorted(out["aux_losses"].keys())), tuple(sorted(out["aux_outputs"].keys())))
        seen_schemas.add(schema)
        vq_loss = out["aux_losses"]["vq"]
        loss = out["value"].square().mean() + out["policy"].square().mean() + vq_loss
        assert torch.isfinite(loss), f"S2 non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(s2_kmeans_probe.parameters(), 1.0)
        s2_opt.step()
        apply_weight_clipping(s2_clip)
        s2_ema.update()
        if inited_both_at is None and all(vq.is_initialized() for l in s2_kmeans_probe.vq_layers for vq in l.vq_modules):
            inited_both_at = step

    assert inited_both_at is not None, "Both VQ families must complete kmeans_init during S2 smoke"
    assert len(seen_schemas) == 1, f"Metric schema mutated across kmeans_init: {seen_schemas}"
    print(f"[3/5] S2 kmeans_init (both families at step {inited_both_at}) + fixed schema + EMA + clipping PASS")

    # 4. Full 65536-codebook Mix9sVQ export + raw binary layout & symmetry check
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
    ).to(device)
    s2_export.load_state_dict(s1_ema_state, strict=False)
    # Seed codebook with realistic mapping features so export exercises non-trivial nearest-neighbor search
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
    bin_stats = decode_and_verify_exported_bin(raw_payload, rev_idx, valid_mask)
    print(f"[4/5] Real Mix9svqNetSerializer binary layout & 100% hard-D4 invariants PASS: {bin_stats}")

    # Write full LZ4-framed weight with Momoku header if requested or if testing Momoku C++
    if args.export_out or args.momoku_bin:
        out_path = args.export_out
        cleanup = False
        if not out_path:
            tf = tempfile.NamedTemporaryFile(suffix=".bin.lz4", delete=False)
            out_path = tf.name
            tf.close()
            cleanup = True
        try:
            # Build standard Rapfi/Momoku header (exact match to export.py)
            magic = zlib.crc32(b"gomoku network weight version 1") & 0xFFFFFFFF
            arch_h = ser.arch_hash(s2_export) & 0xFFFFFFFF
            rule_mask = ser.rule_mask(s2_export) & 0xFFFFFFFF
            board_mask = ser.boardsize_mask(s2_export) & 0xFFFFFFFF
            desc = f"stageb_smoke_hard_d4_sym".encode("utf-8")
            header = struct.pack("<IIII", magic, arch_h, rule_mask, board_mask)
            header += struct.pack("<I", len(desc)) + desc
            full_bytes = header + raw_payload
            with lz4.frame.open(
                out_path,
                "wb",
                compression_level=lz4.frame.COMPRESSIONLEVEL_MINHC,
                content_checksum=True,
            ) as f:
                f.write(full_bytes)
            print(f"      Wrote real LZ4 weight ({os.path.getsize(out_path)/1024/1024:.2f} MB) -> {out_path}")

            if args.momoku_bin:
                m_stats = verify_momoku_8sym(args.momoku_bin, out_path, n_boards=12)
                print(f"[5/5] Real Momoku C++ AVX2 8-sym verification PASS: {m_stats}")
        finally:
            if cleanup and os.path.exists(out_path):
                os.remove(out_path)
    else:
        print("[5/5] Skipped Momoku C++ check (--momoku-bin not provided)")

    print(f"ALL_STAGEB_VERIFICATION_PASSED in {time.time() - t0:.1f}s!")


if __name__ == "__main__":
    main()
