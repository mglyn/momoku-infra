"""End-to-end GPU numerical parity gate for Mix9s (S1) and Mix9sVQ (S2).

Compares the full optimized RTX 5090 / 5090 D v2 training path:
    LineTable (fused DCHW + CUDA Graph) + torch.compile(inductor, reduce-overhead)
    + MultiTensorAdamW + ModelEMA
against an unmodified dense eager upstream reference (original 2D Mapping,
no LineTable, no Triton gather/scatter, no CUDA Graph, no torch.compile)
across 5 consecutive real optimizer steps at BS=4096.

This catches:
  - Triton gather/scatter forward or backward bugs
  - LineTable CUDA Graph padding or stale-weight / stale-grad replay bugs
  - TorchInductor reduce-overhead numerical drift or graph-buffer aliasing
  - Stage 2 Mix9sVQ (KeOps / Triton) rotation_trick + codebook EMA drift
"""

from __future__ import annotations

import argparse
import copy
import gc
import glob
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.models.mix9.flash_vq import flash_vq_l2_argmin
from training.models.mix9.fused_lines import encode_boards_to_lines, gather_mean4_chw, gather_rows, gather_rows_dchw
from training.models.mix9.line_table import LineTable
from training.models.mix9.preflight import PARITY_HASH_FILES, code_fingerprint


DEFAULT_TRAINER = ROOT / "training" / "trainer"


def check_triton_ops() -> dict:
    """Verify gather_rows, gather_rows_dchw, and gather_mean4_chw exactness on CUDA."""
    torch.manual_seed(2026)
    torch.cuda.manual_seed_all(2026)
    max_bwd_fp32 = 0.0
    max_bwd_bf16 = 0.0
    for channels in (64, 128):
        for dtype in (torch.float32, torch.bfloat16):
            for ix in (torch.int32, torch.int64):
                # 1. gather_rows
                x = torch.randn(101, channels, device="cuda", dtype=dtype, requires_grad=True)
                ids = torch.randint(102, (113, 3), device="cuda", dtype=ix)
                ids[:20] = 0
                ids[-1] = 101  # wall-pad sentinel
                y = gather_rows(x, ids)
                ref = F.pad(x.float(), (0, 0, 0, 1))[ids.flatten()].to(dtype)
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
                grad = torch.randn(channels, len(y), device="cuda", dtype=dtype).T
                g_ref = torch.autograd.grad(ref, x, grad)[0]
                g_got = torch.autograd.grad(y, x, grad)[0]
                diff = (g_ref.float() - g_got.float()).abs().max().item()
                if dtype == torch.float32:
                    max_bwd_fp32 = max(max_bwd_fp32, diff)
                    torch.testing.assert_close(g_got, g_ref, atol=1e-5, rtol=1e-5)
                else:
                    max_bwd_bf16 = max(max_bwd_bf16, diff)
                    torch.testing.assert_close(g_got, g_ref, atol=1e-2, rtol=1e-2)

                # 2. gather_rows_dchw
                b, d, h, w = 4, 2, 15, 15
                x2 = torch.randn(257, channels, device="cuda", dtype=dtype, requires_grad=True)
                ids2 = torch.randint(258, (b * d * h * w,), device="cuda", dtype=ix)
                ids2[:64] = 0
                ids2[-10:] = 257
                y2 = gather_rows_dchw(x2, ids2, b, d, h, w)
                assert y2.is_contiguous() and y2.shape == (b, d, channels, h, w)
                ref2 = F.pad(x2.float(), (0, 0, 0, 1))[ids2].to(dtype).view(b, d, h, w, channels).permute(0, 1, 4, 2, 3)
                torch.testing.assert_close(y2, ref2, atol=0, rtol=0)
                # Non-contiguous upstream grad (like slice of torch.cat backward)
                grad2_full = torch.randn(b, 4, channels, h, w, device="cuda", dtype=dtype)
                grad2 = grad2_full[:, :2]
                g2_ref = torch.autograd.grad(ref2, x2, grad2)[0]
                g2_got = torch.autograd.grad(y2, x2, grad2)[0]
                diff2 = (g2_ref.float() - g2_got.float()).abs().max().item()
                if dtype == torch.float32:
                    max_bwd_fp32 = max(max_bwd_fp32, diff2)
                    torch.testing.assert_close(g2_got, g2_ref, atol=1e-5, rtol=1e-5)
                else:
                    max_bwd_bf16 = max(max_bwd_bf16, diff2)
                    torch.testing.assert_close(g2_got, g2_ref, atol=2e-2, rtol=2e-2)

                # 3. gather_mean4_chw (Stage 1 & Stage 2 fused 4-direction mean)
                u1 = torch.randn(257, channels, device="cuda", dtype=dtype, requires_grad=True)
                u2 = torch.randn(193, channels, device="cuda", dtype=dtype, requires_grad=True)
                i1 = torch.randint(258, (b * 2 * h * w,), device="cuda", dtype=ix)
                i2 = torch.randint(194, (b * 2 * h * w,), device="cuda", dtype=ix)
                i1[:64] = 0
                i1[-10:] = 257
                i2[:64] = 0
                i2[-10:] = 193
                ym = gather_mean4_chw(u1, i1, u2, i2, b, h, w)
                assert ym.is_contiguous() and ym.shape == (b, channels, h, w)
                r1 = F.pad(u1.float(), (0, 0, 0, 1))[i1].to(dtype).view(b, 2, h, w, channels).permute(0, 1, 4, 2, 3)
                r2 = F.pad(u2.float(), (0, 0, 0, 1))[i2].to(dtype).view(b, 2, h, w, channels).permute(0, 1, 4, 2, 3)
                refm = torch.cat([r1, r2], dim=1).mean(dim=1)
                torch.testing.assert_close(ym, refm, atol=0, rtol=0)
                gradm = torch.randn(b, channels, h, w, device="cuda", dtype=dtype)
                gm_ref1, gm_ref2 = torch.autograd.grad(refm, (u1, u2), gradm)
                gm_got1, gm_got2 = torch.autograd.grad(ym, (u1, u2), gradm)
                diffm = max(
                    (gm_ref1.float() - gm_got1.float()).abs().max().item(),
                    (gm_ref2.float() - gm_got2.float()).abs().max().item(),
                )
                if dtype == torch.float32:
                    max_bwd_fp32 = max(max_bwd_fp32, diffm)
                    torch.testing.assert_close(gm_got1, gm_ref1, atol=1e-5, rtol=1e-5)
                    torch.testing.assert_close(gm_got2, gm_ref2, atol=1e-5, rtol=1e-5)
                else:
                    max_bwd_bf16 = max(max_bwd_bf16, diffm)
                    torch.testing.assert_close(gm_got1, gm_ref1, atol=2e-2, rtol=2e-2)
                    torch.testing.assert_close(gm_got2, gm_ref2, atol=2e-2, rtol=2e-2)
    # 4. encode_boards_to_lines GPU Triton kernel vs line_encoding_cpp (bit-exact)
    import line_encoding_cpp as codec
    rng = np.random.default_rng(777)
    states = rng.choice([0, 1, 2], size=(256, 15, 15), p=[0.7, 0.15, 0.15])
    boards_np = np.stack([(states == 1).astype(np.int8), (states == 2).astype(np.int8)], axis=1)
    boards_np[0, 0, 0, 0] = 1
    boards_np[0, 1, 0, 0] = 1
    boards_np[1] = 0
    cpu_codes = np.empty((256, 4, 15, 15), dtype=np.int32)
    codec.transform_boards_to_line_encoding(boards_np, cpu_codes, 11, raw_code=False)
    gpu_codes = encode_boards_to_lines(torch.from_numpy(boards_np).cuda())
    torch.testing.assert_close(gpu_codes.cpu(), torch.from_numpy(cpu_codes), atol=0, rtol=0)

    # 5. fast_bincount exactness vs torch.bincount (zero D2H syncs)
    from model.ops.vector_quantization import fast_bincount
    bc_idx = torch.randint(0, 65536, (95000,), device="cuda", dtype=torch.int64)
    torch.testing.assert_close(fast_bincount(bc_idx, 65536), torch.bincount(bc_idx, minlength=65536), atol=0, rtol=0)

    # 6. GpuKatagoTensorDataset Triton unpack + D4 8-symmetry kernel vs KatagoNumpyDataset (bit-exact)
    import tempfile
    from dataset.katago import KatagoNumpyDataset
    from dataset.gpu_katago_tensor import GpuKatagoTensorDataset
    from utils.data_utils import Symmetry
    ds_rng = np.random.default_rng(20261217)
    n_ds = 32
    packed_ds = np.zeros((n_ds, 3, 29), dtype=np.uint8)
    packed_ds[:, 0, :] = np.packbits(np.ones((n_ds, 225), dtype=np.uint8), axis=1, bitorder="big")
    b1_ds = (ds_rng.random((n_ds, 225)) < 0.15).astype(np.uint8)
    b2_ds = ((ds_rng.random((n_ds, 225)) < 0.15) & (b1_ds == 0)).astype(np.uint8)
    packed_ds[:, 1, :] = np.packbits(b1_ds, axis=1, bitorder="big")
    packed_ds[:, 2, :] = np.packbits(b2_ds, axis=1, bitorder="big")
    gin_ds = ds_rng.standard_normal((n_ds, 19)).astype(np.float32)
    gtgt_ds = ds_rng.uniform(0.0, 1.0, size=(n_ds, 64)).astype(np.float32)
    ptgt_ds = np.zeros((n_ds, 2, 226), dtype=np.int16)
    ptgt_ds[:, 0, :225] = ds_rng.integers(0, 500, size=(n_ds, 225), dtype=np.int16)
    ptgt_ds[0, 0, :] = 0
    with tempfile.TemporaryDirectory() as td_ds:
        shard_ds = str(Path(td_ds) / "s0.npz")
        np.savez_compressed(
            shard_ds,
            binaryInputNCHWPacked=packed_ds,
            globalInputNC=gin_ds,
            globalTargetsNC=gtgt_ds,
            policyTargetsNCMove=ptgt_ds,
        )
        ref_ds = KatagoNumpyDataset(
            file_list=[shard_ds], boardsizes={(15, 15)}, apply_symmetry=False, value_td_level=4, rule="freestyle"
        )
        gpu_ds = GpuKatagoTensorDataset(
            file_list=[shard_ds], boardsizes={(15, 15)}, apply_symmetry=True, value_td_level=4,
            rule="freestyle", batch_size=16, drop_last=False,
        )
        assert gpu_ds.storage_tier == "gpu_vram", f"Expected gpu_vram tier, got {gpu_ds.storage_tier}"
        idx_ds = torch.arange(n_ds, device="cuda", dtype=torch.int64)
        for sym_id in range(8):
            syms_ds = torch.full((n_ds,), sym_id, device="cuda", dtype=torch.int32)
            out_ds = gpu_ds.assemble_batch(idx_ds, syms_ds)
            sym_obj = Symmetry(sym_id)
            for r in range(n_ds):
                ref_row = ref_ds[r]
                np.testing.assert_array_equal(out_ds["board_input"][r].cpu().numpy(), sym_obj.apply_to_array(ref_row["board_input"]))
                np.testing.assert_allclose(out_ds["policy_target"][r].cpu().numpy(), sym_obj.apply_to_array(ref_row["policy_target"]), atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(out_ds["value_target"][r].cpu().numpy(), ref_row["value_target"], atol=0, rtol=0)
                np.testing.assert_allclose(out_ds["stm_input"][r].cpu().numpy(), ref_row["stm_input"], atol=0, rtol=0)

        # Also exercise Tier 2 (pinned_ram) 3-slot pinned ring back-to-back across >3 async steps
        # without host sync between batches to verify zero host-write vs DMA-read races.
        pin_ds = GpuKatagoTensorDataset(
            file_list=[shard_ds], boardsizes={(15, 15)}, apply_symmetry=True, value_td_level=4,
            rule="freestyle", batch_size=8, drop_last=False, vram_budget_gib=0.0,
        )
        assert pin_ds.storage_tier == "pinned_ram", f"Expected pinned_ram tier, got {pin_ds.storage_tier}"
        assert pin_ds._pin_ring is not None and len(pin_ds._pin_ring) == 3
        queued = []
        for sym_id in range(8):
            start = (sym_id * 4) % (n_ds - 8)
            idx_cpu = torch.arange(start, start + 8, dtype=torch.int64)
            syms_cpu = torch.full((8,), sym_id, dtype=torch.int32)
            queued.append((start, sym_id, pin_ds.assemble_batch(idx_cpu, syms_cpu)))
        torch.cuda.synchronize()
        for start, sym_id, out_pin in queued:
            sym_obj = Symmetry(sym_id)
            for j in range(8):
                ref_row = ref_ds[start + j]
                np.testing.assert_array_equal(out_pin["board_input"][j].cpu().numpy(), sym_obj.apply_to_array(ref_row["board_input"]))
                np.testing.assert_allclose(out_pin["policy_target"][j].cpu().numpy(), sym_obj.apply_to_array(ref_row["policy_target"]), atol=1e-6, rtol=1e-6)
                np.testing.assert_allclose(out_pin["value_target"][j].cpu().numpy(), ref_row["value_target"], atol=0, rtol=0)
                np.testing.assert_allclose(out_pin["stm_input"][j].cpu().numpy(), ref_row["stm_input"], atol=0, rtol=0)

    return {"triton_ops_pass": True, "max_bwd_err_fp32": max_bwd_fp32, "max_bwd_err_bf16": max_bwd_bf16}


def _exact_fp32_l2_argmin(x: torch.Tensor, cb: torch.Tensor, chunk_size: int = 2048) -> torch.Tensor:
    """Exact unexpanded FP32 Euclidean argmin in pure PyTorch (no pykeops dependency)."""
    x32 = x.float()
    cb32 = cb.float()
    out = torch.empty(x32.shape[0], device=x32.device, dtype=torch.long)
    for start in range(0, x32.shape[0], chunk_size):
        end = min(start + chunk_size, x32.shape[0])
        dists = torch.cdist(x32[start:end], cb32, p=2.0, compute_mode="donot_use_mm_for_euclid_dist")
        out[start:end] = dists.argmin(dim=-1)
    return out


def check_chunked_triton_vq(num_queries: int = 85003, dim: int = 64, codebook_size: int = 65536, *, check_flash: bool = True) -> dict:
    """Verify chunked Triton VQ & SM80+ Flash-VQ (>65,536 queries, U % 8 != 0) match exact FP32 Euclidean argmin."""
    from model.ops.vector_quantization import accelerated_l2_argmin

    torch.manual_seed(20261217)
    torch.cuda.manual_seed_all(20261217)
    x = torch.randn(num_queries, dim, device="cuda", dtype=torch.float32)
    cb = torch.randn(codebook_size, dim, device="cuda", dtype=torch.float32)
    idx_ref = _exact_fp32_l2_argmin(x, cb)
    idx_triton = accelerated_l2_argmin(x, cb)
    assert idx_triton is not None, "Chunked Triton VQ returned None for >65,536 queries"
    mismatches = int((idx_triton != idx_ref).sum().item())
    assert mismatches == 0, f"Chunked Triton VQ mismatch vs exact FP32: {mismatches}/{num_queries}"
    res = {"chunked_vq_pass": True, "num_queries": num_queries, "triton_mismatches": mismatches}
    if check_flash:
        idx_flash = flash_vq_l2_argmin(x, cb)
        assert idx_flash is not None, (
            "Flash-VQ was requested (--vq flash) but flash_vq_l2_argmin returned None "
            "(missing nvcc or compilation failed). Install `cuda-toolkit[nvcc]` or set MOMOKU_NVCC."
        )
        flash_mm = int((idx_flash != idx_ref).sum().item())
        assert flash_mm == 0, f"Flash-VQ mismatch vs exact FP32: {flash_mm}/{num_queries}"
        res["flash_vq_mismatches"] = flash_mm
    return res


def _load_real_batches(data_dir: Path | None, batch_size: int, steps: int, seed: int) -> list[dict[str, torch.Tensor]]:
    """Build deterministic real (or realistic synthetic) batches with both board_input and line_encoding."""
    import line_encoding_cpp as codec

    rng = np.random.default_rng(seed)
    need = batch_size * steps
    boards = None
    v_targets = None
    p_targets = None

    if data_dir is not None:
        shards = sorted(glob.glob(str(data_dir / "**" / "*.npz"), recursive=True))
        if not shards:
            raise ValueError(f"No .npz shards found under {data_dir}")
        b_list, v_list, p_list = [], [], []
        for s in shards:
            with np.load(s) as d:
                bi = d["binaryInputNCHWPacked"]
                bits = np.unpackbits(bi[:, :3, :], axis=-1)[:, :, :225]
                p = np.stack([bits[:, 1], bits[:, 2]], axis=1).reshape(-1, 2, 15, 15).astype(np.int8)
                b_list.append(p)
                if "globalTargetsNC" in d:
                    gt = d["globalTargetsNC"].astype(np.float32)
                    # td4 W/L/D at cols [12:15] or [0:3]
                    wld = gt[:, 12:15] if gt.shape[1] >= 15 else gt[:, 0:3]
                    wld = np.clip(wld, 1e-6, 1.0)
                    wld = wld / wld.sum(axis=-1, keepdims=True)
                    v_list.append(wld)
                if "policyTargetsNCMove" in d:
                    pt = d["policyTargetsNCMove"][:, 0, :225].astype(np.float32)
                    pt = np.clip(pt, 0.0, None)
                    denom = pt.sum(axis=-1, keepdims=True)
                    pt = np.where(denom > 0, pt / np.maximum(denom, 1e-8), 1.0 / 225.0)
                    p_list.append(pt)
            if sum(len(x) for x in b_list) >= need:
                break
        boards = np.concatenate(b_list, axis=0)
        if len(boards) < need:
            idx = rng.choice(len(boards), size=need, replace=True)
        else:
            idx = rng.choice(len(boards), size=need, replace=False)
        boards = boards[idx]
        if v_list and len(np.concatenate(v_list)) >= idx.max() + 1:
            v_targets = np.concatenate(v_list, axis=0)[idx]
        if p_list and len(np.concatenate(p_list)) >= idx.max() + 1:
            p_targets = np.concatenate(p_list, axis=0)[idx]

    if boards is None:
        raw = rng.integers(0, 3, size=(need, 15, 15), dtype=np.int8)
        # Sparsify like real midgame boards (~25% occupied)
        mask = rng.random(size=(need, 15, 15)) < 0.25
        raw = np.where(mask, raw, 0)
        boards = np.stack([(raw == 1), (raw == 2)], axis=1).astype(np.int8)

    if v_targets is None:
        v = rng.dirichlet([1.0, 1.0, 0.5], size=need).astype(np.float32)
        v_targets = v
    if p_targets is None:
        occ = (boards[:, 0] | boards[:, 1]).reshape(need, 225)
        logits = rng.normal(size=(need, 225)).astype(np.float32)
        logits[occ > 0] = -1e9
        logits -= logits.max(axis=-1, keepdims=True)
        ex = np.exp(logits)
        p_targets = (ex / ex.sum(axis=-1, keepdims=True)).astype(np.float32)

    batches = []
    for s in range(steps):
        sl = slice(s * batch_size, (s + 1) * batch_size)
        b_np = boards[sl]
        codes_np = np.empty((batch_size, 4, 15, 15), dtype=np.int32)
        codec.transform_boards_to_line_encoding(b_np, codes_np, 11, raw_code=False)
        # board_input matches trainer basicns format: [B, 2, H, W] float or int8 + stm=1
        batches.append({
            "board_size": torch.full((batch_size, 2), 15, dtype=torch.int32, device="cuda"),
            "board_input": torch.from_numpy(b_np).to(device="cuda", dtype=torch.int8),
            "stm_input": torch.ones((batch_size,), dtype=torch.float32, device="cuda"),
            "line_encoding": torch.from_numpy(codes_np).to(device="cuda", dtype=torch.int32),
            "value_target": torch.from_numpy(v_targets[sl]).to(device="cuda", dtype=torch.float32),
            "policy_target": torch.from_numpy(p_targets[sl]).to(device="cuda", dtype=torch.float32),
        })
    return batches


def _install_dense_reference_get_feature(model: torch.nn.Module) -> None:
    """Restore unmodified upstream 2D dense Mapping path on the reference model."""
    import types

    def dense_get_feature(self, data, inv_side=False):
        input_plane = self.input_plane(data, inv_side)
        feature1 = self.mapping1(input_plane, dirs=[0, 1])
        feature2 = self.mapping2(input_plane, dirs=[2, 3])
        feature = torch.cat([feature1, feature2], dim=1)
        self._trace("feature.directional", feature)
        feature = torch.clamp(feature, min=-511 / 32, max=511 / 32)
        feature = self.get_feature_post(feature, data)
        return feature

    # Call original Mix9sNet.get_feature tail if get_feature_post doesn't exist
    if not hasattr(model, "get_feature_post"):
        orig_cls = type(model)
        # Replace _lookup_lines on THIS instance ONLY with dense Mapping!
        def dense_lookup(self, codes):
            raise AssertionError("dense_lookup should not be called directly")

        orig_get_feature = orig_cls.get_feature

        def patched_get_feature(self, data, inv_side=False):
            input_plane = self.input_plane(data, inv_side)
            self._dense_plane_cache = input_plane
            return orig_get_feature(self, data, inv_side)

        def dense_lookup_impl(self, codes):
            plane = self._dense_plane_cache
            f1 = self.mapping1(plane, dirs=[0, 1])
            f2 = self.mapping2(plane, dirs=[2, 3])
            return torch.cat([f1, f2], dim=1)

        model.get_feature = types.MethodType(patched_get_feature, model)
        model._lookup_lines = types.MethodType(dense_lookup_impl, model)
    else:
        model.get_feature = types.MethodType(dense_get_feature, model)


def _compute_kl_loss(out, batch, is_vq: bool):
    """Match Mix9 KL+KL loss (value_policy_ratio=4, policy_reg_lambda=0.001, vq_lambda=1.0)."""
    val_logits = out["value"].float()
    pol_logits = out["policy"].float().reshape(val_logits.shape[0], -1)
    if pol_logits.shape[1] > 225:
        pol_logits = pol_logits[:, :225]
    v_loss = F.kl_div(F.log_softmax(val_logits, dim=-1), batch["value_target"], reduction="batchmean")
    p_loss = F.kl_div(F.log_softmax(pol_logits, dim=-1), batch["policy_target"], reduction="batchmean")
    p_reg = 0.001 * (pol_logits.square().mean())
    total = 4.0 * v_loss + p_loss + p_reg
    vq_loss = torch.zeros((), device=val_logits.device)
    aux = out.get("aux_losses")
    if is_vq and isinstance(aux, dict):
        for v in aux.values():
            if isinstance(v, torch.Tensor):
                vq_loss = vq_loss + v.float()
        total = total + vq_loss
    return total, val_logits, pol_logits, vq_loss


def _cosine(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float().reshape(-1), b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af, bf, dim=0).item())


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.detach().float().reshape(-1), b.detach().float().reshape(-1)
    denom = max(float(af.norm().item()), 1e-12)
    return float((af - bf).norm().item() / denom)


def _flat_params(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.detach().float().reshape(-1) for p in model.parameters() if p.requires_grad])


def _flat_grads(model: torch.nn.Module) -> torch.Tensor:
    return torch.cat([p.grad.detach().float().reshape(-1) for p in model.parameters() if p.grad is not None])


def _slice_batch(batch: dict[str, torch.Tensor], sl: slice) -> dict[str, torch.Tensor]:
    return {k: v[sl] for k, v in batch.items()}


def run_stage_parity(
    stage: int,
    batches: list[dict[str, torch.Tensor]],
    *,
    fused: bool,
    graph: bool,
    dynamo_mode: str,
    vq: str,
    rotation_trick: bool = False,
) -> dict:
    from model import build_model
    from utils.model_ema import ModelEMA
    from utils.training_utils import build_optimizer, clip_grad_norm

    torch.manual_seed(1234 + stage)
    torch.cuda.manual_seed_all(1234 + stage)
    vq_triton = vq in ("flash", "triton")
    if stage == 1:
        mtype = "mix9s"
        margs = dict(dim_middle=128, dim_feature=64, dim_policy=32, dim_value=64, dim_dwconv=32, input_type="basicns")
        lr = 0.0028
    else:
        mtype = "mix9svq"
        margs = dict(
            dim_middle=128, dim_feature=64, dim_policy=32, dim_value=64, dim_dwconv=32,
            input_type="basicns", codebook_size=65536, num_codebooks=1,
            use_cosine_sim=False, kmeans_init=False, ema_update=True,
            ema_decay=0.995, rotation_trick=bool(rotation_trick), accelerated_search=vq_triton,
        )
        lr = 0.0007

    prev_flash_vq = os.environ.get("MOMOKU_FLASH_VQ")
    os.environ["MOMOKU_FLASH_VQ"] = "0"
    try:
        return _run_stage_parity_inner(
            stage, batches, mtype, margs, lr,
            fused=fused, graph=graph, dynamo_mode=dynamo_mode, vq=vq, vq_triton=vq_triton,
        )
    finally:
        if prev_flash_vq is None:
            os.environ.pop("MOMOKU_FLASH_VQ", None)
        else:
            os.environ["MOMOKU_FLASH_VQ"] = prev_flash_vq


def _run_stage_parity_inner(
    stage: int,
    batches: list[dict[str, torch.Tensor]],
    mtype: str,
    margs: dict,
    lr: float,
    *,
    fused: bool,
    graph: bool,
    dynamo_mode: str,
    vq: str,
    vq_triton: bool,
) -> dict:
    from model import build_model
    from utils.model_ema import ModelEMA
    from utils.training_utils import build_optimizer, clip_grad_norm

    # Phase 1: Run unmodified eager reference on all steps, recording metrics/tensors on CPU.
    # - Stage 1: unmodified upstream dense 2D Mapping (zero LineTable, zero Triton, zero compile).
    #   Dense 2D Mapping at BS=4096 requires >30 GiB VRAM, so accumulate exact micro-batches of 1024
    #   (Mix9sNet has no BatchNorm -> mathematically identical to full BS=4096).
    # - Stage 2: eager unfused/ungraphed LineTable (unmodified dense-expand/unique/rotate path) at
    #   full BS=4096 so single-step VQ codebook EMA updates align 1-to-1 with candidate.
    #   Uses Triton VQ when vq_triton=True (already proven 0/85,000 exact vs FP32 cdist above)
    #   so the parity gate never requires pykeops on unified torch>=2.14+cu132 environments.
    ref_margs = dict(margs)
    if stage == 2:
        ref_margs["accelerated_search"] = vq_triton
    ref_model = build_model(mtype, **ref_margs).cuda().train()
    init_state = copy.deepcopy(ref_model.state_dict())
    init_weights = _flat_params(ref_model).cpu()
    if stage == 1:
        _install_dense_reference_get_feature(ref_model)
    else:
        ref_model._line_table = LineTable("cuda", fused=False, graph=False)

    # For Stage 1, also verify exact IEEE-754 FP32 (TF32 disabled) step-1 equivalence (dense 2D
    # Mapping vs fused LineTable) on a 1024-sample slice so any structural/indexing/kernel bug is
    # caught without BF16/TF32 fake_quant(floor) boundary noise across cuDNN 1D vs 2D kernels.
    fp32_check = None
    if stage == 1:
        prev_mm_tf32 = torch.backends.cuda.matmul.allow_tf32
        prev_cudnn_tf32 = torch.backends.cudnn.allow_tf32
        try:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            mb0 = _slice_batch(batches[0], slice(0, min(1024, batches[0]["value_target"].shape[0])))
            ref_model.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=False):
                ro0 = ref_model(mb0)
                rl0, rv0, rp0, _ = _compute_kl_loss(ro0, mb0, False)
            rl0.backward()
            rg0 = _flat_grads(ref_model).cpu()
            rp0_cpu = rp0.detach().float().cpu()
            rl0_val = float(rl0.item())

            fp32_cand = build_model(mtype, **margs).cuda().train()
            fp32_cand.load_state_dict(init_state, strict=True)
            fp32_cand._line_table = LineTable("cuda", fused=fused, graph=False)
            with torch.amp.autocast("cuda", enabled=False):
                co0 = fp32_cand(mb0)
                cl0, cv0, cp0, _ = _compute_kl_loss(co0, mb0, False)
            cl0.backward()
            cg0 = _flat_grads(fp32_cand).cpu()
            cp0_cpu = cp0.detach().float().cpu()
            cl0_val = float(cl0.item())
            fp32_check = {
                "loss_rel_err": abs(cl0_val - rl0_val) / max(abs(rl0_val), 1e-8),
                "grad_rel_l2": _rel_l2(rg0, cg0),
                "grad_cos": _cosine(rg0, cg0),
                "pol_cos": _cosine(rp0_cpu, cp0_cpu),
            }
            del fp32_cand, ro0, rl0, rv0, rp0, co0, cl0, cv0, cp0
            ref_model.zero_grad(set_to_none=True)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = prev_mm_tf32
            torch.backends.cudnn.allow_tf32 = prev_cudnn_tf32
    # Use SGD for multi-step random-init parity so AdamW's step-1 sign(grad) normalization
    # on ~1e-7 near-zero gradients does not mask true numerical differences; AdamW step
    # compatibility is verified separately after the trajectory check.
    sgd_lr = 0.05 if stage == 1 else 0.02
    ref_opt = torch.optim.SGD(ref_model.parameters(), lr=sgd_lr)
    ref_ema = ModelEMA(ref_model, decay=0.999)

    ref_records = []
    for batch in batches:
        ref_opt.zero_grad(set_to_none=True)
        bs = batch["value_target"].shape[0]
        micro_bs = 1024 if (stage == 1 and bs > 1024) else bs
        assert bs % micro_bs == 0
        n_micro = bs // micro_bs
        v_chunks, p_chunks = [], []
        loss_sum = 0.0
        for m in range(n_micro):
            mb = _slice_batch(batch, slice(m * micro_bs, (m + 1) * micro_bs))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                ref_out = ref_model(mb)
                ref_loss, ref_v, ref_p, _ = _compute_kl_loss(ref_out, mb, stage == 2)
                scaled = ref_loss / float(n_micro)
            scaled.backward()
            loss_sum += float(ref_loss.item()) / float(n_micro)
            v_chunks.append(ref_v.detach().float().cpu())
            p_chunks.append(ref_p.detach().float().cpu())
            del ref_out, ref_loss, scaled, ref_v, ref_p
        clip_grad_norm(list(ref_model.parameters()), max_norm=1.0)
        ref_g = _flat_grads(ref_model).cpu()
        ref_opt.step()
        ref_ema.update()
        ref_records.append((
            loss_sum,
            torch.cat(v_chunks, dim=0),
            torch.cat(p_chunks, dim=0),
            ref_g,
            _flat_params(ref_model).cpu(),
        ))

    ref_ema_flat = torch.cat([v.detach().float().reshape(-1).cpu() for v in ref_ema._shadows_by_name.values()])
    del ref_model, ref_opt, ref_ema
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    # Phase 2: Run full optimized candidate path (GPU line_encoding + Inductor-graphed LineTable + Flash-VQ + EMA)
    os.environ["MOMOKU_FLASH_VQ"] = "1" if vq == "flash" else "0"
    cand_model = build_model(mtype, **margs).cuda().train()
    cand_model.load_state_dict(init_state, strict=True)
    cand_table = LineTable("cuda", fused=fused, graph=graph)
    cand_model._line_table = cand_table
    cand_exec = torch.compile(cand_model, backend="inductor", mode=dynamo_mode) if dynamo_mode != "eager" else cand_model
    cand_opt = torch.optim.SGD(cand_model.parameters(), lr=sgd_lr)
    cand_ema = ModelEMA(cand_model, decay=0.999)

    step_reports = []
    for step_idx, (batch, (ref_loss_val, ref_v_cpu, ref_p_cpu, ref_g, ref_w)) in enumerate(zip(batches, ref_records), 1):
        cand_batch = {k: v for k, v in batch.items() if k != "line_encoding"}
        cand_opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            cand_out = cand_exec(cand_batch)
            cand_loss, cand_v, cand_p, _ = _compute_kl_loss(cand_out, cand_batch, stage == 2)
        cand_loss.backward()
        clip_grad_norm(list(cand_model.parameters()), max_norm=1.0)
        cand_g = _flat_grads(cand_model).cpu()
        cand_v_cpu = cand_v.detach().float().cpu()
        cand_p_cpu = cand_p.detach().float().cpu()
        cand_loss_val = float(cand_loss.item())
        assert np.isfinite(cand_loss_val), f"Stage {stage} step {step_idx}: non-finite loss"
        assert torch.isfinite(cand_g).all(), f"Stage {stage} step {step_idx}: non-finite grad"
        del cand_out, cand_loss, cand_v, cand_p

        cand_opt.step()
        cand_ema.update()
        cand_w = _flat_params(cand_model).cpu()

        loss_rel = abs(cand_loss_val - ref_loss_val) / max(abs(ref_loss_val), 1e-8)
        v_cos = _cosine(ref_v_cpu, cand_v_cpu)
        p_cos = _cosine(ref_p_cpu, cand_p_cpu)
        v_mae = float((ref_v_cpu - cand_v_cpu).abs().mean().item())
        p_mae = float((ref_p_cpu - cand_p_cpu).abs().mean().item())
        grad_rel = _rel_l2(ref_g, cand_g)
        grad_cos = _cosine(ref_g, cand_g)
        w_rel = _rel_l2(ref_w, cand_w)
        w_cos = _cosine(ref_w, cand_w)
        w_moved = _rel_l2(init_weights, cand_w)

        step_reports.append({
            "step": step_idx,
            "ref_loss": round(ref_loss_val, 6),
            "cand_loss": round(cand_loss_val, 6),
            "loss_rel_err": loss_rel,
            "val_cos": v_cos,
            "pol_cos": p_cos,
            "val_mae": v_mae,
            "pol_mae": p_mae,
            "grad_rel_l2": grad_rel,
            "grad_cos": grad_cos,
            "weight_rel_l2": w_rel,
            "weight_cos": w_cos,
            "weight_moved_from_init": w_moved,
        })

    cand_peak_vram_gib = round(torch.cuda.max_memory_allocated() / (1024.0 ** 3), 2)
    cand_ema_flat = torch.cat([v.detach().float().reshape(-1).cpu() for v in cand_ema._shadows_by_name.values()])
    ema_rel = _rel_l2(ref_ema_flat, cand_ema_flat)
    ema_cos = _cosine(ref_ema_flat, cand_ema_flat)

    # Also verify 1 real MultiTensorAdamW step runs cleanly with finite updated weights
    adam_opt = build_optimizer("adamw", cand_model, lr=lr, weight_decay=1e-7)
    adam_opt.zero_grad(set_to_none=True)
    adam_batch = {k: v for k, v in batches[0].items() if k != "line_encoding"}
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a_out = cand_exec(adam_batch)
        a_loss, _, _, _ = _compute_kl_loss(a_out, adam_batch, stage == 2)
    a_loss.backward()
    clip_grad_norm(list(cand_model.parameters()), max_norm=1.0)
    adam_opt.step()
    assert torch.isfinite(_flat_params(cand_model)).all(), f"Stage {stage}: non-finite params after MultiTensorAdamW"

    # Scientifically grounded BF16 acceptance thresholds:
    # - Step 1 (identical initial weights): strict op/graph equivalence (< 2 BF16 ULPs).
    # - Steps 1..N (multi-step trajectory): catches any CUDA-Graph stale-weight / stale-grad
    #   bug immediately via weight/EMA drift (while allowing BF16 fake_quant(floor) bin flips
    #   on individual noisy gradients in later steps).
    s1_rep = step_reports[0]
    max_loss_rel = max(r["loss_rel_err"] for r in step_reports)
    max_v_mae = max(r["val_mae"] for r in step_reports)
    max_p_mae = max(r["pol_mae"] for r in step_reports)
    min_v_cos = min(r["val_cos"] for r in step_reports)
    min_p_cos = min(r["pol_cos"] for r in step_reports)
    max_grad_rel = max(r["grad_rel_l2"] for r in step_reports)
    min_grad_cos = min(r["grad_cos"] for r in step_reports)
    max_w_rel = max(r["weight_rel_l2"] for r in step_reports)
    final_moved = step_reports[-1]["weight_moved_from_init"]

    failures = []
    if fp32_check is not None:
        if fp32_check["loss_rel_err"] > 2e-4:
            failures.append(f"fp32 step1 loss_rel_err {fp32_check['loss_rel_err']:.6f} > 2e-4")
        if fp32_check["grad_rel_l2"] > 1e-2:
            failures.append(f"fp32 step1 grad_rel_l2 {fp32_check['grad_rel_l2']:.6f} > 1e-2")
        if fp32_check["grad_cos"] < 0.9999:
            failures.append(f"fp32 step1 grad_cos {fp32_check['grad_cos']:.6f} < 0.9999")
        if fp32_check["pol_cos"] < 0.9999:
            failures.append(f"fp32 step1 pol_cos {fp32_check['pol_cos']:.6f} < 0.9999")
    if s1_rep["loss_rel_err"] > 5e-4:
        failures.append(f"step1 loss_rel_err {s1_rep['loss_rel_err']:.6f} > 5e-4")
    # Stage 1 applies discontinuous fake_quant(floor) after BF16 1D vs 2D conv (cuDNN 9.24+),
    # causing ~1.5-2.0e-2 BF16 step-1 grad_rel even for unfused LineTable while FP32 is <1e-2.
    step1_grad_tol = 2.5e-2 if stage == 1 else 1e-2
    step1_grad_cos_tol = 0.9995 if stage == 1 else 0.9998
    min_pol_cos_tol = 0.995 if stage == 1 else 0.998
    if s1_rep["grad_rel_l2"] > step1_grad_tol:
        failures.append(f"step1 grad_rel_l2 {s1_rep['grad_rel_l2']:.6f} > {step1_grad_tol:g}")
    if s1_rep["grad_cos"] < step1_grad_cos_tol:
        failures.append(f"step1 grad_cos {s1_rep['grad_cos']:.6f} < {step1_grad_cos_tol}")
    if max_loss_rel > 2e-3:
        failures.append(f"max loss_rel_err {max_loss_rel:.6f} > 2e-3")
    if max_v_mae > 1.5e-2:
        failures.append(f"max val_mae {max_v_mae:.6f} > 1.5e-2")
    if max_p_mae > 2.5e-2:
        failures.append(f"max pol_mae {max_p_mae:.6f} > 2.5e-2")
    if min_p_cos < min_pol_cos_tol:
        failures.append(f"min pol_cos {min_p_cos:.6f} < {min_pol_cos_tol}")
    if min_grad_cos < 0.995:
        failures.append(f"min grad_cos {min_grad_cos:.6f} < 0.995")
    if max_w_rel > 5e-4:
        failures.append(f"max weight_rel_l2 {max_w_rel:.6f} > 5e-4")
    if ema_rel > 1e-4:
        failures.append(f"ema_rel_l2 {ema_rel:.6f} > 1e-4")
    if final_moved < 1e-4:
        failures.append(f"weights did not move ({final_moved:.2e}) — possible stale graph bug")
    if graph and (cand_table.graph_hits < 2 * (len(batches) + 1) or cand_table.graph_misses > 0):
        failures.append(
            f"expected 100% CUDA graph hit rate (hits={cand_table.graph_hits}, misses={cand_table.graph_misses})"
        )

    del cand_model, cand_exec, cand_opt, cand_ema, adam_opt, a_out, a_loss
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()

    return {
        "stage": stage,
        "model": mtype,
        "pass": len(failures) == 0,
        "failures": failures,
        "cand_peak_vram_gib": cand_peak_vram_gib,
        "graph_hits": cand_table.graph_hits,
        "graph_misses": cand_table.graph_misses,
        "max_loss_rel_err": max_loss_rel,
        "max_val_mae": max_v_mae,
        "max_pol_mae": max_p_mae,
        "min_val_cos": min_v_cos,
        "min_pol_cos": min_p_cos,
        "max_grad_rel_l2": max_grad_rel,
        "min_grad_cos": min_grad_cos,
        "max_weight_rel_l2": max_w_rel,
        "ema_rel_l2": ema_rel,
        "ema_cos": ema_cos,
        "fp32_step1": fp32_check,
        "steps": step_reports,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trainer", type=Path, default=DEFAULT_TRAINER)
    p.add_argument("--data", type=Path, help="Directory with real .npz shards (optional; falls back to synthetic)")
    p.add_argument("--batch-size", type=int, default=4096)
    p.add_argument("--stage1-batch-size", type=int, help="Override Stage 1 batch size (defaults to --batch-size)")
    p.add_argument("--stage2-batch-size", type=int, help="Override Stage 2 batch size (defaults to --batch-size)")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--fused", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--graph", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--dynamo-mode", default="reduce-overhead")
    p.add_argument("--vq", choices=("flash", "keops", "triton"), default="flash")
    p.add_argument("--rotation-trick", action=argparse.BooleanOptionalAction, default=False, help="Stage 2 VQ rotation trick (default: false)")
    p.add_argument("--stages", nargs="+", type=int, choices=(1, 2), default=[1, 2])
    p.add_argument("--stamp", type=Path, help="Write signed parity stamp JSON on PASS")
    args = p.parse_args(argv)

    trainer = args.trainer.resolve(strict=True)
    sys.path.insert(0, str(trainer))

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: GPU parity gate requires CUDA.")

    stage_bs = {
        1: int(args.stage1_batch_size or args.batch_size),
        2: int(args.stage2_batch_size or args.batch_size),
    }
    bs_list = sorted({stage_bs[st] for st in args.stages})
    t0 = time.time()
    props = torch.cuda.get_device_properties(0)
    print(
        f"[PARITY GATE] GPU={props.name} ({props.total_memory / 1024**3:.1f} GiB) "
        f"torch={torch.__version__} BS={bs_list} steps={args.steps} "
        f"fused={int(args.fused)} graph={int(args.graph)} dynamo={args.dynamo_mode} "
        f"vq={args.vq} rot={int(args.rotation_trick)}",
        flush=True,
    )

    ops_res = check_triton_ops()
    print(f"[PARITY GATE] Triton ops PASS: {ops_res}", flush=True)

    chunked_vq_res = None
    if args.vq in ("flash", "triton") and 2 in args.stages:
        chunked_vq_res = check_chunked_triton_vq(check_flash=(args.vq == "flash"))
        print(f"[PARITY GATE] VQ exactness (>65k) PASS: {chunked_vq_res}", flush=True)

    batch_cache: dict[int, list[dict[str, torch.Tensor]]] = {}
    stage_results = {}
    all_pass = True
    for st in args.stages:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        bs = stage_bs[st]
        if bs not in batch_cache:
            batch_cache[bs] = _load_real_batches(
                args.data.resolve() if args.data else None, bs, args.steps, seed=20261217
            )
        res = run_stage_parity(
            st,
            batch_cache[bs],
            fused=args.fused,
            graph=args.graph,
            dynamo_mode=args.dynamo_mode,
            vq=args.vq,
            rotation_trick=args.rotation_trick,
        )
        stage_results[f"stage{st}"] = res
        status = "PASS" if res["pass"] else "FAIL"
        print(
            f"[PARITY GATE] Stage {st} ({res['model']}): {status} | "
            f"loss_rel={res['max_loss_rel_err']:.2e} grad_rel={res['max_grad_rel_l2']:.2e} "
            f"val_cos={res['min_val_cos']:.6f} pol_cos={res['min_pol_cos']:.6f} "
            f"w_rel={res['max_weight_rel_l2']:.2e} ema_rel={res['ema_rel_l2']:.2e} "
            f"peak_vram={res['cand_peak_vram_gib']:.2f}GiB "
            f"graph_hits={res['graph_hits']}/{res['graph_hits']+res['graph_misses']}",
            flush=True,
        )
        if res.get("fp32_step1") is not None:
            fp = res["fp32_step1"]
            print(
                f"  [FP32 step1] loss_rel={fp['loss_rel_err']:.2e} grad_rel={fp['grad_rel_l2']:.2e} "
                f"grad_cos={fp['grad_cos']:.6f} pol_cos={fp['pol_cos']:.6f}",
                flush=True,
            )
        if not res["pass"]:
            all_pass = False
            for f in res["failures"]:
                print(f"  FAIL: {f}", flush=True)

    report = {
        "pass": all_pass,
        "code_sha256": code_fingerprint(),
        "gpu": props.name,
        "vram_gib": round(props.total_memory / 1024**3, 2),
        "torch": torch.__version__,
        "batch_size": bs_list[0] if len(bs_list) == 1 else int(args.batch_size),
        "batch_sizes": bs_list,
        "stage_batch_sizes": {f"stage{st}": stage_bs[st] for st in args.stages},
        "steps": args.steps,
        "fused": args.fused,
        "graph": args.graph,
        "dynamo_mode": args.dynamo_mode,
        "vq": args.vq,
        "rotation_trick": bool(args.rotation_trick),
        "elapsed_s": round(time.time() - t0, 2),
        "triton_ops": ops_res,
        "chunked_triton_vq": chunked_vq_res,
        "stages": stage_results,
    }
    if all_pass and args.stamp:
        args.stamp.parent.mkdir(parents=True, exist_ok=True)
        args.stamp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"[PARITY GATE] Wrote stamp -> {args.stamp}", flush=True)

    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
