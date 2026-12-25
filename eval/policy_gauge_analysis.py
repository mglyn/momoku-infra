#!/usr/bin/env python3
"""Zero-training Mix9sVQ policy-logit gauge anatomy, R0..R5 counterfactuals, and frozen-model ridge gauge fitter.

Implements Stage A-1 of the lossless policy-gauge decoupling workflow:
  1. Exact bit-accurate Mix9sVQ `.bin.lz4` forward extraction (matching Momoku C++
     `backend_scalar.cpp` / `backend_avx2.cpp` integer arithmetic) producing:
       - `global_sum` (`int32[B, 64]`)
       - `layer0`     (`int8[B, 64]`, `creluI32ToI8<64, 8, true>(global_sum)`)
       - `layer1`     (`int8[B, 64]`, `creluI32ToI8<64, 7, false>(l1(layer0))`)
       - `raw_logits` (`float32[B, 225]`, ALL 225 cells including occupied cells)
  2. `counterfactual`: Full 225-cell ply-banded anatomy (`mu_B`, `mu_E`, `mu_O`,
     `mu_near`, `mu_far`, `LSE_E`, `P_O`, `kl_occ`) plus zero-training `R0..R5`
     pure-gauge counterfactual evaluation under Momoku `origin/master` exact
     integer Group A (`PolicyPrune` + `PolicyLmr`) rules.
  3. `fit-gauge`: Frozen-model detached ridge regression fitting a lightweight
     per-position scalar gauge compensator `c(x) = w^T feat(x) + b` on
     `layer0` (65 params), `layer1` (65 params), and `[layer0, layer1]` (129 params)
     using non-eval training shards (strict D4 symmetry exclusion of Oracle and
     opening books, shard-grouped train/val split), exporting hash-bound sidecar
     JSON files and evaluating held-out Oracle counterfactuals & losslessness.
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datagen.build_dataset import BOARD_SIZE, HW, PACKED_BYTES  # noqa: E402
from datagen.dataset_profile import _d4_canonical_keys_58  # noqa: E402
from eval.model_checkup import (  # noqa: E402
    CODEBOOK_ENTRIES,
    DWCONV_BIAS_BYTES,
    DWCONV_WEIGHT_BYTES,
    FEATURE_DIM,
    MAPPING_INDEX_BYTES,
    PACKED_CODEBOOK_BYTES,
    POLICY_OUT_TRAILING_BYTES,
    SHAPE_NUM,
    _atomic_write_bytes,
    _read_and_validate_mix9svq,
    _refuse_symlink_or_junction,
    load_oracle_benchmark,
)

SCHEMA_VERSION = 1
POLICY_DIM = 32
POLICY_PWCONV_DIM = 16
L1_OUT_DIM = POLICY_DIM * 2  # 64
L2_OUT_DIM = POLICY_PWCONV_DIM * POLICY_DIM + POLICY_PWCONV_DIM  # 528

# Exact Momoku origin/master Freestyle Default Group A parameters (src/search_params.h).
DEFAULT_NNUE_POLICY_WEIGHT = 52
DEFAULT_POLICY_PRUNE_BIAS = 372
DEFAULT_POLICY_PRUNE_SLOPE = 24
DEFAULT_POLICY_LMR_BIAS = 486
DEFAULT_POLICY_LMR_SCALE = 252
DEFAULT_POLICY_LMR_MAX = 500
DEFAULT_POLICY_LMR_2D_SLOPE = 45
DEFAULT_POLICY_LMR_MAX_SLOPE = 35

PLY_BANDS_5: tuple[tuple[str, int, int], ...] = (
    ("0-12", 0, 12),
    ("13-24", 13, 24),
    ("25-36", 25, 36),
    ("37-55", 37, 55),
    ("56+", 56, 1000),
)

RIDGE_ALPHAS: tuple[float, ...] = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
FEATURE_SOURCES: tuple[str, ...] = (
    "layer0_i8_div128",
    "layer1_i8_div128",
    "layer0_layer1_i8_div128",
)

# Line-shape constants matching Momoku src/nnue/nnue_accumulator.{h,cpp}.
_DX = (1, 0, 1, 1)
_DY = (0, 1, -1, 1)
_POWER3 = tuple(3**i for i in range(16))


def _build_empty_border_index_table() -> np.ndarray:
    """Exact port of Momoku::NNUE::Accumulator::initIndexTable() -> int32[15, 15, 4]."""
    length = 11
    half = length // 2

    def get_border_encoding(left: int, right: int) -> int:
        if left == half and right == half:
            return 0
        if right == half:
            code = 2 * _POWER3[length]
            left_dist = half - left
            for i in range(1, left_dist):
                code += _POWER3[length - i]
            return code
        code = _POWER3[length]
        left_dist = half - left
        right_dist = half - right
        right_twos = min(left_dist, right_dist)
        left_twos = min(left_dist, right_dist - 1)
        for i in range(right_twos):
            code += 2 * _POWER3[i]
        for i in range(left_twos):
            code += 2 * _POWER3[length - 1 - i]
        for i in range(right_twos, right_dist - 1):
            code += _POWER3[i]
        for i in range(left_twos, left_dist - 1):
            code += _POWER3[length - 1 - i]
        return code

    tbl = np.zeros((BOARD_SIZE, BOARD_SIZE, 4), dtype=np.int32)
    for y in range(BOARD_SIZE):
        for x in range(BOARD_SIZE):
            dx0 = min(x, half)
            dx1 = min(BOARD_SIZE - 1 - x, half)
            dy0 = min(y, half)
            dy1 = min(BOARD_SIZE - 1 - y, half)
            tbl[y, x, 0] = get_border_encoding(dx0, dx1)
            tbl[y, x, 1] = get_border_encoding(dy0, dy1)
            tbl[y, x, 2] = get_border_encoding(min(dx0, dy1), min(dx1, dy0))
            tbl[y, x, 3] = get_border_encoding(min(dx0, dy0), min(dx1, dy1))
    return tbl


_EMPTY_BORDER_TABLE = _build_empty_border_index_table()


def _build_near_mask_kernel() -> np.ndarray:
    """Boolean adjacency matrix [225, 225] for Chebyshev distance <= 2."""
    coords = np.array([(i % BOARD_SIZE, i // BOARD_SIZE) for i in range(HW)], dtype=np.int32)
    dx = np.abs(coords[:, None, 0] - coords[None, :, 0])
    dy = np.abs(coords[:, None, 1] - coords[None, :, 1])
    return np.maximum(dx, dy) <= 2


_NEAR_ADJ = _build_near_mask_kernel()


def unpack_codebook_10bit(packed: bytes | memoryview) -> np.ndarray:
    """Unpack Mix9sVQ signed 10-bit codebook -> int16[2, 65536, 64]."""
    arr = np.frombuffer(packed, dtype=np.uint8)
    if arr.size != PACKED_CODEBOOK_BYTES:
        raise ValueError(f"Expected {PACKED_CODEBOOK_BYTES} packed codebook bytes, got {arr.size}")
    b = arr.reshape(-1, 5).astype(np.uint64)
    bits = b[:, 0] | (b[:, 1] << np.uint64(8)) | (b[:, 2] << np.uint64(16)) | (b[:, 3] << np.uint64(24)) | (b[:, 4] << np.uint64(32))
    out = np.empty((b.shape[0], 4), dtype=np.int16)
    for j in range(4):
        v = ((bits >> np.uint64(10 * j)) & np.uint64(1023)).astype(np.int32)
        out[:, j] = ((v ^ 512) - 512).astype(np.int16)
    return out.reshape(2, CODEBOOK_ENTRIES, FEATURE_DIM)


def encode_lines_batch_numpy(own: np.ndarray, opp: np.ndarray) -> np.ndarray:
    """Compute exact 4-direction 11-cell Mix9s line-shape indices -> int32[B, 15, 15, 4].

    `own` and `opp` are uint8/bool [B, 15, 15] boards from side-to-move perspective
    (pieceColor=0 -> own -> +1, pieceColor=1 -> opp -> +2).
    """
    own_b = np.asarray(own, dtype=np.int32)
    opp_b = np.asarray(opp, dtype=np.int32)
    if own_b.ndim != 3 or own_b.shape[1:] != (BOARD_SIZE, BOARD_SIZE) or opp_b.shape != own_b.shape:
        raise ValueError(f"Expected [B, 15, 15] own/opp boards, got {own_b.shape} and {opp_b.shape}")
    if np.any((own_b != 0) & (opp_b != 0)):
        raise ValueError("Overlapping own and opp stones detected in board batch")

    stones = (own_b != 0).astype(np.int32) + 2 * (opp_b != 0).astype(np.int32)
    pad = np.pad(stones, ((0, 0), (5, 5), (5, 5)), mode="constant", constant_values=0)
    B = stones.shape[0]
    codes = np.broadcast_to(_EMPTY_BORDER_TABLE[None, ...], (B, BOARD_SIZE, BOARD_SIZE, 4)).copy()
    for d in range(4):
        dx, dy = _DX[d], _DY[d]
        acc = codes[..., d]
        for dist in range(-5, 6):
            sy0 = 5 - dist * dy
            sx0 = 5 - dist * dx
            p3 = _POWER3[dist + 5]
            acc += pad[:, sy0 : sy0 + BOARD_SIZE, sx0 : sx0 + BOARD_SIZE] * p3
    return codes


class Mix9sVQPolicyModel:
    """Exact Mix9sVQ policy-head & global-feature extractor directly from `.bin.lz4`."""

    def __init__(self, weight_path: Path, *, require_freestyle_15: bool = True) -> None:
        self.weight_path = Path(weight_path)
        (
            _compressed,
            raw,
            self.sha256,
            _arch_hash,
            _rule_mask,
            _size_mask,
            body_off,
            self.desc,
        ) = _read_and_validate_mix9svq(self.weight_path, require_freestyle_15=require_freestyle_15)

        mv = memoryview(raw)
        off = body_off
        self.codebook = unpack_codebook_10bit(mv[off : off + PACKED_CODEBOOK_BYTES])
        off += PACKED_CODEBOOK_BYTES
        self.mapping_index = np.frombuffer(
            mv[off : off + MAPPING_INDEX_BYTES], dtype="<u2"
        ).reshape(2, SHAPE_NUM).copy()
        off += MAPPING_INDEX_BYTES
        self.dwconv_weight = np.frombuffer(
            mv[off : off + DWCONV_WEIGHT_BYTES], dtype="<i2"
        ).reshape(9, POLICY_DIM).copy()
        off += DWCONV_WEIGHT_BYTES
        self.dwconv_bias = np.frombuffer(
            mv[off : off + DWCONV_BIAS_BYTES], dtype="<i2"
        ).reshape(POLICY_DIM).copy()
        off += DWCONV_BIAS_BYTES

        # HeadBucket[0] layout (exact match to momoku/src/nnue/network.h):
        #   policy_pwconv_layer_l1: int8[64*64] + int32[64]
        #   policy_pwconv_layer_l2: int8[528*64] + int32[528]
        #   ...
        #   policy_output_weight: float32[16], policy_output_bias: float32 (trailing 112B)
        b_off = off
        l1_w_bytes = L1_OUT_DIM * FEATURE_DIM
        l1_b_bytes = L1_OUT_DIM * 4
        l2_w_bytes = L2_OUT_DIM * L1_OUT_DIM
        l2_b_bytes = L2_OUT_DIM * 4

        self.l1_weight = np.frombuffer(mv[b_off : b_off + l1_w_bytes], dtype="<i1").reshape(L1_OUT_DIM, FEATURE_DIM).copy()
        b_off += l1_w_bytes
        self.l1_bias = np.frombuffer(mv[b_off : b_off + l1_b_bytes], dtype="<i4").reshape(L1_OUT_DIM).copy()
        b_off += l1_b_bytes
        self.l2_weight = np.frombuffer(mv[b_off : b_off + l2_w_bytes], dtype="<i1").reshape(L2_OUT_DIM, L1_OUT_DIM).copy()
        b_off += l2_w_bytes
        self.l2_bias = np.frombuffer(mv[b_off : b_off + l2_b_bytes], dtype="<i4").reshape(L2_OUT_DIM).copy()

        pol_off = len(raw) - POLICY_OUT_TRAILING_BYTES
        self.policy_output_weight = np.frombuffer(mv[pol_off : pol_off + 64], dtype="<f4").copy()
        self.policy_output_bias = np.float32(struct.unpack_from("<f", raw, pol_off + 64)[0])
        self._torch_cache: dict[str, Any] = {}

    def forward_policy_numpy(self, own: np.ndarray, opp: np.ndarray) -> dict[str, np.ndarray]:
        """Exact Momoku scalar/AVX2 integer forward for policy head -> dict of numpy arrays."""
        codes = encode_lines_batch_numpy(own, opp)  # [B, 15, 15, 4]
        B = codes.shape[0]
        cb0 = self.mapping_index[0, codes[..., 0]]
        cb1 = self.mapping_index[0, codes[..., 1]]
        cb2 = self.mapping_index[1, codes[..., 2]]
        cb3 = self.mapping_index[1, codes[..., 3]]

        with np.errstate(over="ignore"):
            ms = (
                self.codebook[0, cb0].astype(np.uint16)
                + self.codebook[0, cb1].astype(np.uint16)
                + self.codebook[1, cb2].astype(np.uint16)
                + self.codebook[1, cb3].astype(np.uint16)
            ).view(np.int16)  # [B, 15, 15, 64]

            # DWConv on first 32 channels: convIn = wrapSlli16<2>(max(ms, 0))
            conv_in = (np.maximum(ms[..., :POLICY_DIM], 0).astype(np.uint16) << np.uint16(2)).view(np.int16)
            conv_pad = np.pad(conv_in, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="constant", constant_values=0)
            mc_u16 = np.broadcast_to(
                self.dwconv_bias.view(np.uint16)[None, None, None, :],
                (B, BOARD_SIZE, BOARD_SIZE, POLICY_DIM),
            ).copy()
            for ky in (-1, 0, 1):
                for kx in (-1, 0, 1):
                    w_idx = 3 * (ky + 1) + (kx + 1)
                    w_k = self.dwconv_weight[w_idx].astype(np.int32)[None, None, None, :]
                    patch = conv_pad[:, 1 + ky : 1 + ky + BOARD_SIZE, 1 + kx : 1 + kx + BOARD_SIZE, :].astype(np.int32)
                    prod = ((w_k * patch) >> 16).astype(np.int16).view(np.uint16)
                    mc_u16 += prod
            mc = mc_u16.view(np.int16)  # [B, 15, 15, 32]

            mc_relu = np.maximum(mc, 0).astype(np.int32)
            direct_relu = np.maximum(ms[..., POLICY_DIM:], 0).astype(np.int32)
            global_sum = np.concatenate(
                [mc_relu.sum(axis=(1, 2), dtype=np.int32), direct_relu.sum(axis=(1, 2), dtype=np.int32)],
                axis=-1,
            )  # [B, 64]

            layer0 = np.clip(np.clip(global_sum, -32768, 32767) >> 8, -128, 127).astype(np.int8)
            l1_i32 = (
                layer0.view(np.uint8).astype(np.int32) @ self.l1_weight.astype(np.int32).T
                + self.l1_bias[None, :]
            ).astype(np.int32)
            layer1 = np.maximum(np.clip(np.clip(l1_i32, -32768, 32767) >> 7, -128, 127), 0).astype(np.int8)

            l2_i32 = (
                layer1.view(np.uint8).astype(np.int32) @ self.l2_weight.astype(np.int32).T
                + self.l2_bias[None, :]
            ).astype(np.int32)
            pwconv_w = np.clip(l2_i32[:, : POLICY_PWCONV_DIM * POLICY_DIM], -32768, 32767).astype(np.int16).reshape(
                B, POLICY_PWCONV_DIM, POLICY_DIM
            )
            pwconv_b = (l2_i32[:, POLICY_PWCONV_DIM * POLICY_DIM :].view(np.uint32) << np.uint32(7)).view(np.int32)

            acc = (
                np.einsum("bnc,boc->bno", mc_relu.reshape(B, HW, POLICY_DIM), pwconv_w.astype(np.int32), optimize=True)
                + pwconv_b[:, None, :]
            ).astype(np.int32)

        # Exact Momoku scorePolicy16 IEEE-754 float32 reduction tree
        p = np.maximum(acc, 0).astype(np.float32) * self.policy_output_weight[None, None, :]
        s8 = p[..., :8] + p[..., 8:]
        s4 = s8[..., :4] + s8[..., 4:]
        raw_logits = ((s4[..., 0] + s4[..., 2]) + (s4[..., 1] + s4[..., 3])) + self.policy_output_bias

        return {
            "global_sum": global_sum,
            "layer0": layer0,
            "layer1": layer1,
            "raw_logits": raw_logits.astype(np.float32),
        }

    def _get_torch_tensors(self, device: str) -> dict[str, Any]:
        if device in self._torch_cache:
            return self._torch_cache[device]
        import torch

        dev = torch.device(device)
        t = {
            "device": dev,
            "empty_border": torch.from_numpy(_EMPTY_BORDER_TABLE).to(dev),
            "codebook0": torch.from_numpy(self.codebook[0].astype(np.int32)).to(dev),
            "codebook1": torch.from_numpy(self.codebook[1].astype(np.int32)).to(dev),
            "map0": torch.from_numpy(self.mapping_index[0].astype(np.int32)).to(dev),
            "map1": torch.from_numpy(self.mapping_index[1].astype(np.int32)).to(dev),
            "dw_w": torch.from_numpy(self.dwconv_weight.astype(np.int32)).to(dev),
            "dw_b": torch.from_numpy(self.dwconv_bias.astype(np.int32)).to(dev),
            "l1_w_t": torch.from_numpy(self.l1_weight.astype(np.int32).T.copy()).to(dev),
            "l1_b": torch.from_numpy(self.l1_bias.astype(np.int32)).to(dev),
            "l2_w_t": torch.from_numpy(self.l2_weight.astype(np.int32).T.copy()).to(dev),
            "l2_b": torch.from_numpy(self.l2_bias.astype(np.int32)).to(dev),
            "out_w": torch.from_numpy(self.policy_output_weight.astype(np.float32)).to(dev),
            "out_b": float(self.policy_output_bias),
        }
        self._torch_cache[device] = t
        return t

    def forward_policy_torch(self, own: np.ndarray, opp: np.ndarray, *, device: str = "cuda") -> dict[str, np.ndarray]:
        """Exact integer forward on PyTorch GPU/CPU matching `forward_policy_numpy` bit-for-bit."""
        import torch
        import torch.nn.functional as F

        t = self._get_torch_tensors(device)
        dev = t["device"]
        with torch.no_grad():
            own_t = torch.from_numpy(np.asarray(own, dtype=np.int32)).to(dev)
            opp_t = torch.from_numpy(np.asarray(opp, dtype=np.int32)).to(dev)
            stones = (own_t != 0).to(torch.int32) + 2 * (opp_t != 0).to(torch.int32)
            pad = F.pad(stones, (5, 5, 5, 5), value=0)
            B = stones.shape[0]
            codes = t["empty_border"].unsqueeze(0).expand(B, BOARD_SIZE, BOARD_SIZE, 4).clone()
            for d in range(4):
                dx, dy = _DX[d], _DY[d]
                acc_c = codes[..., d]
                for dist in range(-5, 6):
                    sy0 = 5 - dist * dy
                    sx0 = 5 - dist * dx
                    acc_c.add_(pad[:, sy0 : sy0 + BOARD_SIZE, sx0 : sx0 + BOARD_SIZE], alpha=_POWER3[dist + 5])

            cb0 = t["map0"][codes[..., 0].long()].long()
            cb1 = t["map0"][codes[..., 1].long()].long()
            cb2 = t["map1"][codes[..., 2].long()].long()
            cb3 = t["map1"][codes[..., 3].long()].long()
            ms = (t["codebook0"][cb0] + t["codebook0"][cb1] + t["codebook1"][cb2] + t["codebook1"][cb3]).to(torch.int16)

            conv_in = (torch.clamp(ms[..., :POLICY_DIM], min=0).to(torch.int32) << 2).to(torch.int16).to(torch.int32)
            conv_pad = F.pad(conv_in.permute(0, 3, 1, 2), (1, 1, 1, 1), value=0).permute(0, 2, 3, 1)
            mc = t["dw_b"].view(1, 1, 1, POLICY_DIM).expand(B, BOARD_SIZE, BOARD_SIZE, POLICY_DIM).clone()
            for ky in (-1, 0, 1):
                for kx in (-1, 0, 1):
                    w_idx = 3 * (ky + 1) + (kx + 1)
                    patch = conv_pad[:, 1 + ky : 1 + ky + BOARD_SIZE, 1 + kx : 1 + kx + BOARD_SIZE, :]
                    mc = (mc + ((t["dw_w"][w_idx].view(1, 1, 1, POLICY_DIM) * patch) >> 16)).to(torch.int16).to(torch.int32)
            mc = mc.to(torch.int16)

            mc_relu = torch.clamp(mc, min=0).to(torch.int32)
            direct_relu = torch.clamp(ms[..., POLICY_DIM:], min=0).to(torch.int32)
            global_sum = torch.cat([mc_relu.sum(dim=(1, 2), dtype=torch.int32), direct_relu.sum(dim=(1, 2), dtype=torch.int32)], dim=-1)

            layer0 = torch.clamp(torch.clamp(global_sum, -32768, 32767) >> 8, -128, 127).to(torch.int8)
            l0_u8 = layer0.to(torch.uint8).to(torch.int32)
            l1_i32 = (l0_u8.to(torch.float64) @ t["l1_w_t"].to(torch.float64)).to(torch.int32) + t["l1_b"]
            layer1 = torch.clamp(torch.clamp(l1_i32, -32768, 32767) >> 7, 0, 127).to(torch.int8)

            l1_u8 = layer1.to(torch.uint8).to(torch.int32)
            l2_i32 = (l1_u8.to(torch.float64) @ t["l2_w_t"].to(torch.float64)).to(torch.int32) + t["l2_b"]
            pwconv_w = torch.clamp(l2_i32[:, : POLICY_PWCONV_DIM * POLICY_DIM], -32768, 32767).to(torch.int16).view(
                B, POLICY_PWCONV_DIM, POLICY_DIM
            )
            pwconv_b = (l2_i32[:, POLICY_PWCONV_DIM * POLICY_DIM :] << 7).to(torch.int32)

            acc = torch.bmm(
                mc_relu.view(B, HW, POLICY_DIM).to(torch.float64),
                pwconv_w.transpose(1, 2).to(torch.float64),
            ).to(torch.int32) + pwconv_b.unsqueeze(1)

            p = torch.clamp(acc, min=0).to(torch.float32) * t["out_w"].view(1, 1, POLICY_PWCONV_DIM)
            s8 = p[..., :8] + p[..., 8:]
            s4 = s8[..., :4] + s8[..., 4:]
            raw_logits = ((s4[..., 0] + s4[..., 2]) + (s4[..., 1] + s4[..., 3])) + t["out_b"]

            return {
                "global_sum": global_sum.cpu().numpy(),
                "layer0": layer0.cpu().numpy(),
                "layer1": layer1.cpu().numpy(),
                "raw_logits": raw_logits.cpu().numpy().astype(np.float32),
            }

    def forward_policy(
        self,
        own: np.ndarray,
        opp: np.ndarray,
        *,
        batch_size: int = 512,
        device: str = "cpu",
    ) -> dict[str, np.ndarray]:
        """Batched policy forward with automatic parity check when `device != 'cpu'`."""
        n = int(own.shape[0])
        if n == 0:
            return {
                "global_sum": np.zeros((0, FEATURE_DIM), dtype=np.int32),
                "layer0": np.zeros((0, FEATURE_DIM), dtype=np.int8),
                "layer1": np.zeros((0, L1_OUT_DIM), dtype=np.int8),
                "raw_logits": np.zeros((0, HW), dtype=np.float32),
            }
        use_torch = device != "cpu"
        if use_torch:
            k = min(n, 32)
            ref = self.forward_policy_numpy(own[:k], opp[:k])
            got = self.forward_policy_torch(own[:k], opp[:k], device=device)
            if not (np.array_equal(ref["layer0"], got["layer0"]) and np.array_equal(ref["layer1"], got["layer1"])):
                raise RuntimeError("Torch GPU forward diverged from exact NumPy integer reference on layer0/layer1")
            max_diff = float(np.max(np.abs(ref["raw_logits"] - got["raw_logits"])))
            if max_diff > 1e-5:
                raise RuntimeError(f"Torch GPU forward raw_logits diverged from NumPy reference: max_abs_diff={max_diff:.3e}")

        gs_parts, l0_parts, l1_parts, lg_parts = [], [], [], []
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            out = (
                self.forward_policy_torch(own[s:e], opp[s:e], device=device)
                if use_torch
                else self.forward_policy_numpy(own[s:e], opp[s:e])
            )
            gs_parts.append(out["global_sum"])
            l0_parts.append(out["layer0"])
            l1_parts.append(out["layer1"])
            lg_parts.append(out["raw_logits"])
        return {
            "global_sum": np.concatenate(gs_parts, axis=0),
            "layer0": np.concatenate(l0_parts, axis=0),
            "layer1": np.concatenate(l1_parts, axis=0),
            "raw_logits": np.concatenate(lg_parts, axis=0),
        }


def moves_to_own_opp(moves: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Convert UCI move list ['x,y', ...] to side-to-move (own[15,15], opp[15,15]) uint8 boards."""
    own = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    opp = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    stm = len(moves) & 1
    for ply_idx, mv in enumerate(moves):
        x_s, y_s = mv.split(",")
        x, y = int(x_s), int(y_s)
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
            raise ValueError(f"Out-of-bounds move {mv!r}")
        if own[y, x] or opp[y, x]:
            raise ValueError(f"Duplicate move {mv!r} in sequence")
        if (ply_idx & 1) == stm:
            own[y, x] = 1
        else:
            opp[y, x] = 1
    return own, opp


def unpack_packed_boards(packed_nchw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unpack KataGo binaryInputNCHWPacked [N, C, 29] -> (own[N,15,15], opp[N,15,15]) uint8.

    Production 3+ channel KataGo shards store ch0=board_mask, ch1=own, ch2=opp
    (matching datagen/dataset_profile.py and datagen/nnue_value_relabel.py).
    Legacy 2-channel inputs store ch0=own, ch1=opp.
    """
    arr = np.asarray(packed_nchw, dtype=np.uint8)
    if arr.ndim != 3 or arr.shape[1] < 2 or arr.shape[2] != PACKED_BYTES:
        raise ValueError(f"Expected binaryInputNCHWPacked [N, >=2, 29], got {arr.shape}")
    planes = arr[:, 1:3, :] if arr.shape[1] >= 3 else arr[:, :2, :]
    own = np.unpackbits(planes[:, 0, :], axis=1, bitorder="big")[:, :HW].reshape(-1, BOARD_SIZE, BOARD_SIZE)
    opp = np.unpackbits(planes[:, 1, :], axis=1, bitorder="big")[:, :HW].reshape(-1, BOARD_SIZE, BOARD_SIZE)
    return own, opp


def pack_own_opp_boards(own: np.ndarray, opp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pack uint8 [N, 15, 15] own/opp -> (own_bits[N, 29], opp_bits[N, 29]) big-endian."""
    n = own.shape[0]
    own_flat = (own.reshape(n, HW) != 0).astype(np.uint8)
    opp_flat = (opp.reshape(n, HW) != 0).astype(np.uint8)
    pad = np.zeros((n, 7), dtype=np.uint8)
    own_bits = np.packbits(np.concatenate([own_flat, pad], axis=1), axis=1, bitorder="big")
    opp_bits = np.packbits(np.concatenate([opp_flat, pad], axis=1), axis=1, bitorder="big")
    return own_bits, opp_bits


def verify_against_uci_policy(
    model: Mix9sVQPolicyModel,
    engine_path: Path,
    oracle_rows: list[dict[str, Any]],
    own: np.ndarray,
    opp: np.ndarray,
    raw_logits: np.ndarray,
    *,
    num_samples: int = 32,
    max_tol: float = 1e-3,
) -> dict[str, Any]:
    """Cross-check decoded Mix9sVQ softmax probabilities against Momoku UCI `policy`."""
    n = min(num_samples, len(oracle_rows))
    if n == 0:
        return {"checked": 0, "max_abs_prob_diff": 0.0, "passed": True}
    idxs = np.linspace(0, len(oracle_rows) - 1, num=n, dtype=int)
    cmd_lines = [f"setoption name NNUEFile value {model.weight_path}", "isready"]
    for i in idxs:
        mv_str = " ".join(oracle_rows[i]["moves"])
        cmd_lines.append(f"position startpos moves {mv_str}" if mv_str else "position startpos")
        cmd_lines.append("policy")
    cmd_lines.append("quit")
    proc = subprocess.run([str(engine_path)], input="\n".join(cmd_lines) + "\n", capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Momoku UCI parity check failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[:400]}")

    uci_pols: list[dict[int, float]] = []
    for ln in proc.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("info policy "):
            parts = ln.split()
            if len(parts) < 4 or parts[2] != "nnue" or int(parts[3]) != 1:
                raise RuntimeError(f"Unexpected UCI policy output (non-NNUE fallback?): {ln!r}")
            d: dict[int, float] = {}
            for tok in parts[4:]:
                if ":" not in tok:
                    continue
                mv_s, pr_s = tok.split(":", 1)
                x_s, y_s = mv_s.split(",")
                prob_val = int(pr_s) / 1000.0 if pr_s.isdigit() else float(pr_s)
                d[int(y_s) * BOARD_SIZE + int(x_s)] = prob_val
            uci_pols.append(d)
    if len(uci_pols) != len(idxs):
        raise RuntimeError(f"Expected {len(idxs)} UCI policy lines, got {len(uci_pols)}")

    max_diff = 0.0
    for k, i in enumerate(idxs):
        occ = (own[i].reshape(HW) != 0) | (opp[i].reshape(HW) != 0)
        empty = ~occ
        if not np.any(occ):
            probs = np.zeros(HW, dtype=np.float64)
            probs[7 * BOARD_SIZE + 7] = 1.0
        else:
            z = raw_logits[i].astype(np.float64)
            z_e = z[empty]
            z_e = z_e - np.max(z_e)
            e = np.exp(z_e)
            probs = np.zeros(HW, dtype=np.float64)
            probs[empty] = e / np.sum(e)
        for cell, uci_p in uci_pols[k].items():
            diff = abs(float(probs[cell]) - uci_p)
            if diff > max_diff:
                max_diff = diff
    passed = max_diff <= max_tol
    if not passed:
        raise RuntimeError(f"Mix9sVQ Python decoder diverged from Momoku UCI policy: max_abs_prob_diff={max_diff:.6f} > {max_tol}")
    return {"checked": int(len(idxs)), "max_abs_prob_diff": round(max_diff, 6), "passed": True}


def verify_against_batch_eval_lse(
    model: Mix9sVQPolicyModel,
    batch_eval_bin: Path,
    own: np.ndarray,
    opp: np.ndarray,
    raw_logits: np.ndarray,
    *,
    num_samples: int = 64,
    max_prob_tol: float = 1e-4,
    max_lse_tol: float = 1e-3,
) -> dict[str, Any]:
    """Cross-check decoded Mix9sVQ softmax probs AND exact raw-logit LSE_E against C++ nnue_batch_eval."""
    n = min(num_samples, int(own.shape[0]))
    if n == 0:
        return {"checked": 0, "max_abs_prob_diff": 0.0, "max_abs_lse_diff": 0.0, "passed": True}
    idxs = np.linspace(0, int(own.shape[0]) - 1, num=n, dtype=int)
    own_s = own[idxs]
    opp_s = opp[idxs]
    own_bits, opp_bits = pack_own_opp_boards(own_s, opp_s)
    payload = struct.pack("<I", n) + np.concatenate([own_bits, opp_bits], axis=1).tobytes() + struct.pack("<I", 0)
    proc = subprocess.run(
        [str(batch_eval_bin), "--weight", str(model.weight_path), "--threads", "4", "--with-policy-lse"],
        input=payload,
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"nnue_batch_eval parity check failed (rc={proc.returncode}): {proc.stderr.decode('utf-8', 'replace')[:400]}")
    expected_bytes = n * (3 + HW + 1) * 4
    if len(proc.stdout) != expected_bytes:
        raise RuntimeError(f"nnue_batch_eval returned {len(proc.stdout)} bytes, expected {expected_bytes}")
    arr = np.frombuffer(proc.stdout, dtype="<f4").reshape(n, 3 + HW + 1)
    cpp_probs = arr[:, 3 : 3 + HW].astype(np.float64)
    cpp_lse = arr[:, 3 + HW].astype(np.float64)

    occ = (own_s.reshape(n, HW) != 0) | (opp_s.reshape(n, HW) != 0)
    empty = ~occ
    has_stones = occ.any(axis=1)
    py_lse = np.where(has_stones, compute_empty_lse(raw_logits[idxs], empty), 0.0)
    max_lse_diff = float(np.max(np.abs(py_lse - cpp_lse)))

    max_prob_diff = 0.0
    for k, i in enumerate(idxs):
        if not has_stones[k]:
            p = np.zeros(HW, dtype=np.float64)
            p[7 * BOARD_SIZE + 7] = 1.0
        else:
            z = raw_logits[i].astype(np.float64)
            ze = z[empty[k]]
            ze = ze - np.max(ze)
            ex = np.exp(ze)
            p = np.zeros(HW, dtype=np.float64)
            p[empty[k]] = ex / np.sum(ex)
        d = float(np.max(np.abs(p - cpp_probs[k])))
        if d > max_prob_diff:
            max_prob_diff = d
    if max_prob_diff > max_prob_tol or max_lse_diff > max_lse_tol:
        raise RuntimeError(
            f"Mix9sVQ Python decoder diverged from nnue_batch_eval: "
            f"max_prob_diff={max_prob_diff:.6e} (tol {max_prob_tol}), max_lse_diff={max_lse_diff:.6e} (tol {max_lse_tol})"
        )
    return {
        "checked": int(n),
        "max_abs_prob_diff": round(max_prob_diff, 7),
        "max_abs_lse_diff": round(max_lse_diff, 6),
        "passed": True,
    }


def compute_empty_lse(raw_logits: np.ndarray, empty_mask: np.ndarray) -> np.ndarray:
    """Exact empty-cell logsumexp in float64 -> float64[N]."""
    z = raw_logits.astype(np.float64)
    z_m = np.where(empty_mask, z, -np.inf)
    m = np.max(z_m, axis=1)
    ex = np.where(empty_mask, np.exp(np.where(empty_mask, z - m[:, None], 0.0)), 0.0)
    return m + np.log(np.sum(ex, axis=1))


def compute_225_anatomy(
    raw_logits: np.ndarray,
    own: np.ndarray,
    opp: np.ndarray,
    plies: np.ndarray,
    is_only: np.ndarray,
) -> dict[str, Any]:
    """Full 225-cell ply-banded & sharpness-sliced raw-logit anatomy."""
    n = raw_logits.shape[0]
    occ = (own.reshape(n, HW) != 0) | (opp.reshape(n, HW) != 0)
    empty = ~occ
    near = (occ.astype(np.int32) @ _NEAR_ADJ.astype(np.int32) > 0) & empty
    far = empty & (~near)

    z = raw_logits.astype(np.float64)
    mu_B = np.mean(z, axis=1)
    e_cnt = np.maximum(empty.sum(axis=1), 1)
    o_cnt = np.maximum(occ.sum(axis=1), 1)
    mu_E = np.sum(np.where(empty, z, 0.0), axis=1) / e_cnt
    mu_O = np.where(occ.any(axis=1), np.sum(np.where(occ, z, 0.0), axis=1) / o_cnt, np.nan)
    near_cnt = near.sum(axis=1)
    far_cnt = far.sum(axis=1)
    mu_near = np.where(near_cnt > 0, np.sum(np.where(near, z, 0.0), axis=1) / np.maximum(near_cnt, 1), np.nan)
    mu_far = np.where(far_cnt > 0, np.sum(np.where(far, z, 0.0), axis=1) / np.maximum(far_cnt, 1), np.nan)

    # Full-board softmax occupied probability mass P_O & -log(1 - P_O)
    z_max_all = np.max(z, axis=1, keepdims=True)
    exp_all = np.exp(z - z_max_all)
    z_all = np.sum(exp_all, axis=1)
    p_occ = np.sum(np.where(occ, exp_all, 0.0), axis=1) / z_all
    kl_occ = -np.log(np.clip(1.0 - p_occ, 1e-15, 1.0))

    lse_E = compute_empty_lse(raw_logits, empty)

    # Top-1 and Top-3 empty logits per position
    z_empty_sorted = np.sort(np.where(empty, z, -1e9), axis=1)[:, ::-1]
    top1 = z_empty_sorted[:, 0]
    top3 = z_empty_sorted[:, 2]

    def _agg(mask: np.ndarray) -> dict[str, Any]:
        c = int(mask.sum())
        if c == 0:
            return {"count": 0}
        return {
            "count": c,
            "mu_B": round(float(np.mean(mu_B[mask])), 4),
            "mu_E": round(float(np.mean(mu_E[mask])), 4),
            "mu_O": round(float(np.nanmean(mu_O[mask])), 4) if np.any(np.isfinite(mu_O[mask])) else None,
            "mu_near": round(float(np.nanmean(mu_near[mask])), 4) if np.any(np.isfinite(mu_near[mask])) else None,
            "mu_far": round(float(np.nanmean(mu_far[mask])), 4) if np.any(np.isfinite(mu_far[mask])) else None,
            "LSE_E": round(float(np.mean(lse_E[mask])), 4),
            "LSE_E_std": round(float(np.std(lse_E[mask])), 4),
            "top1": round(float(np.mean(top1[mask])), 4),
            "top3": round(float(np.mean(top3[mask])), 4),
            "P_O_pct": round(float(np.mean(p_occ[mask]) * 100.0), 5),
            "kl_occ": round(float(np.mean(kl_occ[mask])), 6),
        }

    bands: dict[str, Any] = {"all": _agg(np.ones(n, dtype=bool))}
    for label, lo, hi in PLY_BANDS_5:
        bands[label] = _agg((plies >= lo) & (plies <= hi))
    late_mask = (plies >= 31) & (plies <= 55)
    bands["late31_55_onlyT"] = _agg(late_mask & is_only)
    bands["late31_55_onlyF"] = _agg(late_mask & (~is_only))
    return bands


def _momoku_integer_move_scores(logits: np.ndarray, shift_int: np.ndarray | None = None) -> np.ndarray:
    """Exact Momoku zero-history MovePicker integer score: trunc(float32(z) * 52.0f) (+ optional int shift)."""
    scores = np.trunc(logits.astype(np.float32) * np.float32(DEFAULT_NNUE_POLICY_WEIGHT)).astype(np.int64)
    if shift_int is not None:
        scores = scores + shift_int[:, None]
    return scores


def _momoku_policy_prune_mask(move_scores: np.ndarray, depth: int) -> np.ndarray:
    """Exact Momoku `should_policy_prune` (zero history): 32 * score < (372 - 24 * d) * 52."""
    rhs = (DEFAULT_POLICY_PRUNE_BIAS - DEFAULT_POLICY_PRUNE_SLOPE * depth) * DEFAULT_NNUE_POLICY_WEIGHT
    return (move_scores * 32) < rhs


def _momoku_lmr_reduction_halfplies(move_scores: np.ndarray, depth: int, move_count: int) -> np.ndarray:
    """Exact Momoku `origin/master` `compute_lmr_reduction` + zero-history `compute_history_lmr_delta_ply` in 0.25-half-ply units.

    Matches src/search.cpp (non-ttPv, non-cut, improving, non-threat, zero mainHistory):
      statScore = -3108, denom = (depth > 10.6f ? 15568.0f : 11472.0f),
      histDeltaPly = 3108.0f / denom,
      rawHalfPlies = max(0.0, 2.0 * double(rPly) + 2.0 * double(histDeltaPly)).
    """
    log_d = np.float32(max(0.0, math.log(float(depth)) - 0.69314718))
    log_m = np.float32(math.log(float(move_count)))
    r2d = np.float32(DEFAULT_POLICY_LMR_2D_SLOPE / 100.0) * log_d * log_m
    scaled = move_scores.astype(np.float32) * np.float32(0.1 / float(DEFAULT_NNUE_POLICY_WEIGHT))
    base_bias = np.float32(DEFAULT_POLICY_LMR_BIAS * 0.01 - 1.44)
    max_ply = np.float32(DEFAULT_POLICY_LMR_MAX * 0.01) + np.float32(DEFAULT_POLICY_LMR_MAX_SLOPE / 100.0) * r2d
    r_ply = np.clip(base_bias + r2d - np.float32(DEFAULT_POLICY_LMR_SCALE * 0.01) * scaled, np.float32(0.0), max_ply)
    denom = np.float32(15568.0) if float(depth) > 10.6 else np.float32(11472.0)
    hist_delta_ply = np.float32(3108.0) / denom
    raw_hp = np.maximum(0.0, 2.0 * r_ply.astype(np.float64) + 2.0 * float(hist_delta_ply))
    return np.floor(raw_hp * 4.0 + 0.5) * 0.25


def evaluate_counterfactual_variant(
    name: str,
    z_cand: np.ndarray,
    z_teacher: np.ndarray,
    own: np.ndarray,
    opp: np.ndarray,
    plies: np.ndarray,
    is_only: np.ndarray,
    oracle_top1_cells: np.ndarray,
    *,
    shift_int: np.ndarray | None = None,
    base_logits_for_int: np.ndarray | None = None,
) -> dict[str, Any]:
    """Evaluate one counterfactual logit variant against teacher under Momoku Group A."""
    n = z_cand.shape[0]
    occ = (own.reshape(n, HW) != 0) | (opp.reshape(n, HW) != 0)
    empty = ~occ
    near = (occ.astype(np.int32) @ _NEAR_ADJ.astype(np.int32) > 0) & empty

    zc = z_cand.astype(np.float64)
    zt = z_teacher.astype(np.float64)

    lse_c = compute_empty_lse(zc, empty)
    lse_t = compute_empty_lse(zt, empty)
    dlse = lse_c - lse_t

    # Near-cell raw & centered RMSE (cell-weighted across all near cells)
    diff_near = zc - zt
    near_raw_cnt = near.sum(axis=1)
    has_near = near_raw_cnt > 0
    near_cnt = np.maximum(near_raw_cnt, 1)
    c_near = np.where(has_near, np.sum(np.where(near, diff_near, 0.0), axis=1) / near_cnt, 0.0)
    centered_near = diff_near - c_near[:, None]
    raw_near_rmse = float(np.sqrt(np.mean(diff_near[near] ** 2))) if np.any(near) else 0.0
    centered_near_rmse = float(np.sqrt(np.mean(centered_near[near] ** 2))) if np.any(near) else 0.0

    # Ply-banded near_mean shift vs teacher (excluding empty ply-0 boards with 0 near cells)
    mu_near_c = np.where(has_near, np.sum(np.where(near, zc, 0.0), axis=1) / near_cnt, np.nan)
    mu_near_t = np.where(has_near, np.sum(np.where(near, zt, 0.0), axis=1) / near_cnt, np.nan)
    ply_shifts: dict[str, float] = {}
    for label, lo, hi in PLY_BANDS_5:
        m = (plies >= lo) & (plies <= hi) & has_near
        if np.any(m):
            ply_shifts[label] = round(float(np.nanmean(mu_near_c[m] - mu_near_t[m])), 4)
    ply_slope_drift = (
        round(float(ply_shifts["56+"] - ply_shifts["0-12"]), 4)
        if ("56+" in ply_shifts and "0-12" in ply_shifts)
        else None
    )

    # Exact integer MovePicker scores for Group A
    if base_logits_for_int is not None and shift_int is not None:
        m_c = _momoku_integer_move_scores(base_logits_for_int, shift_int=shift_int)
    else:
        m_c = _momoku_integer_move_scores(zc)
    m_t = _momoku_integer_move_scores(zt)

    # Teacher #1, candidate #1 (on empty cells)
    t_masked = np.where(empty, zt, -1e9)
    c_masked = np.where(empty, zc, -1e9)
    teacher_top1 = np.argmax(t_masked, axis=1)
    cand_top1 = np.argmax(c_masked, axis=1)
    disagree_mask = cand_top1 != teacher_top1
    rows_idx = np.arange(n)

    # Surviving secondary empty moves (excluding each model's own #1) at d = 2, 4, 8
    m_c_empty = np.where(empty, m_c, -10**9)
    c_order = np.argsort(-m_c_empty, axis=1)
    c_sorted_scores = np.take_along_axis(m_c_empty, c_order, axis=1)

    prune_stats: dict[str, Any] = {}
    for d in (2, 4, 8):
        pruned_all = _momoku_policy_prune_mask(m_c, d)
        surv_all = (~pruned_all) & empty
        # Secondary survivors: count surviving moves at rank >= 1 (excluding top-1)
        sec_surv = np.sum(~_momoku_policy_prune_mask(c_sorted_scores[:, 1:], d) & (c_sorted_scores[:, 1:] > -10**8), axis=1)
        top3_surv = (~_momoku_policy_prune_mask(c_sorted_scores[:, 2], d)) & (c_sorted_scores[:, 2] > -10**8)
        t1_surv = surv_all[rows_idx, teacher_top1]
        o1_surv = surv_all[rows_idx, oracle_top1_cells]
        d_entry: dict[str, Any] = {
            "mean_sec_survivors_all": round(float(np.mean(sec_surv)), 3),
            "top3_survival_pct": round(float(np.mean(top3_surv) * 100.0), 2),
            "teacher_top1_survival_pct": round(float(np.mean(t1_surv) * 100.0), 2),
            "teacher_top1_disagree_survival_pct": round(
                float(np.mean(t1_surv[disagree_mask]) * 100.0), 2
            ) if np.any(disagree_mask) else None,
            "oracle_top1_survival_pct": round(float(np.mean(o1_surv) * 100.0), 2),
            "mean_sec_survivors_by_ply": {},
        }
        for label, lo, hi in PLY_BANDS_5:
            pm = (plies >= lo) & (plies <= hi)
            if np.any(pm):
                d_entry["mean_sec_survivors_by_ply"][label] = round(float(np.mean(sec_surv[pm])), 3)
        late_m = (plies >= 31) & (plies <= 55)
        if np.any(late_m & is_only):
            d_entry["mean_sec_survivors_late_onlyT"] = round(float(np.mean(sec_surv[late_m & is_only])), 3)
        if np.any(late_m & (~is_only)):
            d_entry["mean_sec_survivors_late_onlyF"] = round(float(np.mean(sec_surv[late_m & (~is_only)])), 3)
        prune_stats[f"d{d}"] = d_entry

    # LMR reduction difference vs teacher on teacher's rank 2..8 moves at d=8
    t_order = np.argsort(-t_masked, axis=1)
    top_k_cells = t_order[:, 1:8]  # ranks 2..8 (moveCount 2..8)
    m_c_k = np.take_along_axis(m_c, top_k_cells, axis=1)
    m_t_k = np.take_along_axis(m_t, top_k_cells, axis=1)
    abs_dr_list = []
    signed_dr_list = []
    shift_ge_q_list = []
    for j in range(7):
        mc_idx = j + 2
        rc = _momoku_lmr_reduction_halfplies(m_c_k[:, j], depth=8, move_count=mc_idx)
        rt = _momoku_lmr_reduction_halfplies(m_t_k[:, j], depth=8, move_count=mc_idx)
        dr = rc - rt
        abs_dr_list.append(np.abs(dr))
        signed_dr_list.append(dr)
        shift_ge_q_list.append(np.abs(dr) >= 0.25)
    abs_dr = np.stack(abs_dr_list, axis=1)
    signed_dr = np.stack(signed_dr_list, axis=1)
    shift_ge_q = np.stack(shift_ge_q_list, axis=1)

    return {
        "name": name,
        "mean_dLSE": round(float(np.mean(dlse)), 4),
        "std_dLSE": round(float(np.std(dlse)), 4),
        "mae_dLSE": round(float(np.mean(np.abs(dlse))), 4),
        "raw_near_rmse": round(raw_near_rmse, 4),
        "centered_near_rmse": round(centered_near_rmse, 4),
        "near_shift_all": round(float(np.nanmean(mu_near_c - mu_near_t)), 4) if np.any(has_near) else 0.0,
        "ply_slope_drift": ply_slope_drift,
        "near_shift_by_ply": ply_shifts,
        "top1_agree_teacher_pct": round(float(np.mean(~disagree_mask) * 100.0), 2),
        "disagree_count": int(disagree_mask.sum()),
        "policy_prune": prune_stats,
        "policy_lmr_d8_ranks2_8": {
            "mean_signed_delta_halfply": round(float(np.mean(signed_dr)), 4),
            "mean_abs_delta_halfply": round(float(np.mean(abs_dr)), 4),
            "frac_shifted_ge_0p25_halfply": round(float(np.mean(shift_ge_q)), 4),
        },
    }


def build_excluded_d4_keys(
    oracle_rows: list[dict[str, Any]],
    opening_book_paths: list[Path],
) -> set[bytes]:
    """Build exact 8-symmetry D4 canonical key set from Oracle rows + all prefixes of opening books."""
    own_list: list[np.ndarray] = []
    opp_list: list[np.ndarray] = []

    for r in oracle_rows:
        o, p = moves_to_own_opp(r["moves"])
        own_list.append(o)
        opp_list.append(p)

    for book_path in opening_book_paths:
        if not book_path.is_file():
            raise FileNotFoundError(f"Opening book exclusion file not found: {book_path}")
        data = json.loads(book_path.read_text(encoding="utf-8"))
        entries = data.get("openings", data) if isinstance(data, dict) else data
        for item in entries:
            mvs = item.get("moves", item) if isinstance(item, dict) else item
            if not isinstance(mvs, list):
                continue
            valid_mvs = [str(m) for m in mvs if isinstance(m, str) and "," in m]
            for k in range(1, len(valid_mvs) + 1):
                o, p = moves_to_own_opp(valid_mvs[:k])
                own_list.append(o)
                opp_list.append(p)

    if not own_list:
        return set()
    own_arr = (np.stack(own_list, axis=0).reshape(-1, HW) != 0).astype(np.uint8)
    opp_arr = (np.stack(opp_list, axis=0).reshape(-1, HW) != 0).astype(np.uint8)
    keys = _d4_canonical_keys_58(own_arr, opp_arr)
    return {bytes(k) for k in keys}


def extract_feature_matrix(layer0: np.ndarray, layer1: np.ndarray, feature_source: str) -> np.ndarray:
    """Convert quantized int8 features into exact Momoku float32 feature vectors."""
    l0 = layer0.view(np.uint8).astype(np.float64) / 128.0
    l1 = layer1.view(np.uint8).astype(np.float64) / 128.0
    if feature_source == "layer0_i8_div128":
        return l0
    if feature_source == "layer1_i8_div128":
        return l1
    if feature_source == "layer0_layer1_i8_div128":
        return np.concatenate([l0, l1], axis=1)
    raise ValueError(f"Unknown feature_source: {feature_source!r}")


def fit_ridge_closed_form(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge regression with unpenalized intercept: y_hat = X @ w + b."""
    x_mean = np.mean(X, axis=0)
    y_mean = float(np.mean(y))
    Xc = X - x_mean[None, :]
    yc = y - y_mean
    d = X.shape[1]
    xtx = Xc.T @ Xc
    xtx[np.diag_indices(d)] += float(alpha) * float(X.shape[0])
    xty = Xc.T @ yc
    w = np.linalg.solve(xtx, xty)
    b = y_mean - float(x_mean @ w)
    return w.astype(np.float32), float(np.float32(b))


def predict_ridge(X: np.ndarray, w: np.ndarray, b: float) -> np.ndarray:
    """Predict in float32 matching C++ inference."""
    return (X.astype(np.float32) @ w.astype(np.float32)) + np.float32(b)


def load_oracle_boards(oracle_path: Path) -> tuple[list[dict[str, Any]], str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load Oracle JSONL and return (rows, sha, own, opp, plies, is_only, oracle_top1_cells)."""
    rows, sha = load_oracle_benchmark(oracle_path)
    n = len(rows)
    own = np.zeros((n, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    opp = np.zeros((n, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    plies = np.zeros(n, dtype=np.int32)
    has_only = all("is_only_move" in r for r in rows)
    is_only = np.zeros(n, dtype=bool)
    ora_top1 = np.zeros(n, dtype=np.int32)
    for i, r in enumerate(rows):
        o, p = moves_to_own_opp(r["moves"])
        own[i] = o
        opp[i] = p
        plies[i] = len(r["moves"])
        is_only[i] = bool(r["is_only_move"]) if has_only else (float(r["oracle_mcts_policy"][0][1]) >= 0.80)
        mv_s = str(r["oracle_mcts_policy"][0][0])
        xs, ys = mv_s.split(",")
        ora_top1[i] = int(ys) * BOARD_SIZE + int(xs)
    return rows, sha, own, opp, plies, is_only, ora_top1


def cmd_counterfactual(args: argparse.Namespace) -> int:
    rows, oracle_sha, own, opp, plies, is_only, ora_top1 = load_oracle_boards(Path(args.oracle))
    teacher = Mix9sVQPolicyModel(Path(args.teacher))
    student = Mix9sVQPolicyModel(Path(args.student))

    out_t = teacher.forward_policy(own, opp, batch_size=args.batch_size, device=args.device)
    out_s = student.forward_policy(own, opp, batch_size=args.batch_size, device=args.device)

    parity: dict[str, Any] = {}
    if args.engine:
        eng = Path(args.engine)
        parity["teacher_uci"] = verify_against_uci_policy(teacher, eng, rows, own, opp, out_t["raw_logits"])
        parity["student_uci"] = verify_against_uci_policy(student, eng, rows, own, opp, out_s["raw_logits"])
    if args.batch_eval_bin:
        be = Path(args.batch_eval_bin)
        parity["teacher_batch_eval"] = verify_against_batch_eval_lse(teacher, be, own, opp, out_t["raw_logits"])
        parity["student_batch_eval"] = verify_against_batch_eval_lse(student, be, own, opp, out_s["raw_logits"])

    n = len(rows)
    occ = (own.reshape(n, HW) != 0) | (opp.reshape(n, HW) != 0)
    empty = ~occ
    near = (occ.astype(np.int32) @ _NEAR_ADJ.astype(np.int32) > 0) & empty
    has_near = near.sum(axis=1) > 0

    z_t = out_t["raw_logits"].astype(np.float64)
    z_s = out_s["raw_logits"].astype(np.float64)

    lse_t = compute_empty_lse(z_t, empty)
    lse_s = compute_empty_lse(z_s, empty)
    e_cnt = np.maximum(empty.sum(axis=1), 1)
    mu_e_t = np.sum(np.where(empty, z_t, 0.0), axis=1) / e_cnt
    mu_e_s = np.sum(np.where(empty, z_s, 0.0), axis=1) / e_cnt
    near_cnt = np.maximum(near.sum(axis=1), 1)
    mu_n_t = np.where(has_near, np.sum(np.where(near, z_t, 0.0), axis=1) / near_cnt, mu_e_t)
    mu_n_s = np.where(has_near, np.sum(np.where(near, z_s, 0.0), axis=1) / near_cnt, mu_e_s)
    global_near_shift = float(np.mean((mu_n_s - mu_n_t)[has_near])) if np.any(has_near) else 0.0

    anatomy: dict[str, Any] = {
        "teacher": compute_225_anatomy(z_t, own, opp, plies, is_only),
        "student": compute_225_anatomy(z_s, own, opp, plies, is_only),
    }

    variants: list[dict[str, Any]] = [
        evaluate_counterfactual_variant("R0_raw", z_s, z_t, own, opp, plies, is_only, ora_top1),
        evaluate_counterfactual_variant("R1_global_shift", z_s - global_near_shift, z_t, own, opp, plies, is_only, ora_top1),
        evaluate_counterfactual_variant("R2_exact_dLSE", z_s + (lse_t - lse_s)[:, None], z_t, own, opp, plies, is_only, ora_top1),
        evaluate_counterfactual_variant("R3_exact_dmuE", z_s + (mu_e_t - mu_e_s)[:, None], z_t, own, opp, plies, is_only, ora_top1),
        evaluate_counterfactual_variant("R4_exact_dmuNear", z_s + (mu_n_t - mu_n_s)[:, None], z_t, own, opp, plies, is_only, ora_top1),
        evaluate_counterfactual_variant("R5_teacher", z_t, z_t, own, opp, plies, is_only, ora_top1),
    ]

    if args.extra_student:
        extra = Mix9sVQPolicyModel(Path(args.extra_student))
        out_e = extra.forward_policy(own, opp, batch_size=args.batch_size, device=args.device)
        if args.engine:
            parity["extra_student_uci"] = verify_against_uci_policy(extra, Path(args.engine), rows, own, opp, out_e["raw_logits"])
        if args.batch_eval_bin:
            parity["extra_student_batch_eval"] = verify_against_batch_eval_lse(
                extra, Path(args.batch_eval_bin), own, opp, out_e["raw_logits"]
            )
        anatomy["extra_student"] = compute_225_anatomy(out_e["raw_logits"], own, opp, plies, is_only)
        variants.append(
            evaluate_counterfactual_variant(
                "E_extra_student", out_e["raw_logits"], z_t, own, opp, plies, is_only, ora_top1
            )
        )

    report = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "oracle_path": str(args.oracle),
        "oracle_sha256": oracle_sha,
        "oracle_count": n,
        "teacher": {"path": str(args.teacher), "sha256": teacher.sha256},
        "student": {"path": str(args.student), "sha256": student.sha256},
        "global_near_shift": round(global_near_shift, 6),
        "uci_parity": parity,
        "anatomy_225": anatomy,
        "counterfactuals": variants,
    }
    out_path = Path(args.output)
    _refuse_symlink_or_junction(out_path, "output report")
    _atomic_write_bytes(out_path, (json.dumps(report, indent=2, sort_keys=False) + "\n").encode("utf-8"))
    print(f"Wrote counterfactual report -> {out_path}")
    for v in variants:
        d4 = v["policy_prune"]["d4"]
        lmr = v["policy_lmr_d8_ranks2_8"]
        slope_s = f"{v['ply_slope_drift']:+.3f}" if v["ply_slope_drift"] is not None else "  n/a"
        print(
            f"  {v['name']:18s} | std(dLSE)={v['std_dLSE']:.3f} | nearRMSE={v['raw_near_rmse']:.3f} "
            f"(cent={v['centered_near_rmse']:.3f}) | slope={slope_s} | "
            f"d4 sec={d4['mean_sec_survivors_all']:.2f} t1_dis={d4['teacher_top1_disagree_survival_pct']}% | "
            f"LMR |dr|={lmr['mean_abs_delta_halfply']:.3f}"
        )
    return 0


def cmd_fit_gauge(args: argparse.Namespace) -> int:
    rows, oracle_sha, ora_own, ora_opp, ora_plies, ora_only, ora_top1 = load_oracle_boards(Path(args.oracle))
    teacher = Mix9sVQPolicyModel(Path(args.teacher))
    student = Mix9sVQPolicyModel(Path(args.student))

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Build strict D4 holdout exclusion set (Oracle + all prefixes of opening books)
    book_paths = [Path(p) for p in (args.exclude_openings or [])]
    excluded_keys = build_excluded_d4_keys(rows, book_paths)

    # 2. Sample non-eval shards from dataset (must contain policyLseN)
    ds_dir = Path(args.dataset)
    shards = sorted(p for p in ds_dir.glob("*.npz") if p.is_file())
    if not shards:
        raise FileNotFoundError(f"No .npz shards found in {ds_dir}")
    manifest_path = ds_dir / "manifest.json"
    dataset_build_id = None
    label_teacher_sha: str | None = None
    if manifest_path.is_file():
        mf_obj = json.loads(manifest_path.read_text(encoding="utf-8"))
        dataset_build_id = mf_obj.get("build_id")
        vr = mf_obj.get("value_relabel")
        if isinstance(vr, dict) and vr.get("weight_sha256"):
            label_teacher_sha = str(vr["weight_sha256"])

    if label_teacher_sha and label_teacher_sha != teacher.sha256 and not args.allow_cross_teacher:
        raise ValueError(
            f"Dataset policyLseN teacher SHA-256 ({label_teacher_sha[:12]}) does not match "
            f"--teacher ({teacher.sha256[:12]}). Pass --allow-cross-teacher to allow cross-teacher evaluation."
        )

    rng = np.random.default_rng(int(args.seed))
    shard_order = list(shards)
    rng.shuffle(shard_order)

    max_samples = int(args.max_samples)
    per_shard_cap = int(args.max_per_shard)
    # When multiple shards are available, ensure at least 2 shards are sampled so
    # train/val split never silently collapses to single-shard row fallback.
    if len(shard_order) >= 2 and per_shard_cap > 0 and max_samples <= per_shard_cap:
        eff_per_shard_cap = max(1, max_samples // 2)
    else:
        eff_per_shard_cap = per_shard_cap
    l0_chunks, l1_chunks, y_chunks, shard_id_chunks = [], [], [], []
    total_kept = 0
    total_excluded_d4 = 0
    total_skipped_invalid = 0
    used_shards: list[str] = []

    for s_idx, sp in enumerate(shard_order):
        if total_kept >= max_samples:
            break
        with np.load(sp) as npz:
            if "policyLseN" not in npz:
                raise KeyError(f"Shard {sp} missing 'policyLseN' (required for fit-gauge)")
            packed = np.asarray(npz["binaryInputNCHWPacked"], dtype=np.uint8)
            tgt_lse = np.asarray(npz["policyLseN"], dtype=np.float64).reshape(-1)

        own_b, opp_b = unpack_packed_boards(packed)
        n_rows = own_b.shape[0]
        occ = (own_b.reshape(n_rows, HW) != 0) | (opp_b.reshape(n_rows, HW) != 0)
        empty = ~occ
        valid = occ.any(axis=1) & empty.any(axis=1) & np.isfinite(tgt_lse)
        total_skipped_invalid += int((~valid).sum())

        # Exclude any row matching D4 key of Oracle or opening books
        keys = _d4_canonical_keys_58(
            (own_b.reshape(n_rows, HW) != 0).astype(np.uint8),
            (opp_b.reshape(n_rows, HW) != 0).astype(np.uint8),
        )
        not_leaked = np.array([bytes(k) not in excluded_keys for k in keys], dtype=bool)
        total_excluded_d4 += int((valid & (~not_leaked)).sum())
        keep_idx = np.flatnonzero(valid & not_leaked)
        if keep_idx.size == 0:
            continue

        remaining = max_samples - total_kept
        take = remaining if eff_per_shard_cap <= 0 else min(remaining, eff_per_shard_cap)
        if keep_idx.size > take:
            keep_idx = rng.choice(keep_idx, size=take, replace=False)
            keep_idx.sort()

        own_k = own_b[keep_idx]
        opp_k = opp_b[keep_idx]
        empty_k = empty[keep_idx]
        tgt_k = tgt_lse[keep_idx]

        out_k = student.forward_policy(own_k, opp_k, batch_size=args.batch_size, device=args.device)
        raw_lse_k = compute_empty_lse(out_k["raw_logits"], empty_k)
        delta_k = tgt_k - raw_lse_k

        l0_chunks.append(out_k["layer0"])
        l1_chunks.append(out_k["layer1"])
        y_chunks.append(delta_k.astype(np.float64))
        shard_id_chunks.append(np.full(keep_idx.size, s_idx, dtype=np.int32))
        total_kept += int(keep_idx.size)
        used_shards.append(sp.name)

    if total_kept < 100:
        raise RuntimeError(f"Insufficient non-excluded samples for gauge fit: {total_kept}")

    l0_all = np.concatenate(l0_chunks, axis=0)
    l1_all = np.concatenate(l1_chunks, axis=0)
    y_all = np.concatenate(y_chunks, axis=0)
    sid_all = np.concatenate(shard_id_chunks, axis=0)

    # Shard-grouped train/val split (note: build_dataset randomly assigns rows across
    # shards, so shard-grouped splitting separates shards cleanly without guaranteeing
    # full game-level isolation; true out-of-distribution evaluation uses held-out Oracle).
    uniq_sids = np.unique(sid_all)
    if uniq_sids.size >= 2:
        n_val_shards = max(1, int(round(0.10 * uniq_sids.size)))
        val_sids = set(uniq_sids[-n_val_shards:].tolist())
        val_mask = np.isin(sid_all, list(val_sids))
        train_mask = ~val_mask
        split_mode = "shard_grouped"
    else:
        split = int(0.90 * total_kept)
        train_mask = np.zeros(total_kept, dtype=bool)
        train_mask[:split] = True
        val_mask = ~train_mask
        split_mode = "row_fallback_single_shard"
        print("WARNING: only 1 valid shard sampled; falling back to 90/10 row split.", file=sys.stderr)

    # 3. Evaluate frozen teacher & student on held-out Oracle
    ora_t = teacher.forward_policy(ora_own, ora_opp, batch_size=args.batch_size, device=args.device)
    ora_s = student.forward_policy(ora_own, ora_opp, batch_size=args.batch_size, device=args.device)

    parity: dict[str, Any] = {}
    if args.engine:
        eng = Path(args.engine)
        parity["teacher_uci"] = verify_against_uci_policy(teacher, eng, rows, ora_own, ora_opp, ora_t["raw_logits"])
        parity["student_uci"] = verify_against_uci_policy(student, eng, rows, ora_own, ora_opp, ora_s["raw_logits"])
    if args.batch_eval_bin:
        be = Path(args.batch_eval_bin)
        parity["teacher_batch_eval"] = verify_against_batch_eval_lse(teacher, be, ora_own, ora_opp, ora_t["raw_logits"])
        parity["student_batch_eval"] = verify_against_batch_eval_lse(student, be, ora_own, ora_opp, ora_s["raw_logits"])

    ora_occ = (ora_own.reshape(len(rows), HW) != 0) | (ora_opp.reshape(len(rows), HW) != 0)
    ora_empty = ~ora_occ
    ora_z_t = ora_t["raw_logits"].astype(np.float64)
    ora_z_s = ora_s["raw_logits"].astype(np.float64)
    ora_lse_t = compute_empty_lse(ora_z_t, ora_empty)
    ora_lse_s = compute_empty_lse(ora_z_s, ora_empty)
    ora_y_true = ora_lse_t - ora_lse_s

    # Reference R0 & R2 & R5 on Oracle
    ref_variants = [
        evaluate_counterfactual_variant("R0_raw", ora_z_s, ora_z_t, ora_own, ora_opp, ora_plies, ora_only, ora_top1),
        evaluate_counterfactual_variant(
            "R2_exact_dLSE", ora_z_s + ora_y_true[:, None], ora_z_t, ora_own, ora_opp, ora_plies, ora_only, ora_top1
        ),
        evaluate_counterfactual_variant("R5_teacher", ora_z_t, ora_z_t, ora_own, ora_opp, ora_plies, ora_only, ora_top1),
    ]

    # 4. Fit closed-form ridge models across all 3 feature sources
    fit_results: dict[str, Any] = {}
    for feat_src in FEATURE_SOURCES:
        X_all = extract_feature_matrix(l0_all, l1_all, feat_src)
        X_tr, y_tr = X_all[train_mask], y_all[train_mask]
        X_va, y_va = X_all[val_mask], y_all[val_mask]

        best_alpha = RIDGE_ALPHAS[0]
        best_val_rmse = float("inf")
        best_w: np.ndarray | None = None
        best_b = 0.0
        alpha_sweep = []
        for alpha in RIDGE_ALPHAS:
            w, b = fit_ridge_closed_form(X_tr, y_tr, alpha)
            pred_va = predict_ridge(X_va, w, b).astype(np.float64)
            rmse_va = float(np.sqrt(np.mean((pred_va - y_va) ** 2)))
            ss_tot_va = float(np.sum((y_va - np.mean(y_va)) ** 2))
            r2_va = round(1.0 - float(np.sum((pred_va - y_va) ** 2)) / ss_tot_va, 5) if ss_tot_va > 1e-12 else None
            alpha_sweep.append({"alpha": alpha, "val_rmse": round(rmse_va, 5), "val_r2": r2_va})
            if rmse_va < best_val_rmse:
                best_val_rmse = rmse_va
                best_alpha = alpha
                best_w = w
                best_b = b
        assert best_w is not None

        # Evaluate on train, val, and held-out Oracle
        pred_tr = predict_ridge(X_tr, best_w, best_b).astype(np.float64)
        pred_va = predict_ridge(X_va, best_w, best_b).astype(np.float64)
        X_ora = extract_feature_matrix(ora_s["layer0"], ora_s["layer1"], feat_src)
        pred_ora = predict_ridge(X_ora, best_w, best_b).astype(np.float64)

        ss_tot_ora = float(np.sum((ora_y_true - np.mean(ora_y_true)) ** 2))
        ora_r2 = round(1.0 - float(np.sum((pred_ora - ora_y_true) ** 2)) / ss_tot_ora, 5) if ss_tot_ora > 1e-12 else None
        ora_rmse = float(np.sqrt(np.mean((pred_ora - ora_y_true) ** 2)))

        # Verify exact losslessness:
        #   1. softmax / KL invariance under z' = z + c(x)
        #   2. integer orderScore + round(52 * c(x)) preserves 100% of candidate relative diffs
        z_shifted = ora_z_s + pred_ora[:, None]
        lse_shifted = compute_empty_lse(z_shifted, ora_empty)
        logp_raw = np.where(ora_empty, ora_z_s - ora_lse_s[:, None], 0.0)
        logp_shifted = np.where(ora_empty, z_shifted - lse_shifted[:, None], 0.0)
        max_logp_diff = float(np.max(np.abs(logp_raw - logp_shifted)))

        shift_int = np.rint(pred_ora * float(DEFAULT_NNUE_POLICY_WEIGHT)).astype(np.int64)
        base_m = _momoku_integer_move_scores(ora_z_s)
        prun_m = _momoku_integer_move_scores(ora_z_s, shift_int=shift_int)
        int_diff_preserved = bool(np.all((prun_m - prun_m[:, :1]) == (base_m - base_m[:, :1])))

        cf_oracle = evaluate_counterfactual_variant(
            f"R_fit_{feat_src}",
            z_shifted,
            ora_z_t,
            ora_own,
            ora_opp,
            ora_plies,
            ora_only,
            ora_top1,
            shift_int=shift_int,
            base_logits_for_int=ora_z_s,
        )

        sidecar = {
            "schema_version": SCHEMA_VERSION,
            "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "base_weight_sha256": student.sha256,
            "base_weight_name": student.weight_path.name,
            "label_teacher_weight_sha256": label_teacher_sha,
            "eval_teacher_weight_sha256": teacher.sha256,
            "teacher_weight_sha256": label_teacher_sha or teacher.sha256,
            "feature_source": feat_src,
            "input_dim": int(best_w.shape[0]),
            "param_count": int(best_w.shape[0] + 1),
            "weights": [float(v) for v in best_w.tolist()],
            "bias": float(best_b),
            "ridge_alpha": best_alpha,
            "fit_dataset_build_id": dataset_build_id,
            "fit_samples_train": int(train_mask.sum()),
            "fit_samples_val": int(val_mask.sum()),
            "val_rmse": round(best_val_rmse, 5),
            "oracle_holdout_rmse": round(ora_rmse, 5),
            "oracle_holdout_r2": ora_r2,
            "lossless_checks": {
                "max_abs_empty_logp_diff": max_logp_diff,
                "int_group_a_relative_order_exact": int_diff_preserved,
            },
        }
        sidecar_path = out_dir / f"gauge_sidecar_{feat_src}.json"
        _refuse_symlink_or_junction(sidecar_path, "sidecar output")
        _atomic_write_bytes(sidecar_path, (json.dumps(sidecar, indent=2) + "\n").encode("utf-8"))

        fit_results[feat_src] = {
            "sidecar_path": str(sidecar_path),
            "param_count": int(best_w.shape[0] + 1),
            "best_alpha": best_alpha,
            "train_rmse": round(float(np.sqrt(np.mean((pred_tr - y_tr) ** 2))), 5),
            "val_rmse": round(best_val_rmse, 5),
            "oracle_rmse": round(ora_rmse, 5),
            "oracle_r2": ora_r2,
            "lossless_checks": sidecar["lossless_checks"],
            "alpha_sweep": alpha_sweep,
            "oracle_counterfactual": cf_oracle,
        }

    summary = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "student": {"path": str(args.student), "sha256": student.sha256},
        "teacher": {"path": str(args.teacher), "sha256": teacher.sha256},
        "oracle": {"path": str(args.oracle), "sha256": oracle_sha, "count": len(rows)},
        "dataset": {
            "path": str(ds_dir),
            "build_id": dataset_build_id,
            "label_teacher_weight_sha256": label_teacher_sha,
            "eval_teacher_weight_sha256": teacher.sha256,
            "split_mode": split_mode,
            "shards_used": used_shards,
            "total_kept": total_kept,
            "train_count": int(train_mask.sum()),
            "val_count": int(val_mask.sum()),
            "excluded_d4_matches": total_excluded_d4,
            "skipped_invalid_rows": total_skipped_invalid,
            "exclude_openings": [str(p) for p in book_paths],
            "excluded_d4_key_count": len(excluded_keys),
            "target_dLSE_mean": round(float(np.mean(y_all)), 4),
            "target_dLSE_std": round(float(np.std(y_all)), 4),
        },
        "uci_parity": parity,
        "oracle_references": ref_variants,
        "fitted_models": fit_results,
    }
    summary_path = out_dir / "fit_gauge_report.json"
    _refuse_symlink_or_junction(summary_path, "fit summary output")
    _atomic_write_bytes(summary_path, (json.dumps(summary, indent=2) + "\n").encode("utf-8"))
    print(f"Wrote fit-gauge report -> {summary_path}")
    for r in ref_variants:
        slope_s = f"{r['ply_slope_drift']:+.3f}" if r["ply_slope_drift"] is not None else "  n/a"
        print(
            f"  [REF] {r['name']:24s} | std(dLSE)={r['std_dLSE']:.3f} | nearRMSE={r['raw_near_rmse']:.3f} | "
            f"slope={slope_s} | d4 sec={r['policy_prune']['d4']['mean_sec_survivors_all']:.2f} | "
            f"LMR |dr|={r['policy_lmr_d8_ranks2_8']['mean_abs_delta_halfply']:.3f}"
        )
    for feat_src, res in fit_results.items():
        cf = res["oracle_counterfactual"]
        slope_s = f"{cf['ply_slope_drift']:+.3f}" if cf["ply_slope_drift"] is not None else "  n/a"
        r2_s = f"{res['oracle_r2']:.4f}" if res["oracle_r2"] is not None else "   n/a"
        print(
            f"  [FIT] {feat_src:24s} | p={res['param_count']:3d} | valRMSE={res['val_rmse']:.3f} | "
            f"oraR2={r2_s} | std(dLSE)={cf['std_dLSE']:.3f} | nearRMSE={cf['raw_near_rmse']:.3f} | "
            f"slope={slope_s} | d4 sec={cf['policy_prune']['d4']['mean_sec_survivors_all']:.2f} | "
            f"LMR |dr|={cf['policy_lmr_d8_ranks2_8']['mean_abs_delta_halfply']:.3f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Mix9sVQ policy-gauge anatomy, counterfactuals, and frozen ridge fitter")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c1 = sub.add_parser("counterfactual", help="Run full 225-cell anatomy + R0..R5 counterfactuals on Oracle")
    c1.add_argument("--teacher", required=True, help="Teacher Mix9sVQ .bin.lz4 (e.g. OFFICIAL)")
    c1.add_argument("--student", required=True, help="Student Mix9sVQ .bin.lz4 (e.g. RAW)")
    c1.add_argument("--extra-student", default=None, help="Optional extra student Mix9sVQ .bin.lz4 (e.g. LSE)")
    c1.add_argument("--oracle", required=True, help="Frozen Oracle JSONL benchmark")
    c1.add_argument("--engine", default=None, help="Optional Momoku binary for UCI policy parity cross-check")
    c1.add_argument("--batch-eval-bin", default=None, help="Optional C++ nnue_batch_eval binary for exact LSE+prob parity check")
    c1.add_argument("--device", default="cpu", help="Inference device: cpu or cuda (default: cpu)")
    c1.add_argument("--batch-size", type=int, default=512, help="Forward batch size (default: 512)")
    c1.add_argument("--output", required=True, help="Output JSON report path")
    c1.set_defaults(func=cmd_counterfactual)

    c2 = sub.add_parser("fit-gauge", help="Fit frozen-model detached ridge scalar gauge compensators")
    c2.add_argument("--student", required=True, help="Frozen student Mix9sVQ .bin.lz4 (e.g. RAW)")
    c2.add_argument("--teacher", required=True, help="Teacher Mix9sVQ .bin.lz4 (e.g. OFFICIAL)")
    c2.add_argument("--dataset", required=True, help="Dataset directory containing policyLseN shards")
    c2.add_argument("--oracle", required=True, help="Frozen held-out Oracle JSONL benchmark")
    c2.add_argument("--exclude-openings", nargs="*", default=[], help="Opening book JSONs to exclude across D4")
    c2.add_argument("--engine", default=None, help="Optional Momoku binary for UCI policy parity cross-check")
    c2.add_argument("--batch-eval-bin", default=None, help="Optional C++ nnue_batch_eval binary for exact LSE+prob parity check")
    c2.add_argument("--max-samples", type=int, default=200000, help="Max non-excluded rows to fit (default: 200000)")
    c2.add_argument("--max-per-shard", type=int, default=10000, help="Max rows sampled per shard for shard diversity (0 = uncapped)")
    c2.add_argument("--allow-cross-teacher", action="store_true", help="Allow dataset policyLseN teacher SHA to differ from --teacher")
    c2.add_argument("--seed", type=int, default=20261226, help="Deterministic RNG seed")
    c2.add_argument("--device", default="cpu", help="Inference device: cpu or cuda (default: cpu)")
    c2.add_argument("--batch-size", type=int, default=1024, help="Forward batch size (default: 1024)")
    c2.add_argument("--output-dir", required=True, help="Output directory for sidecars and fit_gauge_report.json")
    c2.set_defaults(func=cmd_fit_gauge)

    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
