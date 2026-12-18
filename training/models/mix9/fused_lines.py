"""Fused gathers, Board-CTA mean4, and GPU 11-cell line encoding for the Mix9s line table.

One-past-end denotes wall padding. ``gather_rows_op`` is registered via
``torch.library.custom_op`` so TorchInductor ``reduce-overhead`` (CUDAGraphTrees)
can capture the entire directional tower into a single CUDA Graph on PyTorch >= 2.7
(including 2.14+cu132) without nested ``make_graphed_callables`` conflicts.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import subprocess
import threading

import numpy as np
import torch
import triton
import triton.language as tl


_EMPTY_LINE_CODES_11_15X15: dict[torch.device, torch.Tensor] = {}


def _get_empty_line_codes_11_15x15(device: torch.device) -> torch.Tensor:
    cached = _EMPTY_LINE_CODES_11_15X15.get(device)
    if cached is not None:
        return cached
    import line_encoding_cpp as codec

    empty_board = np.zeros((2, 15, 15), dtype=np.int8)
    empty_code = np.empty((4, 15, 15), dtype=np.int32)
    codec.transform_board_to_line_encoding(empty_board, empty_code, 11, raw_code=False)
    tensor = torch.from_numpy(empty_code.reshape(4, 225)).to(device=device, dtype=torch.int32)
    _EMPTY_LINE_CODES_11_15X15[device] = tensor
    return tensor


@triton.jit
def _encode_boards_11_15x15(board_ptr, empty_ptr, out_ptr, B):
    """Bit-exact GPU equivalent of line_encoding_cpp.transform_boards_to_line_encoding(len=11, 15x15)."""
    b = tl.program_id(0)
    if b >= B:
        return
    hw = tl.arange(0, 256)
    valid_cell = hw < 225
    y = hw // 15
    x = hw - y * 15
    b_base = b * 450

    c0 = tl.load(empty_ptr + 0 * 225 + hw, mask=valid_cell, other=0)
    c1 = tl.load(empty_ptr + 1 * 225 + hw, mask=valid_cell, other=0)
    c2 = tl.load(empty_ptr + 2 * 225 + hw, mask=valid_cell, other=0)
    c3 = tl.load(empty_ptr + 3 * 225 + hw, mask=valid_cell, other=0)

    pow3 = 59049
    for k in tl.static_range(11):
        step = k - 5
        # dir 0 (horizontal): (y, x + step)
        xx0 = x + step
        m0 = valid_cell & (xx0 >= 0) & (xx0 < 15)
        idx0 = y * 15 + xx0
        a0 = tl.load(board_ptr + b_base + idx0, mask=m0, other=0)
        o0 = tl.load(board_ptr + b_base + 225 + idx0, mask=m0, other=0)
        c0 += tl.where(a0 != 0, 1, tl.where(o0 != 0, 2, 0)) * pow3

        # dir 1 (vertical): (y + step, x)
        yy1 = y + step
        m1 = valid_cell & (yy1 >= 0) & (yy1 < 15)
        idx1 = yy1 * 15 + x
        a1 = tl.load(board_ptr + b_base + idx1, mask=m1, other=0)
        o1 = tl.load(board_ptr + b_base + 225 + idx1, mask=m1, other=0)
        c1 += tl.where(a1 != 0, 1, tl.where(o1 != 0, 2, 0)) * pow3

        # dir 2 (anti-diagonal x+y=const): (y - step, x + step)
        yy2 = y - step
        xx2 = x + step
        m2 = valid_cell & (yy2 >= 0) & (yy2 < 15) & (xx2 >= 0) & (xx2 < 15)
        idx2 = yy2 * 15 + xx2
        a2 = tl.load(board_ptr + b_base + idx2, mask=m2, other=0)
        o2 = tl.load(board_ptr + b_base + 225 + idx2, mask=m2, other=0)
        c2 += tl.where(a2 != 0, 1, tl.where(o2 != 0, 2, 0)) * pow3

        # dir 3 (main diagonal y-x=const): (y + step, x + step)
        yy3 = y + step
        xx3 = x + step
        m3 = valid_cell & (yy3 >= 0) & (yy3 < 15) & (xx3 >= 0) & (xx3 < 15)
        idx3 = yy3 * 15 + xx3
        a3 = tl.load(board_ptr + b_base + idx3, mask=m3, other=0)
        o3 = tl.load(board_ptr + b_base + 225 + idx3, mask=m3, other=0)
        c3 += tl.where(a3 != 0, 1, tl.where(o3 != 0, 2, 0)) * pow3

        pow3 = pow3 // 3

    out_base = b * 900
    tl.store(out_ptr + out_base + 0 * 225 + hw, c0, mask=valid_cell)
    tl.store(out_ptr + out_base + 1 * 225 + hw, c1, mask=valid_cell)
    tl.store(out_ptr + out_base + 2 * 225 + hw, c2, mask=valid_cell)
    tl.store(out_ptr + out_base + 3 * 225 + hw, c3, mask=valid_cell)


def encode_boards_to_lines(board_input: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Compute compressed 11-cell 4-direction line codes on GPU from [B, 2, 15, 15] boards."""
    if not board_input.is_cuda or board_input.ndim != 4 or tuple(board_input.shape[1:]) != (2, 15, 15):
        raise ValueError(
            f"Expected CUDA [B, 2, 15, 15] board_input, got {tuple(board_input.shape)} on {board_input.device}"
        )
    b = board_input.shape[0]
    boards = board_input.contiguous()
    if boards.dtype != torch.int8:
        boards = boards.to(torch.int8)
    if out is None:
        out = torch.empty((b, 4, 15, 15), dtype=torch.int32, device=boards.device)
    if b:
        empty_code = _get_empty_line_codes_11_15x15(boards.device)
        with torch.cuda.device(boards.device):
            _encode_boards_11_15x15[(b,)](boards, empty_code, out, b)
    return out


# ==================== Zero-Sync Fixed-Bucket Sorted Unique (Triton) ====================

NUM_LINE_CODES_11 = 442503
_UNIQUE_BLOCK_U = 2048
_UNIQUE_NUM_BLOCKS = (NUM_LINE_CODES_11 + _UNIQUE_BLOCK_U - 1) // _UNIQUE_BLOCK_U  # 217
_UNIQUE_NUM_BLOCKS_PAD = 256


@triton.jit
def _mark_seen_kernel(codes_ptr, seen_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    c = tl.load(codes_ptr + offs, mask=m, other=0)
    tl.store(seen_ptr + c, 1, mask=m)


@triton.jit
def _count_seen_blocks_kernel(seen_ptr, block_counts_ptr, NUM_CODES_C: tl.constexpr, BLOCK_U_C: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK_U_C + tl.arange(0, BLOCK_U_C)
    m = offs < NUM_CODES_C
    v = tl.load(seen_ptr + offs, mask=m, other=0).to(tl.int32)
    tl.store(block_counts_ptr + pid, tl.sum(v, axis=0))


@triton.jit
def _scan_block_counts_kernel(
    block_counts_ptr, block_offsets_ptr, n_unique_ptr, overflow_ptr,
    cap, NUM_BLOCKS_C: tl.constexpr, NUM_BLOCKS_PAD_C: tl.constexpr,
):
    offs = tl.arange(0, NUM_BLOCKS_PAD_C)
    m = offs < NUM_BLOCKS_C
    cnt = tl.load(block_counts_ptr + offs, mask=m, other=0)
    cs = tl.cumsum(cnt, axis=0)
    excl = cs - cnt
    tl.store(block_offsets_ptr + offs, excl, mask=m)
    total = tl.sum(cnt, axis=0)
    tl.store(n_unique_ptr, total)
    is_ov = tl.where(total > cap, 1, 0).to(tl.int32)
    prev_ov = tl.load(overflow_ptr)
    tl.store(overflow_ptr, prev_ov | is_ov)


@triton.jit
def _compact_seen_kernel(
    seen_ptr, block_offsets_ptr, u_out_ptr, code_to_slot_ptr,
    cap, NUM_CODES_C: tl.constexpr, BLOCK_U_C: tl.constexpr,
):
    pid = tl.program_id(0)
    offs = pid * BLOCK_U_C + tl.arange(0, BLOCK_U_C)
    m = offs < NUM_CODES_C
    v = tl.load(seen_ptr + offs, mask=m, other=0).to(tl.int32)
    base = tl.load(block_offsets_ptr + pid)
    slot = base + tl.cumsum(v, axis=0) - 1
    active = m & (v != 0)
    in_cap = active & (slot < cap)
    safe_slot = tl.minimum(slot, cap - 1)
    tl.store(u_out_ptr + safe_slot, offs.to(tl.int32), mask=in_cap)
    tl.store(code_to_slot_ptr + offs, safe_slot.to(tl.int32), mask=active)


@triton.jit
def _map_inverse_kernel(codes_ptr, code_to_slot_ptr, inv_ptr, N, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    m = offs < N
    c = tl.load(codes_ptr + offs, mask=m, other=0)
    slot = tl.load(code_to_slot_ptr + c, mask=m, other=0)
    tl.store(inv_ptr + offs, slot, mask=m)


def allocate_unique_scratch(cap: int, num_elements: int, device: torch.device) -> dict[str, torch.Tensor]:
    """Pre-allocate static CUDA buffers for zero-sync fixed-bucket sorted line deduplication."""
    return {
        "seen": torch.empty(NUM_LINE_CODES_11, dtype=torch.uint8, device=device),
        "code_to_slot": torch.empty(NUM_LINE_CODES_11, dtype=torch.int32, device=device),
        "block_counts": torch.empty(_UNIQUE_NUM_BLOCKS, dtype=torch.int32, device=device),
        "block_offsets": torch.empty(_UNIQUE_NUM_BLOCKS, dtype=torch.int32, device=device),
        "u_padded": torch.empty(cap, dtype=torch.int32, device=device),
        "inverse": torch.empty(num_elements, dtype=torch.int32, device=device),
        "n_unique": torch.empty((), dtype=torch.int32, device=device),
        "overflow": torch.zeros((), dtype=torch.int32, device=device),
    }


def unique_lines_fixed(
    codes_flat: torch.Tensor,
    cap: int,
    pad_code: int,
    scratch: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-D2H-sync bit-exact equivalent of ``torch.unique(codes_flat, sorted=True, return_inverse=True)``
    padded to fixed length ``cap`` with ``pad_code``.

    100% CUDA-Graph capturable. Sets ``scratch['overflow'] |= (n_unique > cap)``
    so callers can detect bucket overflow without per-step host syncs.
    """
    n = int(codes_flat.numel())
    seen = scratch["seen"]
    c2s = scratch["code_to_slot"]
    bc = scratch["block_counts"]
    bo = scratch["block_offsets"]
    u_out = scratch["u_padded"]
    inv = scratch["inverse"]
    n_u = scratch["n_unique"]
    ov = scratch["overflow"]
    with torch.cuda.device(codes_flat.device):
        seen.zero_()
        u_out.fill_(pad_code)
        if n > 0:
            _mark_seen_kernel[(triton.cdiv(n, 1024),)](
                codes_flat, seen, n, BLOCK=1024, num_warps=4
            )
            _count_seen_blocks_kernel[(_UNIQUE_NUM_BLOCKS,)](
                seen, bc, NUM_CODES_C=NUM_LINE_CODES_11, BLOCK_U_C=_UNIQUE_BLOCK_U, num_warps=4
            )
            _scan_block_counts_kernel[(1,)](
                bc, bo, n_u, ov, cap,
                NUM_BLOCKS_C=_UNIQUE_NUM_BLOCKS, NUM_BLOCKS_PAD_C=_UNIQUE_NUM_BLOCKS_PAD, num_warps=1,
            )
            _compact_seen_kernel[(_UNIQUE_NUM_BLOCKS,)](
                seen, bo, u_out, c2s, cap,
                NUM_CODES_C=NUM_LINE_CODES_11, BLOCK_U_C=_UNIQUE_BLOCK_U, num_warps=4,
            )
            _map_inverse_kernel[(triton.cdiv(n, 1024),)](
                codes_flat, c2s, inv, n, BLOCK=1024, num_warps=4
            )
        else:
            n_u.zero_()
    return u_out, inv, n_u


@triton.jit
def _gather(src, idx, dst, rows, count, C: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    j = tl.load(idx + i, mask=i < count, other=-1).to(tl.int32)
    valid = (j >= 0) & (j < rows)
    x = tl.load(src + j[:, None] * C + c[None, :], mask=valid[:, None], other=0)
    tl.store(dst + i[:, None] * C + c[None, :], x, mask=i[:, None] < count)


@triton.jit
def _scatter(grad, idx, accum, rows, count, C: tl.constexpr, R: tl.constexpr):
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    j = tl.load(idx + i, mask=i < count, other=-1).to(tl.int32)
    valid = (j >= 0) & (j < rows)
    g = tl.load(grad + i[:, None] * C + c[None, :], mask=i[:, None] < count, other=0)
    tl.atomic_add(accum + j[:, None] * C + c[None, :], g.to(tl.float32),
                  mask=valid[:, None], sem="relaxed")


@triton.jit
def _gather_dchw(src, idx, dst, rows, count, HW: tl.constexpr, C: tl.constexpr, R: tl.constexpr):
    """Fused gather + layout transpose from [B*D*HW, C] -> contiguous [B*D, C, HW]."""
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    in_bounds = i < count
    j = tl.load(idx + i, mask=in_bounds, other=-1).to(tl.int32)
    valid = in_bounds & (j >= 0) & (j < rows)
    x = tl.load(src + j[:, None] * C + c[None, :], mask=valid[:, None], other=0)
    s = i // HW
    hw = i - s * HW
    dst_off = (s[:, None] * C + c[None, :]) * HW + hw[:, None]
    tl.store(dst + dst_off, x, mask=in_bounds[:, None])


@triton.jit
def _scatter_dchw(grad, idx, accum, rows, count, HW: tl.constexpr, C: tl.constexpr, R: tl.constexpr):
    """Backward for _gather_dchw: reads contiguous [B*D, C, HW] and atomic-adds into FP32 [rows, C]."""
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    in_bounds = i < count
    j = tl.load(idx + i, mask=in_bounds, other=-1).to(tl.int32)
    valid = in_bounds & (j >= 0) & (j < rows)
    s = i // HW
    hw = i - s * HW
    src_off = (s[:, None] * C + c[None, :]) * HW + hw[:, None]
    g = tl.load(grad + src_off, mask=in_bounds[:, None], other=0)
    tl.atomic_add(accum + j[:, None] * C + c[None, :], g.to(tl.float32),
                  mask=valid[:, None], sem="relaxed")


@triton.jit
def _gather_mean4_chw(
    src1, idx1, src2, idx2, dst,
    rows1, rows2, count,
    HW: tl.constexpr, C: tl.constexpr, R: tl.constexpr,
):
    """Fused 4-direction gather + mean directly into contiguous [B, C, HW]."""
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    in_bounds = i < count
    b = i // HW
    hw = i - b * HW
    base = b * (2 * HW) + hw
    j0 = tl.load(idx1 + base, mask=in_bounds, other=-1).to(tl.int32)
    j1 = tl.load(idx1 + base + HW, mask=in_bounds, other=-1).to(tl.int32)
    j2 = tl.load(idx2 + base, mask=in_bounds, other=-1).to(tl.int32)
    j3 = tl.load(idx2 + base + HW, mask=in_bounds, other=-1).to(tl.int32)
    v0 = in_bounds & (j0 >= 0) & (j0 < rows1)
    v1 = in_bounds & (j1 >= 0) & (j1 < rows1)
    v2 = in_bounds & (j2 >= 0) & (j2 < rows2)
    v3 = in_bounds & (j3 >= 0) & (j3 < rows2)
    x0 = tl.load(src1 + j0[:, None] * C + c[None, :], mask=v0[:, None], other=0).to(tl.float32)
    x1 = tl.load(src1 + j1[:, None] * C + c[None, :], mask=v1[:, None], other=0).to(tl.float32)
    x2 = tl.load(src2 + j2[:, None] * C + c[None, :], mask=v2[:, None], other=0).to(tl.float32)
    x3 = tl.load(src2 + j3[:, None] * C + c[None, :], mask=v3[:, None], other=0).to(tl.float32)
    out = (x0 + x1 + x2 + x3) * 0.25
    dst_off = (b[:, None] * C + c[None, :]) * HW + hw[:, None]
    tl.store(dst + dst_off, out.to(dst.dtype.element_ty), mask=in_bounds[:, None])


@triton.jit
def _scatter_mean4_chw(
    grad, idx1, idx2, accum1, accum2,
    rows1, rows2, count,
    HW: tl.constexpr, C: tl.constexpr, R: tl.constexpr,
):
    """Backward for _gather_mean4_chw: reads [B, C, HW] once and atomic-adds 0.25*grad to both tables."""
    i = tl.program_id(0) * R + tl.arange(0, R)
    c = tl.arange(0, C)
    in_bounds = i < count
    b = i // HW
    hw = i - b * HW
    src_off = (b[:, None] * C + c[None, :]) * HW + hw[:, None]
    g = tl.load(grad + src_off, mask=in_bounds[:, None], other=0).to(tl.float32) * 0.25
    base = b * (2 * HW) + hw
    j0 = tl.load(idx1 + base, mask=in_bounds, other=-1).to(tl.int32)
    j1 = tl.load(idx1 + base + HW, mask=in_bounds, other=-1).to(tl.int32)
    j2 = tl.load(idx2 + base, mask=in_bounds, other=-1).to(tl.int32)
    j3 = tl.load(idx2 + base + HW, mask=in_bounds, other=-1).to(tl.int32)
    v0 = in_bounds & (j0 >= 0) & (j0 < rows1)
    v1 = in_bounds & (j1 >= 0) & (j1 < rows1)
    v2 = in_bounds & (j2 >= 0) & (j2 < rows2)
    v3 = in_bounds & (j3 >= 0) & (j3 < rows2)
    tl.atomic_add(accum1 + j0[:, None] * C + c[None, :], g, mask=v0[:, None], sem="relaxed")
    tl.atomic_add(accum1 + j1[:, None] * C + c[None, :], g, mask=v1[:, None], sem="relaxed")
    tl.atomic_add(accum2 + j2[:, None] * C + c[None, :], g, mask=v2[:, None], sem="relaxed")
    tl.atomic_add(accum2 + j3[:, None] * C + c[None, :], g, mask=v3[:, None], sem="relaxed")


@triton.jit
def _gather_mean4_board(
    src1, idx1, src2, idx2, dst,
    rows1, rows2,
    HW: tl.constexpr, C: tl.constexpr, HW_PAD: tl.constexpr, CB: tl.constexpr,
):
    """Board-CTA coalesced gather_mean4_chw: writes contiguous [CB, HW] slices along HW (8.6x faster)."""
    b = tl.program_id(0)
    cb = tl.program_id(1)
    hw = tl.arange(0, HW_PAD)
    c = cb * CB + tl.arange(0, CB)
    m_hw = hw < HW
    base = b * (2 * HW) + hw
    j0 = tl.load(idx1 + base, mask=m_hw, other=-1).to(tl.int32)
    j1 = tl.load(idx1 + base + HW, mask=m_hw, other=-1).to(tl.int32)
    j2 = tl.load(idx2 + base, mask=m_hw, other=-1).to(tl.int32)
    j3 = tl.load(idx2 + base + HW, mask=m_hw, other=-1).to(tl.int32)
    v0 = m_hw & (j0 >= 0) & (j0 < rows1)
    v1 = m_hw & (j1 >= 0) & (j1 < rows1)
    v2 = m_hw & (j2 >= 0) & (j2 < rows2)
    v3 = m_hw & (j3 >= 0) & (j3 < rows2)
    x0 = tl.load(src1 + j0[None, :] * C + c[:, None], mask=v0[None, :], other=0).to(tl.float32)
    x1 = tl.load(src1 + j1[None, :] * C + c[:, None], mask=v1[None, :], other=0).to(tl.float32)
    x2 = tl.load(src2 + j2[None, :] * C + c[:, None], mask=v2[None, :], other=0).to(tl.float32)
    x3 = tl.load(src2 + j3[None, :] * C + c[:, None], mask=v3[None, :], other=0).to(tl.float32)
    out = (x0 + x1 + x2 + x3) * 0.25
    dst_off = (b * C + c[:, None]) * HW + hw[None, :]
    tl.store(dst + dst_off, out.to(dst.dtype.element_ty), mask=m_hw[None, :])


@triton.jit
def _scatter_mean4_board(
    grad, idx1, idx2, accum1, accum2,
    rows1, rows2,
    HW: tl.constexpr, C: tl.constexpr, HW_PAD: tl.constexpr, CB: tl.constexpr,
):
    """Board-CTA coalesced backward for _gather_mean4_board."""
    b = tl.program_id(0)
    cb = tl.program_id(1)
    hw = tl.arange(0, HW_PAD)
    c = cb * CB + tl.arange(0, CB)
    m_hw = hw < HW
    src_off = (b * C + c[:, None]) * HW + hw[None, :]
    g = tl.load(grad + src_off, mask=m_hw[None, :], other=0).to(tl.float32) * 0.25
    base = b * (2 * HW) + hw
    j0 = tl.load(idx1 + base, mask=m_hw, other=-1).to(tl.int32)
    j1 = tl.load(idx1 + base + HW, mask=m_hw, other=-1).to(tl.int32)
    j2 = tl.load(idx2 + base, mask=m_hw, other=-1).to(tl.int32)
    j3 = tl.load(idx2 + base + HW, mask=m_hw, other=-1).to(tl.int32)
    v0 = m_hw & (j0 >= 0) & (j0 < rows1)
    v1 = m_hw & (j1 >= 0) & (j1 < rows1)
    v2 = m_hw & (j2 >= 0) & (j2 < rows2)
    v3 = m_hw & (j3 >= 0) & (j3 < rows2)
    tl.atomic_add(accum1 + j0[None, :] * C + c[:, None], g, mask=v0[None, :], sem="relaxed")
    tl.atomic_add(accum1 + j1[None, :] * C + c[:, None], g, mask=v1[None, :], sem="relaxed")
    tl.atomic_add(accum2 + j2[None, :] * C + c[:, None], g, mask=v2[None, :], sem="relaxed")
    tl.atomic_add(accum2 + j3[None, :] * C + c[:, None], g, mask=v3[None, :], sem="relaxed")


@torch.library.custom_op("momoku::gather_rows", mutates_args=())
def gather_rows_op(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    rows, channels = src.shape
    if (not src.is_cuda or src.device != idx.device or channels not in (64, 128)
            or src.dtype not in (torch.float32, torch.bfloat16)
            or idx.dtype not in (torch.int32, torch.int64)):
        raise ValueError("Expected 64/128-channel FP32 or BF16 CUDA table and integer indices")
    src_c, idx_c = src.contiguous(), idx.contiguous()
    output = src_c.new_empty((idx_c.numel(), channels))
    if idx_c.numel():
        with torch.cuda.device(src_c.device):
            _gather[(triton.cdiv(idx_c.numel(), 16),)](
                src_c, idx_c, output, rows, idx_c.numel(), channels, 16)
    return output


@gather_rows_op.register_fake
def _gather_rows_fake(src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    return src.new_empty((idx.numel(), src.shape[1]))


@torch.library.custom_op("momoku::scatter_rows", mutates_args=())
def scatter_rows_op(grad: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    c = grad.shape[1]
    out = grad.new_zeros((rows, c), dtype=torch.float32)
    if idx.numel():
        with torch.cuda.device(grad.device):
            _scatter[(triton.cdiv(idx.numel(), 16),)](
                grad.contiguous(), idx.contiguous(), out, rows, idx.numel(), c, 16)
    return out.to(grad.dtype)


@scatter_rows_op.register_fake
def _scatter_rows_fake(grad: torch.Tensor, idx: torch.Tensor, rows: int) -> torch.Tensor:
    return grad.new_empty((rows, grad.shape[1]))


def _gather_rows_setup_context(ctx, inputs, output):
    src, idx = inputs
    ctx.save_for_backward(idx)
    ctx.rows = src.shape[0]


def _gather_rows_backward(ctx, grad):
    (idx,) = ctx.saved_tensors
    return scatter_rows_op(grad, idx, ctx.rows), None


gather_rows_op.register_autograd(_gather_rows_backward, setup_context=_gather_rows_setup_context)


class _GatherRowsDCHW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, idx, b, d, h, w):
        rows, channels = src.shape
        hw = h * w
        expected = b * d * hw
        if (not src.is_cuda or src.device != idx.device or channels not in (64, 128)
                or src.dtype not in (torch.float32, torch.bfloat16)
                or idx.dtype not in (torch.int32, torch.int64)
                or idx.numel() != expected):
            raise ValueError("Expected 64/128-channel FP32/BF16 CUDA table and [B*D*H*W] integer indices")
        src, idx = src.contiguous(), idx.contiguous()
        ctx.save_for_backward(idx)
        ctx.rows = rows
        ctx.hw = hw
        ctx.channels = channels
        output = src.new_empty((b, d, channels, h, w))
        if expected:
            with torch.cuda.device(src.device):
                _gather_dchw[(triton.cdiv(expected, 16),)](
                    src, idx, output, rows, expected, hw, channels, 16)
        return output

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        c = ctx.channels
        out = grad.new_zeros((ctx.rows, c), dtype=torch.float32)
        if idx.numel():
            with torch.cuda.device(grad.device):
                _scatter_dchw[(triton.cdiv(idx.numel(), 16),)](
                    grad.contiguous(), idx, out, ctx.rows, idx.numel(), ctx.hw, c, 16)
        return out.to(grad.dtype), None, None, None, None, None


# ==================== Coalesced Hot-Index Scatter Mean4 CUDA Kernel (C=64) ====================

_SCATTER_CUDA_SOURCE = r"""
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>

template<typename T, typename IdxT>
__global__ void __launch_bounds__(256, 3) scatter_mean4_coalesced_hot(
    const T* __restrict__ grad,       // [B, 64, HW]
    const IdxT* __restrict__ idx1,    // [B, 2, HW]
    const IdxT* __restrict__ idx2,    // [B, 2, HW]
    float* __restrict__ accum1,       // [rows1, 64]
    float* __restrict__ accum2,       // [rows2, 64]
    int B, int rows1, int rows2, int HW
) {
    constexpr int GB = 64;
    constexpr int HB = 16;
    constexpr int C = 64;

    const int b0 = blockIdx.x * GB;
    const int b_end = min(b0 + GB, B);
    const int h0 = blockIdx.y * HB;
    const int h_cnt = min(HB, HW - h0);
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;   // 0..7
    const int lane = tid & 31;      // 0..31

    __shared__ float sTile[C][HB + 1];
    __shared__ int32_t sHotJ[4][HB];

    if (tid < 4 * HB) {
        int d = tid >> 4;
        int h = tid & 15;
        if (h < h_cnt && b0 < B) {
            size_t base = (size_t)b0 * (2 * HW) + (h0 + h);
            int32_t j = (d < 2) ? (int32_t)idx1[base + d * HW] : (int32_t)idx2[base + (d - 2) * HW];
            sHotJ[d][h] = j;
        } else {
            sHotJ[d][h] = -1;
        }
    }
    __syncthreads();

    float hot_acc[2][4][2];
    int32_t hot_j[2][4];
    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = warp_id + p * 8;
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            hot_j[p][d] = (h < h_cnt) ? sHotJ[d][h] : -1;
            hot_acc[p][d][0] = 0.0f;
            hot_acc[p][d][1] = 0.0f;
        }
    }

    for (int b = b0; b < b_end; ++b) {
        const T* g_board = grad + (size_t)b * C * HW + h0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int flat = tid + k * 256;
            int c = flat >> 4;
            int h = flat & 15;
            float val = 0.0f;
            if (h < h_cnt) {
                val = static_cast<float>(g_board[(size_t)c * HW + h]) * 0.25f;
            }
            sTile[c][h] = val;
        }
        __syncthreads();

        size_t idx_base = (size_t)b * (2 * HW);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int h = warp_id + p * 8;
            if (h < h_cnt) {
                float g0 = sTile[lane][h];
                float g1 = sTile[lane + 32][h];
                size_t ib = idx_base + (h0 + h);
                int32_t js[4];
                js[0] = (int32_t)idx1[ib];
                js[1] = (int32_t)idx1[ib + HW];
                js[2] = (int32_t)idx2[ib];
                js[3] = (int32_t)idx2[ib + HW];
                #pragma unroll
                for (int d = 0; d < 4; ++d) {
                    int32_t j = js[d];
                    int rows = (d < 2) ? rows1 : rows2;
                    if (j >= 0 && j < rows) {
                        if (j == hot_j[p][d]) {
                            hot_acc[p][d][0] += g0;
                            hot_acc[p][d][1] += g1;
                        } else {
                            float* acc = (d < 2) ? accum1 : accum2;
                            atomicAdd(&acc[(size_t)j * C + lane], g0);
                            atomicAdd(&acc[(size_t)j * C + lane + 32], g1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int p = 0; p < 2; ++p) {
        int h = warp_id + p * 8;
        if (h < h_cnt) {
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                int32_t j = hot_j[p][d];
                int rows = (d < 2) ? rows1 : rows2;
                if (j >= 0 && j < rows) {
                    float* acc = (d < 2) ? accum1 : accum2;
                    if (hot_acc[p][d][0] != 0.0f) atomicAdd(&acc[(size_t)j * C + lane], hot_acc[p][d][0]);
                    if (hot_acc[p][d][1] != 0.0f) atomicAdd(&acc[(size_t)j * C + lane + 32], hot_acc[p][d][1]);
                }
            }
        }
    }
}

extern "C" int launch_scatter_mean4_bf16_i32(
    const void* grad, const void* idx1, const void* idx2,
    float* acc1, float* acc2, int B, int rows1, int rows2, int HW, void* stream
) {
    if (B <= 0 || HW <= 0) return 0;
    dim3 grid((B + 63) / 64, (HW + 15) / 16);
    scatter_mean4_coalesced_hot<__nv_bfloat16, int32_t><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(grad),
        reinterpret_cast<const int32_t*>(idx1),
        reinterpret_cast<const int32_t*>(idx2),
        acc1, acc2, B, rows1, rows2, HW
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_scatter_mean4_bf16_i64(
    const void* grad, const void* idx1, const void* idx2,
    float* acc1, float* acc2, int B, int rows1, int rows2, int HW, void* stream
) {
    if (B <= 0 || HW <= 0) return 0;
    dim3 grid((B + 63) / 64, (HW + 15) / 16);
    scatter_mean4_coalesced_hot<__nv_bfloat16, int64_t><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(grad),
        reinterpret_cast<const int64_t*>(idx1),
        reinterpret_cast<const int64_t*>(idx2),
        acc1, acc2, B, rows1, rows2, HW
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_scatter_mean4_fp32_i32(
    const void* grad, const void* idx1, const void* idx2,
    float* acc1, float* acc2, int B, int rows1, int rows2, int HW, void* stream
) {
    if (B <= 0 || HW <= 0) return 0;
    dim3 grid((B + 63) / 64, (HW + 15) / 16);
    scatter_mean4_coalesced_hot<float, int32_t><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float*>(grad),
        reinterpret_cast<const int32_t*>(idx1),
        reinterpret_cast<const int32_t*>(idx2),
        acc1, acc2, B, rows1, rows2, HW
    );
    return (int)cudaGetLastError();
}

extern "C" int launch_scatter_mean4_fp32_i64(
    const void* grad, const void* idx1, const void* idx2,
    float* acc1, float* acc2, int B, int rows1, int rows2, int HW, void* stream
) {
    if (B <= 0 || HW <= 0) return 0;
    dim3 grid((B + 63) / 64, (HW + 15) / 16);
    scatter_mean4_coalesced_hot<float, int64_t><<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const float*>(grad),
        reinterpret_cast<const int64_t*>(idx1),
        reinterpret_cast<const int64_t*>(idx2),
        acc1, acc2, B, rows1, rows2, HW
    );
    return (int)cudaGetLastError();
}
"""

_SCATTER_LIB_LOCK = threading.Lock()
_SCATTER_LIB_CACHE: dict[tuple[int, int], ctypes.CDLL | None] = {}


def _get_scatter_lib(device: torch.device) -> ctypes.CDLL | None:
    cc = torch.cuda.get_device_capability(device)
    if cc[0] < 8:
        return None
    if cc in _SCATTER_LIB_CACHE:
        return _SCATTER_LIB_CACHE[cc]
    with _SCATTER_LIB_LOCK:
        if cc in _SCATTER_LIB_CACHE:
            return _SCATTER_LIB_CACHE[cc]
        from .flash_vq import _find_nvcc

        nvcc = _find_nvcc()
        if nvcc is None:
            _SCATTER_LIB_CACHE[cc] = None
            return None
        arch = f"sm_{cc[0]}{cc[1]}"
        src_hash = hashlib.sha256(_SCATTER_CUDA_SOURCE.encode("utf-8")).hexdigest()[:12]
        cache_dir = Path(os.environ.get("MOMOKU_FLASH_VQ_CACHE", Path.home() / ".cache" / "momoku_flash_vq"))
        cache_dir.mkdir(parents=True, exist_ok=True)
        so_path = cache_dir / f"libscatter_mean4_{arch}_{src_hash}.so"
        if not so_path.is_file():
            cu_path = cache_dir / f"scatter_mean4_{arch}_{src_hash}.cu"
            tmp_so = cache_dir / f"libscatter_mean4_{arch}_{src_hash}.{os.getpid()}.tmp.so"
            cu_path.write_text(_SCATTER_CUDA_SOURCE, encoding="utf-8")
            nvcc_cmd = [
                nvcc, "-shared", "-Xcompiler", "-fPIC", f"-arch={arch}", "-O3", "--use_fast_math",
            ]
            nvcc_inc = Path(nvcc).resolve().parent.parent / "include"
            if (nvcc_inc / "cuda_bf16.h").is_file():
                nvcc_cmd.append(f"-I{nvcc_inc}")
            nvcc_cmd.extend([str(cu_path), "-o", str(tmp_so)])
            try:
                subprocess.run(nvcc_cmd, check=True, capture_output=True, text=True)
                os.replace(tmp_so, so_path)
            except (OSError, subprocess.CalledProcessError):
                if tmp_so.exists():
                    tmp_so.unlink(missing_ok=True)
                _SCATTER_LIB_CACHE[cc] = None
                return None
        lib = ctypes.CDLL(str(so_path))
        argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        for fn_name in (
            "launch_scatter_mean4_bf16_i32",
            "launch_scatter_mean4_bf16_i64",
            "launch_scatter_mean4_fp32_i32",
            "launch_scatter_mean4_fp32_i64",
        ):
            fn = getattr(lib, fn_name)
            fn.argtypes = argtypes
            fn.restype = ctypes.c_int
        _SCATTER_LIB_CACHE[cc] = lib
        return lib


@torch.library.custom_op("momoku::gather_mean4_chw", mutates_args=())
def gather_mean4_chw_op(
    src1: torch.Tensor,
    idx1: torch.Tensor,
    src2: torch.Tensor,
    idx2: torch.Tensor,
    b: int,
    h: int,
    w: int,
) -> torch.Tensor:
    rows1, channels = src1.shape
    rows2, channels2 = src2.shape
    hw = h * w
    expected = b * 2 * hw
    if (not src1.is_cuda or not src2.is_cuda
            or src1.device != src2.device or src1.device != idx1.device or src1.device != idx2.device
            or channels != channels2 or channels not in (64, 128)
            or src1.dtype != src2.dtype or src1.dtype not in (torch.float32, torch.bfloat16)
            or idx1.dtype not in (torch.int32, torch.int64)
            or idx2.dtype not in (torch.int32, torch.int64)
            or idx1.numel() != expected or idx2.numel() != expected):
        raise ValueError("Expected matching 64/128-channel FP32/BF16 CUDA tables and [B*2*H*W] integer indices")
    src1_c, idx1_c = src1.contiguous(), idx1.contiguous()
    src2_c, idx2_c = src2.contiguous(), idx2.contiguous()
    count = b * hw
    use_board_cta = (b > 0 and 0 < hw <= 256 and channels % 32 == 0)
    output = src1_c.new_empty((b, channels, h, w))
    if count:
        with torch.cuda.device(src1_c.device):
            if use_board_cta:
                hw_pad = triton.next_power_of_2(hw)
                _gather_mean4_board[(b, channels // 32)](
                    src1_c, idx1_c, src2_c, idx2_c, output,
                    rows1, rows2, hw, channels, hw_pad, 32, num_warps=8)
            else:
                _gather_mean4_chw[(triton.cdiv(count, 16),)](
                    src1_c, idx1_c, src2_c, idx2_c, output,
                    rows1, rows2, count, hw, channels, 16)
    return output


@gather_mean4_chw_op.register_fake
def _gather_mean4_chw_fake(
    src1: torch.Tensor,
    idx1: torch.Tensor,
    src2: torch.Tensor,
    idx2: torch.Tensor,
    b: int,
    h: int,
    w: int,
) -> torch.Tensor:
    return src1.new_empty((b, src1.shape[1], h, w))


@torch.library.custom_op("momoku::scatter_mean4_chw", mutates_args=())
def scatter_mean4_chw_op(
    grad: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    rows1: int,
    rows2: int,
    b: int,
    hw: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = grad.shape[1]
    out1 = grad.new_zeros((rows1, c), dtype=torch.float32)
    out2 = grad.new_zeros((rows2, c), dtype=torch.float32)
    count = b * hw
    if count:
        grad_c = grad.contiguous()
        idx1_c = idx1.contiguous()
        idx2_c = idx2.contiguous()
        with torch.cuda.device(grad_c.device):
            used_cuda = False
            if (
                c == 64
                and b >= 64
                and idx1_c.dtype == idx2_c.dtype
                and grad_c.dtype in (torch.bfloat16, torch.float32)
            ):
                lib = _get_scatter_lib(grad_c.device)
                if lib is not None:
                    stream = torch.cuda.current_stream(grad_c.device).cuda_stream
                    if grad_c.dtype == torch.bfloat16:
                        fn = lib.launch_scatter_mean4_bf16_i32 if idx1_c.dtype == torch.int32 else lib.launch_scatter_mean4_bf16_i64
                    else:
                        fn = lib.launch_scatter_mean4_fp32_i32 if idx1_c.dtype == torch.int32 else lib.launch_scatter_mean4_fp32_i64
                    rc = fn(
                        grad_c.data_ptr(), idx1_c.data_ptr(), idx2_c.data_ptr(),
                        out1.data_ptr(), out2.data_ptr(), b, rows1, rows2, hw, stream,
                    )
                    if rc != 0:
                        raise RuntimeError(f"scatter_mean4_coalesced_hot CUDA launch failed with code {rc}")
                    used_cuda = True
            if not used_cuda:
                use_board_cta = (b > 0 and 0 < hw <= 256 and c % 32 == 0)
                if use_board_cta:
                    hw_pad = triton.next_power_of_2(hw)
                    _scatter_mean4_board[(b, c // 32)](
                        grad_c, idx1_c, idx2_c, out1, out2,
                        rows1, rows2, hw, c, hw_pad, 32, num_warps=8)
                else:
                    _scatter_mean4_chw[(triton.cdiv(count, 16),)](
                        grad_c, idx1_c, idx2_c, out1, out2,
                        rows1, rows2, count, hw, c, 16)
    return out1.to(grad.dtype), out2.to(grad.dtype)


@scatter_mean4_chw_op.register_fake
def _scatter_mean4_chw_fake(
    grad: torch.Tensor,
    idx1: torch.Tensor,
    idx2: torch.Tensor,
    rows1: int,
    rows2: int,
    b: int,
    hw: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = grad.shape[1]
    return grad.new_empty((rows1, c)), grad.new_empty((rows2, c))


def _gather_mean4_setup_context(ctx, inputs, output):
    src1, idx1, src2, idx2, b, h, w = inputs
    ctx.save_for_backward(idx1, idx2)
    ctx.rows1 = src1.shape[0]
    ctx.rows2 = src2.shape[0]
    ctx.b = b
    ctx.hw = h * w


def _gather_mean4_backward(ctx, grad):
    idx1, idx2 = ctx.saved_tensors
    g1, g2 = scatter_mean4_chw_op(grad, idx1, idx2, ctx.rows1, ctx.rows2, ctx.b, ctx.hw)
    return g1, None, g2, None, None, None, None


gather_mean4_chw_op.register_autograd(_gather_mean4_backward, setup_context=_gather_mean4_setup_context)


gather_rows = gather_rows_op
gather_rows_dchw = _GatherRowsDCHW.apply
gather_mean4_chw = gather_mean4_chw_op
