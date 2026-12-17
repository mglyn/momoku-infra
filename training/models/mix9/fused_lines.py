"""Fused gathers, Board-CTA mean4, and GPU 11-cell line encoding for the Mix9s line table.

One-past-end denotes wall padding. ``gather_rows_op`` is registered via
``torch.library.custom_op`` so TorchInductor ``reduce-overhead`` (CUDAGraphTrees)
can capture the entire directional tower into a single CUDA Graph on PyTorch >= 2.7
(including 2.14+cu132) without nested ``make_graphed_callables`` conflicts.
"""

from __future__ import annotations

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


def encode_boards_to_lines(board_input: torch.Tensor) -> torch.Tensor:
    """Compute compressed 11-cell 4-direction line codes on GPU from [B, 2, 15, 15] boards."""
    if not board_input.is_cuda or board_input.ndim != 4 or tuple(board_input.shape[1:]) != (2, 15, 15):
        raise ValueError(
            f"Expected CUDA [B, 2, 15, 15] board_input, got {tuple(board_input.shape)} on {board_input.device}"
        )
    b = board_input.shape[0]
    boards = board_input.contiguous()
    if boards.dtype != torch.int8:
        boards = boards.to(torch.int8)
    out = torch.empty((b, 4, 15, 15), dtype=torch.int32, device=boards.device)
    if b:
        empty_code = _get_empty_line_codes_11_15x15(boards.device)
        with torch.cuda.device(boards.device):
            _encode_boards_11_15x15[(b,)](boards, empty_code, out, b)
    return out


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


class _GatherMean4CHW(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src1, idx1, src2, idx2, b, h, w):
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
        src1, idx1 = src1.contiguous(), idx1.contiguous()
        src2, idx2 = src2.contiguous(), idx2.contiguous()
        ctx.save_for_backward(idx1, idx2)
        ctx.rows1 = rows1
        ctx.rows2 = rows2
        ctx.b = b
        ctx.hw = hw
        ctx.channels = channels
        ctx.count = b * hw
        ctx.use_board_cta = (b > 0 and 0 < hw <= 256 and channels % 32 == 0)
        output = src1.new_empty((b, channels, h, w))
        if ctx.count:
            with torch.cuda.device(src1.device):
                if ctx.use_board_cta:
                    hw_pad = triton.next_power_of_2(hw)
                    _gather_mean4_board[(b, channels // 32)](
                        src1, idx1, src2, idx2, output,
                        rows1, rows2, hw, channels, hw_pad, 32, num_warps=8)
                else:
                    _gather_mean4_chw[(triton.cdiv(ctx.count, 16),)](
                        src1, idx1, src2, idx2, output,
                        rows1, rows2, ctx.count, hw, channels, 16)
        return output

    @staticmethod
    def backward(ctx, grad):
        idx1, idx2 = ctx.saved_tensors
        c = ctx.channels
        out1 = grad.new_zeros((ctx.rows1, c), dtype=torch.float32)
        out2 = grad.new_zeros((ctx.rows2, c), dtype=torch.float32)
        if ctx.count:
            with torch.cuda.device(grad.device):
                if ctx.use_board_cta:
                    hw_pad = triton.next_power_of_2(ctx.hw)
                    _scatter_mean4_board[(ctx.b, c // 32)](
                        grad.contiguous(), idx1, idx2, out1, out2,
                        ctx.rows1, ctx.rows2, ctx.hw, c, hw_pad, 32, num_warps=8)
                else:
                    _scatter_mean4_chw[(triton.cdiv(ctx.count, 16),)](
                        grad.contiguous(), idx1, idx2, out1, out2,
                        ctx.rows1, ctx.rows2, ctx.count, ctx.hw, c, 16)
        return out1.to(grad.dtype), None, out2.to(grad.dtype), None, None, None, None


gather_rows = gather_rows_op
gather_rows_dchw = _GatherRowsDCHW.apply
gather_mean4_chw = _GatherMean4CHW.apply
