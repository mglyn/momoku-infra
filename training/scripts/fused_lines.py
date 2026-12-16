"""Fused gathers for the Mix9s line table. One-past-end denotes wall padding."""

import torch
import triton
import triton.language as tl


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


class _GatherRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, src, idx):
        rows, channels = src.shape
        if (not src.is_cuda or src.device != idx.device or channels not in (64, 128)
                or src.dtype not in (torch.float32, torch.bfloat16)
                or idx.dtype not in (torch.int32, torch.int64)):
            raise ValueError("Expected 64/128-channel FP32 or BF16 CUDA table and integer indices")
        src, idx = src.contiguous(), idx.contiguous()
        ctx.save_for_backward(idx)
        ctx.rows = rows
        output = src.new_empty((idx.numel(), channels))
        if idx.numel():
            with torch.cuda.device(src.device):
                _gather[(triton.cdiv(idx.numel(), 16),)](
                    src, idx, output, rows, idx.numel(), channels, 16)
        return output

    @staticmethod
    def backward(ctx, grad):
        (idx,) = ctx.saved_tensors
        c = grad.shape[1]
        out = grad.new_zeros((ctx.rows, c), dtype=torch.float32)
        if idx.numel():
            with torch.cuda.device(grad.device):
                _scatter[(triton.cdiv(idx.numel(), 16),)](
                    grad.contiguous(), idx, out, ctx.rows, idx.numel(), c, 16)
        return out.to(grad.dtype), None


gather_rows = _GatherRows.apply
