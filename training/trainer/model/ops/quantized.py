"""Training operators for quantization-aware convolutions."""

import torch
import torch.nn.functional as F
from torch import Tensor

from utils.quant_utils import fake_quant

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - CPU-only environments
    triton = None
    tl = None
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _dwconv3x3_q_fwd_kernel(
        x_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        B,
        C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        SCALE: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        FLOOR: tl.constexpr,
        IS_BF16: tl.constexpr,
        BOARDS_PER_CTA: tl.constexpr,
    ):
        b_start = tl.program_id(0) * BOARDS_PER_CTA
        c = tl.program_id(1)
        hw = tl.arange(0, 256)
        m = hw < 225
        y = hw // 15
        x = hw - y * 15

        w_base = w_ptr + c * 9
        w00 = tl.load(w_base + 0)
        w01 = tl.load(w_base + 1)
        w02 = tl.load(w_base + 2)
        w10 = tl.load(w_base + 3)
        w11 = tl.load(w_base + 4)
        w12 = tl.load(w_base + 5)
        w20 = tl.load(w_base + 6)
        w21 = tl.load(w_base + 7)
        w22 = tl.load(w_base + 8)
        bias_val = tl.load(b_ptr + c).to(tl.float32) if HAS_BIAS else 0.0

        qmin_f = QMIN / SCALE
        qmax_f = QMAX / SCALE

        for bi in range(BOARDS_PER_CTA):
            b = b_start + bi
            if b < B:
                base = (b.to(tl.int64) * C + c) * 225
                acc = tl.zeros([256], dtype=tl.float32)
                for dy in tl.static_range(-1, 2):
                    for dx in tl.static_range(-1, 2):
                        yy = y + dy
                        xx = x + dx
                        vm = m & (yy >= 0) & (yy < 15) & (xx >= 0) & (xx < 15)
                        xv = tl.load(x_ptr + base + yy * 15 + xx, mask=vm, other=0)
                        if dy == -1 and dx == -1:
                            wv = w00
                        elif dy == -1 and dx == 0:
                            wv = w01
                        elif dy == -1 and dx == 1:
                            wv = w02
                        elif dy == 0 and dx == -1:
                            wv = w10
                        elif dy == 0 and dx == 0:
                            wv = w11
                        elif dy == 0 and dx == 1:
                            wv = w12
                        elif dy == 1 and dx == -1:
                            wv = w20
                        elif dy == 1 and dx == 0:
                            wv = w21
                        else:
                            wv = w22
                        if IS_BF16:
                            prod = (xv.to(tl.float32) * wv.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
                        else:
                            prod = xv.to(tl.float32) * wv.to(tl.float32)
                        p = tl.minimum(tl.maximum(prod, qmin_f), qmax_f) * SCALE
                        if IS_BF16:
                            p = p.to(tl.bfloat16).to(tl.float32)
                        q = tl.floor(p) if FLOOR else tl.extra.cuda.libdevice.rint(p)
                        deq = q / SCALE
                        if IS_BF16:
                            deq = deq.to(tl.bfloat16).to(tl.float32)
                        acc += deq
                acc += bias_val
                tl.store(out_ptr + base + hw, acc.to(out_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dwconv3x3_bwd_input_kernel(
        go_ptr,
        w_ptr,
        gi_ptr,
        B,
        C: tl.constexpr,
        BOARDS_PER_CTA: tl.constexpr,
    ):
        b_start = tl.program_id(0) * BOARDS_PER_CTA
        c = tl.program_id(1)
        hw = tl.arange(0, 256)
        m = hw < 225
        y = hw // 15
        x = hw - y * 15

        w_base = w_ptr + c * 9
        w00 = tl.load(w_base + 0).to(tl.float32)
        w01 = tl.load(w_base + 1).to(tl.float32)
        w02 = tl.load(w_base + 2).to(tl.float32)
        w10 = tl.load(w_base + 3).to(tl.float32)
        w11 = tl.load(w_base + 4).to(tl.float32)
        w12 = tl.load(w_base + 5).to(tl.float32)
        w20 = tl.load(w_base + 6).to(tl.float32)
        w21 = tl.load(w_base + 7).to(tl.float32)
        w22 = tl.load(w_base + 8).to(tl.float32)

        for bi in range(BOARDS_PER_CTA):
            b = b_start + bi
            if b < B:
                base = (b.to(tl.int64) * C + c) * 225
                acc = tl.zeros([256], dtype=tl.float32)
                for dy in tl.static_range(-1, 2):
                    for dx in tl.static_range(-1, 2):
                        yy = y - dy
                        xx = x - dx
                        vm = m & (yy >= 0) & (yy < 15) & (xx >= 0) & (xx < 15)
                        gv = tl.load(go_ptr + base + yy * 15 + xx, mask=vm, other=0.0).to(tl.float32)
                        if dy == -1 and dx == -1:
                            wv = w00
                        elif dy == -1 and dx == 0:
                            wv = w01
                        elif dy == -1 and dx == 1:
                            wv = w02
                        elif dy == 0 and dx == -1:
                            wv = w10
                        elif dy == 0 and dx == 0:
                            wv = w11
                        elif dy == 0 and dx == 1:
                            wv = w12
                        elif dy == 1 and dx == -1:
                            wv = w20
                        elif dy == 1 and dx == 0:
                            wv = w21
                        else:
                            wv = w22
                        acc += gv * wv
                tl.store(gi_ptr + base + hw, acc.to(gi_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _dwconv3x3_bwd_wb_kernel(
        x_ptr,
        go_ptr,
        gw_part_ptr,
        gb_part_ptr,
        B,
        C: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BOARDS_PER_CTA: tl.constexpr,
    ):
        bid = tl.program_id(0)
        b_start = bid * BOARDS_PER_CTA
        c = tl.program_id(1)
        hw = tl.arange(0, 256)
        m = hw < 225
        y = hw // 15
        x = hw - y * 15

        s00 = tl.zeros([256], dtype=tl.float32)
        s01 = tl.zeros([256], dtype=tl.float32)
        s02 = tl.zeros([256], dtype=tl.float32)
        s10 = tl.zeros([256], dtype=tl.float32)
        s11 = tl.zeros([256], dtype=tl.float32)
        s12 = tl.zeros([256], dtype=tl.float32)
        s20 = tl.zeros([256], dtype=tl.float32)
        s21 = tl.zeros([256], dtype=tl.float32)
        s22 = tl.zeros([256], dtype=tl.float32)
        sb = tl.zeros([256], dtype=tl.float32)

        for bi in range(BOARDS_PER_CTA):
            b = b_start + bi
            if b < B:
                base = (b.to(tl.int64) * C + c) * 225
                go = tl.load(go_ptr + base + hw, mask=m, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    sb += go
                for dy in tl.static_range(-1, 2):
                    for dx in tl.static_range(-1, 2):
                        yy = y + dy
                        xx = x + dx
                        vm = m & (yy >= 0) & (yy < 15) & (xx >= 0) & (xx < 15)
                        xv = tl.load(x_ptr + base + yy * 15 + xx, mask=vm, other=0.0).to(tl.float32)
                        p = go * xv
                        if dy == -1 and dx == -1:
                            s00 += p
                        elif dy == -1 and dx == 0:
                            s01 += p
                        elif dy == -1 and dx == 1:
                            s02 += p
                        elif dy == 0 and dx == -1:
                            s10 += p
                        elif dy == 0 and dx == 0:
                            s11 += p
                        elif dy == 0 and dx == 1:
                            s12 += p
                        elif dy == 1 and dx == -1:
                            s20 += p
                        elif dy == 1 and dx == 0:
                            s21 += p
                        else:
                            s22 += p

        w_off = (bid * C + c) * 9
        tl.store(gw_part_ptr + w_off + 0, tl.sum(s00, axis=0))
        tl.store(gw_part_ptr + w_off + 1, tl.sum(s01, axis=0))
        tl.store(gw_part_ptr + w_off + 2, tl.sum(s02, axis=0))
        tl.store(gw_part_ptr + w_off + 3, tl.sum(s10, axis=0))
        tl.store(gw_part_ptr + w_off + 4, tl.sum(s11, axis=0))
        tl.store(gw_part_ptr + w_off + 5, tl.sum(s12, axis=0))
        tl.store(gw_part_ptr + w_off + 6, tl.sum(s20, axis=0))
        tl.store(gw_part_ptr + w_off + 7, tl.sum(s21, axis=0))
        tl.store(gw_part_ptr + w_off + 8, tl.sum(s22, axis=0))
        if HAS_BIAS:
            tl.store(gb_part_ptr + bid * C + c, tl.sum(sb, axis=0))


@torch.library.custom_op("momoku::pixel_dwconv3x3_fwd", mutates_args=())
def _pixel_dwconv3x3_fwd_op(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    product_scale: float,
    product_bits: int,
    floor: bool,
) -> Tensor:
    b, c, h, w = x.shape
    prod_dtype = torch.promote_types(x.dtype, weight.dtype)
    out_dtype = prod_dtype
    if bias is not None:
        out_dtype = torch.promote_types(out_dtype, bias.dtype)
    x_c = x.contiguous()
    w_c = weight.to(prod_dtype).contiguous()
    has_bias = bias is not None
    b_c = bias.to(out_dtype).contiguous() if has_bias else w_c
    out = torch.empty((b, c, h, w), dtype=out_dtype, device=x.device)
    if b > 0:
        qmin = float(-(2 ** (product_bits - 1)))
        qmax = float(2 ** (product_bits - 1) - 1)
        bpc = 4 if b >= 64 else 1
        with torch.cuda.device(x.device):
            _dwconv3x3_q_fwd_kernel[(triton.cdiv(b, bpc), c)](
                x_c,
                w_c,
                b_c,
                out,
                b,
                C=c,
                HAS_BIAS=has_bias,
                SCALE=float(product_scale),
                QMIN=qmin,
                QMAX=qmax,
                FLOOR=bool(floor),
                IS_BF16=(prod_dtype == torch.bfloat16),
                BOARDS_PER_CTA=bpc,
                num_warps=4,
            )
    return out


@_pixel_dwconv3x3_fwd_op.register_fake
def _pixel_dwconv3x3_fwd_fake(
    x: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    product_scale: float,
    product_bits: int,
    floor: bool,
) -> Tensor:
    out_dtype = torch.promote_types(x.dtype, weight.dtype)
    if bias is not None:
        out_dtype = torch.promote_types(out_dtype, bias.dtype)
    return x.new_empty(x.shape, dtype=out_dtype)


@torch.library.custom_op("momoku::pixel_dwconv3x3_bwd", mutates_args=())
def _pixel_dwconv3x3_bwd_op(
    grad_out: Tensor,
    x: Tensor,
    weight: Tensor,
    has_bias: bool,
    bias_dtype_code: int,
) -> tuple[Tensor, Tensor, Tensor]:
    b, c, h, w = x.shape
    go_c = grad_out.contiguous()
    x_c = x.contiguous()
    w_c = weight.contiguous()
    gi = torch.empty_like(x_c)
    bpc_i = 4 if b >= 64 else 1
    bpc_w = 64 if b >= 256 else max(1, b)
    n_wb = triton.cdiv(b, bpc_w) if b > 0 else 1
    gw_part = torch.zeros((n_wb, c, 9), dtype=torch.float32, device=x.device)
    gb_part = torch.zeros((n_wb, c), dtype=torch.float32, device=x.device)
    if b > 0:
        with torch.cuda.device(x.device):
            _dwconv3x3_bwd_input_kernel[(triton.cdiv(b, bpc_i), c)](
                go_c, w_c, gi, b, C=c, BOARDS_PER_CTA=bpc_i, num_warps=4
            )
            _dwconv3x3_bwd_wb_kernel[(n_wb, c)](
                x_c, go_c, gw_part, gb_part, b, C=c, HAS_BIAS=has_bias, BOARDS_PER_CTA=bpc_w, num_warps=4
            )
    gw = gw_part.sum(dim=0).view(c, 1, 3, 3).to(weight.dtype)
    bias_dtype = torch.bfloat16 if bias_dtype_code == 1 else torch.float32
    gb = gb_part.sum(dim=0).to(bias_dtype) if has_bias else gw.new_empty((0,))
    return gi, gw, gb


@_pixel_dwconv3x3_bwd_op.register_fake
def _pixel_dwconv3x3_bwd_fake(
    grad_out: Tensor,
    x: Tensor,
    weight: Tensor,
    has_bias: bool,
    bias_dtype_code: int,
) -> tuple[Tensor, Tensor, Tensor]:
    bias_dtype = torch.bfloat16 if bias_dtype_code == 1 else torch.float32
    gb = grad_out.new_empty((x.shape[1],), dtype=bias_dtype) if has_bias else weight.new_empty((0,))
    return x.new_empty(x.shape), weight.new_empty(weight.shape), gb


def _pixel_dwconv3x3_setup_context(ctx, inputs, output):
    x, weight, bias, _scale, _bits, _floor = inputs
    ctx.save_for_backward(x, weight)
    ctx.has_bias = bias is not None
    ctx.bias_dtype_code = 1 if (bias is not None and bias.dtype == torch.bfloat16) else 0


def _pixel_dwconv3x3_backward(ctx, grad_output: Tensor):
    x, weight = ctx.saved_tensors
    gi, gw, gb = _pixel_dwconv3x3_bwd_op(
        grad_output, x, weight, ctx.has_bias, ctx.bias_dtype_code
    )
    return gi, gw, (gb if ctx.has_bias else None), None, None, None


_pixel_dwconv3x3_fwd_op.register_autograd(
    _pixel_dwconv3x3_backward, setup_context=_pixel_dwconv3x3_setup_context
)


def product_quantization_has_linear_gradient(
    input_scale: float,
    input_bits: int,
    weight_scale: float,
    weight_bits: int,
    product_scale: float,
    product_bits: int,
) -> bool:
    """Whether every quantized input/weight product fits the product range.

    In that case the product fake-quantizer's STE derivative is always one,
    so its backward is exactly an ordinary convolution backward.
    """
    input_bounds = (
        -(2 ** (input_bits - 1)) / input_scale,
        (2 ** (input_bits - 1) - 1) / input_scale,
    )
    weight_bounds = (
        -(2 ** (weight_bits - 1)) / weight_scale,
        (2 ** (weight_bits - 1) - 1) / weight_scale,
    )
    products = tuple(x * w for x in input_bounds for w in weight_bounds)
    product_bounds = (
        -(2 ** (product_bits - 1)) / product_scale,
        (2 ** (product_bits - 1) - 1) / product_scale,
    )
    return min(products) >= product_bounds[0] and max(products) <= product_bounds[1]


class _LinearGradPixelwiseQuantizedDepthwiseConv2d(torch.autograd.Function):
    """Keep the exact product-quantized forward and use its linear STE gradient."""

    @staticmethod
    def forward(
        ctx,
        input: Tensor,
        weight: Tensor,
        bias: Tensor | None,
        stride: tuple[int, int],
        padding: tuple[int, int],
        dilation: tuple[int, int],
        groups: int,
        product_scale: float,
        product_bits: int,
        floor: bool,
    ) -> Tensor:
        batch_size, in_channels, height, width = input.shape
        out_channels, _, kernel_height, kernel_width = weight.shape
        assert groups == in_channels == out_channels

        out_height = (
            1
            + (height + 2 * padding[0] - dilation[0] * (kernel_height - 1) - 1)
            // stride[0]
        )
        out_width = (
            1
            + (width + 2 * padding[1] - dilation[1] * (kernel_width - 1) - 1)
            // stride[1]
        )
        patches = F.unfold(input, weight.shape[-2:], dilation, padding, stride)
        products = fake_quant(
            patches * weight.reshape(-1)[None, :, None],
            product_scale,
            num_bits=product_bits,
            floor=floor,
        )
        output = products.reshape(batch_size, out_channels, -1, out_height * out_width).sum(2)
        output = output.reshape(batch_size, out_channels, out_height, out_width)
        if bias is not None:
            output = output + bias[None, :, None, None]

        ctx.save_for_backward(input, weight)
        ctx.input_size = input.shape
        ctx.weight_size = weight.shape
        ctx.stride = stride
        ctx.padding = padding
        ctx.dilation = dilation
        ctx.groups = groups
        ctx.has_bias = bias is not None
        ctx.bias_dtype = None if bias is None else bias.dtype
        ctx.compute_dtype = output.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output: Tensor):
        input, weight = ctx.saved_tensors
        compute_grad_output = grad_output.to(ctx.compute_dtype)
        grad_input = grad_weight = grad_bias = None
        if ctx.needs_input_grad[0]:
            grad_input = torch.nn.grad.conv2d_input(
                ctx.input_size,
                weight.to(ctx.compute_dtype),
                compute_grad_output,
                ctx.stride,
                ctx.padding,
                ctx.dilation,
                ctx.groups,
            )
            grad_input = grad_input.to(input.dtype)
        if ctx.needs_input_grad[1]:
            grad_weight = torch.nn.grad.conv2d_weight(
                input.to(ctx.compute_dtype),
                ctx.weight_size,
                compute_grad_output,
                ctx.stride,
                ctx.padding,
                ctx.dilation,
                ctx.groups,
            )
            grad_weight = grad_weight.to(weight.dtype)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            grad_bias = compute_grad_output.sum(dim=(0, 2, 3)).to(ctx.bias_dtype)
        return grad_input, grad_weight, grad_bias, None, None, None, None, None, None, None


def pixelwise_quantized_depthwise_conv2d(
    input: Tensor,
    weight: Tensor,
    bias: Tensor | None,
    stride: tuple[int, int],
    padding: tuple[int, int],
    dilation: tuple[int, int],
    groups: int,
    product_scale: float,
    product_bits: int,
    floor: bool,
) -> Tensor:
    """Depthwise convolution with independently fake-quantized products.

    The caller must prove that product quantization cannot saturate. The
    forward retains the deployment-oriented per-product rounding exactly,
    while backward avoids materializing im2col/col2im gradients.
    """
    if (
        _HAS_TRITON
        and input.is_cuda
        and weight.is_cuda
        and input.ndim == 4
        and tuple(input.shape[2:]) == (15, 15)
        and tuple(weight.shape[1:]) == (1, 3, 3)
        and stride == (1, 1)
        and padding == (1, 1)
        and dilation == (1, 1)
        and groups == input.shape[1] == weight.shape[0]
        and input.dtype in (torch.float32, torch.bfloat16)
        and (bias is None or bias.dtype in (torch.float32, torch.bfloat16))
    ):
        return _pixel_dwconv3x3_fwd_op(
            input, weight, bias, float(product_scale), int(product_bits), bool(floor)
        )
    return _LinearGradPixelwiseQuantizedDepthwiseConv2d.apply(
        input,
        weight,
        bias,
        stride,
        padding,
        dilation,
        groups,
        product_scale,
        product_bits,
        floor,
    )


__all__ = [
    "pixelwise_quantized_depthwise_conv2d",
    "product_quantization_has_linear_gradient",
]
