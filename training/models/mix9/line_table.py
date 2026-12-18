"""Table-based directional tower for Mix9s/Mix9sVQ (15x15 basicns mapping).

Only integer edges persist across steps. Features are computed from the current
weights on every call, so optimizer updates cannot leave stale feature vectors.
When ``MOMOKU_GRAPH_LINES=1``, both directional towers are compiled together into
a single TorchInductor ``reduce-overhead`` (CUDAGraphTrees) module using
``torch.library.custom_op`` gathers, eliminating eager launch overhead safely on
PyTorch >= 2.7 (including unified 2.14+cu132) with zero nested graph conflicts.
"""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.nn.functional as F
import line_encoding_cpp as codec


# Single fixed padded active-line bucket per batch size for CUDA Graph replay.
GRAPH_BUCKETS = {
    1024: 65536,
    2048: 98304,
    4096: 131072,
    8192: 196608,
}

# Asymmetric per-tower (hv, diag) buckets: diagonal lines have ~30% fewer unique
# 11-cell codes than horizontal/vertical lines, cutting ~45% of wasted tower FLOPs.
# Tier 0 covers 100% of real Gomoku batches (+25% headroom, zero switching);
# Tier 1 covers dense synthetic random boards (e.g., parity gate) without misses.
GRAPH_BUCKETS_DUAL = {
    1024: ((53248, 40960), (65536, 65536)),
    2048: ((65536, 49152), (98304, 98304)),
    4096: ((90112, 65536), (131072, 131072)),
    8192: ((122880, 86016), (196608, 196608)),
}


def _select_bucket(batch_size: int, active_count: int) -> int | None:
    cap = GRAPH_BUCKETS.get(batch_size)
    if cap is None or active_count > cap:
        return None
    return cap


def _select_dual_buckets(batch_size: int, n1: int, n2: int) -> tuple[int, int] | None:
    tiers = GRAPH_BUCKETS_DUAL.get(batch_size)
    if tiers is None:
        return None
    for b1, b2 in tiers:
        if n1 <= b1 and n2 <= b2:
            return (b1, b2)
    return None


def encode_lines(rows, length):
    out = np.empty(rows.shape, dtype=np.int32)
    codec.transform_lines_to_line_encoding(rows, out, length)
    return out


def make_edges(length):
    """Build dependencies i-1, i, i+1 at receptive field length-2.

    Edges beyond a board end point to a zero row, distinct from an empty
    on-board cell. This preserves the padding of every convolutional layer.
    """
    radius = length // 2
    pad = 3 if length == 3 else codec.get_total_num_encoding(length - 2)
    edges = np.full((codec.get_total_num_encoding(length), 3), pad, dtype=np.int32)
    for width in range(1, length + 1):
        rows = (np.arange(3**width)[:, None] // (3**np.arange(width)) % 3).astype(np.int8)
        codes = encode_lines(rows, length)
        shorter = rows if length == 3 else encode_lines(rows, length - 2)
        children = np.pad(shorter, ((0, 0), (1, 1)), constant_values=pad)
        # Only take centers whose entire visible input lies within this window.
        for j in range(max(0, width - 1 - radius), min(width, radius + 1)):
            edges[codes[:, j]] = children[:, j:j+3]
    flags = np.zeros(len(edges), dtype=np.int8)
    codec.get_encoding_usage_flag(flags, length)
    if not np.array_equal(edges[:, 1] != pad, flags.astype(bool)):
        raise RuntimeError(f"Incomplete line table for length {length}")
    return edges


def pointwise(layer, x):
    # Separate matmul + bias avoids cuBLASLt's low-precision BF16 addmm epilogue
    # at M=131072 (358x smaller mean_diff, 147x fewer VQ flips) while Inductor
    # fuses `+ bias` into the following SiLU kernel at zero extra launch cost.
    y = F.linear(x, layer.weight.flatten(1))
    return y if layer.bias is None else y + layer.bias


def directional(layer, windows):
    # (out, channels, 3) -> (out, 3 * channels), matching the tap order.
    y = F.linear(windows.flatten(1), layer.weight.transpose(1, 2).flatten(1))
    return y if layer.bias is None else y + layer.bias


class _StaticMapping(torch.nn.Module):
    """Own no additional trainable parameters. Replay with fresh indices each step."""

    def __init__(self, mapping, table, shape):
        super().__init__()
        self.mapping = mapping
        self.table = table
        self.shape = shape

    def forward(self, active, inverse):
        return self.table.evaluate(self.mapping, active, inverse, self.shape)


class _StaticUniqueMapping(torch.nn.Module):
    """Graphed unique-line evaluator returning [bucket, C] features before slicing to active count."""

    def __init__(self, mapping, table):
        super().__init__()
        self.mapping = mapping
        self.table = table

    def forward(self, active):
        return self.table.evaluate_unique(self.mapping, active)


class _CompiledDualTower(torch.nn.Module):
    """Dual directional tower compiled via TorchInductor CUDAGraphTrees (reduce-overhead)."""

    def __init__(self, mapping1, mapping2, first, edges, gather_fn, *, apply_s1_quant: bool = False):
        super().__init__()
        self.m1 = mapping1
        self.m2 = mapping2
        self.gather_fn = gather_fn
        self.apply_s1_quant = apply_s1_quant
        self.register_buffer("first", first, persistent=False)
        self.register_buffer("e5", edges[5], persistent=False)
        self.register_buffer("e7", edges[7], persistent=False)
        self.register_buffer("e9", edges[9], persistent=False)
        # Append one sentinel row [pad, pad, pad] so bucket-padded active codes
        # skip atomic_add in _scatter backward instead of colliding on code 0
        # (cuts _scatter n=11 from ~1.42 ms/step to ~0.08 ms/step).
        e11 = edges[11]
        pad_val = int(edges[9].shape[0])
        sentinel = torch.full((1, 3), pad_val, dtype=e11.dtype, device=e11.device)
        self.register_buffer("e11", torch.cat([e11, sentinel], dim=0), persistent=False)
        self.pad_code = int(e11.shape[0])

    def _eval(self, mapping, active):
        prev = F.silu(directional(mapping.d_conv, self.first))
        for i, links in enumerate((self.e5, self.e7, self.e9, self.e11)):
            if i == 3:
                links = links.index_select(0, active)
            windows = self.gather_fn(prev, links).view(links.shape[0], 3, -1)
            block = mapping.convs[i]
            x = F.silu(directional(block.d_conv, windows))
            prev = windows[:, 1] + F.silu(pointwise(block.conv1x1, x))
        tail = mapping.convs[4]
        x = F.silu(pointwise(tail.conv1, prev))
        out = pointwise(mapping.final_conv, prev + F.silu(pointwise(tail.conv2, x)))
        out = torch.clamp(out, min=-511 / 32, max=511 / 32)
        if self.apply_s1_quant:
            # Exact fake_quant(x, scale=32, num_bits=16) with straight-through gradient
            scaled = out * 32.0
            rounded = torch.round(scaled)
            out = out + (rounded / 32.0 - out).detach()
        return out

    def forward(self, a1, a2):
        return self._eval(self.m1, a1), self._eval(self.m2, a2)


class LineTable:
    def __init__(self, device, dtype=torch.float32, *, fused=None, graph=None):
        self.leaves = torch.tensor([[0, 0], [1, 0], [0, 1]], dtype=dtype, device=device)
        self.edges = {n: torch.tensor(make_edges(n), dtype=torch.int32, device=device)
                      for n in (3, 5, 7, 9, 11)}
        self.fused = os.environ.get("MOMOKU_FUSE_LINES") == "1" if fused is None else fused
        self.graph = os.environ.get("MOMOKU_GRAPH_LINES") == "1" if graph is None else graph
        self.graphs = {}
        self.graph_hits = 0
        self.graph_misses = 0
        if self.fused:
            from .fused_lines import (
                allocate_unique_scratch,
                encode_boards_to_lines,
                gather_mean4_chw,
                gather_rows,
                gather_rows_dchw,
                unique_lines_fixed,
            )
            self.encode_boards_gpu = encode_boards_to_lines
            self.gather = gather_rows
            self.gather_dchw = gather_rows_dchw
            self.gather_mean4_chw = gather_mean4_chw
            self.unique_fixed = unique_lines_fixed
            self.allocate_unique_scratch = allocate_unique_scratch
            self.first = F.pad(self.leaves, (0, 0, 0, 1))[self.edges[3].long()]

    def encode_board(self, board_input: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
        """Compute compressed 11-cell [B, 4, H, W] int32 line codes on GPU (or CPU fallback)."""
        if board_input.is_cuda and tuple(board_input.shape[1:]) == (2, 15, 15):
            fn = getattr(self, "encode_boards_gpu", None)
            if fn is None:
                from .fused_lines import encode_boards_to_lines
                fn = self.encode_boards_gpu = encode_boards_to_lines
            return fn(board_input, out=out)
        boards_np = np.ascontiguousarray(board_input.detach().cpu().numpy(), dtype=np.int8)
        b, _, h, w = boards_np.shape
        out_np = np.empty((b, 4, h, w), dtype=np.int32)
        codec.transform_boards_to_line_encoding(boards_np, out_np, 11, raw_code=False)
        res = torch.from_numpy(out_np).to(device=board_input.device, dtype=torch.int32)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def _validate_mapping(self, mapping):
        if (mapping.norm is not None or getattr(mapping, "reversal_pool", False)
                or not mapping.d_conv.fix_direction_order or len(mapping.convs) != 5
                or not isinstance(mapping.activation, torch.nn.SiLU)):
            raise ValueError("Only standard Mix9s mappings are supported")

    def dual_unique_features_fixed(
        self,
        mapping1,
        mapping2,
        codes: torch.Tensor,
        *,
        cap1: int,
        cap2: int,
        scratch1: dict[str, torch.Tensor],
        scratch2: dict[str, torch.Tensor],
        apply_s1_quant: bool = False,
    ):
        """Zero-sync fixed-bucket dual tower evaluation for outer Full-Step CUDA Graph capture.

        Compiles `_CompiledDualTower` with Inductor `mode='default'` (avoiding nested
        `CUDAGraphTrees`) and uses `unique_lines_fixed` so zero D2H host syncs occur.
        Returns `(f1_full, u1_pad, inv1, n1_gpu, f2_full, u2_pad, inv2, n2_gpu)`.
        """
        self._validate_mapping(mapping1)
        self._validate_mapping(mapping2)
        pad_code = int(self.edges[11].shape[0])
        c1 = codes[:, :2].reshape(-1)
        c2 = codes[:, 2:].reshape(-1)
        u1_pad, inv1, n1_gpu = self.unique_fixed(c1, cap1, pad_code, scratch1)
        u2_pad, inv2, n2_gpu = self.unique_fixed(c2, cap2, pad_code, scratch2)
        b = int(codes.shape[0])
        key = ("dual_inductor_default", id(mapping1), id(mapping2), b, cap1, cap2, apply_s1_quant)
        if key not in self.graphs:
            dual = _CompiledDualTower(
                mapping1, mapping2, self.first, self.edges, self.gather,
                apply_s1_quant=apply_s1_quant,
            )
            self.graphs[key] = torch.compile(dual, backend="inductor", mode="default")
        self.graph_hits += 2
        f1_full, f2_full = self.graphs[key](u1_pad, u2_pad)
        return f1_full, u1_pad, inv1, n1_gpu, f2_full, u2_pad, inv2, n2_gpu

    def dual_unique_features(self, mapping1, mapping2, codes, *, apply_s1_quant: bool = False):
        """Evaluate both directional towers in unique-line space (clamped to [-511/32, 511/32]).

        When ``self.graph`` is enabled during CUDA BF16 training, compiles both
        towers into a single TorchInductor ``reduce-overhead`` (CUDAGraphTrees)
        graph with tight asymmetric fixed bucket padding, avoiding ``make_graphed_callables``
        pool conflicts on PyTorch >= 2.10 while cutting ~500 eager launches/step to 1.
        """
        self._validate_mapping(mapping1)
        self._validate_mapping(mapping2)
        u1, inv1 = torch.unique(codes[:, :2].reshape(-1), sorted=True, return_inverse=True)
        u2, inv2 = torch.unique(codes[:, 2:].reshape(-1), sorted=True, return_inverse=True)
        n1, n2 = u1.numel(), u2.numel()
        b = codes.shape[0]
        supported_shape = tuple(codes.shape[1:]) == (4, 15, 15) and b in GRAPH_BUCKETS_DUAL
        if (self.graph and self.fused and mapping1.training and mapping2.training
                and torch.is_grad_enabled() and codes.is_cuda
                and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and supported_shape):
            buckets = _select_dual_buckets(b, n1, n2)
            if buckets is not None:
                b1, b2 = buckets
                pad_code = int(self.edges[11].shape[0])
                p1 = F.pad(u1, (0, b1 - n1), value=pad_code)
                p2 = F.pad(u2, (0, b2 - n2), value=pad_code)
                key = ("dual_inductor", id(mapping1), id(mapping2), b, b1, b2, apply_s1_quant)
                if key not in self.graphs:
                    dual = _CompiledDualTower(
                        mapping1, mapping2, self.first, self.edges, self.gather,
                        apply_s1_quant=apply_s1_quant,
                    )
                    self.graphs[key] = torch.compile(dual, backend="inductor", mode="reduce-overhead")
                self.graph_hits += 2
                torch.compiler.cudagraph_mark_step_begin()
                f1_full, f2_full = self.graphs[key](p1, p2)
                return f1_full[:n1], u1, inv1, f2_full[:n2], u2, inv2
            self.graph_misses += 2

        f1 = torch.clamp(self.evaluate_unique(mapping1, u1), min=-511 / 32, max=511 / 32)
        f2 = torch.clamp(self.evaluate_unique(mapping2, u2), min=-511 / 32, max=511 / 32)
        if apply_s1_quant:
            f1 = f1 + (torch.round(f1 * 32.0) / 32.0 - f1).detach()
            f2 = f2 + (torch.round(f2 * 32.0) / 32.0 - f2).detach()
        return f1, u1, inv1, f2, u2, inv2

    def unique_features(self, mapping, codes):
        """Return (features [U, C], active [U], inverse [N]) without expanding to dense DCHW."""
        self._validate_mapping(mapping)
        active, inverse = torch.unique(codes.reshape(-1), sorted=True, return_inverse=True)
        shape = tuple(codes.shape)
        supported_shape = shape[1:] == (2, 15, 15) and shape[0] in GRAPH_BUCKETS
        if (self.graph and mapping.training and torch.is_grad_enabled() and codes.is_cuda
                and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and supported_shape):
            bucket = _select_bucket(shape[0], active.numel())
            if bucket is not None:
                n_active = active.numel()
                packed = F.pad(active, (0, bucket - n_active))
                key = ("unique", mapping, shape[0], bucket)
                if key not in self.graphs:
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        self.graphs[key] = torch.cuda.make_graphed_callables(
                            _StaticUniqueMapping(mapping, self), (packed,), num_warmup_iters=3)
                self.graph_hits += 1
                return self.graphs[key](packed)[:n_active], active, inverse
            self.graph_misses += 1
        return self.evaluate_unique(mapping, active), active, inverse

    def __call__(self, mapping, codes):
        self._validate_mapping(mapping)
        # The two networks see different sets of directional line codes. Never
        # combine them. Preserve inverse multiplicity for every site's gradient.
        active, inverse = torch.unique(codes.reshape(-1), return_inverse=True)
        shape = tuple(codes.shape)
        supported_shape = shape[1:] == (2, 15, 15) and shape[0] in GRAPH_BUCKETS
        if (self.graph and mapping.training and torch.is_grad_enabled() and codes.is_cuda
                and torch.is_autocast_enabled() and torch.get_autocast_dtype("cuda") == torch.bfloat16
                and supported_shape):
            bucket = _select_bucket(shape[0], active.numel())
            if bucket is not None:
                packed = F.pad(active, (0, bucket - active.numel()))
                key = (mapping, shape, bucket)
                if key not in self.graphs:
                    with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
                        self.graphs[key] = torch.cuda.make_graphed_callables(
                            _StaticMapping(mapping, self, shape), (packed, inverse), num_warmup_iters=3)
                self.graph_hits += 1
                return self.graphs[key](packed, inverse)
            self.graph_misses += 1
        return self.evaluate(mapping, active, inverse, shape)

    def evaluate_unique(self, mapping, active):
        prev = self.leaves
        for n in (3, 5, 7, 9, 11):
            links = self.edges[n]
            if n == 11:
                links = links.index_select(0, active)
            if self.fused:
                windows = self.first if n == 3 else self.gather(prev, links).view(len(links), 3, -1)
            else:
                table = F.pad(prev, (0, 0, 0, 1))
                # Many large windows share the same short context. Keep repeated
                # scatter additions in FP32 even under BF16 autocast.
                full = table.float() if table.dtype in (torch.float16, torch.bfloat16) else table
                windows = full.index_select(0, links.flatten()).to(prev.dtype).view(len(links), 3, -1)
            if n == 3:
                prev = F.silu(directional(mapping.d_conv, windows))
            else:
                block = mapping.convs[(n-5)//2]
                x = F.silu(directional(block.d_conv, windows))
                prev = windows[:, 1] + F.silu(pointwise(block.conv1x1, x))
        tail = mapping.convs[4]
        x = F.silu(pointwise(tail.conv1, prev))
        return pointwise(mapping.final_conv, prev + F.silu(pointwise(tail.conv2, x)))

    def evaluate(self, mapping, active, inverse, shape):
        features = self.evaluate_unique(mapping, active)
        # Promote the gradient reduction to FP32. Frequently repeated empty
        # shapes can have thousands of contributions per batch.
        if self.fused:
            b, d, h, w = shape
            return self.gather_dchw(features, inverse, b, d, h, w)
        full = features.float() if features.dtype in (torch.float16, torch.bfloat16) else features
        y = full.index_select(0, inverse).to(features.dtype)
        return y.view(*shape, -1).permute(0, 1, 4, 2, 3)
