"""Table-based directional tower for Mix9s/Mix9sVQ (15x15 basicns mapping).

Only integer edges persist across steps. Features are computed from the current
weights on every call, so optimizer updates cannot leave stale feature vectors.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
import line_encoding_cpp as codec


# Single fixed padded active-line bucket per batch size for CUDA Graph replay.
# IMPORTANT: Do NOT use a multi-bucket ladder per tower when paired with TorchInductor
# reduce-overhead (CUDAGraphTrees): switching buckets across steps changes the static
# output tensor address returned by make_graphed_callables, causing CUDAGraphTrees to
# branch/re-check and dropping 5090 throughput from ~35-48 it/s down to ~25-29 it/s.
GRAPH_BUCKETS = {
    1024: 65536,
    2048: 98304,
    4096: 131072,
    8192: 196608,
}


def _select_bucket(batch_size: int, active_count: int) -> int | None:
    cap = GRAPH_BUCKETS.get(batch_size)
    if cap is None or active_count > cap:
        return None
    return cap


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
    return F.linear(x, layer.weight.flatten(1), layer.bias)


def directional(layer, windows):
    # (out, channels, 3) -> (out, 3 * channels), matching the tap order.
    return F.linear(windows.flatten(1), layer.weight.transpose(1, 2).flatten(1), layer.bias)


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
            from .fused_lines import gather_mean4_chw, gather_rows, gather_rows_dchw
            self.gather = gather_rows
            self.gather_dchw = gather_rows_dchw
            self.gather_mean4_chw = gather_mean4_chw
            self.first = F.pad(self.leaves, (0, 0, 0, 1))[self.edges[3].long()]

    def _validate_mapping(self, mapping):
        if (mapping.norm is not None or getattr(mapping, "reversal_pool", False)
                or not mapping.d_conv.fix_direction_order or len(mapping.convs) != 5
                or not isinstance(mapping.activation, torch.nn.SiLU)):
            raise ValueError("Only standard Mix9s mappings are supported")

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
        # Keep dynamic unique outside the graph. Bucket size is fixed per (tower, BS);
        # extra padded rows have no inverse references and therefore zero gradient.
        # Never truncate a batch or capture an unbounded number of graphs.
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
