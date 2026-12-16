"""Read/write the quantized heads of a 64f32p64v32d Mix9sVQ export."""
import hashlib
from pathlib import Path
import struct

import lz4.frame
import numpy as np

from eval.mapping_probe import ARCH, N_SHAPES, PACKED, PAYLOAD, decode_books


PREFIX = PACKED + 4*N_SHAPES
DW_BYTES = 2*(9+1)*32


def layout():
    """Name, storage, shape, quantization scale. Storage order follows the engine."""
    yield "feature_dwconv.conv.weight", "<i2", (9, 32), 65536
    yield "feature_dwconv.conv.bias", "<i2", (32,), 128

    def linear(name, out_dim, in_dim):
        yield name+".fc.weight", "i1", (out_dim, in_dim), 128
        yield name+".fc.bias", "<i4", (out_dim,), 16384

    yield from linear("policy_pwconv_weight_linear.0", 64, 64)
    yield from linear("policy_pwconv_weight_linear.1", 528, 64)
    for kind in ("corner", "edge", "center", "quad"):
        for sub in ("up1", "up2", "down"):
            dims = (64, 64) if sub == "down" else (128, 64)
            yield from linear("value_"+kind+"."+sub, *dims)
    for i, dims in enumerate(((64, 320), (64, 64), (4, 64))):
        yield from linear(f"value_linear.{i}", *dims)
    yield "policy_output.weight", "<f4", (1, 16, 1, 1), 1/(128**3)
    yield "policy_output.bias", "<f4", (1,), 1


class Export:
    def __init__(self, path):
        self.path = Path(path)
        self.sha = hashlib.sha256(self.path.read_bytes()).hexdigest()
        with lz4.frame.open(self.path, "rb") as f:
            header = f.read(20)
            if len(header) != 20:
                raise ValueError("Truncated Mix9sVQ header")
            magic, arch, rules, sizes, desc = struct.unpack("<5I", header)
            if (magic != 0xACD8CC6A or arch != ARCH or not rules & 1
                    or not sizes & (1 << 14) or desc > 1 << 20):
                raise ValueError("Expected a Freestyle 15x15 Mix9sVQ export")
            self.header = header + f.read(desc)
            self.body = f.read(PAYLOAD+1)
        if len(self.body) != PAYLOAD or len(self.header) != 20+desc:
            raise ValueError("Wrong payload length")
        self.params = {}
        offset = PREFIX
        for name, dtype, shape, scale in layout():
            raw = np.frombuffer(self.body, dtype, int(np.prod(shape)), offset).reshape(shape)
            offset += raw.nbytes
            if name.startswith("value_linear.2."):
                if raw[3].any():
                    raise ValueError("Expected padded three-output value head")
                raw = raw[:3]
            if name == "feature_dwconv.conv.weight":
                raw = raw.T.reshape(32, 1, 3, 3)
            self.params[name] = raw.astype(np.float32)/scale
        if offset+44 != PAYLOAD:
            raise ValueError("Unexpected head layout")
        if self.pack(self.params) != self.body:
            raise ValueError("Initial weights cannot be represented losslessly")

    def tables(self):
        books = decode_books(memoryview(self.body)[:PACKED]).reshape(2, 65536, 64)
        ids = np.frombuffer(self.body, "<u2", 2*N_SHAPES, PACKED).reshape(2, N_SHAPES)
        return books, ids

    def pack(self, params):
        if set(params) != set(self.params):
            raise ValueError("Unexpected parameter names")
        parts = [self.body[:PREFIX]]
        for name, dtype, shape, scale in layout():
            a = np.asarray(params[name])
            if a.shape != self.params[name].shape or not np.isfinite(a).all():
                raise ValueError(f"Invalid tensor {name}")
            if name.startswith("value_linear.2."):
                a = np.concatenate([a, np.zeros_like(a[:1])])
            if name == "feature_dwconv.conv.weight":
                a = a.reshape(32, 9).T
            a = a.astype(np.float64)*scale
            if np.dtype(dtype).kind == "i":
                limits = np.iinfo(dtype)
                a = np.clip(np.rint(a), limits.min, limits.max)
            quant = a.astype(dtype)
            if not np.isfinite(quant).all():
                raise ValueError(f"Overflow in {name}")
            parts.append(quant.tobytes())
        parts.append(self.body[-44:])
        data = b"".join(parts)
        if len(data) != PAYLOAD or data[:PREFIX+DW_BYTES] != self.body[:PREFIX+DW_BYTES]:
            raise ValueError("Frozen feature section changed")
        return data

    def save(self, params, dest):
        body = self.pack(params)
        # Keep intact metadata for an unmodified round trip. Restrict a new
        # fine-tune to Freestyle 15x15, even if the input supported other rules.
        header = self.header
        if body != self.body:
            desc = ("Momoku Mix9sVQ fixed features, source "+self.sha).encode()
            header = struct.pack("<5I", 0xACD8CC6A, ARCH, 1, 1 << 14, len(desc)) + desc
        with Path(dest).open("xb") as f:
            f.write(lz4.frame.compress(header+body))
