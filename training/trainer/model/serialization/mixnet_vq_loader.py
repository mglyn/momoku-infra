"""Exact lossless loader converting Mix9sVQ `.bin`/`.bin.lz4` weights to Mix9sVQDictionaryNet."""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path
from typing import Any

import lz4.frame
import numpy as np
import torch

MIX9SVQ_MAGIC = 0xACD8CC6A
MIX9SVQ_ARCH_HASH_BASE = 0x84A071FE
FREESTYLE_RULE_BIT = 1
BOARDSIZE_15_BIT = 1 << 14
MAX_DESC_BYTES = 1 << 20
SHAPE_NUM = 442503
CODEBOOK_ENTRIES = 65536
FEATURE_DIM = 64
POLICY_DIM = 32
POLICY_PWCONV_DIM = 16
VALUE_DIM = 64
DWCONV_DIM = 32
MIX9SVQ_F64_ARCH_HASH = (
    MIX9SVQ_ARCH_HASH_BASE
    ^ ((DWCONV_DIM // 8) << 20)
    ^ ((VALUE_DIM // 8) << 14)
    ^ ((POLICY_DIM // 8) << 8)
    ^ (FEATURE_DIM // 8)
)  # 0x84e275f6

PACKED_CODEBOOK_BYTES = 2 * CODEBOOK_ENTRIES * FEATURE_DIM * 10 // 8  # 10,485,760
MAPPING_INDEX_BYTES = 2 * SHAPE_NUM * 2  # 1,770,012
DWCONV_WEIGHT_BYTES = 9 * DWCONV_DIM * 2  # 576
DWCONV_BIAS_BYTES = DWCONV_DIM * 2  # 64
HEAD_BUCKET_BYTES = 152768
EXPECTED_BODY_BYTES = (
    PACKED_CODEBOOK_BYTES
    + MAPPING_INDEX_BYTES
    + DWCONV_WEIGHT_BYTES
    + DWCONV_BIAS_BYTES
    + HEAD_BUCKET_BYTES
)  # 12,409,180
MAX_DECOMPRESSED_BYTES = 20 + MAX_DESC_BYTES + EXPECTED_BODY_BYTES


def unpack_codebook_10bit(packed: bytes | memoryview) -> np.ndarray:
    """Unpack signed 10-bit Mix9sVQ codebook stream -> int16[2, 65536, 64]."""
    arr = np.frombuffer(packed, dtype=np.uint8)
    if arr.size != PACKED_CODEBOOK_BYTES:
        raise ValueError(
            f"Expected {PACKED_CODEBOOK_BYTES} packed codebook bytes, got {arr.size}"
        )
    b = arr.reshape(-1, 5).astype(np.uint64)
    bits = (
        b[:, 0]
        | (b[:, 1] << np.uint64(8))
        | (b[:, 2] << np.uint64(16))
        | (b[:, 3] << np.uint64(24))
        | (b[:, 4] << np.uint64(32))
    )
    out = np.empty((b.shape[0], 4), dtype=np.int16)
    for j in range(4):
        v = ((bits >> np.uint64(10 * j)) & np.uint64(1023)).astype(np.int32)
        out[:, j] = ((v ^ 512) - 512).astype(np.int16)
    return out.reshape(2, CODEBOOK_ENTRIES, FEATURE_DIM)


def read_mix9svq_binary(
    path: str | os.PathLike[str],
    *,
    require_freestyle_15: bool = True,
) -> dict[str, Any]:
    """Read, decompress (if LZ4), and validate a standard 64f32p64v32d Mix9sVQ binary."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mix9sVQ weight file not found: {p}")
    raw_file = p.read_bytes()
    file_sha256 = hashlib.sha256(raw_file).hexdigest()

    if len(raw_file) >= 4 and raw_file[:4] == b"\x04\x22\x4d\x18":
        with lz4.frame.LZ4FrameDecompressor() as dctx:
            raw = dctx.decompress(raw_file, max_length=MAX_DECOMPRESSED_BYTES + 1)
            if len(raw) > MAX_DECOMPRESSED_BYTES or not dctx.eof:
                raise ValueError(
                    f"Decompressed Mix9sVQ payload exceeds cap ({MAX_DECOMPRESSED_BYTES} B): {p}"
                )
            if dctx.unused_data:
                raise ValueError(
                    f"Mix9sVQ LZ4 stream has {len(dctx.unused_data)} trailing byte(s) after frame end: {p}"
                )
    else:
        if len(raw_file) > MAX_DECOMPRESSED_BYTES:
            raise ValueError(
                f"Raw Mix9sVQ payload exceeds cap ({MAX_DECOMPRESSED_BYTES} B): {p}"
            )
        raw = raw_file

    if len(raw) < 20:
        raise ValueError(f"Truncated Mix9sVQ header ({len(raw)} bytes): {p}")
    magic, arch_hash, rule_mask, boardsize_mask, desc_len = struct.unpack_from("<5I", raw, 0)
    if magic != MIX9SVQ_MAGIC:
        raise ValueError(f"Invalid Mix9sVQ magic {hex(magic)} (expected {hex(MIX9SVQ_MAGIC)})")
    if arch_hash != MIX9SVQ_F64_ARCH_HASH:
        raise ValueError(
            f"Unsupported Mix9sVQ arch_hash {hex(arch_hash)} "
            f"(expected 64f32p64v32d {hex(MIX9SVQ_F64_ARCH_HASH)})"
        )
    if require_freestyle_15:
        if not (rule_mask & FREESTYLE_RULE_BIT):
            raise ValueError(f"Weight rule_mask {hex(rule_mask)} does not include freestyle")
        if not (boardsize_mask & BOARDSIZE_15_BIT):
            raise ValueError(
                f"Weight boardsize_mask {hex(boardsize_mask)} does not include 15x15"
            )
    if desc_len > MAX_DESC_BYTES or 20 + desc_len > len(raw):
        raise ValueError(f"Invalid Mix9sVQ description length {desc_len}")

    desc = raw[20 : 20 + desc_len].decode("utf-8", errors="replace")
    body = raw[20 + desc_len :]
    if len(body) != EXPECTED_BODY_BYTES:
        raise ValueError(
            f"Unexpected Mix9sVQ payload body length {len(body)} "
            f"(expected {EXPECTED_BODY_BYTES})"
        )

    return {
        "file_sha256": file_sha256,
        "body_sha256": hashlib.sha256(body).hexdigest(),
        "arch_hash": arch_hash,
        "rule_mask": rule_mask,
        "boardsize_mask": boardsize_mask,
        "description": desc,
        "body": body,
    }


def _read_fc(mv: memoryview, off: int, out_dim: int, in_dim: int) -> tuple[np.ndarray, np.ndarray, int]:
    w_bytes = out_dim * in_dim
    b_bytes = out_dim * 4
    w = np.frombuffer(mv[off : off + w_bytes], dtype="<i1").reshape(out_dim, in_dim).copy()
    off += w_bytes
    b = np.frombuffer(mv[off : off + b_bytes], dtype="<i4").reshape(out_dim).copy()
    off += b_bytes
    return w, b, off


def _read_star_block(mv: memoryview, off: int, out_dim: int, in_dim: int) -> tuple[dict[str, torch.Tensor], int]:
    up1_w, up1_b, off = _read_fc(mv, off, out_dim * 2, in_dim)
    up2_w, up2_b, off = _read_fc(mv, off, out_dim * 2, in_dim)
    down_w, down_b, off = _read_fc(mv, off, out_dim, out_dim)
    tensors = {
        "up1.fc.weight": torch.from_numpy(up1_w.astype(np.float32) / 128.0),
        "up1.fc.bias": torch.from_numpy(up1_b.astype(np.float32) / 16384.0),
        "up2.fc.weight": torch.from_numpy(up2_w.astype(np.float32) / 128.0),
        "up2.fc.bias": torch.from_numpy(up2_b.astype(np.float32) / 16384.0),
        "down.fc.weight": torch.from_numpy(down_w.astype(np.float32) / 128.0),
        "down.fc.bias": torch.from_numpy(down_b.astype(np.float32) / 16384.0),
    }
    return tensors, off


def load_mix9svq_binary_to_state_dict(
    path: str | os.PathLike[str],
    *,
    require_freestyle_15: bool = True,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Reverse-load a Mix9sVQ `.bin`/`.bin.lz4` into an exact Mix9sVQDictionaryNet state_dict.

    Every quantization scale in Mix9sVQ (`32`, `128`, `16384`, `65536`, `128**3`) is an exact
    power of two, so float32 represents every quantized parameter with zero mantissa rounding
    error and step-0 re-export is byte-for-byte identical to the source payload body.
    """
    parsed = read_mix9svq_binary(path, require_freestyle_15=require_freestyle_15)
    body = parsed["body"]
    mv = memoryview(body)
    off = 0

    codebook_i16 = unpack_codebook_10bit(mv[off : off + PACKED_CODEBOOK_BYTES])
    off += PACKED_CODEBOOK_BYTES

    mapping_u16 = (
        np.frombuffer(mv[off : off + MAPPING_INDEX_BYTES], dtype="<u2")
        .reshape(2, SHAPE_NUM)
        .copy()
    )
    off += MAPPING_INDEX_BYTES

    dw_w_i16 = (
        np.frombuffer(mv[off : off + DWCONV_WEIGHT_BYTES], dtype="<i2")
        .reshape(9, DWCONV_DIM)
        .copy()
    )
    off += DWCONV_WEIGHT_BYTES

    dw_b_i16 = (
        np.frombuffer(mv[off : off + DWCONV_BIAS_BYTES], dtype="<i2")
        .reshape(DWCONV_DIM)
        .copy()
    )
    off += DWCONV_BIAS_BYTES

    # HeadBucket[0]
    p_l1_w, p_l1_b, off = _read_fc(mv, off, POLICY_DIM * 2, FEATURE_DIM)
    p_l2_w, p_l2_b, off = _read_fc(
        mv, off, POLICY_PWCONV_DIM * POLICY_DIM + POLICY_PWCONV_DIM, POLICY_DIM * 2
    )

    sd: dict[str, torch.Tensor] = {
        "centroids": torch.from_numpy(codebook_i16.astype(np.float32) / 32.0),
        "assignments": torch.from_numpy(mapping_u16.astype(np.int32)),
        "dictionary_initialized": torch.tensor(True, dtype=torch.bool),
        "feature_dwconv.conv.weight": torch.from_numpy(
            dw_w_i16.T.reshape(DWCONV_DIM, 1, 3, 3).astype(np.float32) / 65536.0
        ),
        "feature_dwconv.conv.bias": torch.from_numpy(dw_b_i16.astype(np.float32) / 128.0),
        "policy_pwconv_weight_linear.0.fc.weight": torch.from_numpy(
            p_l1_w.astype(np.float32) / 128.0
        ),
        "policy_pwconv_weight_linear.0.fc.bias": torch.from_numpy(
            p_l1_b.astype(np.float32) / 16384.0
        ),
        "policy_pwconv_weight_linear.1.fc.weight": torch.from_numpy(
            p_l2_w.astype(np.float32) / 128.0
        ),
        "policy_pwconv_weight_linear.1.fc.bias": torch.from_numpy(
            p_l2_b.astype(np.float32) / 16384.0
        ),
    }

    for prefix, in_dim in (
        ("value_corner", FEATURE_DIM),
        ("value_edge", FEATURE_DIM),
        ("value_center", FEATURE_DIM),
        ("value_quad", VALUE_DIM),
    ):
        block_sd, off = _read_star_block(mv, off, VALUE_DIM, in_dim)
        for k, v in block_sd.items():
            sd[f"{prefix}.{k}"] = v

    v_l1_w, v_l1_b, off = _read_fc(mv, off, VALUE_DIM, FEATURE_DIM + VALUE_DIM * 4)
    v_l2_w, v_l2_b, off = _read_fc(mv, off, VALUE_DIM, VALUE_DIM)
    v_l3_w, v_l3_b, off = _read_fc(mv, off, 4, VALUE_DIM)

    sd["value_linear.0.fc.weight"] = torch.from_numpy(v_l1_w.astype(np.float32) / 128.0)
    sd["value_linear.0.fc.bias"] = torch.from_numpy(v_l1_b.astype(np.float32) / 16384.0)
    sd["value_linear.1.fc.weight"] = torch.from_numpy(v_l2_w.astype(np.float32) / 128.0)
    sd["value_linear.1.fc.bias"] = torch.from_numpy(v_l2_b.astype(np.float32) / 16384.0)
    sd["value_linear.2.fc.weight"] = torch.from_numpy(v_l3_w[:3].astype(np.float32) / 128.0)
    sd["value_linear.2.fc.bias"] = torch.from_numpy(v_l3_b[:3].astype(np.float32) / 16384.0)

    pol_out_w = np.frombuffer(mv[off : off + 64], dtype="<f4").copy()
    off += 64
    pol_out_b = np.frombuffer(mv[off : off + 4], dtype="<f4").copy()
    off += 4
    off += 44  # padding to 64B boundary
    if off != EXPECTED_BODY_BYTES:
        raise RuntimeError(f"Internal offset mismatch: {off} != {EXPECTED_BODY_BYTES}")

    sd["policy_output.weight"] = torch.from_numpy(
        (pol_out_w * float(128**3)).reshape(1, POLICY_PWCONV_DIM, 1, 1).astype(np.float32)
    )
    sd["policy_output.bias"] = torch.from_numpy(pol_out_b.astype(np.float32))

    meta = {
        "source_path": str(Path(path).resolve()),
        "source_file_sha256": parsed["file_sha256"],
        "source_body_sha256": parsed["body_sha256"],
        "source_arch_hash": hex(parsed["arch_hash"]),
        "source_rule_mask": parsed["rule_mask"],
        "source_boardsize_mask": parsed["boardsize_mask"],
        "source_description": parsed["description"],
    }
    return sd, meta


def convert_mix9svq_binary_to_ckpt(
    bin_path: str | os.PathLike[str],
    out_pt_path: str | os.PathLike[str],
    *,
    require_freestyle_15: bool = True,
    verify_roundtrip: bool = True,
) -> dict[str, Any]:
    """Convert a Mix9sVQ `.bin`/`.bin.lz4` into a verified Mix9sVQDictionaryNet `.pt` checkpoint."""
    import io

    from model import build_model
    from model.serialization import build_serializer

    sd, meta = load_mix9svq_binary_to_state_dict(
        bin_path, require_freestyle_15=require_freestyle_15
    )
    model = build_model(
        "mix9svq_dictionary",
        dim_middle=128,
        dim_feature=FEATURE_DIM,
        dim_policy=POLICY_DIM,
        dim_value=VALUE_DIM,
        dim_dwconv=DWCONV_DIM,
        input_type="basicns",
        codebook_size=CODEBOOK_ENTRIES,
    )
    model.load_state_dict(sd, strict=True)
    model.eval()

    roundtrip_sha256 = None
    if verify_roundtrip:
        serializer = build_serializer(
            "mix9svq_dictionary",
            rules=["freestyle"],
            boardsizes=[15],
        )
        buf = io.BytesIO()
        with torch.no_grad():
            serializer.serialize(buf, model, torch.device("cpu"))
        roundtrip_body = buf.getvalue()
        roundtrip_sha256 = hashlib.sha256(roundtrip_body).hexdigest()
        if roundtrip_sha256 != meta["source_body_sha256"]:
            raise RuntimeError(
                "Step-0 roundtrip payload SHA-256 mismatch: "
                f"expected {meta['source_body_sha256']}, got {roundtrip_sha256}"
            )

    out = Path(out_pt_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    payload = {
        "model": model.state_dict(),
        "metadata": {
            "model_type": "mix9svq_dictionary",
            "converted_from_mix9svq_binary": True,
            **meta,
            "roundtrip_body_sha256": roundtrip_sha256,
        },
    }
    torch.save(payload, tmp)
    os.replace(tmp, out)
    return payload["metadata"]
