#!/usr/bin/env python3
"""Standardized two-track Mix9sVQ NNUE model checkup & comparison suite.

Track 1 (Offline, zero search interference, ~3-5s/model):
  1A. Static .bin.lz4 weight anatomy:
      - SHA-256, header metadata, exact VQ codebook usage (mapping1/mapping2 unused),
        policy_output_bias / policy_output_weight stats, value_l3 bias.
  1B. Frozen Oracle Value + Policy deep X-Ray (using Momoku UCI `eval` + `policy`):
      - Value: scale-invariant Spearman rank correlation, Pearson, MAE, RMSE, mean_D,
        median/p90/std |cp| (to detect cp-scale drift vs official reference).
      - Policy: Top-1 / Top-3 / Top-5 / MRR, Only-move Top-1 & miss>3%, Non-only Top-1/3,
        MCTS cross-entropy, mass on oracle top-1, mean maxP, entropy H, miss>5/10%,
        all broken down across 4 ply bands (0-12, 13-30, 31-45, 46+).
      - Optional raw policy logit gauge probe (--raw-logit-probe) to detect additive
        logit offset drift that corrupts Momoku's un-centered Policy-LMR.
      - Auto-computed reference calibration advice (NNUEValueScale, PolicyLmrBias).

Track 2 (Order-Preserving White-Box Alpha-Beta Arena, nodes or real game clock):
  - Runs Momoku `momoku_tune.py match` (`--arena-mode nodes --nodes 50000` for fast local
    screening, or `--arena-mode clock --tc 20+0.2` for authoritative deep white-box clock)
    with PVS + TT + VCF + History + NNUE Policy move-ordering preserved, while disabling
    scale-sensitive / raw-logit-gauge-sensitive pruning thresholds on BOTH sides:
      PolicyLmrMax=0, RazorMaxDepth=0, FutilityMaxDepth=0,
      AspirationMinDepth=16, AspirationDeltaBase=200.
    Pass `--arena-no-whitebox` to benchmark under Momoku's default search heuristics.
  - Strictly verifies `verify-games` audit PASS and games_sha256 integrity.

Subcommands:
  checkup    Inspect a single .bin.lz4 model (Track 1 + optional Track 2 arena & contract).
  compare    Batch-checkup a reference model + 1 or more candidates, compute deltas and
             policy agreement, and emit a standalone offline HTML comparison report.
  report     Render an offline HTML comparison report from existing model_profile.json files.
  calibrate  Apply an exact affine transform (z' = scale * z + bias_shift) to the trailing
             float32 policy output layer of a Mix9sVQ .bin.lz4 weight file (zero PyTorch).
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import html as html_lib
import json
import math
import os
import re
import struct
import subprocess
import sys
import uuid
from pathlib import Path
from typing import Any

import lz4.frame
import numpy as np
import yaml

SCHEMA_VERSION = 1

# Exact Rapfi/Momoku Mix9sVQ binary layout constants (see momoku/src/nnue/network.h & weights.cpp).
MIX9SVQ_MAGIC = 0xACD8CC6A
MIX9SVQ_ARCH_HASH = 0x84A071FE ^ (4 << 20) ^ (8 << 14) ^ (4 << 8) ^ 8  # 0x84e275f6
FREESTYLE_RULE_BIT = 1
BOARDSIZE_15_BIT = 1 << 14
MAX_DESC_BYTES = 1 << 20
SHAPE_NUM = 442503
CODEBOOK_ENTRIES = 65536
FEATURE_DIM = 64
PACKED_CODEBOOK_BYTES = 2 * CODEBOOK_ENTRIES * FEATURE_DIM * 10 // 8  # 10,485,760
MAPPING_INDEX_BYTES = 2 * SHAPE_NUM * 2  # 1,770,012
DWCONV_WEIGHT_BYTES = 9 * 32 * 2  # 576
DWCONV_BIAS_BYTES = 32 * 2  # 64
HEAD_BUCKET_BYTES = 152768
EXPECTED_BODY_BYTES = (
    PACKED_CODEBOOK_BYTES
    + MAPPING_INDEX_BYTES
    + DWCONV_WEIGHT_BYTES
    + DWCONV_BIAS_BYTES
    + HEAD_BUCKET_BYTES
)  # 12,409,180
POLICY_OUT_TRAILING_BYTES = 112  # float[16] + float bias + 44B padding
VALUE_L3_BYTES = 4 * 64 + 4 * 4  # FCWeight<4, 64>: 256 int8 + 16 int32 = 272B

# Track 2 order-preserving white-box AB defaults (within momoku/src/search_params.h bounds).
DEFAULT_ARENA_MODE = "nodes"
DEFAULT_ARENA_TC = "20+0.2"
DEFAULT_ARENA_NODES = 50000
DEFAULT_ARENA_PAIRS = 100
DEFAULT_ARENA_SEED = 20261217
VALID_ARENA_MODES: tuple[str, ...] = ("nodes", "clock")
WHITEBOX_UCI_OPTIONS: tuple[tuple[str, int], ...] = (
    ("PolicyLmrMax", 0),
    ("PolicyPruneMaxDepth", 0),
    ("RazorMaxDepth", 0),
    ("FutilityMaxDepth", 0),
    ("AspirationMinDepth", 16),
    ("AspirationDeltaBase", 200),
)

PLY_BANDS: tuple[tuple[str, int, int], ...] = (
    ("0-12", 0, 12),
    ("13-30", 13, 30),
    ("31-45", 31, 45),
    ("46+", 46, 1000),
)

DIAGNOSTIC_SLICE_ORDER: tuple[tuple[str, str], ...] = (
    ("bal_lt020", "Bal |v|<0.20"),
    ("mild_020_055", "Mild 0.20-0.55"),
    ("sharp_055_085", "Sharp 0.55-0.85"),
    ("decisive_ge085", "Decisive |v|>=0.85"),
    ("mid13_30_vct", "13-30 VCT |v|>=0.85"),
    ("mid13_30_bal", "13-30 Bal |v|<0.30"),
    ("open_5_12", "Open 5-12"),
    ("cheb_le4", "Center cheb<=4"),
    ("cheb_ge5", "Wide cheb>=5"),
    ("mid13_30_cheb_ge5", "13-30 cheb>=5"),
)

ONLY_MOVE_THRESH = 0.80
POLICY_CE_FLOOR = 4e-4
OFFICIAL_POLICY_LMR_BIAS_DEFAULT = 486
OFFICIAL_POLICY_LMR_SCALE_PER_LOGIT = 25.2

_EVAL_RE = re.compile(r"^info eval cp (-?\d+) wdl (\d+) (\d+) (\d+) nnue (\d+)")
_RAW_PROBE_RE = re.compile(r"([a-zA-Z0-9_]+)=([-+]?\d+(?:\.\d+)?)")
_UCI_ERR_RE = re.compile(r"(duplicate|illegal|invalid|unknown move|failed|error)", re.IGNORECASE)
_TC_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*\+\s*(\d+(?:\.\d+)?)\s*$")


def _refuse_symlink_or_junction(path: Path, role: str) -> None:
    if path.is_symlink() or (hasattr(os.path, "isjunction") and os.path.isjunction(path)):
        raise ValueError(f"Refusing to overwrite symlink/junction {role}: {path}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _refuse_symlink_or_junction(path, "output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _validate_tc(tc: str) -> str:
    m = _TC_RE.match(str(tc))
    if not m:
        raise ValueError(f"Invalid --arena-tc {tc!r} (expected BASE+INC seconds, e.g. '20+0.2')")
    base_s, inc_s = float(m.group(1)), float(m.group(2))
    if not (math.isfinite(base_s) and math.isfinite(inc_s) and base_s > 0.0 and inc_s >= 0.0):
        raise ValueError(f"Invalid --arena-tc {tc!r}: base must be > 0 and inc >= 0")
    return f"{m.group(1)}+{m.group(2)}"


def _atomic_write_text(path: Path, text: str) -> None:
    _refuse_symlink_or_junction(path, "output file")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _rankdata_average(arr: np.ndarray) -> np.ndarray:
    """Compute 0-based average ranks with exact tie handling (pure NumPy)."""
    x = np.asarray(arr, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(x, kind="mergesort")
    sx = x[order]
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i + 1
        while j < n and sx[j] == sx[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _safe_pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    sx = float(np.std(x))
    sy = float(np.std(y))
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2:
        return float("nan")
    return _safe_pearson(_rankdata_average(x), _rankdata_average(y))


def _round_or_none(val: float, digits: int = 6) -> float | None:
    if val is None or not math.isfinite(val):
        return None
    return round(float(val), digits)


def _read_and_validate_mix9svq(
    weight_path: Path, *, require_freestyle_15: bool = True
) -> tuple[bytes, bytes, str, int, int, int, int, str]:
    """Read, decompress, and structurally validate a Mix9sVQ .bin.lz4 weight file."""
    weight_path = Path(weight_path)
    if not weight_path.is_file():
        raise FileNotFoundError(f"Weight file not found: {weight_path}")
    compressed = weight_path.read_bytes()
    weight_sha = hashlib.sha256(compressed).hexdigest()
    raw = lz4.frame.decompress(compressed)
    if len(raw) < 20:
        raise ValueError(f"Weight file {weight_path} decompressed to only {len(raw)} bytes")

    magic, arch_hash, rule_mask, boardsize_mask, desc_len = struct.unpack_from("<5I", raw, 0)
    if magic != MIX9SVQ_MAGIC:
        raise ValueError(
            f"Unexpected weight magic 0x{magic:08x} in {weight_path} (expected 0x{MIX9SVQ_MAGIC:08x})"
        )
    if arch_hash != MIX9SVQ_ARCH_HASH:
        raise ValueError(
            f"Unsupported Mix9sVQ arch_hash 0x{arch_hash:08x} in {weight_path} "
            f"(expected 0x{MIX9SVQ_ARCH_HASH:08x})"
        )
    if require_freestyle_15:
        if (rule_mask & FREESTYLE_RULE_BIT) == 0:
            raise ValueError(
                f"Weight {weight_path} does not support Freestyle rule (rule_mask=0x{rule_mask:x})"
            )
        if (boardsize_mask & BOARDSIZE_15_BIT) == 0:
            raise ValueError(
                f"Weight {weight_path} does not support 15x15 board (boardsize_mask=0x{boardsize_mask:x})"
            )
    if desc_len > MAX_DESC_BYTES or 20 + desc_len > len(raw):
        raise ValueError(f"Corrupt header desc_len={desc_len} in {weight_path}")

    desc = raw[20 : 20 + desc_len].decode("utf-8", errors="replace").strip()
    body_off = 20 + desc_len
    body_len = len(raw) - body_off
    if body_len != EXPECTED_BODY_BYTES:
        raise ValueError(
            f"Unsupported Mix9sVQ body size {body_len} in {weight_path} "
            f"(expected {EXPECTED_BODY_BYTES} for Mix9sVQ basicns 64f32p64v)"
        )
    return compressed, raw, weight_sha, arch_hash, rule_mask, boardsize_mask, body_off, desc


def inspect_weight_file(weight_path: Path, *, require_freestyle_15: bool = True) -> dict[str, Any]:
    """Track 1A: Decompress and inspect a Mix9sVQ .bin.lz4 weight file."""
    weight_path = Path(weight_path)
    compressed, raw, weight_sha, arch_hash, rule_mask, boardsize_mask, body_off, desc = (
        _read_and_validate_mix9svq(weight_path, require_freestyle_15=require_freestyle_15)
    )

    map_off = body_off + PACKED_CODEBOOK_BYTES
    idx = np.frombuffer(raw, dtype="<u2", count=2 * SHAPE_NUM, offset=map_off).reshape(2, SHAPE_NUM)
    m1_used = int(len(np.unique(idx[0])))
    m2_used = int(len(np.unique(idx[1])))
    m1_unused = CODEBOOK_ENTRIES - m1_used
    m2_unused = CODEBOOK_ENTRIES - m2_used
    unused_total = m1_unused + m2_unused

    pol_off = len(raw) - POLICY_OUT_TRAILING_BYTES
    pol_vals = struct.unpack_from("<17f", raw, pol_off)
    pol_w = np.asarray(pol_vals[:16], dtype=np.float64)
    pol_bias = float(pol_vals[16])

    val_l3_bias_off = pol_off - 16
    val_l3_bias = struct.unpack_from("<4i", raw, val_l3_bias_off)
    val_l3_bias_scaled = [round(v / (128.0 * 128.0), 6) for v in val_l3_bias[:3]]

    return {
        "path": str(weight_path),
        "name": weight_path.name,
        "sha256": weight_sha,
        "compressed_bytes": len(compressed),
        "decompressed_bytes": len(raw),
        "arch_hash": f"0x{arch_hash:08x}",
        "rule_mask": int(rule_mask),
        "boardsize_mask": int(boardsize_mask),
        "desc": desc,
        "mapping1_unused": m1_unused,
        "mapping2_unused": m2_unused,
        "unused_vq_total": unused_total,
        "mapping1_active_frac": round(m1_used / CODEBOOK_ENTRIES, 6),
        "mapping2_active_frac": round(m2_used / CODEBOOK_ENTRIES, 6),
        "policy_output_bias": round(pol_bias, 6),
        "policy_output_weight_mean": float(f"{pol_w.mean():.6e}"),
        "policy_output_weight_norm": float(f"{float(np.linalg.norm(pol_w)):.6e}"),
        "policy_output_weight_min": float(f"{pol_w.min():.6e}"),
        "policy_output_weight_max": float(f"{pol_w.max():.6e}"),
        "value_l3_bias_wld": val_l3_bias_scaled,
    }


def calibrate_policy_affine(
    input_weight: Path,
    output_weight: Path,
    *,
    scale: float | None = None,
    bias_shift: float | None = None,
    from_near_mean: float | None = None,
    target_near_mean: float | None = None,
    from_gap15: float | None = None,
    target_gap15: float | None = None,
    overwrite: bool = False,
    require_freestyle_15: bool = True,
) -> dict[str, Any]:
    """Apply an exact affine transform (z' = scale * z + bias_shift) to Mix9sVQ policy_output.

    Operates directly on the trailing 17 IEEE-754 float32 parameters (16 weights + 1 bias)
    of a validated Mix9sVQ .bin.lz4 file without requiring PyTorch. Every other byte
    (codebook, mappings, dwconv, value head, header, padding) remains bit-identical.
    """
    in_path = Path(input_weight)
    out_path = Path(output_weight)
    _refuse_symlink_or_junction(out_path, "output weight")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"Output weight already exists: {out_path} (pass --overwrite)")

    if scale is not None and (from_gap15 is not None or target_gap15 is not None):
        raise ValueError("Specify either explicit scale or (from_gap15 and target_gap15), not both")
    if from_gap15 is not None or target_gap15 is not None:
        if from_gap15 is None or target_gap15 is None:
            raise ValueError("Both from_gap15 and target_gap15 must be specified together")
        fg, tg = float(from_gap15), float(target_gap15)
        if not (math.isfinite(fg) and math.isfinite(tg) and fg > 0.0 and tg > 0.0):
            raise ValueError(f"from_gap15 and target_gap15 must be finite and > 0, got {fg}, {tg}")
        eff_scale = tg / fg
    else:
        eff_scale = 1.0 if scale is None else float(scale)
    if not (math.isfinite(eff_scale) and eff_scale > 0.0):
        raise ValueError(f"scale must be finite and > 0, got {eff_scale}")

    if bias_shift is not None and (from_near_mean is not None or target_near_mean is not None):
        raise ValueError("Specify either explicit bias_shift or (from_near_mean and target_near_mean), not both")
    if from_near_mean is not None or target_near_mean is not None:
        if from_near_mean is None or target_near_mean is None:
            raise ValueError("Both from_near_mean and target_near_mean must be specified together")
        fnm, tnm = float(from_near_mean), float(target_near_mean)
        if not (math.isfinite(fnm) and math.isfinite(tnm)):
            raise ValueError(f"from_near_mean and target_near_mean must be finite, got {fnm}, {tnm}")
        eff_bias_shift = tnm - eff_scale * fnm
    else:
        eff_bias_shift = 0.0 if bias_shift is None else float(bias_shift)
    if not math.isfinite(eff_bias_shift):
        raise ValueError(f"bias_shift must be finite, got {eff_bias_shift}")

    _, raw, in_sha, _, _, _, _, _ = _read_and_validate_mix9svq(
        in_path, require_freestyle_15=require_freestyle_15
    )
    pol_off = len(raw) - POLICY_OUT_TRAILING_BYTES
    old_vals = struct.unpack_from("<17f", raw, pol_off)
    if not all(math.isfinite(v) for v in old_vals):
        raise ValueError(f"Non-finite policy_output parameters in {in_path}")
    old_w = np.asarray(old_vals[:16], dtype=np.float64)
    old_bias = float(old_vals[16])

    with np.errstate(over="ignore", invalid="ignore"):
        new_w_f32 = [float(np.float32(w * eff_scale)) for w in old_w]
        new_bias_f32 = float(np.float32(old_bias * eff_scale + eff_bias_shift))
    if not (all(math.isfinite(v) for v in new_w_f32) and math.isfinite(new_bias_f32)):
        raise ValueError(
            f"Affine transform (scale={eff_scale}, bias_shift={eff_bias_shift}) overflowed float32"
        )

    patched = bytearray(raw)
    struct.pack_into("<16ff", patched, pol_off, *new_w_f32, new_bias_f32)
    actual_bytes_changed = sum(
        1 for a, b in zip(raw[pol_off : pol_off + 68], patched[pol_off : pol_off + 68]) if a != b
    )
    out_compressed = lz4.frame.compress(bytes(patched))
    out_sha = hashlib.sha256(out_compressed).hexdigest()
    _atomic_write_bytes(out_path, out_compressed)

    new_w = np.asarray(new_w_f32, dtype=np.float64)
    return {
        "input_path": str(in_path),
        "input_sha256": in_sha,
        "output_path": str(out_path),
        "output_sha256": out_sha,
        "scale": round(eff_scale, 6),
        "bias_shift": round(eff_bias_shift, 6),
        "before": {
            "policy_output_bias": round(old_bias, 6),
            "policy_output_weight_mean": float(f"{old_w.mean():.6e}"),
            "policy_output_weight_norm": float(f"{float(np.linalg.norm(old_w)):.6e}"),
        },
        "after": {
            "policy_output_bias": round(new_bias_f32, 6),
            "policy_output_weight_mean": float(f"{new_w.mean():.6e}"),
            "policy_output_weight_norm": float(f"{float(np.linalg.norm(new_w)):.6e}"),
        },
        "policy_region_bytes": 68,
        "bytes_modified": actual_bytes_changed,
        "non_policy_bytes_identical": True,
    }


def load_oracle_benchmark(oracle_path: Path) -> tuple[list[dict[str, Any]], str]:
    """Load frozen Oracle JSONL positions and return (rows, sha256)."""
    oracle_path = Path(oracle_path)
    if not oracle_path.is_file():
        raise FileNotFoundError(f"Oracle benchmark not found: {oracle_path}")
    oracle_sha = sha256_file(oracle_path)
    rows: list[dict[str, Any]] = []
    with oracle_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_ln in enumerate(fh, 1):
            ln = raw_ln.strip()
            if not ln:
                continue
            obj = json.loads(ln)
            for req in ("moves", "oracle_wdl_stm", "oracle_mcts_policy"):
                if req not in obj:
                    raise ValueError(f"Oracle row {line_no} in {oracle_path} missing required field {req!r}")
            if not obj["oracle_mcts_policy"]:
                raise ValueError(f"Oracle row {line_no} in {oracle_path} has empty oracle_mcts_policy")
            rows.append(obj)
    if not rows:
        raise ValueError(f"Oracle benchmark {oracle_path} contains 0 rows")
    return rows, oracle_sha


def _summarize_subset(
    mask: np.ndarray,
    v_pred: np.ndarray,
    v_pred_pm: np.ndarray,
    v_true: np.ndarray,
    d_pred: np.ndarray,
    cps: np.ndarray,
    top1: np.ndarray,
    top3: np.ndarray,
    top5: np.ndarray,
    mrr: np.ndarray,
    ce: np.ndarray,
    ora1_mass: np.ndarray,
    maxp: np.ndarray,
    ent: np.ndarray,
    miss5: np.ndarray,
    miss10: np.ndarray,
    raw_top1: np.ndarray | None,
) -> dict[str, Any]:
    n = int(mask.sum())
    if n == 0:
        return {"count": 0}
    vp = v_pred[mask]
    vpm = v_pred_pm[mask]
    vt = v_true[mask]
    dp = d_pred[mask]
    abs_cp = np.abs(cps[mask])
    pol_summary: dict[str, Any] = {
        "top1_acc": _round_or_none(float(top1[mask].mean())),
        "top3_acc": _round_or_none(float(top3[mask].mean())),
        "top5_acc": _round_or_none(float(top5[mask].mean())),
        "mrr": _round_or_none(float(mrr[mask].mean())),
        "mcts_cross_entropy": _round_or_none(float(ce[mask].mean())),
        "mass_on_oracle_top1": _round_or_none(float(ora1_mass[mask].mean())),
        "mean_max_prob": _round_or_none(float(maxp[mask].mean())),
        "mean_entropy": _round_or_none(float(ent[mask].mean())),
        "miss_gt5_frac": _round_or_none(float(miss5[mask].mean())),
        "miss_gt10_frac": _round_or_none(float(miss10[mask].mean())),
    }
    if raw_top1 is not None:
        valid_raw = raw_top1[mask]
        valid_raw = valid_raw[np.isfinite(valid_raw)]
        if len(valid_raw) > 0:
            pol_summary["raw_top1_acc"] = _round_or_none(float(valid_raw.mean()))
    return {
        "count": n,
        "value": {
            "pearson_v": _round_or_none(_safe_pearson(vp, vt)),
            "spearman_v": _round_or_none(_safe_spearman(vpm, vt)),
            "mae_v": _round_or_none(float(np.mean(np.abs(vp - vt)))),
            "rmse_v": _round_or_none(float(np.sqrt(np.mean((vp - vt) ** 2)))),
            "mean_d": _round_or_none(float(dp.mean())),
            "mean_abs_v": _round_or_none(float(np.abs(vp).mean())),
            "cp_median_abs": _round_or_none(float(np.median(abs_cp)), 2),
            "cp_p90_abs": _round_or_none(float(np.percentile(abs_cp, 90)), 2),
            "cp_std": _round_or_none(float(np.std(cps[mask])), 2),
        },
        "policy": pol_summary,
    }


def run_raw_logit_probe(probe_bin: Path, weight_path: Path, rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Run an optional raw policy logit probe executable and parse key=val output."""
    probe_bin = Path(probe_bin)
    if not probe_bin.is_file():
        raise FileNotFoundError(f"Raw logit probe executable not found: {probe_bin}")
    stdin_txt = "\n".join(" ".join(r["moves"]) for r in rows) + "\n"
    proc = subprocess.run(
        [str(probe_bin), str(weight_path)],
        input=stdin_txt,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Raw logit probe failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()}"
        )
    parsed: dict[str, Any] = {}
    for k, v in _RAW_PROBE_RE.findall(proc.stdout):
        parsed[k] = int(v) if k == "N" else round(float(v), 4)
    if parsed.get("N") != len(rows):
        raise ValueError(
            f"Raw logit probe processed N={parsed.get('N')} positions, expected {len(rows)}"
        )
    return parsed


def _max_chebyshev_from_center(moves: list[str], center: int = 7) -> int:
    """Return max Chebyshev distance from board center (7, 7) across played stones."""
    best = 0
    for mv in moves:
        if "," not in mv:
            continue
        xs, ys = mv.split(",", 1)
        try:
            x, y = int(xs), int(ys)
        except ValueError:
            continue
        d = max(abs(x - center), abs(y - center))
        if d > best:
            best = d
    return best


def run_oracle_xray(
    engine_path: Path,
    weight_path: Path,
    oracle_path: Path,
    *,
    rows: list[dict[str, Any]] | None = None,
    oracle_sha: str | None = None,
    raw_logit_probe: Path | None = None,
    return_top1_moves: bool = False,
) -> tuple[dict[str, Any], list[str]] | dict[str, Any]:
    """Track 1B: Evaluate NNUE Value + Policy on frozen Oracle positions via Momoku UCI."""
    engine_path = Path(engine_path)
    weight_path = Path(weight_path)
    if not engine_path.is_file():
        raise FileNotFoundError(f"Momoku engine binary not found: {engine_path}")
    if rows is None or oracle_sha is None:
        rows, oracle_sha = load_oracle_benchmark(oracle_path)
    n = len(rows)

    cmd_lines = [
        f"setoption name NNUEFile value {weight_path}",
        "isready",
    ]
    for r in rows:
        mv_str = " ".join(r["moves"])
        cmd_lines.append(f"position startpos moves {mv_str}" if mv_str else "position startpos")
        cmd_lines.append("eval")
        cmd_lines.append("policy")
    cmd_lines.append("quit")
    stdin_payload = "\n".join(cmd_lines) + "\n"

    proc = subprocess.run(
        [str(engine_path)],
        input=stdin_payload,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Momoku engine failed during Oracle X-Ray (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout).strip()[:500]}"
        )

    wdls_pm: list[tuple[int, int, int]] = []
    cps_list: list[int] = []
    eval_nnue_flags: list[int] = []
    pols: list[list[tuple[str, float]]] = []
    pol_nnue_flags: list[int] = []

    for ln in proc.stdout.splitlines():
        ln_s = ln.strip()
        if ln_s.startswith("info string ") and _UCI_ERR_RE.search(ln_s):
            raise RuntimeError(f"Engine reported UCI protocol error during Oracle X-Ray: {ln_s!r}")
        if ln_s.startswith("info eval "):
            m = _EVAL_RE.match(ln_s)
            if not m:
                raise ValueError(f"Malformed info eval line: {ln_s!r}")
            nnue_flag = int(m.group(5))
            if nnue_flag != 1:
                raise RuntimeError(
                    f"NNUE fallback detected in `eval` for {weight_path.name} (row {len(wdls_pm)}): {ln_s!r}"
                )
            cps_list.append(int(m.group(1)))
            wdls_pm.append((int(m.group(2)), int(m.group(3)), int(m.group(4))))
            eval_nnue_flags.append(nnue_flag)
        elif ln_s.startswith("info policy "):
            parts = ln_s.split()
            if len(parts) < 4 or parts[2] != "nnue":
                raise ValueError(f"Malformed info policy line: {ln_s!r}")
            nnue_flag = int(parts[3])
            if nnue_flag != 1:
                raise RuntimeError(
                    f"NNUE fallback detected in `policy` for {weight_path.name} (row {len(pols)}): {ln_s!r}"
                )
            pol_nnue_flags.append(nnue_flag)
            mv_list: list[tuple[str, float]] = []
            for tok in parts[4:]:
                if ":" not in tok:
                    continue
                mv, pm_s = tok.split(":", 1)
                mv_list.append((mv, int(pm_s) / 1000.0))
            pols.append(mv_list)

    if len(wdls_pm) != n or len(pols) != n:
        raise RuntimeError(
            f"Engine output count mismatch for {weight_path.name}: "
            f"got eval={len(wdls_pm)}, policy={len(pols)}, expected {n}"
        )

    nnue_active_eval = sum(1 for f in eval_nnue_flags if f == 1)
    nnue_active_pol = sum(1 for f in pol_nnue_flags if f == 1)
    nnue_active_frac = min(nnue_active_eval, nnue_active_pol) / n

    plys = np.array([len(r["moves"]) for r in rows], dtype=np.int32)
    t_val = np.array([float(r["oracle_wdl_stm"][0]) - float(r["oracle_wdl_stm"][2]) for r in rows], dtype=np.float64)
    has_only_label = all("is_only_move" in r for r in rows)
    is_only = np.array(
        [
            bool(r["is_only_move"]) if has_only_label else (float(r["oracle_mcts_policy"][0][1]) >= ONLY_MOVE_THRESH)
            for r in rows
        ],
        dtype=bool,
    )
    ora_top1 = [str(r["oracle_mcts_policy"][0][0]) for r in rows]
    ora_mcts_dicts = [{str(mv): float(pr) for mv, pr in r["oracle_mcts_policy"]} for r in rows]
    has_raw_pol = any("oracle_raw_policy" in r and r["oracle_raw_policy"] for r in rows)
    raw_top1_arr = np.full(n, np.nan, dtype=np.float64) if has_raw_pol else None

    arr_wdl_pm = np.asarray(wdls_pm, dtype=np.int32)
    v_pred_pm = arr_wdl_pm[:, 0] - arr_wdl_pm[:, 2]
    v_pred = v_pred_pm.astype(np.float64) / 1000.0
    d_pred = arr_wdl_pm[:, 1].astype(np.float64) / 1000.0
    cps = np.asarray(cps_list, dtype=np.float64)

    top1 = np.zeros(n, dtype=np.float64)
    top3 = np.zeros(n, dtype=np.float64)
    top5 = np.zeros(n, dtype=np.float64)
    mrr = np.zeros(n, dtype=np.float64)
    ce = np.zeros(n, dtype=np.float64)
    ora1_mass = np.zeros(n, dtype=np.float64)
    maxp = np.zeros(n, dtype=np.float64)
    ent = np.zeros(n, dtype=np.float64)
    miss5 = np.zeros(n, dtype=np.float64)
    miss10 = np.zeros(n, dtype=np.float64)
    model_top1_moves: list[str] = []

    for i, pl in enumerate(pols):
        mvs = [m for m, _ in pl]
        probs = {m: pr for m, pr in pl}
        ot1 = ora_top1[i]
        model_top1_moves.append(mvs[0] if mvs else "")
        if mvs:
            if mvs[0] == ot1:
                top1[i] = 1.0
            if ot1 in mvs[:3]:
                top3[i] = 1.0
            if ot1 in mvs[:5]:
                top5[i] = 1.0
            if ot1 in mvs:
                mrr[i] = 1.0 / (mvs.index(ot1) + 1)
            if raw_top1_arr is not None and rows[i].get("oracle_raw_policy"):
                raw_top1_arr[i] = 1.0 if mvs[0] == str(rows[i]["oracle_raw_policy"][0][0]) else 0.0
            ora1_mass[i] = probs.get(ot1, 0.0)
            maxp[i] = pl[0][1]
            ps = np.array([max(pr, 1e-6) for _, pr in pl], dtype=np.float64)
            ps /= ps.sum()
            ent[i] = float(-np.sum(ps * np.log(ps)))
        miss5[i] = 0.0 if (ot1 in mvs[:5]) else 1.0
        miss10[i] = 0.0 if (ot1 in mvs[:10]) else 1.0

        h = 0.0
        for omv, opr in ora_mcts_dicts[i].items():
            if opr > 0.0:
                mp = max(probs.get(omv, 0.0), POLICY_CE_FLOOR)
                h -= opr * math.log(mp)
        ce[i] = h

    all_mask = np.ones(n, dtype=bool)
    global_sub = _summarize_subset(
        all_mask,
        v_pred,
        v_pred_pm,
        t_val,
        d_pred,
        cps,
        top1,
        top3,
        top5,
        mrr,
        ce,
        ora1_mass,
        maxp,
        ent,
        miss5,
        miss10,
        raw_top1_arr,
    )
    only_n = int(is_only.sum())
    non_only_n = int((~is_only).sum())
    global_sub["policy"]["only_move_source"] = "oracle_is_only_move" if has_only_label else f"top1_ge_{ONLY_MOVE_THRESH:.2f}"
    global_sub["policy"]["only_move_count"] = only_n
    global_sub["policy"]["only_move_top1_acc"] = (
        _round_or_none(float(top1[is_only].mean())) if only_n > 0 else None
    )
    global_sub["policy"]["only_move_miss_gt3_frac"] = (
        _round_or_none(float((1.0 - top3[is_only]).mean())) if only_n > 0 else None
    )
    global_sub["policy"]["non_only_count"] = non_only_n
    global_sub["policy"]["non_only_top1_acc"] = (
        _round_or_none(float(top1[~is_only].mean())) if non_only_n > 0 else None
    )
    global_sub["policy"]["non_only_top3_acc"] = (
        _round_or_none(float(top3[~is_only].mean())) if non_only_n > 0 else None
    )

    ply_bands: dict[str, Any] = {}
    for bname, lo, hi in PLY_BANDS:
        bm = (plys >= lo) & (plys <= hi)
        ply_bands[bname] = _summarize_subset(
            bm,
            v_pred,
            v_pred_pm,
            t_val,
            d_pred,
            cps,
            top1,
            top3,
            top5,
            mrr,
            ce,
            ora1_mass,
            maxp,
            ent,
            miss5,
            miss10,
            raw_top1_arr,
        )

    abs_t_val = np.abs(t_val)
    max_cheb = np.array([_max_chebyshev_from_center(r["moves"]) for r in rows], dtype=np.int32)
    diag_masks: dict[str, np.ndarray] = {
        "bal_lt020": abs_t_val < 0.20,
        "mild_020_055": (abs_t_val >= 0.20) & (abs_t_val < 0.55),
        "sharp_055_085": (abs_t_val >= 0.55) & (abs_t_val < 0.85),
        "decisive_ge085": abs_t_val >= 0.85,
        "mid13_30_vct": (plys >= 13) & (plys <= 30) & (abs_t_val >= 0.85),
        "mid13_30_bal": (plys >= 13) & (plys <= 30) & (abs_t_val < 0.30),
        "open_5_12": (plys >= 5) & (plys <= 12),
        "cheb_le4": max_cheb <= 4,
        "cheb_ge5": max_cheb >= 5,
        "mid13_30_cheb_ge5": (plys >= 13) & (plys <= 30) & (max_cheb >= 5),
    }
    diagnostic_slices: dict[str, Any] = {}
    for sname, _ in DIAGNOSTIC_SLICE_ORDER:
        diagnostic_slices[sname] = _summarize_subset(
            diag_masks[sname],
            v_pred,
            v_pred_pm,
            t_val,
            d_pred,
            cps,
            top1,
            top3,
            top5,
            mrr,
            ce,
            ora1_mass,
            maxp,
            ent,
            miss5,
            miss10,
            raw_top1_arr,
        )

    raw_logit_stats = (
        run_raw_logit_probe(raw_logit_probe, weight_path, rows) if raw_logit_probe is not None else None
    )
    raw_logits_by_ply: dict[str, dict[str, Any]] | None = None
    if raw_logit_probe is not None:
        raw_logits_by_ply = {}
        for bname, lo, hi in (
            ("0-12", 0, 12),
            ("13-24", 13, 24),
            ("25-36", 25, 36),
            ("37-55", 37, 55),
            ("56+", 56, 999),
        ):
            brows = [r for r in rows if lo <= len(r["moves"]) <= hi]
            if brows:
                raw_logits_by_ply[bname] = run_raw_logit_probe(raw_logit_probe, weight_path, brows)

    oracle_block: dict[str, Any] = {
        "oracle_path": str(oracle_path),
        "oracle_sha256": oracle_sha,
        "engine_path": str(engine_path),
        "engine_sha256": sha256_file(engine_path),
        "num_positions": n,
        "nnue_active_eval": nnue_active_eval,
        "nnue_active_policy": nnue_active_pol,
        "nnue_active_frac": round(nnue_active_frac, 6),
        "value": global_sub["value"],
        "policy": global_sub["policy"],
        "ply_bands": ply_bands,
        "diagnostic_slices": diagnostic_slices,
        "raw_logits": raw_logit_stats,
        "raw_logits_by_ply": raw_logits_by_ply,
    }
    if return_top1_moves:
        return oracle_block, model_top1_moves
    return oracle_block


def compute_calibration_vs_reference(
    cand_profile: dict[str, Any],
    ref_profile: dict[str, Any],
    *,
    cand_top1_moves: list[str] | None = None,
    ref_top1_moves: list[str] | None = None,
) -> dict[str, Any]:
    """Compute scale/gauge drift diagnostics and recommended Momoku calibration parameters."""
    cv = cand_profile["oracle"]["value"]
    rv = ref_profile["oracle"]["value"]
    cp_c = cv.get("cp_median_abs")
    cp_r = rv.get("cp_median_abs")
    cp_ratio = (cp_c / cp_r) if (cp_c and cp_r and cp_r > 0) else None
    rec_val_scale = (
        int(max(25, min(400, round(100.0 * cp_r / cp_c)))) if (cp_c and cp_r and cp_c > 0) else None
    )
    cp90_c = cv.get("cp_p90_abs")
    cp90_r = rv.get("cp_p90_abs")
    cp_p90_ratio = (cp90_c / cp90_r) if (cp90_c and cp90_r and cp90_r > 0) else None

    c_raw = cand_profile["oracle"].get("raw_logits") or {}
    r_raw = ref_profile["oracle"].get("raw_logits") or {}
    logit_shift = None
    rec_lmr_bias = None
    gap15_ratio = None
    rec_policy_affine = None
    if "gap1_5" in c_raw and "gap1_5" in r_raw:
        gc, gr = float(c_raw["gap1_5"]), float(r_raw["gap1_5"])
        if gc > 0.0 and gr > 0.0:
            gap15_ratio = round(gc / gr, 4)
    if "near_mean" in c_raw and "near_mean" in r_raw:
        cnm, rnm = float(c_raw["near_mean"]), float(r_raw["near_mean"])
        logit_shift = round(cnm - rnm, 4)
        rec_lmr_bias = int(
            max(0, min(600, round(OFFICIAL_POLICY_LMR_BIAS_DEFAULT + OFFICIAL_POLICY_LMR_SCALE_PER_LOGIT * logit_shift)))
        )
        aff_scale = (float(r_raw["gap1_5"]) / float(c_raw["gap1_5"])) if gap15_ratio is not None else 1.0
        aff_bias = rnm - aff_scale * cnm
        rec_policy_affine = {
            "scale": round(aff_scale, 6),
            "bias_shift": round(aff_bias, 6),
        }

    c_raw_ply = cand_profile["oracle"].get("raw_logits_by_ply") or {}
    r_raw_ply = ref_profile["oracle"].get("raw_logits_by_ply") or {}
    shift_by_ply: dict[str, float] = {}
    for bname, c_b in c_raw_ply.items():
        r_b = r_raw_ply.get(bname)
        if isinstance(c_b, dict) and isinstance(r_b, dict) and "near_mean" in c_b and "near_mean" in r_b:
            shift_by_ply[bname] = round(float(c_b["near_mean"]) - float(r_b["near_mean"]), 4)
    ply_slope_drift: float | None = None
    if "0-12" in shift_by_ply and "56+" in shift_by_ply:
        ply_slope_drift = round(shift_by_ply["56+"] - shift_by_ply["0-12"], 4)

    agree = None
    if cand_top1_moves is not None and ref_top1_moves is not None and len(cand_top1_moves) == len(ref_top1_moves):
        if len(cand_top1_moves) > 0:
            agree = round(
                sum(1 for a, b in zip(cand_top1_moves, ref_top1_moves) if a == b) / len(cand_top1_moves), 6
            )

    warnings: list[str] = []
    if cp_ratio is not None and abs(cp_ratio - 1.0) > 0.15:
        warnings.append(
            f"cp_scale_drift: cand/ref median |cp| ratio={cp_ratio:.2f}x "
            f"(recommend NNUEValueScale={rec_val_scale} for Momoku clock tests)"
        )
    if cp_p90_ratio is not None and abs(cp_p90_ratio - 1.0) > 0.25:
        warnings.append(
            f"cp_tail_drift: cand/ref p90 |cp| ratio={cp_p90_ratio:.2f}x "
            f"(risk of Momoku pruning/aspiration distortion under default heuristics)"
        )
    if logit_shift is not None and abs(logit_shift) > 0.50:
        warnings.append(
            f"raw_logit_gauge_drift: near_mean shift={logit_shift:+.3f} "
            f"(recommend PolicyLmrBias={rec_lmr_bias} or `model_checkup.py calibrate`)"
        )
    if gap15_ratio is not None and abs(gap15_ratio - 1.0) > 0.15:
        warnings.append(
            f"raw_logit_scale_drift: cand/ref gap1_5 ratio={gap15_ratio:.2f}x "
            f"(distorts Policy-LMR slope and policy-vs-history ordering ratio)"
        )
    if shift_by_ply:
        vals = list(shift_by_ply.values())
        ply_shift_spread = max(vals) - min(vals)
        max_centered_abs = (
            max(abs(v - logit_shift) for v in vals) if logit_shift is not None else 0.0
        )
        if ply_shift_spread > 0.75 or max_centered_abs > 0.50:
            warnings.append(
                f"raw_logit_ply_gauge_drift: near_mean shift by ply={shift_by_ply} "
                f"(spread={ply_shift_spread:.3f}, slope_drift={ply_slope_drift:+.3f}; "
                f"global bias shift cannot fix per-ply drift, pin per-position policy_lse during training)"
                if ply_slope_drift is not None
                else f"raw_logit_ply_gauge_drift: near_mean shift by ply={shift_by_ply} (spread={ply_shift_spread:.3f})"
            )

    return {
        "ref_label": ref_profile.get("label", ref_profile["weight"]["name"]),
        "ref_sha256": ref_profile["weight"]["sha256"],
        "cp_scale_ratio": round(cp_ratio, 4) if cp_ratio is not None else None,
        "cp_p90_ratio": round(cp_p90_ratio, 4) if cp_p90_ratio is not None else None,
        "recommended_nnue_value_scale": rec_val_scale,
        "raw_logit_near_mean_shift": logit_shift,
        "raw_logit_near_mean_shift_by_ply": shift_by_ply or None,
        "raw_logit_ply_slope_drift": ply_slope_drift,
        "raw_logit_gap1_5_ratio": gap15_ratio,
        "recommended_policy_lmr_bias": rec_lmr_bias,
        "recommended_policy_affine": rec_policy_affine,
        "policy_top1_agree_with_ref": agree,
        "delta_spearman_v": _round_or_none(
            (cv.get("spearman_v") or 0.0) - (rv.get("spearman_v") or 0.0)
        ),
        "delta_policy_top1": _round_or_none(
            (cand_profile["oracle"]["policy"].get("top1_acc") or 0.0)
            - (ref_profile["oracle"]["policy"].get("top1_acc") or 0.0)
        ),
        "delta_policy_top3": _round_or_none(
            (cand_profile["oracle"]["policy"].get("top3_acc") or 0.0)
            - (ref_profile["oracle"]["policy"].get("top3_acc") or 0.0)
        ),
        "warnings": warnings,
    }


def _resolve_safe_workers(requested: int | None) -> int:
    """Enforce physical-core concurrency cap (<= min(32, cpu_count//2))."""
    logical = os.cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        try:
            avail = len(os.sched_getaffinity(0))
        except OSError:
            avail = logical
    else:
        avail = logical
    cap = max(1, min(32, max(1, logical // 2), avail))
    if requested is None:
        return cap
    if not (1 <= requested <= cap):
        raise ValueError(
            f"Requested --workers {requested} exceeds host physical-core safety cap {cap} "
            f"(logical={logical}, affinity={avail}, hard_max=32)"
        )
    return requested


def build_whitebox_match_command(
    *,
    momoku_repo: Path,
    engine_path: Path,
    base_weight: Path,
    cand_weight: Path,
    openings_path: Path,
    output_dir: Path,
    mode: str = DEFAULT_ARENA_MODE,
    nodes: int = DEFAULT_ARENA_NODES,
    tc: str = DEFAULT_ARENA_TC,
    whitebox: bool = True,
    pairs: int = DEFAULT_ARENA_PAIRS,
    workers: int = 8,
    seed: int = DEFAULT_ARENA_SEED,
    extra_base_opts: list[str] | None = None,
    extra_cand_opts: list[str] | None = None,
) -> list[str]:
    """Construct the exact Track 2 AB match command (nodes or clock; white-box or default)."""
    if mode not in VALID_ARENA_MODES:
        raise ValueError(f"Unsupported --arena-mode {mode!r} (expected one of {VALID_ARENA_MODES})")
    if pairs <= 0:
        raise ValueError(f"--pairs must be > 0, got {pairs}")
    repo_r = Path(momoku_repo).resolve()
    eng_r = Path(engine_path).resolve()
    base_r = Path(base_weight).resolve()
    cand_r = Path(cand_weight).resolve()
    open_r = Path(openings_path).resolve()
    out_r = Path(output_dir).resolve()
    harness = repo_r / "scripts" / "momoku_tune.py"
    cmd = [
        sys.executable,
        "-u",
        str(harness),
        "match",
        "--preset",
        "stc",
        "--mode",
        mode,
    ]
    if mode == "nodes":
        if nodes <= 0:
            raise ValueError(f"--nodes must be > 0, got {nodes}")
        cmd.extend(["--nodes", str(int(nodes))])
    else:
        cmd.extend(["--tc", _validate_tc(tc)])
    cmd.extend(
        [
            "--base",
            str(eng_r),
            "--cand",
            str(eng_r),
            "--nnue",
            str(base_r),
            "--cand-opt",
            f"NNUEFile={cand_r}",
        ]
    )
    if whitebox:
        for opt_k, opt_v in WHITEBOX_UCI_OPTIONS:
            cmd.extend(["--base-opt", f"{opt_k}={opt_v}", "--cand-opt", f"{opt_k}={opt_v}"])
    for kv in extra_base_opts or []:
        cmd.extend(["--base-opt", kv])
    for kv in extra_cand_opts or []:
        cmd.extend(["--cand-opt", kv])
    cmd.extend(
        [
            "--openings",
            str(open_r),
            "--seed",
            str(int(seed)),
            "--min-pairs",
            str(int(pairs)),
            "--max-pairs",
            str(int(pairs)),
            "--workers",
            str(int(workers)),
            "--output",
            str(out_r),
        ]
    )
    return cmd


def _parse_int_option(val: Any) -> int | None:
    """Normalize harness UCI int option (int or base-10 int string, rejecting bool/invalid)."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if s and (s.isdigit() or (s[0] in "+-" and s[1:].isdigit())):
            return int(s)
    return None


def parse_arena_directory(match_dir: Path, *, require_whitebox_options: bool = True) -> dict[str, Any]:
    """Verify audit & games.jsonl SHA-256 integrity, options, and extract Track 2 summary."""
    match_dir = Path(match_dir).resolve()
    report = json.loads((match_dir / "report.json").read_text(encoding="utf-8"))
    audit = json.loads((match_dir / "audit.json").read_text(encoding="utf-8"))
    if audit.get("status") != "PASS":
        raise RuntimeError(f"Arena audit FAILED in {match_dir}: {audit.get('status')}")
    games_jsonl = match_dir / "games.jsonl"
    if not games_jsonl.is_file():
        raise RuntimeError(f"Arena games.jsonl missing in {match_dir}")
    actual_games_sha = sha256_file(games_jsonl)
    if audit.get("games_sha256") != report.get("games_sha256") or actual_games_sha != report.get("games_sha256"):
        raise RuntimeError(
            f"Arena games_sha256 mismatch in {match_dir}: "
            f"actual={actual_games_sha}, report={report.get('games_sha256')}, audit={audit.get('games_sha256')}"
        )
    if report.get("run_errors"):
        raise RuntimeError(f"Arena match recorded run_errors in {match_dir}: {report['run_errors']}")

    base_opts = report.get("base_options") or {}
    cand_opts = report.get("cand_options") or {}
    observed_wb: dict[str, dict[str, Any]] = {"base": {}, "cand": {}}
    all_wb_match = True
    for k, expected_v in WHITEBOX_UCI_OPTIONS:
        bv_raw = base_opts.get(k)
        cv_raw = cand_opts.get(k)
        bv = _parse_int_option(bv_raw)
        cv = _parse_int_option(cv_raw)
        observed_wb["base"][k] = bv if bv is not None else bv_raw
        observed_wb["cand"][k] = cv if cv is not None else cv_raw
        if bv != expected_v or cv != expected_v:
            all_wb_match = False
            if require_whitebox_options:
                raise RuntimeError(
                    f"Arena white-box option mismatch for {k} in {match_dir}: "
                    f"expected={expected_v}, base={bv_raw!r}, cand={cv_raw!r}"
                )

    cand_depths: list[int] = []
    base_depths: list[int] = []
    end_reasons: dict[str, int] = {}
    parsed_pairs = 0
    with games_jsonl.open("r", encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if not ln:
                continue
            pair = json.loads(ln)
            parsed_pairs += 1
            for key, cand_is_black in (("game_cand_black", True), ("game_cand_white", False)):
                g = pair.get(key)
                if not isinstance(g, dict):
                    continue
                end_tag = str(g.get("end", "unknown"))
                end_reasons[end_tag] = end_reasons.get(end_tag, 0) + 1
                open_plies = int(g.get("opening_plies", 0))
                for idx, rec in enumerate(g.get("search", [])):
                    d = rec.get("depth")
                    if not d or d <= 0:
                        continue
                    is_black_move = ((open_plies + idx) % 2 == 0)
                    if is_black_move == cand_is_black:
                        cand_depths.append(int(d))
                    else:
                        base_depths.append(int(d))

    sprt = report.get("sprt") or {}
    if "wins" not in sprt or "draws" not in sprt or "losses" not in sprt or "pairs" not in sprt:
        raise RuntimeError(f"Arena report.json missing required sprt W/D/L/pairs fields in {match_dir}")
    pairs = int(sprt["pairs"])
    wins = int(sprt["wins"])
    draws = int(sprt["draws"])
    losses = int(sprt["losses"])
    total_games = int(sprt.get("games", wins + draws + losses))
    pentanomial = sprt.get("pentanomial")
    if wins + draws + losses != total_games or total_games != 2 * pairs:
        raise RuntimeError(
            f"Arena W/D/L count inconsistency in {match_dir}: "
            f"W/D/L={wins}/{draws}/{losses}, games={total_games}, pairs={pairs}"
        )
    if parsed_pairs != pairs:
        raise RuntimeError(
            f"Arena games.jsonl pair count ({parsed_pairs}) != report.sprt.pairs ({pairs}) in {match_dir}"
        )
    if isinstance(pentanomial, list) and sum(int(x) for x in pentanomial) != pairs:
        raise RuntimeError(
            f"Arena pentanomial sum ({sum(int(x) for x in pentanomial)}) != pairs ({pairs}) in {match_dir}"
        )

    elo_val = sprt.get("elo")
    elo_err = sprt.get("elo_err95", sprt.get("elo_ci95"))
    if elo_err is None and "elo_ci" in sprt and isinstance(sprt["elo_ci"], list) and len(sprt["elo_ci"]) == 2:
        elo_err = 0.5 * (float(sprt["elo_ci"][1]) - float(sprt["elo_ci"][0]))
    score = float(sprt["score"]) if "score" in sprt and sprt["score"] is not None else (
        (wins + 0.5 * draws) / total_games if total_games > 0 else None
    )

    return {
        "mode": report.get("mode"),
        "nodes": report.get("nodes"),
        "tc": report.get("tc"),
        "whitebox": all_wb_match,
        "pairs": pairs,
        "games": total_games,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "score": _round_or_none(score) if score is not None else None,
        "elo": _round_or_none(float(elo_val), 2) if elo_val is not None else None,
        "elo_ci95": _round_or_none(float(elo_err), 2) if elo_err is not None else None,
        "pentanomial": pentanomial,
        "avg_cand_depth": _round_or_none(sum(cand_depths) / len(cand_depths), 2) if cand_depths else None,
        "avg_base_depth": _round_or_none(sum(base_depths) / len(base_depths), 2) if base_depths else None,
        "end_reasons": end_reasons,
        "whitebox_options": observed_wb,
        "audit_pass": True,
        "games_sha256": actual_games_sha,
        "openings_sha256": report.get("openings_sha256"),
        "report_html": str(match_dir / "report.html"),
    }


def run_whitebox_arena(
    *,
    momoku_repo: Path,
    engine_path: Path,
    base_weight: Path,
    cand_weight: Path,
    openings_path: Path,
    output_dir: Path,
    mode: str = DEFAULT_ARENA_MODE,
    nodes: int = DEFAULT_ARENA_NODES,
    tc: str = DEFAULT_ARENA_TC,
    whitebox: bool = True,
    pairs: int = DEFAULT_ARENA_PAIRS,
    workers: int | None = None,
    seed: int = DEFAULT_ARENA_SEED,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Track 2: Run order-preserving white-box (or default) AB match in nodes or clock mode."""
    safe_workers = _resolve_safe_workers(workers)
    repo_r = Path(momoku_repo).resolve()
    out_raw = Path(output_dir)
    _refuse_symlink_or_junction(out_raw, "arena directory")
    output_dir = out_raw.parent.resolve() / out_raw.name
    _refuse_symlink_or_junction(output_dir, "arena directory")
    # Build and validate match command before deleting any existing arena directory.
    cmd = build_whitebox_match_command(
        momoku_repo=repo_r,
        engine_path=Path(engine_path).resolve(),
        base_weight=Path(base_weight).resolve(),
        cand_weight=Path(cand_weight).resolve(),
        openings_path=Path(openings_path).resolve(),
        output_dir=output_dir,
        mode=mode,
        nodes=nodes,
        tc=tc,
        whitebox=whitebox,
        pairs=pairs,
        workers=safe_workers,
        seed=seed,
    )
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"Arena output directory already exists: {output_dir} (pass --overwrite)")
        import shutil
        shutil.rmtree(output_dir)
    output_dir.parent.mkdir(parents=True, exist_ok=True)

    proc = subprocess.run(cmd, cwd=str(repo_r), check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Track 2 arena failed with exit code {proc.returncode}")
    return parse_arena_directory(output_dir, require_whitebox_options=whitebox)


def _lookup_dotted(obj: dict[str, Any], dotted: str) -> Any:
    cur: Any = obj
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def evaluate_contract(profile: dict[str, Any], contract_path: Path) -> dict[str, Any]:
    """Evaluate a YAML contract against a model checkup profile (fail-closed on errors)."""
    spec = yaml.safe_load(Path(contract_path).read_text(encoding="utf-8"))
    if not isinstance(spec, dict) or "rules" not in spec:
        raise ValueError(f"Invalid contract YAML: {contract_path}")

    results: list[dict[str, Any]] = []
    errors = 0
    warns = 0
    for rule in spec["rules"]:
        metric = str(rule["metric"])
        severity = str(rule.get("severity", "error")).lower()
        val = _lookup_dotted(profile, metric)
        min_v = rule.get("min")
        max_v = rule.get("max")
        ok = True
        reason = "ok"
        if val is None or (isinstance(val, (int, float)) and not math.isfinite(val)):
            ok = False
            reason = "missing_metric"
        else:
            if min_v is not None and float(val) < float(min_v):
                ok = False
                reason = f"{val} < min {min_v}"
            elif max_v is not None and float(val) > float(max_v):
                ok = False
                reason = f"{val} > max {max_v}"
        if not ok:
            if severity == "error":
                errors += 1
            else:
                warns += 1
        results.append(
            {
                "metric": metric,
                "severity": severity,
                "value": val,
                "min": min_v,
                "max": max_v,
                "pass": ok,
                "reason": reason,
                "description": str(rule.get("description", "")).strip(),
            }
        )
    return {
        "contract_name": spec.get("name", Path(contract_path).stem),
        "contract_path": str(contract_path),
        "pass": errors == 0,
        "errors": errors,
        "warns": warns,
        "total_rules": len(results),
        "results": results,
    }


def _fmt(val: Any, fmt_str: str = ".4f", scale: float = 1.0, suffix: str = "") -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "n/a"
    return f"{float(val) * scale:{fmt_str}}{suffix}"


def print_checkup_summary(profiles: list[dict[str, Any]]) -> None:
    """Print crisp console tables for Track 1 (Value/Policy/Gauge) and Track 2 (White-Box Arena)."""
    print("\n=== TRACK 1: WEIGHT ANATOMY & ORACLE VALUE / POLICY X-RAY ===")
    hdr = (
        f"{'model':<18} | {'Top1%':>6} | {'Top3%':>6} | {'MRR':>6} | {'Only1%':>6} | "
        f"{'CE':>5} | {'EntH':>5} | {'Sp_all':>6} | {'Sp31-45':>7} | {'|cp|m':>5} | "
        f"{'unVQ':>5} | {'polB':>6} | {'recVS':>5}"
    )
    print(hdr)
    print("-" * len(hdr))
    for p in profiles:
        w = p["weight"]
        o = p["oracle"]
        ov = o["value"]
        op = o["policy"]
        b31 = (o.get("ply_bands", {}).get("31-45") or {}).get("value", {})
        cal = p.get("calibration_vs_ref") or {}
        rec_vs = cal.get("recommended_nnue_value_scale")
        print(
            f"{str(p.get('label', w['name']))[:18]:<18} | "
            f"{_fmt(op.get('top1_acc'), '6.2f', 100)} | "
            f"{_fmt(op.get('top3_acc'), '6.2f', 100)} | "
            f"{_fmt(op.get('mrr'), '6.4f')} | "
            f"{_fmt(op.get('only_move_top1_acc'), '6.2f', 100)} | "
            f"{_fmt(op.get('mcts_cross_entropy'), '5.3f')} | "
            f"{_fmt(op.get('mean_entropy'), '5.3f')} | "
            f"{_fmt(ov.get('spearman_v'), '6.4f')} | "
            f"{_fmt(b31.get('spearman_v'), '7.4f')} | "
            f"{_fmt(ov.get('cp_median_abs'), '5.1f')} | "
            f"{w['unused_vq_total']:5d} | "
            f"{w['policy_output_bias']:+6.2f} | "
            f"{str(rec_vs) if rec_vs is not None else '-':>5}"
        )

    has_arena = any(p.get("whitebox_arena") for p in profiles)
    if has_arena:
        print("\n=== TRACK 2: AB ARENA (WHITE-BOX / CLOCK) ===")
        ahdr = (
            f"{'model':<18} | {'budget':>11} | {'games':>5} | {'W/D/L':>13} | "
            f"{'Score%':>6} | {'Elo ± CI95':>15} | {'Depth(c/b)':>11} | {'Pentanomial'}"
        )
        print(ahdr)
        print("-" * (len(ahdr) + 12))
        for p in profiles:
            a = p.get("whitebox_arena")
            if not a:
                continue
            wb_tag = "DEF " if a.get("whitebox") is False else ""
            if a.get("mode") == "clock":
                budget_s = f"{wb_tag}{a.get('tc') or 'clock'}"
            else:
                budget_s = f"{wb_tag}{a.get('nodes', '-')}"
            wdl_s = f"{a['wins']}/{a['draws']}/{a['losses']}"
            elo_s = (
                f"{a['elo']:+6.1f} ± {a['elo_ci95']:4.1f}"
                if a.get("elo") is not None and a.get("elo_ci95") is not None
                else "n/a"
            )
            dep_s = (
                f"{a['avg_cand_depth']:.1f}/{a['avg_base_depth']:.1f}"
                if a.get("avg_cand_depth") is not None and a.get("avg_base_depth") is not None
                else "n/a"
            )
            print(
                f"{str(p.get('label', p['weight']['name']))[:18]:<18} | "
                f"{budget_s:>11} | "
                f"{a.get('games', 0):5d} | "
                f"{wdl_s:>13} | "
                f"{_fmt(a.get('score'), '6.2f', 100)} | "
                f"{elo_s:>15} | "
                f"{dep_s:>11} | "
                f"{a.get('pentanomial')}"
            )


def render_html_report(profiles: list[dict[str, Any]], title: str = "Mix9sVQ NNUE Model Checkup Report") -> str:
    """Render a standalone offline HTML comparison report (zero external CDN deps, XSS-safe)."""
    esc = html_lib.escape
    generated = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")

    def td(text: str, cls: str = "") -> str:
        c = f' class="{cls}"' if cls else ""
        return f"<td{c}>{esc(text)}</td>"

    rows_t1: list[str] = []
    rows_ply: list[str] = []
    rows_diag: list[str] = []
    rows_t2: list[str] = []
    html_diag_slices = (
        ("open_5_12", "Open 5-12"),
        ("mid13_30_bal", "13-30 Bal"),
        ("mid13_30_vct", "13-30 VCT"),
        ("bal_lt020", "Bal |v|<0.20"),
        ("decisive_ge085", "Decisive >=0.85"),
        ("cheb_le4", "cheb<=4"),
        ("cheb_ge5", "cheb>=5"),
        ("mid13_30_cheb_ge5", "13-30 cheb>=5"),
    )
    has_diag = any(bool(p["oracle"].get("diagnostic_slices")) for p in profiles)

    for p in profiles:
        lbl = str(p.get("label", p["weight"]["name"]))
        w = p["weight"]
        o = p["oracle"]
        ov = o["value"]
        op = o["policy"]
        cal = p.get("calibration_vs_ref") or {}
        cc = p.get("contract_check")
        if cc is None:
            status_txt = "N/A"
            status_cls = "muted"
        elif cc.get("pass"):
            status_txt = f"PASS ({cc.get('warns', 0)}W)" if cc.get("warns", 0) else "PASS"
            status_cls = "ok"
        else:
            status_txt = f"FAIL ({cc.get('errors')}E/{cc.get('warns')}W)"
            status_cls = "bad"
        cp_med = ov.get("cp_median_abs")
        cp_cls = "warn" if (cp_med is not None and (cp_med < 90 or cp_med > 140)) else ""
        rec_vs = cal.get("recommended_nnue_value_scale")
        b31 = (o.get("ply_bands", {}).get("31-45") or {}).get("value", {})
        raw_l = o.get("raw_logits") or {}

        rows_t1.append(
            "<tr>"
            + td(lbl, "lbl")
            + td(w["sha256"][:10])
            + td(_fmt(op.get("top1_acc"), ".2f", 100, "%"))
            + td(_fmt(op.get("top3_acc"), ".2f", 100, "%"))
            + td(_fmt(op.get("mrr"), ".4f"))
            + td(_fmt(op.get("only_move_top1_acc"), ".2f", 100, "%"))
            + td(_fmt(op.get("only_move_miss_gt3_frac"), ".2f", 100, "%"))
            + td(_fmt(op.get("mcts_cross_entropy"), ".3f"))
            + td(_fmt(op.get("mean_entropy"), ".3f"))
            + td(_fmt(ov.get("spearman_v"), ".4f"))
            + td(_fmt(b31.get("spearman_v"), ".4f"))
            + td(_fmt(cp_med, ".1f"), cp_cls)
            + td(f"{w['unused_vq_total']:,}")
            + td(f"{w['policy_output_bias']:+.2f}")
            + td(_fmt(raw_l.get("near_mean"), "+.3f") if "near_mean" in raw_l else "n/a")
            + td(str(rec_vs) if rec_vs is not None else "-")
            + td(status_txt, status_cls)
            + "</tr>"
        )

        ply_cells = [td(lbl, "lbl")]
        for bname, _, _ in PLY_BANDS:
            bd = o.get("ply_bands", {}).get(bname) or {}
            bp = bd.get("policy") or {}
            bv = bd.get("value") or {}
            cell = (
                f"T1 {_fmt(bp.get('top1_acc'), '.1f', 100, '%')} / "
                f"T3 {_fmt(bp.get('top3_acc'), '.1f', 100, '%')} / "
                f"Sp {_fmt(bv.get('spearman_v'), '.3f')}"
            )
            ply_cells.append(td(cell))
        rows_ply.append("<tr>" + "".join(ply_cells) + "</tr>")

        if has_diag:
            ds_map = o.get("diagnostic_slices") or {}
            d_cells = [td(lbl, "lbl")]
            for skey, _ in html_diag_slices:
                sd = ds_map.get(skey) or {}
                if sd.get("count", 0) == 0:
                    d_cells.append(td("n/a", "muted"))
                else:
                    sp_p = sd.get("policy") or {}
                    sp_v = sd.get("value") or {}
                    d_cells.append(
                        td(
                            f"T3 {_fmt(sp_p.get('top3_acc'), '.1f', 100, '%')} / "
                            f"Sp {_fmt(sp_v.get('spearman_v'), '.3f')}"
                        )
                    )
            rows_diag.append("<tr>" + "".join(d_cells) + "</tr>")

        a = p.get("whitebox_arena")
        if a:
            wb_lbl = "Default" if a.get("whitebox") is False else "White-Box"
            if a.get("mode") == "clock":
                budget_txt = f"{wb_lbl} {a.get('tc') or 'clock'}"
            else:
                budget_txt = f"{wb_lbl} {a.get('nodes', 0):,}n"
            elo_s = (
                f"{a['elo']:+.1f} ± {a['elo_ci95']:.1f}"
                if a.get("elo") is not None and a.get("elo_ci95") is not None
                else "n/a"
            )
            dep_s = (
                f"{a['avg_cand_depth']:.2f} vs {a['avg_base_depth']:.2f}"
                if a.get("avg_cand_depth") is not None and a.get("avg_base_depth") is not None
                else "n/a"
            )
            rows_t2.append(
                "<tr>"
                + td(lbl, "lbl")
                + td(budget_txt)
                + td(str(a.get("games", 0)))
                + td(f"{a['wins']} / {a['draws']} / {a['losses']}")
                + td(_fmt(a.get("score"), ".2f", 100, "%"))
                + td(elo_s)
                + td(dep_s)
                + td(str(a.get("pentanomial")))
                + td("PASS" if a.get("audit_pass") else "FAIL", "ok" if a.get("audit_pass") else "bad")
                + "</tr>"
            )

    diag_section = ""
    if rows_diag:
        diag_hdrs = "".join(f"<th>{esc(hdr)}</th>" for _, hdr in html_diag_slices)
        diag_section = f"""
  <h2>Track 1C: 3-Gap Diagnostic Slices (Policy Top3 &amp; Value Spearman)</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th>{diag_hdrs}
      </tr>
    </thead>
    <tbody>{''.join(rows_diag)}</tbody>
  </table>
"""

    arena_section = ""
    if rows_t2:
        arena_section = f"""
  <h2>Track 2: AB Arena (White-Box or Default; Fixed-Nodes or Clock)</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>Mode / Budget</th><th>Games</th><th>W / D / L</th>
        <th>Score</th><th>Elo (95% CI)</th><th>Avg Depth (cand vs ref)</th>
        <th>Pentanomial</th><th>Audit</th>
      </tr>
    </thead>
    <tbody>{''.join(rows_t2)}</tbody>
  </table>
"""

    safe_json = json.dumps(profiles, ensure_ascii=False).replace("</", "<\\/")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>{esc(title)}</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
    h1 {{ font-size: 22px; margin-bottom: 4px; color: #f8fafc; }}
    h2 {{ font-size: 16px; margin-top: 28px; color: #93c5fd; border-bottom: 1px solid #334155; padding-bottom: 6px; }}
    .meta {{ font-size: 12px; color: #94a3b8; margin-bottom: 18px; }}
    table {{ border-collapse: collapse; width: 100%; font-size: 13px; margin-top: 10px; background: #1e293b; border-radius: 6px; overflow: hidden; }}
    th, td {{ padding: 8px 10px; border-bottom: 1px solid #334155; text-align: right; white-space: nowrap; }}
    th {{ background: #0b1220; color: #cbd5e1; font-weight: 600; }}
    td.lbl, th:first-child {{ text-align: left; font-weight: 600; color: #f8fafc; }}
    td.ok {{ color: #4ade80; font-weight: 700; }}
    td.muted {{ color: #94a3b8; font-weight: 600; }}
    td.warn {{ color: #facc15; font-weight: 700; }}
    td.bad {{ color: #f87171; font-weight: 700; }}
    tr:hover {{ background: #263449; }}
  </style>
</head>
<body>
  <h1>{esc(title)}</h1>
  <div class="meta">Generated {esc(generated)} · Models: {len(profiles)} · Schema v{SCHEMA_VERSION}</div>

  <h2>Track 1: Weight Anatomy &amp; Frozen Oracle Deep Value / Policy X-Ray</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>SHA256</th><th>Pol Top1</th><th>Pol Top3</th><th>MRR</th>
        <th>Only1%</th><th>OnlyMiss&gt;3</th><th>CE</th><th>EntH</th>
        <th>Sp_all</th><th>Sp 31-45</th><th>|cp| med</th><th>UnusedVQ</th>
        <th>pol_bias</th><th>near_mean</th><th>Rec ValScale</th><th>Contract</th>
      </tr>
    </thead>
    <tbody>{''.join(rows_t1)}</tbody>
  </table>

  <h2>Track 1B: Per-Ply-Band Breakdown (Policy Top1 / Top3 &amp; Value Spearman)</h2>
  <table>
    <thead>
      <tr>
        <th>Model</th><th>0-12 (Opening)</th><th>13-30 (Early-Mid)</th><th>31-45 (Late-Mid)</th><th>46+ (Endgame)</th>
      </tr>
    </thead>
    <tbody>{''.join(rows_ply)}</tbody>
  </table>
{diag_section}{arena_section}
  <script id="checkup-data" type="application/json">{safe_json}</script>
</body>
</html>
"""


def run_single_checkup(
    *,
    label: str,
    weight_path: Path,
    engine_path: Path,
    oracle_path: Path,
    rows: list[dict[str, Any]] | None = None,
    oracle_sha: str | None = None,
    raw_logit_probe: Path | None = None,
    contract_path: Path | None = None,
    ref_profile: dict[str, Any] | None = None,
    ref_top1_moves: list[str] | None = None,
    with_arena: bool = False,
    momoku_repo: Path | None = None,
    arena_base_weight: Path | None = None,
    openings_path: Path | None = None,
    arena_dir: Path | None = None,
    arena_mode: str = DEFAULT_ARENA_MODE,
    arena_nodes: int = DEFAULT_ARENA_NODES,
    arena_tc: str = DEFAULT_ARENA_TC,
    arena_whitebox: bool = True,
    arena_pairs: int = DEFAULT_ARENA_PAIRS,
    arena_workers: int | None = None,
    arena_seed: int = DEFAULT_ARENA_SEED,
    overwrite: bool = False,
) -> tuple[dict[str, Any], list[str]]:
    weight_info = inspect_weight_file(weight_path)
    oracle_info, top1_moves = run_oracle_xray(
        engine_path=engine_path,
        weight_path=weight_path,
        oracle_path=oracle_path,
        rows=rows,
        oracle_sha=oracle_sha,
        raw_logit_probe=raw_logit_probe,
        return_top1_moves=True,
    )
    profile: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "label": label,
        "weight": weight_info,
        "oracle": oracle_info,
        "calibration_vs_ref": None,
        "whitebox_arena": None,
        "contract_check": None,
    }
    if ref_profile is not None:
        profile["calibration_vs_ref"] = compute_calibration_vs_reference(
            profile, ref_profile, cand_top1_moves=top1_moves, ref_top1_moves=ref_top1_moves
        )
    if with_arena:
        if momoku_repo is None or arena_base_weight is None or openings_path is None or arena_dir is None:
            raise ValueError("Track 2 arena requires momoku_repo, arena_base_weight, openings_path, and arena_dir")
        if weight_info["sha256"] != sha256_file(arena_base_weight):
            profile["whitebox_arena"] = run_whitebox_arena(
                momoku_repo=momoku_repo,
                engine_path=engine_path,
                base_weight=arena_base_weight,
                cand_weight=weight_path,
                openings_path=openings_path,
                output_dir=arena_dir,
                mode=arena_mode,
                nodes=arena_nodes,
                tc=arena_tc,
                whitebox=arena_whitebox,
                pairs=arena_pairs,
                workers=arena_workers,
                seed=arena_seed,
                overwrite=overwrite,
            )
    if contract_path is not None:
        profile["contract_check"] = evaluate_contract(profile, contract_path)
    return profile, top1_moves


def _parse_labeled_weight(spec: str) -> tuple[str, Path]:
    """Parse 'label=path' or bare 'path' (Windows drive letters like C:\\... handled safely)."""
    if "=" in spec:
        idx = spec.index("=")
        lbl = spec[:idx].strip()
        p = Path(spec[idx + 1 :].strip())
        if lbl:
            return lbl, p
    p = Path(spec)
    return p.stem, p


def _cmd_checkup(args: argparse.Namespace) -> int:
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_profile = json.loads(Path(args.ref_profile).read_text(encoding="utf-8")) if args.ref_profile else None
    label = args.label or Path(args.weight).stem
    profile, _ = run_single_checkup(
        label=label,
        weight_path=Path(args.weight),
        engine_path=Path(args.engine),
        oracle_path=Path(args.oracle),
        raw_logit_probe=Path(args.raw_logit_probe) if args.raw_logit_probe else None,
        contract_path=Path(args.contract) if args.contract else None,
        ref_profile=ref_profile,
        with_arena=bool(args.with_arena),
        momoku_repo=Path(args.momoku_repo) if args.momoku_repo else None,
        arena_base_weight=Path(args.ref_weight) if args.ref_weight else None,
        openings_path=Path(args.openings) if args.openings else None,
        arena_dir=out_dir / "whitebox_arena",
        arena_mode=args.arena_mode,
        arena_nodes=args.nodes,
        arena_tc=args.arena_tc,
        arena_whitebox=not bool(args.arena_no_whitebox),
        arena_pairs=args.pairs,
        arena_workers=args.workers,
        arena_seed=args.seed,
        overwrite=args.overwrite,
    )
    _atomic_write_text(out_dir / "model_profile.json", json.dumps(profile, indent=2) + "\n")
    _atomic_write_text(
        out_dir / "model_checkup_report.html",
        render_html_report([profile], title=f"NNUE Model Checkup: {label}"),
    )
    print_checkup_summary([profile])
    cc = profile.get("contract_check")
    if cc is not None and not cc["pass"]:
        print(f"[CONTRACT FAIL] {cc['contract_name']}: errors={cc['errors']} warns={cc['warns']}", file=sys.stderr)
        return 1
    return 0


def _validate_unique_compare_slugs(
    ref_spec: tuple[str, Path],
    cand_specs: list[tuple[str, Path]],
) -> list[tuple[str, Path, str]]:
    """Validate that reference and all candidate labels map to case-insensitively distinct slugs."""
    seen: dict[str, str] = {}
    resolved: list[tuple[str, Path, str]] = []
    for role, (lbl, path) in [("ref", ref_spec), *[("candidate", c) for c in cand_specs]]:
        slug = _safe_slug(lbl)
        key = slug.casefold()
        if key in seen:
            raise ValueError(
                f"Duplicate output slug {slug!r} for {role} ({lbl!r} -> {path}) conflicts with {seen[key]!r}. "
                f"Pass explicit unique labels using 'label=path' (e.g., E1=/path/to/model.bin.lz4)."
            )
        seen[key] = f"{role} ({lbl!r} -> {path})"
        resolved.append((lbl, path, slug))
    return resolved


def _cmd_compare(args: argparse.Namespace) -> int:
    ref_label, ref_path = _parse_labeled_weight(args.ref)
    cand_parsed = [_parse_labeled_weight(cs) for cs in args.candidates]
    validated = _validate_unique_compare_slugs((ref_label, ref_path), cand_parsed)
    ref_label, ref_path, ref_slug = validated[0]
    cand_items = validated[1:]

    out_dir = Path(args.output).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, oracle_sha = load_oracle_benchmark(Path(args.oracle))

    print(f"[checkup] Track 1 reference: {ref_label} ({ref_path})", flush=True)
    ref_profile, ref_top1 = run_single_checkup(
        label=ref_label,
        weight_path=ref_path,
        engine_path=Path(args.engine),
        oracle_path=Path(args.oracle),
        rows=rows,
        oracle_sha=oracle_sha,
        raw_logit_probe=Path(args.raw_logit_probe) if args.raw_logit_probe else None,
        contract_path=Path(args.contract) if args.contract else None,
        with_arena=False,
    )
    _atomic_write_text(out_dir / f"{ref_slug}.profile.json", json.dumps(ref_profile, indent=2) + "\n")

    profiles = [ref_profile]
    any_contract_fail = bool(ref_profile.get("contract_check") and not ref_profile["contract_check"]["pass"])

    for c_label, c_path, slug in cand_items:
        print(f"[checkup] Evaluating candidate: {c_label} ({c_path})", flush=True)
        c_profile, _ = run_single_checkup(
            label=c_label,
            weight_path=c_path,
            engine_path=Path(args.engine),
            oracle_path=Path(args.oracle),
            rows=rows,
            oracle_sha=oracle_sha,
            raw_logit_probe=Path(args.raw_logit_probe) if args.raw_logit_probe else None,
            contract_path=Path(args.contract) if args.contract else None,
            ref_profile=ref_profile,
            ref_top1_moves=ref_top1,
            with_arena=bool(args.with_arena),
            momoku_repo=Path(args.momoku_repo) if args.momoku_repo else None,
            arena_base_weight=ref_path,
            openings_path=Path(args.openings) if args.openings else None,
            arena_dir=out_dir / f"arena_{slug}",
            arena_mode=args.arena_mode,
            arena_nodes=args.nodes,
            arena_tc=args.arena_tc,
            arena_whitebox=not bool(args.arena_no_whitebox),
            arena_pairs=args.pairs,
            arena_workers=args.workers,
            arena_seed=args.seed,
            overwrite=args.overwrite,
        )
        _atomic_write_text(out_dir / f"{slug}.profile.json", json.dumps(c_profile, indent=2) + "\n")
        profiles.append(c_profile)
        if c_profile.get("contract_check") and not c_profile["contract_check"]["pass"]:
            any_contract_fail = True

    _atomic_write_text(out_dir / "comparison.json", json.dumps(profiles, indent=2) + "\n")
    _atomic_write_text(
        out_dir / "model_checkup_report.html",
        render_html_report(profiles, title=args.title),
    )
    print_checkup_summary(profiles)
    print(f"\nSaved comparison JSON: {out_dir / 'comparison.json'}")
    print(f"Saved HTML report    : {out_dir / 'model_checkup_report.html'}")
    if any_contract_fail and args.fail_on_contract:
        return 1
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    profiles = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.profiles]
    if args.contract:
        cpath = Path(args.contract)
        for p in profiles:
            p["contract_check"] = evaluate_contract(p, cpath)
    out = Path(args.out)
    _atomic_write_text(out, render_html_report(profiles, title=args.title))
    print(f"Wrote HTML report ({len(profiles)} model(s)): {out}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    json_path = Path(args.json_out) if args.json_out else None
    if json_path is not None:
        _refuse_symlink_or_junction(json_path, "json output")
        in_norm = os.path.normcase(str(in_path.resolve(strict=False)))
        out_norm = os.path.normcase(str(out_path.resolve(strict=False)))
        json_norm = os.path.normcase(str(json_path.resolve(strict=False)))
        if json_norm == in_norm or json_norm == out_norm:
            raise ValueError(
                f"Refusing --json-out {json_path} because it collides with input/output weight path"
            )
    res = calibrate_policy_affine(
        input_weight=in_path,
        output_weight=out_path,
        scale=args.scale,
        bias_shift=args.bias_shift,
        from_near_mean=args.from_near_mean,
        target_near_mean=args.target_near_mean,
        from_gap15=args.from_gap15,
        target_gap15=args.target_gap15,
        overwrite=bool(args.overwrite),
    )
    if json_path is not None:
        _atomic_write_text(json_path, json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))
    return 0


def _safe_slug(name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_")
    return slug or "model"


def _add_arena_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--with-arena", action="store_true", help="Run Track 2 AB arena")
    p.add_argument("--momoku-repo", help="Path to momoku repository containing scripts/momoku_tune.py")
    p.add_argument("--openings", help="Opening book JSON for Track 2 arena (e.g., bench/openings/stc_tune_256.json)")
    p.add_argument(
        "--arena-mode",
        choices=VALID_ARENA_MODES,
        default=DEFAULT_ARENA_MODE,
        help=f"Track 2 arena search budget mode (default: {DEFAULT_ARENA_MODE})",
    )
    p.add_argument(
        "--nodes",
        type=int,
        default=DEFAULT_ARENA_NODES,
        help=f"Fixed nodes per move when --arena-mode nodes (default: {DEFAULT_ARENA_NODES})",
    )
    p.add_argument(
        "--arena-tc",
        default=DEFAULT_ARENA_TC,
        help=f"Game clock BASE+INC seconds when --arena-mode clock (default: {DEFAULT_ARENA_TC})",
    )
    p.add_argument(
        "--arena-no-whitebox",
        action="store_true",
        help="Run Track 2 arena with Momoku default search heuristics instead of white-box overrides",
    )
    p.add_argument(
        "--pairs",
        type=int,
        default=DEFAULT_ARENA_PAIRS,
        help=f"Opening pairs (2 games/pair) for Track 2 arena (default: {DEFAULT_ARENA_PAIRS})",
    )
    p.add_argument("--workers", type=int, default=None, help="Concurrent workers (capped at min(32, cpu//2))")
    p.add_argument("--seed", type=int, default=DEFAULT_ARENA_SEED, help="Deterministic opening schedule seed")
    p.add_argument("--overwrite", action="store_true", help="Overwrite existing Track 2 arena output directory")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Two-track Mix9sVQ NNUE model checkup & comparison CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    c1 = sub.add_parser("checkup", help="Run Track 1 (+ optional Track 2) checkup on a single model")
    c1.add_argument("--weight", required=True, help="Candidate .bin.lz4 weight path")
    c1.add_argument("--label", help="Human-readable model label (default: weight stem)")
    c1.add_argument("--engine", required=True, help="Momoku NNUE executable path")
    c1.add_argument("--oracle", required=True, help="Frozen Oracle JSONL benchmark path")
    c1.add_argument("--output", required=True, help="Output directory for model_profile.json & HTML report")
    c1.add_argument("--ref-profile", help="Optional reference model_profile.json for calibration drift advice")
    c1.add_argument("--ref-weight", help="Reference .bin.lz4 weight for Track 2 arena baseline")
    c1.add_argument("--raw-logit-probe", help="Optional raw policy logit probe executable")
    c1.add_argument("--contract", help="Optional YAML checkup contract (fail-closed exit 1 on errors)")
    _add_arena_args(c1)
    c1.set_defaults(func=_cmd_checkup)

    c2 = sub.add_parser("compare", help="Compare a reference model against 1+ candidates (Track 1 + optional Track 2)")
    c2.add_argument("--ref", required=True, help="Reference weight ('label=path' or 'path')")
    c2.add_argument("--candidates", nargs="+", required=True, help="Candidate weights ('label=path' or 'path')")
    c2.add_argument("--engine", required=True, help="Momoku NNUE executable path")
    c2.add_argument("--oracle", required=True, help="Frozen Oracle JSONL benchmark path")
    c2.add_argument("--output", required=True, help="Output directory for profiles, arenas, and HTML report")
    c2.add_argument("--raw-logit-probe", help="Optional raw policy logit probe executable")
    c2.add_argument("--contract", help="Optional YAML checkup contract")
    c2.add_argument("--fail-on-contract", action="store_true", help="Exit 1 if any model fails contract errors")
    c2.add_argument("--title", default="Mix9sVQ NNUE Model Checkup Comparison", help="HTML report title")
    _add_arena_args(c2)
    c2.set_defaults(func=_cmd_compare)

    c3 = sub.add_parser("report", help="Render standalone offline HTML report from model_profile.json files")
    c3.add_argument("profiles", nargs="+", help="One or more model_profile.json paths")
    c3.add_argument("--out", required=True, help="Output HTML file path")
    c3.add_argument("--contract", help="Optional YAML checkup contract to evaluate")
    c3.add_argument("--title", default="Mix9sVQ NNUE Model Checkup Report", help="HTML report title")
    c3.set_defaults(func=_cmd_report)

    c4 = sub.add_parser(
        "calibrate",
        help="Apply an exact affine transform (z' = scale*z + bias_shift) to Mix9sVQ policy_output (.bin.lz4)",
    )
    c4.add_argument("--input", required=True, help="Input Mix9sVQ .bin.lz4 weight path")
    c4.add_argument("--output", required=True, help="Output calibrated .bin.lz4 weight path")
    c4.add_argument("--scale", type=float, default=None, help="Explicit multiplicative scale factor (> 0)")
    c4.add_argument("--bias-shift", type=float, default=None, help="Explicit additive bias shift")
    c4.add_argument("--from-near-mean", type=float, default=None, help="Measured source raw_logit near_mean")
    c4.add_argument("--target-near-mean", type=float, default=None, help="Target reference raw_logit near_mean")
    c4.add_argument("--from-gap15", type=float, default=None, help="Measured source raw_logit gap1_5 (> 0)")
    c4.add_argument("--target-gap15", type=float, default=None, help="Target reference raw_logit gap1_5 (> 0)")
    c4.add_argument("--overwrite", action="store_true", help="Overwrite existing output weight file")
    c4.add_argument("--json-out", help="Optional path to save calibration summary JSON")
    c4.set_defaults(func=_cmd_calibrate)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
