#!/usr/bin/env python3
"""Standalone Dataset Builder & Independent Reload-From-Disk Auditor for 15x15 Freestyle Gomoku NNUE.

Default verified recipe (single source of truth; override individual fields for single-variable ablations):
  1. NO global hard D4 deduplication (preserves natural opening/midgame visitation prior).
     Canonical D4 58-byte keys are used ONLY for deterministic teacher lookup and
     zero-leakage held-out book exclusion across all 8 symmetries.
  2. Uniform soft teacher KD (`kd_alpha * teacher(8-sym) + (1 - kd_alpha) * raw`), default `kd_alpha=0.75`.
  3. Dynamic AB value blending (`lam = lam0 * (1 - stage)`) + `WinrateModel(T=200, mate=20000)`
     with configurable `ab_bd_policy` (`strict_empty` default vs `include_fallback_e`) and
     `ab_draw_cap_policy` (`keep` default vs `drop_endgame` vs `drop_all`).
  4. Exact MCTS/AB (50/50) and ply-band (`ply < 55: 89%`, `ply >= 55: 11%`) quotas apportioned
     proportionally across hash buckets by real teacher-hit availability, with per-source accounting
     and `min_source_frac` anti-drop guard.
  5. Immutable per-build workspace (`build_<id>`), atomic `.build.lock`, target-FS stage-then-publish
     with full rollback on error, and mandatory reload-from-disk fail-closed `audit.json`
     (8-symmetry D4 zero-leakage recheck + board/WLD/policy invariants + per-shard SHA-256 digests).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import errno
import gc
import glob
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time
from typing import Any
import uuid

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
_CLEAN_NPZ_DIR = str(REPO_ROOT / "katagomo" / "scripts")
_DATAGEN_DIR = str(REPO_ROOT / "datagen")
for _p in (_CLEAN_NPZ_DIR, _DATAGEN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from clean_npz import (  # noqa: E402
    _build_d4_tables,
    _check_no_dir_overlap,
    d4_canonical_key_and_sym_from_packed,
    quantize_policy_largest_remainder,
    valid_board_mask,
    valid_wld_mask,
    validate_npz_shard_schema,
)
from dataset_profile import (  # noqa: E402
    FINE_PLY_BANDS,
    check_profile_contract,
    extract_manifest_provenance,
    finalize_npz_results,
    format_contract_result,
    format_profile_table,
    load_yaml_strict,
    profile_npz_arrays,
    profile_npz_dataset,
    render_html_report,
    validate_contract_schema,
)
from unify_dataset import (  # noqa: E402
    ON_BOARD_PACKED,
    canonicalize_boards_and_policies,
    d4_canonical_board_key_58,
    load_excluded_book_keys,
)


def quantize_policy_largest_remainder_batch(
    pols_f32: np.ndarray, occ: np.ndarray, target_sum: int = 30000
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact-parity batch version of `clean_npz.quantize_policy_largest_remainder`.

    Guarantees per kept row:
      - `q[occ].sum() == 0`
      - `q.min() >= 0`
      - `int(q.sum()) == target_sum`
    Returns `(qpols_i16[N, 225], keep_mask[N])`.
    """
    if type(target_sum) is not int or target_sum <= 0 or target_sum > 32767:
        raise ValueError(f"target_sum must be an int in [1, 32767], got {target_sum!r}")
    n = int(pols_f32.shape[0])
    if n == 0:
        return np.empty((0, HW), dtype=np.int16), np.zeros(0, dtype=bool)
    if pols_f32.shape != (n, HW) or occ.shape != (n, HW):
        raise ValueError(f"Unexpected shapes pols={pols_f32.shape}, occ={occ.shape}, expected ({n}, {HW})")

    valid = np.isfinite(pols_f32).all(axis=1) & (pols_f32.min(axis=1) >= 0.0)
    clean = np.where(occ, 0.0, pols_f32.astype(np.float64))
    mass = clean.sum(axis=1)
    valid &= np.isfinite(mass) & (mass > 0.0)

    p = np.zeros((n, HW), dtype=np.float32)
    if np.any(valid):
        p[valid] = (clean[valid] / mass[valid, None]).astype(np.float32)

    legal_pos = (~occ) & (p > 0.0)
    valid &= legal_pos.any(axis=1)

    scaled = p.astype(np.float64) * float(target_sum)
    floored = np.floor(scaled).astype(np.int32)
    floored[occ] = 0
    rem = target_sum - floored.sum(axis=1)

    rank = np.arange(HW, dtype=np.int32)[None, :]

    pos_rows = np.nonzero(valid & (rem > 0))[0]
    if len(pos_rows) > 0:
        lp_sub = legal_pos[pos_rows]
        frac = np.where(lp_sub, scaled[pos_rows] - floored[pos_rows], -1.0)
        order = np.argsort(-frac, axis=1, kind="mergesort")
        ordered_legal = np.take_along_axis(lp_sub, order, axis=1)
        take = (rank < rem[pos_rows, None]) & ordered_legal
        rr, cc = np.nonzero(take)
        if len(rr) > 0:
            floored[pos_rows[rr], order[rr, cc]] += 1

    neg_rows = np.nonzero(valid & (rem < 0))[0]
    if len(neg_rows) > 0:
        cand_sub = (~occ[neg_rows]) & (floored[neg_rows] > 0)
        frac = np.where(cand_sub, scaled[neg_rows] - floored[neg_rows], 2.0)
        order = np.argsort(frac, axis=1, kind="mergesort")
        ordered_cand = np.take_along_axis(cand_sub, order, axis=1)
        take = (rank < (-rem[neg_rows])[:, None]) & ordered_cand
        rr, cc = np.nonzero(take)
        if len(rr) > 0:
            floored[neg_rows[rr], order[rr, cc]] -= 1

    ok = (
        valid
        & (floored.sum(axis=1) == target_sum)
        & (floored.min(axis=1) >= 0)
        & (floored.max(axis=1) <= 32767)
        & (~((floored != 0) & occ).any(axis=1))
    )
    qpols = np.where(ok[:, None], floored, 0).astype(np.int16)
    return qpols, ok


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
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


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _find_existing_data_shards(
    root: Path,
    *,
    ignore_paths: Sequence[Path] = (),
) -> list[str]:
    if not root.exists():
        return []
    ignored = {os.path.normcase(os.path.realpath(str(p))) for p in ignore_paths}
    found: list[str] = []
    for cur_root, _dirs, files in os.walk(root):
        for fn in sorted(files):
            low = fn.lower()
            if not (low.endswith(".npz") or low.endswith(".jsonl.gz")):
                continue
            full = Path(cur_root) / fn
            if os.path.normcase(os.path.realpath(str(full))) in ignored:
                continue
            found.append(full.relative_to(root).as_posix())
    return sorted(found)

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE  # 225
PACKED_BYTES = (HW + 7) // 8  # 29
BOARD_KEY_BYTES = 2 * PACKED_BYTES  # 58
POL_SCALE = 60000
DEFAULT_POLICY_SUM = 30000
AUDIT_FILENAME = "audit.json"
MANIFEST_FILENAME = "manifest.json"
PROFILE_FILENAME = "profile.json"
REPORT_HTML_FILENAME = "dataset_report.html"
BUILD_LOCK_FILENAME = ".build.lock"
_FINE_PLY_BAND_MAP: dict[str, tuple[int, int]] = {lbl: (lo, hi) for lbl, lo, hi in FINE_PLY_BANDS}

VALID_TEACHER_MODES = ("paired_teacher", "pure_b24_npz", "evalraw_npz")
VALID_AB_BD_POLICIES = ("strict_empty", "include_fallback_e")
VALID_AB_DRAW_CAP_POLICIES = ("keep", "drop_endgame", "drop_all")
_SHARD_PREFIX_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")

TEA_DTYPE = np.dtype(
    [
        ("board", np.uint8, (2, PACKED_BYTES)),
        ("wld", np.float32, (3,)),
        ("pol_u16", np.uint16, (HW,)),
    ]
)

RAW_MCTS_DTYPE = np.dtype(
    [
        ("board", np.uint8, (2, PACKED_BYTES)),
        ("stm", np.int8),
        ("ply", np.uint8),
        ("src_id", np.uint16),
        ("wld", np.float32, (3,)),
        ("pol_u16", np.uint16, (HW,)),
    ]
)

RAW_AB_DTYPE = np.dtype(
    [
        ("board", np.uint8, (2, PACKED_BYTES)),
        ("stm", np.int8),
        ("ply", np.uint8),
        ("win_mate_cell", np.uint8),  # 255 if none
        ("src_id", np.uint16),
        ("bd_code", np.uint8),  # 0="", 1="E", 2="L", 3="U", 4="P", 5="?"
        ("end_code", np.uint8),  # 0="five", 1="draw_score", 2="draw_cap", 3="full", 4="other"
        ("wld", np.float32, (3,)),
    ]
)

OUT_ROW_DTYPE = np.dtype(
    [
        ("board", np.uint8, (2, PACKED_BYTES)),
        ("stm", np.int8),
        ("ply", np.uint8),
        ("src_kind", np.uint8),  # 0=MCTS, 1=AB
        ("src_id", np.uint16),
        ("wld", np.float32, (3,)),
        ("qpol", np.int16, (HW,)),
    ]
)

_BD_TO_CODE = {"": 0, "E": 1, "L": 2, "U": 3, "P": 4}
_CODE_TO_BD = {0: "exact_empty", 1: "E", 2: "L", 3: "U", 4: "P", 5: "?"}
_END_TO_CODE = {"five": 0, "draw_score": 1, "draw_cap": 2, "full": 3}
_CODE_TO_END = {0: "five", 1: "draw_score", 2: "draw_cap", 3: "full", 4: "other"}

_MIX_K = np.array(
    [
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
        0xA0761D6478BD642F,
        0xE7037ED1A0B428DB,
        0x8EBC6AF09C88C6E3,
        0x589965CC75374CC3,
    ],
    dtype=np.uint64,
)
_HASH_SEED = np.uint64(0x243F6A8885A308D3)
_FINAL_MIX1 = np.uint64(0xFF51AFD7ED558CCD)
_FINAL_MIX2 = np.uint64(0xC4CEB9FE1A85EC53)


class DatasetAuditError(RuntimeError):
    """Raised when a fail-closed dataset build or reload-from-disk audit invariant fails."""


def _strict_bool_value(key: str, val: Any) -> bool:
    """Reject stringified booleans like 'false' which Python bool() would turn into True."""
    if not isinstance(val, bool):
        raise ValueError(
            f"Config key {key!r} must be a YAML boolean (true/false), got {type(val).__name__} ({val!r})."
        )
    return val


def _strict_real_value(
    key: str,
    val: Any,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float:
    """Validate a finite numeric config value (rejecting bool, None, NaN, Inf, and out-of-range)."""
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Config key {key!r} must be a finite number, got {type(val).__name__} ({val!r}).")
    fv = float(val)
    if not math.isfinite(fv):
        raise ValueError(f"Config key {key!r} must be finite, got {val!r}.")
    lo_ok = (fv > lo) if strict_lo else (fv >= lo)
    hi_ok = (fv < hi) if strict_hi else (fv <= hi)
    if not (lo_ok and hi_ok):
        lbr = "(" if strict_lo else "["
        rbr = ")" if strict_hi else "]"
        raise ValueError(f"Config key {key!r} must be in {lbr}{lo}, {hi}{rbr}, got {fv}.")
    return fv


def _validate_ply_band_probs(key: str, mapping: Any) -> dict[str, float]:
    """Validate per-fine-ply-band keep probability overrides (exact FINE_PLY_BANDS keys, values in [0, 1])."""
    if not isinstance(mapping, Mapping):
        raise ValueError(f"Config key {key!r} must be a mapping of ply-band -> keep_prob, got {type(mapping).__name__}.")
    out: dict[str, float] = {}
    for band, prob in mapping.items():
        if not isinstance(band, str) or band not in _FINE_PLY_BAND_MAP:
            raise ValueError(
                f"Config key {key!r} contains unknown ply band {band!r}; "
                f"valid bands: {list(_FINE_PLY_BAND_MAP.keys())}"
            )
        out[band] = _strict_real_value(f"{key}.{band}", prob, lo=0.0, hi=1.0)
    return out


def _build_ply_keep_table(base_prob: float, by_band: Mapping[str, float]) -> np.ndarray:
    """Build a 226-entry float64 keep-probability lookup table indexed by stone count (0..HW)."""
    tbl = np.full(HW + 1, float(base_prob), dtype=np.float64)
    for band, prob in by_band.items():
        lo, hi = _FINE_PLY_BAND_MAP[band]
        tbl[lo : min(hi, HW) + 1] = float(prob)
    return tbl


def _strict_optional_real(
    key: str,
    val: Any,
    *,
    lo: float = 0.0,
    hi: float = 1.0,
    strict_lo: bool = False,
    strict_hi: bool = False,
) -> float | None:
    if val is None:
        return None
    return _strict_real_value(key, val, lo=lo, hi=hi, strict_lo=strict_lo, strict_hi=strict_hi)


def _strict_optional_int(key: str, val: Any, *, lo: int, hi: int) -> int | None:
    if val is None:
        return None
    if type(val) is not int:
        raise ValueError(f"Config key {key!r} must be an integer, got {type(val).__name__} ({val!r}).")
    if not (lo <= val <= hi):
        raise ValueError(f"Config key {key!r} must be in [{lo}, {hi}], got {val}.")
    return val


def _apply_policy_temperature(pol: np.ndarray, temp: float) -> np.ndarray:
    """Apply monotonic power scaling q_i = p_i^(1/T) / sum_j p_j^(1/T) without underflow."""
    if temp == 1.0:
        return pol
    p64 = np.maximum(pol.astype(np.float64, copy=False), 0.0)
    row_max = p64.max(axis=1, keepdims=True)
    has_mass = row_max > 0.0
    scaled = np.where(has_mass, p64 / np.where(has_mass, row_max, 1.0), 0.0)
    powered = np.where(scaled > 0.0, np.power(scaled, 1.0 / float(temp)), 0.0)
    ps = powered.sum(axis=1, keepdims=True)
    out = np.where(ps > 0.0, powered / np.where(ps > 0.0, ps, 1.0), p64)
    return out.astype(np.float32)


@dataclass
class TeacherSourceSpec:
    name: str
    src_dir: str
    mode: str  # paired_teacher | pure_b24_npz | evalraw_npz
    teacher_dir: str = ""
    teacher_manifest: str = ""
    allow_unverified_legacy_teacher: bool = False

    def __post_init__(self) -> None:
        self.allow_unverified_legacy_teacher = _strict_bool_value(
            "allow_unverified_legacy_teacher", self.allow_unverified_legacy_teacher
        )


@dataclass
class RawMctsSourceSpec:
    name: str
    src_dir: str


@dataclass
class RawAbSourceSpec:
    name: str
    src_dir: str
    # Legacy v1 AB shards omit `v` and `bd`; default to v1 unless record specifies `v`.
    default_version: int = 1


@dataclass
class DatasetBuildConfig:
    output_dir: str
    teacher_sources: list[TeacherSourceSpec]
    raw_mcts_sources: list[RawMctsSourceSpec]
    raw_ab_sources: list[RawAbSourceSpec]
    exclude_json_books: list[str] = field(default_factory=list)
    exclude_jsonl_bench: list[str] = field(default_factory=list)
    temp_root: str = ""
    shard_prefix: str = "mix9_ds"
    shard_size: int = 50000
    num_buckets: int = 16
    policy_sum: int = DEFAULT_POLICY_SUM
    seed: int = 42
    total_rows: int = 15_000_000
    mcts_rows: int = 7_500_000
    ab_rows: int = 7_500_000
    ply_lt55_frac: float = 0.89
    ply_ge55_frac: float = 0.11
    max_ply_ge80_frac: float | None = None
    max_ply_ge95_frac: float | None = None
    max_draw_cap_ge80_frac: float | None = None
    kd_alpha: float = 0.75
    mcts_val_kd_alpha: float | None = None
    mcts_pol_kd_alpha: float | None = None
    mcts_pol_early_max_ply: int | None = None
    mcts_pol_kd_alpha_early: float | None = None
    mcts_pol_early_temp: float = 1.0
    mcts_pol_late_temp: float = 1.0
    ab_val_kd_alpha: float | None = None
    ab_wm_kd_alpha: float | None = None
    ab_policy_temp: float = 1.0
    ab_cp_temp: float = 200.0
    ab_mate_thresh: int = 20000
    ab_bd_policy: str = "strict_empty"
    ab_draw_cap_policy: str = "keep"
    ab_min_ply: int = 3
    ab_max_ply: int = HW - 1
    mcts_min_ply: int = 0
    mcts_max_ply: int = HW - 1
    mcts_draw_keep_prob: float = 1.0
    mcts_draw_keep_by_ply_band: dict[str, float] = field(default_factory=dict)
    ab_draw_keep_prob: float = 1.0
    ab_draw_keep_by_ply_band: dict[str, float] = field(default_factory=dict)
    draw_threshold: float = 0.5
    auto_profile: bool = True
    contract_path: str = ""
    min_source_frac: float = 0.001
    max_row_deficit: int = 0
    overwrite: bool = False
    keep_temp: bool = False

    def __post_init__(self) -> None:
        self.overwrite = _strict_bool_value("overwrite", self.overwrite)
        self.keep_temp = _strict_bool_value("keep_temp", self.keep_temp)
        self.auto_profile = _strict_bool_value("auto_profile", self.auto_profile)


def hash_buckets(canon_board: np.ndarray, num_buckets: int) -> np.ndarray:
    """Uniform 64-bit SplitMix64-style bucket hash over 58-byte canonical D4 boards."""
    n = len(canon_board)
    flat = np.ascontiguousarray(canon_board).reshape(n, BOARD_KEY_BYTES)
    padded = np.zeros((n, 64), dtype=np.uint8)
    padded[:, :BOARD_KEY_BYTES] = flat
    words = padded.view(np.uint64)
    h = np.full(n, _HASH_SEED, dtype=np.uint64)
    for i in range(8):
        x = (words[:, i] + _MIX_K[i]) * _FINAL_MIX1
        x ^= x >> np.uint64(33)
        h ^= x
        h = (h * _MIX_K[i]) ^ (h >> np.uint64(29))
    h ^= h >> np.uint64(33)
    h *= _FINAL_MIX1
    h ^= h >> np.uint64(33)
    h *= _FINAL_MIX2
    h ^= h >> np.uint64(33)
    return (h % np.uint64(num_buckets)).astype(np.int32)


def _apportion_quotas_by_availability(target: int, avail: Sequence[int]) -> list[int]:
    """Apportion ``target`` rows proportionally across buckets without exceeding each bucket's capacity."""
    n = len(avail)
    caps = [max(0, int(a)) for a in avail]
    tot_avail = sum(caps)
    if target <= 0 or tot_avail <= 0:
        return [0] * n
    if tot_avail <= target:
        return caps

    # Hamilton / largest-remainder apportionment with exact capacity clamping
    exact = [target * (c / tot_avail) for c in caps]
    alloc = [min(caps[i], int(math.floor(exact[i]))) for i in range(n)]
    rem = target - sum(alloc)
    if rem > 0:
        order = sorted(range(n), key=lambda i: (exact[i] - alloc[i], caps[i] - alloc[i]), reverse=True)
        for i in order:
            if rem <= 0:
                break
            if alloc[i] < caps[i]:
                alloc[i] += 1
                rem -= 1
    # Final fallback sweep in case rounding clamped multiple buckets
    while rem > 0:
        progressed = False
        for i in range(n):
            if rem <= 0:
                break
            if alloc[i] < caps[i]:
                alloc[i] += 1
                rem -= 1
                progressed = True
        if not progressed:
            break
    return alloc


def _canonical_keys_58_from_packed(bn: np.ndarray, inv_perms: np.ndarray) -> np.ndarray:
    """Return contiguous (N, 58) uint8 canonical D4 board keys matching `d4_canonical_board_key_58`."""
    _stones, _h64, syms = d4_canonical_key_and_sym_from_packed(bn)
    unp = np.unpackbits(bn[:, 1:3, :], axis=2, bitorder="big")[:, :, :HW]
    own = unp[:, 0, :]
    opp = unp[:, 1, :]
    own_c = np.empty_like(own)
    opp_c = np.empty_like(opp)
    for s in range(8):
        m = syms == s
        if not np.any(m):
            continue
        inv_p = inv_perms[s]
        own_c[m] = own[m][:, inv_p]
        opp_c[m] = opp[m][:, inv_p]
    cb = np.stack([np.packbits(own_c, axis=1, bitorder="big"), np.packbits(opp_c, axis=1, bitorder="big")], axis=1)
    return np.ascontiguousarray(cb).reshape(len(bn), BOARD_KEY_BYTES)


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def normalize_pol_u16(pol: np.ndarray, occ: np.ndarray) -> np.ndarray:
    p = np.where(occ, 0.0, np.maximum(pol.astype(np.float32, copy=False), 0.0))
    s = p.sum(axis=1, keepdims=True)
    p = np.where(s > 0.0, p / np.maximum(s, 1e-12), 0.0)
    return np.rint(p * float(POL_SCALE)).clip(0, POL_SCALE).astype(np.uint16)


def self_test_d4() -> None:
    perms, inv_perms = _build_d4_tables()
    rng = np.random.default_rng(123)
    for _ in range(32):
        own_i = rng.choice(HW, size=10, replace=False)
        rem = np.setdiff1d(np.arange(HW), own_i)
        opp_i = rng.choice(rem, size=9, replace=False)
        c_test = int(rng.choice(np.setdiff1d(rem, opp_i), size=1)[0])
        planes = np.zeros((1, 3, HW), dtype=np.uint8)
        planes[0, 0, :] = 1
        planes[0, 1, own_i] = 1
        planes[0, 2, opp_i] = 1
        bn = np.packbits(planes, axis=2, bitorder="big")
        pol = np.zeros((1, HW), dtype=np.float32)
        pol[0, c_test] = 1.0
        cb, cp, _stones, syms = canonicalize_boards_and_policies(bn, pol, inv_perms)
        s = int(syms[0])
        c_mapped = int(perms[s][c_test])
        if float(cp[0, c_mapped]) != 1.0:
            raise DatasetAuditError(
                f"D4 self-test failed: s={s} c={c_test} mapped={c_mapped} argmax={int(np.argmax(cp[0]))}"
            )
        k58 = _canonical_keys_58_from_packed(bn, inv_perms)[0].tobytes()
        if k58 != np.ascontiguousarray(cb[0]).reshape(BOARD_KEY_BYTES).tobytes():
            raise DatasetAuditError("D4 self-test 58-byte canonical key mismatch")
        unp = np.unpackbits(cb[0], axis=1, bitorder="big")[:, :HW]
        if int(unp[0, c_mapped]) != 0 or int(unp[1, c_mapped]) != 0:
            raise DatasetAuditError("D4 self-test mapped legal move onto occupied square")


def load_all_excluded_keys(
    exclude_json_books: Sequence[str],
    exclude_jsonl_bench: Sequence[str],
    inv_perms: np.ndarray,
) -> set[bytes]:
    missing = [p for p in list(exclude_json_books) + list(exclude_jsonl_bench) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"Required holdout exclusion file(s) missing: {', '.join(missing)}")

    excl = load_excluded_book_keys(list(exclude_json_books), inv_perms) if exclude_json_books else set()
    for p in exclude_jsonl_bench:
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "moves" in obj:
                    mvs = obj["moves"]
                elif "move_list" in obj:
                    mvs = obj["move_list"]
                else:
                    continue
                if not isinstance(mvs, list):
                    raise ValueError(f"Holdout JSONL {p} has non-list moves field: {mvs!r}")
                pts: list[int] = []
                for mv in mvs:
                    if isinstance(mv, str) and "," in mv:
                        x, y = map(int, mv.split(","))
                        pts.append(y * BOARD_SIZE + x)
                    elif isinstance(mv, (list, tuple)) and len(mv) == 2:
                        pts.append(int(mv[1]) * BOARD_SIZE + int(mv[0]))
                    elif isinstance(mv, int) and not isinstance(mv, bool):
                        pts.append(mv)
                    else:
                        raise ValueError(f"Holdout JSONL {p} contains unparseable move {mv!r} in {mvs!r}")
                b = pts[0::2]
                w = pts[1::2]
                own, opp = (b, w) if (len(pts) % 2 == 0) else (w, b)
                excl.add(d4_canonical_board_key_58(own, opp, inv_perms))
    return excl


def discover_mcts_train_npz_files(src_dir: str) -> list[str]:
    """Discover KataGomo MCTS training `.npz` shards while strictly rejecting `vdata/`."""
    root = Path(src_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"MCTS source directory does not exist: {src_dir}")
    if any(part.lower() == "vdata" for part in root.parts):
        raise DatasetAuditError(
            f"Refusing to ingest validation directory {src_dir!r} as MCTS training data ('vdata' path component)."
        )
    tdata_files: list[str] = []
    for cur_root, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d.lower() != "vdata")
        rel_parts = [p.lower() for p in Path(cur_root).relative_to(root).parts]
        if "tdata" in rel_parts:
            for fn in sorted(files):
                if fn.lower().endswith(".npz"):
                    tdata_files.append(os.path.join(cur_root, fn))
    if tdata_files:
        found = sorted(tdata_files)
    else:
        found = sorted(str(p) for p in root.glob("*.npz") if p.is_file())
    tmp_leftovers = [p for p in found if p.lower().endswith(".tmp.npz")]
    if tmp_leftovers:
        raise DatasetAuditError(
            f"MCTS source {src_dir!r} contains interrupted temporary shard(s): "
            f"{[os.path.basename(p) for p in tmp_leftovers[:4]]}. Clean up incomplete writes before building."
        )
    return found


def compute_ab_dynamic_wld(
    *,
    sc: int,
    dp: int,
    pt: int,
    bd: str,
    ver: int,
    step: int,
    n_sc: int,
    winner: str,
    stm_is_b: bool,
    played_cell: int,
    ab_cp_temp: float,
    ab_mate_thresh: int,
    ab_bd_policy: str,
) -> tuple[float, float, float, int]:
    """Compute exact official-Rapfi dynamic_value_lambda AB WLD + optional winning mate cell."""
    if winner == "D":
        ow, ol, od = 0.0, 0.0, 1.0
    elif (winner == "B" and stm_is_b) or (winner == "W" and not stm_is_b):
        ow, ol, od = 1.0, 0.0, 0.0
    else:
        ow, ol, od = 0.0, 1.0, 0.0

    denom = max(n_sc - 1, 1)
    stage = step / denom

    if sc >= ab_mate_thresh:
        ew, el = 1.0, 0.0
    elif sc <= -ab_mate_thresh:
        ew, el = 0.0, 1.0
    else:
        ew = _sigmoid(sc / ab_cp_temp)
        el = 1.0 - ew

    bd_ok = (bd == "") if ab_bd_policy == "strict_empty" else (bd in ("", "E"))
    if ver >= 2 and bd_ok and dp > 0 and pt == 0:
        lam = 0.75 * (1.0 - stage)
        wmc = played_cell if sc >= ab_mate_thresh else -1
    elif ver < 2 and dp > 0 and pt == 0:
        lam = 0.50 * (1.0 - stage)
        wmc = played_cell if sc >= ab_mate_thresh else -1
    else:
        lam = 0.0
        wmc = -1

    rw = (1.0 - lam) * ow + lam * ew
    rl = (1.0 - lam) * ol + lam * el
    rd = (1.0 - lam) * od
    return rw, rl, rd, wmc


def _validate_shard_prefix(prefix: str) -> None:
    if not isinstance(prefix, str) or not _SHARD_PREFIX_RE.fullmatch(prefix) or prefix in (".", ".."):
        raise ValueError(
            f"shard_prefix must be a single safe filename stem (no slashes/traversal), got {prefix!r}"
        )


def _list_files_literal(dir_path: str, suffix: str) -> list[str]:
    """List top-level files matching suffix without interpreting glob wildcards in dir_path."""
    root = Path(dir_path)
    if not root.is_dir():
        return []
    low_suf = suffix.lower()
    return sorted(str(p) for p in root.iterdir() if p.is_file() and p.name.lower().endswith(low_suf))


def _pair_teacher_files(ts: TeacherSourceSpec) -> list[tuple[str, str, dict[str, Any] | None]]:
    """Pair (src_npz, teacher_npz, manifest_meta) strictly via verified manifest or matching filename."""
    src_files = _list_files_literal(ts.src_dir, ".npz")
    tmp_src = [p for p in src_files if p.lower().endswith(".tmp.npz")]
    if tmp_src:
        raise DatasetAuditError(
            f"Teacher source {ts.name!r}: found interrupted temporary shard(s) in {ts.src_dir}: "
            f"{[os.path.basename(p) for p in tmp_src[:4]]}. Remove incomplete writes before building."
        )
    if not src_files:
        raise DatasetAuditError(f"Teacher source {ts.name!r} has 0 .npz files in {ts.src_dir}")
    if ts.mode != "paired_teacher":
        return [(sf, "", None) for sf in src_files]

    tea_files = _list_files_literal(ts.teacher_dir, ".npz")
    tmp_tea = [p for p in tea_files if p.lower().endswith(".tmp.npz")]
    if tmp_tea:
        raise DatasetAuditError(
            f"Teacher source {ts.name!r}: found interrupted temporary shard(s) in {ts.teacher_dir}: "
            f"{[os.path.basename(p) for p in tmp_tea[:4]]}. Remove incomplete writes before building."
        )
    if len(src_files) != len(tea_files):
        raise DatasetAuditError(
            f"Teacher source {ts.name!r}: src shards ({len(src_files)}) != teacher shards ({len(tea_files)})"
        )

    # Support explicit teacher_manifest or default <teacher_dir>/manifest.json (standard blend_teacher_npz schema)
    tea_manifest = Path(ts.teacher_manifest) if ts.teacher_manifest else (Path(ts.teacher_dir) / "manifest.json")
    manifest_map: dict[str, dict[str, Any]] = {}
    has_manifest = tea_manifest.is_file() or bool(ts.teacher_manifest)
    if has_manifest:
        if not tea_manifest.is_file():
            raise FileNotFoundError(f"Teacher source {ts.name!r} manifest not found: {tea_manifest}")
        try:
            mdata = json.loads(tea_manifest.read_text(encoding="utf-8"))
        except Exception as exc:
            raise DatasetAuditError(f"Unreadable teacher manifest {tea_manifest}: {exc}") from exc
        manifest_provenance = str(mdata.get("provenance") or "") if isinstance(mdata, dict) else ""
        shards_entry = mdata.get("shards") if isinstance(mdata, dict) else None
        if not isinstance(shards_entry, list) or not shards_entry:
            raise DatasetAuditError(
                f"Teacher manifest {tea_manifest} is missing a non-empty 'shards' list (refusing filename fallback)."
            )
        for item in shards_entry:
            if not isinstance(item, dict):
                raise DatasetAuditError(f"Malformed shard entry in teacher manifest {tea_manifest}: {item!r}")
            in_name = item.get("input_file") or item.get("src_file")
            ca_name = item.get("cache_file") or item.get("teacher_file")
            in_sha = item.get("input_sha256") or item.get("src_sha256") or ""
            ca_sha = item.get("cache_sha256") or item.get("teacher_sha256") or ""
            if not in_name or not ca_name:
                raise DatasetAuditError(
                    f"Teacher manifest {tea_manifest} entry missing input_file/cache_file: {item!r}"
                )
            rows_val = item["rows"] if "rows" in item else item.get("num_rows")
            manifest_map[os.path.basename(str(in_name))] = {
                "cache_file": os.path.basename(str(ca_name)),
                "input_sha256": str(in_sha),
                "cache_sha256": str(ca_sha),
                "rows": rows_val,
                "provenance": manifest_provenance,
            }

    tea_by_base = {os.path.basename(tf): tf for tf in tea_files}
    tea_by_stem = {Path(tf).stem: tf for tf in tea_files}
    pairs: list[tuple[str, str, dict[str, Any] | None]] = []
    for sf in src_files:
        sbase = os.path.basename(sf)
        sstem = Path(sf).stem
        if has_manifest:
            if sbase not in manifest_map:
                raise DatasetAuditError(
                    f"Teacher source {ts.name!r}: src shard {sbase!r} missing from manifest {tea_manifest} "
                    "(refusing silent filename fallback)."
                )
            meta = manifest_map[sbase]
            cand = os.path.join(ts.teacher_dir, meta["cache_file"])
            if not os.path.isfile(cand):
                raise DatasetAuditError(f"Teacher manifest {tea_manifest} references missing file {cand}")
            if not meta["input_sha256"] or not meta["cache_sha256"]:
                raise DatasetAuditError(
                    f"Teacher manifest {tea_manifest} entry for {sbase!r} missing input_sha256 or cache_sha256."
                )
            if sha256_file(sf) != meta["input_sha256"]:
                raise DatasetAuditError(
                    f"Teacher source {ts.name!r}: src shard {sbase!r} SHA-256 differs from teacher manifest!"
                )
            if sha256_file(cand) != meta["cache_sha256"]:
                raise DatasetAuditError(
                    f"Teacher source {ts.name!r}: teacher shard {meta['cache_file']!r} SHA-256 differs from teacher manifest!"
                )
            pairs.append((sf, cand, meta))
            continue

        if sbase in tea_by_base:
            tf = tea_by_base[sbase]
        elif f"{sstem}_teacher" in tea_by_stem:
            tf = tea_by_stem[f"{sstem}_teacher"]
        elif f"teacher_{sstem}" in tea_by_stem:
            tf = tea_by_stem[f"teacher_{sstem}"]
        else:
            raise DatasetAuditError(
                f"Teacher source {ts.name!r}: cannot unambiguously match src shard {sbase!r} to a teacher file "
                f"in {ts.teacher_dir} (filenames must match or provide a teacher manifest.json)."
            )
        pairs.append((sf, tf, None))
    return pairs


def validate_build_config(cfg: DatasetBuildConfig) -> None:
    if not cfg.output_dir:
        raise ValueError("output_dir must be non-empty")
    _validate_shard_prefix(cfg.shard_prefix)
    if cfg.shard_size <= 0:
        raise ValueError(f"shard_size must be > 0, got {cfg.shard_size}")
    if cfg.num_buckets <= 0:
        raise ValueError(f"num_buckets must be > 0, got {cfg.num_buckets}")
    if not (1 <= cfg.policy_sum <= 32767):
        raise ValueError(f"policy_sum must be in [1, 32767], got {cfg.policy_sum}")
    if cfg.total_rows <= 0 or cfg.mcts_rows < 0 or cfg.ab_rows < 0:
        raise ValueError("Row counts must be non-negative and total_rows > 0")
    if cfg.mcts_rows + cfg.ab_rows != cfg.total_rows:
        raise ValueError(
            f"mcts_rows ({cfg.mcts_rows}) + ab_rows ({cfg.ab_rows}) != total_rows ({cfg.total_rows})"
        )
    if not math.isclose(cfg.ply_lt55_frac + cfg.ply_ge55_frac, 1.0, rel_tol=0.0, abs_tol=1e-6):
        raise ValueError("ply_lt55_frac + ply_ge55_frac must sum to 1.0")
    cfg.kd_alpha = _strict_real_value("kd_alpha", cfg.kd_alpha, lo=0.0, hi=1.0)
    cfg.mcts_val_kd_alpha = _strict_optional_real("mcts_val_kd_alpha", cfg.mcts_val_kd_alpha, lo=0.0, hi=1.0)
    cfg.mcts_pol_kd_alpha = _strict_optional_real("mcts_pol_kd_alpha", cfg.mcts_pol_kd_alpha, lo=0.0, hi=1.0)
    cfg.mcts_pol_early_max_ply = _strict_optional_int(
        "mcts_pol_early_max_ply", cfg.mcts_pol_early_max_ply, lo=0, hi=HW - 1
    )
    cfg.mcts_pol_kd_alpha_early = _strict_optional_real(
        "mcts_pol_kd_alpha_early", cfg.mcts_pol_kd_alpha_early, lo=0.0, hi=1.0
    )
    cfg.mcts_pol_early_temp = _strict_real_value(
        "mcts_pol_early_temp", cfg.mcts_pol_early_temp, lo=0.0, hi=float("inf"), strict_lo=True, strict_hi=True
    )
    cfg.mcts_pol_late_temp = _strict_real_value(
        "mcts_pol_late_temp", cfg.mcts_pol_late_temp, lo=0.0, hi=float("inf"), strict_lo=True, strict_hi=True
    )
    if cfg.mcts_pol_early_max_ply is None:
        if cfg.mcts_pol_kd_alpha_early is not None:
            raise ValueError(
                "mcts_pol_kd_alpha_early requires mcts_pol_early_max_ply to be set (refusing silent no-op)."
            )
        if cfg.mcts_pol_early_temp != 1.0:
            raise ValueError(
                "mcts_pol_early_temp != 1.0 requires mcts_pol_early_max_ply to be set (refusing silent no-op)."
            )
    cfg.ab_val_kd_alpha = _strict_optional_real("ab_val_kd_alpha", cfg.ab_val_kd_alpha, lo=0.0, hi=1.0)
    cfg.ab_wm_kd_alpha = _strict_optional_real("ab_wm_kd_alpha", cfg.ab_wm_kd_alpha, lo=0.0, hi=1.0)
    cfg.ab_policy_temp = _strict_real_value(
        "ab_policy_temp", cfg.ab_policy_temp, lo=0.0, hi=float("inf"), strict_lo=True, strict_hi=True
    )
    if cfg.ab_cp_temp <= 0.0:
        raise ValueError(f"ab_cp_temp must be > 0, got {cfg.ab_cp_temp}")
    if cfg.ab_mate_thresh <= 0:
        raise ValueError(f"ab_mate_thresh must be > 0, got {cfg.ab_mate_thresh}")
    if cfg.ab_bd_policy not in VALID_AB_BD_POLICIES:
        raise ValueError(f"ab_bd_policy must be one of {VALID_AB_BD_POLICIES}, got {cfg.ab_bd_policy!r}")
    if cfg.ab_draw_cap_policy not in VALID_AB_DRAW_CAP_POLICIES:
        raise ValueError(
            f"ab_draw_cap_policy must be one of {VALID_AB_DRAW_CAP_POLICIES}, got {cfg.ab_draw_cap_policy!r}"
        )
    if type(cfg.ab_min_ply) is not int or type(cfg.ab_max_ply) is not int:
        raise ValueError(
            f"ab_min_ply and ab_max_ply must be integers, got ({cfg.ab_min_ply!r}, {cfg.ab_max_ply!r})"
        )
    if not (0 <= cfg.ab_min_ply <= cfg.ab_max_ply < HW):
        raise ValueError(
            f"ab_min_ply/ab_max_ply must satisfy 0 <= ab_min_ply <= ab_max_ply < {HW}, "
            f"got ({cfg.ab_min_ply}, {cfg.ab_max_ply})"
        )
    if type(cfg.mcts_min_ply) is not int or type(cfg.mcts_max_ply) is not int:
        raise ValueError(
            f"mcts_min_ply and mcts_max_ply must be integers, got ({cfg.mcts_min_ply!r}, {cfg.mcts_max_ply!r})"
        )
    if not (0 <= cfg.mcts_min_ply <= cfg.mcts_max_ply < HW):
        raise ValueError(
            f"mcts_min_ply/mcts_max_ply must satisfy 0 <= mcts_min_ply <= mcts_max_ply < {HW}, "
            f"got ({cfg.mcts_min_ply}, {cfg.mcts_max_ply})"
        )
    cfg.mcts_draw_keep_prob = _strict_real_value("mcts_draw_keep_prob", cfg.mcts_draw_keep_prob, lo=0.0, hi=1.0)
    cfg.mcts_draw_keep_by_ply_band = _validate_ply_band_probs(
        "mcts_draw_keep_by_ply_band", cfg.mcts_draw_keep_by_ply_band
    )
    cfg.ab_draw_keep_prob = _strict_real_value("ab_draw_keep_prob", cfg.ab_draw_keep_prob, lo=0.0, hi=1.0)
    cfg.ab_draw_keep_by_ply_band = _validate_ply_band_probs(
        "ab_draw_keep_by_ply_band", cfg.ab_draw_keep_by_ply_band
    )
    cfg.draw_threshold = _strict_real_value(
        "draw_threshold", cfg.draw_threshold, lo=0.0, hi=1.0, strict_lo=True, strict_hi=True
    )
    if not isinstance(cfg.contract_path, str):
        raise ValueError(f"contract_path must be a string path, got {type(cfg.contract_path).__name__}")
    if cfg.contract_path.strip():
        if not cfg.auto_profile:
            raise ValueError("contract_path requires auto_profile=true (cannot enforce distribution contract without profiling).")
        cp = Path(cfg.contract_path)
        if not cp.is_file():
            raise FileNotFoundError(f"Distribution contract file not found: {cfg.contract_path}")
        raw_contract = load_yaml_strict(cp.read_text(encoding="utf-8"))
        validate_contract_schema(raw_contract)
    if not (0.0 <= cfg.min_source_frac <= 1.0):
        raise ValueError(f"min_source_frac must be in [0, 1], got {cfg.min_source_frac}")
    if cfg.max_row_deficit < 0:
        raise ValueError(f"max_row_deficit must be >= 0, got {cfg.max_row_deficit}")
    if not cfg.teacher_sources:
        raise ValueError("At least one teacher_source is required")
    if cfg.mcts_rows > 0 and not cfg.raw_mcts_sources:
        raise ValueError("mcts_rows > 0 requires at least one raw_mcts_source")
    if cfg.ab_rows > 0 and not cfg.raw_ab_sources:
        raise ValueError("ab_rows > 0 requires at least one raw_ab_source")

    protected_dirs: list[str] = []
    for ts in cfg.teacher_sources:
        if ts.mode not in VALID_TEACHER_MODES:
            raise ValueError(f"Teacher source {ts.name!r} has invalid mode {ts.mode!r}")
        if not os.path.isdir(ts.src_dir):
            raise FileNotFoundError(f"Teacher source {ts.name!r} src_dir not found: {ts.src_dir}")
        protected_dirs.append(ts.src_dir)
        if ts.mode == "paired_teacher":
            if not ts.teacher_dir or not os.path.isdir(ts.teacher_dir):
                raise FileNotFoundError(
                    f"Teacher source {ts.name!r} (paired_teacher) missing teacher_dir: {ts.teacher_dir}"
                )
            protected_dirs.append(ts.teacher_dir)

    seen_mcts: set[str] = set()
    for ms in cfg.raw_mcts_sources:
        if not ms.name or ms.name in seen_mcts:
            raise ValueError(f"Duplicate or empty MCTS source name: {ms.name!r}")
        seen_mcts.add(ms.name)
        if not os.path.isdir(ms.src_dir):
            raise FileNotFoundError(f"MCTS source {ms.name!r} src_dir not found: {ms.src_dir}")
        if any(part.lower() == "vdata" for part in Path(ms.src_dir).resolve().parts):
            raise DatasetAuditError(
                f"MCTS source {ms.name!r} points inside a 'vdata' directory: {ms.src_dir!r}"
            )
        protected_dirs.append(ms.src_dir)

    seen_ab: set[str] = set()
    for ab in cfg.raw_ab_sources:
        if not ab.name or ab.name in seen_ab:
            raise ValueError(f"Duplicate or empty AB source name: {ab.name!r}")
        seen_ab.add(ab.name)
        if not os.path.isdir(ab.src_dir):
            raise FileNotFoundError(f"AB source {ab.name!r} src_dir not found: {ab.src_dir}")
        protected_dirs.append(ab.src_dir)

    _check_no_dir_overlap(protected_dirs, cfg.output_dir)
    if cfg.temp_root:
        _check_no_dir_overlap(protected_dirs + [cfg.output_dir], cfg.temp_root)


def _managed_top_level_shards(out_dir: Path, shard_prefix: str) -> list[Path]:
    """Return strictly managed top-level `.npz` shards (from previous audit.json or exact numeric stem)."""
    prev_audit = out_dir / AUDIT_FILENAME
    if prev_audit.is_file():
        try:
            data = json.loads(prev_audit.read_text(encoding="utf-8"))
            shas = data.get("shard_sha256s")
            if isinstance(shas, dict) and shas:
                return [
                    out_dir / name
                    for name in sorted(shas.keys())
                    if "/" not in name and "\\" not in name and (out_dir / name).is_file()
                ]
        except Exception:
            pass
    num_pat = re.compile(rf"^{re.escape(shard_prefix)}_\d{{4,}}\.npz$")
    return sorted(p for p in out_dir.iterdir() if p.is_file() and num_pat.fullmatch(p.name))


def _preflight_inputs(cfg: DatasetBuildConfig) -> None:
    """Validate all input files/pairings BEFORE touching output_dir or acquiring any lock."""
    # 1. Holdout files must exist
    for p in list(cfg.exclude_json_books) + list(cfg.exclude_jsonl_bench):
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Required holdout exclusion file missing: {p}")
    # 2. Teacher shard pairings must be valid and non-empty
    for ts in cfg.teacher_sources:
        _pair_teacher_files(ts)
    # 3. MCTS & AB sources must have non-empty shards
    if cfg.mcts_rows > 0:
        for ms in cfg.raw_mcts_sources:
            if not discover_mcts_train_npz_files(ms.src_dir):
                raise DatasetAuditError(f"MCTS source {ms.name!r} has 0 train .npz files under {ms.src_dir}")
    if cfg.ab_rows > 0:
        for ab in cfg.raw_ab_sources:
            if not _list_files_literal(ab.src_dir, ".jsonl.gz"):
                raise DatasetAuditError(f"AB source {ab.name!r} has 0 .jsonl.gz files in {ab.src_dir}")


def _preflight_inputs_and_output_dir(cfg: DatasetBuildConfig, out_dir: Path) -> None:
    """Validate all input files/pairings and output-directory cleanliness BEFORE touching any existing output."""
    _preflight_inputs(cfg)

    # 4. Output directory safety: forbid nested/foreign data shards even under overwrite=True!
    if out_dir.exists():
        managed_top = _managed_top_level_shards(out_dir, cfg.shard_prefix)
        if cfg.overwrite:
            foreign = _find_existing_data_shards(out_dir, ignore_paths=managed_top)
            if foreign:
                raise DatasetAuditError(
                    f"Refusing overwrite into {out_dir}: foreign or nested data shards exist "
                    f"({', '.join(foreign[:4])}). Mix9 trainer loads .npz recursively; use a clean directory."
                )
        else:
            existing = _find_existing_data_shards(out_dir)
            if existing:
                raise FileExistsError(
                    f"Output directory {out_dir} already contains data shards ({', '.join(existing[:4])}). "
                    "Use a fresh output directory or pass overwrite=true."
                )


@contextmanager
def _build_lock(output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = output_dir / BUILD_LOCK_FILENAME
    try:
        fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
        try:
            os.write(fd, f"pid={os.getpid()} utc={datetime.now(timezone.utc).isoformat()}\n".encode("utf-8"))
        finally:
            os.close(fd)
    except OSError as exc:
        if exc.errno == errno.EEXIST:
            raise DatasetAuditError(
                f"Another dataset build holds lock {lock_path}; refusing concurrent build into {output_dir}."
            ) from exc
        raise
    try:
        yield
    finally:
        try:
            os.unlink(lock_path)
        except OSError:
            pass


def _phase1_index_teachers(cfg: DatasetBuildConfig, work_dir: Path, inv_perms: np.ndarray) -> dict[str, Any]:
    t0 = time.time()
    tea_fhs = [open(work_dir / f"tea_b{b:02d}.bin", "wb") for b in range(cfg.num_buckets)]
    per_source: dict[str, int] = {}
    total = 0
    evalraw_meta_ref: tuple[str, dict[str, Any]] | None = None
    evalraw_no_meta_src: str | None = None
    evalraw_meta_shards = 0
    katago_sha256_seen: dict[str, str] = {}
    katago_sha256_shards = 0
    try:
        for ts in cfg.teacher_sources:
            pairs = _pair_teacher_files(ts)
            src_cnt = 0
            for sf, tf, manifest_meta in pairs:
                with np.load(sf) as zs:
                    bn = zs["binaryInputNCHWPacked"][:, :3, :].astype(np.uint8, copy=False)
                    if ts.mode == "pure_b24_npz":
                        wld = zs["globalTargetsNC"][:, 16:19].astype(np.float32, copy=False)
                        pol = zs["policyTargetsNCMove"][:, 0, :HW].astype(np.float32, copy=False)
                    elif ts.mode == "evalraw_npz":
                        wld_key = "teacher_val" if "teacher_val" in zs else "teacher_wld"
                        wld = zs[wld_key].astype(np.float32, copy=False)
                        pol = zs["teacher_pol"].astype(np.float32, copy=False)
                        shard_label = f"{ts.name}:{os.path.basename(sf)}"
                        if "teacher_meta_json" in zs:
                            if evalraw_no_meta_src is not None:
                                raise DatasetAuditError(
                                    f"Mixed teacher_meta_json presence across evalraw_npz shards: "
                                    f"{evalraw_no_meta_src} lacks teacher_meta_json while {shard_label} provides it."
                                )
                            try:
                                raw_meta = zs["teacher_meta_json"]
                                meta_str = str(raw_meta.item()) if raw_meta.ndim == 0 else str(raw_meta)
                                meta_obj = json.loads(meta_str)
                            except Exception as exc:
                                raise DatasetAuditError(
                                    f"Teacher shard {shard_label} has malformed teacher_meta_json: {exc}"
                                ) from exc
                            if not isinstance(meta_obj, dict):
                                raise DatasetAuditError(
                                    f"Teacher shard {shard_label} teacher_meta_json must be a JSON object."
                                )
                            model_sha = meta_obj.get("model_sha256")
                            syms_val = meta_obj.get("symmetries")
                            if not isinstance(model_sha, str) or not model_sha.strip():
                                raise DatasetAuditError(
                                    f"Teacher shard {shard_label} teacher_meta_json missing non-empty 'model_sha256'."
                                )
                            if type(syms_val) is not int or syms_val <= 0:
                                raise DatasetAuditError(
                                    f"Teacher shard {shard_label} teacher_meta_json has invalid 'symmetries': {syms_val!r}."
                                )
                            prov_sig = {
                                "model_sha256": model_sha,
                                "symmetries": syms_val,
                                "vcf": meta_obj.get("vcf"),
                                "shortcircuit": meta_obj.get("shortcircuit"),
                                "fastcuda_mode": meta_obj.get("fastcuda_mode"),
                            }
                            if evalraw_meta_ref is None:
                                evalraw_meta_ref = (shard_label, prov_sig)
                            elif prov_sig != evalraw_meta_ref[1]:
                                raise DatasetAuditError(
                                    f"Teacher provenance mismatch between {evalraw_meta_ref[0]} ({evalraw_meta_ref[1]}) "
                                    f"and {shard_label} ({prov_sig}). Refusing to mix incompatible teacher caches."
                                )
                            evalraw_meta_shards += 1
                            if "katago_sha256" in meta_obj:
                                ksha = meta_obj["katago_sha256"]
                                if not isinstance(ksha, str) or not ksha.strip():
                                    raise DatasetAuditError(
                                        f"Teacher shard {shard_label} teacher_meta_json has invalid 'katago_sha256': {ksha!r}."
                                    )
                                ksha_clean = ksha.strip()
                                if katago_sha256_seen and ksha_clean not in katago_sha256_seen:
                                    prev_sha, prev_lbl = next(iter(katago_sha256_seen.items()))
                                    raise DatasetAuditError(
                                        f"Teacher katago_sha256 mismatch between {prev_lbl} ({prev_sha}) "
                                        f"and {shard_label} ({ksha_clean}). Refusing to mix teacher caches from different katago binaries."
                                    )
                                katago_sha256_seen.setdefault(ksha_clean, shard_label)
                                katago_sha256_shards += 1
                        else:
                            if evalraw_meta_ref is not None:
                                raise DatasetAuditError(
                                    f"Mixed teacher_meta_json presence across evalraw_npz shards: "
                                    f"{evalraw_meta_ref[0]} provides teacher_meta_json while {shard_label} lacks it."
                                )
                            if evalraw_no_meta_src is None:
                                evalraw_no_meta_src = shard_label
                if ts.mode == "paired_teacher":
                    with np.load(tf) as zt:
                        wld_key = "teacher_val" if "teacher_val" in zt else "teacher_wld"
                        wld = zt[wld_key].astype(np.float32, copy=False)
                        pol = zt["teacher_pol"].astype(np.float32, copy=False)
                        if "binaryInputNCHWPacked" in zt:
                            t_bn = zt["binaryInputNCHWPacked"][:, :3, :].astype(np.uint8, copy=False)
                            if t_bn.shape != bn.shape or not np.array_equal(t_bn[:, 1:3, :], bn[:, 1:3, :]):
                                raise DatasetAuditError(
                                    f"Teacher source {ts.name!r}: paired board mismatch between "
                                    f"{os.path.basename(sf)} and {os.path.basename(tf)}!"
                                )
                        elif manifest_meta is not None:
                            exp_rows = manifest_meta.get("rows")
                            if exp_rows is None:
                                raise DatasetAuditError(
                                    f"Teacher source {ts.name!r}: manifest entry for {os.path.basename(sf)} "
                                    "is missing required 'rows' count."
                                )
                            if int(exp_rows) != len(bn):
                                raise DatasetAuditError(
                                    f"Teacher source {ts.name!r}: manifest rows={exp_rows} != actual {len(bn)} "
                                    f"for {os.path.basename(sf)}"
                                )
                            prov_val = manifest_meta.get("provenance", "")
                            if prov_val != "generated_during_inference" and not ts.allow_unverified_legacy_teacher:
                                raise DatasetAuditError(
                                    f"Teacher source {ts.name!r}: teacher manifest provenance={prov_val!r} "
                                    "(expected 'generated_during_inference'). Post-hoc manifests cannot authenticate "
                                    "row alignment without embedded binaryInputNCHWPacked unless "
                                    "allow_unverified_legacy_teacher=true is explicitly set."
                                )
                        elif not ts.allow_unverified_legacy_teacher:
                            raise DatasetAuditError(
                                f"Teacher source {ts.name!r}: paired teacher {os.path.basename(tf)} lacks embedded "
                                "binaryInputNCHWPacked AND no verified manifest.json covers it. Provide a teacher "
                                "manifest.json or set allow_unverified_legacy_teacher=true explicitly."
                            )

                if len(bn) != len(wld) or len(bn) != len(pol):
                    raise DatasetAuditError(
                        f"Teacher shard length mismatch in {ts.name}:{sf}: bn={len(bn)} wld={len(wld)} pol={len(pol)}"
                    )
                no_overlap = ~np.any((bn[:, 1, :] & bn[:, 2, :]) != 0, axis=1)
                valid = valid_board_mask(bn) & no_overlap & valid_wld_mask(wld)
                if not np.all(valid):
                    bn_chk, wld, pol = bn[valid].copy(), wld[valid], pol[valid]
                else:
                    bn_chk = bn.copy()
                if len(bn_chk) == 0:
                    continue
                cb, cp, _, _ = canonicalize_boards_and_policies(bn_chk, pol, inv_perms)
                unp = np.unpackbits(cb, axis=2, bitorder="big")[:, :, :HW]
                occ = (unp[:, 0, :] | unp[:, 1, :]).astype(bool)
                pol_u16 = normalize_pol_u16(cp, occ)
                wld_s = np.maximum(wld, 0.0)
                wld_s /= np.maximum(wld_s.sum(axis=1, keepdims=True), 1e-12)
                b_ids = hash_buckets(cb, cfg.num_buckets)
                rec = np.empty(len(cb), dtype=TEA_DTYPE)
                rec["board"] = cb
                rec["wld"] = wld_s
                rec["pol_u16"] = pol_u16
                for b in range(cfg.num_buckets):
                    m = b_ids == b
                    if np.any(m):
                        tea_fhs[b].write(rec[m].tobytes())
                src_cnt += len(cb)
            per_source[ts.name] = src_cnt
            total += src_cnt
    finally:
        for fh in tea_fhs:
            fh.close()
    evalraw_prov_out: dict[str, Any] | None = None
    if evalraw_meta_ref is not None:
        evalraw_prov_out = dict(evalraw_meta_ref[1])
        if katago_sha256_seen:
            evalraw_prov_out["katago_sha256"] = next(iter(katago_sha256_seen.keys()))
            evalraw_prov_out["katago_sha256_coverage"] = f"{katago_sha256_shards}/{evalraw_meta_shards}"
    return {
        "total_indexed": total,
        "per_source": per_source,
        "evalraw_provenance": evalraw_prov_out,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _phase2a_ingest_mcts(
    cfg: DatasetBuildConfig, work_dir: Path, excl: set[bytes], inv_perms: np.ndarray
) -> dict[str, Any]:
    t0 = time.time()
    fhs = [open(work_dir / f"raw_mcts_b{b:02d}.bin", "wb") for b in range(cfg.num_buckets)]
    total_raw = 0
    total_kept = 0
    total_excl = 0
    dropped_ply_bounds = 0
    dropped_draw_shaping = 0
    raw_td0_draw_rows = 0
    per_source_in: dict[str, int] = {}
    mcts_ply_keep_table = _build_ply_keep_table(cfg.mcts_draw_keep_prob, cfg.mcts_draw_keep_by_ply_band)
    mcts_shaping_active = bool(np.any(mcts_ply_keep_table < 1.0))
    mcts_shape_rng = np.random.default_rng([cfg.seed, 0x4D435453]) if mcts_shaping_active else None
    try:
        for src_id, ms in enumerate(cfg.raw_mcts_sources):
            files = discover_mcts_train_npz_files(ms.src_dir)
            if not files:
                raise DatasetAuditError(f"MCTS source {ms.name!r} has 0 train .npz files under {ms.src_dir}")
            d_kept = 0
            for sf in files:
                with np.load(sf) as z:
                    bn = z["binaryInputNCHWPacked"][:, :3, :].astype(np.uint8, copy=False)
                    gt_all = z["globalTargetsNC"].astype(np.float32, copy=False)
                    wld = gt_all[:, 16:19]
                    td0 = gt_all[:, 0:3]
                    pol = z["policyTargetsNCMove"][:, 0, :HW].astype(np.float32, copy=False)
                total_raw += len(bn)
                no_overlap = ~np.any((bn[:, 1, :] & bn[:, 2, :]) != 0, axis=1)
                wt_ok = (
                    np.isfinite(gt_all[:, 25:27]).all(axis=1)
                    & (gt_all[:, 25] > 0.0)
                    & (gt_all[:, 26] > 0.0)
                    if gt_all.shape[1] >= 27
                    else np.ones(len(bn), dtype=bool)
                )
                pol_ok = np.isfinite(pol).all(axis=1) & (pol >= 0.0).all(axis=1) & (pol.sum(axis=1) > 0.0)
                valid = valid_board_mask(bn) & no_overlap & valid_wld_mask(wld) & wt_ok & pol_ok
                if not np.all(valid):
                    bn_chk, wld, td0, pol = bn[valid].copy(), wld[valid], td0[valid], pol[valid]
                else:
                    bn_chk = bn.copy()
                if len(bn_chk) == 0:
                    continue
                cb, cp, stones, _ = canonicalize_boards_and_policies(bn_chk, pol, inv_perms)
                raw_bytes = np.ascontiguousarray(cb).reshape(len(cb), BOARD_KEY_BYTES)
                keep = np.fromiter((raw_bytes[i].tobytes() not in excl for i in range(len(cb))), dtype=bool, count=len(cb))
                n_ex = int((~keep).sum())
                total_excl += n_ex
                if n_ex:
                    cb, cp, stones, wld, td0 = cb[keep], cp[keep], stones[keep], wld[keep], td0[keep]
                if len(cb) == 0:
                    continue
                if cfg.mcts_min_ply > 0 or cfg.mcts_max_ply < HW - 1:
                    ply_ok = (stones >= cfg.mcts_min_ply) & (stones <= cfg.mcts_max_ply)
                    n_ply_drop = int((~ply_ok).sum())
                    if n_ply_drop:
                        dropped_ply_bounds += n_ply_drop
                        cb, cp, stones, wld, td0 = cb[ply_ok], cp[ply_ok], stones[ply_ok], wld[ply_ok], td0[ply_ok]
                    if len(cb) == 0:
                        continue
                if mcts_shaping_active:
                    assert mcts_shape_rng is not None
                    td0_ok = valid_wld_mask(td0)
                    raw_d = np.where(td0_ok, td0[:, 2], wld[:, 2])
                    is_draw = raw_d > cfg.draw_threshold
                    raw_td0_draw_rows += int(is_draw.sum())
                    kp = mcts_ply_keep_table[np.minimum(stones, HW)]
                    need_sample = is_draw & (kp < 1.0)
                    if np.any(need_sample):
                        shape_keep = np.ones(len(cb), dtype=bool)
                        idx_ns = np.nonzero(need_sample)[0]
                        shape_keep[idx_ns] = mcts_shape_rng.random(len(idx_ns)) < kp[idx_ns]
                        n_drop_draw = int((~shape_keep).sum())
                        if n_drop_draw:
                            dropped_draw_shaping += n_drop_draw
                            cb, cp, stones, wld = cb[shape_keep], cp[shape_keep], stones[shape_keep], wld[shape_keep]
                        if len(cb) == 0:
                            continue
                unp = np.unpackbits(cb, axis=2, bitorder="big")[:, :, :HW]
                occ = (unp[:, 0, :] | unp[:, 1, :]).astype(bool)
                pol_u16 = normalize_pol_u16(cp, occ)
                wld_s = np.maximum(wld, 0.0)
                wld_s /= np.maximum(wld_s.sum(axis=1, keepdims=True), 1e-12)
                stm = np.where((stones & 1) == 0, -1, 1).astype(np.int8)
                b_ids = hash_buckets(cb, cfg.num_buckets)
                rec = np.empty(len(cb), dtype=RAW_MCTS_DTYPE)
                rec["board"] = cb
                rec["stm"] = stm
                rec["ply"] = np.minimum(stones, 255).astype(np.uint8)
                rec["src_id"] = src_id
                rec["wld"] = wld_s
                rec["pol_u16"] = pol_u16
                for b in range(cfg.num_buckets):
                    m = b_ids == b
                    if np.any(m):
                        fhs[b].write(rec[m].tobytes())
                d_kept += len(cb)
                total_kept += len(cb)
            per_source_in[ms.name] = d_kept
    finally:
        for fh in fhs:
            fh.close()
    return {
        "raw_rows": total_raw,
        "kept_rows": total_kept,
        "leak_excluded": total_excl,
        "dropped_ply_bounds_rows": dropped_ply_bounds,
        "dropped_draw_shaping_rows": dropped_draw_shaping,
        "raw_td0_draw_rows": raw_td0_draw_rows if mcts_shaping_active else None,
        "per_source_in": per_source_in,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _phase2b_ingest_ab(
    cfg: DatasetBuildConfig, work_dir: Path, excl: set[bytes], perms: np.ndarray, inv_perms: np.ndarray
) -> dict[str, Any]:
    t0 = time.time()
    fhs = [open(work_dir / f"raw_ab_b{b:02d}.bin", "wb") for b in range(cfg.num_buckets)]
    total_games = 0
    total_plies = 0
    total_kept = 0
    total_excl = 0
    dropped_draw_cap = 0
    dropped_ply_bounds = 0
    dropped_draw_shaping = 0
    per_source_in: dict[str, int] = {}
    ab_ply_keep_table = _build_ply_keep_table(cfg.ab_draw_keep_prob, cfg.ab_draw_keep_by_ply_band)
    ab_shaping_active = bool(np.any(ab_ply_keep_table < 1.0))
    ab_shape_rng = np.random.default_rng([cfg.seed, 0x41425348]) if ab_shaping_active else None

    chunk = 65_536
    buf_planes = np.zeros((chunk, 3, HW), dtype=np.uint8)
    buf_planes[:, 0, :] = 1
    buf_stm = np.empty(chunk, dtype=np.int8)
    buf_ply = np.empty(chunk, dtype=np.uint8)
    buf_wmc = np.empty(chunk, dtype=np.int16)
    buf_sid = np.empty(chunk, dtype=np.uint16)
    buf_bd = np.empty(chunk, dtype=np.uint8)
    buf_end = np.empty(chunk, dtype=np.uint8)
    buf_wld = np.empty((chunk, 3), dtype=np.float32)
    cur = 0

    def flush() -> None:
        nonlocal cur, total_kept, total_excl
        if cur == 0:
            return
        bn = np.packbits(buf_planes[:cur], axis=2, bitorder="big")
        _stones, _, syms = d4_canonical_key_and_sym_from_packed(bn)
        own = buf_planes[:cur, 1, :]
        opp = buf_planes[:cur, 2, :]
        own_c = np.empty_like(own)
        opp_c = np.empty_like(opp)
        wmc_c = np.full(cur, 255, dtype=np.uint8)
        for s in range(8):
            m = syms == s
            if not np.any(m):
                continue
            inv_p = inv_perms[s]
            own_c[m] = own[m][:, inv_p]
            opp_c[m] = opp[m][:, inv_p]
            wm = m & (buf_wmc[:cur] >= 0)
            if np.any(wm):
                wmc_c[wm] = perms[s][buf_wmc[:cur][wm]].astype(np.uint8)
        cb = np.stack([np.packbits(own_c, axis=1, bitorder="big"), np.packbits(opp_c, axis=1, bitorder="big")], axis=1)
        raw_bytes = np.ascontiguousarray(cb).reshape(cur, BOARD_KEY_BYTES)
        keep = np.fromiter((raw_bytes[i].tobytes() not in excl for i in range(cur)), dtype=bool, count=cur)
        n_ex = int((~keep).sum())
        total_excl += n_ex
        if n_ex:
            cb = cb[keep]
            stm_k = buf_stm[:cur][keep]
            ply_k = buf_ply[:cur][keep]
            wmc_k = wmc_c[keep]
            sid_k = buf_sid[:cur][keep]
            bd_k = buf_bd[:cur][keep]
            end_k = buf_end[:cur][keep]
            wld_k = buf_wld[:cur][keep]
        else:
            stm_k = buf_stm[:cur]
            ply_k = buf_ply[:cur]
            wmc_k = wmc_c
            sid_k = buf_sid[:cur]
            bd_k = buf_bd[:cur]
            end_k = buf_end[:cur]
            wld_k = buf_wld[:cur]
        if len(cb) > 0:
            b_ids = hash_buckets(cb, cfg.num_buckets)
            rec = np.empty(len(cb), dtype=RAW_AB_DTYPE)
            rec["board"] = cb
            rec["stm"] = stm_k
            rec["ply"] = ply_k
            rec["win_mate_cell"] = wmc_k
            rec["src_id"] = sid_k
            rec["bd_code"] = bd_k
            rec["end_code"] = end_k
            rec["wld"] = wld_k
            for b in range(cfg.num_buckets):
                m = b_ids == b
                if np.any(m):
                    fhs[b].write(rec[m].tobytes())
            total_kept += len(cb)
        buf_planes[:cur, 1:, :] = 0
        cur = 0

    try:
        for src_id, ab in enumerate(cfg.raw_ab_sources):
            files = _list_files_literal(ab.src_dir, ".jsonl.gz")
            if not files:
                raise DatasetAuditError(f"AB source {ab.name!r} has 0 .jsonl.gz files in {ab.src_dir}")
            d_start = total_kept
            for sf in files:
                with gzip.open(sf, "rt", encoding="utf-8") as fh:
                    for line in fh:
                        line = line.strip()
                        if not line:
                            continue
                        g = json.loads(line)
                        if not isinstance(g, dict):
                            continue
                        mvs = g.get("mv")
                        scs = g.get("sc")
                        dps = g.get("dp") or []
                        op = g.get("op", 0)
                        w = g.get("w")
                        if (
                            not isinstance(mvs, list)
                            or not isinstance(scs, list)
                            or type(op) is not int
                            or op < 0
                            or not mvs
                            or not scs
                            or len(mvs) != op + len(scs)
                            or w not in ("B", "W", "D")
                        ):
                            continue
                        end_reason = str(g.get("end", "other"))
                        if cfg.ab_draw_cap_policy == "drop_all" and end_reason == "draw_cap":
                            dropped_draw_cap += len(scs)
                            continue
                        # Explicit record version takes precedence; unversioned records default to ab.default_version (1)
                        ver = int(g["v"]) if "v" in g and g["v"] is not None else int(ab.default_version)
                        pts = g.get("pt") or [0] * len(scs)
                        bds = g.get("bd") or ["?"] * len(scs)
                        idxs: list[int] = []
                        ok = True
                        seen: set[int] = set()
                        for sq in mvs:
                            if not isinstance(sq, str):
                                ok = False
                                break
                            parts = sq.split(",")
                            if len(parts) != 2:
                                ok = False
                                break
                            try:
                                x, y = int(parts[0]), int(parts[1])
                            except ValueError:
                                ok = False
                                break
                            if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
                                ok = False
                                break
                            cell = y * BOARD_SIZE + x
                            if cell in seen:
                                ok = False
                                break
                            seen.add(cell)
                            idxs.append(cell)
                        if not ok:
                            continue
                        total_games += 1
                        b_pts = idxs[0:op:2]
                        w_pts = idxs[1:op:2]
                        n_sc = len(scs)
                        end_code = _END_TO_CODE.get(end_reason, 4)
                        for step in range(n_sc):
                            ply = op + step
                            if step > 0:
                                prev = ply - 1
                                if (prev & 1) == 0:
                                    b_pts.append(idxs[prev])
                                else:
                                    w_pts.append(idxs[prev])
                            if ply < cfg.ab_min_ply or ply > cfg.ab_max_ply:
                                dropped_ply_bounds += 1
                                continue
                            if cfg.ab_draw_cap_policy == "drop_endgame" and end_reason == "draw_cap" and ply >= 55:
                                dropped_draw_cap += 1
                                continue
                            if ab_shaping_active and w == "D":
                                assert ab_shape_rng is not None
                                kp = float(ab_ply_keep_table[ply])
                                if kp <= 0.0 or (kp < 1.0 and ab_shape_rng.random() >= kp):
                                    dropped_draw_shaping += 1
                                    continue
                            total_plies += 1
                            stm_is_b = (ply & 1) == 0
                            own_l = b_pts if stm_is_b else w_pts
                            opp_l = w_pts if stm_is_b else b_pts
                            sc = int(scs[step])
                            dp = int(dps[step]) if step < len(dps) else 0
                            pt = int(pts[step]) if step < len(pts) else 0
                            bd = str(bds[step]) if step < len(bds) else "?"
                            rw, rl, rd, wmc = compute_ab_dynamic_wld(
                                sc=sc,
                                dp=dp,
                                pt=pt,
                                bd=bd,
                                ver=ver,
                                step=step,
                                n_sc=n_sc,
                                winner=w,
                                stm_is_b=stm_is_b,
                                played_cell=idxs[ply],
                                ab_cp_temp=cfg.ab_cp_temp,
                                ab_mate_thresh=cfg.ab_mate_thresh,
                                ab_bd_policy=cfg.ab_bd_policy,
                            )
                            buf_planes[cur, 1, own_l] = 1
                            buf_planes[cur, 2, opp_l] = 1
                            buf_stm[cur] = -1 if stm_is_b else 1
                            buf_ply[cur] = ply
                            buf_wmc[cur] = wmc
                            buf_sid[cur] = src_id
                            buf_bd[cur] = _BD_TO_CODE.get(bd, 5)
                            buf_end[cur] = end_code
                            buf_wld[cur] = (rw, rl, rd)
                            cur += 1
                            if cur == chunk:
                                flush()
            flush()
            per_source_in[ab.name] = total_kept - d_start
    finally:
        for fh in fhs:
            fh.close()
    return {
        "games": total_games,
        "raw_plies": total_plies,
        "kept_rows": total_kept,
        "leak_excluded": total_excl,
        "dropped_draw_cap_rows": dropped_draw_cap,
        "dropped_ply_bounds_rows": dropped_ply_bounds,
        "dropped_draw_shaping_rows": dropped_draw_shaping,
        "per_source_in": per_source_in,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _count_bucket_teacher_hits(cfg: DatasetBuildConfig, work_dir: Path) -> tuple[list[int], list[int], list[int], list[int]]:
    """Bounded-RAM count pass measuring exact per-bucket teacher-hit availability for proportional apportionment."""
    m_mid_av = [0] * cfg.num_buckets
    m_end_av = [0] * cfg.num_buckets
    a_mid_av = [0] * cfg.num_buckets
    a_end_av = [0] * cfg.num_buckets
    for b in range(cfg.num_buckets):
        tea_arr = np.fromfile(work_dir / f"tea_b{b:02d}.bin", dtype=TEA_DTYPE)
        tea_keys = np.ascontiguousarray(tea_arr["board"]).reshape(len(tea_arr), BOARD_KEY_BYTES)
        tea_set = {tea_keys[i].tobytes() for i in range(len(tea_arr))}
        if cfg.mcts_rows > 0:
            m_arr = np.fromfile(work_dir / f"raw_mcts_b{b:02d}.bin", dtype=RAW_MCTS_DTYPE)
            m_keys = np.ascontiguousarray(m_arr["board"]).reshape(len(m_arr), BOARD_KEY_BYTES)
            hit = np.fromiter((m_keys[i].tobytes() in tea_set for i in range(len(m_arr))), dtype=bool, count=len(m_arr))
            m_mid_av[b] = int((hit & (m_arr["ply"] < 55)).sum())
            m_end_av[b] = int((hit & (m_arr["ply"] >= 55)).sum())
            del m_arr, m_keys, hit
        if cfg.ab_rows > 0:
            a_arr = np.fromfile(work_dir / f"raw_ab_b{b:02d}.bin", dtype=RAW_AB_DTYPE)
            a_keys = np.ascontiguousarray(a_arr["board"]).reshape(len(a_arr), BOARD_KEY_BYTES)
            hit = np.fromiter((a_keys[i].tobytes() in tea_set for i in range(len(a_arr))), dtype=bool, count=len(a_arr))
            a_mid_av[b] = int((hit & (a_arr["ply"] < 55)).sum())
            a_end_av[b] = int((hit & (a_arr["ply"] >= 55)).sum())
            del a_arr, a_keys, hit
        del tea_arr, tea_keys, tea_set
    return m_mid_av, m_end_av, a_mid_av, a_end_av


def _phase3_and_4_blend_and_write(
    cfg: DatasetBuildConfig, work_dir: Path, stage_out_dir: Path, *, dry_run: bool = False
) -> dict[str, Any]:
    t0 = time.time()
    n_out_shards = max(1, math.ceil(cfg.total_rows / cfg.shard_size))
    shard_tmp_dir = work_dir / "out_shards"
    shard_fhs: list[Any] = []
    if not dry_run:
        stage_out_dir.mkdir(parents=True, exist_ok=True)
        shard_tmp_dir.mkdir(parents=True, exist_ok=True)
        shard_fhs = [open(shard_tmp_dir / f"s_{s:04d}.bin", "wb") for s in range(n_out_shards)]

    rng = np.random.default_rng(cfg.seed)
    dry_d4_keep_prob = min(1.0, 500_000.0 / float(max(cfg.total_rows, 1)))
    dry_d4_mode = "exact" if dry_d4_keep_prob >= 1.0 else "sampled"
    dry_d4_rng = np.random.default_rng([cfg.seed, 0x44345052])
    dry_profile_chunks: list[dict[str, Any]] = []

    target_mcts_end = int(round(cfg.mcts_rows * cfg.ply_ge55_frac))
    target_mcts_mid = cfg.mcts_rows - target_mcts_end
    target_ab_end = int(round(cfg.ab_rows * cfg.ply_ge55_frac))
    target_ab_mid = cfg.ab_rows - target_ab_end

    # Apportion per-bucket quotas proportionally to real teacher-hit counts (eliminates skew deficits)
    m_mid_av, m_end_av, a_mid_av, a_end_av = _count_bucket_teacher_hits(cfg, work_dir)
    q_mcts_mid = _apportion_quotas_by_availability(target_mcts_mid, m_mid_av)
    q_mcts_end = _apportion_quotas_by_availability(target_mcts_end, m_end_av)
    q_ab_mid = _apportion_quotas_by_availability(target_ab_mid, a_mid_av)
    q_ab_end = _apportion_quotas_by_availability(target_ab_end, a_end_av)

    mcts_src_counts = np.zeros(len(cfg.raw_mcts_sources), dtype=np.int64)
    ab_src_counts = np.zeros(len(cfg.raw_ab_sources), dtype=np.int64)
    ab_bd_counts = np.zeros(6, dtype=np.int64)
    ab_end_counts = np.zeros(5, dtype=np.int64)
    ab_ge80_draw_cap = 0
    ab_ge80_total = 0

    stats = {
        "mcts_total_in": 0,
        "mcts_tea_hit": 0,
        "mcts_mid_kept": 0,
        "mcts_end_kept": 0,
        "mcts_unique_boards": 0,
        "ab_total_in": 0,
        "ab_tea_hit": 0,
        "ab_mid_kept": 0,
        "ab_end_kept": 0,
        "ab_unique_boards": 0,
        "dropped_bad_qpol": 0,
    }

    try:
        for b in range(cfg.num_buckets):
            tea_arr = np.fromfile(work_dir / f"tea_b{b:02d}.bin", dtype=TEA_DTYPE)
            tea_keys = np.ascontiguousarray(tea_arr["board"]).reshape(len(tea_arr), BOARD_KEY_BYTES)
            tea_map: dict[bytes, int] = {}
            for i in range(len(tea_arr)):
                k = tea_keys[i].tobytes()
                if k not in tea_map:
                    tea_map[k] = i
            tea_wld = tea_arr["wld"]
            tea_pol = tea_arr["pol_u16"]

            def emit_rows(boards, stms, plys, src_kind: int, src_ids, wlds, pols_f32) -> np.ndarray:
                n = len(boards)
                if n == 0:
                    return np.zeros(0, dtype=bool)
                unp = np.unpackbits(boards, axis=2, bitorder="big")[:, :, :HW]
                occ = (unp[:, 0, :] | unp[:, 1, :]).astype(bool)
                qpols, keep = quantize_policy_largest_remainder_batch(pols_f32, occ, cfg.policy_sum)
                n_bad = int((~keep).sum())
                if n_bad:
                    stats["dropped_bad_qpol"] += n_bad
                    boards, stms, plys, src_ids, wlds, qpols = (
                        boards[keep], stms[keep], plys[keep], src_ids[keep], wlds[keep], qpols[keep]
                    )
                    n = len(boards)
                    if n == 0:
                        return keep
                # Consume exact same RNG shard-assignment draw in both dry-run and real builds
                # so subsequent bucket & AB quota sampling stays 100% identical (PR27-01).
                dests = rng.integers(0, n_out_shards, size=n)
                if dry_run:
                    dry_profile_chunks.append(
                        profile_npz_arrays(
                            boards[:, 0, :],
                            boards[:, 1, :],
                            wlds,
                            qpols.astype(np.float32, copy=False),
                            td0_valid=np.ones(n, dtype=bool),
                            td0_draw=(wlds[:, 2] > 0.5),
                            d4_keep_prob=dry_d4_keep_prob,
                            rng=dry_d4_rng,
                            kind="katago_npz",
                        )
                    )
                    return keep
                rec = np.empty(n, dtype=OUT_ROW_DTYPE)
                rec["board"] = boards
                rec["stm"] = stms
                rec["ply"] = plys
                rec["src_kind"] = src_kind
                rec["src_id"] = src_ids
                rec["wld"] = wlds
                rec["qpol"] = qpols
                order = np.argsort(dests, kind="stable")
                rec_s = rec[order]
                dests_s = dests[order]
                uniq, starts, counts = np.unique(dests_s, return_index=True, return_counts=True)
                for u, st, ct in zip(uniq, starts, counts):
                    shard_fhs[int(u)].write(rec_s[st:st + ct].tobytes())
                return keep

            # MCTS bucket
            if cfg.mcts_rows > 0:
                m_arr = np.fromfile(work_dir / f"raw_mcts_b{b:02d}.bin", dtype=RAW_MCTS_DTYPE)
                stats["mcts_total_in"] += len(m_arr)
                m_keys = np.ascontiguousarray(m_arr["board"]).reshape(len(m_arr), BOARD_KEY_BYTES)
                t_idx = np.fromiter(
                    (tea_map.get(m_keys[i].tobytes(), -1) for i in range(len(m_arr))),
                    dtype=np.int32,
                    count=len(m_arr),
                )
                hit = t_idx >= 0
                stats["mcts_tea_hit"] += int(hit.sum())
                mid_idx = np.nonzero(hit & (m_arr["ply"] < 55))[0]
                end_idx = np.nonzero(hit & (m_arr["ply"] >= 55))[0]
                take_mid = min(q_mcts_mid[b], len(mid_idx))
                take_end = min(q_mcts_end[b], len(end_idx))
                sel_mid = rng.choice(mid_idx, size=take_mid, replace=False) if take_mid < len(mid_idx) else mid_idx
                sel_end = rng.choice(end_idx, size=take_end, replace=False) if take_end < len(end_idx) else end_idx
                sel = np.concatenate([sel_mid, sel_end])
                if len(sel) > 0:
                    emitted_keys: set[bytes] = set()
                    for cs in range(0, len(sel), 50000):
                        sl = sel[cs:cs + 50000]
                        ti = t_idx[sl]
                        bw = tea_wld[ti]
                        mw = m_arr["wld"][sl]
                        mcts_val_alpha = cfg.kd_alpha if cfg.mcts_val_kd_alpha is None else cfg.mcts_val_kd_alpha
                        mcts_pol_alpha = cfg.kd_alpha if cfg.mcts_pol_kd_alpha is None else cfg.mcts_pol_kd_alpha
                        wld = mcts_val_alpha * bw + (1.0 - mcts_val_alpha) * mw
                        wld /= np.maximum(wld.sum(axis=1, keepdims=True), 1e-12)
                        bp = tea_pol[ti].astype(np.float32) * (1.0 / POL_SCALE)
                        mp = m_arr["pol_u16"][sl].astype(np.float32) * (1.0 / POL_SCALE)
                        if cfg.mcts_pol_early_max_ply is not None:
                            early_mask = (m_arr["ply"][sl] <= cfg.mcts_pol_early_max_ply)[:, None]
                            early_alpha = (
                                cfg.kd_alpha if cfg.mcts_pol_kd_alpha_early is None else cfg.mcts_pol_kd_alpha_early
                            )
                            pol_early = _apply_policy_temperature(
                                early_alpha * bp + (1.0 - early_alpha) * mp, cfg.mcts_pol_early_temp
                            )
                            pol_late = _apply_policy_temperature(
                                mcts_pol_alpha * bp + (1.0 - mcts_pol_alpha) * mp, cfg.mcts_pol_late_temp
                            )
                            pol = np.where(early_mask, pol_early, pol_late)
                        else:
                            pol = _apply_policy_temperature(
                                mcts_pol_alpha * bp + (1.0 - mcts_pol_alpha) * mp, cfg.mcts_pol_late_temp
                            )
                        keep = emit_rows(m_arr["board"][sl], m_arr["stm"][sl], m_arr["ply"][sl], 0, m_arr["src_id"][sl], wld, pol)
                        kept_sl = sl[keep]
                        if len(kept_sl) > 0:
                            ply_k = m_arr["ply"][kept_sl]
                            stats["mcts_mid_kept"] += int((ply_k < 55).sum())
                            stats["mcts_end_kept"] += int((ply_k >= 55).sum())
                            np.add.at(mcts_src_counts, m_arr["src_id"][kept_sl], 1)
                            for i_k in kept_sl:
                                emitted_keys.add(m_keys[i_k].tobytes())
                    stats["mcts_unique_boards"] += len(emitted_keys)
                del m_arr, m_keys, t_idx

            # AB bucket
            if cfg.ab_rows > 0:
                a_arr = np.fromfile(work_dir / f"raw_ab_b{b:02d}.bin", dtype=RAW_AB_DTYPE)
                stats["ab_total_in"] += len(a_arr)
                a_keys = np.ascontiguousarray(a_arr["board"]).reshape(len(a_arr), BOARD_KEY_BYTES)
                t_idx = np.fromiter(
                    (tea_map.get(a_keys[i].tobytes(), -1) for i in range(len(a_arr))),
                    dtype=np.int32,
                    count=len(a_arr),
                )
                hit = t_idx >= 0
                stats["ab_tea_hit"] += int(hit.sum())
                mid_idx = np.nonzero(hit & (a_arr["ply"] < 55))[0]
                end_idx = np.nonzero(hit & (a_arr["ply"] >= 55))[0]
                take_mid = min(q_ab_mid[b], len(mid_idx))
                take_end = min(q_ab_end[b], len(end_idx))
                sel_mid = rng.choice(mid_idx, size=take_mid, replace=False) if take_mid < len(mid_idx) else mid_idx
                sel_end = rng.choice(end_idx, size=take_end, replace=False) if take_end < len(end_idx) else end_idx
                sel = np.concatenate([sel_mid, sel_end])
                if len(sel) > 0:
                    emitted_keys = set()
                    for cs in range(0, len(sel), 50000):
                        sl = sel[cs:cs + 50000]
                        ti = t_idx[sl]
                        bw = tea_wld[ti]
                        aw = a_arr["wld"][sl]
                        ab_val_alpha = cfg.kd_alpha if cfg.ab_val_kd_alpha is None else cfg.ab_val_kd_alpha
                        wld = ab_val_alpha * bw + (1.0 - ab_val_alpha) * aw
                        wld /= np.maximum(wld.sum(axis=1, keepdims=True), 1e-12)
                        pol = tea_pol[ti].astype(np.float32) * (1.0 / POL_SCALE)
                        wmc = a_arr["win_mate_cell"][sl]
                        has_wm = wmc < HW
                        if np.any(has_wm):
                            ab_wm_alpha = cfg.kd_alpha if cfg.ab_wm_kd_alpha is None else cfg.ab_wm_kd_alpha
                            idx_wm = np.nonzero(has_wm)[0]
                            pol[idx_wm] *= ab_wm_alpha
                            pol[idx_wm, wmc[idx_wm]] += 1.0 - ab_wm_alpha
                        pol = _apply_policy_temperature(pol, cfg.ab_policy_temp)
                        keep = emit_rows(a_arr["board"][sl], a_arr["stm"][sl], a_arr["ply"][sl], 1, a_arr["src_id"][sl], wld, pol)
                        kept_sl = sl[keep]
                        if len(kept_sl) > 0:
                            ply_k = a_arr["ply"][kept_sl]
                            stats["ab_mid_kept"] += int((ply_k < 55).sum())
                            stats["ab_end_kept"] += int((ply_k >= 55).sum())
                            np.add.at(ab_src_counts, a_arr["src_id"][kept_sl], 1)
                            np.add.at(ab_bd_counts, a_arr["bd_code"][kept_sl], 1)
                            np.add.at(ab_end_counts, a_arr["end_code"][kept_sl], 1)
                            ge80 = ply_k >= 80
                            ab_ge80_total += int(ge80.sum())
                            ab_ge80_draw_cap += int((ge80 & (a_arr["end_code"][kept_sl] == _END_TO_CODE["draw_cap"])).sum())
                            for i_k in kept_sl:
                                emitted_keys.add(a_keys[i_k].tobytes())
                    stats["ab_unique_boards"] += len(emitted_keys)
                del a_arr, a_keys, t_idx

            del tea_arr, tea_keys, tea_map, tea_wld, tea_pol
            if not cfg.keep_temp:
                (work_dir / f"tea_b{b:02d}.bin").unlink(missing_ok=True)
                (work_dir / f"raw_mcts_b{b:02d}.bin").unlink(missing_ok=True)
                (work_dir / f"raw_ab_b{b:02d}.bin").unlink(missing_ok=True)
            gc.collect()
    finally:
        for fh in shard_fhs:
            fh.close()

    shard_sha256s: dict[str, str] = {}
    written_rows = 0
    dry_run_profile: dict[str, Any] | None = None
    if dry_run:
        written_rows = stats["mcts_mid_kept"] + stats["mcts_end_kept"] + stats["ab_mid_kept"] + stats["ab_end_kept"]
        dry_run_profile = finalize_npz_results(
            dry_profile_chunks,
            name=f"{Path(cfg.output_dir).name} (dry-run)",
            dataset_dir=str(Path(cfg.output_dir)),
            num_shards=0,
            shards_discovered=0,
            is_partial=False,
            d4_mode=dry_d4_mode if written_rows > 0 else "empty",
            elapsed_s=time.time() - t0,
        )
    else:
        # Phase 4: shuffle each shard & write compressed .npz files into stage_out_dir in parallel (deterministic seeds)
        stage_out_resolved = stage_out_dir.resolve()
        shard_seeds = rng.integers(0, (1 << 63) - 1, size=n_out_shards, dtype=np.uint64)

        def _write_one_shard(s: int) -> tuple[str, str, int] | None:
            p_bin = shard_tmp_dir / f"s_{s:04d}.bin"
            try:
                arr = np.fromfile(p_bin, dtype=OUT_ROW_DTYPE)
            finally:
                p_bin.unlink(missing_ok=True)
            if len(arr) == 0:
                return None
            perm = np.random.default_rng(int(shard_seeds[s])).permutation(len(arr))
            arr = arr[perm]
            n = len(arr)
            bn = np.empty((n, 3, PACKED_BYTES), dtype=np.uint8)
            bn[:, 0, :] = ON_BOARD_PACKED
            bn[:, 1:3, :] = arr["board"]
            gi = arr["stm"].reshape(n, 1).astype(np.int8)
            gt = np.zeros((n, 27), dtype=np.float32)
            for slot in (0, 4, 8, 12, 16):
                gt[:, slot:slot + 3] = arr["wld"]
            gt[:, 25:27] = 1.0
            pt = np.zeros((n, 1, HW + 1), dtype=np.int16)
            pt[:, 0, :HW] = arr["qpol"]
            shard_name = f"{cfg.shard_prefix}_{s:04d}.npz"
            shard_path = stage_out_dir / shard_name
            if shard_path.parent.resolve() != stage_out_resolved:
                raise DatasetAuditError(f"Shard path escaped staging directory: {shard_path}")
            np.savez_compressed(
                shard_path,
                binaryInputNCHWPacked=bn,
                globalInputNC=gi,
                globalTargetsNC=gt,
                policyTargetsNCMove=pt,
            )
            return shard_name, sha256_file(shard_path), n

        max_phase4_workers = min(8, max(1, os.cpu_count() or 1), n_out_shards)
        if max_phase4_workers <= 1:
            results = [_write_one_shard(s) for s in range(n_out_shards)]
        else:
            with ThreadPoolExecutor(max_workers=max_phase4_workers) as pool:
                results = list(pool.map(_write_one_shard, range(n_out_shards)))
        for res in results:
            if res is None:
                continue
            shard_name, digest, n = res
            shard_sha256s[shard_name] = digest
            written_rows += n

    mcts_total_kept = stats["mcts_mid_kept"] + stats["mcts_end_kept"]
    ab_total_kept = stats["ab_mid_kept"] + stats["ab_end_kept"]
    if int(mcts_src_counts.sum()) != mcts_total_kept or int(ab_src_counts.sum()) != ab_total_kept:
        raise DatasetAuditError("Internal source-count accounting mismatch after policy quantization")
    if mcts_total_kept + ab_total_kept != written_rows:
        raise DatasetAuditError(
            f"Emitted count mismatch: mcts({mcts_total_kept}) + ab({ab_total_kept}) != written({written_rows})"
        )

    return {
        "written_rows": written_rows,
        "num_shards": len(shard_sha256s),
        "shard_sha256s": shard_sha256s,
        "mcts_stats": {
            "raw_in": stats["mcts_total_in"],
            "teacher_hit": stats["mcts_tea_hit"],
            "hit_rate": round(stats["mcts_tea_hit"] / max(stats["mcts_total_in"], 1), 5),
            "mid_kept": stats["mcts_mid_kept"],
            "end_kept": stats["mcts_end_kept"],
            "total_kept": mcts_total_kept,
            "unique_boards": stats["mcts_unique_boards"],
            "natural_dup_factor": round(mcts_total_kept / max(stats["mcts_unique_boards"], 1), 4),
            "per_source_kept": {ms.name: int(mcts_src_counts[i]) for i, ms in enumerate(cfg.raw_mcts_sources)},
        },
        "ab_stats": {
            "raw_in": stats["ab_total_in"],
            "teacher_hit": stats["ab_tea_hit"],
            "hit_rate": round(stats["ab_tea_hit"] / max(stats["ab_total_in"], 1), 5),
            "mid_kept": stats["ab_mid_kept"],
            "end_kept": stats["ab_end_kept"],
            "total_kept": ab_total_kept,
            "unique_boards": stats["ab_unique_boards"],
            "natural_dup_factor": round(ab_total_kept / max(stats["ab_unique_boards"], 1), 4),
            "per_source_kept": {ab.name: int(ab_src_counts[i]) for i, ab in enumerate(cfg.raw_ab_sources)},
            "bd_hist": {_CODE_TO_BD[i]: int(ab_bd_counts[i]) for i in range(6)},
            "end_reason_hist": {_CODE_TO_END[i]: int(ab_end_counts[i]) for i in range(5)},
            "ge80_total": ab_ge80_total,
            "ge80_draw_cap": ab_ge80_draw_cap,
            "ge80_draw_cap_frac": round(ab_ge80_draw_cap / max(ab_ge80_total, 1), 5),
        },
        "dropped_bad_qpol": stats["dropped_bad_qpol"],
        "dry_run_profile": dry_run_profile,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _evaluate_distribution_audit_checks(
    *,
    scope_label: str,
    total_rows: int,
    expected_total_rows: int,
    max_row_deficit: int,
    odd_stone_rows: int,
    odd_own_gt_opp_rows: int,
    ply_ge55: int,
    ply_ge80: int,
    ply_ge95: int,
    expected_ply_ge55_frac: float | None = None,
    ply_ge55_tol: float = 0.015,
    max_ply_ge80_frac: float | None = None,
    max_ply_ge95_frac: float | None = None,
    mcts_per_source_kept: Mapping[str, int] | None = None,
    ab_per_source_kept: Mapping[str, int] | None = None,
    min_source_frac: float = 0.0,
    ab_ge80_draw_cap_frac: float | None = None,
    max_draw_cap_ge80_frac: float | None = None,
) -> tuple[list[str], float, float, float, float]:
    """Shared statistical/distribution invariants enforced identically by on-disk audit and --dry-run."""
    violations: list[str] = []
    if total_rows <= 0:
        violations.append(f"{scope_label} produced 0 rows")
    if total_rows < expected_total_rows - max_row_deficit or total_rows > expected_total_rows:
        violations.append(
            f"Total row count {total_rows:,d} outside allowed [{expected_total_rows - max_row_deficit:,d}, {expected_total_rows:,d}]"
        )
    odd_own_gt_opp_frac = odd_own_gt_opp_rows / max(odd_stone_rows, 1)
    if odd_stone_rows > 0 and odd_own_gt_opp_frac > 0.25:
        violations.append(
            f"Suspected own/opp plane swap ({scope_label}): {odd_own_gt_opp_rows:,d}/{odd_stone_rows:,d} "
            f"({odd_own_gt_opp_frac:.3%}) odd-stone rows have own > opp (limit 25%)"
        )
    ply_ge55_frac = ply_ge55 / max(total_rows, 1)
    ply_ge80_frac = ply_ge80 / max(total_rows, 1)
    ply_ge95_frac = ply_ge95 / max(total_rows, 1)

    if expected_ply_ge55_frac is not None and abs(ply_ge55_frac - expected_ply_ge55_frac) > ply_ge55_tol:
        violations.append(
            f"{scope_label} ply>=55 frac {ply_ge55_frac:.5f} differs from expected {expected_ply_ge55_frac:.5f} (tol={ply_ge55_tol})"
        )
    if max_ply_ge80_frac is not None and ply_ge80_frac > max_ply_ge80_frac:
        violations.append(f"{scope_label} ply>=80 frac {ply_ge80_frac:.5f} exceeds cap {max_ply_ge80_frac:.5f}")
    if max_ply_ge95_frac is not None and ply_ge95_frac > max_ply_ge95_frac:
        violations.append(f"{scope_label} ply>=95 frac {ply_ge95_frac:.5f} exceeds cap {max_ply_ge95_frac:.5f}")
    if (
        max_draw_cap_ge80_frac is not None
        and ab_ge80_draw_cap_frac is not None
        and ab_ge80_draw_cap_frac > max_draw_cap_ge80_frac
    ):
        violations.append(
            f"AB ply>=80 draw_cap frac {ab_ge80_draw_cap_frac:.5f} exceeds cap {max_draw_cap_ge80_frac:.5f}"
        )

    for label, counts in (("MCTS", mcts_per_source_kept), ("AB", ab_per_source_kept)):
        if not counts or min_source_frac <= 0.0:
            continue
        tot = sum(counts.values())
        if tot <= 0:
            continue
        for name, cnt in counts.items():
            frac = cnt / tot
            if frac < min_source_frac:
                violations.append(
                    f"{label} source {name!r} has only {cnt:,d}/{tot:,d} rows ({frac:.5f} < min_source_frac={min_source_frac})"
                )
    return violations, odd_own_gt_opp_frac, ply_ge55_frac, ply_ge80_frac, ply_ge95_frac


def audit_dataset_from_disk(
    out_dir: str | Path,
    *,
    expected_total_rows: int,
    max_row_deficit: int = 0,
    policy_sum: int = DEFAULT_POLICY_SUM,
    exclude_keys: set[bytes] | None = None,
    expected_shard_sha256s: Mapping[str, str] | None = None,
    expected_ply_ge55_frac: float | None = None,
    ply_ge55_tol: float = 0.015,
    max_ply_ge80_frac: float | None = None,
    max_ply_ge95_frac: float | None = None,
    mcts_per_source_kept: Mapping[str, int] | None = None,
    ab_per_source_kept: Mapping[str, int] | None = None,
    min_source_frac: float = 0.0,
    ab_ge80_draw_cap_frac: float | None = None,
    max_draw_cap_ge80_frac: float | None = None,
) -> dict[str, Any]:
    """Independent reload-from-disk fail-closed audit matching Mix9 trainer's recursive `.npz` scan."""
    root = Path(out_dir)
    # Match Mix9 trainer's recursive .npz loading so hidden nested shards can never evade audit
    npz_files = sorted(p for p in root.rglob("*.npz") if p.is_file()) if root.is_dir() else []
    violations: list[str] = []
    if not npz_files:
        violations.append(f"No .npz shards found under {root}")

    rel_names = [p.relative_to(root).as_posix() for p in npz_files]
    nested = [rn for rn in rel_names if "/" in rn]
    if nested:
        violations.append(f"Unexpected nested .npz shard(s) found under {root}: {nested[:4]}")

    if expected_shard_sha256s is not None:
        actual_names = set(rel_names)
        exp_names = set(expected_shard_sha256s.keys())
        if actual_names != exp_names:
            violations.append(
                f"Shard file set mismatch: extra={sorted(actual_names - exp_names)[:4]}, "
                f"missing={sorted(exp_names - actual_names)[:4]}"
            )

    _, inv_perms = _build_d4_tables()
    total_rows = 0
    bad_board_rows = 0
    bad_stm_rows = 0
    bad_wld_rows = 0
    bad_pol_rows = 0
    occ_pol_violations = 0
    leak_hits = 0
    non_standard_parity_rows = 0
    odd_stone_rows = 0
    odd_own_gt_opp_rows = 0
    wld_sum = np.zeros(3, dtype=np.float64)
    ply_hist = np.zeros(226, dtype=np.int64)
    actual_shas: dict[str, str] = {}

    for sp, rel_name in zip(npz_files, rel_names):
        sha = sha256_file(sp)
        actual_shas[rel_name] = sha
        if expected_shard_sha256s is not None and rel_name in expected_shard_sha256s:
            if sha != expected_shard_sha256s[rel_name]:
                violations.append(f"SHA-256 mismatch on {rel_name}")
        try:
            with np.load(sp) as z:
                bn_raw = z["binaryInputNCHWPacked"]
                gi_raw = z["globalInputNC"]
                gt_raw = z["globalTargetsNC"]
                pt_raw = z["policyTargetsNCMove"]
                validate_npz_shard_schema(bn_raw, gi_raw, gt_raw, pt_raw, rel_name)
                bn = bn_raw[:, :3, :].astype(np.uint8, copy=False)
                gi = gi_raw[:, 0].astype(np.int8, copy=False)
                gt_all = gt_raw.astype(np.float32, copy=False)
                gt = gt_all[:, 16:19]
                pt = pt_raw[:, 0, :HW]
        except Exception as exc:
            violations.append(f"Schema/read error in {rel_name}: {exc}")
            continue

        n = len(bn)
        total_rows += n

        vb = valid_board_mask(bn) & (~np.any((bn[:, 1, :] & bn[:, 2, :]) != 0, axis=1))
        vw = valid_wld_mask(gt)
        bad_board_rows += int((~vb).sum())
        bad_wld_rows += int((~vw).sum())

        wld_sum += gt.sum(axis=0, dtype=np.float64)
        wld_s = gt.sum(axis=1)
        bad_wld_rows += int((np.abs(wld_s - 1.0) > 1e-3).sum())
        if not np.allclose(gt_all[:, 0:3], gt, atol=1e-6):
            bad_wld_rows += int((np.abs(gt_all[:, 0:3] - gt).max(axis=1) > 1e-6).sum())

        unp = np.unpackbits(bn[:, 1:3, :], axis=2, bitorder="big")[:, :, :HW]
        own_cnt = unp[:, 0, :].sum(axis=1)
        opp_cnt = unp[:, 1, :].sum(axis=1)
        occ = (unp[:, 0, :] | unp[:, 1, :]).astype(bool)
        stones = occ.sum(axis=1)
        non_standard_parity_rows += int(((own_cnt != (stones // 2)) | (opp_cnt != ((stones + 1) // 2))).sum())
        odd_mask = (stones & 1) == 1
        odd_stone_rows += int(odd_mask.sum())
        odd_own_gt_opp_rows += int((odd_mask & (own_cnt > opp_cnt)).sum())
        expected_stm = np.where((stones & 1) == 0, -1, 1).astype(np.int8)
        bad_stm_rows += int((gi != expected_stm).sum())
        np.add.at(ply_hist, np.minimum(stones, 225), 1)

        pol_sum_ok = pt.sum(axis=1, dtype=np.int64) == policy_sum
        pol_nonneg = (pt >= 0).all(axis=1)
        bad_pol_rows += int((~(pol_sum_ok & pol_nonneg)).sum())
        occ_pol_violations += int(((pt > 0) & occ).any(axis=1).sum())

        if exclude_keys:
            # Rebuild exact 58-byte canonical D4 board keys matching load_all_excluded_keys!
            k58 = _canonical_keys_58_from_packed(bn, inv_perms)
            for i in range(n):
                if k58[i].tobytes() in exclude_keys:
                    leak_hits += 1

    if bad_board_rows > 0:
        violations.append(f"Found {bad_board_rows} invalid board rows on disk")
    if bad_stm_rows > 0:
        violations.append(f"Found {bad_stm_rows} globalInputNC stm/stone-parity mismatches on disk")
    if bad_wld_rows > 0:
        violations.append(f"Found {bad_wld_rows} invalid WLD rows on disk")
    if bad_pol_rows > 0:
        violations.append(f"Found {bad_pol_rows} invalid policy rows on disk (sum != {policy_sum} or negative)")
    if occ_pol_violations > 0:
        violations.append(f"Found {occ_pol_violations} occupied-cell policy violations on disk")
    if leak_hits > 0:
        violations.append(f"Found {leak_hits} held-out leakage hits on disk")

    ply_ge55 = int(ply_hist[55:].sum())
    ply_ge80 = int(ply_hist[80:].sum())
    ply_ge95 = int(ply_hist[95:].sum())
    dist_violations, odd_own_gt_opp_frac, ply_ge55_frac, ply_ge80_frac, ply_ge95_frac = (
        _evaluate_distribution_audit_checks(
            scope_label="On-disk",
            total_rows=total_rows,
            expected_total_rows=expected_total_rows,
            max_row_deficit=max_row_deficit,
            odd_stone_rows=odd_stone_rows,
            odd_own_gt_opp_rows=odd_own_gt_opp_rows,
            ply_ge55=ply_ge55,
            ply_ge80=ply_ge80,
            ply_ge95=ply_ge95,
            expected_ply_ge55_frac=expected_ply_ge55_frac,
            ply_ge55_tol=ply_ge55_tol,
            max_ply_ge80_frac=max_ply_ge80_frac,
            max_ply_ge95_frac=max_ply_ge95_frac,
            mcts_per_source_kept=mcts_per_source_kept,
            ab_per_source_kept=ab_per_source_kept,
            min_source_frac=min_source_frac,
            ab_ge80_draw_cap_frac=ab_ge80_draw_cap_frac,
            max_draw_cap_ge80_frac=max_draw_cap_ge80_frac,
        )
    )
    violations.extend(dist_violations)

    return {
        "schema_version": 1,
        "audited_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pass": len(violations) == 0,
        "violations": violations,
        "total_rows": total_rows,
        "num_shards": len(npz_files),
        "policy_sum": policy_sum,
        "shard_sha256s": actual_shas,
        "mean_wld": [round(float(x / max(total_rows, 1)), 5) for x in wld_sum],
        "ply_bands": {
            "ply_0_4": int(ply_hist[:5].sum()),
            "ply_5_15": int(ply_hist[5:16].sum()),
            "ply_16_54": int(ply_hist[16:55].sum()),
            "ply_55_79": int(ply_hist[55:80].sum()),
            "ply_80_94": int(ply_hist[80:95].sum()),
            "ply_95_plus": ply_ge95,
            "ply_ge55_frac": round(ply_ge55_frac, 5),
            "ply_ge80_frac": round(ply_ge80_frac, 5),
            "ply_ge95_frac": round(ply_ge95_frac, 5),
        },
        "invariants": {
            "bad_board_rows": bad_board_rows,
            "bad_stm_rows": bad_stm_rows,
            "bad_wld_rows": bad_wld_rows,
            "bad_pol_rows": bad_pol_rows,
            "occ_pol_violations": occ_pol_violations,
            "leak_hits": leak_hits,
            "non_standard_parity_rows": non_standard_parity_rows,
            "odd_stone_rows": odd_stone_rows,
            "odd_own_gt_opp_rows": odd_own_gt_opp_rows,
            "odd_own_gt_opp_frac": round(odd_own_gt_opp_frac, 5),
        },
    }


def _publish_staged_with_rollback(
    stage_out_dir: Path,
    out_dir: Path,
    *,
    build_id: str,
    shard_prefix: str,
    expected_shas: Mapping[str, str],
    audit_payload: dict[str, Any],
    manifest_payload: dict[str, Any],
    overwrite: bool,
    allow_hardlink: bool = True,
    profile_payload: dict[str, Any] | None = None,
    report_html: str | None = None,
) -> None:
    """Stage onto the target filesystem, verify SHA-256, and commit with full rollback on failure."""
    pub_stage = out_dir.parent / f".stage_pub_{build_id}"
    pub_backup = out_dir.parent / f".backup_pub_{build_id}"
    pub_stage.mkdir(parents=True, exist_ok=False)
    moved_in: list[Path] = []
    backed_up: list[tuple[Path, Path]] = []
    publish_ok = False
    rollback_failed: list[tuple[str, str]] = []
    try:
        # 1. Verify exact expected shard set BEFORE touching out_dir, then materialize on TARGET filesystem
        stage_npzs = sorted(stage_out_dir.glob("*.npz"))
        stage_npz_names = {p.name for p in stage_npzs}
        expected_names = set(expected_shas.keys())
        if stage_npz_names != expected_names:
            missing = sorted(expected_names - stage_npz_names)
            extra = sorted(stage_npz_names - expected_names)
            raise DatasetAuditError(
                f"Staged shard set differs from expected_shas before publish: missing={missing[:4]}, extra={extra[:4]}"
            )
        staged_names: list[str] = []
        pub_stage_dev = pub_stage.stat().st_dev
        for src_npz in stage_npzs:
            dst_stage = pub_stage / src_npz.name
            linked = False
            if allow_hardlink:
                try:
                    if src_npz.stat().st_dev == pub_stage_dev:
                        os.link(str(src_npz), str(dst_stage))
                        linked = True
                except OSError:
                    linked = False
            if not linked:
                shutil.copy2(str(src_npz), str(dst_stage))
            if sha256_file(dst_stage) != expected_shas[src_npz.name]:
                raise DatasetAuditError(f"Target-FS staging SHA-256 mismatch for {src_npz.name}")
            staged_names.append(src_npz.name)

        _atomic_write_json(pub_stage / AUDIT_FILENAME, audit_payload)
        _atomic_write_json(pub_stage / MANIFEST_FILENAME, manifest_payload)
        staged_names.extend([AUDIT_FILENAME, MANIFEST_FILENAME])
        if profile_payload is not None:
            _atomic_write_json(pub_stage / PROFILE_FILENAME, profile_payload)
            staged_names.append(PROFILE_FILENAME)
        if report_html is not None:
            _atomic_write_text(pub_stage / REPORT_HTML_FILENAME, report_html)
            staged_names.append(REPORT_HTML_FILENAME)

        # 2. Move old managed files into same-FS backup directory (reversible via os.replace)
        if overwrite:
            old_managed = _managed_top_level_shards(out_dir, shard_prefix)
            for meta_name in (AUDIT_FILENAME, MANIFEST_FILENAME, PROFILE_FILENAME, REPORT_HTML_FILENAME):
                mp = out_dir / meta_name
                if mp.is_file():
                    old_managed.append(mp)
            if old_managed:
                pub_backup.mkdir(parents=True, exist_ok=False)
                for old_p in old_managed:
                    bak_p = pub_backup / old_p.name
                    os.replace(old_p, bak_p)
                    backed_up.append((old_p, bak_p))

        # 3. Same-FS atomic os.replace of every staged file into out_dir
        for name in staged_names:
            dst = out_dir / name
            os.replace(pub_stage / name, dst)
            moved_in.append(dst)
        publish_ok = True
    except BaseException:
        # Roll back: remove partially published new files and restore original backed-up files!
        unlink_failed: list[tuple[str, str]] = []
        for p in reversed(moved_in):
            try:
                if p.exists():
                    p.unlink()
            except OSError as exc:
                unlink_failed.append((p.name, str(exc)))
        for orig_p, bak_p in reversed(backed_up):
            try:
                if bak_p.exists():
                    os.replace(bak_p, orig_p)
            except OSError as exc:
                rollback_failed.append((orig_p.name, str(exc)))
        if unlink_failed or rollback_failed:
            print(
                f"ERROR [DATASET]: Incomplete publish rollback (unlink_failed={unlink_failed}, "
                f"restore_failed={rollback_failed}); unrecovered backups preserved in {pub_backup}",
                file=sys.stderr,
            )
        raise
    finally:
        shutil.rmtree(pub_stage, ignore_errors=True)
        if publish_ok or not rollback_failed:
            shutil.rmtree(pub_backup, ignore_errors=True)


def run_build(cfg: DatasetBuildConfig, *, dry_run: bool = False) -> dict[str, Any]:
    t_all = time.time()
    self_test_d4()
    validate_build_config(cfg)

    out_dir = Path(cfg.output_dir)
    build_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"

    if dry_run:
        _preflight_inputs(cfg)
        temp_base = (
            Path(cfg.temp_root)
            if cfg.temp_root
            else Path(tempfile.mkdtemp(prefix=f"momoku_dryrun_{build_id}_"))
        )
        work_dir = temp_base / f"build_{build_id}"
        work_dir.mkdir(parents=True, exist_ok=False)
        try:
            perms, inv_perms = _build_d4_tables()
            excl = load_all_excluded_keys(cfg.exclude_json_books, cfg.exclude_jsonl_bench, inv_perms)
            p1 = _phase1_index_teachers(cfg, work_dir, inv_perms)
            p2a = _phase2a_ingest_mcts(cfg, work_dir, excl, inv_perms) if cfg.mcts_rows > 0 else {}
            p2b = _phase2b_ingest_ab(cfg, work_dir, excl, perms, inv_perms) if cfg.ab_rows > 0 else {}
            p34 = _phase3_and_4_blend_and_write(cfg, work_dir, work_dir / "unused_stage", dry_run=True)
            profile = p34["dry_run_profile"]
            assert profile is not None

            written = int(p34["written_rows"])
            fb = profile["ply_bands"]
            ply_ge55 = sum(int(fb[b]["count"]) for b in ("55-69", "70-79", "80-94", "95-110", "111+"))
            ply_ge80 = sum(int(fb[b]["count"]) for b in ("80-94", "95-110", "111+"))
            ply_ge95 = sum(int(fb[b]["count"]) for b in ("95-110", "111+"))
            integ = profile["integrity"]
            dry_violations, _, _, _, _ = _evaluate_distribution_audit_checks(
                scope_label="Dry-run",
                total_rows=written,
                expected_total_rows=cfg.total_rows,
                max_row_deficit=cfg.max_row_deficit,
                odd_stone_rows=int(integ["odd_stone_rows"]),
                odd_own_gt_opp_rows=int(integ["odd_own_gt_opp_rows"]),
                ply_ge55=ply_ge55,
                ply_ge80=ply_ge80,
                ply_ge95=ply_ge95,
                expected_ply_ge55_frac=cfg.ply_ge55_frac,
                max_ply_ge80_frac=cfg.max_ply_ge80_frac,
                max_ply_ge95_frac=cfg.max_ply_ge95_frac,
                mcts_per_source_kept=p34["mcts_stats"]["per_source_kept"] if cfg.mcts_rows > 0 else None,
                ab_per_source_kept=p34["ab_stats"]["per_source_kept"] if cfg.ab_rows > 0 else None,
                min_source_frac=cfg.min_source_frac,
                ab_ge80_draw_cap_frac=p34["ab_stats"]["ge80_draw_cap_frac"] if cfg.ab_rows > 0 else None,
                max_draw_cap_ge80_frac=cfg.max_draw_cap_ge80_frac,
            )
            if profile["diversity"].get("mode") == "sampled":
                profile["diversity"]["dry_run_note"] = (
                    "Exact global/ply_bands/geometry/integrity metrics match real build bit-for-bit; "
                    "D4 diversity is independently sampled above 500k rows."
                )

            manifest: dict[str, Any] = {
                "schema_version": 1,
                "dry_run": True,
                "build_id": build_id,
                "config": asdict(cfg),
                "phase1_teachers": p1,
                "phase2a_mcts": p2a,
                "phase2b_ab": p2b,
                "mcts": p34["mcts_stats"],
                "ab": p34["ab_stats"],
                "total_written": written,
                "violations": dry_violations,
                "elapsed_total_s": round(time.time() - t_all, 2),
            }
            profile["provenance"]["manifest"] = extract_manifest_provenance(manifest)
            contract_check: dict[str, Any] | None = None
            if cfg.contract_path.strip():
                contract_obj = load_yaml_strict(Path(cfg.contract_path).read_text(encoding="utf-8"))
                contract_check = check_profile_contract(profile, contract_obj)
            manifest["profile"] = profile
            manifest["contract_check"] = contract_check
            manifest["pass"] = len(dry_violations) == 0 and (contract_check is None or bool(contract_check["pass"]))
            return manifest
        finally:
            if not cfg.keep_temp:
                shutil.rmtree(work_dir, ignore_errors=True)
                if not cfg.temp_root:
                    shutil.rmtree(temp_base, ignore_errors=True)

    # Pre-check inputs & output directory BEFORE acquiring lock or mutating any existing shards
    _preflight_inputs_and_output_dir(cfg, out_dir)

    temp_base = Path(cfg.temp_root) if cfg.temp_root else (out_dir.parent / f".tmp_build_{build_id}")
    work_dir = temp_base / f"build_{build_id}"
    stage_out_dir = work_dir / "staged_out"

    with _build_lock(out_dir):
        # Re-check output directory cleanliness inside lock
        _preflight_inputs_and_output_dir(cfg, out_dir)

        work_dir.mkdir(parents=True, exist_ok=False)
        try:
            perms, inv_perms = _build_d4_tables()
            excl = load_all_excluded_keys(cfg.exclude_json_books, cfg.exclude_jsonl_bench, inv_perms)
            p1 = _phase1_index_teachers(cfg, work_dir, inv_perms)
            p2a = _phase2a_ingest_mcts(cfg, work_dir, excl, inv_perms) if cfg.mcts_rows > 0 else {}
            p2b = _phase2b_ingest_ab(cfg, work_dir, excl, perms, inv_perms) if cfg.ab_rows > 0 else {}
            p34 = _phase3_and_4_blend_and_write(cfg, work_dir, stage_out_dir, dry_run=False)

            # Audit staged shards BEFORE replacing any pre-existing files in out_dir!
            audit = audit_dataset_from_disk(
                stage_out_dir,
                expected_total_rows=cfg.total_rows,
                max_row_deficit=cfg.max_row_deficit,
                policy_sum=cfg.policy_sum,
                exclude_keys=excl,
                expected_shard_sha256s=p34["shard_sha256s"],
                expected_ply_ge55_frac=cfg.ply_ge55_frac,
                max_ply_ge80_frac=cfg.max_ply_ge80_frac,
                max_ply_ge95_frac=cfg.max_ply_ge95_frac,
                mcts_per_source_kept=p34["mcts_stats"]["per_source_kept"] if cfg.mcts_rows > 0 else None,
                ab_per_source_kept=p34["ab_stats"]["per_source_kept"] if cfg.ab_rows > 0 else None,
                min_source_frac=cfg.min_source_frac,
                ab_ge80_draw_cap_frac=p34["ab_stats"]["ge80_draw_cap_frac"] if cfg.ab_rows > 0 else None,
                max_draw_cap_ge80_frac=cfg.max_draw_cap_ge80_frac,
            )
            if not audit["pass"]:
                raise DatasetAuditError(
                    "Staged reload-from-disk dataset audit FAILED (existing output left untouched):\n  - "
                    + "\n  - ".join(audit["violations"])
                )

            audit["build_id"] = build_id

            manifest = {
                "schema_version": 1,
                "build_id": build_id,
                "config": asdict(cfg),
                "phase1_teachers": p1,
                "phase2a_mcts": p2a,
                "phase2b_ab": p2b,
                "mcts": p34["mcts_stats"],
                "ab": p34["ab_stats"],
                "audit_pass": audit["pass"],
                "total_written": audit["total_rows"],
                "num_shards": audit["num_shards"],
                "ply_bands": audit["ply_bands"],
                "mean_wld": audit["mean_wld"],
                "elapsed_total_s": round(time.time() - t_all, 2),
            }

            profile_payload: dict[str, Any] | None = None
            report_html: str | None = None
            if cfg.auto_profile or cfg.contract_path.strip():
                prof_workers = min(8, max(1, os.cpu_count() or 1))
                profile_payload = profile_npz_dataset(
                    stage_out_dir,
                    name=out_dir.name,
                    workers=prof_workers,
                    seed=cfg.seed,
                )
                profile_payload["dataset_dir"] = str(out_dir.resolve())
                profile_payload["name"] = out_dir.name
                profile_payload["provenance"]["manifest"] = extract_manifest_provenance(manifest)
                profile_payload["provenance"]["audit"] = {
                    "pass": audit["pass"],
                    "violations": audit["violations"],
                    "audited_at_utc": audit["audited_at_utc"],
                    "leak_hits": audit["invariants"]["leak_hits"],
                }
                contract_result: dict[str, Any] | None = None
                if cfg.contract_path.strip():
                    contract_obj = load_yaml_strict(Path(cfg.contract_path).read_text(encoding="utf-8"))
                    contract_result = check_profile_contract(profile_payload, contract_obj)
                    manifest["contract_check"] = contract_result
                    if not contract_result["pass"]:
                        errs = [
                            f"{r['metric']}={r['actual']} (allowed [{r['min']}, {r['max']}]) — {r['description']}"
                            for r in contract_result["results"]
                            if r["status"] == "FAIL"
                        ]
                        raise DatasetAuditError(
                            f"Staged distribution contract {contract_result['contract_name']!r} FAILED "
                            "(existing output left untouched):\n  - " + "\n  - ".join(errs)
                        )
                manifest["profile_summary"] = {
                    "global": profile_payload["global"],
                    "ply_summary": profile_payload["ply_summary"],
                    "integrity": profile_payload["integrity"],
                }
                report_html = render_html_report(
                    [profile_payload],
                    title=f"Dataset X-Ray — {out_dir.name}",
                    contract_result=contract_result,
                )
                manifest["elapsed_total_s"] = round(time.time() - t_all, 2)

            _publish_staged_with_rollback(
                stage_out_dir,
                out_dir,
                build_id=build_id,
                shard_prefix=cfg.shard_prefix,
                expected_shas=p34["shard_sha256s"],
                audit_payload=audit,
                manifest_payload=manifest,
                overwrite=cfg.overwrite,
                allow_hardlink=not cfg.keep_temp,
                profile_payload=profile_payload,
                report_html=report_html,
            )
        finally:
            if not cfg.keep_temp:
                shutil.rmtree(work_dir, ignore_errors=True)
                if not cfg.temp_root:
                    shutil.rmtree(temp_base, ignore_errors=True)
    return manifest


def _strict_bool(raw: Mapping[str, Any], key: str, default: bool) -> bool:
    if key not in raw:
        return default
    return _strict_bool_value(key, raw[key])


def _strict_int(raw: Mapping[str, Any], key: str, default: int) -> int:
    if key not in raw:
        return default
    val = raw[key]
    if type(val) is not int:
        raise ValueError(f"Config key {key!r} must be an integer, got {val!r} ({type(val).__name__})")
    return val


def load_build_config(path: str | Path) -> DatasetBuildConfig:
    raw = load_yaml_strict(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Build config {path} must be a YAML/JSON mapping")

    teacher_sources = [TeacherSourceSpec(**item) for item in (raw.get("teacher_sources") or [])]
    raw_mcts_sources = [RawMctsSourceSpec(**item) for item in (raw.get("raw_mcts_sources") or [])]
    raw_ab_sources = [RawAbSourceSpec(**item) for item in (raw.get("raw_ab_sources") or [])]

    total_rows = int(raw.get("total_rows", 15_000_000))
    if "mcts_rows" in raw and "ab_rows" in raw:
        mcts_rows = int(raw["mcts_rows"])
        ab_rows = int(raw["ab_rows"])
    elif "mcts_rows" in raw:
        mcts_rows = int(raw["mcts_rows"])
        ab_rows = total_rows - mcts_rows
    elif "ab_rows" in raw:
        ab_rows = int(raw["ab_rows"])
        mcts_rows = total_rows - ab_rows
    else:
        mcts_rows = total_rows // 2
        ab_rows = total_rows - mcts_rows

    contract_raw = raw.get("contract_path", "")
    if contract_raw is None:
        contract_str = ""
    elif isinstance(contract_raw, str):
        if contract_raw and not contract_raw.strip():
            raise ValueError("Config key 'contract_path' must not be whitespace-only.")
        contract_str = contract_raw.strip()
    else:
        raise ValueError(f"Config key 'contract_path' must be a string path, got {type(contract_raw).__name__}")

    mcts_band_raw = raw.get("mcts_draw_keep_by_ply_band", {})
    ab_band_raw = raw.get("ab_draw_keep_by_ply_band", {})
    if mcts_band_raw is None:
        raise ValueError("Config key 'mcts_draw_keep_by_ply_band' must be a mapping, got null")
    if ab_band_raw is None:
        raise ValueError("Config key 'ab_draw_keep_by_ply_band' must be a mapping, got null")

    return DatasetBuildConfig(
        output_dir=str(raw["output_dir"]),
        teacher_sources=teacher_sources,
        raw_mcts_sources=raw_mcts_sources,
        raw_ab_sources=raw_ab_sources,
        exclude_json_books=list(raw.get("exclude_json_books") or []),
        exclude_jsonl_bench=list(raw.get("exclude_jsonl_bench") or []),
        temp_root=str(raw.get("temp_root", "")),
        shard_prefix=str(raw.get("shard_prefix", "mix9_ds")),
        shard_size=int(raw.get("shard_size", 50000)),
        num_buckets=int(raw.get("num_buckets", 16)),
        policy_sum=int(raw.get("policy_sum", DEFAULT_POLICY_SUM)),
        seed=int(raw.get("seed", 42)),
        total_rows=total_rows,
        mcts_rows=mcts_rows,
        ab_rows=ab_rows,
        ply_lt55_frac=float(raw.get("ply_lt55_frac", 0.89)),
        ply_ge55_frac=float(raw.get("ply_ge55_frac", 0.11)),
        max_ply_ge80_frac=raw.get("max_ply_ge80_frac"),
        max_ply_ge95_frac=raw.get("max_ply_ge95_frac"),
        max_draw_cap_ge80_frac=raw.get("max_draw_cap_ge80_frac"),
        kd_alpha=_strict_real_value("kd_alpha", raw.get("kd_alpha", 0.75), lo=0.0, hi=1.0),
        mcts_val_kd_alpha=_strict_optional_real("mcts_val_kd_alpha", raw.get("mcts_val_kd_alpha"), lo=0.0, hi=1.0),
        mcts_pol_kd_alpha=_strict_optional_real("mcts_pol_kd_alpha", raw.get("mcts_pol_kd_alpha"), lo=0.0, hi=1.0),
        mcts_pol_early_max_ply=_strict_optional_int(
            "mcts_pol_early_max_ply", raw.get("mcts_pol_early_max_ply"), lo=0, hi=HW - 1
        ),
        mcts_pol_kd_alpha_early=_strict_optional_real(
            "mcts_pol_kd_alpha_early", raw.get("mcts_pol_kd_alpha_early"), lo=0.0, hi=1.0
        ),
        mcts_pol_early_temp=_strict_real_value(
            "mcts_pol_early_temp",
            raw.get("mcts_pol_early_temp", 1.0),
            lo=0.0,
            hi=float("inf"),
            strict_lo=True,
            strict_hi=True,
        ),
        mcts_pol_late_temp=_strict_real_value(
            "mcts_pol_late_temp",
            raw.get("mcts_pol_late_temp", 1.0),
            lo=0.0,
            hi=float("inf"),
            strict_lo=True,
            strict_hi=True,
        ),
        ab_val_kd_alpha=_strict_optional_real("ab_val_kd_alpha", raw.get("ab_val_kd_alpha"), lo=0.0, hi=1.0),
        ab_wm_kd_alpha=_strict_optional_real("ab_wm_kd_alpha", raw.get("ab_wm_kd_alpha"), lo=0.0, hi=1.0),
        ab_policy_temp=_strict_real_value(
            "ab_policy_temp",
            raw.get("ab_policy_temp", 1.0),
            lo=0.0,
            hi=float("inf"),
            strict_lo=True,
            strict_hi=True,
        ),
        ab_cp_temp=float(raw.get("ab_cp_temp", 200.0)),
        ab_mate_thresh=int(raw.get("ab_mate_thresh", 20000)),
        ab_bd_policy=str(raw.get("ab_bd_policy", "strict_empty")),
        ab_draw_cap_policy=str(raw.get("ab_draw_cap_policy", "keep")),
        ab_min_ply=_strict_int(raw, "ab_min_ply", 3),
        ab_max_ply=_strict_int(raw, "ab_max_ply", HW - 1),
        mcts_min_ply=_strict_int(raw, "mcts_min_ply", 0),
        mcts_max_ply=_strict_int(raw, "mcts_max_ply", HW - 1),
        mcts_draw_keep_prob=_strict_real_value(
            "mcts_draw_keep_prob", raw.get("mcts_draw_keep_prob", 1.0), lo=0.0, hi=1.0
        ),
        mcts_draw_keep_by_ply_band=_validate_ply_band_probs("mcts_draw_keep_by_ply_band", mcts_band_raw),
        ab_draw_keep_prob=_strict_real_value(
            "ab_draw_keep_prob", raw.get("ab_draw_keep_prob", 1.0), lo=0.0, hi=1.0
        ),
        ab_draw_keep_by_ply_band=_validate_ply_band_probs("ab_draw_keep_by_ply_band", ab_band_raw),
        draw_threshold=_strict_real_value(
            "draw_threshold", raw.get("draw_threshold", 0.5), lo=0.0, hi=1.0, strict_lo=True, strict_hi=True
        ),
        auto_profile=_strict_bool(raw, "auto_profile", True),
        contract_path=contract_str,
        min_source_frac=float(raw.get("min_source_frac", 0.001)),
        max_row_deficit=int(raw.get("max_row_deficit", 0)),
        overwrite=_strict_bool(raw, "overwrite", False),
        keep_temp=_strict_bool(raw, "keep_temp", False),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Standalone Freestyle 15x15 dataset builder & reload-from-disk auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    bp = sub.add_parser("build", help="Build and audit a dataset from a YAML/JSON source manifest")
    bp.add_argument("--config", required=True, help="Path to build config YAML/JSON")
    bp.add_argument("--overwrite", action="store_true", default=False)
    bp.add_argument("--kd-alpha", type=float, default=None, help="Single-variable override for teacher KD alpha")
    bp.add_argument("--mcts-val-kd-alpha", type=float, default=None, help="Decoupled MCTS value KD alpha (default: inherit kd_alpha)")
    bp.add_argument("--mcts-pol-kd-alpha", type=float, default=None, help="Decoupled MCTS policy KD alpha (default: inherit kd_alpha)")
    bp.add_argument("--mcts-pol-early-max-ply", type=int, default=None, help="Inclusive ply cutoff for phase-split MCTS policy (default: disabled)")
    bp.add_argument(
        "--mcts-pol-kd-alpha-early",
        type=float,
        default=None,
        help="MCTS policy KD alpha for ply <= mcts_pol_early_max_ply (default: inherit global kd_alpha, not mcts_pol_kd_alpha)",
    )
    bp.add_argument("--mcts-pol-early-temp", type=float, default=None, help="MCTS policy temperature for ply <= mcts_pol_early_max_ply (default: 1.0)")
    bp.add_argument("--mcts-pol-late-temp", type=float, default=None, help="MCTS policy temperature for ply > mcts_pol_early_max_ply (or all MCTS rows)")
    bp.add_argument("--ab-val-kd-alpha", type=float, default=None, help="Decoupled AB value KD alpha (default: inherit kd_alpha)")
    bp.add_argument("--ab-wm-kd-alpha", type=float, default=None, help="Decoupled AB winning-mate policy KD alpha (default: inherit kd_alpha)")
    bp.add_argument("--ab-policy-temp", type=float, default=None, help="AB policy target temperature scaling (default: 1.0)")
    bp.add_argument("--ab-cp-temp", type=float, default=None, help="Single-variable override for AB WinrateModel temperature")
    bp.add_argument("--ab-bd-policy", choices=VALID_AB_BD_POLICIES, default=None)
    bp.add_argument("--ab-draw-cap-policy", choices=VALID_AB_DRAW_CAP_POLICIES, default=None)
    bp.add_argument("--ab-min-ply", type=int, default=None, help="Minimum AB ply to ingest (inclusive, default 3)")
    bp.add_argument("--ab-max-ply", type=int, default=None, help="Maximum AB ply to ingest (inclusive, default 224)")
    bp.add_argument("--mcts-min-ply", type=int, default=None, help="Minimum MCTS ply to ingest (inclusive, default 0)")
    bp.add_argument("--mcts-max-ply", type=int, default=None, help="Maximum MCTS ply to ingest (inclusive, default 224)")
    bp.add_argument("--mcts-draw-keep-prob", type=float, default=None, help="Keep probability for MCTS draw rows (TD0_D > draw_threshold)")
    bp.add_argument("--ab-draw-keep-prob", type=float, default=None, help="Keep probability for AB draw-game rows (w == 'D')")
    bp.add_argument("--contract", default=None, help="Optional YAML distribution contract enforced fail-closed before publish")
    bp.add_argument("--no-auto-profile", action="store_true", default=False, help="Skip writing profile.json & dataset_report.html")
    bp.add_argument("--dry-run", action="store_true", default=False, help="Preview exact post-shaping distribution & contract check without writing to output_dir (uses temp work dir)")
    bp.add_argument("--seed", type=int, default=None)

    ap_aud = sub.add_parser("audit", help="Re-run independent reload-from-disk audit on an existing dataset dir")
    ap_aud.add_argument("--dir", required=True, help="Dataset directory containing .npz shards and audit.json")
    ap_aud.add_argument("--exclude-json", nargs="*", default=[])
    ap_aud.add_argument("--exclude-jsonl", nargs="*", default=[])

    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            cfg = load_build_config(args.config)
            if args.overwrite:
                cfg.overwrite = True
            if args.kd_alpha is not None:
                cfg.kd_alpha = args.kd_alpha
            if args.mcts_val_kd_alpha is not None:
                cfg.mcts_val_kd_alpha = args.mcts_val_kd_alpha
            if args.mcts_pol_kd_alpha is not None:
                cfg.mcts_pol_kd_alpha = args.mcts_pol_kd_alpha
            if args.mcts_pol_early_max_ply is not None:
                cfg.mcts_pol_early_max_ply = args.mcts_pol_early_max_ply
            if args.mcts_pol_kd_alpha_early is not None:
                cfg.mcts_pol_kd_alpha_early = args.mcts_pol_kd_alpha_early
            if args.mcts_pol_early_temp is not None:
                cfg.mcts_pol_early_temp = args.mcts_pol_early_temp
            if args.mcts_pol_late_temp is not None:
                cfg.mcts_pol_late_temp = args.mcts_pol_late_temp
            if args.ab_val_kd_alpha is not None:
                cfg.ab_val_kd_alpha = args.ab_val_kd_alpha
            if args.ab_wm_kd_alpha is not None:
                cfg.ab_wm_kd_alpha = args.ab_wm_kd_alpha
            if args.ab_policy_temp is not None:
                cfg.ab_policy_temp = args.ab_policy_temp
            if args.ab_cp_temp is not None:
                cfg.ab_cp_temp = args.ab_cp_temp
            if args.ab_bd_policy is not None:
                cfg.ab_bd_policy = args.ab_bd_policy
            if args.ab_draw_cap_policy is not None:
                cfg.ab_draw_cap_policy = args.ab_draw_cap_policy
            if args.ab_min_ply is not None:
                cfg.ab_min_ply = args.ab_min_ply
            if args.ab_max_ply is not None:
                cfg.ab_max_ply = args.ab_max_ply
            if args.mcts_min_ply is not None:
                cfg.mcts_min_ply = args.mcts_min_ply
            if args.mcts_max_ply is not None:
                cfg.mcts_max_ply = args.mcts_max_ply
            if args.mcts_draw_keep_prob is not None:
                cfg.mcts_draw_keep_prob = args.mcts_draw_keep_prob
            if args.ab_draw_keep_prob is not None:
                cfg.ab_draw_keep_prob = args.ab_draw_keep_prob
            if args.contract is not None:
                if not args.contract.strip():
                    raise ValueError(
                        "--contract must be a non-empty path (omit --contract to inherit config, "
                        "or edit contract_path in YAML explicitly)."
                    )
                cfg.contract_path = args.contract.strip()
            if args.no_auto_profile:
                cfg.auto_profile = False
            if args.seed is not None:
                cfg.seed = args.seed
            manifest = run_build(cfg, dry_run=args.dry_run)
            if args.dry_run:
                print(format_profile_table(manifest["profile"]), file=sys.stderr)
                if manifest.get("contract_check") is not None:
                    print(format_contract_result(manifest["contract_check"]), file=sys.stderr)
                if manifest.get("violations"):
                    print("Dry-run violations:\n  - " + "\n  - ".join(manifest["violations"]), file=sys.stderr)
                print(json.dumps(manifest, indent=2, allow_nan=False))
                return 0 if manifest["pass"] else 2
            print(json.dumps(manifest, indent=2, allow_nan=False))
            return 0
        else:
            ds_dir = Path(args.dir)
            prev_audit_path = ds_dir / AUDIT_FILENAME
            if not prev_audit_path.is_file():
                raise DatasetAuditError(f"Missing required {AUDIT_FILENAME} in {ds_dir}; cannot verify dataset provenance.")
            prev = json.loads(prev_audit_path.read_text(encoding="utf-8"))
            if prev.get("pass") is not True:
                raise DatasetAuditError(f"Existing {prev_audit_path} has pass={prev.get('pass')!r} (not PASS).")
            shard_shas = prev.get("shard_sha256s")
            if not isinstance(shard_shas, dict) or not shard_shas:
                raise DatasetAuditError(
                    f"Existing {prev_audit_path} is missing non-empty 'shard_sha256s' digest manifest."
                )
            _, inv_perms = _build_d4_tables()
            excl = (
                load_all_excluded_keys(args.exclude_json, args.exclude_jsonl, inv_perms)
                if (args.exclude_json or args.exclude_jsonl)
                else None
            )
            res = audit_dataset_from_disk(
                ds_dir,
                expected_total_rows=int(prev["total_rows"]),
                max_row_deficit=0,
                policy_sum=int(prev.get("policy_sum", DEFAULT_POLICY_SUM)),
                exclude_keys=excl,
                expected_shard_sha256s=shard_shas,
            )
            print(json.dumps(res, indent=2))
            return 0 if res["pass"] else 2
    except (DatasetAuditError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR [DATASET]: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
