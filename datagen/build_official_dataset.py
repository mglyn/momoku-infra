#!/usr/bin/env python3
"""Official-Rapfi Aligned Dataset Builder & Independent Reload-From-Disk Auditor.

Implements the 9/9 ablation-verified dataset pipeline for 15x15 Freestyle Gomoku NNUE:
  1. NO global hard D4 deduplication (preserves natural opening/midgame visitation prior).
     Canonical D4 58-byte keys are used ONLY for deterministic b24 teacher lookup and
     zero-leakage held-out book exclusion across all 8 symmetries.
  2. Uniform soft teacher KD (`kd_alpha * b24(8-sym) + (1 - kd_alpha) * raw`), with NO
     85% hard one-hot mate spike.
  3. Official AB `dynamic_value_lambda` (`lam = lam0 * (1 - stage)`) + `WinrateModel(T=200)`
     with explicit, preset-controlled `ab_bd_policy` (`strict_empty` for 1:1 15M baseline
     parity vs `include_fallback_e` for single-variable ablations) and `ab_draw_cap_policy`
     (`keep` vs `drop_endgame` vs `drop_all`). Historical unversioned AB records default to v1.
  4. Exact MCTS/AB and ply-band quotas apportioned proportionally across buckets by real
     teacher-hit availability (eliminating hash-skew deficits and density distortion),
     with post-quantization per-source accounting and `min_source_frac` anti-drop guard.
  5. Immutable per-build workspace (`build_<id>`), atomic `.build.lock`, stage-then-publish
     overwrite safety (never deleting existing datasets before precheck & staged audit pass),
     recursive trainer-aligned file discovery, and mandatory reload-from-disk fail-closed
     `audit.json` (with 58-byte D4 zero-leakage recheck and per-shard SHA-256 digests).
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import errno
import gc
import glob
import gzip
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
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
import provenance as prov  # noqa: E402
from unify_dataset import (  # noqa: E402
    ON_BOARD_PACKED,
    canonicalize_boards_and_policies,
    d4_canonical_board_key_58,
    load_excluded_book_keys,
)

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE  # 225
PACKED_BYTES = (HW + 7) // 8  # 29
BOARD_KEY_BYTES = 2 * PACKED_BYTES  # 58
POL_SCALE = 60000
DEFAULT_POLICY_SUM = 30000
AUDIT_FILENAME = "audit.json"
MANIFEST_FILENAME = "manifest.json"
BUILD_LOCK_FILENAME = ".build.lock"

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
    # Historical ab_w1/ab_w2 shards omit `v` and `bd`; default to v1 unless record specifies `v`.
    default_version: int = 1


@dataclass
class OfficialBuildConfig:
    output_dir: str
    teacher_sources: list[TeacherSourceSpec]
    raw_mcts_sources: list[RawMctsSourceSpec]
    raw_ab_sources: list[RawAbSourceSpec]
    preset: str = "official_15m_baseline"
    exclude_json_books: list[str] = field(default_factory=list)
    exclude_jsonl_bench: list[str] = field(default_factory=list)
    temp_root: str = ""
    shard_prefix: str = "official_b"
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
    ab_cp_temp: float = 200.0
    ab_mate_thresh: int = 20000
    ab_bd_policy: str = "strict_empty"
    ab_draw_cap_policy: str = "keep"
    min_source_frac: float = 0.001
    max_row_deficit: int = 0
    require_source_manifests: bool = False
    require_clean_git: bool = True
    allow_preset_override: bool = False
    overwrite: bool = False
    keep_temp: bool = False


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
                mvs = obj.get("moves") or obj.get("move_list")
                if isinstance(mvs, list) and mvs:
                    pts: list[int] = []
                    for mv in mvs:
                        if isinstance(mv, str) and "," in mv:
                            x, y = map(int, mv.split(","))
                            pts.append(y * BOARD_SIZE + x)
                        elif isinstance(mv, (list, tuple)) and len(mv) == 2:
                            pts.append(int(mv[1]) * BOARD_SIZE + int(mv[0]))
                        elif isinstance(mv, int):
                            pts.append(mv)
                    if pts:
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
        return sorted(tdata_files)
    flat = sorted(str(p) for p in root.glob("*.npz") if p.is_file())
    return flat


def _validate_source_manifest(src_dir: str, expected_kind: str, preset_data: Mapping[str, Any]) -> None:
    mp = Path(src_dir) / prov.MANIFEST_FILENAME
    if not mp.is_file():
        raise DatasetAuditError(
            f"require_source_manifests=True but {mp} is missing (cannot verify source provenance)."
        )
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except Exception as exc:
        raise DatasetAuditError(f"Unreadable source manifest {mp}: {exc}") from exc
    if m.get("kind") != expected_kind:
        raise DatasetAuditError(
            f"Source manifest {mp} has kind={m.get('kind')!r}, expected {expected_kind!r}"
        )
    params = m.get("params") or {}
    if expected_kind == "mcts_selfplay":
        req = (preset_data.get("mcts") or {}).get("required_keys") or {}
        if not req:
            raise DatasetAuditError(
                f"Preset {preset_data.get('preset_name')!r} defines no mcts.required_keys for source manifest verification."
            )
        for k, expected in req.items():
            actual = params.get(k)
            if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isclose(
                    float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9
                ):
                    raise DatasetAuditError(
                        f"MCTS source {src_dir} drifted on {k}: manifest has {actual!r}, preset requires {expected!r}"
                    )
            elif actual != expected:
                raise DatasetAuditError(
                    f"MCTS source {src_dir} drifted on {k}: manifest has {actual!r}, preset requires {expected!r}"
                )
    elif expected_kind == "ab_datagen":
        ab_req = preset_data.get("ab") or {}
        if not ab_req:
            raise DatasetAuditError(
                f"Preset {preset_data.get('preset_name')!r} defines no ab contract for source manifest verification."
            )
        for k, expected in ab_req.items():
            actual = params.get(k)
            if isinstance(expected, (int, float)) and not isinstance(expected, bool):
                if isinstance(actual, bool) or not isinstance(actual, (int, float)) or not math.isclose(
                    float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9
                ):
                    raise DatasetAuditError(
                        f"AB source {src_dir} drifted on {k}: manifest has {actual!r}, preset requires {expected!r}"
                    )
            elif actual != expected:
                raise DatasetAuditError(
                    f"AB source {src_dir} drifted on {k}: manifest has {actual!r}, preset requires {expected!r}"
                )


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


def _pair_teacher_files(ts: TeacherSourceSpec) -> list[tuple[str, str, dict[str, Any] | None]]:
    """Pair (src_npz, teacher_npz, manifest_meta) strictly via verified manifest or matching filename."""
    src_files = sorted(glob.glob(os.path.join(ts.src_dir, "*.npz")))
    if not src_files:
        raise DatasetAuditError(f"Teacher source {ts.name!r} has 0 .npz files in {ts.src_dir}")
    if ts.mode != "paired_teacher":
        return [(sf, "", None) for sf in src_files]

    tea_files = sorted(glob.glob(os.path.join(ts.teacher_dir, "*.npz")))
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
            if prov.sha256_file(sf) != meta["input_sha256"]:
                raise DatasetAuditError(
                    f"Teacher source {ts.name!r}: src shard {sbase!r} SHA-256 differs from teacher manifest!"
                )
            if prov.sha256_file(cand) != meta["cache_sha256"]:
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


def validate_build_config(cfg: OfficialBuildConfig, *, repo_root: Path | None = None) -> tuple[dict[str, Any], str]:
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
    if not (0.0 <= cfg.kd_alpha <= 1.0):
        raise ValueError(f"kd_alpha must be in [0, 1], got {cfg.kd_alpha}")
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

    preset_data, _preset_path, preset_sha = prov.load_preset(cfg.preset, repo_root=repo_root)

    # Require non-empty dataset contract in preset (prevents selfplay-only presets from bypassing locks)
    ds_spec = preset_data.get("dataset")
    if not isinstance(ds_spec, Mapping) or not ds_spec:
        raise DatasetAuditError(
            f"Preset {cfg.preset!r} defines no 'dataset' section; refusing to build without a frozen dataset contract."
        )
    formula_keys = (
        "kd_alpha",
        "ab_cp_temp",
        "ab_mate_thresh",
        "ab_bd_policy",
        "ab_draw_cap_policy",
        "ply_lt55_frac",
        "ply_ge55_frac",
    )
    missing_contract = [fk for fk in formula_keys if fk not in ds_spec]
    if missing_contract:
        raise DatasetAuditError(
            f"Preset {cfg.preset!r} dataset section is missing required contract key(s): {', '.join(missing_contract)}"
        )
    formula_diffs: list[str] = []
    for fk in formula_keys:
        expected = ds_spec[fk]
        actual = getattr(cfg, fk)
        same = (
            math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9)
            if isinstance(expected, (int, float)) and not isinstance(expected, bool)
            else actual == expected
        )
        if not same:
            formula_diffs.append(f"{fk}: got {actual!r}, preset requires {expected!r}")
    if formula_diffs and not cfg.allow_preset_override:
        raise DatasetAuditError(
            f"Dataset formula drifted from preset {cfg.preset!r}:\n  - "
            + "\n  - ".join(formula_diffs)
            + "\nSet allow_preset_override=true explicitly for an intentional single-variable ablation."
        )
    if cfg.allow_preset_override and len(formula_diffs) > 1:
        non_ply = [d for d in formula_diffs if not d.startswith(("ply_lt55_frac:", "ply_ge55_frac:"))]
        has_ply = len(non_ply) < len(formula_diffs)
        logical_count = len(non_ply) + (1 if has_ply else 0)
        if logical_count > 1:
            raise DatasetAuditError(
                f"allow_preset_override permits at most 1 logical formula override at a time, got {logical_count}:\n  - "
                + "\n  - ".join(formula_diffs)
            )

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
        if cfg.require_source_manifests:
            _validate_source_manifest(ms.src_dir, "mcts_selfplay", preset_data)
        protected_dirs.append(ms.src_dir)

    seen_ab: set[str] = set()
    for ab in cfg.raw_ab_sources:
        if not ab.name or ab.name in seen_ab:
            raise ValueError(f"Duplicate or empty AB source name: {ab.name!r}")
        seen_ab.add(ab.name)
        if not os.path.isdir(ab.src_dir):
            raise FileNotFoundError(f"AB source {ab.name!r} src_dir not found: {ab.src_dir}")
        if cfg.require_source_manifests:
            _validate_source_manifest(ab.src_dir, "ab_datagen", preset_data)
        protected_dirs.append(ab.src_dir)

    _check_no_dir_overlap(protected_dirs, cfg.output_dir)
    if cfg.temp_root:
        _check_no_dir_overlap(protected_dirs + [cfg.output_dir], cfg.temp_root)

    return preset_data, preset_sha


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


def _preflight_inputs_and_output_dir(cfg: OfficialBuildConfig, out_dir: Path) -> None:
    """Validate all input files/pairings and output-directory cleanliness BEFORE touching any existing output."""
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
            if not glob.glob(os.path.join(ab.src_dir, "*.jsonl.gz")):
                raise DatasetAuditError(f"AB source {ab.name!r} has 0 .jsonl.gz files in {ab.src_dir}")

    # 4. Output directory safety: forbid nested/foreign data shards even under overwrite=True!
    if out_dir.exists():
        managed_top = _managed_top_level_shards(out_dir, cfg.shard_prefix)
        if cfg.overwrite:
            foreign = prov.find_existing_data_shards(out_dir, ignore_paths=managed_top)
            if foreign:
                raise DatasetAuditError(
                    f"Refusing overwrite into {out_dir}: foreign or nested data shards exist "
                    f"({', '.join(foreign[:4])}). Mix9 trainer loads .npz recursively; use a clean directory."
                )
        else:
            existing = prov.find_existing_data_shards(out_dir)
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


def _phase1_index_teachers(cfg: OfficialBuildConfig, work_dir: Path, inv_perms: np.ndarray) -> dict[str, Any]:
    t0 = time.time()
    tea_fhs = [open(work_dir / f"tea_b{b:02d}.bin", "wb") for b in range(cfg.num_buckets)]
    per_source: dict[str, int] = {}
    total = 0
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
                bn_chk = bn.copy()
                bn_chk[:, 0, :] = ON_BOARD_PACKED
                valid = valid_board_mask(bn_chk) & valid_wld_mask(wld)
                if not np.all(valid):
                    bn_chk, wld, pol = bn_chk[valid], wld[valid], pol[valid]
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
    return {"total_indexed": total, "per_source": per_source, "elapsed_s": round(time.time() - t0, 2)}


def _phase2a_ingest_mcts(
    cfg: OfficialBuildConfig, work_dir: Path, excl: set[bytes], inv_perms: np.ndarray
) -> dict[str, Any]:
    t0 = time.time()
    fhs = [open(work_dir / f"raw_mcts_b{b:02d}.bin", "wb") for b in range(cfg.num_buckets)]
    total_raw = 0
    total_kept = 0
    total_excl = 0
    per_source_in: dict[str, int] = {}
    try:
        for src_id, ms in enumerate(cfg.raw_mcts_sources):
            files = discover_mcts_train_npz_files(ms.src_dir)
            if not files:
                raise DatasetAuditError(f"MCTS source {ms.name!r} has 0 train .npz files under {ms.src_dir}")
            d_kept = 0
            for sf in files:
                with np.load(sf) as z:
                    bn = z["binaryInputNCHWPacked"][:, :3, :].astype(np.uint8, copy=False)
                    wld = z["globalTargetsNC"][:, 16:19].astype(np.float32, copy=False)
                    pol = z["policyTargetsNCMove"][:, 0, :HW].astype(np.float32, copy=False)
                total_raw += len(bn)
                bn_chk = bn.copy()
                bn_chk[:, 0, :] = ON_BOARD_PACKED
                valid = valid_board_mask(bn_chk) & valid_wld_mask(wld)
                if not np.all(valid):
                    bn_chk, wld, pol = bn_chk[valid], wld[valid], pol[valid]
                if len(bn_chk) == 0:
                    continue
                cb, cp, stones, _ = canonicalize_boards_and_policies(bn_chk, pol, inv_perms)
                raw_bytes = np.ascontiguousarray(cb).reshape(len(cb), BOARD_KEY_BYTES)
                keep = np.fromiter((raw_bytes[i].tobytes() not in excl for i in range(len(cb))), dtype=bool, count=len(cb))
                n_ex = int((~keep).sum())
                total_excl += n_ex
                if n_ex:
                    cb, cp, stones, wld = cb[keep], cp[keep], stones[keep], wld[keep]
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
        "per_source_in": per_source_in,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _phase2b_ingest_ab(
    cfg: OfficialBuildConfig, work_dir: Path, excl: set[bytes], perms: np.ndarray, inv_perms: np.ndarray
) -> dict[str, Any]:
    t0 = time.time()
    fhs = [open(work_dir / f"raw_ab_b{b:02d}.bin", "wb") for b in range(cfg.num_buckets)]
    total_games = 0
    total_plies = 0
    total_kept = 0
    total_excl = 0
    dropped_draw_cap = 0
    per_source_in: dict[str, int] = {}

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
            files = sorted(glob.glob(os.path.join(ab.src_dir, "*.jsonl.gz")))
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
                        mvs = g.get("mv")
                        scs = g.get("sc")
                        dps = g.get("dp") or []
                        op = int(g.get("op", 0))
                        w = g.get("w")
                        if not mvs or not scs or len(mvs) != op + len(scs) or w not in ("B", "W", "D"):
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
                            parts = sq.split(",")
                            x, y = int(parts[0]), int(parts[1])
                            cell = y * BOARD_SIZE + x
                            if not (0 <= cell < HW) or cell in seen:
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
                            if ply < 3 or ply >= HW:
                                continue
                            if cfg.ab_draw_cap_policy == "drop_endgame" and end_reason == "draw_cap" and ply >= 55:
                                dropped_draw_cap += 1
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
        "per_source_in": per_source_in,
        "elapsed_s": round(time.time() - t0, 2),
    }


def _count_bucket_teacher_hits(cfg: OfficialBuildConfig, work_dir: Path) -> tuple[list[int], list[int], list[int], list[int]]:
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
    cfg: OfficialBuildConfig, work_dir: Path, stage_out_dir: Path
) -> dict[str, Any]:
    t0 = time.time()
    stage_out_dir.mkdir(parents=True, exist_ok=True)
    n_out_shards = max(1, math.ceil(cfg.total_rows / cfg.shard_size))
    shard_tmp_dir = work_dir / "out_shards"
    shard_tmp_dir.mkdir(parents=True, exist_ok=True)
    shard_fhs = [open(shard_tmp_dir / f"s_{s:04d}.bin", "wb") for s in range(n_out_shards)]

    rng = np.random.default_rng(cfg.seed)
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
                qpols = np.empty((n, HW), dtype=np.int16)
                keep = np.ones(n, dtype=bool)
                for i in range(n):
                    q, ok = quantize_policy_largest_remainder(pols_f32[i], occ[i], cfg.policy_sum)
                    if ok:
                        qpols[i] = q
                    else:
                        keep[i] = False
                n_bad = int((~keep).sum())
                if n_bad:
                    stats["dropped_bad_qpol"] += n_bad
                    boards, stms, plys, src_ids, wlds, qpols = (
                        boards[keep], stms[keep], plys[keep], src_ids[keep], wlds[keep], qpols[keep]
                    )
                    n = len(boards)
                    if n == 0:
                        return keep
                rec = np.empty(n, dtype=OUT_ROW_DTYPE)
                rec["board"] = boards
                rec["stm"] = stms
                rec["ply"] = plys
                rec["src_kind"] = src_kind
                rec["src_id"] = src_ids
                rec["wld"] = wlds
                rec["qpol"] = qpols
                dests = rng.integers(0, n_out_shards, size=n)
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
                        wld = cfg.kd_alpha * bw + (1.0 - cfg.kd_alpha) * mw
                        wld /= np.maximum(wld.sum(axis=1, keepdims=True), 1e-12)
                        bp = tea_pol[ti].astype(np.float32) * (1.0 / POL_SCALE)
                        mp = m_arr["pol_u16"][sl].astype(np.float32) * (1.0 / POL_SCALE)
                        pol = cfg.kd_alpha * bp + (1.0 - cfg.kd_alpha) * mp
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
                        wld = cfg.kd_alpha * bw + (1.0 - cfg.kd_alpha) * aw
                        wld /= np.maximum(wld.sum(axis=1, keepdims=True), 1e-12)
                        pol = tea_pol[ti].astype(np.float32) * (1.0 / POL_SCALE)
                        wmc = a_arr["win_mate_cell"][sl]
                        has_wm = wmc < HW
                        if np.any(has_wm):
                            idx_wm = np.nonzero(has_wm)[0]
                            pol[idx_wm] *= cfg.kd_alpha
                            pol[idx_wm, wmc[idx_wm]] += 1.0 - cfg.kd_alpha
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
            gc.collect()
    finally:
        for fh in shard_fhs:
            fh.close()

    # Phase 4: shuffle each shard & write compressed .npz files into stage_out_dir
    shard_sha256s: dict[str, str] = {}
    written_rows = 0
    for s in range(n_out_shards):
        p_bin = shard_tmp_dir / f"s_{s:04d}.bin"
        arr = np.fromfile(p_bin, dtype=OUT_ROW_DTYPE)
        if len(arr) == 0:
            p_bin.unlink(missing_ok=True)
            continue
        perm = rng.permutation(len(arr))
        arr = arr[perm]
        n = len(arr)
        bn = np.empty((n, 3, PACKED_BYTES), dtype=np.uint8)
        bn[:, 0, :] = ON_BOARD_PACKED
        bn[:, 1:3, :] = arr["board"]
        gi = arr["stm"].reshape(n, 1).astype(np.int8)
        gt = np.zeros((n, 27), dtype=np.float32)
        for slot in (0, 4, 8, 12, 16):
            gt[:, slot:slot + 3] = arr["wld"]
        pt = np.zeros((n, 1, HW + 1), dtype=np.int16)
        pt[:, 0, :HW] = arr["qpol"]
        shard_name = f"{cfg.shard_prefix}_{s:04d}.npz"
        shard_path = stage_out_dir / shard_name
        if shard_path.parent.resolve() != stage_out_dir.resolve():
            raise DatasetAuditError(f"Shard path escaped staging directory: {shard_path}")
        np.savez_compressed(
            shard_path,
            binaryInputNCHWPacked=bn,
            globalInputNC=gi,
            globalTargetsNC=gt,
            policyTargetsNCMove=pt,
        )
        shard_sha256s[shard_name] = prov.sha256_file(shard_path)
        written_rows += n
        p_bin.unlink(missing_ok=True)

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
        "elapsed_s": round(time.time() - t0, 2),
    }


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
    wld_sum = np.zeros(3, dtype=np.float64)
    ply_hist = np.zeros(226, dtype=np.int64)
    actual_shas: dict[str, str] = {}

    for sp, rel_name in zip(npz_files, rel_names):
        sha = prov.sha256_file(sp)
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

        vb = valid_board_mask(bn)
        vw = valid_wld_mask(gt)
        bad_board_rows += int((~vb).sum())
        bad_wld_rows += int((~vw).sum())

        wld_sum += gt.sum(axis=0, dtype=np.float64)
        wld_s = gt.sum(axis=1)
        bad_wld_rows += int((np.abs(wld_s - 1.0) > 1e-3).sum())
        if not np.allclose(gt_all[:, 0:3], gt, atol=1e-6):
            bad_wld_rows += int((np.abs(gt_all[:, 0:3] - gt).max(axis=1) > 1e-6).sum())

        unp = np.unpackbits(bn[:, 1:3, :], axis=2, bitorder="big")[:, :, :HW]
        occ = (unp[:, 0, :] | unp[:, 1, :]).astype(bool)
        stones = occ.sum(axis=1)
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

    if total_rows < expected_total_rows - max_row_deficit or total_rows > expected_total_rows:
        violations.append(
            f"Total row count {total_rows:,d} outside allowed [{expected_total_rows - max_row_deficit:,d}, {expected_total_rows:,d}]"
        )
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
    ply_ge55_frac = ply_ge55 / max(total_rows, 1)
    ply_ge80_frac = ply_ge80 / max(total_rows, 1)
    ply_ge95_frac = ply_ge95 / max(total_rows, 1)

    if expected_ply_ge55_frac is not None and abs(ply_ge55_frac - expected_ply_ge55_frac) > ply_ge55_tol:
        violations.append(
            f"On-disk ply>=55 frac {ply_ge55_frac:.5f} differs from expected {expected_ply_ge55_frac:.5f} (tol={ply_ge55_tol})"
        )
    if max_ply_ge80_frac is not None and ply_ge80_frac > max_ply_ge80_frac:
        violations.append(f"On-disk ply>=80 frac {ply_ge80_frac:.5f} exceeds cap {max_ply_ge80_frac:.5f}")
    if max_ply_ge95_frac is not None and ply_ge95_frac > max_ply_ge95_frac:
        violations.append(f"On-disk ply>=95 frac {ply_ge95_frac:.5f} exceeds cap {max_ply_ge95_frac:.5f}")
    if (
        max_draw_cap_ge80_frac is not None
        and ab_ge80_draw_cap_frac is not None
        and ab_ge80_draw_cap_frac > max_draw_cap_ge80_frac
    ):
        violations.append(
            f"AB ply>=80 draw_cap frac {ab_ge80_draw_cap_frac:.5f} exceeds cap {max_draw_cap_ge80_frac:.5f}"
        )

    def _check_source_floor(label: str, counts: Mapping[str, int] | None) -> None:
        if not counts or min_source_frac <= 0.0:
            return
        tot = sum(counts.values())
        if tot <= 0:
            return
        for name, cnt in counts.items():
            frac = cnt / tot
            if frac < min_source_frac:
                violations.append(
                    f"{label} source {name!r} has only {cnt:,d}/{tot:,d} rows ({frac:.5f} < min_source_frac={min_source_frac})"
                )

    _check_source_floor("MCTS", mcts_per_source_kept)
    _check_source_floor("AB", ab_per_source_kept)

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
        for src_npz in stage_npzs:
            dst_stage = pub_stage / src_npz.name
            shutil.copy2(str(src_npz), str(dst_stage))
            if prov.sha256_file(dst_stage) != expected_shas[src_npz.name]:
                raise DatasetAuditError(f"Target-FS staging SHA-256 mismatch for {src_npz.name}")
            staged_names.append(src_npz.name)

        prov._atomic_write_json(pub_stage / AUDIT_FILENAME, audit_payload)
        prov._atomic_write_json(pub_stage / MANIFEST_FILENAME, manifest_payload)
        staged_names.extend([AUDIT_FILENAME, MANIFEST_FILENAME])

        # 2. Move old managed files into same-FS backup directory (reversible via os.replace)
        if overwrite:
            old_managed = _managed_top_level_shards(out_dir, shard_prefix)
            for meta_name in (AUDIT_FILENAME, MANIFEST_FILENAME):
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
        for p in reversed(moved_in):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass
        for orig_p, bak_p in reversed(backed_up):
            try:
                if bak_p.exists():
                    os.replace(bak_p, orig_p)
            except OSError as exc:
                rollback_failed.append((orig_p.name, str(exc)))
        if rollback_failed:
            print(
                f"ERROR [DATASET]: Publish rollback failed for {rollback_failed}; "
                f"unrecovered backups preserved in {pub_backup}",
                file=sys.stderr,
            )
        raise
    finally:
        shutil.rmtree(pub_stage, ignore_errors=True)
        if publish_ok or not rollback_failed:
            shutil.rmtree(pub_backup, ignore_errors=True)


def run_build(cfg: OfficialBuildConfig, *, repo_root: Path | None = None) -> dict[str, Any]:
    t_all = time.time()
    self_test_d4()
    preset_data, preset_sha = validate_build_config(cfg, repo_root=repo_root)
    git_info = prov.git_provenance(repo_root=repo_root, require_clean=cfg.require_clean_git)

    out_dir = Path(cfg.output_dir)
    # Pre-check inputs & output directory BEFORE acquiring lock or mutating any existing shards
    _preflight_inputs_and_output_dir(cfg, out_dir)

    build_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:8]}"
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
            p34 = _phase3_and_4_blend_and_write(cfg, work_dir, stage_out_dir)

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
            audit["preset_name"] = str(preset_data["preset_name"])
            audit["preset_sha256"] = preset_sha
            audit["git"] = git_info

            manifest = {
                "schema_version": 1,
                "build_id": build_id,
                "preset_name": str(preset_data["preset_name"]),
                "preset_sha256": preset_sha,
                "git": git_info,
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

            _publish_staged_with_rollback(
                stage_out_dir,
                out_dir,
                build_id=build_id,
                shard_prefix=cfg.shard_prefix,
                expected_shas=p34["shard_sha256s"],
                audit_payload=audit,
                manifest_payload=manifest,
                overwrite=cfg.overwrite,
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


def load_build_config(path: str | Path, *, repo_root: Path | None = None) -> OfficialBuildConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Build config {path} must be a YAML/JSON mapping")
    preset_name = str(raw.get("preset", "official_15m_baseline"))
    preset_data, _, _ = prov.load_preset(preset_name, repo_root=repo_root)
    ds_defaults = dict(preset_data.get("dataset") or {})

    def _get(key: str, fallback: Any) -> Any:
        if key in raw:
            return raw[key]
        if key in ds_defaults:
            return ds_defaults[key]
        return fallback

    teacher_sources = [TeacherSourceSpec(**item) for item in (raw.get("teacher_sources") or [])]
    raw_mcts_sources = [RawMctsSourceSpec(**item) for item in (raw.get("raw_mcts_sources") or [])]
    raw_ab_sources = [RawAbSourceSpec(**item) for item in (raw.get("raw_ab_sources") or [])]

    return OfficialBuildConfig(
        output_dir=str(raw["output_dir"]),
        teacher_sources=teacher_sources,
        raw_mcts_sources=raw_mcts_sources,
        raw_ab_sources=raw_ab_sources,
        preset=preset_name,
        exclude_json_books=list(raw.get("exclude_json_books") or []),
        exclude_jsonl_bench=list(raw.get("exclude_jsonl_bench") or []),
        temp_root=str(raw.get("temp_root", "")),
        shard_prefix=str(raw.get("shard_prefix", "official_b")),
        shard_size=int(_get("shard_size", 50000)),
        num_buckets=int(raw.get("num_buckets", 16)),
        policy_sum=int(raw.get("policy_sum", DEFAULT_POLICY_SUM)),
        seed=int(_get("seed", 42)),
        total_rows=int(_get("total_rows", 15_000_000)),
        mcts_rows=int(_get("mcts_rows", 7_500_000)),
        ab_rows=int(_get("ab_rows", 7_500_000)),
        ply_lt55_frac=float(_get("ply_lt55_frac", 0.89)),
        ply_ge55_frac=float(_get("ply_ge55_frac", 0.11)),
        max_ply_ge80_frac=raw.get("max_ply_ge80_frac"),
        max_ply_ge95_frac=raw.get("max_ply_ge95_frac"),
        max_draw_cap_ge80_frac=raw.get("max_draw_cap_ge80_frac"),
        kd_alpha=float(_get("kd_alpha", 0.75)),
        ab_cp_temp=float(_get("ab_cp_temp", 200.0)),
        ab_mate_thresh=int(_get("ab_mate_thresh", 20000)),
        ab_bd_policy=str(_get("ab_bd_policy", "strict_empty")),
        ab_draw_cap_policy=str(_get("ab_draw_cap_policy", "keep")),
        min_source_frac=float(raw.get("min_source_frac", 0.001)),
        max_row_deficit=int(raw.get("max_row_deficit", 0)),
        require_source_manifests=_strict_bool(raw, "require_source_manifests", False),
        require_clean_git=_strict_bool(raw, "require_clean_git", True),
        allow_preset_override=_strict_bool(raw, "allow_preset_override", False),
        overwrite=_strict_bool(raw, "overwrite", False),
        keep_temp=_strict_bool(raw, "keep_temp", False),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Official-Rapfi aligned dataset builder & disk-reload auditor")
    sub = ap.add_subparsers(dest="cmd", required=True)

    bp = sub.add_parser("build", help="Build and fail-closed audit an official dataset from a YAML/JSON config")
    bp.add_argument("--config", required=True, help="Path to build config YAML/JSON")
    bp.add_argument("--allow-dirty", action="store_true", default=False)
    bp.add_argument("--overwrite", action="store_true", default=False)

    ap_aud = sub.add_parser("audit", help="Re-run independent reload-from-disk audit on an existing dataset dir")
    ap_aud.add_argument("--dir", required=True, help="Dataset directory containing .npz shards and audit.json")
    ap_aud.add_argument("--exclude-json", nargs="*", default=[])
    ap_aud.add_argument("--exclude-jsonl", nargs="*", default=[])

    args = ap.parse_args(argv)
    try:
        if args.cmd == "build":
            cfg = load_build_config(args.config)
            if args.allow_dirty:
                cfg.require_clean_git = False
            if args.overwrite:
                cfg.overwrite = True
            manifest = run_build(cfg)
            print(json.dumps(manifest, indent=2))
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
    except (DatasetAuditError, prov.ProvenanceError, FileExistsError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR [DATASET]: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
