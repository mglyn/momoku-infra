#!/usr/bin/env python3
"""Unified Dataset Cleaning & Harmonization Pipeline (`datagen/unify_dataset.py`).

Harmonizes heterogeneous Momoku / KataGomo 15x15 Freestyle `.npz` training sources
(`mcts`, `ab_fast`, `ab_legacy_relabel`, `preblended`) into a single deduplicated,
leakage-free, audited dataset directly consumable by `GpuKatagoTensorDataset` and
`BatchedKatagoNumpyDataset`.

Key guarantees:
  1. Source-aware value & policy harmonization (100% vectorized NumPy):
     - `mcts`: exact mate (`|W-L| >= 0.985`) -> `0.15*b24 + 0.85*search`,
       normal -> `0.60*b24 + 0.40*search`; policy -> `0.70*b24 + 0.30*search`.
     - `ab_fast`: exact AB mate (`exact==1 & |ab_sc|>=20000`) -> `0.85*AB_one_hot + 0.15*b24`
       AND winning-mate-only policy injection `(1-w)*b24 + w*one_hot(ab_move)` when
       `ab_sc >= +20000` and explicit `ab_move`/`ab_best_move` is legal/empty (never
       reading `ab_pt`, which is the boolean perturbed flag, and never injecting on
       losing mates);
       exact AB non-mate -> `0.65*b24 + 0.25*AB_cp_wld(T=260) + 0.10*game_outcome`;
       non-exact/perturbed -> `0.85*b24 + 0.15*game_outcome`.
     - `ab_legacy_relabel`: recovers legacy AB forced mates via `raw_ab_dir` exact lookup
       with optional calibrated heuristic fallback (`legacy_heuristic_fallback=True`,
       defaults `legacy_mate_margin=0.95`, `legacy_mate_min_wl=0.95`,
       `legacy_mate_max_draw=0.05`) to `0.85*sign_mate + 0.15*b24` instead of double-blend
       dilution, and applies single-stage `legacy_val_kd_alpha` (default 0.40) on non-mates.
     - `preblended`: preserves harmonized targets for pure dedup/filter/audit passes.
     - Streaming `teacher_mode="paired_shard"` (default) pairs `(src_shard, teacher_shard)`
       in O(shard_size) RAM supporting `teacher_val`/`teacher_wld`, `float16`/`float32`
       `teacher_pol`, and standard KataGomo `.npz` shards; opt-in `teacher_mode="content_index"`
       supports out-of-order/renamed teacher caches.
  2. Memory-bounded two-pass hash-partitioned global D4 canonical deduplication:
     - Compact 552 B/row `BUCKET_DTYPE` (`uint16` policy scaled to `60000`).
     - Pass 1 parallelizes across shards via `ProcessPoolExecutor`, harmonizes targets,
       excludes held-out opening books across all 8 D4 symmetries, optionally filters
       long-draw endgame tails (`drop_long_draw_min_stones=0` disabled by default because
       conditional target filtering introduces `P(Draw | stones > N) -> 0` draw-prior shift;
       enable `> 0` only for intentional ablations), canonicalizes D4 board+policy frames,
       and routes records by vectorized 64-bit mixing of the exact 58-byte canonical board
       `(canon_own, canon_opp)`.
     - Pass 2 deduplicates each bucket in bounded RAM by exact 58-byte canonical board key,
       with chunked (`SINGLETON_CHUNK_ROWS=65536`) vectorized singleton fast-path + exact-mate
       priority merging (never letting non-mates dilute proven mates), mate-sign conflict
       accounting, optional stabilizer orbit averaging, deterministic shuffling, and
       largest-remainder `int16` quantization summing to `policy_sum` (default `30000`).
  3. Single-pass pre-write validation (including zero-leakage check inside workers) &
     comprehensive `manifest.json` audit report.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import gzip
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from typing import Any

import numpy as np

try:
    import yaml
except ImportError:  # pragma: no cover - optional when using JSON configs
    yaml = None

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLEAN_NPZ_DIR = str(_REPO_ROOT / "katagomo" / "scripts")
_DATAGEN_DIR = str(_REPO_ROOT / "datagen")
for _p in (_CLEAN_NPZ_DIR, _DATAGEN_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from clean_npz import (  # noqa: E402
    _build_d4_tables,
    _check_no_dir_overlap,
    d4_canonical_key_and_sym_from_packed,
    quantize_policy_largest_remainder,
    sanitize_policy_row,
    stabilizer_average_policy,
    unpack_own_opp,
    valid_board_mask,
    valid_wld_mask,
    validate_npz_shard_schema,
)
from blend_teacher_npz import (  # noqa: E402
    TeacherContentIndex,
    _list_npz_files_literal,
    file_sha256,
)
from relabel_ab_to_npz import (  # noqa: E402
    extract_game_bound_array,
    is_trusted_exact_ab,
    pack_board_row,
    sigmoid,
)

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
PACKED_BYTES = (HW + 7) // 8  # 29
BOARD_KEY_BYTES = 2 * PACKED_BYTES  # 58
ON_BOARD_PACKED = np.packbits(np.ones(HW, dtype=np.uint8), bitorder="big")
BUCKET_POL_SCALE = 60000  # uint16 [0, 60000], 2x finer than final int16 sum=30000
SINGLETON_CHUNK_ROWS = 65536  # Pass-2 singleton chunk size to keep peak RAM < 600 MB/worker

_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint16)
_ROW_COORDS = (np.arange(HW, dtype=np.int32) // BOARD_SIZE).astype(np.float32)
_COL_COORDS = (np.arange(HW, dtype=np.int32) % BOARD_SIZE).astype(np.float32)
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

SOURCE_KIND_TO_ID = {
    "mcts": 0,
    "ab_fast": 1,
    "ab_legacy_relabel": 2,
    "preblended": 3,
}
ID_TO_SOURCE_KIND = {v: k for k, v in SOURCE_KIND_TO_ID.items()}

DEFAULT_SOURCE_PRIORITY = {
    "ab_fast": 30,
    "ab_legacy_relabel": 20,
    "mcts": 10,
    "preblended": 5,
}

BUCKET_DTYPE = np.dtype(
    [
        ("board", np.uint8, (2, PACKED_BYTES)),  # 58 B canonical own + opp
        ("stm", np.int8),                        # 1 B in {-1, 0, 1}
        ("is_mate", np.uint8),                   # 1 B (0 or 1)
        ("mate_sign", np.int8),                  # 1 B (-1, 0, +1)
        ("source_kind", np.uint8),               # 1 B (0..3)
        ("source_id", np.uint16),                # 2 B
        ("priority", np.int16),                  # 2 B
        ("row_seq", np.uint64),                  # 8 B deterministic tie-break
        ("weight", np.float32),                  # 4 B
        ("td0", np.float32, (3,)),               # 12 B
        ("wld", np.float32, (3,)),               # 12 B
        ("pol_u16", np.uint16, (HW,)),           # 450 B uint16 scaled to [0, 60000]
    ]
)  # Total = 552 bytes/row

_HIST_BINS = 10000
_MAX_ENTROPY = math.log(float(HW))


@dataclass
class SourceSpec:
    name: str
    kind: str
    src_dir: str
    teacher_dir: str = ""
    teacher_manifest: str = ""
    teacher_mode: str = "paired_shard"  # "paired_shard" (O(shard) RAM) or "content_index"
    meta_npz: str = ""
    raw_ab_dir: str = ""
    weight: float = 1.0
    priority: int | None = None
    # Per-source harmonization parameters (None -> inherit from UnifyConfig)
    val_kd_alpha: float | None = None
    mate_val_kd_alpha: float | None = None
    pol_kd_alpha: float | None = None
    mate_margin_thresh: float | None = None
    ab_cp_temp: float | None = None
    ab_mate_score_thresh: int | None = None
    mate_pol_ab_weight: float | None = None
    legacy_mate_margin: float | None = None
    legacy_mate_min_wl: float | None = None
    legacy_mate_max_draw: float | None = None
    legacy_val_kd_alpha: float | None = None
    legacy_pol_kd_alpha: float | None = None
    legacy_heuristic_fallback: bool | None = None
    preblended_mate_margin: float | None = None
    conflict_tol: float = 1e-3


@dataclass
class UnifyConfig:
    output_dir: str
    sources: list[SourceSpec]
    exclude_books: list[str] = field(default_factory=list)
    temp_dir: str = ""
    shard_size: int = 50000
    num_buckets: int = 16
    seed: int = 42
    workers: int = 1
    policy_sum: int = 30000
    stabilizer_avg: bool = True
    # Disabled (0) by default: conditional filtering (> 0) induces P(Draw | stones > N) -> 0
    # draw-prior shift and should only be enabled intentionally for ablations.
    drop_long_draw_min_stones: int = 0
    drop_long_draw_max_margin: float = 0.15
    overwrite: bool = False
    # Global harmonization defaults
    val_kd_alpha: float = 0.60
    mate_val_kd_alpha: float = 0.15
    pol_kd_alpha: float = 0.70
    mate_margin_thresh: float = 0.985
    ab_cp_temp: float = 260.0
    ab_mate_score_thresh: int = 20000
    mate_pol_ab_weight: float = 0.50
    legacy_mate_margin: float = 0.95
    legacy_mate_min_wl: float = 0.95
    legacy_mate_max_draw: float = 0.05
    legacy_val_kd_alpha: float = 0.40
    legacy_pol_kd_alpha: float = 0.70
    legacy_heuristic_fallback: bool = True
    preblended_mate_margin: float = 0.985


def _resolve_param(src_val: Any, cfg_val: Any) -> Any:
    return cfg_val if src_val is None else src_val


def _validate_unit_interval(name: str, val: float) -> None:
    if not (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
        and 0.0 <= float(val) <= 1.0
    ):
        raise ValueError(f"{name} must be finite in [0, 1], got {val!r}")


def validate_config(cfg: UnifyConfig) -> None:
    if not cfg.output_dir:
        raise ValueError("output_dir must be non-empty")
    if not cfg.sources:
        raise ValueError("At least one source must be specified")
    if cfg.shard_size <= 0:
        raise ValueError(f"shard_size must be > 0, got {cfg.shard_size}")
    if cfg.num_buckets <= 0:
        raise ValueError(f"num_buckets must be > 0, got {cfg.num_buckets}")
    if cfg.workers <= 0:
        raise ValueError(f"workers must be > 0, got {cfg.workers}")
    if isinstance(cfg.policy_sum, bool) or not isinstance(cfg.policy_sum, int) or not (1 <= cfg.policy_sum <= 32767):
        raise ValueError(f"policy_sum must be an int in [1, 32767], got {cfg.policy_sum!r}")
    if cfg.drop_long_draw_min_stones < 0:
        raise ValueError(f"drop_long_draw_min_stones must be >= 0, got {cfg.drop_long_draw_min_stones}")
    if not (math.isfinite(cfg.drop_long_draw_max_margin) and 0.0 <= cfg.drop_long_draw_max_margin <= 1.0):
        raise ValueError(f"drop_long_draw_max_margin must be in [0, 1], got {cfg.drop_long_draw_max_margin}")
    for nm, val in (
        ("val_kd_alpha", cfg.val_kd_alpha),
        ("mate_val_kd_alpha", cfg.mate_val_kd_alpha),
        ("pol_kd_alpha", cfg.pol_kd_alpha),
        ("mate_margin_thresh", cfg.mate_margin_thresh),
        ("mate_pol_ab_weight", cfg.mate_pol_ab_weight),
        ("legacy_mate_margin", cfg.legacy_mate_margin),
        ("legacy_mate_min_wl", cfg.legacy_mate_min_wl),
        ("legacy_mate_max_draw", cfg.legacy_mate_max_draw),
        ("legacy_val_kd_alpha", cfg.legacy_val_kd_alpha),
        ("legacy_pol_kd_alpha", cfg.legacy_pol_kd_alpha),
        ("preblended_mate_margin", cfg.preblended_mate_margin),
    ):
        _validate_unit_interval(nm, val)
    if not (math.isfinite(cfg.ab_cp_temp) and cfg.ab_cp_temp > 0.0):
        raise ValueError(f"ab_cp_temp must be finite and > 0, got {cfg.ab_cp_temp}")
    if cfg.ab_mate_score_thresh <= 0:
        raise ValueError(f"ab_mate_score_thresh must be > 0, got {cfg.ab_mate_score_thresh}")

    seen_names: set[str] = set()
    protected_dirs: list[str] = []
    protected_files: list[str] = []

    def _register_protected(path: str) -> None:
        if os.path.isdir(path):
            protected_dirs.append(path)
        else:
            protected_files.append(path)

    for src in cfg.sources:
        if not src.name or src.name in seen_names:
            raise ValueError(f"Duplicate or empty source name: {src.name!r}")
        seen_names.add(src.name)
        if src.kind not in SOURCE_KIND_TO_ID:
            raise ValueError(f"Unknown source kind {src.kind!r} for source {src.name!r}")
        if src.teacher_mode not in ("paired_shard", "content_index"):
            raise ValueError(
                f"Source {src.name!r} teacher_mode must be 'paired_shard' or 'content_index', got {src.teacher_mode!r}"
            )
        if not (math.isfinite(src.weight) and src.weight > 0.0):
            raise ValueError(f"Source {src.name!r} weight must be finite and > 0, got {src.weight}")
        if not src.src_dir or not os.path.exists(src.src_dir):
            raise FileNotFoundError(f"Source {src.name!r} src_dir not found: {src.src_dir!r}")
        _register_protected(src.src_dir)
        if src.kind in ("mcts", "ab_legacy_relabel"):
            if not src.teacher_dir or not os.path.exists(src.teacher_dir):
                raise FileNotFoundError(
                    f"Source {src.name!r} ({src.kind}) requires existing teacher_dir: {src.teacher_dir!r}"
                )
            _register_protected(src.teacher_dir)
            if src.teacher_manifest:
                if not os.path.isfile(src.teacher_manifest):
                    raise FileNotFoundError(
                        f"Source {src.name!r} teacher_manifest not found: {src.teacher_manifest!r}"
                    )
                _register_protected(src.teacher_manifest)
        if src.meta_npz:
            if not os.path.exists(src.meta_npz):
                raise FileNotFoundError(f"Source {src.name!r} meta_npz not found: {src.meta_npz!r}")
            _register_protected(src.meta_npz)
        if src.raw_ab_dir:
            if not os.path.exists(src.raw_ab_dir):
                raise FileNotFoundError(f"Source {src.name!r} raw_ab_dir not found: {src.raw_ab_dir!r}")
            _register_protected(src.raw_ab_dir)
        for nm in (
            "val_kd_alpha",
            "mate_val_kd_alpha",
            "pol_kd_alpha",
            "mate_margin_thresh",
            "mate_pol_ab_weight",
            "legacy_mate_margin",
            "legacy_mate_min_wl",
            "legacy_mate_max_draw",
            "legacy_val_kd_alpha",
            "legacy_pol_kd_alpha",
            "preblended_mate_margin",
        ):
            v = getattr(src, nm)
            if v is not None:
                _validate_unit_interval(f"{src.name}.{nm}", v)
        if src.ab_cp_temp is not None and not (math.isfinite(src.ab_cp_temp) and src.ab_cp_temp > 0.0):
            raise ValueError(f"{src.name}.ab_cp_temp must be finite and > 0")
        if src.ab_mate_score_thresh is not None and src.ab_mate_score_thresh <= 0:
            raise ValueError(f"{src.name}.ab_mate_score_thresh must be > 0")

    _check_no_dir_overlap(protected_dirs, cfg.output_dir)
    out_real = os.path.realpath(cfg.output_dir)
    for pf in protected_files:
        pf_real = os.path.realpath(pf)
        try:
            common = os.path.commonpath([pf_real, out_real])
        except ValueError:
            continue
        if common == out_real:
            raise ValueError(
                f"Input file {pf!r} lies inside output directory {cfg.output_dir!r}. "
                f"Always write unified shards to a separate directory."
            )


def load_config_file(path: str) -> UnifyConfig:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Config file not found: {path}")
    text = p.read_text(encoding="utf-8")
    if p.suffix.lower() in (".yaml", ".yml"):
        if yaml is None:
            raise ImportError("PyYAML is required to read .yaml/.yml configs (pip install pyyaml)")
        raw = yaml.safe_load(text)
    else:
        raw = json.loads(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {path} must define a mapping at top level")

    defaults = raw.get("defaults", {}) or {}
    if not isinstance(defaults, dict):
        raise ValueError("'defaults' in config must be a mapping")

    raw_sources = raw.get("sources")
    if not isinstance(raw_sources, list) or not raw_sources:
        raise ValueError("Config must specify a non-empty 'sources' list")

    sources: list[SourceSpec] = []
    for item in raw_sources:
        if not isinstance(item, dict):
            raise ValueError(f"Each entry in 'sources' must be a mapping, got {type(item)}")
        sources.append(SourceSpec(**item))

    cfg_kwargs: dict[str, Any] = {}
    for k in (
        "output_dir",
        "exclude_books",
        "temp_dir",
        "shard_size",
        "num_buckets",
        "seed",
        "workers",
        "policy_sum",
        "stabilizer_avg",
        "drop_long_draw_min_stones",
        "drop_long_draw_max_margin",
        "overwrite",
    ):
        if k in raw:
            cfg_kwargs[k] = raw[k]

    for k in (
        "val_kd_alpha",
        "mate_val_kd_alpha",
        "pol_kd_alpha",
        "mate_margin_thresh",
        "ab_cp_temp",
        "ab_mate_score_thresh",
        "mate_pol_ab_weight",
        "legacy_mate_margin",
        "legacy_mate_min_wl",
        "legacy_mate_max_draw",
        "legacy_val_kd_alpha",
        "legacy_pol_kd_alpha",
        "legacy_heuristic_fallback",
        "preblended_mate_margin",
    ):
        if k in defaults:
            cfg_kwargs[k] = defaults[k]
        if k in raw:
            cfg_kwargs[k] = raw[k]

    cfg_kwargs["sources"] = sources
    if "exclude_books" in cfg_kwargs and cfg_kwargs["exclude_books"] is None:
        cfg_kwargs["exclude_books"] = []
    return UnifyConfig(**cfg_kwargs)


def _packed_own_opp_counts(bin_2_or_3: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fast LUT popcount of packed own/opp 225-bit planes without full bit-unpacking."""
    if bin_2_or_3.shape[1] == 3:
        own_p = bin_2_or_3[:, 1, :]
        opp_p = bin_2_or_3[:, 2, :]
    else:
        own_p = bin_2_or_3[:, 0, :]
        opp_p = bin_2_or_3[:, 1, :]
    own_cnt = _POPCOUNT_LUT[own_p[:, :28]].sum(axis=1, dtype=np.uint16) + ((own_p[:, 28] >> 7) & 1).astype(np.uint16)
    opp_cnt = _POPCOUNT_LUT[opp_p[:, :28]].sum(axis=1, dtype=np.uint16) + ((opp_p[:, 28] >> 7) & 1).astype(np.uint16)
    return own_cnt, opp_cnt


def extract_stm_int8(gi: np.ndarray, bin_arr: np.ndarray | None = None, label: str = "") -> np.ndarray:
    """Extract side-to-move as exact int8 in {-1, 0, 1}, matching GpuKatagoTensorDataset.

    When `gi.shape[1] >= 6` and `gi[:, 5] == 0` (as on real 39-col KataGomo Freestyle MCTS
    selfplay shards), derives canonical `stm` from stone parity (`+1` if `own_cnt == opp_cnt`
    else `-1`) so emitted shards have consistent `stm` across MCTS and AB sources.
    """
    if gi.ndim != 2 or not (gi.shape[1] == 1 or gi.shape[1] >= 6):
        raise ValueError(f"{label}: invalid globalInputNC shape {gi.shape}, expected (N, 1) or (N, >=6)")
    if gi.shape[1] == 1:
        raw = gi[:, 0]
        if raw.size > 0 and not np.all((raw == -1) | (raw == 0) | (raw == 1)):
            raise ValueError(f"{label}: globalInputNC[:, 0] contains values outside {{-1, 0, 1}}")
        return np.ascontiguousarray(raw.astype(np.int8))
    col5 = gi[:, 5]
    stm = np.where(col5 > 0, 1, -1).astype(np.int8)
    zero_mask = col5 == 0
    if np.any(zero_mask) and bin_arr is not None:
        own_cnt, opp_cnt = _packed_own_opp_counts(bin_arr[zero_mask])
        stm[zero_mask] = np.where(own_cnt == opp_cnt, 1, -1).astype(np.int8)
    return np.ascontiguousarray(stm)


def _board2_to_s59(board_2: np.ndarray) -> np.ndarray:
    """Convert `(N, 2, 29)` packed canonical board to `(N,)` `S59` keys with `0xFF` sentinel.

    The trailing `0xFF` byte prevents NumPy `S` dtype null-stripping while enabling C-speed
    exact `np.argsort` and `np.searchsorted` comparisons over all 58 bytes.
    """
    n = len(board_2)
    buf = np.empty((n, BOARD_KEY_BYTES + 1), dtype=np.uint8)
    buf[:, :BOARD_KEY_BYTES] = np.ascontiguousarray(board_2).reshape(n, BOARD_KEY_BYTES)
    buf[:, BOARD_KEY_BYTES] = 0xFF
    return buf.view(f"S{BOARD_KEY_BYTES + 1}").reshape(n)


def _bytes58_set_to_sorted_s59(keys_58: set[bytes] | None) -> np.ndarray:
    if not keys_58:
        return np.empty((0,), dtype=f"S{BOARD_KEY_BYTES + 1}")
    arr = np.fromiter((k + b"\xff" for k in keys_58), dtype=f"S{BOARD_KEY_BYTES + 1}", count=len(keys_58))
    arr.sort()
    return arr


def _isin_sorted_s59(keys_s59: np.ndarray, sorted_excl_s59: np.ndarray) -> np.ndarray:
    if len(sorted_excl_s59) == 0 or len(keys_s59) == 0:
        return np.zeros(len(keys_s59), dtype=bool)
    idx = np.searchsorted(sorted_excl_s59, keys_s59)
    in_bounds = idx < len(sorted_excl_s59)
    out = np.zeros(len(keys_s59), dtype=bool)
    out[in_bounds] = sorted_excl_s59[idx[in_bounds]] == keys_s59[in_bounds]
    return out


def vectorized_bucket_ids(canon_board: np.ndarray, num_buckets: int) -> np.ndarray:
    """Deterministic vectorized 64-bit hash partitioning of 58-byte canonical boards."""
    n = len(canon_board)
    if n == 0 or num_buckets <= 1:
        return np.zeros(n, dtype=np.int32)
    padded = np.zeros((n, 64), dtype=np.uint8)
    padded[:, :BOARD_KEY_BYTES] = np.ascontiguousarray(canon_board).reshape(n, BOARD_KEY_BYTES)
    words = padded.view("<u8").reshape(n, 8)
    h = np.full(n, np.uint64(0xCBF29CE484222325), dtype=np.uint64)
    for c in range(8):
        h ^= words[:, c] * _MIX_K[c]
        h ^= h >> np.uint64(30)
        h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(27)
    h *= np.uint64(0x94D049BB133111EB)
    h ^= h >> np.uint64(31)
    return (h % np.uint64(num_buckets)).astype(np.int32)


def bucket_index_for_key(board_bytes_58: bytes, num_buckets: int) -> int:
    """Scalar wrapper matching `vectorized_bucket_ids` for one 58-byte canonical board key."""
    if num_buckets <= 1:
        return 0
    arr = np.frombuffer(board_bytes_58, dtype=np.uint8).reshape(1, 2, PACKED_BYTES)
    return int(vectorized_bucket_ids(arr, num_buckets)[0])


def canonicalize_boards_and_policies(
    bin_arr: np.ndarray,
    pol_arr: np.ndarray,
    inv_perms: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform boards `(N, 3, 29)` and policies `(N, 225)` into canonical D4 orientation."""
    n = len(bin_arr)
    if n == 0:
        return (
            np.empty((0, 2, PACKED_BYTES), dtype=np.uint8),
            np.empty((0, HW), dtype=np.float32),
            np.empty((0,), dtype=np.uint16),
            np.empty((0,), dtype=np.uint8),
        )
    stones, _, syms = d4_canonical_key_and_sym_from_packed(bin_arr)
    unpacked = np.unpackbits(bin_arr[:, 1:3, :], axis=2, count=HW, bitorder="big")
    own = unpacked[:, 0, :]
    opp = unpacked[:, 1, :]

    own_c = np.empty_like(own)
    opp_c = np.empty_like(opp)
    pol_c = np.empty((n, HW), dtype=np.float32)

    for s in range(8):
        m = syms == s
        if not np.any(m):
            continue
        inv_p = inv_perms[s]
        own_c[m] = own[m][:, inv_p]
        opp_c[m] = opp[m][:, inv_p]
        pol_c[m] = pol_arr[m][:, inv_p]

    packed_own = np.packbits(own_c, axis=1, bitorder="big")
    packed_opp = np.packbits(opp_c, axis=1, bitorder="big")
    canon_board = np.stack([packed_own, packed_opp], axis=1).astype(np.uint8, copy=False)
    return canon_board, pol_c, stones, syms


def d4_canonical_board_key_58(own_idxs: list[int], opp_idxs: list[int], inv_perms: list[np.ndarray]) -> bytes:
    """Compute exact 58-byte canonical `(own, opp)` packed key matching `canonicalize_boards_and_policies`."""
    packed3 = pack_board_row(own_idxs, opp_idxs)[None, :, :]
    _, _, syms = d4_canonical_key_and_sym_from_packed(packed3)
    s = int(syms[0])
    own, opp = unpack_own_opp(packed3[0])
    inv_p = inv_perms[s]
    p_own = np.packbits(own[inv_p], bitorder="big")
    p_opp = np.packbits(opp[inv_p], bitorder="big")
    return p_own.tobytes() + p_opp.tobytes()


def load_excluded_book_keys(book_paths: list[str], inv_perms: list[np.ndarray]) -> set[bytes]:
    """Load all D4-canonical 58-byte board keys from held-out opening book JSON files."""
    excluded: set[bytes] = set()
    for p in book_paths:
        if not p:
            continue
        if not os.path.isfile(p):
            raise FileNotFoundError(f"Held-out opening book not found: {p}")
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        entries = data.get("openings", data) if isinstance(data, dict) else data
        if not isinstance(entries, list):
            raise ValueError(f"Unsupported opening book structure in {p}")
        for item in entries:
            mvs = item.get("moves", item) if isinstance(item, dict) else item
            if not isinstance(mvs, list):
                continue
            pts: list[int] = []
            for mv in mvs:
                if isinstance(mv, str) and "," in mv:
                    parts = mv.split(",")
                    if len(parts) == 2:
                        x, y = int(parts[0]), int(parts[1])
                        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
                            pts.append(y * BOARD_SIZE + x)
            if not pts:
                continue
            start_k = 3 if len(pts) >= 3 else len(pts)
            for k in range(start_k, len(pts) + 1):
                b = pts[0:k:2]
                w = pts[1:k:2]
                own, opp = (b, w) if (k % 2 == 0) else (w, b)
                excluded.add(d4_canonical_board_key_58(own, opp, inv_perms))
    return excluded


def compute_ab_cp_wld(cp: float, b24_d: float, ab_cp_temp: float = 260.0) -> tuple[float, float, float]:
    """Convert AB centipawn score to WLD using calibrated temperature and b24 draw prior."""
    wr_ab = sigmoid(float(cp) / float(ab_cp_temp))
    max_d = 2.0 * min(wr_ab, 1.0 - wr_ab)
    ab_d = max(0.0, min(max_d, float(b24_d) * (1.0 - abs(2.0 * wr_ab - 1.0))))
    ab_w = wr_ab - 0.5 * ab_d
    ab_l = 1.0 - wr_ab - 0.5 * ab_d
    return ab_w, ab_l, ab_d


def _sanitize_policy_batch(pol: np.ndarray, occ: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized policy sanitization: finite, >= 0, mask occupied cells to 0, renormalize."""
    p = pol.astype(np.float64, copy=True)
    ok = np.isfinite(p).all(axis=1) & (p.min(axis=1) >= 0.0)
    p[occ] = 0.0
    s = p.sum(axis=1)
    ok &= np.isfinite(s) & (s > 0.0)
    np.divide(p, s[:, None], out=p, where=(s[:, None] > 0.0))
    p[~ok] = 0.0
    return p, ok


def _clip_renorm_wld_f64(wld: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.clip(wld.astype(np.float64, copy=True), 0.0, 1.0)
    s = w.sum(axis=1)
    ok = np.isfinite(w).all(axis=1) & np.isfinite(s) & (s > 0.0)
    np.divide(w, s[:, None], out=w, where=(s[:, None] > 0.0))
    w[~ok] = 0.0
    return w, ok


def harmonize_mcts_arrays(
    bin_arr: np.ndarray,
    gt_arr: np.ndarray,
    src_pol_arr: np.ndarray,
    teacher_wld: np.ndarray,
    teacher_pol: np.ndarray,
    *,
    val_kd_alpha: float = 0.60,
    mate_val_kd_alpha: float = 0.15,
    pol_kd_alpha: float = 0.70,
    mate_margin_thresh: float = 0.985,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Vectorized harmonization of MCTS search shard with authenticated b24 teacher targets."""
    n = len(bin_arr)
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, HW), dtype=np.float32),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=bool),
            {"mcts_exact_mate_rows": 0, "mcts_normal_rows": 0},
        )

    sv_ok = valid_wld_mask(gt_arr[:, 16:19])
    td0_ok = valid_wld_mask(gt_arr[:, 0:3])
    tv_ok = valid_wld_mask(teacher_wld)

    sv, sv_r = _clip_renorm_wld_f64(gt_arr[:, 16:19])
    tv, tv_r = _clip_renorm_wld_f64(teacher_wld)
    td0_clean, _ = _clip_renorm_wld_f64(gt_arr[:, 0:3])
    td0 = np.where(td0_ok[:, None], td0_clean, sv)

    occ = np.unpackbits(bin_arr[:, 1, :] | bin_arr[:, 2, :], axis=1, count=HW, bitorder="big").astype(bool)
    sp, ok_s = _sanitize_policy_batch(src_pol_arr, occ)
    tp, ok_t = _sanitize_policy_batch(teacher_pol, occ)

    is_mate = np.abs(sv[:, 0] - sv[:, 1]) >= mate_margin_thresh
    alpha_v = np.where(is_mate, mate_val_kd_alpha, val_kd_alpha)[:, None]
    bv, bv_ok = _clip_renorm_wld_f64(alpha_v * tv + (1.0 - alpha_v) * sv)

    bp = pol_kd_alpha * tp + (1.0 - pol_kd_alpha) * sp
    bp[occ] = 0.0
    bp_s = bp.sum(axis=1)
    bp_ok = np.isfinite(bp_s) & (bp_s > 0.0)
    np.divide(bp, bp_s[:, None], out=bp, where=(bp_s[:, None] > 0.0))

    valid = sv_ok & sv_r & tv_ok & tv_r & ok_s & ok_t & bv_ok & bp_ok
    is_mate &= valid
    mate_sign = np.where(is_mate, np.where(sv[:, 0] >= sv[:, 1], 1, -1), 0).astype(np.int8)

    n_mate = int(is_mate.sum())
    n_normal = int((valid & (~is_mate)).sum())
    return (
        td0.astype(np.float32),
        bv.astype(np.float32),
        bp.astype(np.float32),
        is_mate,
        mate_sign,
        valid,
        {"mcts_exact_mate_rows": n_mate, "mcts_normal_rows": n_normal},
    )


def _validate_ab_move_array(ab_move: np.ndarray, mate_idx: np.ndarray, label: str = "") -> None:
    """Reject boolean/perturbed 0/1 flags accidentally supplied as 0..224 board move indices."""
    prefix = f"{label}: " if label else ""
    if ab_move.dtype == np.bool_:
        raise ValueError(
            f"{prefix}AB move column has boolean dtype; expected 0..224 board move index, "
            f"not a boolean/perturbed flag"
        )
    if len(mate_idx) < 100:
        return
    pts = ab_move[mate_idx].astype(np.int64, copy=False)
    nonneg = pts[pts >= 0]
    if len(nonneg) >= 100 and int(nonneg.max()) <= 1:
        raise ValueError(
            f"{prefix}AB move column has {len(nonneg)} mate rows all in {{0, 1}} "
            f"(max={int(nonneg.max())}); this appears to be a boolean flag (e.g. perturbed `ab_pt`) "
            f"rather than a 0..224 board move index"
        )


def harmonize_ab_fast_arrays(
    bin_arr: np.ndarray,
    b24_wld_arr: np.ndarray,
    b24_pol_arr: np.ndarray,
    game_outcome_arr: np.ndarray,
    ab_sc: np.ndarray,
    ab_exact: np.ndarray,
    ab_move: np.ndarray | None,
    *,
    mate_val_kd_alpha: float = 0.15,
    ab_cp_temp: float = 260.0,
    ab_mate_score_thresh: int = 20000,
    mate_pol_ab_weight: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Vectorized harmonization of `ab_fast` b24 pure shards with AB search metadata."""
    n = len(bin_arr)
    diag = {
        "ab_exact_mate_rows": 0,
        "ab_exact_nonmate_rows": 0,
        "ab_nonexact_rows": 0,
        "ab_mate_policy_injected": 0,
        "ab_mate_policy_skipped": 0,
    }
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, HW), dtype=np.float32),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=bool),
            diag,
        )

    b24_ok = valid_wld_mask(b24_wld_arr)
    out_ok = valid_wld_mask(game_outcome_arr)
    b24_v, b24_r = _clip_renorm_wld_f64(b24_wld_arr)
    ow_v, ow_r = _clip_renorm_wld_f64(game_outcome_arr)

    occ = np.unpackbits(bin_arr[:, 1, :] | bin_arr[:, 2, :], axis=1, count=HW, bitorder="big").astype(bool)
    pol, ok_p = _sanitize_policy_batch(b24_pol_arr, occ)

    base_valid = b24_ok & b24_r & out_ok & ow_r & ok_p
    sc_i = ab_sc.astype(np.int64, copy=False)
    exact_m = ab_exact.astype(np.int64, copy=False) == 1
    is_mate = base_valid & exact_m & (np.abs(sc_i) >= ab_mate_score_thresh)
    is_exact_nm = base_valid & exact_m & (~is_mate)
    is_nonexact = base_valid & (~exact_m)

    bv = np.zeros((n, 3), dtype=np.float64)
    mate_sign = np.zeros(n, dtype=np.int8)

    if np.any(is_mate):
        m_idx = np.flatnonzero(is_mate)
        signs = np.where(sc_i[m_idx] > 0, 1, -1).astype(np.int8)
        mate_sign[m_idx] = signs
        ab_oh = np.zeros((len(m_idx), 3), dtype=np.float64)
        ab_oh[signs > 0, 0] = 1.0
        ab_oh[signs < 0, 1] = 1.0
        bv[m_idx] = (1.0 - mate_val_kd_alpha) * ab_oh + mate_val_kd_alpha * b24_v[m_idx]
        diag["ab_exact_mate_rows"] = len(m_idx)

        if ab_move is not None:
            _validate_ab_move_array(ab_move, m_idx, label="ab_fast")
            pts = ab_move[m_idx].astype(np.int64, copy=False)
            # Inject AB mate move ONLY on winning mates (sign > 0, ab_sc >= +ab_mate_score_thresh).
            # Losing mates (sign < 0) play arbitrary stall moves and must keep b24 policy intact.
            cand_win = (signs > 0) & (pts >= 0) & (pts < HW)
            legal_pt = np.zeros(len(m_idx), dtype=bool)
            if np.any(cand_win):
                ir_rows = m_idx[cand_win]
                ir_pts = pts[cand_win]
                legal_pt[cand_win] = ~occ[ir_rows, ir_pts]
            if np.any(legal_pt):
                inj_rows = m_idx[legal_pt]
                inj_pts = pts[legal_pt]
                pol[inj_rows] *= 1.0 - mate_pol_ab_weight
                pol[inj_rows, inj_pts] += mate_pol_ab_weight
            diag["ab_mate_policy_injected"] = int(legal_pt.sum())
            diag["ab_mate_policy_skipped"] = int((~legal_pt).sum())
        else:
            diag["ab_mate_policy_skipped"] = len(m_idx)

    if np.any(is_exact_nm):
        nm_idx = np.flatnonzero(is_exact_nm)
        x = np.clip(sc_i[nm_idx].astype(np.float64) / float(ab_cp_temp), -40.0, 40.0)
        wr_ab = 1.0 / (1.0 + np.exp(-x))
        max_d = 2.0 * np.minimum(wr_ab, 1.0 - wr_ab)
        ab_d = np.clip(b24_v[nm_idx, 2] * (1.0 - np.abs(2.0 * wr_ab - 1.0)), 0.0, max_d)
        ab_w = wr_ab - 0.5 * ab_d
        ab_l = 1.0 - wr_ab - 0.5 * ab_d
        ab_v = np.stack([ab_w, ab_l, ab_d], axis=1)
        bv[nm_idx] = 0.65 * b24_v[nm_idx] + 0.25 * ab_v + 0.10 * ow_v[nm_idx]
        diag["ab_exact_nonmate_rows"] = len(nm_idx)

    if np.any(is_nonexact):
        ne_idx = np.flatnonzero(is_nonexact)
        bv[ne_idx] = 0.85 * b24_v[ne_idx] + 0.15 * ow_v[ne_idx]
        diag["ab_nonexact_rows"] = len(ne_idx)

    bv, bv_ok = _clip_renorm_wld_f64(bv)
    pol[occ] = 0.0
    ps = pol.sum(axis=1)
    p_ok = np.isfinite(ps) & (ps > 0.0)
    np.divide(pol, ps[:, None], out=pol, where=(ps[:, None] > 0.0))

    valid = base_valid & bv_ok & p_ok
    is_mate &= valid
    mate_sign[~valid] = 0
    return (
        ow_v.astype(np.float32),
        bv.astype(np.float32),
        pol.astype(np.float32),
        is_mate,
        mate_sign,
        valid,
        diag,
    )


def load_raw_ab_mate_lookup(
    raw_ab_dir: str,
    inv_perms: list[np.ndarray],
    perms: list[np.ndarray],
    ab_mate_score_thresh: int = 20000,
) -> dict[bytes, tuple[int, int]]:
    """Build exact canonical-board -> (mate_sign, canon_ab_move) lookup from raw AB files."""
    lookup: dict[bytes, tuple[int, int]] = {}
    if not raw_ab_dir:
        return lookup

    entries: list[str] = []
    if os.path.isfile(raw_ab_dir):
        entries = [raw_ab_dir]
    else:
        for root, _, files in os.walk(raw_ab_dir):
            for fn in sorted(files):
                if fn.endswith((".jsonl", ".jsonl.gz", ".npz")):
                    entries.append(os.path.join(root, fn))
        entries.sort()

    for path in entries:
        if path.endswith(".npz"):
            with np.load(path, allow_pickle=False) as d:
                if "binaryInputNCHWPacked" not in d or "ab_sc" not in d or "ab_exact" not in d:
                    continue
                bn = d["binaryInputNCHWPacked"][:, :3, :]
                sc = d["ab_sc"]
                ex = d["ab_exact"]
                # NEVER read `ab_pt` (boolean perturbed flag); read ONLY explicit move columns.
                if "ab_move" in d:
                    mv_arr = d["ab_move"]
                elif "ab_best_move" in d:
                    mv_arr = d["ab_best_move"]
                else:
                    mv_arr = None
                mate_idx = np.flatnonzero((ex == 1) & (np.abs(sc) >= ab_mate_score_thresh))
                if len(mate_idx) == 0:
                    continue
                if mv_arr is not None:
                    _validate_ab_move_array(np.asarray(mv_arr), mate_idx, label=path)
                sub_bn = bn[mate_idx]
                _, _, syms = d4_canonical_key_and_sym_from_packed(sub_bn)
                for j, orig_i in enumerate(mate_idx):
                    s = int(syms[j])
                    own, opp = unpack_own_opp(sub_bn[j])
                    inv_p = inv_perms[s]
                    k58 = (
                        np.packbits(own[inv_p], bitorder="big").tobytes()
                        + np.packbits(opp[inv_p], bitorder="big").tobytes()
                    )
                    sign = 1 if int(sc[orig_i]) > 0 else -1
                    c_pt = -1
                    if sign > 0 and mv_arr is not None:
                        raw_mv = int(mv_arr[orig_i])
                        if 0 <= raw_mv < HW:
                            c_pt = int(perms[s][raw_mv])
                    lookup[k58] = (sign, c_pt)
        else:
            opener = gzip.open if path.endswith(".gz") else open
            with opener(path, "rt", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    g = json.loads(line)
                    rec_ver, bds, pts_flag = extract_game_bound_array(g)
                    scs = g["sc"]
                    dps = g["dp"]
                    mvs = g.get("mv", [])
                    op = int(g.get("op", 0))
                    mv_cells = []
                    for sq in mvs:
                        x_s, y_s = sq.split(",")
                        mv_cells.append(int(y_s) * BOARD_SIZE + int(x_s))
                    for t in range(len(scs)):
                        if not is_trusted_exact_ab(rec_ver, bds[t], dps[t], pts_flag[t]):
                            continue
                        if abs(int(scs[t])) < ab_mate_score_thresh:
                            continue
                        ply = op + t
                        prefix = mv_cells[:ply]
                        b_pts = prefix[0::2]
                        w_pts = prefix[1::2]
                        own_pts, opp_pts = (b_pts, w_pts) if (ply % 2 == 0) else (w_pts, b_pts)
                        packed3 = pack_board_row(own_pts, opp_pts)[None, :, :]
                        _, _, syms = d4_canonical_key_and_sym_from_packed(packed3)
                        s = int(syms[0])
                        own_u, opp_u = unpack_own_opp(packed3[0])
                        inv_p = inv_perms[s]
                        k58 = (
                            np.packbits(own_u[inv_p], bitorder="big").tobytes()
                            + np.packbits(opp_u[inv_p], bitorder="big").tobytes()
                        )
                        sign = 1 if int(scs[t]) > 0 else -1
                        c_pt = int(perms[s][mv_cells[ply]]) if (sign > 0 and ply < len(mv_cells)) else -1
                        lookup[k58] = (sign, c_pt)

    return lookup


def harmonize_ab_legacy_arrays(
    bin_arr: np.ndarray,
    gt_arr: np.ndarray,
    src_pol_arr: np.ndarray,
    teacher_wld: np.ndarray,
    teacher_pol: np.ndarray,
    *,
    inv_perms: list[np.ndarray],
    mate_val_kd_alpha: float = 0.15,
    legacy_mate_margin: float = 0.95,
    legacy_mate_min_wl: float = 0.95,
    legacy_mate_max_draw: float = 0.05,
    legacy_val_kd_alpha: float = 0.40,
    legacy_pol_kd_alpha: float = 0.70,
    mate_pol_ab_weight: float = 0.50,
    raw_ab_mates: dict[bytes, tuple[int, int]] | None = None,
    legacy_heuristic_fallback: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Vectorized harmonization of legacy `relabel_ab_to_npz.py` v6 shards with b24 teacher.

    When `raw_ab_mates` is provided, checks exact AB mate lookup first; on a miss, falls back
    to the calibrated margin/draw heuristic when `legacy_heuristic_fallback=True` (P1-1).
    """
    n = len(bin_arr)
    diag = {
        "legacy_mates_recovered": 0,
        "legacy_mates_from_raw_ab": 0,
        "legacy_mates_from_heuristic": 0,
        "legacy_nonmate_rows": 0,
    }
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, HW), dtype=np.float32),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=bool),
            diag,
        )

    sv_ok = valid_wld_mask(gt_arr[:, 16:19])
    td0_ok = valid_wld_mask(gt_arr[:, 0:3])
    tv_ok = valid_wld_mask(teacher_wld)

    sv, sv_r = _clip_renorm_wld_f64(gt_arr[:, 16:19])
    tv, tv_r = _clip_renorm_wld_f64(teacher_wld)
    td0_clean, _ = _clip_renorm_wld_f64(gt_arr[:, 0:3])
    td0 = np.where(td0_ok[:, None], td0_clean, sv)

    occ = np.unpackbits(bin_arr[:, 1, :] | bin_arr[:, 2, :], axis=1, count=HW, bitorder="big").astype(bool)
    sp, ok_s = _sanitize_policy_batch(src_pol_arr, occ)
    tp, ok_t = _sanitize_policy_batch(teacher_pol, occ)
    base_valid = sv_ok & sv_r & tv_ok & tv_r & ok_s & ok_t

    from_raw = np.zeros(n, dtype=bool)
    raw_sign = np.zeros(n, dtype=np.int8)
    raw_pt_orig = np.full(n, -1, dtype=np.int32)

    if raw_ab_mates and np.any(base_valid):
        v_idx = np.flatnonzero(base_valid)
        canon_b, _, _, syms = canonicalize_boards_and_policies(
            bin_arr[v_idx], np.zeros((len(v_idx), HW), dtype=np.float32), inv_perms
        )
        for loc_j, orig_i in enumerate(v_idx):
            hit = raw_ab_mates.get(canon_b[loc_j].tobytes())
            if hit is not None:
                sign_j, canon_pt = hit
                from_raw[orig_i] = True
                raw_sign[orig_i] = sign_j
                if 0 <= canon_pt < HW:
                    raw_pt_orig[orig_i] = int(inv_perms[int(syms[loc_j])][canon_pt])

    heur_cand = (
        base_valid
        & (~from_raw)
        & (np.abs(sv[:, 0] - sv[:, 1]) >= legacy_mate_margin)
        & (np.maximum(sv[:, 0], sv[:, 1]) >= legacy_mate_min_wl)
        & (sv[:, 2] <= legacy_mate_max_draw)
    )
    use_heur = legacy_heuristic_fallback or (not raw_ab_mates)
    from_heur = heur_cand if use_heur else np.zeros(n, dtype=bool)

    is_mate = from_raw | from_heur
    mate_sign = np.zeros(n, dtype=np.int8)
    if np.any(from_raw):
        mate_sign[from_raw] = raw_sign[from_raw]
    if np.any(from_heur):
        mate_sign[from_heur] = np.where(sv[from_heur, 0] >= sv[from_heur, 1], 1, -1).astype(np.int8)

    bv = legacy_val_kd_alpha * tv + (1.0 - legacy_val_kd_alpha) * sv
    bp = legacy_pol_kd_alpha * tp + (1.0 - legacy_pol_kd_alpha) * sp

    if np.any(is_mate):
        m_idx = np.flatnonzero(is_mate)
        signs = mate_sign[m_idx]
        sign_mate = np.zeros((len(m_idx), 3), dtype=np.float64)
        sign_mate[signs > 0, 0] = 1.0
        sign_mate[signs < 0, 1] = 1.0
        bv[m_idx] = (1.0 - mate_val_kd_alpha) * sign_mate + mate_val_kd_alpha * tv[m_idx]

        # Inject AB winning move ONLY on winning mates (sign > 0) where raw_ab_dir provided a legal move
        pts = raw_pt_orig[m_idx]
        cand_win = (signs > 0) & (pts >= 0) & (pts < HW)
        legal_pt = np.zeros(len(m_idx), dtype=bool)
        if np.any(cand_win):
            ir_rows = m_idx[cand_win]
            ir_pts = pts[cand_win]
            legal_pt[cand_win] = ~occ[ir_rows, ir_pts]
        if np.any(legal_pt):
            inj_rows = m_idx[legal_pt]
            inj_pts = pts[legal_pt]
            bp[inj_rows] = (1.0 - mate_pol_ab_weight) * tp[inj_rows]
            bp[inj_rows, inj_pts] += mate_pol_ab_weight

    bv, bv_ok = _clip_renorm_wld_f64(bv)
    bp[occ] = 0.0
    bp_s = bp.sum(axis=1)
    bp_ok = np.isfinite(bp_s) & (bp_s > 0.0)
    np.divide(bp, bp_s[:, None], out=bp, where=(bp_s[:, None] > 0.0))

    valid = base_valid & bv_ok & bp_ok
    from_raw &= valid
    from_heur &= valid
    is_mate &= valid
    mate_sign[~valid] = 0

    diag["legacy_mates_from_raw_ab"] = int(from_raw.sum())
    diag["legacy_mates_from_heuristic"] = int(from_heur.sum())
    diag["legacy_mates_recovered"] = int(is_mate.sum())
    diag["legacy_nonmate_rows"] = int((valid & (~is_mate)).sum())
    return (
        td0.astype(np.float32),
        bv.astype(np.float32),
        bp.astype(np.float32),
        is_mate,
        mate_sign,
        valid,
        diag,
    )


def harmonize_preblended_arrays(
    bin_arr: np.ndarray,
    gt_arr: np.ndarray,
    src_pol_arr: np.ndarray,
    *,
    preblended_mate_margin: float = 0.985,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Vectorized validation and sanitization of already-blended KataGomo shards."""
    n = len(bin_arr)
    if n == 0:
        return (
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, 3), dtype=np.float32),
            np.empty((0, HW), dtype=np.float32),
            np.empty((0,), dtype=bool),
            np.empty((0,), dtype=np.int8),
            np.empty((0,), dtype=bool),
            {"preblended_exact_mate_rows": 0},
        )

    sv_ok = valid_wld_mask(gt_arr[:, 16:19])
    td0_ok = valid_wld_mask(gt_arr[:, 0:3])
    sv, sv_r = _clip_renorm_wld_f64(gt_arr[:, 16:19])
    td0_clean, _ = _clip_renorm_wld_f64(gt_arr[:, 0:3])
    td0 = np.where(td0_ok[:, None], td0_clean, sv)

    occ = np.unpackbits(bin_arr[:, 1, :] | bin_arr[:, 2, :], axis=1, count=HW, bitorder="big").astype(bool)
    sp, ok_s = _sanitize_policy_batch(src_pol_arr, occ)

    valid = sv_ok & sv_r & ok_s
    is_mate = valid & (np.abs(sv[:, 0] - sv[:, 1]) >= preblended_mate_margin)
    mate_sign = np.where(is_mate, np.where(sv[:, 0] >= sv[:, 1], 1, -1), 0).astype(np.int8)
    return (
        td0.astype(np.float32),
        sv.astype(np.float32),
        sp.astype(np.float32),
        is_mate,
        mate_sign,
        valid,
        {"preblended_exact_mate_rows": int(is_mate.sum())},
    )


def _read_teacher_shard_arrays(path: str) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Read `(optional_bin_3plane, teacher_wld_f32, teacher_pol_f32)` from any teacher shard schema.

    Supports:
      - `teacher_b24_8sym` cache: `teacher_val` (N, 3) + `teacher_pol` (N, 225) float16/float32
      - `blend_teacher_npz` cache: `teacher_wld` (N, 3) + `teacher_pol` (N, 225) float16/float32
      - Standard KataGomo `.npz` shard: `globalTargetsNC[:, 16:19]` + `policyTargetsNCMove[:, 0, :225]`
    """
    with np.load(path, allow_pickle=False) as td:
        cb: np.ndarray | None = None
        if "binaryInputNCHWPacked" in td:
            bn_full = td["binaryInputNCHWPacked"]
            if bn_full.dtype != np.uint8 or bn_full.ndim != 3 or bn_full.shape[1] < 3 or bn_full.shape[2] != PACKED_BYTES:
                raise ValueError(f"Teacher shard {path}: bad binaryInputNCHWPacked dtype={bn_full.dtype}, shape={bn_full.shape}")
            cb = bn_full[:, :3, :].copy()

        if "teacher_val" in td and "teacher_pol" in td:
            tw = td["teacher_val"].astype(np.float32, copy=True)
            tp = td["teacher_pol"].astype(np.float32, copy=True)
        elif "teacher_wld" in td and "teacher_pol" in td:
            tw = td["teacher_wld"].astype(np.float32, copy=True)
            tp = td["teacher_pol"].astype(np.float32, copy=True)
        elif "globalTargetsNC" in td and "policyTargetsNCMove" in td:
            gt = td["globalTargetsNC"]
            pt = td["policyTargetsNCMove"]
            if not np.issubdtype(gt.dtype, np.floating) or gt.ndim != 2 or gt.shape[1] < 19:
                raise ValueError(f"Teacher shard {path}: bad globalTargetsNC dtype={gt.dtype}, shape={gt.shape}")
            if pt.ndim != 3 or pt.shape[1] < 1 or pt.shape[2] != HW + 1:
                raise ValueError(f"Teacher shard {path}: bad policyTargetsNCMove shape={pt.shape}")
            tw = gt[:, 16:19].astype(np.float32, copy=True)
            tp = pt[:, 0, :HW].astype(np.float32, copy=True)
        else:
            raise ValueError(
                f"Teacher shard {path} missing recognized keys "
                f"('teacher_val'/'teacher_wld' + 'teacher_pol', or 'globalTargetsNC' + 'policyTargetsNCMove'). "
                f"Found keys: {list(td.files)}"
            )

    if tw.ndim != 2 or tw.shape[1] != 3:
        raise ValueError(f"Teacher shard {path}: bad WLD shape {tw.shape}, expected (N, 3)")
    if tp.ndim != 2 or tp.shape[1] != HW:
        raise ValueError(f"Teacher shard {path}: bad policy shape {tp.shape}, expected (N, {HW})")
    if len(tw) != len(tp):
        raise ValueError(f"Teacher shard {path}: length mismatch wld={len(tw)} vs pol={len(tp)}")
    if cb is not None and len(cb) != len(tw):
        raise ValueError(f"Teacher shard {path}: length mismatch boards={len(cb)} vs wld={len(tw)}")
    return cb, tw, tp


def _load_teacher_manifest_map(manifest_path: str) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    if not manifest_path:
        return {}, {}
    with open(manifest_path, "r", encoding="utf-8") as mf:
        mdata = json.load(mf)
    meta = {k: v for k, v in mdata.items() if k != "shards"}
    by_name: dict[str, dict[str, Any]] = {}
    for ent in mdata.get("shards", []):
        cname = os.path.basename(ent["cache_file"])
        if cname in by_name:
            raise ValueError(f"Duplicate cache_file entry {cname!r} in teacher manifest {manifest_path}")
        by_name[cname] = ent
    return by_name, meta


def _resolve_paired_teacher_shards(src_shards: list[str], teacher_dir: str, src_name: str) -> dict[str, str]:
    """Pair each source shard with its matching-basename teacher shard."""
    if os.path.isfile(teacher_dir):
        if len(src_shards) != 1:
            raise ValueError(
                f"Source {src_name!r} has {len(src_shards)} shards but teacher_dir is a single file {teacher_dir!r}"
            )
        return {src_shards[0]: teacher_dir}

    mapping: dict[str, str] = {}
    for sf in src_shards:
        bname = os.path.basename(sf)
        cand = os.path.join(teacher_dir, bname)
        if not os.path.isfile(cand):
            raise FileNotFoundError(
                f"Source {src_name!r} (teacher_mode='paired_shard'): no matching teacher shard {cand!r} "
                f"for source shard {sf!r}. Ensure basenames match or set teacher_mode='content_index'."
            )
        mapping[sf] = cand
    return mapping


def _load_paired_teacher_for_shard(
    src_path: str,
    teacher_path: str,
    src_bn: np.ndarray,
    manifest_by_name: dict[str, dict[str, Any]],
    manifest_meta: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Load and authenticate one paired teacher shard in O(shard_size) RAM."""
    cname = os.path.basename(teacher_path)
    if manifest_by_name:
        if cname not in manifest_by_name:
            raise ValueError(f"Teacher shard {teacher_path!r} missing from teacher_manifest")
        ent = manifest_by_name[cname]
        got_csha = file_sha256(teacher_path)
        if got_csha != ent["cache_sha256"]:
            raise ValueError(
                f"Teacher cache SHA256 mismatch for {teacher_path}: expected {ent['cache_sha256']}, got {got_csha}"
            )
        if "input_sha256" in ent:
            got_isha = file_sha256(src_path)
            if got_isha != ent["input_sha256"]:
                raise ValueError(
                    f"Source shard SHA256 mismatch vs teacher manifest for {src_path}: "
                    f"expected {ent['input_sha256']}, got {got_isha}"
                )
        if "rows" in ent and int(ent["rows"]) != len(src_bn):
            raise ValueError(
                f"Teacher manifest row count mismatch for {teacher_path}: manifest={ent['rows']}, src={len(src_bn)}"
            )

    cb, tw, tp = _read_teacher_shard_arrays(teacher_path)
    if len(tw) != len(src_bn):
        raise ValueError(
            f"Paired teacher shard {teacher_path!r} row count ({len(tw)}) != source shard {src_path!r} ({len(src_bn)})"
        )
    if cb is not None:
        if not np.array_equal(cb[:, 1:3, :], src_bn[:, 1:3, :]):
            diff_rows = np.flatnonzero(np.any(cb[:, 1:3, :] != src_bn[:, 1:3, :], axis=(1, 2)))
            first_bad = int(diff_rows[0]) if len(diff_rows) > 0 else 0
            raise ValueError(
                f"Paired teacher shard {teacher_path!r} embedded board planes mismatch source shard {src_path!r} "
                f"at row {first_bad} ({len(diff_rows)} mismatched rows)!"
            )

    # Strict raw teacher validation: finite, non-negative, no illegal occupied mass
    occ = np.unpackbits(src_bn[:, 1, :] | src_bn[:, 2, :], axis=1, count=HW, bitorder="big").astype(bool)
    tp64 = tp.astype(np.float64, copy=False)
    if not (np.isfinite(tp64).all() and float(tp64.min()) >= 0.0):
        raise ValueError(f"Teacher shard {teacher_path!r} contains NaN/Inf or negative policy values")
    raw_sum = tp64.sum(axis=1)
    occ_sum = np.where(occ, tp64, 0.0).sum(axis=1)
    bad_occ = (raw_sum <= 0.0) | (occ_sum > 1e-4 * raw_sum) | (occ_sum > 1e-4)
    if np.any(bad_occ):
        bad = int(np.flatnonzero(bad_occ)[0])
        raise ValueError(
            f"Teacher shard {teacher_path!r} has invalid policy or occupied mass at row {bad}: "
            f"raw_sum={raw_sum[bad]:.6g}, occ_sum={occ_sum[bad]:.6g}"
        )
    if not np.all(valid_wld_mask(tw)):
        bad = int(np.flatnonzero(~valid_wld_mask(tw))[0])
        raise ValueError(f"Teacher shard {teacher_path!r} has invalid WLD at row {bad}: {tw[bad]}")
    return tw, tp


def _load_teacher_index_for_source(
    src: SourceSpec,
    perms: list[np.ndarray],
    inv_perms: list[np.ndarray],
) -> TeacherContentIndex:
    """Opt-in content-addressed `TeacherContentIndex` loader supporting `teacher_val`, `teacher_wld`, and KataGomo shards."""
    cache_files = [src.teacher_dir] if os.path.isfile(src.teacher_dir) else _list_npz_files_literal(src.teacher_dir)
    if not cache_files:
        raise FileNotFoundError(f"No teacher .npz files found in {src.teacher_dir!r} for source {src.name!r}")

    manifest_by_name, manifest_meta = _load_teacher_manifest_map(src.teacher_manifest)
    c_bins, c_wlds, c_pols = [], [], []
    for cf in cache_files:
        cname = os.path.basename(cf)
        cb, tw, tp = _read_teacher_shard_arrays(cf)
        if cb is not None:
            if cname in manifest_by_name:
                ent = manifest_by_name[cname]
                got_csha = file_sha256(cf)
                if got_csha != ent["cache_sha256"]:
                    raise ValueError(
                        f"Teacher cache SHA256 mismatch for {cf}: expected {ent['cache_sha256']}, got {got_csha}"
                    )
        else:
            if cname not in manifest_by_name:
                raise ValueError(
                    f"Teacher shard {cf!r} lacks embedded binaryInputNCHWPacked and has no entry in teacher_manifest "
                    f"(required for teacher_mode='content_index'; use default teacher_mode='paired_shard' for "
                    f"matching-basename teacher_b24_8sym caches)."
                )
            if manifest_meta.get("provenance") != "generated_during_inference":
                raise ValueError(
                    f"Teacher manifest {src.teacher_manifest!r} has provenance={manifest_meta.get('provenance')!r}, "
                    f"expected 'generated_during_inference'."
                )
            ent = manifest_by_name[cname]
            if file_sha256(cf) != ent["cache_sha256"]:
                raise ValueError(f"Teacher cache SHA256 mismatch for {cf}")
            in_path = ent["input_file"]
            if file_sha256(in_path) != ent["input_sha256"]:
                raise ValueError(f"Teacher input SHA256 mismatch for {in_path}")
            with np.load(in_path, allow_pickle=False) as idata:
                cb = idata["binaryInputNCHWPacked"][:, :3, :].copy()
            if int(ent["rows"]) != len(cb):
                raise ValueError(f"Manifest row count mismatch for {in_path}")

        c_bins.append(cb)
        c_wlds.append(tw)
        c_pols.append(tp)

    return TeacherContentIndex.build(
        np.concatenate(c_bins, axis=0),
        np.concatenate(c_wlds, axis=0),
        np.concatenate(c_pols, axis=0),
        perms,
        inv_perms,
        conflict_tol=src.conflict_tol,
    )


def _list_source_shards(src_dir: str) -> list[str]:
    if os.path.isfile(src_dir):
        return [src_dir]
    files = _list_npz_files_literal(src_dir)
    if not files:
        raise FileNotFoundError(f"No .npz shards found in {src_dir!r}")
    return files


def _load_ab_fast_meta_for_shards(
    src_shards: list[str], meta_npz: str
) -> tuple[dict[str, np.ndarray] | None, dict[str, str]]:
    """Resolve `meta_npz` as either a single concatenated `.npz` or per-shard directory."""
    if not meta_npz:
        return None, {}
    if os.path.isfile(meta_npz):
        with np.load(meta_npz, allow_pickle=False) as md:
            meta_all = {k: md[k].copy() for k in md.files}
        for req in ("ab_sc", "ab_exact"):
            if req not in meta_all:
                raise ValueError(f"meta_npz {meta_npz!r} missing required key {req!r}")
        return meta_all, {}
    if os.path.isdir(meta_npz):
        mapping: dict[str, str] = {}
        for sf in src_shards:
            bname = os.path.basename(sf)
            stem = os.path.splitext(bname)[0]
            cand1 = os.path.join(meta_npz, bname)
            cand2 = os.path.join(meta_npz, f"{stem}_meta.npz")
            if os.path.isfile(cand1):
                mapping[sf] = cand1
            elif os.path.isfile(cand2):
                mapping[sf] = cand2
            else:
                raise FileNotFoundError(
                    f"No matching meta .npz found in {meta_npz!r} for shard {bname!r} "
                    f"(checked {bname!r} and {stem + '_meta.npz'!r})"
                )
        return None, mapping
    raise FileNotFoundError(f"meta_npz path does not exist: {meta_npz!r}")


def _extract_ab_fast_shard_inputs(
    sf: str,
    sd: Any,
    meta_slice_in: dict[str, np.ndarray] | None,
    meta_shard_path: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    bn_full = sd["binaryInputNCHWPacked"]
    gi = sd["globalInputNC"]
    n = len(bn_full)
    if bn_full.dtype != np.uint8 or bn_full.ndim != 3 or bn_full.shape[1] < 3 or bn_full.shape[2] != PACKED_BYTES:
        raise ValueError(f"Shard {sf}: bad binaryInputNCHWPacked dtype={bn_full.dtype}, shape={bn_full.shape}")
    bn = bn_full[:, :3, :].copy()
    stm = extract_stm_int8(gi, bin_arr=bn, label=sf)

    if "teacher_val" in sd:
        b24_wld = sd["teacher_val"].astype(np.float32, copy=True)
    elif "teacher_wld" in sd:
        b24_wld = sd["teacher_wld"].astype(np.float32, copy=True)
    else:
        gt = sd["globalTargetsNC"]
        if not np.issubdtype(gt.dtype, np.floating) or gt.ndim != 2 or gt.shape[1] < 19:
            raise ValueError(f"Shard {sf}: bad globalTargetsNC dtype={gt.dtype}, shape={gt.shape}")
        b24_wld = gt[:, 16:19].astype(np.float32, copy=True)

    if "teacher_pol" in sd:
        b24_pol = sd["teacher_pol"].astype(np.float32, copy=True)
    else:
        pt = sd["policyTargetsNCMove"]
        if pt.ndim != 3 or pt.shape[1] < 1 or pt.shape[2] != HW + 1:
            raise ValueError(f"Shard {sf}: bad policyTargetsNCMove shape={pt.shape}")
        b24_pol = pt[:, 0, :HW].astype(np.float32, copy=True)

    meta_slice: dict[str, np.ndarray] = {}
    if meta_slice_in is not None:
        meta_slice = meta_slice_in
    elif meta_shard_path:
        with np.load(meta_shard_path, allow_pickle=False) as md:
            for k in md.files:
                if len(md[k]) != n:
                    raise ValueError(f"Meta shard {meta_shard_path} key {k!r} length {len(md[k])} != shard rows {n}")
                meta_slice[k] = md[k].copy()
    else:
        for k in ("ab_sc", "ab_exact", "ab_move", "ab_best_move", "ply", "out_wld", "game_outcome"):
            if k in sd:
                meta_slice[k] = sd[k].copy()

    if "ab_sc" not in meta_slice or "ab_exact" not in meta_slice:
        raise ValueError(f"ab_fast shard {sf} missing required metadata keys 'ab_sc' / 'ab_exact'")
    ab_sc = np.asarray(meta_slice["ab_sc"])
    ab_exact = np.asarray(meta_slice["ab_exact"])
    # NEVER read `ab_pt` (boolean perturbed flag in production meta); read ONLY explicit move columns.
    if "ab_move" in meta_slice:
        ab_move: np.ndarray | None = np.asarray(meta_slice["ab_move"])
    elif "ab_best_move" in meta_slice:
        ab_move = np.asarray(meta_slice["ab_best_move"])
    else:
        ab_move = None

    if "out_wld" in meta_slice:
        game_outcome = meta_slice["out_wld"].astype(np.float32, copy=True)
    elif "game_outcome" in meta_slice:
        game_outcome = meta_slice["game_outcome"].astype(np.float32, copy=True)
    elif "globalTargetsNC" in sd:
        game_outcome = sd["globalTargetsNC"][:, 0:3].astype(np.float32, copy=True)
    else:
        raise ValueError(
            f"ab_fast shard {sf} has neither globalTargetsNC[:, 0:3] nor meta out_wld/game_outcome"
        )

    return bn, stm, b24_wld, b24_pol, game_outcome, ab_sc, ab_exact, ab_move


def validate_output_shard(
    bin_arr: np.ndarray,
    gi_arr: np.ndarray,
    gt_arr: np.ndarray,
    pt_arr: np.ndarray,
    *,
    policy_sum: int,
    excluded_keys: set[bytes] | np.ndarray | None = None,
    label: str = "<shard>",
) -> None:
    """Strict pre-write validation of every emitted shard against GpuKatagoTensorDataset contracts."""
    n = len(bin_arr)
    if n == 0:
        raise ValueError(f"{label}: refusing to write empty 0-row shard")
    if bin_arr.dtype != np.uint8 or bin_arr.shape != (n, 3, PACKED_BYTES):
        raise ValueError(f"{label}: bad binaryInputNCHWPacked dtype={bin_arr.dtype}, shape={bin_arr.shape}")
    if not np.all(valid_board_mask(bin_arr)):
        raise ValueError(f"{label}: incomplete 225-bit board mask on plane 0")
    if np.any((bin_arr[:, 1, :] & bin_arr[:, 2, :]).sum(axis=1) > 0):
        raise ValueError(f"{label}: overlapping own/opp stones detected")

    if gi_arr.shape != (n, 1) or gi_arr.dtype != np.int8:
        raise ValueError(f"{label}: bad globalInputNC dtype={gi_arr.dtype}, shape={gi_arr.shape}, expected int8 (N, 1)")
    stm_col = gi_arr[:, 0]
    if not np.all((stm_col == -1) | (stm_col == 0) | (stm_col == 1)):
        raise ValueError(f"{label}: globalInputNC[:, 0] contains values outside {{-1, 0, 1}}")

    if gt_arr.dtype != np.float32 or gt_arr.ndim != 2 or gt_arr.shape[0] != n or gt_arr.shape[1] < 27:
        raise ValueError(f"{label}: bad globalTargetsNC dtype={gt_arr.dtype}, shape={gt_arr.shape}")
    wld_td4 = gt_arr[:, 16:19]
    if not np.isfinite(wld_td4).all() or float(wld_td4.min()) < 0.0:
        raise ValueError(f"{label}: globalTargetsNC[:, 16:19] has NaN/Inf or negative values")
    if float(np.max(np.abs(wld_td4.sum(axis=1) - 1.0))) > 1e-4:
        raise ValueError(f"{label}: globalTargetsNC[:, 16:19] row sums deviate from 1.0 by > 1e-4")
    wld_td0 = gt_arr[:, 0:3]
    if not np.isfinite(wld_td0).all() or float(wld_td0.min()) < 0.0:
        raise ValueError(f"{label}: globalTargetsNC[:, 0:3] has NaN/Inf or negative values")
    if float(np.max(np.abs(wld_td0.sum(axis=1) - 1.0))) > 1e-4:
        raise ValueError(f"{label}: globalTargetsNC[:, 0:3] row sums deviate from 1.0 by > 1e-4")

    if pt_arr.dtype != np.int16 or pt_arr.shape != (n, 1, HW + 1):
        raise ValueError(f"{label}: bad policyTargetsNCMove dtype={pt_arr.dtype}, shape={pt_arr.shape}")
    pol_225 = pt_arr[:, 0, :HW]
    if int(pol_225.min()) < 0 or int(pol_225.max()) > 32767:
        raise ValueError(f"{label}: policyTargetsNCMove out of int16 [0, 32767] range")
    if not np.all(pol_225.sum(axis=1, dtype=np.int64) == policy_sum):
        raise ValueError(f"{label}: policyTargetsNCMove rows do not sum to {policy_sum}")
    occ = np.unpackbits(bin_arr[:, 1, :] | bin_arr[:, 2, :], axis=1, count=HW, bitorder="big").astype(bool)
    if np.any(occ) and int(pol_225[occ].max()) != 0:
        raise ValueError(f"{label}: non-zero policy mass on occupied board square")

    if excluded_keys is not None and len(excluded_keys) > 0:
        excl_s59 = (
            excluded_keys
            if isinstance(excluded_keys, np.ndarray)
            else _bytes58_set_to_sorted_s59(excluded_keys)
        )
        keys_s59 = _board2_to_s59(bin_arr[:, 1:3, :])
        leaked = _isin_sorted_s59(keys_s59, excl_s59)
        if np.any(leaked):
            bad_i = int(np.flatnonzero(leaked)[0])
            raise RuntimeError(f"{label}: LEAKAGE DETECTED at row {bad_i} against excluded opening books!")


def _pack_full_3plane(board_2: np.ndarray) -> np.ndarray:
    n = len(board_2)
    out = np.empty((n, 3, PACKED_BYTES), dtype=np.uint8)
    out[:, 0, :] = ON_BOARD_PACKED
    out[:, 1:3, :] = board_2
    return out


def _build_gt_array(td0: np.ndarray, wld: np.ndarray) -> np.ndarray:
    n = len(wld)
    gt = np.zeros((n, 27), dtype=np.float32)
    gt[:, 0:3] = td0
    gt[:, 16:19] = wld
    gt[:, 25] = 1.0
    gt[:, 26] = 1.0
    return gt


def _write_validated_shard(
    out_path: str,
    board_2: np.ndarray,
    stm: np.ndarray,
    td0: np.ndarray,
    wld: np.ndarray,
    qpol: np.ndarray,
    *,
    policy_sum: int,
    excluded_s59: np.ndarray | None = None,
) -> dict[str, Any]:
    n = len(board_2)
    bin_arr = _pack_full_3plane(board_2)
    gi_arr = stm.reshape(n, 1).astype(np.int8, copy=False)
    gt_arr = _build_gt_array(td0, wld)
    pt_arr = np.zeros((n, 1, HW + 1), dtype=np.int16)
    pt_arr[:, 0, :HW] = qpol

    validate_output_shard(
        bin_arr, gi_arr, gt_arr, pt_arr, policy_sum=policy_sum, excluded_keys=excluded_s59, label=out_path
    )

    tmp_path = out_path + ".tmp"
    with open(tmp_path, "wb") as tf:
        np.savez_compressed(
            tf,
            binaryInputNCHWPacked=bin_arr,
            globalInputNC=gi_arr,
            globalTargetsNC=gt_arr,
            policyTargetsNCMove=pt_arr,
        )
    os.replace(tmp_path, out_path)
    return {
        "filename": os.path.basename(out_path),
        "rows": int(n),
        "sha256": file_sha256(out_path),
    }


def _quantize_policy_batch_vectorized(
    probs: np.ndarray, occ: np.ndarray, policy_sum: int
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized largest-remainder quantization of `(M, 225)` float64 probs to `int16` summing to `policy_sum`."""
    m = len(probs)
    q_out = np.zeros((m, HW), dtype=np.int16)
    ok_out = np.zeros(m, dtype=bool)
    if m == 0:
        return q_out, ok_out

    p = probs.astype(np.float64, copy=True)
    p[occ] = 0.0
    p_sum = p.sum(axis=1)
    row_ok = np.isfinite(p).all(axis=1) & (p.min(axis=1) >= 0.0) & np.isfinite(p_sum) & (p_sum > 0.0)
    if not np.any(row_ok):
        return q_out, ok_out

    v_idx = np.flatnonzero(row_ok)
    if len(v_idx) == m:
        pv = p
        pv /= p_sum[:, None]
        occ_v = occ
    else:
        pv = p[v_idx] / p_sum[v_idx, None]
        occ_v = occ[v_idx]
    del p
    legal_pos = (~occ_v) & (pv > 0.0)
    n_legal = legal_pos.sum(axis=1)

    scaled = pv * float(policy_sum)
    floored = np.floor(scaled).astype(np.int32)
    floored[~legal_pos] = 0
    rem = policy_sum - floored.sum(axis=1)

    fast_ok = (n_legal > 0) & (rem >= 0) & (rem <= n_legal)
    fallback_idx = np.flatnonzero(~fast_ok)
    fallback_pv = pv[fallback_idx].copy() if len(fallback_idx) > 0 else None
    del pv
    if np.any(fast_ok):
        fi = np.flatnonzero(fast_ok)
        f_rem = rem[fi]
        f_fl = floored[fi]
        if np.any(f_rem > 0):
            need = np.flatnonzero(f_rem > 0)
            rem_n = f_rem[need]
            frac = np.where(legal_pos[fi[need]], scaled[fi[need]] - f_fl[need], -1.0)
            del scaled
            max_rem = int(rem_n.max())
            if max_rem < HW // 2:
                # Deterministic sub-ULP tie-break matches mergesort ascending column preference
                key = -frac + (np.arange(HW, dtype=np.float64)[None, :] * 1e-13)
                del frac
                top = np.argpartition(key, kth=max_rem - 1, axis=1)[:, :max_rem]
                top_k = np.take_along_axis(key, top, axis=1)
                sub_ord = np.argsort(top_k, axis=1)
                ord_idx = np.take_along_axis(top, sub_ord, axis=1)
                col_ar = np.arange(max_rem, dtype=np.int32)[None, :]
                add_m = col_ar < rem_n[:, None]
                rows_b = np.broadcast_to(need[:, None], (len(need), max_rem))
                f_fl[rows_b[add_m], ord_idx[add_m]] += 1
            else:
                ord_idx = np.argsort(-frac, axis=1, kind="mergesort")
                del frac
                col_ar = np.arange(HW, dtype=np.int32)[None, :]
                add_m = col_ar < rem_n[:, None]
                rows_b = np.broadcast_to(need[:, None], (len(need), HW))
                f_fl[rows_b[add_m], ord_idx[add_m]] += 1
        q_fast = f_fl.astype(np.int16)
        chk = (q_fast.sum(axis=1, dtype=np.int64) == policy_sum) & (q_fast.min(axis=1) >= 0)
        q_out[v_idx[fi[chk]]] = q_fast[chk]
        ok_out[v_idx[fi[chk]]] = True

    if fallback_pv is not None:
        for fb_k, loc_j in enumerate(fallback_idx):
            q_j, ok_j = quantize_policy_largest_remainder(fallback_pv[fb_k], occ_v[loc_j], target_sum=policy_sum)
            if ok_j:
                q_out[v_idx[loc_j]] = q_j
                ok_out[v_idx[loc_j]] = True

    return q_out, ok_out


def _process_one_shard_into_recs(
    *,
    src_id: int,
    shard_idx: int,
    sf: str,
    src_kind: str,
    src_priority: int,
    src_weight: float,
    params: dict[str, Any],
    inv_perms: list[np.ndarray],
    excluded_s59: np.ndarray,
    drop_min_stones: int,
    drop_max_margin: float,
    teacher_path: str = "",
    manifest_by_name: dict[str, dict[str, Any]] | None = None,
    manifest_meta: dict[str, Any] | None = None,
    teacher_index: TeacherContentIndex | None = None,
    raw_ab_mates: dict[bytes, tuple[int, int]] | None = None,
    meta_slice_in: dict[str, np.ndarray] | None = None,
    meta_shard_path: str = "",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Process one input shard into canonical `BUCKET_DTYPE` records and per-shard counters."""
    src_kind_id = SOURCE_KIND_TO_ID[src_kind]
    with np.load(sf, allow_pickle=False) as sd:
        if src_kind == "ab_fast":
            bn, stm, b24_wld, b24_pol, game_out, ab_sc, ab_exact, ab_move = _extract_ab_fast_shard_inputs(
                sf, sd, meta_slice_in, meta_shard_path
            )
            n_raw = len(bn)
            ok_geom = valid_board_mask(bn) & ((bn[:, 1, :] & bn[:, 2, :]).sum(axis=1) == 0)
            td0_h, wld_h, pol_h, mate_h, sign_h, valid_h, diag = harmonize_ab_fast_arrays(
                bn,
                b24_wld,
                b24_pol,
                game_out,
                ab_sc,
                ab_exact,
                ab_move,
                mate_val_kd_alpha=params["mate_val_kd_alpha"],
                ab_cp_temp=params["ab_cp_temp"],
                ab_mate_score_thresh=params["ab_mate_score_thresh"],
                mate_pol_ab_weight=params["mate_pol_ab_weight"],
            )
            valid_h &= ok_geom
        else:
            bn_full = sd["binaryInputNCHWPacked"]
            gi = sd["globalInputNC"]
            gt = sd["globalTargetsNC"]
            pt = sd["policyTargetsNCMove"]
            validate_npz_shard_schema(bn_full, gi, gt, pt, sf)
            bn = bn_full[:, :3, :].copy()
            stm = extract_stm_int8(gi, bin_arr=bn, label=sf)
            n_raw = len(bn)
            ok_geom = valid_board_mask(bn) & ((bn[:, 1, :] & bn[:, 2, :]).sum(axis=1) == 0)
            src_pol = pt[:, 0, :HW].astype(np.float32, copy=True)

            if src_kind in ("mcts", "ab_legacy_relabel"):
                td0_h = np.zeros((n_raw, 3), dtype=np.float32)
                wld_h = np.zeros((n_raw, 3), dtype=np.float32)
                pol_h = np.zeros((n_raw, HW), dtype=np.float32)
                mate_h = np.zeros(n_raw, dtype=bool)
                sign_h = np.zeros(n_raw, dtype=np.int8)
                valid_h = np.zeros(n_raw, dtype=bool)
                diag: dict[str, int] = {}

                if np.any(ok_geom):
                    if teacher_index is not None:
                        t_wld_g, t_pol_g, t_st = teacher_index.lookup(bn[ok_geom], stabilizer_avg=False)
                        diag["teacher_exact_hits"] = t_st["exact_hits"]
                        diag["teacher_d4_hits"] = t_st["d4_hits"]
                    else:
                        t_wld_all, t_pol_all = _load_paired_teacher_for_shard(
                            sf, teacher_path, bn, manifest_by_name or {}, manifest_meta or {}
                        )
                        t_wld_g = t_wld_all[ok_geom]
                        t_pol_g = t_pol_all[ok_geom]
                        diag["teacher_paired_rows"] = int(ok_geom.sum())

                    if src_kind == "mcts":
                        td0_g, wld_g, pol_g, mate_g, sign_g, valid_g, d_sub = harmonize_mcts_arrays(
                            bn[ok_geom],
                            gt[ok_geom],
                            src_pol[ok_geom],
                            t_wld_g,
                            t_pol_g,
                            val_kd_alpha=params["val_kd_alpha"],
                            mate_val_kd_alpha=params["mate_val_kd_alpha"],
                            pol_kd_alpha=params["pol_kd_alpha"],
                            mate_margin_thresh=params["mate_margin_thresh"],
                        )
                    else:
                        td0_g, wld_g, pol_g, mate_g, sign_g, valid_g, d_sub = harmonize_ab_legacy_arrays(
                            bn[ok_geom],
                            gt[ok_geom],
                            src_pol[ok_geom],
                            t_wld_g,
                            t_pol_g,
                            inv_perms=inv_perms,
                            mate_val_kd_alpha=params["mate_val_kd_alpha"],
                            legacy_mate_margin=params["legacy_mate_margin"],
                            legacy_mate_min_wl=params["legacy_mate_min_wl"],
                            legacy_mate_max_draw=params["legacy_mate_max_draw"],
                            legacy_val_kd_alpha=params["legacy_val_kd_alpha"],
                            legacy_pol_kd_alpha=params["legacy_pol_kd_alpha"],
                            mate_pol_ab_weight=params["mate_pol_ab_weight"],
                            raw_ab_mates=raw_ab_mates,
                            legacy_heuristic_fallback=params["legacy_heuristic_fallback"],
                        )
                    diag.update(d_sub)
                    td0_h[ok_geom] = td0_g
                    wld_h[ok_geom] = wld_g
                    pol_h[ok_geom] = pol_g
                    mate_h[ok_geom] = mate_g
                    sign_h[ok_geom] = sign_g
                    valid_h[ok_geom] = valid_g
            elif src_kind == "preblended":
                td0_h, wld_h, pol_h, mate_h, sign_h, valid_h, diag = harmonize_preblended_arrays(
                    bn,
                    gt,
                    src_pol,
                    preblended_mate_margin=params["preblended_mate_margin"],
                )
                valid_h &= ok_geom
            else:  # pragma: no cover
                raise ValueError(f"Unsupported source kind: {src_kind}")

    counts: dict[str, Any] = {
        "raw_rows": n_raw,
        "invalid_dropped": int((~valid_h).sum()),
        "leak_excluded": 0,
        "long_draw_dropped": 0,
        "kept_pre_dedup": 0,
        "exact_mate_rows": 0,
        "details": diag,
    }
    if not np.any(valid_h):
        return np.empty((0,), dtype=BUCKET_DTYPE), counts

    valid_orig_idx = np.flatnonzero(valid_h).astype(np.uint64)
    bn_v = bn[valid_h]
    stm_v = stm[valid_h]
    td0_v = td0_h[valid_h]
    wld_v = wld_h[valid_h]
    pol_v = pol_h[valid_h]
    mate_v = mate_h[valid_h]
    sign_v = sign_h[valid_h]

    canon_b, canon_p, stones_v, _ = canonicalize_boards_and_policies(bn_v, pol_v, inv_perms)
    m_valid = len(canon_b)
    keep = np.ones(m_valid, dtype=bool)

    if len(excluded_s59) > 0:
        keys_s59 = _board2_to_s59(canon_b)
        leaked = _isin_sorted_s59(keys_s59, excluded_s59)
        counts["leak_excluded"] = int(leaked.sum())
        keep &= ~leaked

    if drop_min_stones > 0:
        margin_v = np.abs(wld_v[:, 0] - wld_v[:, 1])
        is_long_draw = keep & (~mate_v) & (stones_v > drop_min_stones) & (margin_v < drop_max_margin)
        counts["long_draw_dropped"] = int(is_long_draw.sum())
        keep &= ~is_long_draw

    if not np.any(keep):
        return np.empty((0,), dtype=BUCKET_DTYPE), counts

    cb_k = canon_b[keep]
    stm_k = stm_v[keep]
    td0_k = td0_v[keep]
    wld_k = wld_v[keep]
    cp_k = canon_p[keep]
    mate_k = mate_v[keep]
    sign_k = sign_v[keep]
    orig_k = valid_orig_idx[keep]
    n_k = len(cb_k)

    counts["kept_pre_dedup"] = n_k
    counts["exact_mate_rows"] = int(mate_k.sum())

    # Deterministic global row_seq from (src_id, shard_idx, local_row_idx)
    seq_base = (np.uint64(src_id) << np.uint64(48)) | (np.uint64(shard_idx) << np.uint64(24))
    recs = np.empty(n_k, dtype=BUCKET_DTYPE)
    recs["board"] = cb_k
    recs["stm"] = stm_k
    recs["is_mate"] = mate_k.astype(np.uint8)
    recs["mate_sign"] = sign_k
    recs["source_kind"] = src_kind_id
    recs["source_id"] = src_id
    recs["priority"] = src_priority
    recs["row_seq"] = seq_base | orig_k
    recs["weight"] = np.float32(src_weight)
    recs["td0"] = td0_k
    recs["wld"] = wld_k
    recs["pol_u16"] = np.rint(np.clip(cp_k, 0.0, 1.0) * float(BUCKET_POL_SCALE)).astype(np.uint16)
    return recs, counts


def _write_recs_to_bucket_handles(recs: np.ndarray, bucket_files: list[Any], num_buckets: int) -> None:
    if len(recs) == 0:
        return
    if num_buckets == 1:
        bucket_files[0].write(recs.tobytes())
        return
    b_ids = vectorized_bucket_ids(recs["board"], num_buckets)
    for b in range(num_buckets):
        bm = b_ids == b
        if np.any(bm):
            bucket_files[b].write(recs[bm].tobytes())


def _pass1_worker_batch(batch_task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable Pass 1 worker processing a batch of shard items into per-worker bucket files."""
    worker_id: int = batch_task["worker_id"]
    items: list[dict[str, Any]] = batch_task["items"]
    bucket_dir: str = batch_task["bucket_dir"]
    num_buckets: int = batch_task["num_buckets"]
    excluded_s59: np.ndarray = batch_task["excluded_s59"]
    drop_min_stones: int = batch_task["drop_long_draw_min_stones"]
    drop_max_margin: float = batch_task["drop_long_draw_max_margin"]

    _, inv_perms = _build_d4_tables()
    w_bucket_paths = [os.path.join(bucket_dir, f"w{worker_id:03d}_b{b:04d}.bin") for b in range(num_buckets)]
    handles = [open(p, "wb") for p in w_bucket_paths]
    per_source_agg: dict[str, dict[str, Any]] = {}

    # Cache manifest maps & raw_ab_mates per source inside worker
    manifest_cache: dict[str, tuple[dict[str, dict[str, Any]], dict[str, Any]]] = {}

    try:
        for it in items:
            m_path = it.get("teacher_manifest", "")
            if m_path not in manifest_cache:
                manifest_cache[m_path] = _load_teacher_manifest_map(m_path)
            m_by_name, m_meta = manifest_cache[m_path]

            recs, counts = _process_one_shard_into_recs(
                src_id=it["src_id"],
                shard_idx=it["shard_idx"],
                sf=it["sf"],
                src_kind=it["src_kind"],
                src_priority=it["src_priority"],
                src_weight=it["src_weight"],
                params=it["params"],
                inv_perms=inv_perms,
                excluded_s59=excluded_s59,
                drop_min_stones=drop_min_stones,
                drop_max_margin=drop_max_margin,
                teacher_path=it.get("teacher_path", ""),
                manifest_by_name=m_by_name,
                manifest_meta=m_meta,
                teacher_index=None,
                raw_ab_mates=it.get("raw_ab_mates"),
                meta_slice_in=it.get("meta_slice_in"),
                meta_shard_path=it.get("meta_shard_path", ""),
            )
            _write_recs_to_bucket_handles(recs, handles, num_buckets)

            sname = it["src_name"]
            agg = per_source_agg.setdefault(
                sname,
                {
                    "raw_rows": 0,
                    "invalid_dropped": 0,
                    "leak_excluded": 0,
                    "long_draw_dropped": 0,
                    "kept_pre_dedup": 0,
                    "exact_mate_rows": 0,
                    "details": {},
                },
            )
            for k in (
                "raw_rows",
                "invalid_dropped",
                "leak_excluded",
                "long_draw_dropped",
                "kept_pre_dedup",
                "exact_mate_rows",
            ):
                agg[k] += counts[k]
            for dk, dv in counts["details"].items():
                agg["details"][dk] = agg["details"].get(dk, 0) + int(dv)
    finally:
        for h in handles:
            h.close()

    return {"worker_id": worker_id, "bucket_paths": w_bucket_paths, "per_source": per_source_agg}


def _dedup_bucket_records(
    recs: np.ndarray,
    *,
    perms: list[np.ndarray],
    stabilizer_avg: bool,
    policy_sum: int,
    drop_long_draw_min_stones: int,
    drop_long_draw_max_margin: float,
    seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Deduplicate one bucket in RAM strictly by 58-byte canonical `(own, opp)` board key.

    Uses a fully vectorized C-speed fast path for singletons and deterministic exact-mate
    priority merging for multi-member D4 duplicate groups.
    """
    n = len(recs)
    empty_arrays = {
        "board": np.empty((0, 2, PACKED_BYTES), dtype=np.uint8),
        "stm": np.empty((0,), dtype=np.int8),
        "td0": np.empty((0, 3), dtype=np.float32),
        "wld": np.empty((0, 3), dtype=np.float32),
        "qpol": np.empty((0, HW), dtype=np.int16),
        "is_mate": np.empty((0,), dtype=np.uint8),
        "source_kind": np.empty((0,), dtype=np.uint8),
    }
    stats = {
        "bucket_in": n,
        "unique_kept": 0,
        "merged_groups": 0,
        "intra_source_d4_merges": 0,
        "cross_source_d4_merges": 0,
        "exact_mate_kept": 0,
        "mate_sign_conflicts": 0,
        "post_merge_long_draw_dropped": 0,
        "post_merge_invalid_dropped": 0,
        "kind_counts": [0, 0, 0, 0],
        "stones_hist": np.zeros(HW + 1, dtype=np.int64),
        "wld_td4_sum": np.zeros(3, dtype=np.float64),
        "wld_td0_sum": np.zeros(3, dtype=np.float64),
        "pol_nonzeros_sum": 0,
        "pol_top1_sum": 0.0,
        "pol_ent_sum": 0.0,
        "pol_top1_hist": np.zeros(_HIST_BINS, dtype=np.int64),
        "pol_ent_hist": np.zeros(_HIST_BINS, dtype=np.int64),
    }
    if n == 0:
        return empty_arrays, stats

    # Sort all records by exact 58-byte canonical board key (C-speed S59 with 0xFF sentinel)
    keys_s59 = _board2_to_s59(recs["board"])
    order = np.argsort(keys_s59, kind="mergesort")
    k_sorted = keys_s59[order]

    is_new = np.empty(n, dtype=bool)
    is_new[0] = True
    is_new[1:] = k_sorted[1:] != k_sorted[:-1]
    group_starts = np.flatnonzero(is_new)
    group_counts = np.diff(np.append(group_starts, n))
    del keys_s59, k_sorted, is_new

    out_board_parts: list[np.ndarray] = []
    out_stm_parts: list[np.ndarray] = []
    out_td0_parts: list[np.ndarray] = []
    out_wld_parts: list[np.ndarray] = []
    out_qpol_parts: list[np.ndarray] = []
    out_mate_parts: list[np.ndarray] = []
    out_kind_parts: list[np.ndarray] = []

    ent_lut = np.zeros(policy_sum + 1, dtype=np.float64)
    v_ar = np.arange(1, policy_sum + 1, dtype=np.float64) / float(policy_sum)
    ent_lut[1:] = -v_ar * np.log(v_ar)

    def _accum_telemetry(
        b2: np.ndarray,
        td0_a: np.ndarray,
        wld_a: np.ndarray,
        qpol_a: np.ndarray,
        mate_a: np.ndarray,
        kind_a: np.ndarray,
    ) -> None:
        m = len(b2)
        if m == 0:
            return
        stats["exact_mate_kept"] += int(mate_a.sum())
        kc = np.bincount(kind_a.astype(np.int64), minlength=4)
        for ki in range(4):
            stats["kind_counts"][ki] += int(kc[ki])
        own_cnt, opp_cnt = _packed_own_opp_counts(b2)
        st_c = (own_cnt + opp_cnt).astype(np.int64)
        stats["stones_hist"] += np.bincount(st_c, minlength=HW + 1)
        stats["wld_td4_sum"] += wld_a.astype(np.float64).sum(axis=0)
        stats["wld_td0_sum"] += td0_a.astype(np.float64).sum(axis=0)

        stats["pol_nonzeros_sum"] += int(np.count_nonzero(qpol_a))
        top1 = qpol_a.max(axis=1).astype(np.float64) / float(policy_sum)
        ent = ent_lut[qpol_a].sum(axis=1)
        stats["pol_top1_sum"] += float(top1.sum())
        stats["pol_ent_sum"] += float(ent.sum())
        t_bins = np.clip((top1 * _HIST_BINS).astype(np.int64), 0, _HIST_BINS - 1)
        e_bins = np.clip(((ent / _MAX_ENTROPY) * _HIST_BINS).astype(np.int64), 0, _HIST_BINS - 1)
        stats["pol_top1_hist"] += np.bincount(t_bins, minlength=_HIST_BINS)
        stats["pol_ent_hist"] += np.bincount(e_bins, minlength=_HIST_BINS)

    # ---- Fast Vectorized Path for Singleton Groups (chunked to bound Pass-2 RAM) ----
    single_groups = np.flatnonzero(group_counts == 1)
    if len(single_groups) > 0:
        s_all_idx = order[group_starts[single_groups]]
        chunk_rows = max(1, int(SINGLETON_CHUNK_ROWS))
        for c_lo in range(0, len(s_all_idx), chunk_rows):
            s_idx = s_all_idx[c_lo : c_lo + chunk_rows]
            s_board = recs["board"][s_idx]
            s_stm = recs["stm"][s_idx]
            s_mate = recs["is_mate"][s_idx].astype(bool)
            s_kind = recs["source_kind"][s_idx]
            s_td0, td0_ok = _clip_renorm_wld_f64(recs["td0"][s_idx])
            s_wld, wld_ok = _clip_renorm_wld_f64(recs["wld"][s_idx])

            s_ok = td0_ok & wld_ok
            stats["post_merge_invalid_dropped"] += int((~s_ok).sum())

            if drop_long_draw_min_stones > 0:
                own_cnt, opp_cnt = _packed_own_opp_counts(s_board)
                stones_s = own_cnt + opp_cnt
                is_ld = (
                    s_ok
                    & (~s_mate)
                    & (stones_s > drop_long_draw_min_stones)
                    & (np.abs(s_wld[:, 0] - s_wld[:, 1]) < drop_long_draw_max_margin)
                )
                stats["post_merge_long_draw_dropped"] += int(is_ld.sum())
                s_ok &= ~is_ld

            if not np.any(s_ok):
                continue

            s_idx_ok = s_idx[s_ok]
            b_ok = s_board[s_ok]
            stm_ok = s_stm[s_ok]
            td0_f = s_td0[s_ok]
            wld_f = s_wld[s_ok]
            mate_ok = s_mate[s_ok]
            kind_ok = s_kind[s_ok]

            unp = np.unpackbits(b_ok, axis=2, count=HW, bitorder="big")
            own_b = unp[:, 0, :]
            opp_b = unp[:, 1, :]
            occ_b = (own_b | opp_b).astype(bool)

            pol_b, p_ok = _sanitize_policy_batch(recs["pol_u16"][s_idx_ok], occ_b)
            if stabilizer_avg and np.any(p_ok):
                # Exact algebraic center-of-mass prefilter: a board can have a non-identity D4
                # stabilizer ONLY if at least one D4 mirror/rotation invariant holds (zero false negatives).
                own_f = own_b.astype(np.float32)
                opp_f = opp_b.astype(np.float32)
                n_o = own_f.sum(axis=1)
                n_p = opp_f.sum(axis=1)
                sr_o = own_f @ _ROW_COORDS
                sc_o = own_f @ _COL_COORDS
                sr_p = opp_f @ _ROW_COORDS
                sc_p = opp_f @ _COL_COORDS
                del own_f, opp_f
                c_fliplr = (sc_o == 7.0 * n_o) & (sc_p == 7.0 * n_p)
                c_flipud = (sr_o == 7.0 * n_o) & (sr_p == 7.0 * n_p)
                c_transp = (sr_o == sc_o) & (sr_p == sc_p)
                c_antitr = ((sr_o + sc_o) == 14.0 * n_o) & ((sr_p + sc_p) == 14.0 * n_p)
                cand_idx = np.flatnonzero(p_ok & (c_fliplr | c_flipud | c_transp | c_antitr))
                if len(cand_idx) > 0:
                    c_own = own_b[cand_idx]
                    c_opp = opp_b[cand_idx]
                    has_stab = np.zeros(len(cand_idx), dtype=bool)
                    for s_sym in range(1, 8):
                        p_tab = perms[s_sym]
                        has_stab |= np.all(c_own[:, p_tab] == c_own, axis=1) & np.all(c_opp[:, p_tab] == c_opp, axis=1)
                    for loc_c in np.flatnonzero(has_stab):
                        ri = int(cand_idx[loc_c])
                        pol_avg = stabilizer_average_policy(own_b[ri], opp_b[ri], pol_b[ri].astype(np.float32), perms)
                        pol_c, ok_c = sanitize_policy_row(pol_avg, occ_b[ri])
                        if ok_c:
                            pol_b[ri] = pol_c
                        else:
                            p_ok[ri] = False

            q_s, q_ok = _quantize_policy_batch_vectorized(pol_b, occ_b, policy_sum)
            del pol_b, unp, own_b, opp_b, occ_b
            keep_s = p_ok & q_ok
            stats["post_merge_invalid_dropped"] += int((~keep_s).sum())

            if np.any(keep_s):
                kb = b_ok[keep_s]
                ks = stm_ok[keep_s]
                kt = td0_f[keep_s].astype(np.float32)
                kw = wld_f[keep_s].astype(np.float32)
                kq = q_s[keep_s]
                km = mate_ok[keep_s].astype(np.uint8)
                kk = kind_ok[keep_s]
                _accum_telemetry(kb, kt, kw, kq, km, kk)
                out_board_parts.append(kb)
                out_stm_parts.append(ks)
                out_td0_parts.append(kt)
                out_wld_parts.append(kw)
                out_qpol_parts.append(kq)
                out_mate_parts.append(km)
                out_kind_parts.append(kk)

    # ---- Multi-Member Duplicate Groups ----
    multi_groups = np.flatnonzero(group_counts > 1)
    if len(multi_groups) > 0:
        m_cap = len(multi_groups)
        m_board = np.empty((m_cap, 2, PACKED_BYTES), dtype=np.uint8)
        m_stm = np.empty((m_cap,), dtype=np.int8)
        m_td0 = np.empty((m_cap, 3), dtype=np.float32)
        m_wld = np.empty((m_cap, 3), dtype=np.float32)
        m_qpol = np.empty((m_cap, HW), dtype=np.int16)
        m_mate = np.empty((m_cap,), dtype=np.uint8)
        m_kind = np.empty((m_cap,), dtype=np.uint8)
        m_cur = 0

        for g in multi_groups:
            st = int(group_starts[g])
            cnt = int(group_counts[g])
            idxs = [int(x) for x in order[st : st + cnt]]
            idxs.sort(key=lambda idx: (int(recs["source_id"][idx]), int(recs["row_seq"][idx])))

            stats["merged_groups"] += 1
            src_ids = {int(recs["source_id"][idx]) for idx in idxs}
            n_merges = cnt - 1
            if len(src_ids) == 1:
                stats["intra_source_d4_merges"] += n_merges
            else:
                stats["cross_source_d4_merges"] += n_merges

            rep_idx = idxs[0]
            b2 = recs["board"][rep_idx]
            unp = np.unpackbits(b2, axis=1, count=HW, bitorder="big")
            own_c = unp[0]
            opp_c = unp[1]
            occ_c = (own_c | opp_c).astype(bool)
            stones_c = int(own_c.sum()) + int(opp_c.sum())

            mate_idxs = [idx for idx in idxs if bool(recs["is_mate"][idx])]
            if mate_idxs:
                mate_flag = True
                pos_mates = [idx for idx in mate_idxs if int(recs["mate_sign"][idx]) > 0]
                neg_mates = [idx for idx in mate_idxs if int(recs["mate_sign"][idx]) < 0]
                if pos_mates and neg_mates:
                    stats["mate_sign_conflicts"] += 1
                    max_pri = max(int(recs["priority"][idx]) for idx in mate_idxs)
                    top = [idx for idx in mate_idxs if int(recs["priority"][idx]) == max_pri]
                    top_pos = [idx for idx in top if int(recs["mate_sign"][idx]) > 0]
                    top_neg = [idx for idx in top if int(recs["mate_sign"][idx]) < 0]
                    if top_pos and top_neg:
                        w_pos = sum(float(recs["weight"][idx]) for idx in top_pos)
                        w_neg = sum(float(recs["weight"][idx]) for idx in top_neg)
                        if w_pos > w_neg or (w_pos == w_neg and len(top_pos) >= len(top_neg)):
                            chosen = top_pos
                        else:
                            chosen = top_neg
                    else:
                        chosen = top_pos if top_pos else top_neg
                else:
                    chosen = mate_idxs
            else:
                mate_flag = False
                chosen = idxs

            w_arr = np.array([float(recs["weight"][idx]) for idx in chosen], dtype=np.float64)
            w_sum = float(w_arr.sum())
            wld_f = np.zeros(3, dtype=np.float64)
            td0_f = np.zeros(3, dtype=np.float64)
            pol_f = np.zeros(HW, dtype=np.float64)
            for idx, wt in zip(chosen, w_arr):
                wld_f += wt * recs["wld"][idx].astype(np.float64)
                td0_f += wt * recs["td0"][idx].astype(np.float64)
                p_row = recs["pol_u16"][idx].astype(np.float64)
                p_row_s = float(p_row.sum())
                if p_row_s > 0.0:
                    pol_f += wt * (p_row / p_row_s)
            wld_f /= w_sum
            td0_f /= w_sum
            pol_f /= w_sum

            best_pri = max(int(recs["priority"][idx]) for idx in chosen)
            pri_chosen = [idx for idx in chosen if int(recs["priority"][idx]) == best_pri]
            kind_weights: dict[int, float] = {}
            for idx in pri_chosen:
                kid = int(recs["source_kind"][idx])
                kind_weights[kid] = kind_weights.get(kid, 0.0) + float(recs["weight"][idx])
            kind_id = max(kind_weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]

            # Prefer non-zero STM from highest-priority chosen member (fallback to stone parity)
            stm_v = int(recs["stm"][pri_chosen[0]])
            if stm_v == 0:
                for idx in pri_chosen:
                    if int(recs["stm"][idx]) != 0:
                        stm_v = int(recs["stm"][idx])
                        break

            wld_f = np.clip(wld_f, 0.0, 1.0)
            ws = float(wld_f.sum())
            td0_f = np.clip(td0_f, 0.0, 1.0)
            ts = float(td0_f.sum())
            if not (math.isfinite(ws) and ws > 0.0 and math.isfinite(ts) and ts > 0.0):
                stats["post_merge_invalid_dropped"] += 1
                continue
            wld_f /= ws
            td0_f /= ts

            if (
                drop_long_draw_min_stones > 0
                and not mate_flag
                and stones_c > drop_long_draw_min_stones
                and abs(float(wld_f[0] - wld_f[1])) < drop_long_draw_max_margin
            ):
                stats["post_merge_long_draw_dropped"] += 1
                continue

            pol_clean, ok_p = sanitize_policy_row(pol_f.astype(np.float32), occ_c)
            if not ok_p:
                stats["post_merge_invalid_dropped"] += 1
                continue
            if stabilizer_avg:
                pol_clean = stabilizer_average_policy(own_c, opp_c, pol_clean, perms)
                pol_clean, ok_p = sanitize_policy_row(pol_clean, occ_c)
                if not ok_p:
                    stats["post_merge_invalid_dropped"] += 1
                    continue

            q_i, ok_q = quantize_policy_largest_remainder(pol_clean, occ_c, target_sum=policy_sum)
            if not ok_q:
                stats["post_merge_invalid_dropped"] += 1
                continue

            m_board[m_cur] = b2
            m_stm[m_cur] = stm_v
            m_td0[m_cur] = td0_f.astype(np.float32)
            m_wld[m_cur] = wld_f.astype(np.float32)
            m_qpol[m_cur] = q_i
            m_mate[m_cur] = 1 if mate_flag else 0
            m_kind[m_cur] = kind_id
            m_cur += 1

        if m_cur > 0:
            _accum_telemetry(
                m_board[:m_cur], m_td0[:m_cur], m_wld[:m_cur], m_qpol[:m_cur], m_mate[:m_cur], m_kind[:m_cur]
            )
            out_board_parts.append(m_board[:m_cur])
            out_stm_parts.append(m_stm[:m_cur])
            out_td0_parts.append(m_td0[:m_cur])
            out_wld_parts.append(m_wld[:m_cur])
            out_qpol_parts.append(m_qpol[:m_cur])
            out_mate_parts.append(m_mate[:m_cur])
            out_kind_parts.append(m_kind[:m_cur])

    if not out_board_parts:
        return empty_arrays, stats

    all_board = np.concatenate(out_board_parts, axis=0) if len(out_board_parts) > 1 else out_board_parts[0]
    out_board_parts.clear()
    all_stm = np.concatenate(out_stm_parts, axis=0) if len(out_stm_parts) > 1 else out_stm_parts[0]
    out_stm_parts.clear()
    all_td0 = np.concatenate(out_td0_parts, axis=0) if len(out_td0_parts) > 1 else out_td0_parts[0]
    out_td0_parts.clear()
    all_wld = np.concatenate(out_wld_parts, axis=0) if len(out_wld_parts) > 1 else out_wld_parts[0]
    out_wld_parts.clear()
    all_qpol = np.concatenate(out_qpol_parts, axis=0) if len(out_qpol_parts) > 1 else out_qpol_parts[0]
    out_qpol_parts.clear()
    all_mate = np.concatenate(out_mate_parts, axis=0) if len(out_mate_parts) > 1 else out_mate_parts[0]
    out_mate_parts.clear()
    all_kind = np.concatenate(out_kind_parts, axis=0) if len(out_kind_parts) > 1 else out_kind_parts[0]
    out_kind_parts.clear()

    total_kept = len(all_board)
    stats["unique_kept"] = total_kept

    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_kept)
    return {
        "board": all_board[perm],
        "stm": all_stm[perm],
        "td0": all_td0[perm],
        "wld": all_wld[perm],
        "qpol": all_qpol[perm],
        "is_mate": all_mate[perm],
        "source_kind": all_kind[perm],
    }, stats


def _process_bucket_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable Pass 2 worker for one hash bucket (with single-pass zero-leakage validation)."""
    bucket_id: int = task["bucket_id"]
    bucket_paths: list[str] = task["bucket_paths"]
    stage_dir: str = task["stage_dir"]
    shard_size: int = task["shard_size"]
    policy_sum: int = task["policy_sum"]
    stabilizer_avg: bool = task["stabilizer_avg"]
    drop_min_stones: int = task["drop_long_draw_min_stones"]
    drop_max_margin: float = task["drop_long_draw_max_margin"]
    bucket_seed: int = task["bucket_seed"]
    excluded_s59: np.ndarray = task["excluded_s59"]

    perms, _ = _build_d4_tables()
    parts = [
        np.fromfile(bp, dtype=BUCKET_DTYPE)
        for bp in bucket_paths
        if os.path.isfile(bp) and os.path.getsize(bp) > 0
    ]
    if not parts:
        recs = np.empty((0,), dtype=BUCKET_DTYPE)
    elif len(parts) == 1:
        recs = parts[0]
    else:
        recs = np.concatenate(parts, axis=0)
    del parts

    arrays, stats = _dedup_bucket_records(
        recs,
        perms=perms,
        stabilizer_avg=stabilizer_avg,
        policy_sum=policy_sum,
        drop_long_draw_min_stones=drop_min_stones,
        drop_long_draw_max_margin=drop_max_margin,
        seed=bucket_seed,
    )
    del recs

    # Emit full shard_size chunks directly to staging with single-pass zero-leakage check (P1-2)
    n_kept = stats["unique_kept"]
    n_full = n_kept // shard_size
    staged_shards: list[dict[str, Any]] = []
    for s_idx in range(n_full):
        lo = s_idx * shard_size
        hi = lo + shard_size
        st_path = os.path.join(stage_dir, f"b{bucket_id:04d}_s{s_idx:05d}.npz")
        info = _write_validated_shard(
            st_path,
            arrays["board"][lo:hi],
            arrays["stm"][lo:hi],
            arrays["td0"][lo:hi],
            arrays["wld"][lo:hi],
            arrays["qpol"][lo:hi],
            policy_sum=policy_sum,
            excluded_s59=excluded_s59,
        )
        info["staged_path"] = st_path
        staged_shards.append(info)

    tail_start = n_full * shard_size
    tail_path = ""
    tail_rows = n_kept - tail_start
    if tail_rows > 0:
        tail_path = os.path.join(stage_dir, f"b{bucket_id:04d}_tail.npz")
        np.savez(
            tail_path,
            board=arrays["board"][tail_start:],
            stm=arrays["stm"][tail_start:],
            td0=arrays["td0"][tail_start:],
            wld=arrays["wld"][tail_start:],
            qpol=arrays["qpol"][tail_start:],
        )

    return {
        "bucket_id": bucket_id,
        "staged_shards": staged_shards,
        "tail_path": tail_path,
        "tail_rows": tail_rows,
        "stats": stats,
    }


def _quantile_from_hist(hist: np.ndarray, q: float, *, scale: float = 1.0, discrete: bool = False) -> float:
    total = int(hist.sum())
    if total == 0:
        return 0.0
    target = q * (total - 1) if discrete else q * total
    cdf = np.cumsum(hist)
    idx = int(np.searchsorted(cdf, target, side="right" if discrete else "left"))
    idx = min(len(hist) - 1, max(0, idx))
    if discrete:
        return float(idx)
    return float((idx + 0.5) / len(hist) * scale)


def _prepare_output_dir(output_dir: str, overwrite: bool) -> list[str]:
    os.makedirs(output_dir, exist_ok=True)
    existing = _list_npz_files_literal(output_dir)
    if existing and not overwrite:
        raise FileExistsError(
            f"Output directory {output_dir!r} already contains {len(existing)} .npz shard(s). "
            f"Pass --overwrite or choose a fresh directory."
        )
    return existing


def _build_source_params(src: SourceSpec, cfg: UnifyConfig) -> dict[str, Any]:
    return {
        "val_kd_alpha": float(_resolve_param(src.val_kd_alpha, cfg.val_kd_alpha)),
        "mate_val_kd_alpha": float(_resolve_param(src.mate_val_kd_alpha, cfg.mate_val_kd_alpha)),
        "pol_kd_alpha": float(_resolve_param(src.pol_kd_alpha, cfg.pol_kd_alpha)),
        "mate_margin_thresh": float(_resolve_param(src.mate_margin_thresh, cfg.mate_margin_thresh)),
        "ab_cp_temp": float(_resolve_param(src.ab_cp_temp, cfg.ab_cp_temp)),
        "ab_mate_score_thresh": int(_resolve_param(src.ab_mate_score_thresh, cfg.ab_mate_score_thresh)),
        "mate_pol_ab_weight": float(_resolve_param(src.mate_pol_ab_weight, cfg.mate_pol_ab_weight)),
        "legacy_mate_margin": float(_resolve_param(src.legacy_mate_margin, cfg.legacy_mate_margin)),
        "legacy_mate_min_wl": float(_resolve_param(src.legacy_mate_min_wl, cfg.legacy_mate_min_wl)),
        "legacy_mate_max_draw": float(_resolve_param(src.legacy_mate_max_draw, cfg.legacy_mate_max_draw)),
        "legacy_val_kd_alpha": float(_resolve_param(src.legacy_val_kd_alpha, cfg.legacy_val_kd_alpha)),
        "legacy_pol_kd_alpha": float(_resolve_param(src.legacy_pol_kd_alpha, cfg.legacy_pol_kd_alpha)),
        "legacy_heuristic_fallback": bool(_resolve_param(src.legacy_heuristic_fallback, cfg.legacy_heuristic_fallback)),
        "preblended_mate_margin": float(_resolve_param(src.preblended_mate_margin, cfg.preblended_mate_margin)),
    }


def unify_dataset(cfg: UnifyConfig) -> dict[str, Any]:
    """Run the full two-pass unified dataset cleaning & harmonization pipeline."""
    t0 = time.time()
    validate_config(cfg)
    existing_out_npz = _prepare_output_dir(cfg.output_dir, cfg.overwrite)

    perms, inv_perms = _build_d4_tables()
    excluded_keys = load_excluded_book_keys(cfg.exclude_books, inv_perms) if cfg.exclude_books else set()
    excluded_s59 = _bytes58_set_to_sorted_s59(excluded_keys)

    out_abs = os.path.abspath(cfg.output_dir)
    if cfg.temp_dir:
        os.makedirs(cfg.temp_dir, exist_ok=True)
        temp_parent = os.path.abspath(cfg.temp_dir)
    else:
        temp_parent = os.path.dirname(out_abs) or None
    temp_root = tempfile.mkdtemp(prefix=".unify_tmp_", dir=temp_parent)
    bucket_dir = os.path.join(temp_root, "buckets")
    stage_dir = os.path.join(temp_root, "staged")
    os.makedirs(bucket_dir, exist_ok=True)
    os.makedirs(stage_dir, exist_ok=True)

    per_source_reports: dict[str, dict[str, Any]] = {}
    bucket_file_lists: list[list[str]] = [[] for _ in range(cfg.num_buckets)]

    try:
        # ================= PASS 1: Plan shard items (parallel for streaming, in-process for content_index) =================
        parallel_items: list[dict[str, Any]] = []
        inproc_sources: list[tuple[int, SourceSpec, list[str], dict[str, Any], dict[bytes, tuple[int, int]] | None]] = []

        for src_id, src in enumerate(cfg.sources):
            src_shards = _list_source_shards(src.src_dir)
            src_priority = DEFAULT_SOURCE_PRIORITY[src.kind] if src.priority is None else int(src.priority)
            params = _build_source_params(src, cfg)

            per_source_reports[src.name] = {
                "name": src.name,
                "kind": src.kind,
                "teacher_mode": src.teacher_mode if src.kind in ("mcts", "ab_legacy_relabel") else "none",
                "weight": float(src.weight),
                "priority": src_priority,
                "num_shards": len(src_shards),
                "raw_rows": 0,
                "invalid_dropped": 0,
                "leak_excluded": 0,
                "long_draw_dropped": 0,
                "kept_pre_dedup": 0,
                "exact_mate_rows": 0,
                "details": {},
            }

            raw_ab_mates = None
            if src.kind == "ab_legacy_relabel" and src.raw_ab_dir:
                raw_ab_mates = load_raw_ab_mate_lookup(
                    src.raw_ab_dir, inv_perms, perms, ab_mate_score_thresh=params["ab_mate_score_thresh"]
                )

            if src.kind in ("mcts", "ab_legacy_relabel") and src.teacher_mode == "content_index":
                inproc_sources.append((src_id, src, src_shards, params, raw_ab_mates))
                continue

            teacher_map: dict[str, str] = {}
            if src.kind in ("mcts", "ab_legacy_relabel"):
                teacher_map = _resolve_paired_teacher_shards(src_shards, src.teacher_dir, src.name)

            meta_all, meta_per_shard = (None, {})
            meta_offset = 0
            if src.kind == "ab_fast":
                meta_all, meta_per_shard = _load_ab_fast_meta_for_shards(src_shards, src.meta_npz)
                if meta_all is not None:
                    mv_all = meta_all.get("ab_move", meta_all.get("ab_best_move"))
                    if mv_all is not None:
                        m_idx_all = np.flatnonzero(
                            (meta_all["ab_exact"].astype(np.int64, copy=False) == 1)
                            & (np.abs(meta_all["ab_sc"].astype(np.int64, copy=False)) >= params["ab_mate_score_thresh"])
                        )
                        _validate_ab_move_array(np.asarray(mv_all), m_idx_all, label=src.meta_npz)

            for shard_idx, sf in enumerate(src_shards):
                meta_slice_in = None
                if meta_all is not None:
                    with np.load(sf, allow_pickle=False) as sd_len:
                        n_sh = len(sd_len["binaryInputNCHWPacked"])
                    end = meta_offset + n_sh
                    meta_slice_in = {}
                    for k, arr in meta_all.items():
                        if end > len(arr):
                            raise ValueError(
                                f"meta_npz row count ({len(arr)}) smaller than cumulative ab_fast shard rows ({end} at {sf})"
                            )
                        meta_slice_in[k] = arr[meta_offset:end]
                    meta_offset = end

                parallel_items.append(
                    {
                        "src_id": src_id,
                        "src_name": src.name,
                        "src_kind": src.kind,
                        "src_priority": src_priority,
                        "src_weight": float(src.weight),
                        "shard_idx": shard_idx,
                        "sf": sf,
                        "params": params,
                        "teacher_path": teacher_map.get(sf, ""),
                        "teacher_manifest": src.teacher_manifest,
                        "raw_ab_mates": raw_ab_mates,
                        "meta_slice_in": meta_slice_in,
                        "meta_shard_path": meta_per_shard.get(sf, ""),
                    }
                )

            if src.kind == "ab_fast" and meta_all is not None:
                expected_len = len(meta_all["ab_sc"])
                if meta_offset != expected_len:
                    raise ValueError(
                        f"ab_fast source {src.name!r}: meta_npz length {expected_len} != total shard rows {meta_offset}"
                    )

        need_p1_pool = bool(parallel_items) and min(cfg.workers, len(parallel_items)) > 1
        need_p2_pool = cfg.workers > 1 and cfg.num_buckets > 1
        shared_pool = (
            ProcessPoolExecutor(max_workers=cfg.workers) if (need_p1_pool or need_p2_pool) else None
        )
        try:
            # Execute streaming/parallel Pass 1 items
            if parallel_items:
                n_p1_workers = min(cfg.workers, len(parallel_items))
                if n_p1_workers > 1 and shared_pool is not None:
                    worker_batches: list[list[dict[str, Any]]] = [[] for _ in range(n_p1_workers)]
                    for idx_it, it in enumerate(parallel_items):
                        worker_batches[idx_it % n_p1_workers].append(it)
                    p1_tasks = [
                        {
                            "worker_id": w,
                            "items": worker_batches[w],
                            "bucket_dir": bucket_dir,
                            "num_buckets": cfg.num_buckets,
                            "excluded_s59": excluded_s59,
                            "drop_long_draw_min_stones": cfg.drop_long_draw_min_stones,
                            "drop_long_draw_max_margin": cfg.drop_long_draw_max_margin,
                        }
                        for w in range(n_p1_workers)
                    ]
                    p1_results = list(shared_pool.map(_pass1_worker_batch, p1_tasks))
                else:
                    p1_results = [
                        _pass1_worker_batch(
                            {
                                "worker_id": 0,
                                "items": parallel_items,
                                "bucket_dir": bucket_dir,
                                "num_buckets": cfg.num_buckets,
                                "excluded_s59": excluded_s59,
                                "drop_long_draw_min_stones": cfg.drop_long_draw_min_stones,
                                "drop_long_draw_max_margin": cfg.drop_long_draw_max_margin,
                            }
                        )
                    ]

                for res in sorted(p1_results, key=lambda r: r["worker_id"]):
                    for b, bp in enumerate(res["bucket_paths"]):
                        bucket_file_lists[b].append(bp)
                    for sname, agg in res["per_source"].items():
                        srep = per_source_reports[sname]
                        for k in (
                            "raw_rows",
                            "invalid_dropped",
                            "leak_excluded",
                            "long_draw_dropped",
                            "kept_pre_dedup",
                            "exact_mate_rows",
                        ):
                            srep[k] += agg[k]
                        for dk, dv in agg["details"].items():
                            srep["details"][dk] = srep["details"].get(dk, 0) + int(dv)

            # Execute opt-in `content_index` sources in-process (one source at a time to bound RAM)
            if inproc_sources:
                c_bucket_paths = [os.path.join(bucket_dir, f"inproc_b{b:04d}.bin") for b in range(cfg.num_buckets)]
                c_handles = [open(bp, "wb") for bp in c_bucket_paths]
                try:
                    for src_id, src, src_shards, params, raw_ab_mates in inproc_sources:
                        src_priority = DEFAULT_SOURCE_PRIORITY[src.kind] if src.priority is None else int(src.priority)
                        teacher_index = _load_teacher_index_for_source(src, perms, inv_perms)
                        srep = per_source_reports[src.name]
                        for shard_idx, sf in enumerate(src_shards):
                            recs, counts = _process_one_shard_into_recs(
                                src_id=src_id,
                                shard_idx=shard_idx,
                                sf=sf,
                                src_kind=src.kind,
                                src_priority=src_priority,
                                src_weight=float(src.weight),
                                params=params,
                                inv_perms=inv_perms,
                                excluded_s59=excluded_s59,
                                drop_min_stones=cfg.drop_long_draw_min_stones,
                                drop_max_margin=cfg.drop_long_draw_max_margin,
                                teacher_index=teacher_index,
                                raw_ab_mates=raw_ab_mates,
                            )
                            _write_recs_to_bucket_handles(recs, c_handles, cfg.num_buckets)
                            for k in (
                                "raw_rows",
                                "invalid_dropped",
                                "leak_excluded",
                                "long_draw_dropped",
                                "kept_pre_dedup",
                                "exact_mate_rows",
                            ):
                                srep[k] += counts[k]
                            for dk, dv in counts["details"].items():
                                srep["details"][dk] = srep["details"].get(dk, 0) + int(dv)
                        del teacher_index
                finally:
                    for h in c_handles:
                        h.close()
                for b, bp in enumerate(c_bucket_paths):
                    bucket_file_lists[b].append(bp)

            # ================= PASS 2: Per-Bucket Dedup, Merge, Quantize, Validate & Stage =================
            tasks = [
                {
                    "bucket_id": b,
                    "bucket_paths": bucket_file_lists[b],
                    "stage_dir": stage_dir,
                    "shard_size": cfg.shard_size,
                    "policy_sum": cfg.policy_sum,
                    "stabilizer_avg": cfg.stabilizer_avg,
                    "drop_long_draw_min_stones": cfg.drop_long_draw_min_stones,
                    "drop_long_draw_max_margin": cfg.drop_long_draw_max_margin,
                    "bucket_seed": int((cfg.seed * 1_000_003 + b * 97_531 + 17) & ((1 << 63) - 1)),
                    "excluded_s59": excluded_s59,
                }
                for b in range(cfg.num_buckets)
            ]

            if need_p2_pool and shared_pool is not None:
                bucket_results = list(shared_pool.map(_process_bucket_worker, tasks))
            else:
                bucket_results = [_process_bucket_worker(t) for t in tasks]
        finally:
            if shared_pool is not None:
                shared_pool.shutdown(wait=True)

        # Delete raw temp buckets immediately to free disk before tail assembly
        for blist in bucket_file_lists:
            for bp in blist:
                if os.path.exists(bp):
                    os.remove(bp)

        # Aggregate telemetry across buckets
        tot_unique = 0
        tot_merged_groups = 0
        tot_intra = 0
        tot_cross = 0
        tot_mate_kept = 0
        tot_mate_conflicts = 0
        tot_pm_ld = 0
        tot_pm_inv = 0
        kind_counts = [0, 0, 0, 0]
        stones_hist = np.zeros(HW + 1, dtype=np.int64)
        wld_td4_sum = np.zeros(3, dtype=np.float64)
        wld_td0_sum = np.zeros(3, dtype=np.float64)
        pol_nz_sum = 0
        pol_top1_sum = 0.0
        pol_ent_sum = 0.0
        pol_top1_hist = np.zeros(_HIST_BINS, dtype=np.int64)
        pol_ent_hist = np.zeros(_HIST_BINS, dtype=np.int64)

        staged_full: list[dict[str, Any]] = []
        tail_paths: list[str] = []

        for res in sorted(bucket_results, key=lambda r: r["bucket_id"]):
            st = res["stats"]
            tot_unique += st["unique_kept"]
            tot_merged_groups += st["merged_groups"]
            tot_intra += st["intra_source_d4_merges"]
            tot_cross += st["cross_source_d4_merges"]
            tot_mate_kept += st["exact_mate_kept"]
            tot_mate_conflicts += st["mate_sign_conflicts"]
            tot_pm_ld += st["post_merge_long_draw_dropped"]
            tot_pm_inv += st["post_merge_invalid_dropped"]
            for ki in range(4):
                kind_counts[ki] += st["kind_counts"][ki]
            stones_hist += st["stones_hist"]
            wld_td4_sum += st["wld_td4_sum"]
            wld_td0_sum += st["wld_td0_sum"]
            pol_nz_sum += st["pol_nonzeros_sum"]
            pol_top1_sum += st["pol_top1_sum"]
            pol_ent_sum += st["pol_ent_sum"]
            pol_top1_hist += st["pol_top1_hist"]
            pol_ent_hist += st["pol_ent_hist"]
            staged_full.extend(res["staged_shards"])
            if res["tail_path"]:
                tail_paths.append(res["tail_path"])

        if tot_unique == 0:
            raise RuntimeError("Unified pipeline produced 0 valid unique rows after filtering and deduplication.")

        # Publish already-validated staged full shards directly (zero redundant decompression - P1-2)
        shard_records: list[dict[str, Any]] = []
        written_paths: set[str] = set()
        shard_counter = 0

        for item in staged_full:
            out_name = f"unified_{shard_counter:04d}.npz"
            out_path = os.path.join(cfg.output_dir, out_name)
            os.replace(item["staged_path"], out_path)
            written_paths.add(os.path.realpath(out_path))
            shard_records.append(
                {"filename": out_name, "rows": int(item["rows"]), "sha256": item["sha256"]}
            )
            shard_counter += 1

        if tail_paths:
            t_b, t_s, t_td0, t_wld, t_q = [], [], [], [], []
            for tp in tail_paths:
                with np.load(tp, allow_pickle=False) as td:
                    t_b.append(td["board"])
                    t_s.append(td["stm"])
                    t_td0.append(td["td0"])
                    t_wld.append(td["wld"])
                    t_q.append(td["qpol"])
            all_b = np.concatenate(t_b, axis=0)
            all_s = np.concatenate(t_s, axis=0)
            all_td0 = np.concatenate(t_td0, axis=0)
            all_wld = np.concatenate(t_wld, axis=0)
            all_q = np.concatenate(t_q, axis=0)
            del t_b, t_s, t_td0, t_wld, t_q

            rng_tail = np.random.default_rng(cfg.seed)
            t_perm = rng_tail.permutation(len(all_b))
            all_b = all_b[t_perm]
            all_s = all_s[t_perm]
            all_td0 = all_td0[t_perm]
            all_wld = all_wld[t_perm]
            all_q = all_q[t_perm]

            for lo in range(0, len(all_b), cfg.shard_size):
                hi = min(len(all_b), lo + cfg.shard_size)
                out_name = f"unified_{shard_counter:04d}.npz"
                out_path = os.path.join(cfg.output_dir, out_name)
                rec = _write_validated_shard(
                    out_path,
                    all_b[lo:hi],
                    all_s[lo:hi],
                    all_td0[lo:hi],
                    all_wld[lo:hi],
                    all_q[lo:hi],
                    policy_sum=cfg.policy_sum,
                    excluded_s59=excluded_s59,
                )
                written_paths.add(os.path.realpath(out_path))
                shard_records.append(rec)
                shard_counter += 1

        # Remove stale trailing .npz files only after all new shards are safely published
        if cfg.overwrite:
            for old_f in existing_out_npz:
                if os.path.realpath(old_f) not in written_paths and os.path.exists(old_f):
                    os.remove(old_f)

        # Build comprehensive audit manifest
        tot_raw = sum(r["raw_rows"] for r in per_source_reports.values())
        tot_inv = sum(r["invalid_dropped"] for r in per_source_reports.values())
        tot_leak = sum(r["leak_excluded"] for r in per_source_reports.values())
        tot_ld_pass1 = sum(r["long_draw_dropped"] for r in per_source_reports.values())
        tot_routed = sum(r["kept_pre_dedup"] for r in per_source_reports.values())

        mcts_rows = kind_counts[SOURCE_KIND_TO_ID["mcts"]]
        ab_rows = kind_counts[SOURCE_KIND_TO_ID["ab_fast"]] + kind_counts[SOURCE_KIND_TO_ID["ab_legacy_relabel"]]
        preblended_rows = kind_counts[SOURCE_KIND_TO_ID["preblended"]]
        ab_frac = ab_rows / float(tot_unique)
        mcts_frac = mcts_rows / float(tot_unique)
        preblended_frac = preblended_rows / float(tot_unique)
        both_present = (mcts_rows > 0) and (ab_rows > 0)
        balance_warning = bool(
            both_present and not (0.45 <= ab_frac <= 0.55 and 0.45 <= mcts_frac <= 0.55)
        )
        balance_msg = (
            f"MCTS/AB composition outside [0.45, 0.55]: mcts_fraction={mcts_frac:.4f}, ab_fraction={ab_frac:.4f}"
            if balance_warning
            else None
        )

        nz_stones = np.flatnonzero(stones_hist > 0)
        stones_min = int(nz_stones[0]) if len(nz_stones) > 0 else 0
        stones_max = int(nz_stones[-1]) if len(nz_stones) > 0 else 0
        stones_mean = float(np.sum(np.arange(HW + 1, dtype=np.float64) * stones_hist) / float(tot_unique))
        gt70_count = int(stones_hist[71:].sum())

        manifest: dict[str, Any] = {
            "schema_version": 2,
            "bucket_record_bytes": int(BUCKET_DTYPE.itemsize),
            "config": asdict(cfg),
            "sources": per_source_reports,
            "totals": {
                "raw_rows": int(tot_raw),
                "invalid_dropped": int(tot_inv),
                "leak_excluded": int(tot_leak),
                "long_draw_dropped_pass1": int(tot_ld_pass1),
                "post_merge_long_draw_dropped": int(tot_pm_ld),
                "long_draw_dropped": int(tot_ld_pass1 + tot_pm_ld),
                "post_merge_invalid_dropped": int(tot_pm_inv),
                "routed_to_buckets": int(tot_routed),
                "total_unique_kept": int(tot_unique),
                "merged_groups": int(tot_merged_groups),
                "intra_source_d4_merges": int(tot_intra),
                "cross_source_d4_merges": int(tot_cross),
                "total_d4_merges": int(tot_intra + tot_cross),
                "exact_mate_kept": int(tot_mate_kept),
                "mate_sign_conflicts": int(tot_mate_conflicts),
                "final_leakage_verified_zero": True,
            },
            "composition": {
                "mcts_rows": int(mcts_rows),
                "ab_rows": int(ab_rows),
                "ab_fast_rows": int(kind_counts[SOURCE_KIND_TO_ID["ab_fast"]]),
                "ab_legacy_relabel_rows": int(kind_counts[SOURCE_KIND_TO_ID["ab_legacy_relabel"]]),
                "preblended_rows": int(preblended_rows),
                "mcts_fraction": round(mcts_frac, 6),
                "ab_fraction": round(ab_frac, 6),
                "preblended_fraction": round(preblended_frac, 6),
                "both_mcts_and_ab_present": both_present,
                "balance_warning": balance_warning,
                "balance_warning_message": balance_msg,
            },
            "stats": {
                "stones": {
                    "min": stones_min,
                    "p10": round(_quantile_from_hist(stones_hist, 0.10, discrete=True), 2),
                    "p50": round(_quantile_from_hist(stones_hist, 0.50, discrete=True), 2),
                    "p90": round(_quantile_from_hist(stones_hist, 0.90, discrete=True), 2),
                    "max": stones_max,
                    "mean": round(stones_mean, 4),
                    "gt_70_count": gt70_count,
                    "gt_70_fraction": round(gt70_count / float(tot_unique), 6),
                },
                "wld_td4": {
                    "w": round(float(wld_td4_sum[0] / tot_unique), 6),
                    "l": round(float(wld_td4_sum[1] / tot_unique), 6),
                    "d": round(float(wld_td4_sum[2] / tot_unique), 6),
                },
                "wld_td0": {
                    "w": round(float(wld_td0_sum[0] / tot_unique), 6),
                    "l": round(float(wld_td0_sum[1] / tot_unique), 6),
                    "d": round(float(wld_td0_sum[2] / tot_unique), 6),
                },
                "policy": {
                    "mean_nonzeros": round(pol_nz_sum / float(tot_unique), 4),
                    "mean_top1": round(pol_top1_sum / float(tot_unique), 6),
                    "median_top1": round(_quantile_from_hist(pol_top1_hist, 0.50, scale=1.0), 6),
                    "mean_entropy": round(pol_ent_sum / float(tot_unique), 6),
                    "median_entropy": round(_quantile_from_hist(pol_ent_hist, 0.50, scale=_MAX_ENTROPY), 6),
                },
            },
            "shards": shard_records,
            "elapsed_seconds": round(time.time() - t0, 3),
        }

        manifest_path = os.path.join(cfg.output_dir, "manifest.json")
        tmp_manifest = manifest_path + ".tmp"
        with open(tmp_manifest, "w", encoding="utf-8") as mf:
            json.dump(manifest, mf, indent=2)
        os.replace(tmp_manifest, manifest_path)
        return manifest
    finally:
        shutil.rmtree(temp_root, ignore_errors=True)


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Unified Dataset Cleaning & Harmonization Pipeline for Momoku / KataGomo 15x15 .npz shards"
    )
    ap.add_argument("--config", required=True, help="Path to YAML or JSON manifest config")
    ap.add_argument("--output-dir", default=None, help="Override output_dir from config")
    ap.add_argument("--temp-dir", default=None, help="Override temp directory for intermediate bucket files")
    ap.add_argument("--exclude-books", nargs="*", default=None, help="Override held-out opening book JSONs")
    ap.add_argument("--shard-size", type=int, default=None, help="Override rows per output shard (default 50000)")
    ap.add_argument("--num-buckets", type=int, default=None, help="Override hash partition bucket count (default 16)")
    ap.add_argument("--seed", type=int, default=None, help="Override deterministic shuffle seed (default 42)")
    ap.add_argument("--workers", type=int, default=None, help="Override Pass-1/Pass-2 worker process count")
    ap.add_argument("--policy-sum", type=int, default=None, help="Override int16 policy quantization sum (default 30000)")
    ap.add_argument(
        "--drop-long-draw-min-stones",
        type=int,
        default=None,
        help=(
            "Min stones for conditional long-draw filter (default 0=disabled; setting >0 "
            "introduces P(Draw|stones>N)->0 draw-prior shift and should only be used "
            "intentionally for ablations)"
        ),
    )
    ap.add_argument("--drop-long-draw-max-margin", type=float, default=None, help="Max |W-L| for long-draw filter")
    ap.add_argument("--stabilizer-avg", dest="stabilizer_avg", action="store_true", default=None)
    ap.add_argument("--no-stabilizer-avg", dest="stabilizer_avg", action="store_false")
    ap.add_argument("--overwrite", action="store_true", default=None, help="Allow overwriting existing shards in output_dir")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    cfg = load_config_file(args.config)
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.temp_dir is not None:
        cfg.temp_dir = args.temp_dir
    if args.exclude_books is not None:
        cfg.exclude_books = list(args.exclude_books)
    if args.shard_size is not None:
        cfg.shard_size = args.shard_size
    if args.num_buckets is not None:
        cfg.num_buckets = args.num_buckets
    if args.seed is not None:
        cfg.seed = args.seed
    if args.workers is not None:
        cfg.workers = args.workers
    if args.policy_sum is not None:
        cfg.policy_sum = args.policy_sum
    if args.drop_long_draw_min_stones is not None:
        cfg.drop_long_draw_min_stones = args.drop_long_draw_min_stones
    if args.drop_long_draw_max_margin is not None:
        cfg.drop_long_draw_max_margin = args.drop_long_draw_max_margin
    if args.stabilizer_avg is not None:
        cfg.stabilizer_avg = args.stabilizer_avg
    if args.overwrite is not None:
        cfg.overwrite = args.overwrite

    manifest = unify_dataset(cfg)
    tot = manifest["totals"]
    comp = manifest["composition"]
    print(
        f"UNIFY_DONE: unique={tot['total_unique_kept']:,} / raw={tot['raw_rows']:,} "
        f"(d4_merges={tot['total_d4_merges']:,}, mates={tot['exact_mate_kept']:,}, "
        f"mate_conflicts={tot['mate_sign_conflicts']:,}, leak_excl={tot['leak_excluded']:,}, "
        f"long_draw_drop={tot['long_draw_dropped']:,}) | "
        f"mcts={comp['mcts_fraction']*100:.1f}% ab={comp['ab_fraction']*100:.1f}% "
        f"shards={len(manifest['shards'])} in {manifest['elapsed_seconds']:.1f}s",
        flush=True,
    )
    if comp["balance_warning"]:
        print(f"WARNING: {comp['balance_warning_message']}", file=sys.stderr, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
