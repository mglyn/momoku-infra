#!/usr/bin/env python3
"""Unified Dataset Cleaning & Harmonization Pipeline (`datagen/unify_dataset.py`).

Harmonizes heterogeneous Momoku / KataGomo 15x15 Freestyle `.npz` training sources
(`mcts`, `ab_fast`, `ab_legacy_relabel`, `preblended`) into a single deduplicated,
leakage-free, audited dataset directly consumable by `GpuKatagoTensorDataset` and
`BatchedKatagoNumpyDataset`.

Key guarantees:
  1. Source-aware value & policy harmonization:
     - `mcts`: exact mate (`|W-L| >= 0.985`) -> `0.15*b24 + 0.85*search`,
       normal -> `0.60*b24 + 0.40*search`; policy -> `0.70*b24 + 0.30*search`.
     - `ab_fast`: exact AB mate (`exact==1 & |ab_sc|>=20000`) -> `0.85*AB_one_hot + 0.15*b24`
       AND policy injection `(1-w)*b24 + w*one_hot(ab_pt)` when `ab_pt` is legal/empty;
       exact AB non-mate -> `0.65*b24 + 0.25*AB_cp_wld(T=260) + 0.10*game_outcome`;
       non-exact/perturbed -> `0.85*b24 + 0.15*game_outcome`.
     - `ab_legacy_relabel`: recovers legacy AB forced mates (via `raw_ab_dir` or calibrated
       margin/draw heuristic) to `0.85*sign_mate + 0.15*b24` instead of double-blend dilution,
       and applies single-stage `legacy_val_kd_alpha` (default 0.40) on non-mates.
     - `preblended`: preserves harmonized targets for pure dedup/filter/audit passes.
  2. Memory-bounded two-pass hash-partitioned global D4 canonical deduplication:
     - Pass 1 streams shards, harmonizes targets, excludes held-out opening books across all
       8 D4 symmetries, filters long-draw endgame tails, canonicalizes D4 board+policy frames,
       and partitions records by `blake2b(d4_key) % num_buckets` into temp bucket files.
     - Pass 2 deduplicates each bucket in bounded RAM with exact 59-byte `(canon_own, canon_opp,
       stm)` keys, exact-mate priority merging (never letting non-mates dilute proven mates),
       mate-sign conflict accounting, optional stabilizer orbit averaging, deterministic shuffling,
       and largest-remainder `int16` quantization summing to `policy_sum` (default `30000`).
  3. Strict pre-write validation & comprehensive `manifest.json` audit report.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
import gzip
import hashlib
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
    clip_and_renorm_wld,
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
    load_authenticated_teacher_cache,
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
ON_BOARD_PACKED = np.packbits(np.ones(HW, dtype=np.uint8), bitorder="big")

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
        ("pol", np.float32, (HW,)),              # 900 B canonicalized normalized policy
    ]
)

_HIST_BINS = 10000
_MAX_ENTROPY = math.log(float(HW))


@dataclass
class SourceSpec:
    name: str
    kind: str
    src_dir: str
    teacher_dir: str = ""
    teacher_manifest: str = ""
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
    preblended_mate_margin: float | None = None
    conflict_tol: float = 1e-3


@dataclass
class UnifyConfig:
    output_dir: str
    sources: list[SourceSpec]
    exclude_books: list[str] = field(default_factory=list)
    shard_size: int = 50000
    num_buckets: int = 16
    seed: int = 42
    workers: int = 1
    policy_sum: int = 30000
    stabilizer_avg: bool = True
    drop_long_draw_min_stones: int = 80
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
    legacy_mate_margin: float = 0.68
    legacy_mate_min_wl: float = 0.70
    legacy_mate_max_draw: float = 0.15
    legacy_val_kd_alpha: float = 0.40
    legacy_pol_kd_alpha: float = 0.70
    preblended_mate_margin: float = 0.985


def _resolve_param(src_val: Any, cfg_val: Any) -> Any:
    return cfg_val if src_val is None else src_val


def _validate_unit_interval(name: str, val: float) -> None:
    if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and 0.0 <= float(val) <= 1.0):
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
        if not (math.isfinite(src.weight) and src.weight > 0.0):
            raise ValueError(f"Source {src.name!r} weight must be finite and > 0, got {src.weight}")
        if not src.src_dir or not os.path.exists(src.src_dir):
            raise FileNotFoundError(f"Source {src.name!r} src_dir not found: {src.src_dir!r}")
        _register_protected(src.src_dir)
        if src.kind in ("mcts", "ab_legacy_relabel"):
            if not src.teacher_dir or not os.path.exists(src.teacher_dir):
                raise FileNotFoundError(f"Source {src.name!r} ({src.kind}) requires existing teacher_dir: {src.teacher_dir!r}")
            _register_protected(src.teacher_dir)
            if src.teacher_manifest:
                if not os.path.isfile(src.teacher_manifest):
                    raise FileNotFoundError(f"Source {src.name!r} teacher_manifest not found: {src.teacher_manifest!r}")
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


def extract_stm_int8(gi: np.ndarray, label: str = "") -> np.ndarray:
    """Extract side-to-move as exact int8 in {-1, 0, 1}, matching GpuKatagoTensorDataset."""
    if gi.ndim != 2 or not (gi.shape[1] == 1 or gi.shape[1] >= 6):
        raise ValueError(f"{label}: invalid globalInputNC shape {gi.shape}, expected (N, 1) or (N, >=6)")
    if gi.shape[1] == 1:
        raw = gi[:, 0]
        if raw.size > 0 and not np.all((raw == -1) | (raw == 0) | (raw == 1)):
            raise ValueError(f"{label}: globalInputNC[:, 0] contains values outside {{-1, 0, 1}}")
        return np.ascontiguousarray(raw.astype(np.int8))
    return np.ascontiguousarray(np.where(gi[:, 5] > 0, 1, -1).astype(np.int8))


def canonicalize_boards_and_policies(
    bin_arr: np.ndarray,
    pol_arr: np.ndarray,
    inv_perms: list[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Transform boards `(N, 3, 29)` and policies `(N, 225)` into canonical D4 orientation.

    Returns:
      - `canon_board`: `(N, 2, 29)` uint8 packed canonical (own, opp) planes
      - `canon_pol`: `(N, 225)` float32 policy aligned to `canon_board`
      - `stones`: `(N,)` uint16 total stone counts
      - `syms`: `(N,)` uint8 winning D4 symmetry index (`inv_perms[s]` maps orig -> canon)
    """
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
    """Load all D4-canonical 58-byte board keys from held-out opening book JSON files.

    Matches `relabel_ab_to_npz.py`'s JSON opening parsing (`openings` / `moves`, `"x,y"`),
    including every prefix from 3 ply up to full opening length (or exact opening length if < 3).
    """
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


def bucket_index_for_key(board_bytes_58: bytes, stm_val: int, num_buckets: int) -> int:
    h = hashlib.blake2b(digest_size=8)
    h.update(board_bytes_58)
    h.update(int(stm_val).to_bytes(1, "little", signed=True))
    return int.from_bytes(h.digest(), "little") % num_buckets


def compute_ab_cp_wld(cp: float, b24_d: float, ab_cp_temp: float = 260.0) -> tuple[float, float, float]:
    """Convert AB centipawn score to WLD using calibrated temperature and b24 draw prior."""
    wr_ab = sigmoid(float(cp) / float(ab_cp_temp))
    max_d = 2.0 * min(wr_ab, 1.0 - wr_ab)
    ab_d = max(0.0, min(max_d, float(b24_d) * (1.0 - abs(2.0 * wr_ab - 1.0))))
    ab_w = wr_ab - 0.5 * ab_d
    ab_l = 1.0 - wr_ab - 0.5 * ab_d
    return ab_w, ab_l, ab_d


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
    """Harmonize MCTS search shard with authenticated b24 teacher targets."""
    n = len(bin_arr)
    out_td0 = np.zeros((n, 3), dtype=np.float32)
    out_wld = np.zeros((n, 3), dtype=np.float32)
    out_pol = np.zeros((n, HW), dtype=np.float32)
    is_mate = np.zeros(n, dtype=bool)
    mate_sign = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=bool)

    sv_ok = valid_wld_mask(gt_arr[:, 16:19])
    td0_ok = valid_wld_mask(gt_arr[:, 0:3])
    tv_ok = valid_wld_mask(teacher_wld)

    n_mate = 0
    n_normal = 0
    for i in range(n):
        if not (sv_ok[i] and tv_ok[i]):
            continue
        own_i, opp_i = unpack_own_opp(bin_arr[i])
        occ_i = (own_i | opp_i).astype(bool)

        sv = np.clip(gt_arr[i, 16:19].astype(np.float64), 0.0, 1.0)
        sv /= float(sv.sum())
        tv = np.clip(teacher_wld[i].astype(np.float64), 0.0, 1.0)
        tv /= float(tv.sum())

        if td0_ok[i]:
            td0 = np.clip(gt_arr[i, 0:3].astype(np.float64), 0.0, 1.0)
            td0 /= float(td0.sum())
        else:
            td0 = sv

        sp, ok_s = sanitize_policy_row(src_pol_arr[i], occ_i)
        tp, ok_t = sanitize_policy_row(teacher_pol[i], occ_i)
        if not (ok_s and ok_t):
            continue

        mate_i = abs(float(sv[0] - sv[1])) >= mate_margin_thresh
        alpha_v = mate_val_kd_alpha if mate_i else val_kd_alpha
        bv = alpha_v * tv + (1.0 - alpha_v) * sv
        bv = np.clip(bv, 0.0, 1.0)
        bv /= float(bv.sum())

        bp = pol_kd_alpha * tp.astype(np.float64) + (1.0 - pol_kd_alpha) * sp.astype(np.float64)
        bp[occ_i] = 0.0
        bp_s = float(bp.sum())
        if not math.isfinite(bp_s) or bp_s <= 0.0:
            continue
        bp /= bp_s

        out_td0[i] = td0.astype(np.float32)
        out_wld[i] = bv.astype(np.float32)
        out_pol[i] = bp.astype(np.float32)
        is_mate[i] = mate_i
        if mate_i:
            mate_sign[i] = 1 if sv[0] > sv[1] else -1
            n_mate += 1
        else:
            n_normal += 1
        valid[i] = True

    return out_td0, out_wld, out_pol, is_mate, mate_sign, valid, {
        "mcts_exact_mate_rows": n_mate,
        "mcts_normal_rows": n_normal,
    }


def harmonize_ab_fast_arrays(
    bin_arr: np.ndarray,
    b24_wld_arr: np.ndarray,
    b24_pol_arr: np.ndarray,
    game_outcome_arr: np.ndarray,
    ab_sc: np.ndarray,
    ab_exact: np.ndarray,
    ab_pt: np.ndarray | None,
    *,
    mate_val_kd_alpha: float = 0.15,
    ab_cp_temp: float = 260.0,
    ab_mate_score_thresh: int = 20000,
    mate_pol_ab_weight: float = 0.50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Harmonize `ab_fast` b24 pure shards with AB search metadata (`ab_sc`, `ab_exact`, `ab_pt`)."""
    n = len(bin_arr)
    out_td0 = np.zeros((n, 3), dtype=np.float32)
    out_wld = np.zeros((n, 3), dtype=np.float32)
    out_pol = np.zeros((n, HW), dtype=np.float32)
    is_mate = np.zeros(n, dtype=bool)
    mate_sign = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=bool)

    b24_ok = valid_wld_mask(b24_wld_arr)
    out_ok = valid_wld_mask(game_outcome_arr)

    diag = {
        "ab_exact_mate_rows": 0,
        "ab_exact_nonmate_rows": 0,
        "ab_nonexact_rows": 0,
        "ab_mate_policy_injected": 0,
        "ab_mate_policy_skipped": 0,
    }

    for i in range(n):
        if not (b24_ok[i] and out_ok[i]):
            continue
        own_i, opp_i = unpack_own_opp(bin_arr[i])
        occ_i = (own_i | opp_i).astype(bool)

        b24_v = np.clip(b24_wld_arr[i].astype(np.float64), 0.0, 1.0)
        b24_v /= float(b24_v.sum())
        ow_v = np.clip(game_outcome_arr[i].astype(np.float64), 0.0, 1.0)
        ow_v /= float(ow_v.sum())

        b24_p, ok_p = sanitize_policy_row(b24_pol_arr[i], occ_i)
        if not ok_p:
            continue
        pol_i = b24_p.astype(np.float64)

        exact_i = int(ab_exact[i]) == 1
        sc_i = int(ab_sc[i])

        if exact_i and abs(sc_i) >= ab_mate_score_thresh:
            sign_i = 1 if sc_i > 0 else -1
            ab_one_hot = np.array([1.0, 0.0, 0.0] if sign_i > 0 else [0.0, 1.0, 0.0], dtype=np.float64)
            bv = (1.0 - mate_val_kd_alpha) * ab_one_hot + mate_val_kd_alpha * b24_v
            is_mate[i] = True
            mate_sign[i] = sign_i
            diag["ab_exact_mate_rows"] += 1

            pt_i = int(ab_pt[i]) if ab_pt is not None else -1
            if 0 <= pt_i < HW and not occ_i[pt_i]:
                pol_i = (1.0 - mate_pol_ab_weight) * pol_i
                pol_i[pt_i] += mate_pol_ab_weight
                diag["ab_mate_policy_injected"] += 1
            else:
                diag["ab_mate_policy_skipped"] += 1
        elif exact_i:
            ab_w, ab_l, ab_d = compute_ab_cp_wld(sc_i, float(b24_v[2]), ab_cp_temp=ab_cp_temp)
            ab_v = np.array([ab_w, ab_l, ab_d], dtype=np.float64)
            bv = 0.65 * b24_v + 0.25 * ab_v + 0.10 * ow_v
            diag["ab_exact_nonmate_rows"] += 1
        else:
            bv = 0.85 * b24_v + 0.15 * ow_v
            diag["ab_nonexact_rows"] += 1

        bv = np.clip(bv, 0.0, 1.0)
        bv /= float(bv.sum())

        pol_i[occ_i] = 0.0
        ps = float(pol_i.sum())
        if not math.isfinite(ps) or ps <= 0.0:
            continue
        pol_i /= ps

        out_td0[i] = ow_v.astype(np.float32)
        out_wld[i] = bv.astype(np.float32)
        out_pol[i] = pol_i.astype(np.float32)
        valid[i] = True

    return out_td0, out_wld, out_pol, is_mate, mate_sign, valid, diag


def load_raw_ab_mate_lookup(
    raw_ab_dir: str,
    inv_perms: list[np.ndarray],
    perms: list[np.ndarray],
    ab_mate_score_thresh: int = 20000,
) -> dict[bytes, tuple[int, int]]:
    """Build exact canonical-board -> (mate_sign, canon_ab_pt) lookup from raw AB files.

    Supports both `momoku_ab_datagen.py` `.jsonl`/`.jsonl.gz` logs and `.npz` shards
    containing `binaryInputNCHWPacked`, `ab_sc`, `ab_exact`, and optional `ab_pt`.
    """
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
                pt = d["ab_pt"] if "ab_pt" in d else None
                mate_idx = np.flatnonzero((ex == 1) & (np.abs(sc) >= ab_mate_score_thresh))
                if len(mate_idx) == 0:
                    continue
                sub_bn = bn[mate_idx]
                _, _, syms = d4_canonical_key_and_sym_from_packed(sub_bn)
                for j, orig_i in enumerate(mate_idx):
                    s = int(syms[j])
                    own, opp = unpack_own_opp(sub_bn[j])
                    inv_p = inv_perms[s]
                    k58 = np.packbits(own[inv_p], bitorder="big").tobytes() + np.packbits(opp[inv_p], bitorder="big").tobytes()
                    sign = 1 if int(sc[orig_i]) > 0 else -1
                    c_pt = -1
                    if pt is not None:
                        raw_pt = int(pt[orig_i])
                        if 0 <= raw_pt < HW:
                            c_pt = int(perms[s][raw_pt])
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
                        c_pt = int(perms[s][mv_cells[ply]]) if ply < len(mv_cells) else -1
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
    legacy_mate_margin: float = 0.68,
    legacy_mate_min_wl: float = 0.70,
    legacy_mate_max_draw: float = 0.15,
    legacy_val_kd_alpha: float = 0.40,
    legacy_pol_kd_alpha: float = 0.70,
    mate_pol_ab_weight: float = 0.50,
    raw_ab_mates: dict[bytes, tuple[int, int]] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Harmonize legacy `relabel_ab_to_npz.py` v6 shards with b24 teacher, recovering forced mates."""
    n = len(bin_arr)
    out_td0 = np.zeros((n, 3), dtype=np.float32)
    out_wld = np.zeros((n, 3), dtype=np.float32)
    out_pol = np.zeros((n, HW), dtype=np.float32)
    is_mate = np.zeros(n, dtype=bool)
    mate_sign = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=bool)

    sv_ok = valid_wld_mask(gt_arr[:, 16:19])
    td0_ok = valid_wld_mask(gt_arr[:, 0:3])
    tv_ok = valid_wld_mask(teacher_wld)

    syms = None
    if raw_ab_mates:
        _, _, syms = d4_canonical_key_and_sym_from_packed(bin_arr)

    diag = {
        "legacy_mates_recovered": 0,
        "legacy_mates_from_raw_ab": 0,
        "legacy_mates_from_heuristic": 0,
        "legacy_nonmate_rows": 0,
    }

    for i in range(n):
        if not (sv_ok[i] and tv_ok[i]):
            continue
        own_i, opp_i = unpack_own_opp(bin_arr[i])
        occ_i = (own_i | opp_i).astype(bool)

        sv = np.clip(gt_arr[i, 16:19].astype(np.float64), 0.0, 1.0)
        sv /= float(sv.sum())
        tv = np.clip(teacher_wld[i].astype(np.float64), 0.0, 1.0)
        tv /= float(tv.sum())

        if td0_ok[i]:
            td0 = np.clip(gt_arr[i, 0:3].astype(np.float64), 0.0, 1.0)
            td0 /= float(td0.sum())
        else:
            td0 = sv

        sp, ok_s = sanitize_policy_row(src_pol_arr[i], occ_i)
        tp, ok_t = sanitize_policy_row(teacher_pol[i], occ_i)
        if not (ok_s and ok_t):
            continue

        mate_found = False
        sign_i = 0
        raw_pt_orig = -1

        if raw_ab_mates:
            assert syms is not None
            s = int(syms[i])
            inv_p = inv_perms[s]
            k58 = np.packbits(own_i[inv_p], bitorder="big").tobytes() + np.packbits(opp_i[inv_p], bitorder="big").tobytes()
            hit = raw_ab_mates.get(k58)
            if hit is not None:
                mate_found = True
                sign_i, canon_pt = hit
                if 0 <= canon_pt < HW:
                    raw_pt_orig = int(inv_p[canon_pt])
                diag["legacy_mates_from_raw_ab"] += 1
        else:
            margin_i = abs(float(sv[0] - sv[1]))
            max_wl_i = max(float(sv[0]), float(sv[1]))
            draw_i = float(sv[2])
            if margin_i >= legacy_mate_margin and max_wl_i >= legacy_mate_min_wl and draw_i <= legacy_mate_max_draw:
                mate_found = True
                sign_i = 1 if sv[0] > sv[1] else -1
                diag["legacy_mates_from_heuristic"] += 1

        if mate_found:
            sign_mate = np.array([1.0, 0.0, 0.0] if sign_i > 0 else [0.0, 1.0, 0.0], dtype=np.float64)
            bv = (1.0 - mate_val_kd_alpha) * sign_mate + mate_val_kd_alpha * tv
            is_mate[i] = True
            mate_sign[i] = sign_i
            diag["legacy_mates_recovered"] += 1
            if 0 <= raw_pt_orig < HW and not occ_i[raw_pt_orig]:
                bp = (1.0 - mate_pol_ab_weight) * tp.astype(np.float64)
                bp[raw_pt_orig] += mate_pol_ab_weight
            else:
                bp = legacy_pol_kd_alpha * tp.astype(np.float64) + (1.0 - legacy_pol_kd_alpha) * sp.astype(np.float64)
        else:
            bv = legacy_val_kd_alpha * tv + (1.0 - legacy_val_kd_alpha) * sv
            bp = legacy_pol_kd_alpha * tp.astype(np.float64) + (1.0 - legacy_pol_kd_alpha) * sp.astype(np.float64)
            diag["legacy_nonmate_rows"] += 1

        bv = np.clip(bv, 0.0, 1.0)
        bv /= float(bv.sum())

        bp[occ_i] = 0.0
        bp_s = float(bp.sum())
        if not math.isfinite(bp_s) or bp_s <= 0.0:
            continue
        bp /= bp_s

        out_td0[i] = td0.astype(np.float32)
        out_wld[i] = bv.astype(np.float32)
        out_pol[i] = bp.astype(np.float32)
        valid[i] = True

    return out_td0, out_wld, out_pol, is_mate, mate_sign, valid, diag


def harmonize_preblended_arrays(
    bin_arr: np.ndarray,
    gt_arr: np.ndarray,
    src_pol_arr: np.ndarray,
    *,
    preblended_mate_margin: float = 0.985,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, int]]:
    """Validate and sanitize already-blended KataGomo shards without re-blending."""
    n = len(bin_arr)
    out_td0 = np.zeros((n, 3), dtype=np.float32)
    out_wld = np.zeros((n, 3), dtype=np.float32)
    out_pol = np.zeros((n, HW), dtype=np.float32)
    is_mate = np.zeros(n, dtype=bool)
    mate_sign = np.zeros(n, dtype=np.int8)
    valid = np.zeros(n, dtype=bool)

    sv_ok = valid_wld_mask(gt_arr[:, 16:19])
    td0_ok = valid_wld_mask(gt_arr[:, 0:3])

    n_mate = 0
    for i in range(n):
        if not sv_ok[i]:
            continue
        own_i, opp_i = unpack_own_opp(bin_arr[i])
        occ_i = (own_i | opp_i).astype(bool)

        sv = np.clip(gt_arr[i, 16:19].astype(np.float64), 0.0, 1.0)
        sv /= float(sv.sum())
        if td0_ok[i]:
            td0 = np.clip(gt_arr[i, 0:3].astype(np.float64), 0.0, 1.0)
            td0 /= float(td0.sum())
        else:
            td0 = sv

        sp, ok_s = sanitize_policy_row(src_pol_arr[i], occ_i)
        if not ok_s:
            continue

        mate_i = abs(float(sv[0] - sv[1])) >= preblended_mate_margin
        out_td0[i] = td0.astype(np.float32)
        out_wld[i] = sv.astype(np.float32)
        out_pol[i] = sp.astype(np.float32)
        is_mate[i] = mate_i
        if mate_i:
            mate_sign[i] = 1 if sv[0] > sv[1] else -1
            n_mate += 1
        valid[i] = True

    return out_td0, out_wld, out_pol, is_mate, mate_sign, valid, {"preblended_exact_mate_rows": n_mate}


def _load_teacher_index_for_source(
    src: SourceSpec,
    perms: list[np.ndarray],
    inv_perms: list[np.ndarray],
) -> TeacherContentIndex:
    cache_files = [src.teacher_dir] if os.path.isfile(src.teacher_dir) else _list_npz_files_literal(src.teacher_dir)
    if not cache_files:
        raise FileNotFoundError(f"No teacher .npz files found in {src.teacher_dir!r} for source {src.name!r}")

    with np.load(cache_files[0], allow_pickle=False) as probe:
        has_teacher_keys = ("teacher_wld" in probe) and ("teacher_pol" in probe)

    if has_teacher_keys:
        cache_bin, cache_wld, cache_pol, _ = load_authenticated_teacher_cache(
            cache_files, manifest_path=src.teacher_manifest
        )
    else:
        # Support standard KataGomo .npz shards as teacher directory (board planes embedded)
        c_bins, c_wlds, c_pols = [], [], []
        for cf in cache_files:
            with np.load(cf, allow_pickle=False) as cd:
                bn_full = cd["binaryInputNCHWPacked"]
                gi = cd["globalInputNC"]
                gt = cd["globalTargetsNC"]
                pt = cd["policyTargetsNCMove"]
                validate_npz_shard_schema(bn_full, gi, gt, pt, cf)
                cb = bn_full[:, :3, :].copy()
                tw = gt[:, 16:19].astype(np.float32, copy=True)
                tp = pt[:, 0, :HW].astype(np.float32, copy=True)
                c_bins.append(cb)
                c_wlds.append(tw)
                c_pols.append(tp)
        cache_bin = np.concatenate(c_bins, axis=0)
        cache_wld = np.concatenate(c_wlds, axis=0)
        cache_pol = np.concatenate(c_pols, axis=0)

    return TeacherContentIndex.build(
        cache_bin, cache_wld, cache_pol, perms, inv_perms, conflict_tol=src.conflict_tol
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
    meta_all: dict[str, np.ndarray] | None,
    meta_offset: int,
    meta_per_shard: dict[str, str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, int]:
    bn_full = sd["binaryInputNCHWPacked"]
    gi = sd["globalInputNC"]
    n = len(bn_full)
    if bn_full.dtype != np.uint8 or bn_full.ndim != 3 or bn_full.shape[1] < 3 or bn_full.shape[2] != PACKED_BYTES:
        raise ValueError(f"Shard {sf}: bad binaryInputNCHWPacked dtype={bn_full.dtype}, shape={bn_full.shape}")
    bn = bn_full[:, :3, :].copy()
    stm = extract_stm_int8(gi, sf)

    if "teacher_wld" in sd:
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
    if meta_all is not None:
        end = meta_offset + n
        for k, arr in meta_all.items():
            if end > len(arr):
                raise ValueError(
                    f"meta_npz row count ({len(arr)}) smaller than cumulative ab_fast shard rows ({end} at {sf})"
                )
            meta_slice[k] = arr[meta_offset:end]
        next_offset = end
    elif sf in meta_per_shard:
        with np.load(meta_per_shard[sf], allow_pickle=False) as md:
            for k in md.files:
                if len(md[k]) != n:
                    raise ValueError(f"Meta shard {meta_per_shard[sf]} key {k!r} length {len(md[k])} != shard rows {n}")
                meta_slice[k] = md[k].copy()
        next_offset = meta_offset + n
    else:
        for k in ("ab_sc", "ab_exact", "ab_pt", "ply", "out_wld", "game_outcome"):
            if k in sd:
                meta_slice[k] = sd[k].copy()
        next_offset = meta_offset + n

    if "ab_sc" not in meta_slice or "ab_exact" not in meta_slice:
        raise ValueError(f"ab_fast shard {sf} missing required metadata keys 'ab_sc' / 'ab_exact'")
    ab_sc = np.asarray(meta_slice["ab_sc"])
    ab_exact = np.asarray(meta_slice["ab_exact"])
    ab_pt = np.asarray(meta_slice["ab_pt"]) if "ab_pt" in meta_slice else None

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

    return bn, stm, b24_wld, b24_pol, game_outcome, ab_sc, ab_exact, ab_pt, next_offset


def validate_output_shard(
    bin_arr: np.ndarray,
    gi_arr: np.ndarray,
    gt_arr: np.ndarray,
    pt_arr: np.ndarray,
    *,
    policy_sum: int,
    excluded_keys: set[bytes] | None = None,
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
    td4_sums = wld_td4.sum(axis=1)
    if float(np.max(np.abs(td4_sums - 1.0))) > 1e-4:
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

    if excluded_keys:
        for i in range(n):
            k58 = bin_arr[i, 1, :].tobytes() + bin_arr[i, 2, :].tobytes()
            if k58 in excluded_keys:
                raise RuntimeError(f"{label}: LEAKAGE DETECTED at row {i} against excluded opening books!")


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
    excluded_keys: set[bytes] | None = None,
) -> dict[str, Any]:
    n = len(board_2)
    bin_arr = _pack_full_3plane(board_2)
    gi_arr = stm.reshape(n, 1).astype(np.int8, copy=False)
    gt_arr = _build_gt_array(td0, wld)
    pt_arr = np.zeros((n, 1, HW + 1), dtype=np.int16)
    pt_arr[:, 0, :HW] = qpol

    validate_output_shard(
        bin_arr, gi_arr, gt_arr, pt_arr, policy_sum=policy_sum, excluded_keys=excluded_keys, label=out_path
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
    """Deduplicate one bucket in RAM by exact 59-byte `(canon_board, stm)` key."""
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

    # Group by exact 59-byte key: board (58 B) + stm (1 B)
    groups: dict[bytes, list[int]] = {}
    board_col = recs["board"]
    stm_col = recs["stm"]
    for i in range(n):
        k = board_col[i].tobytes() + int(stm_col[i]).to_bytes(1, "little", signed=True)
        groups.setdefault(k, []).append(i)

    m_max = len(groups)
    out_board = np.empty((m_max, 2, PACKED_BYTES), dtype=np.uint8)
    out_stm = np.empty((m_max,), dtype=np.int8)
    out_td0 = np.empty((m_max, 3), dtype=np.float32)
    out_wld = np.empty((m_max, 3), dtype=np.float32)
    out_qpol = np.empty((m_max, HW), dtype=np.int16)
    out_is_mate = np.empty((m_max,), dtype=np.uint8)
    out_kind = np.empty((m_max,), dtype=np.uint8)

    # Sort keys deterministically so output depends only on keys & seed, never dict insertion order
    sorted_keys = sorted(groups.keys())
    cursor = 0

    for k in sorted_keys:
        idxs = groups[k]
        if len(idxs) > 1:
            # Deterministic member ordering by (source_id, row_seq)
            idxs.sort(key=lambda idx: (int(recs["source_id"][idx]), int(recs["row_seq"][idx])))
            stats["merged_groups"] += 1
            src_ids = {int(recs["source_id"][idx]) for idx in idxs}
            n_merges = len(idxs) - 1
            if len(src_ids) == 1:
                stats["intra_source_d4_merges"] += n_merges
            else:
                stats["cross_source_d4_merges"] += n_merges

        rep_idx = idxs[0]
        b2 = recs["board"][rep_idx]
        stm_v = int(recs["stm"][rep_idx])
        unp = np.unpackbits(b2, axis=1, count=HW, bitorder="big")
        own_c = unp[0]
        opp_c = unp[1]
        occ_c = (own_c | opp_c).astype(bool)
        stones_c = int(own_c.sum()) + int(opp_c.sum())

        if len(idxs) == 1:
            wld_f = recs["wld"][rep_idx].astype(np.float64, copy=True)
            td0_f = recs["td0"][rep_idx].astype(np.float64, copy=True)
            pol_f = recs["pol"][rep_idx].astype(np.float64, copy=True)
            mate_flag = bool(recs["is_mate"][rep_idx])
            kind_id = int(recs["source_kind"][rep_idx])
        else:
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
                pol_f += wt * recs["pol"][idx].astype(np.float64)
            wld_f /= w_sum
            td0_f /= w_sum
            pol_f /= w_sum

            # Provenance: highest priority among chosen (tie-break by weight sum per kind, then kind_id)
            best_pri = max(int(recs["priority"][idx]) for idx in chosen)
            pri_chosen = [idx for idx in chosen if int(recs["priority"][idx]) == best_pri]
            kind_weights: dict[int, float] = {}
            for idx in pri_chosen:
                kid = int(recs["source_kind"][idx])
                kind_weights[kid] = kind_weights.get(kid, 0.0) + float(recs["weight"][idx])
            kind_id = max(kind_weights.items(), key=lambda kv: (kv[1], -kv[0]))[0]

        wld_f = np.clip(wld_f, 0.0, 1.0)
        ws = float(wld_f.sum())
        td0_f = np.clip(td0_f, 0.0, 1.0)
        ts = float(td0_f.sum())
        if not (math.isfinite(ws) and ws > 0.0 and math.isfinite(ts) and ts > 0.0):
            stats["post_merge_invalid_dropped"] += 1
            continue
        wld_f /= ws
        td0_f /= ts

        # Post-merge long-draw tail check guarantees final dataset strictly obeys threshold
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

        out_board[cursor] = b2
        out_stm[cursor] = stm_v
        out_td0[cursor] = td0_f.astype(np.float32)
        out_wld[cursor] = wld_f.astype(np.float32)
        out_qpol[cursor] = q_i
        out_is_mate[cursor] = 1 if mate_flag else 0
        out_kind[cursor] = kind_id
        cursor += 1

        if mate_flag:
            stats["exact_mate_kept"] += 1
        stats["kind_counts"][kind_id] += 1
        stats["stones_hist"][stones_c] += 1
        stats["wld_td4_sum"] += wld_f
        stats["wld_td0_sum"] += td0_f

        # Policy telemetry computed on final quantized distribution
        p_norm = q_i.astype(np.float64) / float(policy_sum)
        nz = int(np.count_nonzero(q_i))
        top1 = float(p_norm.max())
        pos_p = p_norm[p_norm > 0.0]
        ent = float(-np.sum(pos_p * np.log(pos_p)))
        stats["pol_nonzeros_sum"] += nz
        stats["pol_top1_sum"] += top1
        stats["pol_ent_sum"] += ent
        t_bin = min(_HIST_BINS - 1, max(0, int(top1 * _HIST_BINS)))
        e_bin = min(_HIST_BINS - 1, max(0, int((ent / _MAX_ENTROPY) * _HIST_BINS)))
        stats["pol_top1_hist"][t_bin] += 1
        stats["pol_ent_hist"][e_bin] += 1

    stats["unique_kept"] = cursor
    if cursor == 0:
        return empty_arrays, stats

    rng = np.random.default_rng(seed)
    perm = rng.permutation(cursor)
    return {
        "board": out_board[:cursor][perm],
        "stm": out_stm[:cursor][perm],
        "td0": out_td0[:cursor][perm],
        "wld": out_wld[:cursor][perm],
        "qpol": out_qpol[:cursor][perm],
        "is_mate": out_is_mate[:cursor][perm],
        "source_kind": out_kind[:cursor][perm],
    }, stats


def _process_bucket_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Top-level picklable Pass 2 worker for one hash bucket."""
    bucket_id: int = task["bucket_id"]
    bucket_path: str = task["bucket_path"]
    stage_dir: str = task["stage_dir"]
    shard_size: int = task["shard_size"]
    policy_sum: int = task["policy_sum"]
    stabilizer_avg: bool = task["stabilizer_avg"]
    drop_min_stones: int = task["drop_long_draw_min_stones"]
    drop_max_margin: float = task["drop_long_draw_max_margin"]
    bucket_seed: int = task["bucket_seed"]

    perms, _ = _build_d4_tables()
    if os.path.isfile(bucket_path) and os.path.getsize(bucket_path) > 0:
        recs = np.fromfile(bucket_path, dtype=BUCKET_DTYPE)
    else:
        recs = np.empty((0,), dtype=BUCKET_DTYPE)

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

    # Emit full shard_size chunks directly to staging, and persist remainder (< shard_size) to tail file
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
            excluded_keys=None,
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

    # Convert numpy histograms to lists for clean pickling / aggregation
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


def unify_dataset(cfg: UnifyConfig) -> dict[str, Any]:
    """Run the full two-pass unified dataset cleaning & harmonization pipeline."""
    t0 = time.time()
    validate_config(cfg)
    existing_out_npz = _prepare_output_dir(cfg.output_dir, cfg.overwrite)

    perms, inv_perms = _build_d4_tables()
    excluded_keys = load_excluded_book_keys(cfg.exclude_books, inv_perms) if cfg.exclude_books else set()

    out_abs = os.path.abspath(cfg.output_dir)
    temp_root = tempfile.mkdtemp(prefix=".unify_tmp_", dir=os.path.dirname(out_abs) or None)
    bucket_dir = os.path.join(temp_root, "buckets")
    stage_dir = os.path.join(temp_root, "staged")
    os.makedirs(bucket_dir, exist_ok=True)
    os.makedirs(stage_dir, exist_ok=True)

    per_source_reports: dict[str, dict[str, Any]] = {}
    bucket_paths = [os.path.join(bucket_dir, f"bucket_{b:04d}.bin") for b in range(cfg.num_buckets)]

    try:
        # ================= PASS 1: Stream, Harmonize, Filter, Canonicalize, Route =================
        bucket_files = [open(bp, "wb") for bp in bucket_paths]
        global_row_seq = 0
        try:
            for src_id, src in enumerate(cfg.sources):
                src_shards = _list_source_shards(src.src_dir)
                src_kind_id = SOURCE_KIND_TO_ID[src.kind]
                src_priority = DEFAULT_SOURCE_PRIORITY[src.kind] if src.priority is None else int(src.priority)

                val_kd_alpha = float(_resolve_param(src.val_kd_alpha, cfg.val_kd_alpha))
                mate_val_kd_alpha = float(_resolve_param(src.mate_val_kd_alpha, cfg.mate_val_kd_alpha))
                pol_kd_alpha = float(_resolve_param(src.pol_kd_alpha, cfg.pol_kd_alpha))
                mate_margin_thresh = float(_resolve_param(src.mate_margin_thresh, cfg.mate_margin_thresh))
                ab_cp_temp = float(_resolve_param(src.ab_cp_temp, cfg.ab_cp_temp))
                ab_mate_score_thresh = int(_resolve_param(src.ab_mate_score_thresh, cfg.ab_mate_score_thresh))
                mate_pol_ab_weight = float(_resolve_param(src.mate_pol_ab_weight, cfg.mate_pol_ab_weight))
                legacy_mate_margin = float(_resolve_param(src.legacy_mate_margin, cfg.legacy_mate_margin))
                legacy_mate_min_wl = float(_resolve_param(src.legacy_mate_min_wl, cfg.legacy_mate_min_wl))
                legacy_mate_max_draw = float(_resolve_param(src.legacy_mate_max_draw, cfg.legacy_mate_max_draw))
                legacy_val_kd_alpha = float(_resolve_param(src.legacy_val_kd_alpha, cfg.legacy_val_kd_alpha))
                legacy_pol_kd_alpha = float(_resolve_param(src.legacy_pol_kd_alpha, cfg.legacy_pol_kd_alpha))
                preblended_mate_margin = float(_resolve_param(src.preblended_mate_margin, cfg.preblended_mate_margin))

                teacher_index = None
                if src.kind in ("mcts", "ab_legacy_relabel"):
                    teacher_index = _load_teacher_index_for_source(src, perms, inv_perms)

                raw_ab_mates = None
                if src.kind == "ab_legacy_relabel" and src.raw_ab_dir:
                    raw_ab_mates = load_raw_ab_mate_lookup(
                        src.raw_ab_dir, inv_perms, perms, ab_mate_score_thresh=ab_mate_score_thresh
                    )

                meta_all, meta_per_shard = (None, {})
                meta_offset = 0
                if src.kind == "ab_fast":
                    meta_all, meta_per_shard = _load_ab_fast_meta_for_shards(src_shards, src.meta_npz)

                srep: dict[str, Any] = {
                    "name": src.name,
                    "kind": src.kind,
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

                for sf in src_shards:
                    with np.load(sf, allow_pickle=False) as sd:
                        if src.kind == "ab_fast":
                            bn, stm, b24_wld, b24_pol, game_out, ab_sc, ab_exact, ab_pt, meta_offset = (
                                _extract_ab_fast_shard_inputs(sf, sd, meta_all, meta_offset, meta_per_shard)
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
                                ab_pt,
                                mate_val_kd_alpha=mate_val_kd_alpha,
                                ab_cp_temp=ab_cp_temp,
                                ab_mate_score_thresh=ab_mate_score_thresh,
                                mate_pol_ab_weight=mate_pol_ab_weight,
                            )
                            valid_h &= ok_geom
                        else:
                            bn_full = sd["binaryInputNCHWPacked"]
                            gi = sd["globalInputNC"]
                            gt = sd["globalTargetsNC"]
                            pt = sd["policyTargetsNCMove"]
                            validate_npz_shard_schema(bn_full, gi, gt, pt, sf)
                            bn = bn_full[:, :3, :].copy()
                            stm = extract_stm_int8(gi, sf)
                            n_raw = len(bn)
                            ok_geom = valid_board_mask(bn) & ((bn[:, 1, :] & bn[:, 2, :]).sum(axis=1) == 0)
                            src_pol = pt[:, 0, :HW].astype(np.float32, copy=True)

                            if src.kind == "mcts":
                                assert teacher_index is not None
                                td0_h = np.zeros((n_raw, 3), dtype=np.float32)
                                wld_h = np.zeros((n_raw, 3), dtype=np.float32)
                                pol_h = np.zeros((n_raw, HW), dtype=np.float32)
                                mate_h = np.zeros(n_raw, dtype=bool)
                                sign_h = np.zeros(n_raw, dtype=np.int8)
                                valid_h = np.zeros(n_raw, dtype=bool)
                                diag = {}
                                if np.any(ok_geom):
                                    t_wld, t_pol, t_st = teacher_index.lookup(bn[ok_geom], stabilizer_avg=False)
                                    td0_g, wld_g, pol_g, mate_g, sign_g, valid_g, diag = harmonize_mcts_arrays(
                                        bn[ok_geom],
                                        gt[ok_geom],
                                        src_pol[ok_geom],
                                        t_wld,
                                        t_pol,
                                        val_kd_alpha=val_kd_alpha,
                                        mate_val_kd_alpha=mate_val_kd_alpha,
                                        pol_kd_alpha=pol_kd_alpha,
                                        mate_margin_thresh=mate_margin_thresh,
                                    )
                                    td0_h[ok_geom] = td0_g
                                    wld_h[ok_geom] = wld_g
                                    pol_h[ok_geom] = pol_g
                                    mate_h[ok_geom] = mate_g
                                    sign_h[ok_geom] = sign_g
                                    valid_h[ok_geom] = valid_g
                                    diag["teacher_exact_hits"] = t_st["exact_hits"]
                                    diag["teacher_d4_hits"] = t_st["d4_hits"]
                            elif src.kind == "ab_legacy_relabel":
                                assert teacher_index is not None
                                td0_h = np.zeros((n_raw, 3), dtype=np.float32)
                                wld_h = np.zeros((n_raw, 3), dtype=np.float32)
                                pol_h = np.zeros((n_raw, HW), dtype=np.float32)
                                mate_h = np.zeros(n_raw, dtype=bool)
                                sign_h = np.zeros(n_raw, dtype=np.int8)
                                valid_h = np.zeros(n_raw, dtype=bool)
                                diag = {}
                                if np.any(ok_geom):
                                    t_wld, t_pol, t_st = teacher_index.lookup(bn[ok_geom], stabilizer_avg=False)
                                    td0_g, wld_g, pol_g, mate_g, sign_g, valid_g, diag = harmonize_ab_legacy_arrays(
                                        bn[ok_geom],
                                        gt[ok_geom],
                                        src_pol[ok_geom],
                                        t_wld,
                                        t_pol,
                                        inv_perms=inv_perms,
                                        mate_val_kd_alpha=mate_val_kd_alpha,
                                        legacy_mate_margin=legacy_mate_margin,
                                        legacy_mate_min_wl=legacy_mate_min_wl,
                                        legacy_mate_max_draw=legacy_mate_max_draw,
                                        legacy_val_kd_alpha=legacy_val_kd_alpha,
                                        legacy_pol_kd_alpha=legacy_pol_kd_alpha,
                                        mate_pol_ab_weight=mate_pol_ab_weight,
                                        raw_ab_mates=raw_ab_mates,
                                    )
                                    td0_h[ok_geom] = td0_g
                                    wld_h[ok_geom] = wld_g
                                    pol_h[ok_geom] = pol_g
                                    mate_h[ok_geom] = mate_g
                                    sign_h[ok_geom] = sign_g
                                    valid_h[ok_geom] = valid_g
                                    diag["teacher_exact_hits"] = t_st["exact_hits"]
                                    diag["teacher_d4_hits"] = t_st["d4_hits"]
                            elif src.kind == "preblended":
                                td0_h, wld_h, pol_h, mate_h, sign_h, valid_h, diag = harmonize_preblended_arrays(
                                    bn,
                                    gt,
                                    src_pol,
                                    preblended_mate_margin=preblended_mate_margin,
                                )
                                valid_h &= ok_geom
                            else:  # pragma: no cover
                                raise ValueError(f"Unsupported source kind: {src.kind}")

                    srep["raw_rows"] += n_raw
                    for dk, dv in diag.items():
                        srep["details"][dk] = srep["details"].get(dk, 0) + int(dv)

                    n_inv = int((~valid_h).sum())
                    srep["invalid_dropped"] += n_inv
                    if not np.any(valid_h):
                        continue

                    bn_v = bn[valid_h]
                    stm_v = stm[valid_h]
                    td0_v = td0_h[valid_h]
                    wld_v = wld_h[valid_h]
                    pol_v = pol_h[valid_h]
                    mate_v = mate_h[valid_h]
                    sign_v = sign_h[valid_h]

                    # Canonicalize D4 board & aligned policy in one vectorized batch
                    canon_b, canon_p, stones_v, _ = canonicalize_boards_and_policies(bn_v, pol_v, inv_perms)
                    m_valid = len(canon_b)

                    # Held-out opening book leakage exclusion (exact canonical 58-byte match covers all 8 D4 syms)
                    keep = np.ones(m_valid, dtype=bool)
                    if excluded_keys:
                        for i in range(m_valid):
                            if canon_b[i].tobytes() in excluded_keys:
                                keep[i] = False
                        n_leak = int((~keep).sum())
                        srep["leak_excluded"] += n_leak
                    else:
                        n_leak = 0

                    # Long-draw endgame tail filter: drop ONLY if stones > min_stones & |W-L| < max_margin & not mate
                    if cfg.drop_long_draw_min_stones > 0:
                        margin_v = np.abs(wld_v[:, 0] - wld_v[:, 1])
                        is_long_draw = (
                            keep
                            & (~mate_v)
                            & (stones_v > cfg.drop_long_draw_min_stones)
                            & (margin_v < cfg.drop_long_draw_max_margin)
                        )
                        n_ld = int(is_long_draw.sum())
                        srep["long_draw_dropped"] += n_ld
                        keep &= ~is_long_draw

                    if not np.any(keep):
                        continue

                    cb_k = canon_b[keep]
                    stm_k = stm_v[keep]
                    td0_k = td0_v[keep]
                    wld_k = wld_v[keep]
                    cp_k = canon_p[keep]
                    mate_k = mate_v[keep]
                    sign_k = sign_v[keep]
                    n_k = len(cb_k)

                    srep["kept_pre_dedup"] += n_k
                    srep["exact_mate_rows"] += int(mate_k.sum())

                    recs = np.empty(n_k, dtype=BUCKET_DTYPE)
                    recs["board"] = cb_k
                    recs["stm"] = stm_k
                    recs["is_mate"] = mate_k.astype(np.uint8)
                    recs["mate_sign"] = sign_k
                    recs["source_kind"] = src_kind_id
                    recs["source_id"] = src_id
                    recs["priority"] = src_priority
                    recs["row_seq"] = np.arange(global_row_seq, global_row_seq + n_k, dtype=np.uint64)
                    recs["weight"] = np.float32(src.weight)
                    recs["td0"] = td0_k
                    recs["wld"] = wld_k
                    recs["pol"] = cp_k
                    global_row_seq += n_k

                    if cfg.num_buckets == 1:
                        bucket_files[0].write(recs.tobytes())
                    else:
                        b_ids = np.empty(n_k, dtype=np.int32)
                        for i in range(n_k):
                            b_ids[i] = bucket_index_for_key(cb_k[i].tobytes(), int(stm_k[i]), cfg.num_buckets)
                        for b in range(cfg.num_buckets):
                            bm = b_ids == b
                            if np.any(bm):
                                bucket_files[b].write(recs[bm].tobytes())

                if src.kind == "ab_fast" and meta_all is not None:
                    expected_len = len(meta_all["ab_sc"])
                    if meta_offset != expected_len:
                        raise ValueError(
                            f"ab_fast source {src.name!r}: meta_npz length {expected_len} != total shard rows {meta_offset}"
                        )

                per_source_reports[src.name] = srep
                del teacher_index, raw_ab_mates, meta_all
        finally:
            for bf in bucket_files:
                bf.close()

        # ================= PASS 2: Per-Bucket Dedup, Merge, Quantize & Stage =================
        tasks = [
            {
                "bucket_id": b,
                "bucket_path": bucket_paths[b],
                "stage_dir": stage_dir,
                "shard_size": cfg.shard_size,
                "policy_sum": cfg.policy_sum,
                "stabilizer_avg": cfg.stabilizer_avg,
                "drop_long_draw_min_stones": cfg.drop_long_draw_min_stones,
                "drop_long_draw_max_margin": cfg.drop_long_draw_max_margin,
                "bucket_seed": int((cfg.seed * 1_000_003 + b * 97_531 + 17) & ((1 << 63) - 1)),
            }
            for b in range(cfg.num_buckets)
        ]

        if cfg.workers > 1 and cfg.num_buckets > 1:
            with ProcessPoolExecutor(max_workers=min(cfg.workers, cfg.num_buckets)) as pool:
                bucket_results = list(pool.map(_process_bucket_worker, tasks))
        else:
            bucket_results = [_process_bucket_worker(t) for t in tasks]

        # Delete raw temp buckets immediately to free disk before tail assembly
        for bp in bucket_paths:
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

        # Emit final shards cleanly: move staged full shards + merge/shuffle tails into contiguous shards
        shard_records: list[dict[str, Any]] = []
        written_paths: set[str] = set()
        shard_counter = 0

        for item in staged_full:
            out_name = f"unified_{shard_counter:04d}.npz"
            out_path = os.path.join(cfg.output_dir, out_name)
            # Final zero-leakage verification on staged shard if exclude_books is active
            if excluded_keys:
                with np.load(item["staged_path"], allow_pickle=False) as d_chk:
                    validate_output_shard(
                        d_chk["binaryInputNCHWPacked"],
                        d_chk["globalInputNC"],
                        d_chk["globalTargetsNC"],
                        d_chk["policyTargetsNCMove"],
                        policy_sum=cfg.policy_sum,
                        excluded_keys=excluded_keys,
                        label=out_name,
                    )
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
                    excluded_keys=excluded_keys,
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
            "schema_version": 1,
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
    ap.add_argument("--exclude-books", nargs="*", default=None, help="Override/append held-out opening book JSONs")
    ap.add_argument("--shard-size", type=int, default=None, help="Override rows per output shard (default 50000)")
    ap.add_argument("--num-buckets", type=int, default=None, help="Override hash partition bucket count (default 16)")
    ap.add_argument("--seed", type=int, default=None, help="Override deterministic shuffle seed (default 42)")
    ap.add_argument("--workers", type=int, default=None, help="Override Pass-2 worker process count")
    ap.add_argument("--policy-sum", type=int, default=None, help="Override int16 policy quantization sum (default 30000)")
    ap.add_argument("--drop-long-draw-min-stones", type=int, default=None, help="Min stones for long-draw filter (0=disable)")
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
