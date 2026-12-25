#!/usr/bin/env python3
"""Dataset X-Ray Profiler, Diff, Distribution Contract Checker, and Offline HTML Report.

Provides transparent, fine-grained observability for 15x15 Freestyle Gomoku NNUE datasets
so dataset distribution shifts (e.g. midgame dead-draw inflation, value sharpness collapse,
opening spatial drift, or AB mate-density loss) are detected before spending GPU training
or match-evaluation compute.

Supported inputs:
  - Training / cleaned KataGomo `.npz` shard directories (`binaryInputNCHWPacked`,
    `globalTargetsNC`, `policyTargetsNCMove`).
  - Streaming `evalraw` teacher `.npz` directories (`binaryInputNCHWPacked`,
    `teacher_wld`, `teacher_pol`).
  - Raw Momoku Alpha-Beta `.jsonl.gz` selfplay directories (`v1` and `v2`).

Subcommands:
  profile  Scan a dataset directory -> write `profile.json` (+ optional standalone HTML).
  diff     Side-by-side comparison of two profiles (`base` vs `cand`) with delta alerts.
  check    Enforce a versioned YAML distribution contract (fail-closed exit code 1).
  report   Render a standalone offline HTML report for 1 or more profiles.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import gzip
import html
import json
import math
import os
from pathlib import Path
import stat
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

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
PROFILE_SCHEMA_VERSION = 1
CONTRACT_SCHEMA_VERSION = 1

# WLD validation tolerance aligned with katagomo/scripts/clean_npz.py:valid_wld_mask (eps=1e-5, sum_tol=1e-3).
WLD_BOUNDS_EPS = 1e-5
WLD_SUM_TOL = 1e-3

# 12 fine ply bands designed around Freestyle 15x15 tactical/endgame transitions.
FINE_PLY_BANDS: tuple[tuple[str, int, int], ...] = (
    ("0-4", 0, 4),
    ("5-10", 5, 10),
    ("11-15", 11, 15),
    ("16-25", 16, 25),
    ("26-35", 26, 35),
    ("36-45", 36, 45),
    ("46-54", 46, 54),
    ("55-69", 55, 69),
    ("70-79", 70, 79),
    ("80-94", 80, 94),
    ("95-110", 95, 110),
    ("111+", 111, HW),
)

# 5 macro bands matching historical Momoku / KataGomo analysis tables.
MACRO_PLY_BANDS: tuple[tuple[str, int, int], ...] = (
    ("0-15", 0, 15),
    ("16-35", 16, 35),
    ("36-54", 36, 54),
    ("55-79", 55, 79),
    ("80+", 80, HW),
)

D_HIST_EDGES: tuple[float, ...] = (0.1, 0.3, 0.5, 0.7, 0.9)
D_HIST_LABELS: tuple[str, ...] = ("<0.1", "0.1-0.3", "0.3-0.5", "0.5-0.7", "0.7-0.9", ">=0.9")

# Precomputed board geometry lookup tables for 15x15.
_ROWS = np.arange(HW, dtype=np.int32) // BOARD_SIZE
_COLS = np.arange(HW, dtype=np.int32) % BOARD_SIZE
_CHEB_CENTER = np.maximum(np.abs(_ROWS - 7), np.abs(_COLS - 7))  # 0..7
_IS_CENTER_CELL = _CHEB_CENTER <= 3
_IS_MID_CELL = (_CHEB_CENTER >= 4) & (_CHEB_CENTER <= 5)
_IS_EDGE_CELL = _CHEB_CENTER >= 6
_IS_BORDER_CELL = (_ROWS == 0) | (_ROWS == BOARD_SIZE - 1) | (_COLS == 0) | (_COLS == BOARD_SIZE - 1)

# Precomputed Chebyshev distance <= 2 neighborhood mask (225, 225) for fast vectorized policy locality.
_DIST2_MASK = (
    (np.abs(_ROWS[:, None] - _ROWS[None, :]) <= 2)
    & (np.abs(_COLS[:, None] - _COLS[None, :]) <= 2)
)


def _build_d4_perms() -> np.ndarray:
    perms = []
    for rot in range(4):
        for flip in (0, 1):
            p = np.empty(HW, dtype=np.int32)
            for r in range(BOARD_SIZE):
                for c in range(BOARD_SIZE):
                    rr, cc = r, c
                    if flip:
                        cc = BOARD_SIZE - 1 - cc
                    for _ in range(rot):
                        rr, cc = cc, BOARD_SIZE - 1 - rr
                    p[r * BOARD_SIZE + c] = rr * BOARD_SIZE + cc
            perms.append(p)
    return np.stack(perms, axis=0)


_D4_PERMS = _build_d4_perms()


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that fails closed on duplicate mapping keys."""


def _assert_unique_mapping_node(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> None:
    checked = getattr(loader, "_checked_mapping_nodes", None)
    if checked is None:
        checked = set()
        setattr(loader, "_checked_mapping_nodes", checked)
    node_id = id(node)
    if node_id in checked:
        return
    checked.add(node_id)
    seen_explicit: set[Any] = set()
    merge_count = 0
    for key_node, value_node in node.value:
        if key_node.tag == "tag:yaml.org,2002:merge":
            merge_count += 1
            if merge_count > 1:
                raise ValueError("Duplicate YAML merge key: '<<'")
            if isinstance(value_node, yaml.MappingNode):
                _assert_unique_mapping_node(loader, value_node, deep=deep)
            elif isinstance(value_node, yaml.SequenceNode):
                for sub in value_node.value:
                    if isinstance(sub, yaml.MappingNode):
                        _assert_unique_mapping_node(loader, sub, deep=deep)
            continue
        key = loader.construct_object(key_node, deep=deep)
        if key in seen_explicit:
            raise ValueError(f"Duplicate YAML mapping key: {key!r}")
        seen_explicit.add(key)


def _construct_unique_mapping(loader: yaml.SafeLoader, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
    """Construct YAML mapping while rejecting duplicate explicit keys and preserving `<<` merge keys."""
    _assert_unique_mapping_node(loader, node, deep=deep)
    loader.flatten_mapping(node)
    return loader.construct_mapping(node, deep=deep)


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def load_yaml_strict(text: str) -> Any:
    """Parse YAML rejecting duplicate keys and unsafe tags."""
    return yaml.load(text, Loader=_UniqueKeySafeLoader)


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    # allow_nan=False guarantees strict RFC 8259 JSON with zero NaN/Infinity leakage.
    _atomic_write_text(path, json.dumps(payload, indent=2, sort_keys=False, allow_nan=False) + "\n")


def _raise_walk_error(err: OSError) -> None:
    raise err


def discover_shard_files(root: Path, suffix: str) -> list[str]:
    """Deterministically discover all regular files ending with `suffix` under `root`.

    Uses literal `os.walk(root, followlinks=False, onerror=_raise_walk_error)` (never `glob`, so
    directory names containing `[`, `]`, `*`, `?` are matched literally and never redirected to
    sibling paths, and directory/stat I/O or permission errors fail closed instead of silently
    producing a truncated full-looking scan). Recursively scans both root and nested subdirectories
    (matching trainer discovery), while skipping symlinked directories and KataGomo `vdata`
    validation subdirs when sibling `tdata` exists.
    """
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {root}")
    found: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False, onerror=_raise_walk_error):
        # Prune symlinked subdirectories and hidden/temp directories deterministically (fail closed on lstat error).
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d.startswith("."):
                continue
            d_st = os.lstat(os.path.join(dirpath, d))
            if not stat.S_ISLNK(d_st.st_mode):
                kept_dirs.append(d)
        dirnames[:] = kept_dirs
        # In raw KataGomo selfplay output dirs that contain both `tdata` and `vdata`, exclude `vdata`.
        if "tdata" in dirnames and "vdata" in dirnames:
            dirnames[:] = [d for d in dirnames if d != "vdata"]
        for fn in sorted(filenames):
            if fn.startswith(".") or not fn.endswith(suffix):
                continue
            full = os.path.join(dirpath, fn)
            f_st = os.stat(full)
            if stat.S_ISREG(f_st.st_mode):
                found.append(full)
    found.sort()
    return found


def _d4_canonical_keys_58(own_bits: np.ndarray, opp_bits: np.ndarray) -> np.ndarray:
    """Compute canonical 58-byte D4 keys (`S58`) from unpacked `(N, 225)` uint8 bit arrays."""
    n = int(own_bits.shape[0])
    if n == 0:
        return np.empty(0, dtype="S58")
    best: np.ndarray | None = None
    for s in range(8):
        perm = _D4_PERMS[s]
        op = np.packbits(own_bits[:, perm], axis=1, bitorder="big")
        xp = np.packbits(opp_bits[:, perm], axis=1, bitorder="big")
        cand = np.ascontiguousarray(np.concatenate([op, xp], axis=1)).view(np.dtype("S58")).reshape(n)
        if best is None:
            best = cand
        else:
            best = np.where(cand < best, cand, best)
    assert best is not None
    return best


class _BandAccum:
    """Streaming floating-point & integer accumulator for one ply band (or global total)."""

    __slots__ = (
        "count",
        "wld_valid_n",
        "sum_w",
        "sum_l",
        "sum_d",
        "sum_abs_v",
        "sum_v",
        "sum_v2",
        "d_hist",
        "near_mate",
        "decisive",
        "moderate",
        "balanced",
        "soft_draw",
        "even_n",
        "even_v_sum",
        "odd_n",
        "odd_v_sum",
        "td0_valid_n",
        "td0_draw_n",
        "pol_valid_n",
        "sum_top1",
        "only_move_n",
        "sharp_pol_n",
        "multi_branch_n",
        "sum_entropy",
        "sum_eff_moves",
        "sum_nz_cells",
        "top1_dist_le2_n",
        "top1_on_occ_n",
        "stone_total",
        "stone_center",
        "stone_mid",
        "stone_edge",
        "stone_border",
        "span_sum",
        "span_n",
    )

    def __init__(self) -> None:
        self.count = 0
        self.wld_valid_n = 0
        self.sum_w = 0.0
        self.sum_l = 0.0
        self.sum_d = 0.0
        self.sum_abs_v = 0.0
        self.sum_v = 0.0
        self.sum_v2 = 0.0
        self.d_hist = np.zeros(len(D_HIST_LABELS), dtype=np.int64)
        self.near_mate = 0
        self.decisive = 0
        self.moderate = 0
        self.balanced = 0
        self.soft_draw = 0
        self.even_n = 0
        self.even_v_sum = 0.0
        self.odd_n = 0
        self.odd_v_sum = 0.0
        self.td0_valid_n = 0
        self.td0_draw_n = 0
        self.pol_valid_n = 0
        self.sum_top1 = 0.0
        self.only_move_n = 0
        self.sharp_pol_n = 0
        self.multi_branch_n = 0
        self.sum_entropy = 0.0
        self.sum_eff_moves = 0.0
        self.sum_nz_cells = 0.0
        self.top1_dist_le2_n = 0
        self.top1_on_occ_n = 0
        self.stone_total = 0
        self.stone_center = 0
        self.stone_mid = 0
        self.stone_edge = 0
        self.stone_border = 0
        self.span_sum = 0.0
        self.span_n = 0

    def merge(self, other: "_BandAccum") -> None:
        self.count += other.count
        self.wld_valid_n += other.wld_valid_n
        self.sum_w += other.sum_w
        self.sum_l += other.sum_l
        self.sum_d += other.sum_d
        self.sum_abs_v += other.sum_abs_v
        self.sum_v += other.sum_v
        self.sum_v2 += other.sum_v2
        self.d_hist += other.d_hist
        self.near_mate += other.near_mate
        self.decisive += other.decisive
        self.moderate += other.moderate
        self.balanced += other.balanced
        self.soft_draw += other.soft_draw
        self.even_n += other.even_n
        self.even_v_sum += other.even_v_sum
        self.odd_n += other.odd_n
        self.odd_v_sum += other.odd_v_sum
        self.td0_valid_n += other.td0_valid_n
        self.td0_draw_n += other.td0_draw_n
        self.pol_valid_n += other.pol_valid_n
        self.sum_top1 += other.sum_top1
        self.only_move_n += other.only_move_n
        self.sharp_pol_n += other.sharp_pol_n
        self.multi_branch_n += other.multi_branch_n
        self.sum_entropy += other.sum_entropy
        self.sum_eff_moves += other.sum_eff_moves
        self.sum_nz_cells += other.sum_nz_cells
        self.top1_dist_le2_n += other.top1_dist_le2_n
        self.top1_on_occ_n += other.top1_on_occ_n
        self.stone_total += other.stone_total
        self.stone_center += other.stone_center
        self.stone_mid += other.stone_mid
        self.stone_edge += other.stone_edge
        self.stone_border += other.stone_border
        self.span_sum += other.span_sum
        self.span_n += other.span_n

    def finalize(self, total_rows: int) -> dict[str, Any]:
        n = self.count
        if n == 0:
            return {
                "count": 0,
                "frac": 0.0,
                "mean_w": None,
                "mean_l": None,
                "mean_d": None,
                "mean_abs_v": None,
                "mean_signed_v": None,
                "std_v": None,
                "d_hist": {lbl: 0.0 for lbl in D_HIST_LABELS},
                "near_mate_frac": None,
                "decisive_frac": None,
                "moderate_frac": None,
                "balanced_frac": None,
                "soft_draw_frac": None,
                "even_ply_frac": None,
                "even_ply_mean_v": None,
                "odd_ply_mean_v": None,
                "td0_draw_frac": None,
                "mean_top1": None,
                "only_move_frac": None,
                "sharp_pol_frac": None,
                "multi_branch_frac": None,
                "mean_entropy": None,
                "mean_eff_moves": None,
                "mean_nz_cells": None,
                "top1_dist_le2_frac": None,
                "top1_on_occ_rows": 0,
                "top1_on_occ_frac": None,
                "stone_center_frac": None,
                "stone_mid_frac": None,
                "stone_edge_frac": None,
                "stone_border_frac": None,
                "mean_bbox_span": None,
            }
        wn = self.wld_valid_n
        if wn > 0:
            mean_v = self.sum_v / wn
            var_v = max(0.0, (self.sum_v2 / wn) - mean_v * mean_v)
            w_out = round(self.sum_w / wn, 5)
            l_out = round(self.sum_l / wn, 5)
            d_out = round(self.sum_d / wn, 5)
            abs_v_out = round(self.sum_abs_v / wn, 5)
            signed_v_out = round(mean_v, 5)
            std_v_out = round(math.sqrt(var_v), 5)
            d_hist_out = {lbl: round(int(self.d_hist[i]) / wn, 5) for i, lbl in enumerate(D_HIST_LABELS)}
            nm_out = round(self.near_mate / wn, 5)
            dec_out = round(self.decisive / wn, 5)
            mod_out = round(self.moderate / wn, 5)
            bal_out = round(self.balanced / wn, 5)
            sd_out = round(self.soft_draw / wn, 5)
        else:
            w_out = l_out = d_out = abs_v_out = signed_v_out = std_v_out = None
            d_hist_out = {lbl: 0.0 for lbl in D_HIST_LABELS}
            nm_out = dec_out = mod_out = bal_out = sd_out = None

        pn = self.pol_valid_n
        st = self.stone_total
        return {
            "count": int(n),
            "frac": round(n / max(total_rows, 1), 6),
            "mean_w": w_out,
            "mean_l": l_out,
            "mean_d": d_out,
            "mean_abs_v": abs_v_out,
            "mean_signed_v": signed_v_out,
            "std_v": std_v_out,
            "d_hist": d_hist_out,
            "near_mate_frac": nm_out,
            "decisive_frac": dec_out,
            "moderate_frac": mod_out,
            "balanced_frac": bal_out,
            "soft_draw_frac": sd_out,
            "even_ply_frac": round(self.even_n / wn, 5) if wn else None,
            "even_ply_mean_v": round(self.even_v_sum / self.even_n, 5) if self.even_n else None,
            "odd_ply_mean_v": round(self.odd_v_sum / self.odd_n, 5) if self.odd_n else None,
            "td0_draw_frac": round(self.td0_draw_n / self.td0_valid_n, 5) if self.td0_valid_n else None,
            "mean_top1": round(self.sum_top1 / pn, 5) if pn else None,
            "only_move_frac": round(self.only_move_n / pn, 5) if pn else None,
            "sharp_pol_frac": round(self.sharp_pol_n / pn, 5) if pn else None,
            "multi_branch_frac": round(self.multi_branch_n / pn, 5) if pn else None,
            "mean_entropy": round(self.sum_entropy / pn, 5) if pn else None,
            "mean_eff_moves": round(self.sum_eff_moves / pn, 4) if pn else None,
            "mean_nz_cells": round(self.sum_nz_cells / pn, 3) if pn else None,
            "top1_dist_le2_frac": round(self.top1_dist_le2_n / pn, 5) if pn else None,
            "top1_on_occ_rows": int(self.top1_on_occ_n),
            "top1_on_occ_frac": round(self.top1_on_occ_n / pn, 6) if pn else None,
            "stone_center_frac": round(self.stone_center / st, 5) if st else None,
            "stone_mid_frac": round(self.stone_mid / st, 5) if st else None,
            "stone_edge_frac": round(self.stone_edge / st, 5) if st else None,
            "stone_border_frac": round(self.stone_border / st, 5) if st else None,
            "mean_bbox_span": round(self.span_sum / self.span_n, 3) if self.span_n else None,
        }


def _update_band_accum(
    acc: _BandAccum,
    mask: np.ndarray,
    wld_ok: np.ndarray,
    w: np.ndarray,
    l: np.ndarray,
    d: np.ndarray,
    v: np.ndarray,
    abs_v: np.ndarray,
    ply: np.ndarray,
    td0_valid: np.ndarray,
    td0_draw: np.ndarray,
    pol_valid: np.ndarray,
    top1: np.ndarray,
    ent: np.ndarray,
    eff_moves: np.ndarray,
    nz_cells: np.ndarray,
    top1_dist_le2: np.ndarray,
    top1_on_occ: np.ndarray,
    stone_center: np.ndarray,
    stone_mid: np.ndarray,
    stone_edge: np.ndarray,
    stone_border: np.ndarray,
    bbox_span: np.ndarray,
) -> None:
    if not np.any(mask):
        return
    n = int(mask.sum())
    acc.count += n

    # Only accumulate valid finite WLD rows so corrupted NaN/Inf rows never poison JSON output.
    mw = mask & wld_ok
    if np.any(mw):
        wn = int(mw.sum())
        wm = w[mw]
        lm = l[mw]
        dm = d[mw]
        vm = v[mw]
        avm = abs_v[mw]
        pmw = ply[mw]

        acc.wld_valid_n += wn
        acc.sum_w += float(wm.sum(dtype=np.float64))
        acc.sum_l += float(lm.sum(dtype=np.float64))
        acc.sum_d += float(dm.sum(dtype=np.float64))
        acc.sum_abs_v += float(avm.sum(dtype=np.float64))
        acc.sum_v += float(vm.sum(dtype=np.float64))
        acc.sum_v2 += float(np.square(vm, dtype=np.float64).sum(dtype=np.float64))

        dbins = np.searchsorted(D_HIST_EDGES, dm, side="right")
        acc.d_hist += np.bincount(dbins, minlength=len(D_HIST_LABELS))

        acc.near_mate += int((avm >= 0.985).sum())
        acc.decisive += int((avm >= 0.80).sum())
        acc.moderate += int(((avm >= 0.20) & (avm < 0.80)).sum())
        acc.balanced += int((avm < 0.20).sum())
        acc.soft_draw += int(((dm >= 0.60) & (avm < 0.20)).sum())

        ev = (pmw & 1) == 0
        od = ~ev
        en = int(ev.sum())
        on = wn - en
        if en:
            acc.even_n += en
            acc.even_v_sum += float(vm[ev].sum(dtype=np.float64))
        if on:
            acc.odd_n += on
            acc.odd_v_sum += float(vm[od].sum(dtype=np.float64))

    tv = td0_valid[mask]
    if np.any(tv):
        acc.td0_valid_n += int(tv.sum())
        acc.td0_draw_n += int((tv & td0_draw[mask]).sum())

    pv = pol_valid[mask]
    if np.any(pv):
        t1 = top1[mask][pv]
        em = ent[mask][pv]
        ef = eff_moves[mask][pv]
        nz = nz_cells[mask][pv]
        d2 = top1_dist_le2[mask][pv]
        oc = top1_on_occ[mask][pv]
        acc.pol_valid_n += int(pv.sum())
        acc.sum_top1 += float(t1.sum(dtype=np.float64))
        acc.only_move_n += int((t1 >= 0.85).sum())
        acc.sharp_pol_n += int((t1 >= 0.50).sum())
        acc.multi_branch_n += int((t1 < 0.50).sum())
        acc.sum_entropy += float(em.sum(dtype=np.float64))
        acc.sum_eff_moves += float(ef.sum(dtype=np.float64))
        acc.sum_nz_cells += float(nz.sum(dtype=np.float64))
        acc.top1_dist_le2_n += int(d2.sum())
        acc.top1_on_occ_n += int(oc.sum())

    pm = ply[mask]
    acc.stone_total += int(pm.sum(dtype=np.int64))
    acc.stone_center += int(stone_center[mask].sum(dtype=np.int64))
    acc.stone_mid += int(stone_mid[mask].sum(dtype=np.int64))
    acc.stone_edge += int(stone_edge[mask].sum(dtype=np.int64))
    acc.stone_border += int(stone_border[mask].sum(dtype=np.int64))
    has_stones = pm > 0
    if np.any(has_stones):
        acc.span_n += int(has_stones.sum())
        acc.span_sum += float(bbox_span[mask][has_stones].sum(dtype=np.float64))


def profile_npz_arrays(
    own_packed: np.ndarray,
    opp_packed: np.ndarray,
    wld: np.ndarray,
    pol_arr: np.ndarray | None,
    *,
    td0_valid: np.ndarray | None = None,
    td0_draw: np.ndarray | None = None,
    d4_keep_prob: float = 0.0,
    rng: np.random.Generator | None = None,
    kind: str = "katago_npz",
    teacher_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Profile one in-memory batch of packed boards, WLD targets, and optional policy targets."""
    n = int(own_packed.shape[0])
    if n == 0:
        return {
            "rows": 0,
            "kind": "empty",
            "ply_hist": np.zeros(HW + 1, dtype=np.int64),
            "global": _BandAccum(),
            "fine": {b[0]: _BandAccum() for b in FINE_PLY_BANDS},
            "macro": {b[0]: _BandAccum() for b in MACRO_PLY_BANDS},
            "odd_stone_rows": 0,
            "odd_own_gt_opp_rows": 0,
            "invalid_stone_parity_rows": 0,
            "bad_wld_rows": 0,
            "zero_pol_rows": 0,
            "missing_pol_rows": 0,
            "pol_sum_min": math.inf,
            "pol_sum_max": -math.inf,
            "pol_sum_total": 0.0,
            "pol_sum_n": 0,
            "d4_keys": np.empty(0, dtype="S58"),
            "d4_macro_idx": np.empty(0, dtype=np.int8),
            "teacher_meta": teacher_meta,
        }

    own = np.unpackbits(own_packed, axis=1, bitorder="big")[:, :HW]
    opp = np.unpackbits(opp_packed, axis=1, bitorder="big")[:, :HW]
    occ = (own | opp).astype(bool)
    own_cnt = own.sum(axis=1, dtype=np.int32)
    opp_cnt = opp.sum(axis=1, dtype=np.int32)
    ply = own_cnt + opp_cnt

    odd_mask = (ply & 1) == 1
    odd_stone_rows = int(odd_mask.sum())
    odd_own_gt_opp_rows = int((odd_mask & (own_cnt > opp_cnt)).sum())
    stone_diff = own_cnt - opp_cnt
    invalid_stone_parity_rows = int(((stone_diff != 0) & (stone_diff != -1)).sum())

    w = wld[:, 0].astype(np.float64)
    l = wld[:, 1].astype(np.float64)
    d = wld[:, 2].astype(np.float64)
    wld_sum = w + l + d
    wld_ok = (
        np.isfinite(w)
        & np.isfinite(l)
        & np.isfinite(d)
        & (w >= -WLD_BOUNDS_EPS)
        & (l >= -WLD_BOUNDS_EPS)
        & (d >= -WLD_BOUNDS_EPS)
        & (w <= 1.0 + WLD_BOUNDS_EPS)
        & (l <= 1.0 + WLD_BOUNDS_EPS)
        & (d <= 1.0 + WLD_BOUNDS_EPS)
        & (np.abs(wld_sum - 1.0) <= WLD_SUM_TOL)
    )
    bad_wld_rows = int((~wld_ok).sum())
    v = np.where(wld_ok, w - l, 0.0)
    abs_v = np.abs(v)

    if td0_valid is None:
        td0_valid = np.zeros(n, dtype=bool)
    if td0_draw is None:
        td0_draw = np.zeros(n, dtype=bool)

    pol_valid = np.zeros(n, dtype=bool)
    top1 = np.zeros(n, dtype=np.float64)
    ent = np.zeros(n, dtype=np.float64)
    eff_moves = np.zeros(n, dtype=np.float64)
    nz_cells = np.zeros(n, dtype=np.float64)
    top1_dist_le2 = np.zeros(n, dtype=bool)
    top1_on_occ = np.zeros(n, dtype=bool)
    zero_pol_rows = 0
    missing_pol_rows = 0
    pol_sum_min = math.inf
    pol_sum_max = -math.inf
    pol_sum_total = 0.0
    pol_sum_n = 0

    if pol_arr is None:
        missing_pol_rows = n
    else:
        pol_f32 = pol_arr.astype(np.float32, copy=False)
        fin = np.isfinite(pol_f32).all(axis=1) & (pol_f32.min(axis=1) >= 0.0)
        ps = pol_f32.sum(axis=1, dtype=np.float64)
        pol_valid = fin & (ps > 0.0)
        zero_pol_rows = int((~pol_valid).sum())
        if np.any(pol_valid):
            ps_v = ps[pol_valid]
            pol_sum_min = float(ps_v.min())
            pol_sum_max = float(ps_v.max())
            pol_sum_total = float(ps_v.sum())
            pol_sum_n = int(len(ps_v))

            p_norm = pol_f32[pol_valid].astype(np.float64) / ps_v[:, None]
            t1_idx = pol_f32[pol_valid].argmax(axis=1)
            top1[pol_valid] = p_norm[np.arange(len(ps_v)), t1_idx]
            nz_cells[pol_valid] = (pol_f32[pol_valid] > 0).sum(axis=1)

            log_p = np.where(p_norm > 0.0, np.log(np.maximum(p_norm, 1e-30)), 0.0)
            h_val = -(p_norm * log_p).sum(axis=1)
            h_val = np.maximum(h_val, 0.0)
            ent[pol_valid] = h_val
            eff_moves[pol_valid] = np.exp(h_val)

            occ_v = occ[pol_valid]
            top1_on_occ[pol_valid] = occ_v[np.arange(len(ps_v)), t1_idx]

            ply_v = ply[pol_valid]
            near = (_DIST2_MASK[t1_idx] & occ_v).any(axis=1) | (ply_v == 0)
            top1_dist_le2[pol_valid] = near

    occ_u8 = occ.astype(np.int32)
    stone_center = (occ_u8[:, _IS_CENTER_CELL]).sum(axis=1)
    stone_mid = (occ_u8[:, _IS_MID_CELL]).sum(axis=1)
    stone_edge = (occ_u8[:, _IS_EDGE_CELL]).sum(axis=1)
    stone_border = (occ_u8[:, _IS_BORDER_CELL]).sum(axis=1)

    r_occ = np.where(occ, _ROWS[None, :], -1)
    r_occ_min = np.where(occ, _ROWS[None, :], BOARD_SIZE)
    c_occ = np.where(occ, _COLS[None, :], -1)
    c_occ_min = np.where(occ, _COLS[None, :], BOARD_SIZE)
    r_span = r_occ.max(axis=1) - r_occ_min.min(axis=1) + 1
    c_span = c_occ.max(axis=1) - c_occ_min.min(axis=1) + 1
    bbox_span = np.where(ply > 0, np.maximum(r_span, c_span), 0).astype(np.float64)

    ply_clipped = np.clip(ply, 0, HW)
    ply_hist = np.bincount(ply_clipped, minlength=HW + 1).astype(np.int64)

    g_acc = _BandAccum()
    all_mask = np.ones(n, dtype=bool)
    _update_band_accum(
        g_acc, all_mask, wld_ok, w, l, d, v, abs_v, ply, td0_valid, td0_draw,
        pol_valid, top1, ent, eff_moves, nz_cells, top1_dist_le2, top1_on_occ,
        stone_center, stone_mid, stone_edge, stone_border, bbox_span,
    )

    fine_accs: dict[str, _BandAccum] = {}
    for label, lo, hi in FINE_PLY_BANDS:
        acc = _BandAccum()
        m = (ply >= lo) & (ply <= hi)
        _update_band_accum(
            acc, m, wld_ok, w, l, d, v, abs_v, ply, td0_valid, td0_draw,
            pol_valid, top1, ent, eff_moves, nz_cells, top1_dist_le2, top1_on_occ,
            stone_center, stone_mid, stone_edge, stone_border, bbox_span,
        )
        fine_accs[label] = acc

    macro_accs: dict[str, _BandAccum] = {}
    macro_idx_arr = np.full(n, len(MACRO_PLY_BANDS) - 1, dtype=np.int8)
    for midx, (label, lo, hi) in enumerate(MACRO_PLY_BANDS):
        acc = _BandAccum()
        m = (ply >= lo) & (ply <= hi)
        macro_idx_arr[m] = midx
        _update_band_accum(
            acc, m, wld_ok, w, l, d, v, abs_v, ply, td0_valid, td0_draw,
            pol_valid, top1, ent, eff_moves, nz_cells, top1_dist_le2, top1_on_occ,
            stone_center, stone_mid, stone_edge, stone_border, bbox_span,
        )
        macro_accs[label] = acc

    if d4_keep_prob >= 1.0:
        d4_keys = _d4_canonical_keys_58(own, opp)
        d4_macro = macro_idx_arr
    elif d4_keep_prob > 0.0:
        eff_rng = rng if rng is not None else np.random.default_rng(42)
        pick = eff_rng.random(n) < d4_keep_prob
        if np.any(pick):
            d4_keys = _d4_canonical_keys_58(own[pick], opp[pick])
            d4_macro = macro_idx_arr[pick]
        else:
            d4_keys = np.empty(0, dtype="S58")
            d4_macro = np.empty(0, dtype=np.int8)
    else:
        d4_keys = np.empty(0, dtype="S58")
        d4_macro = np.empty(0, dtype=np.int8)

    return {
        "rows": n,
        "kind": kind,
        "ply_hist": ply_hist,
        "global": g_acc,
        "fine": fine_accs,
        "macro": macro_accs,
        "odd_stone_rows": odd_stone_rows,
        "odd_own_gt_opp_rows": odd_own_gt_opp_rows,
        "invalid_stone_parity_rows": invalid_stone_parity_rows,
        "bad_wld_rows": bad_wld_rows,
        "zero_pol_rows": zero_pol_rows,
        "missing_pol_rows": missing_pol_rows,
        "pol_sum_min": pol_sum_min,
        "pol_sum_max": pol_sum_max,
        "pol_sum_total": pol_sum_total,
        "pol_sum_n": pol_sum_n,
        "d4_keys": d4_keys,
        "d4_macro_idx": d4_macro,
        "teacher_meta": teacher_meta,
    }


def _profile_single_npz_shard(
    path: str,
    d4_keep_prob: float,
    seed: int,
) -> dict[str, Any]:
    """Process one `.npz` shard and return mergeable accumulators + sampled D4 keys."""
    rng = np.random.default_rng(seed)
    with np.load(path) as z:
        keys = set(z.files)
        if "binaryInputNCHWPacked" not in keys:
            raise ValueError(f"Shard {path} missing binaryInputNCHWPacked (keys={sorted(keys)})")
        bn = z["binaryInputNCHWPacked"]
        n = int(bn.shape[0])
        if n == 0:
            return profile_npz_arrays(
                np.empty((0, 29), dtype=np.uint8),
                np.empty((0, 29), dtype=np.uint8),
                np.empty((0, 3), dtype=np.float32),
                None,
                d4_keep_prob=d4_keep_prob,
                rng=rng,
                kind="empty",
            )

        # Support both (N, 22, 29) training shards and (N, 2, 29) / (N, 3, 29) teacher shards.
        if bn.shape[1] >= 3:
            own_packed = bn[:, 1, :]
            opp_packed = bn[:, 2, :]
        elif bn.shape[1] == 2:
            own_packed = bn[:, 0, :]
            opp_packed = bn[:, 1, :]
        else:
            raise ValueError(f"Unexpected binaryInputNCHWPacked shape {bn.shape} in {path}")

        # Extract WLD + optional TD0 draw channel.
        td0_valid = np.zeros(n, dtype=bool)
        td0_draw = np.zeros(n, dtype=bool)
        if "globalTargetsNC" in keys:
            gt = z["globalTargetsNC"].astype(np.float32, copy=False)
            kind = "katago_npz"
            wld = gt[:, 16:19] if gt.shape[1] >= 19 else gt[:, 0:3]
            if gt.shape[1] >= 3:
                td0_sum = gt[:, 0] + gt[:, 1] + gt[:, 2]
                td0_valid = (
                    np.isfinite(gt[:, 0:3]).all(axis=1)
                    & (gt[:, 0:3].min(axis=1) >= -WLD_BOUNDS_EPS)
                    & (gt[:, 0:3].max(axis=1) <= 1.0 + WLD_BOUNDS_EPS)
                    & (np.abs(td0_sum - 1.0) <= WLD_SUM_TOL)
                )
                td0_draw = gt[:, 2] > 0.5
        elif "teacher_wld" in keys:
            kind = "teacher_npz"
            wld = z["teacher_wld"].astype(np.float32, copy=False)
        elif "teacher_val" in keys:
            kind = "teacher_npz"
            wld = z["teacher_val"].astype(np.float32, copy=False)
        else:
            raise ValueError(f"Shard {path} has neither globalTargetsNC nor teacher_wld")

        # Extract policy; count missing policy arrays explicitly instead of silently skipping.
        pol_arr: np.ndarray | None = None
        if "policyTargetsNCMove" in keys:
            pol_arr = z["policyTargetsNCMove"][:, 0, :HW].astype(np.float32, copy=False)
        elif "teacher_pol" in keys:
            pol_arr = z["teacher_pol"][:, :HW].astype(np.float32, copy=False)

        teacher_meta = None
        if "teacher_meta_json" in keys:
            try:
                raw_m = z["teacher_meta_json"]
                s_m = raw_m.item() if raw_m.ndim == 0 else str(raw_m)
                if isinstance(s_m, bytes):
                    s_m = s_m.decode("utf-8", errors="replace")
                teacher_meta = json.loads(str(s_m))
            except Exception:
                teacher_meta = None

    return profile_npz_arrays(
        own_packed,
        opp_packed,
        wld,
        pol_arr,
        td0_valid=td0_valid,
        td0_draw=td0_draw,
        d4_keep_prob=d4_keep_prob,
        rng=rng,
        kind=kind,
        teacher_meta=teacher_meta,
    )


def _percentiles_from_hist(hist: np.ndarray, qs: Sequence[int]) -> dict[str, int]:
    total = int(hist.sum())
    if total == 0:
        return {f"p{q}": 0 for q in qs}
    cdf = np.cumsum(hist)
    out: dict[str, int] = {}
    for q in qs:
        rank = max(1, int(math.ceil(total * (q / 100.0))))
        idx = int(np.searchsorted(cdf, rank, side="left"))
        out[f"p{q}"] = min(idx, len(hist) - 1)
    return out


def _compute_d4_diversity(
    keys_chunks: list[np.ndarray],
    macro_chunks: list[np.ndarray],
    mode: str,
) -> dict[str, Any]:
    if not keys_chunks:
        return {"mode": mode, "rows_scanned": 0, "unique_boards": 0, "unique_ratio": None, "natural_dup_factor": None, "per_macro_band": {}}
    all_keys = np.concatenate(keys_chunks)
    all_macro = np.concatenate(macro_chunks)
    n = int(len(all_keys))
    if n == 0:
        return {"mode": mode, "rows_scanned": 0, "unique_boards": 0, "unique_ratio": None, "natural_dup_factor": None, "per_macro_band": {}}

    _, counts = np.unique(all_keys, return_counts=True)
    uniq = int(len(counts))
    dup_ge10_rows = int(counts[counts >= 10].sum())
    dup_ge100_rows = int(counts[counts >= 100].sum())
    top_counts = np.sort(counts)[-100:] if len(counts) >= 100 else counts
    top100_rows = int(top_counts.sum())

    per_macro: dict[str, Any] = {}
    for midx, (label, _, _) in enumerate(MACRO_PLY_BANDS):
        m = all_macro == midx
        mn = int(m.sum())
        if mn == 0:
            per_macro[label] = {"rows_scanned": 0, "unique_boards": 0, "unique_ratio": None, "natural_dup_factor": None, "dup_ge10_row_frac": None}
            continue
        _, mc = np.unique(all_keys[m], return_counts=True)
        mu = int(len(mc))
        per_macro[label] = {
            "rows_scanned": mn,
            "unique_boards": mu,
            "unique_ratio": round(mu / mn, 5),
            "natural_dup_factor": round(mn / max(mu, 1), 4),
            "dup_ge10_row_frac": round(int(mc[mc >= 10].sum()) / mn, 5),
        }

    return {
        "mode": mode,
        "rows_scanned": n,
        "unique_boards": uniq,
        "unique_ratio": round(uniq / n, 5),
        "natural_dup_factor": round(n / max(uniq, 1), 4),
        "dup_ge10_row_frac": round(dup_ge10_rows / n, 5),
        "dup_ge100_row_frac": round(dup_ge100_rows / n, 5),
        "top100_board_row_frac": round(top100_rows / n, 5),
        "per_macro_band": per_macro,
    }


def _estimate_total_npz_rows(files: Sequence[str]) -> int:
    """Estimate total rows across `files`, skipping leading empty shards."""
    non_empty_rows: list[int] = []
    # Check up to 8 evenly spaced files (and fall back to linear scan until first non-empty shard).
    probe_indices = sorted(set(np.linspace(0, len(files) - 1, min(8, len(files)), dtype=int).tolist()))
    for idx in probe_indices:
        with np.load(files[idx]) as z:
            if "binaryInputNCHWPacked" in z.files:
                r = int(z["binaryInputNCHWPacked"].shape[0])
                if r > 0:
                    non_empty_rows.append(r)
    if not non_empty_rows:
        for fp in files:
            with np.load(fp) as z:
                if "binaryInputNCHWPacked" in z.files:
                    r = int(z["binaryInputNCHWPacked"].shape[0])
                    if r > 0:
                        non_empty_rows.append(r)
                        break
    if not non_empty_rows:
        return 0
    avg = sum(non_empty_rows) / len(non_empty_rows)
    return int(round(avg * len(files)))


def profile_ab_jsonl_dir(
    data_dir: str | Path,
    name: str | None = None,
    max_files: int = 0,
    mate_thresh: int = 20000,
) -> dict[str, Any]:
    """Profile a raw Momoku Alpha-Beta `.jsonl.gz` selfplay directory."""
    t0 = time.time()
    root = Path(data_dir).resolve()
    all_files = discover_shard_files(root, ".jsonl.gz")
    if not all_files:
        raise FileNotFoundError(f"No .jsonl.gz shards found under {root}")
    discovered_count = len(all_files)
    is_partial = max_files > 0 and max_files < discovered_count
    files = all_files[:max_files] if max_files > 0 else all_files

    end_hist: Counter[str] = Counter()
    bd_hist: Counter[str] = Counter()
    winner_hist: Counter[str] = Counter()
    ply_hist = np.zeros(HW + 1, dtype=np.int64)
    band_counts = {b[0]: [0, 0, 0, 0] for b in MACRO_PLY_BANDS}  # [total, draw_game, mate, depth_sum]
    total_games = 0
    total_plies = 0
    total_draw_plies = 0
    total_mate_plies = 0
    total_depth_sum = 0
    dup_game_hashes: Counter[str] = Counter()
    op_center = op_mid = op_edge = op_total = 0

    for fp in files:
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for ln in fh:
                ln_s = ln.strip()
                if not ln_s:
                    continue
                g = json.loads(ln_s)
                total_games += 1
                mvs = g.get("mv") or []
                dup_game_hashes[" ".join(mvs)] += 1
                end_r = str(g.get("end", "other"))
                end_hist[end_r] += 1
                w_raw = g.get("w")
                w_str = str(w_raw)
                winner_hist[w_str] += 1
                is_draw = (w_raw in (0, "D", "draw", None)) or end_r.startswith("draw")

                op = int(g.get("op", 0))
                for sq in mvs[:op]:
                    parts = str(sq).split(",")
                    if len(parts) == 2:
                        x, y = int(parts[0]), int(parts[1])
                        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
                            dist = max(abs(x - 7), abs(y - 7))
                            op_total += 1
                            if dist <= 3:
                                op_center += 1
                            elif dist <= 5:
                                op_mid += 1
                            else:
                                op_edge += 1

                scs = g.get("sc") or []
                dps = g.get("dp") or []
                bds = g.get("bd") or []
                for i, sc in enumerate(scs):
                    ply = op + i
                    if ply < 3 or ply >= HW:
                        continue
                    dp = int(dps[i]) if i < len(dps) else 0
                    if dp <= 0:
                        continue
                    total_plies += 1
                    total_depth_sum += dp
                    if is_draw:
                        total_draw_plies += 1
                    ply_hist[min(ply, HW)] += 1
                    bd_val = str(bds[i]) if i < len(bds) else "?"
                    bd_hist[bd_val if bd_val else "exact_empty"] += 1
                    is_mate = abs(int(sc)) >= mate_thresh
                    if is_mate:
                        total_mate_plies += 1
                    for lbl, lo, hi in MACRO_PLY_BANDS:
                        if lo <= ply <= hi:
                            st = band_counts[lbl]
                            st[0] += 1
                            if is_draw:
                                st[1] += 1
                            if is_mate:
                                st[2] += 1
                            st[3] += dp
                            break

    uniq_games = len(dup_game_hashes)
    extra_dup_games = total_games - uniq_games
    macro_summary: dict[str, Any] = {}
    for lbl, _, _ in MACRO_PLY_BANDS:
        tot, drw, mat, dsum = band_counts[lbl]
        macro_summary[lbl] = {
            "count": tot,
            "frac": round(tot / max(total_plies, 1), 6),
            "draw_game_frac": round(drw / max(tot, 1), 5) if tot else None,
            "mate_frac": round(mat / max(tot, 1), 5) if tot else None,
            "mean_depth": round(dsum / max(tot, 1), 3) if tot else None,
        }

    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profiled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": name or root.name,
        "dataset_dir": str(root),
        "dataset_kind": "ab_jsonl_gz",
        "is_partial": is_partial,
        "shards_discovered": discovered_count,
        "num_shards": len(files),
        "total_games": total_games,
        "unique_games": uniq_games,
        "dup_game_frac": round(extra_dup_games / max(total_games, 1), 5),
        "total_rows": total_plies,
        "global_ab": {
            "draw_game_frac": round(total_draw_plies / max(total_plies, 1), 5) if total_plies else None,
            "mate_frac": round(total_mate_plies / max(total_plies, 1), 5) if total_plies else None,
            "mean_depth": round(total_depth_sum / max(total_plies, 1), 3) if total_plies else None,
        },
        "ply_percentiles": _percentiles_from_hist(ply_hist, (10, 25, 50, 75, 90, 95, 99)),
        "ply_ge55_frac": round(int(ply_hist[55:].sum()) / max(total_plies, 1), 6),
        "ply_ge80_frac": round(int(ply_hist[80:].sum()) / max(total_plies, 1), 6),
        "end_reason_hist": {k: int(v) for k, v in sorted(end_hist.items())},
        "winner_hist": {k: int(v) for k, v in sorted(winner_hist.items())},
        "bd_hist": {k: int(v) for k, v in sorted(bd_hist.items())},
        "opening_geometry": {
            "stones": op_total,
            "center_le3_frac": round(op_center / max(op_total, 1), 5) if op_total else None,
            "mid_4_5_frac": round(op_mid / max(op_total, 1), 5) if op_total else None,
            "edge_ge6_frac": round(op_edge / max(op_total, 1), 5) if op_total else None,
        },
        "ab_macro_bands": macro_summary,
        "elapsed_s": round(time.time() - t0, 2),
    }


def extract_manifest_provenance(m: Mapping[str, Any]) -> dict[str, Any]:
    """Extract normalized provenance summary from a `build_dataset.py` manifest dict."""
    p1_tea = m.get("phase1_teachers") or m.get("phase1_teacher") or {}
    cfg_m = m.get("config") if isinstance(m.get("config"), Mapping) else {}
    return {
        "build_id": m.get("build_id"),
        "name": m.get("name"),
        "kd_alpha": m.get("kd_alpha", cfg_m.get("kd_alpha")),
        "mcts_val_kd_alpha": cfg_m.get("mcts_val_kd_alpha"),
        "mcts_pol_kd_alpha": cfg_m.get("mcts_pol_kd_alpha"),
        "mcts_pol_early_max_ply": cfg_m.get("mcts_pol_early_max_ply"),
        "mcts_pol_kd_alpha_early": cfg_m.get("mcts_pol_kd_alpha_early"),
        "mcts_pol_early_temp": cfg_m.get("mcts_pol_early_temp"),
        "mcts_pol_late_temp": cfg_m.get("mcts_pol_late_temp"),
        "ab_val_kd_alpha": cfg_m.get("ab_val_kd_alpha"),
        "ab_wm_kd_alpha": cfg_m.get("ab_wm_kd_alpha"),
        "ab_aux_val_weight": cfg_m.get("ab_aux_val_weight"),
        "ab_aux_pol_weight": cfg_m.get("ab_aux_pol_weight"),
        "ab_bestmove_policy_weight": cfg_m.get("ab_bestmove_policy_weight"),
        "mcts_td0_weight": cfg_m.get("mcts_td0_weight"),
        "ab_td0_weight": cfg_m.get("ab_td0_weight"),
        "ab_policy_temp": cfg_m.get("ab_policy_temp"),
        "ab_cp_temp": m.get("ab_cp_temp", cfg_m.get("ab_cp_temp")),
        "ab_bd_policy": cfg_m.get("ab_bd_policy"),
        "ab_min_ply": cfg_m.get("ab_min_ply"),
        "ab_max_ply": cfg_m.get("ab_max_ply"),
        "mcts_min_ply": cfg_m.get("mcts_min_ply"),
        "mcts_max_ply": cfg_m.get("mcts_max_ply"),
        "mcts_draw_keep_prob": cfg_m.get("mcts_draw_keep_prob"),
        "mcts_draw_keep_by_ply_band": cfg_m.get("mcts_draw_keep_by_ply_band"),
        "ab_draw_keep_prob": cfg_m.get("ab_draw_keep_prob"),
        "ab_draw_keep_by_ply_band": cfg_m.get("ab_draw_keep_by_ply_band"),
        "contract_path": cfg_m.get("contract_path"),
        "mcts": m.get("mcts"),
        "ab": m.get("ab"),
        "evalraw_provenance": p1_tea.get("evalraw_provenance") if isinstance(p1_tea, Mapping) else None,
    }


def finalize_npz_results(
    results: Sequence[Mapping[str, Any]],
    *,
    name: str,
    dataset_dir: str,
    num_shards: int,
    shards_discovered: int,
    is_partial: bool,
    d4_mode: str,
    elapsed_s: float,
    provenance: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate per-shard/per-batch `profile_npz_arrays` results into a `profile.json` payload."""
    total_rows = 0
    ply_hist = np.zeros(HW + 1, dtype=np.int64)
    g_acc = _BandAccum()
    fine_accs = {b[0]: _BandAccum() for b in FINE_PLY_BANDS}
    macro_accs = {b[0]: _BandAccum() for b in MACRO_PLY_BANDS}
    odd_stone_rows = 0
    odd_own_gt_opp_rows = 0
    invalid_stone_parity_rows = 0
    bad_wld_rows = 0
    zero_pol_rows = 0
    missing_pol_rows = 0
    pol_sum_min = math.inf
    pol_sum_max = -math.inf
    pol_sum_total = 0.0
    pol_sum_n = 0
    d4_keys_chunks: list[np.ndarray] = []
    d4_macro_chunks: list[np.ndarray] = []
    kinds: Counter[str] = Counter()
    teacher_metas: list[dict[str, Any]] = []

    for r in results:
        total_rows += r["rows"]
        if r["kind"] != "empty":
            kinds[r["kind"]] += 1
        ply_hist += r["ply_hist"]
        g_acc.merge(r["global"])
        for lbl in fine_accs:
            fine_accs[lbl].merge(r["fine"][lbl])
        for lbl in macro_accs:
            macro_accs[lbl].merge(r["macro"][lbl])
        odd_stone_rows += r["odd_stone_rows"]
        odd_own_gt_opp_rows += r["odd_own_gt_opp_rows"]
        invalid_stone_parity_rows += int(r.get("invalid_stone_parity_rows", 0))
        bad_wld_rows += r["bad_wld_rows"]
        zero_pol_rows += r["zero_pol_rows"]
        missing_pol_rows += r["missing_pol_rows"]
        if r["pol_sum_n"] > 0:
            pol_sum_min = min(pol_sum_min, r["pol_sum_min"])
            pol_sum_max = max(pol_sum_max, r["pol_sum_max"])
            pol_sum_total += r["pol_sum_total"]
            pol_sum_n += r["pol_sum_n"]
        if len(r["d4_keys"]) > 0:
            d4_keys_chunks.append(r["d4_keys"])
            d4_macro_chunks.append(r["d4_macro_idx"])
        if r["teacher_meta"] is not None and len(teacher_metas) < 1:
            teacher_metas.append(r["teacher_meta"])

    dataset_kind = kinds.most_common(1)[0][0] if kinds else "empty"
    global_stats = g_acc.finalize(total_rows)
    fine_out = {lbl: fine_accs[lbl].finalize(total_rows) for lbl, _, _ in FINE_PLY_BANDS}
    macro_out = {lbl: macro_accs[lbl].finalize(total_rows) for lbl, _, _ in MACRO_PLY_BANDS}

    ply_ge55_frac = round(int(ply_hist[55:].sum()) / max(total_rows, 1), 6) if total_rows else 0.0
    ply_ge80_frac = round(int(ply_hist[80:].sum()) / max(total_rows, 1), 6) if total_rows else 0.0
    ply_ge95_frac = round(int(ply_hist[95:].sum()) / max(total_rows, 1), 6) if total_rows else 0.0
    ply_lt55_frac = round(int(ply_hist[:55].sum()) / max(total_rows, 1), 6) if total_rows else 0.0

    prov_out: dict[str, Any] = dict(provenance) if provenance else {}
    if teacher_metas and "shard_teacher_meta" not in prov_out:
        prov_out["shard_teacher_meta"] = teacher_metas[0]

    diversity = _compute_d4_diversity(d4_keys_chunks, d4_macro_chunks, d4_mode)

    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "profiled_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": name,
        "dataset_dir": dataset_dir,
        "dataset_kind": dataset_kind,
        "is_partial": is_partial,
        "shards_discovered": shards_discovered,
        "num_shards": num_shards,
        "total_rows": int(total_rows),
        "ply_summary": {
            "percentiles": _percentiles_from_hist(ply_hist, (10, 25, 50, 75, 90, 95, 99)),
            "ply_lt55_frac": ply_lt55_frac,
            "ply_ge55_frac": ply_ge55_frac,
            "ply_ge80_frac": ply_ge80_frac,
            "ply_ge95_frac": ply_ge95_frac,
        },
        "global": global_stats,
        "macro_bands": macro_out,
        "ply_bands": fine_out,
        "geometry": {
            "global_center_frac": global_stats["stone_center_frac"],
            "global_mid_frac": global_stats["stone_mid_frac"],
            "global_edge_frac": global_stats["stone_edge_frac"],
            "global_border_frac": global_stats["stone_border_frac"],
            "ply_le15_center_frac": macro_out["0-15"]["stone_center_frac"],
            "ply_le15_mid_frac": macro_out["0-15"]["stone_mid_frac"],
            "ply_le15_edge_frac": macro_out["0-15"]["stone_edge_frac"],
            "ply_16_35_center_frac": macro_out["16-35"]["stone_center_frac"],
            "ply_16_35_edge_frac": macro_out["16-35"]["stone_edge_frac"],
            "mean_bbox_span": global_stats["mean_bbox_span"],
        },
        "integrity": {
            "bad_wld_rows": bad_wld_rows,
            "zero_pol_rows": zero_pol_rows,
            "missing_pol_rows": missing_pol_rows,
            "top1_on_occ_rows": int(g_acc.top1_on_occ_n),
            "top1_on_occ_frac": global_stats["top1_on_occ_frac"],
            "odd_stone_rows": odd_stone_rows,
            "odd_own_gt_opp_rows": odd_own_gt_opp_rows,
            "odd_own_gt_opp_frac": round(odd_own_gt_opp_rows / max(odd_stone_rows, 1), 6) if odd_stone_rows else 0.0,
            "invalid_stone_parity_rows": invalid_stone_parity_rows,
            "invalid_stone_parity_frac": round(invalid_stone_parity_rows / max(total_rows, 1), 6) if total_rows else 0.0,
            "pol_sum_min": round(pol_sum_min, 3) if pol_sum_n else None,
            "pol_sum_max": round(pol_sum_max, 3) if pol_sum_n else None,
            "pol_sum_mean": round(pol_sum_total / pol_sum_n, 3) if pol_sum_n else None,
        },
        "diversity": diversity,
        "provenance": prov_out,
        "elapsed_s": round(elapsed_s, 2),
    }


def profile_npz_dataset(
    data_dir: str | Path,
    name: str | None = None,
    workers: int = 4,
    d4_max_rows: int = 500_000,
    exact_d4: bool = False,
    seed: int = 42,
    max_shards: int = 0,
) -> dict[str, Any]:
    """Scan all `.npz` shards in `data_dir` and build a comprehensive `profile.json`."""
    t0 = time.time()
    root = Path(data_dir).resolve()
    all_files = discover_shard_files(root, ".npz")
    if not all_files:
        # Auto-fallback to AB .jsonl.gz if present.
        if discover_shard_files(root, ".jsonl.gz"):
            return profile_ab_jsonl_dir(root, name=name, max_files=max_shards)
        raise FileNotFoundError(f"No .npz or .jsonl.gz shards found under {root}")

    discovered_count = len(all_files)
    is_partial = max_shards > 0 and max_shards < discovered_count
    files = all_files[:max_shards] if max_shards > 0 else all_files

    est_total = _estimate_total_npz_rows(files)
    if not is_partial:
        audit_p_est = root / "audit.json"
        if audit_p_est.is_file():
            try:
                a_est = json.loads(audit_p_est.read_text(encoding="utf-8"))
                if (
                    isinstance(a_est, dict)
                    and a_est.get("pass") is True
                    and a_est.get("num_shards") == len(files)
                    and type(a_est.get("total_rows")) is int
                    and a_est["total_rows"] >= 0
                ):
                    est_total = int(a_est["total_rows"])
            except Exception:
                pass
    if est_total == 0:
        d4_keep_prob = 0.0
        d4_mode = "empty"
    elif exact_d4:
        d4_keep_prob = 1.0
        d4_mode = "exact"
    elif d4_max_rows <= 0:
        d4_keep_prob = 0.0
        d4_mode = "disabled"
    else:
        d4_keep_prob = min(1.0, float(d4_max_rows) / float(est_total))
        d4_mode = "exact" if d4_keep_prob >= 1.0 else "sampled"

    eff_workers = max(1, min(int(workers), len(files)))
    results: list[dict[str, Any]] = []
    if eff_workers == 1:
        for i, fp in enumerate(files):
            results.append(_profile_single_npz_shard(fp, d4_keep_prob, seed + i * 1009))
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            futs = [
                pool.submit(_profile_single_npz_shard, fp, d4_keep_prob, seed + i * 1009)
                for i, fp in enumerate(files)
            ]
            for fut in futs:
                results.append(fut.result())

    # Read optional sibling manifest.json and audit.json for rich provenance.
    provenance: dict[str, Any] = {}
    manifest_p = root / "manifest.json"
    if manifest_p.is_file():
        try:
            m = json.loads(manifest_p.read_text(encoding="utf-8"))
            provenance["manifest"] = extract_manifest_provenance(m)
        except Exception as exc:
            provenance["manifest_error"] = str(exc)

    audit_p = root / "audit.json"
    if audit_p.is_file():
        try:
            a = json.loads(audit_p.read_text(encoding="utf-8"))
            provenance["audit"] = {
                "pass": a.get("pass"),
                "violations": a.get("violations"),
                "audited_at_utc": a.get("audited_at_utc"),
                "leak_hits": a.get("invariants", {}).get("leak_hits"),
            }
        except Exception as exc:
            provenance["audit_error"] = str(exc)

    return finalize_npz_results(
        results,
        name=name or root.name,
        dataset_dir=str(root),
        num_shards=len(files),
        shards_discovered=discovered_count,
        is_partial=is_partial,
        d4_mode=d4_mode,
        elapsed_s=time.time() - t0,
        provenance=provenance,
    )


def _resolve_metric(profile: Mapping[str, Any], path: str) -> tuple[bool, Any]:
    """Resolve a dotted metric path like `macro_bands.36-54.mean_d`."""
    cur: Any = profile
    for part in path.split("."):
        if isinstance(cur, Mapping) and part in cur:
            cur = cur[part]
        else:
            return False, None
    return True, cur


def _is_real_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def load_profile_or_dir(path_str: str | Path) -> dict[str, Any]:
    p = Path(path_str)
    if p.is_dir():
        cand = p / "profile.json"
        if not cand.is_file():
            raise FileNotFoundError(
                f"Directory {p} does not contain profile.json; run `dataset_profile.py profile --dir {p}` first."
            )
        p = cand
    if not p.is_file():
        raise FileNotFoundError(f"Profile file not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("schema_version") != PROFILE_SCHEMA_VERSION:
        raise ValueError(f"Invalid or unsupported profile schema in {p}")
    return data


def validate_contract_schema(contract: Any) -> list[dict[str, Any]]:
    """Strictly validate a YAML distribution contract (fail-closed on malformed rules)."""
    if not isinstance(contract, Mapping):
        raise ValueError("Contract root must be a mapping")
    ver = contract.get("schema_version")
    if type(ver) is not int or ver != CONTRACT_SCHEMA_VERSION:
        raise ValueError(f"Contract schema_version must be {CONTRACT_SCHEMA_VERSION}, got {ver!r}")
    rules = contract.get("rules")
    if not isinstance(rules, list) or len(rules) == 0:
        raise ValueError("Contract must define a non-empty `rules` list")

    allowed_rule_keys = {"metric", "min", "max", "severity", "description"}
    normalized: list[dict[str, Any]] = []
    for idx, r in enumerate(rules):
        if not isinstance(r, Mapping):
            raise ValueError(f"Contract rule #{idx} must be a mapping")
        extra = set(r.keys()) - allowed_rule_keys
        if extra:
            raise ValueError(f"Contract rule #{idx} has unknown key(s): {sorted(extra)}")
        metric = r.get("metric")
        if not isinstance(metric, str) or not metric.strip():
            raise ValueError(f"Contract rule #{idx} requires non-empty string `metric`")
        has_min = "min" in r
        has_max = "max" in r
        if not has_min and not has_max:
            raise ValueError(f"Contract rule #{idx} ({metric}) must set at least one of `min` or `max`")
        # Fail closed on explicit null (`min:` / `max: null`) instead of silently dropping the bound.
        lo = r["min"] if has_min else None
        hi = r["max"] if has_max else None
        if has_min and not _is_real_number(lo):
            raise ValueError(f"Contract rule #{idx} ({metric}) has invalid `min`: {lo!r}")
        if has_max and not _is_real_number(hi):
            raise ValueError(f"Contract rule #{idx} ({metric}) has invalid `max`: {hi!r}")
        if lo is not None and hi is not None and float(lo) > float(hi):
            raise ValueError(f"Contract rule #{idx} ({metric}) has min ({lo}) > max ({hi})")
        sev = r.get("severity", "error")
        if sev not in ("error", "warn"):
            raise ValueError(f"Contract rule #{idx} ({metric}) has invalid severity {sev!r} (expected 'error' or 'warn')")
        desc = r.get("description", "")
        if not isinstance(desc, str):
            raise ValueError(f"Contract rule #{idx} ({metric}) description must be a string")
        normalized.append(
            {
                "metric": metric.strip(),
                "min": float(lo) if lo is not None else None,
                "max": float(hi) if hi is not None else None,
                "severity": sev,
                "description": desc,
            }
        )
    return normalized


def check_profile_contract(
    profile: Mapping[str, Any],
    contract: Mapping[str, Any],
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Evaluate a profile against a validated distribution contract (fail-closed on partial scans)."""
    rules = validate_contract_schema(contract)
    results: list[dict[str, Any]] = []
    errors = 0
    warnings = 0

    if bool(profile.get("is_partial")) and not allow_partial:
        errors += 1
        results.append(
            {
                "metric": "is_partial",
                "status": "FAIL",
                "severity": "error",
                "actual": 1.0,
                "min": None,
                "max": 0.0,
                "reason": "partial_profile_rejected",
                "description": (
                    f"Profile only scanned {profile.get('num_shards')}/{profile.get('shards_discovered')} shards; "
                    "re-run full profile without --max-shards (or pass --allow-partial for smoke checks)."
                ),
            }
        )

    for rule in rules:
        metric = rule["metric"]
        found, actual = _resolve_metric(profile, metric)
        lo = rule["min"]
        hi = rule["max"]
        sev = rule["severity"]

        if not found or actual is None or not _is_real_number(actual):
            status = "FAIL" if sev == "error" else "WARN"
            reason = "missing_or_null"
            val_num = None
        else:
            val_num = float(actual)
            ok_lo = (lo is None) or (val_num >= lo)
            ok_hi = (hi is None) or (val_num <= hi)
            if ok_lo and ok_hi:
                status = "PASS"
                reason = "in_range"
            else:
                status = "FAIL" if sev == "error" else "WARN"
                reason = "below_min" if not ok_lo else "above_max"

        if status == "FAIL":
            errors += 1
        elif status == "WARN":
            warnings += 1

        results.append(
            {
                "metric": metric,
                "status": status,
                "severity": sev,
                "actual": val_num,
                "min": lo,
                "max": hi,
                "reason": reason,
                "description": rule["description"],
            }
        )

    return {
        "schema_version": CONTRACT_SCHEMA_VERSION,
        "contract_name": str(contract.get("name", "unnamed")),
        "profile_name": str(profile.get("name", "unnamed")),
        "pass": errors == 0,
        "error_count": errors,
        "warn_count": warnings,
        "total_rules": len(rules),
        "results": results,
    }


# Default diff alert thresholds (warn, fail) on absolute delta |cand - base|.
DEFAULT_DIFF_THRESHOLDS: dict[str, tuple[float, float]] = {
    "mean_d": (0.025, 0.050),
    "mean_abs_v": (0.030, 0.060),
    "soft_draw_frac": (0.030, 0.060),
    "frac": (0.020, 0.040),
    "only_move_frac": (0.030, 0.060),
    "mean_entropy": (0.100, 0.200),
    "ply_ge80_frac": (0.015, 0.030),
    "ply_ge55_frac": (0.010, 0.025),
    "stone_edge_frac": (0.040, 0.080),
    "mate_frac": (0.020, 0.040),
    "draw_game_frac": (0.030, 0.060),
    "dup_game_frac": (0.010, 0.025),
    "mean_depth": (1.500, 3.000),
}


def diff_profiles(base: Mapping[str, Any], cand: Mapping[str, Any]) -> dict[str, Any]:
    """Compute structured metric deltas between a baseline and candidate profile."""
    b_kind = base.get("dataset_kind")
    c_kind = cand.get("dataset_kind")
    b_is_ab = b_kind == "ab_jsonl_gz"
    c_is_ab = c_kind == "ab_jsonl_gz"
    if b_is_ab != c_is_ab:
        raise ValueError(
            f"Cannot diff incompatible dataset kinds: base={b_kind!r} vs cand={c_kind!r}"
        )

    def _entry(metric_path: str, key_for_thresh: str) -> dict[str, Any]:
        _, bv = _resolve_metric(base, metric_path)
        _, cv = _resolve_metric(cand, metric_path)
        delta = None
        rel_pct = None
        if _is_real_number(bv) and _is_real_number(cv):
            bf, cf = float(bv), float(cv)
            delta = round(cf - bf, 6)
            if abs(bf) > 1e-9:
                rel_pct = round((cf - bf) / abs(bf) * 100.0, 2)
            w_thr, f_thr = DEFAULT_DIFF_THRESHOLDS.get(key_for_thresh, (math.inf, math.inf))
            if abs(delta) >= f_thr:
                level = "ALERT"
            elif abs(delta) >= w_thr:
                level = "WARN"
            else:
                level = "OK"
        else:
            level = "N/A"
        return {
            "metric": metric_path,
            "base": bv if _is_real_number(bv) else None,
            "cand": cv if _is_real_number(cv) else None,
            "delta": delta,
            "rel_pct": rel_pct,
            "level": level,
        }

    if b_is_ab:
        global_rows = [
            _entry("total_games", "total_games"),
            _entry("unique_games", "unique_games"),
            _entry("dup_game_frac", "dup_game_frac"),
            _entry("total_rows", "total_rows"),
            _entry("ply_ge55_frac", "ply_ge55_frac"),
            _entry("ply_ge80_frac", "ply_ge80_frac"),
            _entry("global_ab.draw_game_frac", "draw_game_frac"),
            _entry("global_ab.mate_frac", "mate_frac"),
            _entry("global_ab.mean_depth", "mean_depth"),
            _entry("opening_geometry.center_le3_frac", "stone_edge_frac"),
            _entry("opening_geometry.edge_ge6_frac", "stone_edge_frac"),
        ]
        macro_rows: list[dict[str, Any]] = []
        for lbl, _, _ in MACRO_PLY_BANDS:
            for field in ("frac", "draw_game_frac", "mate_frac", "mean_depth"):
                macro_rows.append(_entry(f"ab_macro_bands.{lbl}.{field}", field))
        fine_rows: list[dict[str, Any]] = []
    else:
        global_rows = [
            _entry("total_rows", "total_rows"),
            _entry("ply_summary.ply_ge55_frac", "ply_ge55_frac"),
            _entry("ply_summary.ply_ge80_frac", "ply_ge80_frac"),
            _entry("ply_summary.ply_ge95_frac", "ply_ge80_frac"),
            _entry("global.mean_w", "mean_w"),
            _entry("global.mean_l", "mean_l"),
            _entry("global.mean_d", "mean_d"),
            _entry("global.mean_abs_v", "mean_abs_v"),
            _entry("global.soft_draw_frac", "soft_draw_frac"),
            _entry("global.near_mate_frac", "near_mate_frac"),
            _entry("global.decisive_frac", "decisive_frac"),
            _entry("global.mean_top1", "mean_top1"),
            _entry("global.only_move_frac", "only_move_frac"),
            _entry("global.multi_branch_frac", "only_move_frac"),
            _entry("global.mean_entropy", "mean_entropy"),
            _entry("global.mean_nz_cells", "mean_nz_cells"),
            _entry("geometry.ply_le15_center_frac", "stone_edge_frac"),
            _entry("geometry.ply_le15_edge_frac", "stone_edge_frac"),
            _entry("diversity.natural_dup_factor", "natural_dup_factor"),
        ]
        macro_rows = []
        for lbl, _, _ in MACRO_PLY_BANDS:
            for field in ("frac", "mean_d", "mean_abs_v", "soft_draw_frac", "only_move_frac", "mean_entropy"):
                macro_rows.append(_entry(f"macro_bands.{lbl}.{field}", field))
        fine_rows = []
        for lbl, _, _ in FINE_PLY_BANDS:
            for field in ("frac", "mean_d", "mean_abs_v", "soft_draw_frac", "mean_top1", "mean_entropy"):
                fine_rows.append(_entry(f"ply_bands.{lbl}.{field}", field))

    all_rows = global_rows + macro_rows + fine_rows
    return {
        "schema_version": PROFILE_SCHEMA_VERSION,
        "dataset_kind": b_kind,
        "base_name": base.get("name"),
        "cand_name": cand.get("name"),
        "alert_count": sum(1 for r in all_rows if r["level"] == "ALERT"),
        "warn_count": sum(1 for r in all_rows if r["level"] == "WARN"),
        "na_count": sum(1 for r in all_rows if r["level"] == "N/A"),
        "global": global_rows,
        "macro_bands": macro_rows,
        "ply_bands": fine_rows,
    }


def format_profile_table(profile: Mapping[str, Any]) -> str:
    """Format a compact, high-signal terminal summary table for one profile."""
    partial_tag = f" [PARTIAL {profile.get('num_shards')}/{profile.get('shards_discovered')} shards]" if profile.get("is_partial") else ""
    if profile.get("dataset_kind") == "ab_jsonl_gz":
        lines = [
            f"=== AB Raw Profile: {profile['name']}{partial_tag} ({profile['total_games']:,} games, {profile['total_rows']:,} searched plies) ===",
            f"  unique_games={profile['unique_games']:,} (dup={profile['dup_game_frac']*100:.2f}%), "
            f"ply_ge55={profile['ply_ge55_frac']*100:.2f}%, ply_ge80={profile['ply_ge80_frac']*100:.2f}%",
            f"  end_reasons={profile['end_reason_hist']}",
            f"  opening_geom={profile['opening_geometry']}",
            f"  {'band':<6} | {'frac%':>6} | {'draw_g%':>7} | {'mate%':>6} | {'depth':>6}",
        ]
        for lbl, _, _ in MACRO_PLY_BANDS:
            b = profile["ab_macro_bands"][lbl]
            dg = f"{b['draw_game_frac']*100:6.2f}%" if b["draw_game_frac"] is not None else "    n/a"
            mt = f"{b['mate_frac']*100:5.2f}%" if b["mate_frac"] is not None else "   n/a"
            dp = f"{b['mean_depth']:6.2f}" if b["mean_depth"] is not None else "   n/a"
            lines.append(f"  {lbl:<6} | {b['frac']*100:5.2f}% | {dg} | {mt} | {dp}")
        return "\n".join(lines)

    g = profile["global"]
    ps = profile["ply_summary"]
    geo = profile["geometry"]
    div = profile["diversity"]
    integ = profile["integrity"]

    def _f(val: Any, fmt: str = ".4f", scale: float = 1.0) -> str:
        if val is None:
            return "  n/a "
        return format(float(val) * scale, fmt)

    lines = [
        f"=== Dataset Profile: {profile['name']}{partial_tag} ({profile['total_rows']:,} rows, {profile['num_shards']} shards, {profile['dataset_kind']}) ===",
        f"  WLD=[{_f(g['mean_w'])}, {_f(g['mean_l'])}, {_f(g['mean_d'])}]  |W-L|={_f(g['mean_abs_v'])}  "
        f"soft_draw={_f(g['soft_draw_frac'], '.2f', 100)}%  near_mate={_f(g['near_mate_frac'], '.2f', 100)}%  "
        f"decisive={_f(g['decisive_frac'], '.2f', 100)}%",
        f"  Ply: lt55={ps['ply_lt55_frac']*100:.2f}%  ge55={ps['ply_ge55_frac']*100:.2f}%  "
        f"ge80={ps['ply_ge80_frac']*100:.2f}%  ge95={ps['ply_ge95_frac']*100:.2f}%  "
        f"P50/P90/P99={ps['percentiles']['p50']}/{ps['percentiles']['p90']}/{ps['percentiles']['p99']}",
        f"  Policy: top1={_f(g['mean_top1'])}  only={_f(g['only_move_frac'], '.2f', 100)}%  "
        f"multi={_f(g['multi_branch_frac'], '.2f', 100)}%  H={_f(g['mean_entropy'], '.3f')}  "
        f"nz={_f(g['mean_nz_cells'], '.1f')}  dist<=2={_f(g['top1_dist_le2_frac'], '.2f', 100)}%",
        f"  Geometry (ply<=15): center={_f(geo['ply_le15_center_frac'], '.1f', 100)}%  "
        f"mid={_f(geo['ply_le15_mid_frac'], '.1f', 100)}%  edge={_f(geo['ply_le15_edge_frac'], '.1f', 100)}%  "
        f"D4_dup({div['mode']})={_f(div['natural_dup_factor'], '.3f')}  "
        f"odd_own>opp={integ['odd_own_gt_opp_frac']*100:.2f}%  "
        f"occ_pol_rows={integ['top1_on_occ_rows']}  missing_pol={integ['missing_pol_rows']}  bad_wld={integ['bad_wld_rows']}",
        "",
        f"  {'fine_ply':<8} | {'frac%':>6} | {'mean_D':>6} | {'|W-L|':>6} | {'softD%':>6} | {'mate%':>5} | {'top1':>6} | {'only%':>5} | {'H':>5} | {'nz':>5}",
        "  " + "-" * 83,
    ]
    for lbl, _, _ in FINE_PLY_BANDS:
        b = profile["ply_bands"][lbl]
        if b["count"] == 0:
            lines.append(f"  {lbl:<8} |  0.00% |    n/a |    n/a |    n/a |   n/a |    n/a |   n/a |   n/a |   n/a")
            continue
        lines.append(
            f"  {lbl:<8} | {b['frac']*100:5.2f}% | {_f(b['mean_d']):>6} | {_f(b['mean_abs_v']):>6} | "
            f"{_f(b['soft_draw_frac'], '5.1f', 100)}% | {_f(b['near_mate_frac'], '4.1f', 100)}% | "
            f"{_f(b['mean_top1']):>6} | {_f(b['only_move_frac'], '4.1f', 100)}% | "
            f"{_f(b['mean_entropy'], '5.2f')} | {_f(b['mean_nz_cells'], '5.1f')}"
        )
    return "\n".join(lines)


def format_diff_table(diff: Mapping[str, Any]) -> str:
    """Format a readable side-by-side terminal diff between two profiles."""
    lines = [
        f"=== Dataset Profile Diff: {diff['base_name']} -> {diff['cand_name']} "
        f"(ALERTS={diff['alert_count']}, WARNS={diff['warn_count']}, N/A={diff.get('na_count', 0)}) ===",
        f"  {'metric':<36} | {'base':>10} | {'cand':>10} | {'delta':>10} | {'rel%':>7} | {'flag'}",
        "  " + "-" * 88,
    ]
    for section_label, rows in (
        ("-- Global & Geometry --", diff["global"]),
        ("-- Macro Ply Bands --", diff["macro_bands"]),
    ):
        lines.append(f"  {section_label}")
        for r in rows:
            bv = f"{r['base']:.4f}" if isinstance(r["base"], float) else (f"{r['base']:,}" if isinstance(r["base"], int) else "n/a")
            cv = f"{r['cand']:.4f}" if isinstance(r["cand"], float) else (f"{r['cand']:,}" if isinstance(r["cand"], int) else "n/a")
            dv = f"{r['delta']:+.4f}" if isinstance(r["delta"], float) else "n/a"
            rv = f"{r['rel_pct']:+.1f}%" if r["rel_pct"] is not None else "n/a"
            flag = f"[{r['level']}]" if r["level"] != "OK" else ""
            lines.append(f"  {r['metric']:<36} | {bv:>10} | {cv:>10} | {dv:>10} | {rv:>7} | {flag}")
    return "\n".join(lines)


def _svg_polyline_chart(
    title: str,
    x_labels: Sequence[str],
    series: Sequence[tuple[str, str, Sequence[float | None]]],
    y_min: float = 0.0,
    y_max: float = 1.0,
    width: int = 760,
    height: int = 240,
) -> str:
    """Render a crisp, zero-dependency inline SVG multi-series line chart."""
    pad_l, pad_r, pad_t, pad_b = 54, 24, 34, 48
    cw = width - pad_l - pad_r
    ch = height - pad_t - pad_b
    n = max(1, len(x_labels))

    def _x(i: int) -> float:
        return pad_l + (cw * i / max(n - 1, 1))

    def _y(val: float) -> float:
        span = max(y_max - y_min, 1e-9)
        clamped = min(max(val, y_min), y_max)
        return pad_t + ch * (1.0 - (clamped - y_min) / span)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="{html.escape(title)}">',
        f'<text x="{pad_l}" y="20" class="chart-title">{html.escape(title)}</text>',
    ]
    for k in range(5):
        yv = y_min + (y_max - y_min) * k / 4.0
        yy = _y(yv)
        parts.append(f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{width-pad_r}" y2="{yy:.1f}" class="grid"/>')
        parts.append(f'<text x="{pad_l-8}" y="{yy+4:.1f}" text-anchor="end" class="axis">{yv:.2f}</text>')
    for i, lbl in enumerate(x_labels):
        xx = _x(i)
        parts.append(f'<text x="{xx:.1f}" y="{height-24}" text-anchor="middle" class="axis">{html.escape(lbl)}</text>')
    for name, color, vals in series:
        pts: list[str] = []
        circles: list[str] = []
        for i, v in enumerate(vals):
            if v is None or not math.isfinite(float(v)):
                continue
            xx, yy = _x(i), _y(float(v))
            pts.append(f"{xx:.1f},{yy:.1f}")
            circles.append(
                f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="3.2" fill="{color}">'
                f'<title>{html.escape(name)} [{html.escape(x_labels[i])}]: {float(v):.4f}</title></circle>'
            )
        if pts:
            parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="2.2" points="{" ".join(pts)}"/>')
            parts.extend(circles)
    lx = pad_l
    for name, color, _ in series:
        parts.append(f'<rect x="{lx}" y="{height-14}" width="10" height="10" fill="{color}" rx="2"/>')
        parts.append(f'<text x="{lx+14}" y="{height-5}" class="legend">{html.escape(name)}</text>')
        lx += max(90, len(name) * 7 + 28)
    parts.append("</svg>")
    return "\n".join(parts)


def render_html_report(
    profiles: Sequence[Mapping[str, Any]],
    contract_result: Mapping[str, Any] | None = None,
    title: str = "Momoku Dataset X-Ray Report",
) -> str:
    """Render a standalone, offline-capable HTML report comparing 1..N profiles."""
    if not profiles:
        raise ValueError("At least one profile is required to render HTML report")
    is_ab_flags = {p.get("dataset_kind") == "ab_jsonl_gz" for p in profiles}
    if len(is_ab_flags) > 1:
        raise ValueError("Cannot mix ab_jsonl_gz and NPZ profiles in a single HTML report")
    is_ab = next(iter(is_ab_flags))
    palette = ("#2563eb", "#dc2626", "#16a34a", "#d97706", "#7c3aed", "#0891b2")

    def _fmt(v: Any, pct: bool = False) -> str:
        if v is None:
            return "—"
        if isinstance(v, int) and not isinstance(v, bool):
            return f"{v:,}"
        fv = float(v)
        return f"{fv*100:.2f}%" if pct else f"{fv:.4f}"

    contract_html = ""
    if contract_result is not None:
        badge_cls = "pass" if contract_result.get("pass") else "fail"
        badge_txt = "CONTRACT PASS" if contract_result.get("pass") else "CONTRACT FAIL"
        crows = []
        for r in contract_result.get("results", []):
            rcls = r["status"].lower()
            bounds = f"[{r['min'] if r['min'] is not None else '-inf'}, {r['max'] if r['max'] is not None else '+inf'}]"
            crows.append(
                f'<tr class="row-{rcls}">'
                f'<td><span class="badge {rcls}">{html.escape(r["status"])}</span></td>'
                f"<td><code>{html.escape(r['metric'])}</code></td>"
                f"<td>{_fmt(r['actual'])}</td>"
                f"<td><code>{html.escape(bounds)}</code></td>"
                f"<td>{html.escape(r.get('description', ''))}</td>"
                "</tr>"
            )
        contract_html = (
            "<section>"
            f'<h2>Distribution Contract Gate: <span class="badge {badge_cls}">{badge_txt}</span> '
            f'({html.escape(str(contract_result.get("contract_name")))})</h2>'
            "<table><thead><tr><th>Status</th><th>Metric</th><th>Actual</th><th>Allowed Range</th><th>Note</th></tr></thead>"
            f"<tbody>{''.join(crows)}</tbody></table></section>"
        )

    if is_ab:
        x_labels = [b[0] for b in MACRO_PLY_BANDS]

        def _ab_series(metric: str) -> list[tuple[str, str, list[float | None]]]:
            out = []
            for i, p in enumerate(profiles):
                vals = [p.get("ab_macro_bands", {}).get(lbl, {}).get(metric) for lbl in x_labels]
                out.append((str(p.get("name", f"ab{i}")), palette[i % len(palette)], vals))
            return out

        c1 = _svg_polyline_chart("AB Tactical Mate Density (|sc|>=20k) by Ply Band", x_labels, _ab_series("mate_frac"), 0.0, 1.0)
        c2 = _svg_polyline_chart("AB Draw-Game Position Share by Ply Band", x_labels, _ab_series("draw_game_frac"), 0.0, 1.0)
        c3 = _svg_polyline_chart("AB Mean Search Depth by Ply Band", x_labels, _ab_series("mean_depth"), 0.0, 40.0)
        c4 = _svg_polyline_chart("AB Ply-Band Share", x_labels, _ab_series("frac"), 0.0, 1.0)

        sum_rows = []
        for i, p in enumerate(profiles):
            ga = p.get("global_ab", {})
            og = p.get("opening_geometry", {})
            color = palette[i % len(palette)]
            sum_rows.append(
                "<tr>"
                f'<td><span class="dot" style="background:{color}"></span><strong>{html.escape(str(p.get("name")))}</strong></td>'
                f"<td>{_fmt(p.get('total_games'))}</td>"
                f"<td>{_fmt(p.get('total_rows'))}</td>"
                f"<td>{_fmt(p.get('dup_game_frac'), True)}</td>"
                f"<td>{_fmt(ga.get('draw_game_frac'), True)}</td>"
                f"<td>{_fmt(ga.get('mate_frac'), True)}</td>"
                f"<td>{_fmt(ga.get('mean_depth'))}</td>"
                f"<td>{_fmt(p.get('ply_ge55_frac'), True)}</td>"
                f"<td>{_fmt(p.get('ply_ge80_frac'), True)}</td>"
                f"<td>{_fmt(og.get('center_le3_frac'), True)}</td>"
                f"<td>{_fmt(og.get('edge_ge6_frac'), True)}</td>"
                "</tr>"
            )
        macro_rows = []
        for lbl in x_labels:
            for i, p in enumerate(profiles):
                b = p.get("ab_macro_bands", {}).get(lbl, {})
                color = palette[i % len(palette)]
                macro_rows.append(
                    "<tr>"
                    f"<td><strong>{html.escape(lbl)}</strong></td>"
                    f'<td><span class="dot" style="background:{color}"></span>{html.escape(str(p.get("name")))}</td>'
                    f"<td>{_fmt(b.get('frac'), True)}</td>"
                    f"<td>{_fmt(b.get('draw_game_frac'), True)}</td>"
                    f"<td>{_fmt(b.get('mate_frac'), True)}</td>"
                    f"<td>{_fmt(b.get('mean_depth'))}</td>"
                    "</tr>"
                )
        summary_table = (
            "<table><thead><tr><th>Dataset</th><th>Games</th><th>Plies</th><th>Dup Games</th><th>Draw Share</th>"
            "<th>Mate Density</th><th>Mean Depth</th><th>Ply ≥55</th><th>Ply ≥80</th><th>Open Center</th><th>Open Edge</th></tr></thead>"
            f"<tbody>{''.join(sum_rows)}</tbody></table>"
        )
        macro_table = (
            "<table><thead><tr><th>Band</th><th>Dataset</th><th>Share</th><th>Draw-Game Share</th>"
            "<th>Mate Density</th><th>Mean Depth</th></tr></thead>"
            f"<tbody>{''.join(macro_rows)}</tbody></table>"
        )
        charts_html = f'<div class="grid-charts"><div class="card">{c1}</div><div class="card">{c2}</div><div class="card">{c3}</div><div class="card">{c4}</div></div>'
    else:
        x_labels = [b[0] for b in FINE_PLY_BANDS]

        def _series(metric: str) -> list[tuple[str, str, list[float | None]]]:
            out = []
            for i, p in enumerate(profiles):
                color = palette[i % len(palette)]
                vals = [p.get("ply_bands", {}).get(lbl, {}).get(metric) for lbl in x_labels]
                out.append((str(p.get("name", f"ds{i}")), color, vals))
            return out

        chart_d = _svg_polyline_chart("Mean Draw Probability (mean_d) across 12 Ply Bands", x_labels, _series("mean_d"), 0.0, 1.0)
        chart_v = _svg_polyline_chart("Value Sharpness (mean |W-L|) across 12 Ply Bands", x_labels, _series("mean_abs_v"), 0.0, 1.0)
        chart_sd = _svg_polyline_chart("Dead-Draw Concentration (D>=0.6 & |W-L|<0.2)", x_labels, _series("soft_draw_frac"), 0.0, 1.0)
        chart_ent = _svg_polyline_chart("Policy Entropy (H) across 12 Ply Bands", x_labels, _series("mean_entropy"), 0.0, 3.5)

        summary_rows_html = []
        for i, p in enumerate(profiles):
            g = p.get("global", {})
            ps = p.get("ply_summary", {})
            geo = p.get("geometry", {})
            div = p.get("diversity", {})
            color = palette[i % len(palette)]
            summary_rows_html.append(
                "<tr>"
                f'<td><span class="dot" style="background:{color}"></span><strong>{html.escape(str(p.get("name")))}</strong></td>'
                f"<td>{_fmt(p.get('total_rows'))}</td>"
                f"<td>{_fmt(g.get('mean_d'), True)}</td>"
                f"<td>{_fmt(g.get('mean_abs_v'))}</td>"
                f"<td>{_fmt(g.get('soft_draw_frac'), True)}</td>"
                f"<td>{_fmt(g.get('near_mate_frac'), True)}</td>"
                f"<td>{_fmt(ps.get('ply_ge55_frac'), True)}</td>"
                f"<td>{_fmt(ps.get('ply_ge80_frac'), True)}</td>"
                f"<td>{_fmt(g.get('only_move_frac'), True)}</td>"
                f"<td>{_fmt(g.get('mean_entropy'))}</td>"
                f"<td>{_fmt(geo.get('ply_le15_edge_frac'), True)}</td>"
                f"<td>{_fmt(div.get('natural_dup_factor'))}</td>"
                "</tr>"
            )
        macro_table_rows = []
        for lbl, _, _ in MACRO_PLY_BANDS:
            for i, p in enumerate(profiles):
                b = p.get("macro_bands", {}).get(lbl, {})
                color = palette[i % len(palette)]
                macro_table_rows.append(
                    "<tr>"
                    f"<td><strong>{html.escape(lbl)}</strong></td>"
                    f'<td><span class="dot" style="background:{color}"></span>{html.escape(str(p.get("name")))}</td>'
                    f"<td>{_fmt(b.get('frac'), True)}</td>"
                    f"<td>{_fmt(b.get('mean_d'), True)}</td>"
                    f"<td>{_fmt(b.get('mean_abs_v'))}</td>"
                    f"<td>{_fmt(b.get('soft_draw_frac'), True)}</td>"
                    f"<td>{_fmt(b.get('near_mate_frac'), True)}</td>"
                    f"<td>{_fmt(b.get('mean_top1'))}</td>"
                    f"<td>{_fmt(b.get('only_move_frac'), True)}</td>"
                    f"<td>{_fmt(b.get('mean_entropy'))}</td>"
                    f"<td>{_fmt(b.get('mean_nz_cells'))}</td>"
                    "</tr>"
                )
        summary_table = (
            "<table><thead><tr><th>Dataset</th><th>Rows</th><th>Mean D</th><th>Mean |W-L|</th><th>Soft Draw</th>"
            "<th>Near Mate</th><th>Ply ≥55</th><th>Ply ≥80</th><th>Only-Move</th><th>Policy H</th><th>Edge (≤15)</th><th>D4 Dup</th></tr></thead>"
            f"<tbody>{''.join(summary_rows_html)}</tbody></table>"
        )
        macro_table = (
            "<table><thead><tr><th>Band</th><th>Dataset</th><th>Share</th><th>Mean D</th><th>Mean |W-L|</th><th>Soft Draw</th>"
            "<th>Near Mate</th><th>Top1</th><th>Only-Move</th><th>Policy H</th><th>NZ Cells</th></tr></thead>"
            f"<tbody>{''.join(macro_table_rows)}</tbody></table>"
        )
        charts_html = f'<div class="grid-charts"><div class="card">{chart_d}</div><div class="card">{chart_v}</div><div class="card">{chart_sd}</div><div class="card">{chart_ent}</div></div>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>
  :root {{ --bg:#0f172a; --card:#1e293b; --fg:#e2e8f0; --muted:#94a3b8; --border:#334155; }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background:var(--bg); color:var(--fg); margin:0; padding:24px; line-height:1.45; }}
  h1 {{ margin:0 0 8px 0; font-size:22px; }}
  h2 {{ margin:24px 0 10px 0; font-size:16px; color:#cbd5e1; }}
  .meta {{ color:var(--muted); font-size:13px; margin-bottom:18px; }}
  .grid-charts {{ display:grid; grid-template-columns: repeat(auto-fit, minmax(560px, 1fr)); gap:16px; margin:16px 0; }}
  .card {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:14px; }}
  svg.chart {{ width:100%; height:auto; display:block; }}
  .chart-title {{ fill:#f8fafc; font-size:13px; font-weight:600; }}
  .grid {{ stroke:#334155; stroke-dasharray:3 3; }}
  .axis {{ fill:#94a3b8; font-size:10px; }}
  .legend {{ fill:#e2e8f0; font-size:11px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border-radius:8px; overflow:hidden; font-size:12.5px; margin-bottom:18px; }}
  th, td {{ padding:7px 10px; border-bottom:1px solid var(--border); text-align:right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align:left; }}
  th {{ background:#0b1220; color:#94a3b8; font-weight:600; }}
  .dot {{ display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; vertical-align:middle; }}
  .badge {{ display:inline-block; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; }}
  .badge.pass {{ background:#14532d; color:#86efac; }}
  .badge.warn {{ background:#78350f; color:#fde68a; }}
  .badge.fail {{ background:#7f1d1d; color:#fca5a5; }}
  .row-fail td {{ background:rgba(127,29,29,0.22); }}
  .row-warn td {{ background:rgba(120,53,15,0.18); }}
  code {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size:12px; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<div class="meta">Generated {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")} · Schema v{PROFILE_SCHEMA_VERSION} · Offline standalone report (zero external CDN)</div>

{contract_html}

<section>
<h2>Global Summary Comparison</h2>
{summary_table}
</section>

{charts_html}

<section>
<h2>Macro Ply-Band Breakdown (0-15 / 16-35 / 36-54 / 55-79 / 80+)</h2>
{macro_table}
</section>
</body>
</html>
"""


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="dataset_profile.py",
        description="Dataset X-Ray profiler, diff, contract gate, and offline HTML report for Momoku NNUE.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prof = sub.add_parser("profile", help="Scan a dataset directory and emit profile.json (+ optional HTML).")
    p_prof.add_argument("--dir", required=True, help="Dataset directory (.npz or AB .jsonl.gz shards)")
    p_prof.add_argument("--name", default=None, help="Logical dataset label (defaults to directory basename)")
    p_prof.add_argument("--out", default=None, help="Output profile JSON path (default: <dir>/profile.json, or profile.partial.json when --max-shards is partial)")
    p_prof.add_argument("--html", default=None, help="Optional standalone HTML report output path")
    p_prof.add_argument("--contract", default=None, help="Optional YAML distribution contract to evaluate")
    p_prof.add_argument("--allow-partial", action="store_true", help="Allow contract checks against partial (--max-shards) profiles")
    p_prof.add_argument("--workers", type=int, default=4, help="Parallel shard reader threads (default: 4)")
    p_prof.add_argument("--d4-max-rows", type=int, default=500_000, help="Target sample rows for D4 uniqueness (default: 500000; 0 disables)")
    p_prof.add_argument("--exact-d4", action="store_true", help="Compute exact D4 uniqueness across 100% of rows")
    p_prof.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    p_prof.add_argument("--max-shards", type=int, default=0, help="Optional cap on shard count for quick smoke probes")

    p_diff = sub.add_parser("diff", help="Side-by-side comparison of two dataset profiles.")
    p_diff.add_argument("base", help="Baseline profile.json or dataset directory containing profile.json")
    p_diff.add_argument("cand", help="Candidate profile.json or dataset directory containing profile.json")
    p_diff.add_argument("--json", default=None, help="Optional output path for structured diff JSON")
    p_diff.add_argument("--html", default=None, help="Optional output path for side-by-side HTML report")

    p_chk = sub.add_parser("check", help="Validate a profile against a YAML distribution contract (fail-closed).")
    p_chk.add_argument("--profile", required=True, help="profile.json path or dataset directory containing profile.json")
    p_chk.add_argument("--contract", required=True, help="YAML distribution contract path")
    p_chk.add_argument("--allow-partial", action="store_true", help="Allow checking partial (--max-shards) profiles")
    p_chk.add_argument("--json", default=None, help="Optional output path for contract check result JSON")
    p_chk.add_argument("--html", default=None, help="Optional output path for HTML report with contract badge")

    p_rep = sub.add_parser("report", help="Render an offline HTML comparison report for 1 or more profiles.")
    p_rep.add_argument("profiles", nargs="+", help="One or more profile.json paths (or dataset dirs)")
    p_rep.add_argument("--out", required=True, help="Output HTML path")
    p_rep.add_argument("--title", default="Momoku Dataset X-Ray Comparison", help="HTML report title")
    p_rep.add_argument("--contract", default=None, help="Optional contract YAML checked against the last profile")
    p_rep.add_argument("--allow-partial", action="store_true", help="Allow contract check against partial profiles")

    args = parser.parse_args(argv)

    if args.cmd == "profile":
        prof = profile_npz_dataset(
            args.dir,
            name=args.name,
            workers=args.workers,
            d4_max_rows=args.d4_max_rows,
            exact_d4=args.exact_d4,
            seed=args.seed,
            max_shards=args.max_shards,
        )
        default_name = "profile.partial.json" if prof.get("is_partial") else "profile.json"
        out_path = Path(args.out) if args.out else (Path(args.dir) / default_name)
        _atomic_write_json(out_path, prof)
        print(format_profile_table(prof))
        print(f"\nWrote profile: {out_path} ({prof['elapsed_s']:.2f}s)")

        c_res = None
        if args.contract:
            contract = load_yaml_strict(Path(args.contract).read_text(encoding="utf-8"))
            c_res = check_profile_contract(prof, contract, allow_partial=args.allow_partial)
            _print_contract_result(c_res)
        if args.html:
            html_doc = render_html_report([prof], contract_result=c_res, title=f"Dataset X-Ray: {prof['name']}")
            _atomic_write_text(Path(args.html), html_doc)
            print(f"Wrote HTML report: {args.html}")
        if c_res is not None and not c_res["pass"]:
            return 1
        return 0

    if args.cmd == "diff":
        base = load_profile_or_dir(args.base)
        cand = load_profile_or_dir(args.cand)
        d = diff_profiles(base, cand)
        print(format_diff_table(d))
        if args.json:
            _atomic_write_json(Path(args.json), d)
            print(f"\nWrote diff JSON: {args.json}")
        if args.html:
            html_doc = render_html_report(
                [base, cand],
                title=f"Dataset X-Ray Diff: {base['name']} vs {cand['name']}",
            )
            _atomic_write_text(Path(args.html), html_doc)
            print(f"Wrote HTML report: {args.html}")
        return 0

    if args.cmd == "check":
        prof = load_profile_or_dir(args.profile)
        contract = load_yaml_strict(Path(args.contract).read_text(encoding="utf-8"))
        c_res = check_profile_contract(prof, contract, allow_partial=args.allow_partial)
        _print_contract_result(c_res)
        if args.json:
            _atomic_write_json(Path(args.json), c_res)
        if args.html:
            html_doc = render_html_report([prof], contract_result=c_res, title=f"Contract Check: {prof['name']}")
            _atomic_write_text(Path(args.html), html_doc)
        return 0 if c_res["pass"] else 1

    if args.cmd == "report":
        profs = [load_profile_or_dir(p) for p in args.profiles]
        c_res = None
        if args.contract:
            contract = load_yaml_strict(Path(args.contract).read_text(encoding="utf-8"))
            c_res = check_profile_contract(profs[-1], contract, allow_partial=args.allow_partial)
        html_doc = render_html_report(profs, contract_result=c_res, title=args.title)
        _atomic_write_text(Path(args.out), html_doc)
        print(f"Wrote HTML report ({len(profs)} dataset(s)): {args.out}")
        return 0

    return 2


def format_contract_result(c_res: Mapping[str, Any]) -> str:
    verdict = "PASS" if c_res["pass"] else "FAIL"
    lines = [
        f"=== Contract Check [{verdict}]: {c_res['contract_name']} on {c_res['profile_name']} "
        f"(errors={c_res['error_count']}, warns={c_res['warn_count']}, rules={c_res['total_rules']}) ==="
    ]
    for r in c_res["results"]:
        if r["status"] != "PASS":
            lo = "-inf" if r["min"] is None else f"{r['min']}"
            hi = "+inf" if r["max"] is None else f"{r['max']}"
            act = "None" if r["actual"] is None else f"{r['actual']:.5f}"
            lines.append(f"  [{r['status']}] {r['metric']} = {act} (allowed [{lo}, {hi}]) — {r['description']}")
    return "\n".join(lines)


def _print_contract_result(c_res: Mapping[str, Any]) -> None:
    print("\n" + format_contract_result(c_res))


if __name__ == "__main__":
    raise SystemExit(main())
