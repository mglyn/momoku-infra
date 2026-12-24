#!/usr/bin/env python3
"""Fail-closed raw/built pool validator with Freestyle rule checks and Momoku NNUE cross-check.

Validates MCTS (.npz), teacher (.npz), built dataset (.npz), or AB (.jsonl.gz) pools BEFORE
they enter dataset building or training:
  1. 100% Rule Invariants:
     - Legal Freestyle stone parity: own_stones - opp_stones in {0, -1} (blocks KataGomo PL[W]
       2-stone handicap bugs and illegal pass positions).
     - Zero own/opp stone overlap.
     - Zero terminal 5-in-a-row positions (for non-terminal training pools).
     - Valid finite normalized WLD and legal non-negative policy (top-1 never on occupied square).
     - Early-ply (1..6) near-mate fuse (|W - L| > 0.95) to catch corrupted opening books immediately.
  2. Optional Momoku Official-NNUE Cross-Check (--engine + --weight):
     - Samples legal-parity, non-terminal boards, reconstructs valid prefix-free alternating moves,
       and runs Momoku UCI `eval` + `policy` to verify:
         * 100% NNUE active (no silent classical fallback),
         * Strong value sign agreement (catches Black/White perspective inversion),
         * Value Spearman rank correlation (catches WDL/WLD channel swaps),
         * Policy top-1 in Momoku top-5 overlap (catches transpose / D4 coordinate bugs).
"""
from __future__ import annotations

import argparse
import datetime
import gzip
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datagen.dataset_profile import discover_shard_files  # noqa: E402

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
PACKED_BYTES = (HW + 7) // 8
WLD_BOUNDS_EPS = 1e-4
WLD_SUM_TOL = 2e-3
VALID_KINDS = ("mcts", "teacher", "dataset", "ab")
_PLY_BANDS = (
    ("0-15", 0, 15),
    ("16-35", 16, 35),
    ("36-54", 36, 54),
    ("55+", 55, HW),
)

_EVAL_RE = re.compile(r"^info eval cp (-?\d+) wdl (\d+) (\d+) (\d+) nnue (\d+)")
_UCI_ERR_RE = re.compile(r"(duplicate|illegal|invalid|unknown move|failed|error)", re.IGNORECASE)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def has_five_in_a_row_batch(plane_bits: np.ndarray) -> np.ndarray:
    """Return bool mask (N,) indicating whether any 5-in-a-row exists in unpacked (N, 225) uint8 planes."""
    n = int(plane_bits.shape[0])
    if n == 0:
        return np.zeros(0, dtype=bool)
    g = plane_bits.reshape(n, BOARD_SIZE, BOARD_SIZE).astype(bool, copy=False)
    # Horizontal: (N, 15, 11)
    h = g[:, :, 0:11] & g[:, :, 1:12] & g[:, :, 2:13] & g[:, :, 3:14] & g[:, :, 4:15]
    # Vertical: (N, 11, 15)
    v = g[:, 0:11, :] & g[:, 1:12, :] & g[:, 2:13, :] & g[:, 3:14, :] & g[:, 4:15, :]
    # Diag down-right: (N, 11, 11)
    d1 = (
        g[:, 0:11, 0:11]
        & g[:, 1:12, 1:12]
        & g[:, 2:13, 2:13]
        & g[:, 3:14, 3:14]
        & g[:, 4:15, 4:15]
    )
    # Diag down-left: (N, 11, 11)
    d2 = (
        g[:, 0:11, 4:15]
        & g[:, 1:12, 3:14]
        & g[:, 2:13, 2:13]
        & g[:, 3:14, 1:12]
        & g[:, 4:15, 0:11]
    )
    return h.any(axis=(1, 2)) | v.any(axis=(1, 2)) | d1.any(axis=(1, 2)) | d2.any(axis=(1, 2))


def _has_five_single(cells: set[int]) -> bool:
    if len(cells) < 5:
        return False
    for c in cells:
        y, x = divmod(c, BOARD_SIZE)
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            ok = True
            for k in range(1, 5):
                ny, nx = y + dy * k, x + dx * k
                if not (0 <= ny < BOARD_SIZE and 0 <= nx < BOARD_SIZE) or (ny * BOARD_SIZE + nx) not in cells:
                    ok = False
                    break
            if ok:
                return True
    return False


def _reconstruct_moves_from_planes(own_bits: np.ndarray, opp_bits: np.ndarray, rng: np.random.Generator) -> list[str] | None:
    """Reconstruct a valid alternating Black/White Freestyle move list from legal-parity (own, opp) planes."""
    own_cells = np.flatnonzero(own_bits).tolist()
    opp_cells = np.flatnonzero(opp_bits).tolist()
    diff = len(own_cells) - len(opp_cells)
    if diff == 0:
        b_cells, w_cells = own_cells, opp_cells
    elif diff == -1:
        w_cells, b_cells = own_cells, opp_cells
    else:
        return None
    if len(b_cells) == 0 and len(w_cells) == 0:
        return []
    if _has_five_single(set(b_cells)) or _has_five_single(set(w_cells)):
        return None
    # Interleave b0, w0, b1, w1, ... (final board has no 5-in-a-row, so any subset prefix also has no 5-in-a-row!)
    b_arr = list(b_cells)
    w_arr = list(w_cells)
    rng.shuffle(b_arr)
    rng.shuffle(w_arr)
    moves: list[str] = []
    for i in range(len(b_arr)):
        cy, cx = divmod(int(b_arr[i]), BOARD_SIZE)
        moves.append(f"{cx},{cy}")
        if i < len(w_arr):
            wy, wx = divmod(int(w_arr[i]), BOARD_SIZE)
            moves.append(f"{wx},{wy}")
    return moves


def _rankdata_average(arr: np.ndarray) -> np.ndarray:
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


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rx = _rankdata_average(x)
    ry = _rankdata_average(y)
    sx = float(np.std(rx))
    sy = float(np.std(ry))
    if sx == 0.0 or sy == 0.0:
        return 0.0
    return float(np.corrcoef(rx, ry)[0, 1])


def _run_momoku_crosscheck(
    engine_path: Path,
    weight_path: Path,
    samples: list[dict[str, Any]],
) -> dict[str, Any]:
    """Query Momoku UCI `eval` + `policy` on sampled legal positions and verify alignment."""
    engine_path = Path(engine_path)
    weight_path = Path(weight_path)
    if not engine_path.is_file():
        raise FileNotFoundError(f"Momoku engine binary not found: {engine_path}")
    if not weight_path.is_file():
        raise FileNotFoundError(f"Momoku NNUE weight not found: {weight_path}")
    if not samples:
        return {"samples": 0, "error": "No valid samples available for Momoku cross-check"}

    cmd_lines = [f"setoption name NNUEFile value {weight_path}", "isready"]
    for s in samples:
        mv_str = " ".join(s["moves"])
        cmd_lines.append(f"position startpos moves {mv_str}" if mv_str else "position startpos")
        cmd_lines.append("eval")
        cmd_lines.append("policy")
    cmd_lines.append("quit")

    proc = subprocess.run(
        [str(engine_path)],
        input="\n".join(cmd_lines) + "\n",
        capture_output=True,
        text=True,
        check=False,
        timeout=180,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Momoku cross-check failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}"
        )

    mom_v: list[float] = []
    mom_d: list[float] = []
    mom_top5: list[set[str]] = []
    mom_top1: list[str] = []
    eval_nnue_ok = 0
    pol_nnue_ok = 0

    for ln in proc.stdout.splitlines():
        ls = ln.strip()
        if ls.startswith("info string ") and _UCI_ERR_RE.search(ls):
            raise RuntimeError(f"Momoku UCI error during pool cross-check: {ls!r}")
        if ls.startswith("info eval "):
            m = _EVAL_RE.match(ls)
            if not m:
                raise ValueError(f"Malformed info eval line: {ls!r}")
            w_pm, d_pm, l_pm, nnue_flag = int(m.group(2)), int(m.group(3)), int(m.group(4)), int(m.group(5))
            if nnue_flag == 1:
                eval_nnue_ok += 1
            mom_v.append((w_pm - l_pm) / 1000.0)
            mom_d.append(d_pm / 1000.0)
        elif ls.startswith("info policy "):
            parts = ls.split()
            if len(parts) < 4 or parts[2] != "nnue":
                raise ValueError(f"Malformed info policy line: {ls!r}")
            if int(parts[3]) == 1:
                pol_nnue_ok += 1
            mvs = [tok.split(":", 1)[0] for tok in parts[4:] if ":" in tok]
            mom_top1.append(mvs[0] if mvs else "")
            mom_top5.append(set(mvs[:5]))

    n = len(samples)
    if len(mom_v) != n or len(mom_top5) != n:
        raise RuntimeError(f"Momoku output count mismatch: eval={len(mom_v)}, policy={len(mom_top5)}, expected={n}")

    pool_v = np.array([s["v"] for s in samples], dtype=np.float64)
    mv_arr = np.array(mom_v, dtype=np.float64)
    spear = _safe_spearman(pool_v, mv_arr)

    strong_mask = (np.abs(pool_v) >= 0.70) & (np.abs(mv_arr) >= 0.30)
    strong_n = int(strong_mask.sum())
    if strong_n > 0:
        sign_agree = float((np.sign(pool_v[strong_mask]) == np.sign(mv_arr[strong_mask])).mean())
    else:
        sign_agree = None

    pol_samples = [(s["top1_mv"], mom_top1[i], mom_top5[i]) for i, s in enumerate(samples) if s.get("top1_mv")]
    if pol_samples:
        pol_top1_agree = float(sum(1 for pm, m1, _ in pol_samples if pm == m1) / len(pol_samples))
        pol_top5_overlap = float(sum(1 for pm, _, m5 in pol_samples if pm in m5) / len(pol_samples))
    else:
        pol_top1_agree = None
        pol_top5_overlap = None

    pool_d_vals = [s["d"] for s in samples if s.get("d") is not None]
    return {
        "samples": n,
        "nnue_active_frac": round(min(eval_nnue_ok, pol_nnue_ok) / n, 6),
        "value_spearman": round(spear, 5) if math.isfinite(spear) else None,
        "strong_value_count": strong_n,
        "strong_value_sign_agree": round(sign_agree, 5) if sign_agree is not None else None,
        "policy_samples": len(pol_samples),
        "policy_top1_agree": round(pol_top1_agree, 5) if pol_top1_agree is not None else None,
        "policy_top1_in_momoku_top5": round(pol_top5_overlap, 5) if pol_top5_overlap is not None else None,
        "pool_mean_abs_v": round(float(np.abs(pool_v).mean()), 5),
        "momoku_mean_abs_v": round(float(np.abs(mv_arr).mean()), 5),
        "pool_mean_d": round(float(np.mean(pool_d_vals)), 5) if pool_d_vals else None,
        "momoku_mean_d": round(float(np.mean(mom_d)), 5),
    }


def _validate_npz_pool(
    root: Path,
    kind: str,
    *,
    max_shards: int,
    momoku_samples: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files = discover_shard_files(root, ".npz")
    if not files:
        raise FileNotFoundError(f"No .npz shards found under {root}")
    selected = files[:max_shards] if max_shards > 0 else files
    rng = np.random.default_rng(seed)

    total_rows = 0
    invalid_parity_rows = 0
    odd_rows = 0
    odd_own_gt_opp_rows = 0
    overlap_rows = 0
    terminal_five_rows = 0
    bad_wld_rows = 0
    bad_pol_rows = 0
    pass_only_pol_rows = 0
    top1_on_occ_rows = 0
    early_rows = 0
    early_near_mate_rows = 0
    early_invalid_parity_rows = 0
    parity_diff_hist: dict[int, int] = {}

    # Draw & sharpness telemetry split by legal-parity vs dropped-parity rows
    legal_val_rows = 0
    legal_wld_sum = np.zeros(3, dtype=np.float64)
    legal_abs_v_sum = 0.0
    legal_soft_draw_rows = 0
    legal_near_mate_rows = 0
    legal_ply_sum = 0
    legal_td0_rows = 0
    legal_td0_d_sum = 0.0
    legal_band_rows = {b[0]: 0 for b in _PLY_BANDS}
    legal_band_d_sum = {b[0]: 0.0 for b in _PLY_BANDS}
    legal_band_abs_v_sum = {b[0]: 0.0 for b in _PLY_BANDS}
    legal_band_soft_d = {b[0]: 0 for b in _PLY_BANDS}
    dropped_val_rows = 0
    dropped_d_sum = 0.0
    dropped_abs_v_sum = 0.0
    dropped_ply_sum = 0
    wld_sources_seen: set[str] = set()

    reservoir: list[dict[str, Any]] = []
    eligible_seen = 0

    for fp in selected:
        with np.load(fp) as z:
            keys = set(z.files)
            if "binaryInputNCHWPacked" not in keys:
                raise ValueError(f"Shard {fp} missing binaryInputNCHWPacked")
            bn = z["binaryInputNCHWPacked"]
            if bn.ndim != 3 or bn.shape[2] != PACKED_BYTES:
                raise ValueError(f"Unexpected binaryInputNCHWPacked shape {bn.shape} in {fp}")
            n = int(bn.shape[0])
            if n == 0:
                continue
            if bn.shape[1] >= 3:
                own_p, opp_p = bn[:, 1, :], bn[:, 2, :]
            elif bn.shape[1] == 2:
                own_p, opp_p = bn[:, 0, :], bn[:, 1, :]
            else:
                raise ValueError(f"Unexpected binaryInputNCHWPacked shape {bn.shape} in {fp}")

            if kind in ("mcts", "dataset"):
                if "globalTargetsNC" not in keys or "policyTargetsNCMove" not in keys:
                    raise ValueError(f"Shard {fp} missing globalTargetsNC or policyTargetsNCMove for kind={kind!r}")
                gt = z["globalTargetsNC"].astype(np.float32, copy=False)
                if gt.ndim != 2 or gt.shape[0] != n or gt.shape[1] < 3:
                    raise ValueError(f"Shard {fp} globalTargetsNC shape {gt.shape} incompatible with N={n}")
                has_td4 = gt.shape[1] >= 19
                if has_td4:
                    wld = gt[:, 16:19]
                    td0_wld = gt[:, 0:3]
                    wld_sources_seen.add("td4")
                else:
                    wld = gt[:, 0:3]
                    td0_wld = None
                    wld_sources_seen.add("td0")
                pt_raw = z["policyTargetsNCMove"]
                if pt_raw.ndim != 3 or pt_raw.shape[0] != n or pt_raw.shape[1] < 1 or pt_raw.shape[2] < HW:
                    raise ValueError(f"Shard {fp} policyTargetsNCMove shape {pt_raw.shape} incompatible with N={n}")
                pol = pt_raw[:, 0, :HW].astype(np.float32, copy=False)
                pass_w = (
                    pt_raw[:, 0, HW].astype(np.float32, copy=False)
                    if (kind == "mcts" and pt_raw.shape[2] > HW)
                    else None
                )
            else:
                wld_k = "teacher_wld" if "teacher_wld" in keys else "teacher_val"
                if wld_k not in keys or "teacher_pol" not in keys:
                    raise ValueError(f"Teacher shard {fp} missing {wld_k} or teacher_pol")
                wld = z[wld_k].astype(np.float32, copy=False)
                td0_wld = None
                wld_sources_seen.add("teacher")
                pt_raw = z["teacher_pol"]
                if wld.ndim != 2 or wld.shape != (n, 3):
                    raise ValueError(f"Teacher shard {fp} {wld_k} shape {wld.shape} != ({n}, 3)")
                if pt_raw.ndim != 2 or pt_raw.shape[0] != n or pt_raw.shape[1] < HW:
                    raise ValueError(f"Teacher shard {fp} teacher_pol shape {pt_raw.shape} incompatible with N={n}")
                pol = pt_raw[:, :HW].astype(np.float32, copy=False)
                pass_w = None

            own = np.unpackbits(own_p, axis=1, bitorder="big")[:, :HW]
            opp = np.unpackbits(opp_p, axis=1, bitorder="big")[:, :HW]
            ov = np.any((own & opp) != 0, axis=1)
            own_cnt = own.sum(axis=1, dtype=np.int32)
            opp_cnt = opp.sum(axis=1, dtype=np.int32)
            ply = own_cnt + opp_cnt
            diff = own_cnt - opp_cnt
            bad_par = (diff != 0) & (diff != -1)

            vals, cnts = np.unique(diff, return_counts=True)
            for dv, dc in zip(vals.tolist(), cnts.tolist()):
                parity_diff_hist[int(dv)] = parity_diff_hist.get(int(dv), 0) + int(dc)

            odd_m = (ply & 1) == 1
            odd_rows += int(odd_m.sum())
            odd_own_gt_opp_rows += int((odd_m & (own_cnt > opp_cnt)).sum())
            invalid_parity_rows += int(bad_par.sum())
            overlap_rows += int(ov.sum())

            five_m = has_five_in_a_row_batch(own) | has_five_in_a_row_batch(opp)
            terminal_five_rows += int(five_m.sum())

            wld_s = wld.sum(axis=1)
            wld_ok = (
                np.isfinite(wld).all(axis=1)
                & (wld.min(axis=1) >= -WLD_BOUNDS_EPS)
                & (wld.max(axis=1) <= 1.0 + WLD_BOUNDS_EPS)
                & (np.abs(wld_s - 1.0) <= WLD_SUM_TOL)
            )
            bad_wld_rows += int((~wld_ok).sum())

            pol_s = pol.sum(axis=1)
            pol_fin_nn = np.isfinite(pol).all(axis=1) & (pol.min(axis=1) >= 0.0)
            pol_ok = pol_fin_nn & (pol_s > 0.0)
            if pass_w is not None:
                # Raw KataGomo MCTS full-board draw rows place all visit mass on the pass slot (index HW=225).
                # build_dataset.py drops these rows via valid_policy_mask; built datasets still enforce 0 tolerance.
                pass_only_m = pol_fin_nn & (pol_s == 0.0) & np.isfinite(pass_w) & (pass_w > 0.0)
            else:
                pass_only_m = np.zeros(n, dtype=bool)
            pass_only_pol_rows += int(pass_only_m.sum())
            bad_pol_rows += int((~pol_ok & ~pass_only_m).sum())
            if np.any(pol_ok):
                occ = (own | opp).astype(bool)
                t1 = pol[pol_ok].argmax(axis=1)
                top1_on_occ_rows += int(occ[pol_ok][np.arange(int(pol_ok.sum())), t1].sum())

            v = wld[:, 0] - wld[:, 1]
            abs_v = np.abs(v)
            d_col = wld[:, 2]
            early_m = (ply >= 1) & (ply <= 6)
            early_rows += int(early_m.sum())
            early_invalid_parity_rows += int((early_m & bad_par).sum())
            early_near_mate_rows += int((early_m & wld_ok & (abs_v > 0.95)).sum())

            legal_val_m = (~bad_par) & (~ov) & wld_ok
            n_lv = int(legal_val_m.sum())
            if n_lv > 0:
                lv_wld = wld[legal_val_m].astype(np.float64, copy=False)
                lv_abs_v = abs_v[legal_val_m].astype(np.float64, copy=False)
                lv_d = d_col[legal_val_m].astype(np.float64, copy=False)
                lv_ply = ply[legal_val_m]
                lv_soft = (lv_d >= 0.60) & (lv_abs_v < 0.20)
                legal_val_rows += n_lv
                legal_wld_sum += lv_wld.sum(axis=0)
                legal_abs_v_sum += float(lv_abs_v.sum())
                legal_soft_draw_rows += int(lv_soft.sum())
                legal_near_mate_rows += int((lv_abs_v >= 0.985).sum())
                legal_ply_sum += int(lv_ply.sum())
                if td0_wld is not None:
                    td0_sub = td0_wld[legal_val_m]
                    td0_ok = (
                        np.isfinite(td0_sub).all(axis=1)
                        & (td0_sub.min(axis=1) >= -WLD_BOUNDS_EPS)
                        & (td0_sub.max(axis=1) <= 1.0 + WLD_BOUNDS_EPS)
                        & (np.abs(td0_sub.sum(axis=1) - 1.0) <= WLD_SUM_TOL)
                    )
                    n_td0 = int(td0_ok.sum())
                    if n_td0 > 0:
                        legal_td0_rows += n_td0
                        legal_td0_d_sum += float(td0_sub[td0_ok, 2].astype(np.float64, copy=False).sum())
                for b_name, lo, hi in _PLY_BANDS:
                    bm = (lv_ply >= lo) & (lv_ply <= hi)
                    bc = int(bm.sum())
                    if bc > 0:
                        legal_band_rows[b_name] += bc
                        legal_band_d_sum[b_name] += float(lv_d[bm].sum())
                        legal_band_abs_v_sum[b_name] += float(lv_abs_v[bm].sum())
                        legal_band_soft_d[b_name] += int(lv_soft[bm].sum())

            dropped_val_m = bad_par & (~ov) & wld_ok
            n_dv = int(dropped_val_m.sum())
            if n_dv > 0:
                dropped_val_rows += n_dv
                dropped_d_sum += float(d_col[dropped_val_m].astype(np.float64, copy=False).sum())
                dropped_abs_v_sum += float(abs_v[dropped_val_m].astype(np.float64, copy=False).sum())
                dropped_ply_sum += int(ply[dropped_val_m].sum())

            total_rows += n

            if momoku_samples > 0:
                cand_idx = np.flatnonzero((~bad_par) & (~ov) & (~five_m) & wld_ok & pol_ok & (ply >= 1))
                for ci in cand_idx:
                    eligible_seen += 1
                    if len(reservoir) < momoku_samples:
                        slot = len(reservoir)
                        reservoir.append({})
                    else:
                        j = int(rng.integers(0, eligible_seen))
                        if j >= momoku_samples:
                            continue
                        slot = j
                    moves = _reconstruct_moves_from_planes(own[ci], opp[ci], rng)
                    if moves is None:
                        continue
                    top_cell = int(pol[ci].argmax())
                    ty, tx = divmod(top_cell, BOARD_SIZE)
                    reservoir[slot] = {
                        "moves": moves,
                        "v": float(v[ci]),
                        "d": float(d_col[ci]),
                        "top1_mv": f"{tx},{ty}",
                    }

    samples = [s for s in reservoir if s]
    legal_ply_bands: dict[str, dict[str, Any]] = {}
    for b_name, _, _ in _PLY_BANDS:
        bc = legal_band_rows[b_name]
        if bc > 0:
            legal_ply_bands[b_name] = {
                "rows": bc,
                "frac": round(bc / max(legal_val_rows, 1), 5),
                "mean_d": round(legal_band_d_sum[b_name] / bc, 5),
                "mean_abs_v": round(legal_band_abs_v_sum[b_name] / bc, 5),
                "soft_draw_frac": round(legal_band_soft_d[b_name] / bc, 5),
            }
        else:
            legal_ply_bands[b_name] = {
                "rows": 0,
                "frac": 0.0,
                "mean_d": None,
                "mean_abs_v": None,
                "soft_draw_frac": None,
            }

    if len(wld_sources_seen) > 1:
        wld_source = "mixed"
    elif len(wld_sources_seen) == 1:
        wld_source = next(iter(wld_sources_seen))
    else:
        wld_source = "teacher" if kind == "teacher" else "td0"

    exact_legal_mean_d = float(legal_wld_sum[2] / legal_val_rows) if legal_val_rows > 0 else None
    exact_legal_soft_draw_frac = float(legal_soft_draw_rows / legal_val_rows) if legal_val_rows > 0 else None

    stats = {
        "kind": kind,
        "wld_source": wld_source,
        "shards_discovered": len(files),
        "shards_scanned": len(selected),
        "total_rows": total_rows,
        "legal_rows": legal_val_rows,
        "legal_frac": round(legal_val_rows / max(total_rows, 1), 6),
        "legal_mean_wld": (
            [round(float(x / legal_val_rows), 5) for x in legal_wld_sum] if legal_val_rows > 0 else None
        ),
        "legal_mean_d": round(exact_legal_mean_d, 5) if exact_legal_mean_d is not None else None,
        "legal_td0_mean_d": round(legal_td0_d_sum / legal_td0_rows, 5) if legal_td0_rows > 0 else None,
        "legal_mean_abs_v": round(legal_abs_v_sum / legal_val_rows, 5) if legal_val_rows > 0 else None,
        "legal_soft_draw_frac": round(exact_legal_soft_draw_frac, 5) if exact_legal_soft_draw_frac is not None else None,
        "legal_near_mate_frac": round(legal_near_mate_rows / legal_val_rows, 5) if legal_val_rows > 0 else None,
        "legal_mean_ply": round(legal_ply_sum / legal_val_rows, 2) if legal_val_rows > 0 else None,
        "legal_ply_bands": legal_ply_bands,
        "dropped_parity_val_rows": dropped_val_rows,
        "dropped_parity_mean_d": round(dropped_d_sum / dropped_val_rows, 5) if dropped_val_rows > 0 else None,
        "dropped_parity_mean_abs_v": round(dropped_abs_v_sum / dropped_val_rows, 5) if dropped_val_rows > 0 else None,
        "dropped_parity_mean_ply": round(dropped_ply_sum / dropped_val_rows, 2) if dropped_val_rows > 0 else None,
        "invalid_stone_parity_rows": invalid_parity_rows,
        "invalid_stone_parity_frac": round(invalid_parity_rows / max(total_rows, 1), 6),
        "odd_stone_rows": odd_rows,
        "odd_own_gt_opp_rows": odd_own_gt_opp_rows,
        "odd_own_gt_opp_frac": round(odd_own_gt_opp_rows / max(odd_rows, 1), 6) if odd_rows else 0.0,
        "parity_diff_hist": {str(k): v for k, v in sorted(parity_diff_hist.items())},
        "overlap_rows": overlap_rows,
        "terminal_five_rows": terminal_five_rows,
        "bad_wld_rows": bad_wld_rows,
        "bad_pol_rows": bad_pol_rows,
        "pass_only_pol_rows": pass_only_pol_rows,
        "top1_on_occ_rows": top1_on_occ_rows,
        "early_ply_1_6_rows": early_rows,
        "early_ply_1_6_invalid_parity_frac": round(early_invalid_parity_rows / max(early_rows, 1), 6) if early_rows else 0.0,
        "early_ply_1_6_near_mate_frac": round(early_near_mate_rows / max(early_rows, 1), 6) if early_rows else 0.0,
        "_exact_draw_metrics": {
            "legal_mean_d": exact_legal_mean_d,
            "legal_soft_draw_frac": exact_legal_soft_draw_frac,
        },
    }
    return stats, samples


def _validate_ab_pool(
    root: Path,
    *,
    max_shards: int,
    min_ab_record_version: int,
    momoku_samples: int,
    seed: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    files = discover_shard_files(root, ".jsonl.gz")
    if not files:
        raise FileNotFoundError(f"No .jsonl.gz shards found under {root}")
    selected = files[:max_shards] if max_shards > 0 else files
    rng = np.random.default_rng(seed)

    total_games = 0
    valid_games = 0
    total_rows = 0
    bad_schema_games = 0
    bad_version_games = 0
    overlap_games = 0
    terminal_five_rows = 0
    early_rows = 0
    early_near_mate_rows = 0
    draw_games = 0
    row_draw_game_rows = 0
    ply_sum = 0
    end_reason_hist: dict[str, int] = {"five": 0, "draw_score": 0, "draw_cap": 0, "full": 0, "other": 0}
    ab_band_rows = {b[0]: 0 for b in _PLY_BANDS}
    ab_band_draw_rows = {b[0]: 0 for b in _PLY_BANDS}
    reservoir: list[dict[str, Any]] = []
    eligible_seen = 0

    for fp in selected:
        with gzip.open(fp, "rt", encoding="utf-8") as fh:
            for ln in fh:
                ls = ln.strip()
                if not ls:
                    continue
                g = json.loads(ls)
                total_games += 1
                mvs = g.get("mv")
                scs = g.get("sc")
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
                    bad_schema_games += 1
                    continue
                raw_v = g.get("v")
                if min_ab_record_version >= 2:
                    if type(raw_v) is not int or raw_v < min_ab_record_version:
                        bad_version_games += 1
                        continue
                    bds = g.get("bd")
                    if not isinstance(bds, list) or len(bds) != len(scs):
                        bad_schema_games += 1
                        continue

                # Parse exact board coordinates, reject out-of-range / malformed / duplicate cells
                cells: list[int] = []
                seen_cells: set[int] = set()
                coord_ok = True
                dup_found = False
                for sq in mvs:
                    if not isinstance(sq, str):
                        coord_ok = False
                        break
                    parts = sq.split(",")
                    if len(parts) != 2:
                        coord_ok = False
                        break
                    try:
                        x, y = int(parts[0]), int(parts[1])
                    except ValueError:
                        coord_ok = False
                        break
                    if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE):
                        coord_ok = False
                        break
                    c = y * BOARD_SIZE + x
                    if c in seen_cells:
                        dup_found = True
                        break
                    seen_cells.add(c)
                    cells.append(c)
                if not coord_ok:
                    bad_schema_games += 1
                    continue
                if dup_found:
                    overlap_games += 1
                    continue

                # Replay stones step by step: allow a legal 5-in-a-row ONLY on the final move of the game;
                # any earlier 5-in-a-row means subsequent training plies are post-terminal illegal boards.
                b_set: set[int] = set()
                w_set: set[int] = set()
                already_terminal = False
                for p_idx in range(op):
                    target_set = b_set if (p_idx & 1) == 0 else w_set
                    target_set.add(cells[p_idx])
                    if _has_five_single(target_set):
                        already_terminal = True

                valid_games += 1
                is_draw_game = (w == "D")
                if is_draw_game:
                    draw_games += 1
                end_str = str(g.get("end") or "")
                if end_str in end_reason_hist:
                    end_reason_hist[end_str] += 1
                else:
                    end_reason_hist["other"] += 1

                total_rows += len(scs)
                if is_draw_game:
                    row_draw_game_rows += len(scs)
                bds = g.get("bd") or [""] * len(scs)
                pts = g.get("pt") or [0] * len(scs)
                dps = g.get("dp") or [0] * len(scs)
                for step, sc in enumerate(scs):
                    ply = op + step
                    ply_sum += ply
                    for b_name, lo, hi in _PLY_BANDS:
                        if lo <= ply <= hi:
                            ab_band_rows[b_name] += 1
                            if is_draw_game:
                                ab_band_draw_rows[b_name] += 1
                            break
                    if step > 0:
                        prev = ply - 1
                        prev_set = b_set if (prev & 1) == 0 else w_set
                        prev_set.add(cells[prev])
                        if _has_five_single(prev_set):
                            already_terminal = True
                    if already_terminal:
                        terminal_five_rows += 1
                    if 1 <= ply <= 6:
                        early_rows += 1
                        if abs(int(sc)) >= 20000:
                            early_near_mate_rows += 1
                    if (
                        momoku_samples > 0
                        and not already_terminal
                        and ply >= 1
                        and str(bds[step]) == ""
                        and int(pts[step]) == 0
                        and int(dps[step]) > 0
                    ):
                        eligible_seen += 1
                        if len(reservoir) < momoku_samples:
                            slot = len(reservoir)
                            reservoir.append({})
                        else:
                            j = int(rng.integers(0, eligible_seen))
                            if j >= momoku_samples:
                                continue
                            slot = j
                        sc_i = int(sc)
                        v_ab = 1.0 if sc_i >= 20000 else (-1.0 if sc_i <= -20000 else math.tanh(sc_i / 400.0))
                        reservoir[slot] = {
                            "moves": list(mvs[:ply]),
                            "v": float(v_ab),
                            "top1_mv": str(mvs[ply]),
                        }

    samples = [s for s in reservoir if s]
    ab_ply_bands: dict[str, dict[str, Any]] = {}
    for b_name, _, _ in _PLY_BANDS:
        bc = ab_band_rows[b_name]
        ab_ply_bands[b_name] = {
            "rows": bc,
            "frac": round(bc / max(total_rows, 1), 5) if total_rows > 0 else 0.0,
            "row_draw_game_frac": round(ab_band_draw_rows[b_name] / bc, 5) if bc > 0 else None,
        }
    exact_row_draw_game_frac = float(row_draw_game_rows / total_rows) if total_rows > 0 else None
    stats = {
        "kind": "ab",
        "shards_discovered": len(files),
        "shards_scanned": len(selected),
        "total_games": total_games,
        "valid_games": valid_games,
        "total_rows": total_rows,
        "end_reason_hist": end_reason_hist,
        "game_draw_frac": round(draw_games / valid_games, 5) if valid_games > 0 else None,
        "row_draw_game_frac": round(exact_row_draw_game_frac, 5) if exact_row_draw_game_frac is not None else None,
        "legal_mean_ply": round(ply_sum / total_rows, 2) if total_rows > 0 else None,
        "legal_ply_bands": ab_ply_bands,
        "bad_schema_games": bad_schema_games,
        "bad_version_games": bad_version_games,
        "overlap_rows": overlap_games,
        "invalid_stone_parity_rows": 0,
        "invalid_stone_parity_frac": 0.0,
        "terminal_five_rows": terminal_five_rows,
        "bad_wld_rows": 0,
        "bad_pol_rows": 0,
        "top1_on_occ_rows": 0,
        "early_ply_1_6_rows": early_rows,
        "early_ply_1_6_near_mate_frac": round(early_near_mate_rows / max(early_rows, 1), 6) if early_rows else 0.0,
        "_exact_draw_metrics": {
            "row_draw_game_frac": exact_row_draw_game_frac,
        },
    }
    return stats, samples


def validate_pool(
    pool_dir: str | Path,
    *,
    kind: str,
    max_shards: int = 0,
    max_invalid_parity_frac: float = 0.0,
    max_early_near_mate_frac: float = 0.25,
    max_legal_mean_d: float | None = None,
    max_legal_soft_draw_frac: float | None = None,
    allow_terminal_five: bool = False,
    min_ab_record_version: int = 2,
    engine_path: str | Path | None = None,
    weight_path: str | Path | None = None,
    momoku_samples: int = 300,
    min_sign_agree: float = 0.85,
    min_value_spearman: float = 0.45,
    min_pol_top5_overlap: float = 0.60,
    seed: int = 42,
) -> dict[str, Any]:
    if kind not in VALID_KINDS:
        raise ValueError(f"Unsupported pool kind {kind!r}; expected one of {VALID_KINDS}")
    for opt_name, opt_val in (
        ("max_legal_mean_d", max_legal_mean_d),
        ("max_legal_soft_draw_frac", max_legal_soft_draw_frac),
    ):
        if opt_val is not None:
            if isinstance(opt_val, bool) or not isinstance(opt_val, (int, float)) or not math.isfinite(float(opt_val)):
                raise ValueError(f"{opt_name} must be a finite number in [0, 1], got {opt_val!r}")
            if not (0.0 <= float(opt_val) <= 1.0):
                raise ValueError(f"{opt_name} must be in [0, 1], got {opt_val!r}")
    t0 = time.time()
    root = Path(pool_dir).resolve()
    use_momoku = bool(engine_path and weight_path)
    n_samples = int(momoku_samples) if use_momoku else 0

    if kind == "ab":
        stats, samples = _validate_ab_pool(
            root,
            max_shards=max_shards,
            min_ab_record_version=min_ab_record_version,
            momoku_samples=n_samples,
            seed=seed,
        )
    else:
        stats, samples = _validate_npz_pool(
            root,
            kind,
            max_shards=max_shards,
            momoku_samples=n_samples,
            seed=seed,
        )

    violations: list[str] = []
    if stats["total_rows"] <= 0:
        violations.append("Pool contains 0 valid rows")
    if stats["overlap_rows"] > 0:
        violations.append(f"Found {stats['overlap_rows']} overlapping own/opp stone rows")
    if not allow_terminal_five and stats["terminal_five_rows"] > 0:
        violations.append(f"Found {stats['terminal_five_rows']} terminal 5-in-a-row boards")
    if stats["bad_wld_rows"] > 0:
        violations.append(f"Found {stats['bad_wld_rows']} invalid WLD rows")
    if stats["bad_pol_rows"] > 0:
        violations.append(f"Found {stats['bad_pol_rows']} invalid policy rows")
    pass_only_rows = int(stats.get("pass_only_pol_rows", 0))
    if pass_only_rows > 0 and (pass_only_rows / max(stats["total_rows"], 1)) > 0.01:
        violations.append(
            f"Raw MCTS pass-only policy rate {pass_only_rows / max(stats['total_rows'], 1):.2%} exceeds 1.00% "
            f"({pass_only_rows:,d}/{stats['total_rows']:,d})"
        )
    if stats["top1_on_occ_rows"] > 0:
        violations.append(f"Found {stats['top1_on_occ_rows']} rows with policy top-1 on occupied square")
    if stats.get("bad_schema_games", 0) > 0:
        violations.append(f"Found {stats['bad_schema_games']} malformed AB games")
    if stats.get("bad_version_games", 0) > 0:
        violations.append(f"Found {stats['bad_version_games']} AB games below version {min_ab_record_version}")

    inv_par_frac = float(stats["invalid_stone_parity_frac"])
    if max_invalid_parity_frac <= 0.0:
        if stats["invalid_stone_parity_rows"] > 0:
            violations.append(
                f"Illegal Freestyle stone parity: {stats['invalid_stone_parity_rows']:,d}/{stats['total_rows']:,d} "
                f"({inv_par_frac:.2%}) rows have own - opp not in {{0, -1}} "
                f"(ply 1-6 invalid={stats.get('early_ply_1_6_invalid_parity_frac', 0.0):.2%})"
            )
    elif inv_par_frac > max_invalid_parity_frac:
        violations.append(
            f"Illegal Freestyle stone parity {inv_par_frac:.2%} exceeds limit {max_invalid_parity_frac:.2%}"
        )

    early_nm = float(stats["early_ply_1_6_near_mate_frac"])
    if stats["early_ply_1_6_rows"] >= 50 and early_nm > max_early_near_mate_frac:
        violations.append(
            f"Opening ply 1-6 near-mate rate {early_nm:.2%} exceeds cap {max_early_near_mate_frac:.2%} "
            f"(n={stats['early_ply_1_6_rows']}; likely unbalanced/handicap opening corruption)"
        )

    exact_draw = stats.pop("_exact_draw_metrics", {})

    if max_legal_mean_d is not None:
        if kind == "ab":
            ab_rd = exact_draw.get("row_draw_game_frac")
            if ab_rd is None:
                violations.append(
                    f"AB row_draw_game_frac unavailable (0 valid rows) while max_legal_mean_d={float(max_legal_mean_d):.2%} is enforced"
                )
            elif float(ab_rd) > float(max_legal_mean_d):
                violations.append(
                    f"AB row_draw_game_frac {float(ab_rd):.6f} exceeds max_legal_mean_d {float(max_legal_mean_d):.6f}"
                )
        else:
            if stats.get("wld_source") == "mixed":
                violations.append(
                    "Mixed TD0-only and TD4 shards cannot be evaluated under max_legal_mean_d (wld_source='mixed')"
                )
            leg_d = exact_draw.get("legal_mean_d")
            if leg_d is None:
                violations.append(
                    f"Legal-parity mean draw rate unavailable (0 legal valid rows) while max_legal_mean_d={float(max_legal_mean_d):.2%} is enforced"
                )
            elif float(leg_d) > float(max_legal_mean_d):
                violations.append(
                    f"Legal-parity mean draw rate ({stats.get('wld_source', 'wld')}) {float(leg_d):.6f} "
                    f"exceeds max_legal_mean_d {float(max_legal_mean_d):.6f}"
                )

    if max_legal_soft_draw_frac is not None and kind != "ab":
        if stats.get("wld_source") == "mixed":
            violations.append(
                "Mixed TD0-only and TD4 shards cannot be evaluated under max_legal_soft_draw_frac (wld_source='mixed')"
            )
        leg_sd = exact_draw.get("legal_soft_draw_frac")
        if leg_sd is None:
            violations.append(
                f"Legal-parity soft_draw_frac unavailable (0 legal valid rows) while max_legal_soft_draw_frac={float(max_legal_soft_draw_frac):.2%} is enforced"
            )
        elif float(leg_sd) > float(max_legal_soft_draw_frac):
            violations.append(
                f"Legal-parity soft_draw_frac {float(leg_sd):.6f} exceeds max_legal_soft_draw_frac "
                f"{float(max_legal_soft_draw_frac):.6f}"
            )

    momoku_res: dict[str, Any] | None = None
    if use_momoku:
        assert engine_path is not None and weight_path is not None
        momoku_res = _run_momoku_crosscheck(Path(engine_path), Path(weight_path), samples)
        if momoku_res.get("error"):
            violations.append(str(momoku_res["error"]))
        else:
            if float(momoku_res["nnue_active_frac"]) < 1.0:
                violations.append(f"Momoku NNUE fallback detected: active={momoku_res['nnue_active_frac']}")
            sa = momoku_res.get("strong_value_sign_agree")
            if sa is not None and momoku_res["strong_value_count"] >= 10 and sa < min_sign_agree:
                violations.append(
                    f"Momoku cross-check strong value sign agreement {sa:.3f} < {min_sign_agree:.3f} "
                    f"(n={momoku_res['strong_value_count']}; suspected Black/White perspective inversion)"
                )
            sp = momoku_res.get("value_spearman")
            if sp is not None and momoku_res["samples"] >= 20 and sp < min_value_spearman:
                violations.append(
                    f"Momoku cross-check value Spearman {sp:.3f} < {min_value_spearman:.3f} "
                    f"(suspected WDL/WLD channel swap or corrupted labels)"
                )
            p5 = momoku_res.get("policy_top1_in_momoku_top5")
            if p5 is not None and momoku_res["policy_samples"] >= 20 and p5 < min_pol_top5_overlap:
                violations.append(
                    f"Momoku cross-check policy top1-in-top5 {p5:.3f} < {min_pol_top5_overlap:.3f} "
                    f"(suspected row/col transpose or D4 coordinate mismatch)"
                )

    return {
        "schema_version": 1,
        "validated_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pool_dir": str(root),
        "pass": len(violations) == 0,
        "violations": violations,
        "stats": stats,
        "momoku_crosscheck": momoku_res,
        "elapsed_s": round(time.time() - t0, 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed MCTS/AB/Teacher/Dataset pool validator + Momoku cross-check")
    ap.add_argument("--pool-dir", required=True, help="Directory containing pool shards")
    ap.add_argument("--kind", required=True, choices=VALID_KINDS, help="Pool type: mcts | teacher | dataset | ab")
    ap.add_argument("--max-shards", type=int, default=0, help="Limit shards scanned (0 = all shards)")
    ap.add_argument(
        "--max-invalid-parity-frac",
        type=float,
        default=0.0,
        help="Maximum tolerated illegal stone parity fraction (default 0.0 = strict zero tolerance)",
    )
    ap.add_argument(
        "--max-early-near-mate",
        type=float,
        default=0.25,
        help="Maximum tolerated ply 1-6 near-mate (|W-L|>0.95) fraction (default 0.25)",
    )
    ap.add_argument(
        "--max-legal-mean-d",
        type=float,
        default=None,
        help="Optional fail-closed cap on legal-parity mean_d (NPZ) or row_draw_game_frac (AB)",
    )
    ap.add_argument(
        "--max-legal-soft-draw-frac",
        type=float,
        default=None,
        help="Optional fail-closed cap on legal-parity soft_draw_frac (D>=0.60 & |W-L|<0.20, NPZ only)",
    )
    ap.add_argument("--allow-terminal-five", action="store_true", default=False)
    ap.add_argument("--min-ab-record-version", type=int, default=2)
    ap.add_argument("--engine", default=None, help="Optional Momoku binary for official-NNUE cross-check")
    ap.add_argument("--weight", default=None, help="Optional official Mix9sVQ .bin.lz4 weight for cross-check")
    ap.add_argument("--momoku-samples", type=int, default=300)
    ap.add_argument("--min-sign-agree", type=float, default=0.85)
    ap.add_argument("--min-value-spearman", type=float, default=0.45)
    ap.add_argument("--min-pol-top5-overlap", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default=None, help="Optional path to write JSON validation report")
    args = ap.parse_args(argv)

    res = validate_pool(
        args.pool_dir,
        kind=args.kind,
        max_shards=args.max_shards,
        max_invalid_parity_frac=args.max_invalid_parity_frac,
        max_early_near_mate_frac=args.max_early_near_mate,
        max_legal_mean_d=args.max_legal_mean_d,
        max_legal_soft_draw_frac=args.max_legal_soft_draw_frac,
        allow_terminal_five=args.allow_terminal_five,
        min_ab_record_version=args.min_ab_record_version,
        engine_path=args.engine,
        weight_path=args.weight,
        momoku_samples=args.momoku_samples,
        min_sign_agree=args.min_sign_agree,
        min_value_spearman=args.min_value_spearman,
        min_pol_top5_overlap=args.min_pol_top5_overlap,
        seed=args.seed,
    )
    if args.output:
        _atomic_write_json(Path(args.output), res)
    print(json.dumps(res, indent=2))
    return 0 if res["pass"] else 2


if __name__ == "__main__":
    sys.exit(main())
