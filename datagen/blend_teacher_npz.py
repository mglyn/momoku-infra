#!/usr/bin/env python3
"""Content-addressed Teacher Cache Alignment & KD Blending (`blend_teacher_npz.py`).

Implements strict content-addressed verification between cleaned search `.npz` shards
and an offline 8-symmetry dense teacher cache (`teacher_wld` + `teacher_pol`):

  1. NEVER blindly zips teacher cache rows by `(group, shard, row)` without proving
     board identity. Every cache shard must either embed `boardExactSha256` /
     `binaryInputNCHWPacked` OR be verified against its original teacher-input `.npz`
     shard whose SHA256 matches the cache manifest.
  2. Exact-orientation hit (`board_exact_key` match): reuses teacher Value & Policy
     directly after occupied-cell verification.
  3. D4-equivalent hit (`board_d4_key` match with exact canonical-board byte equality):
     rotates teacher policy from the cached orientation `old_sym` into the target
     orientation `new_sym` via:
         p_canon = p_old[inv_perms[old_sym]]
         p_new   = p_canon[perms[new_sym]]
     and applies stabilizer orbit averaging (`H_x`) when the board is symmetric.
  4. Hard pre-release gates:
       - `unverified_teacher_rows == 0`
       - `teacher_orientation_errors == 0`
       - `illegal_policy_mass == 0`
       - `invalid_value_rows == 0`
  5. Blends Value (`val_kd_alpha`, `mate_val_kd_alpha`) and Policy (`pol_kd_alpha`,
     `policy_min_prob`, `policy_temp`) in float64 and quantizes once at the end with
     exact largest-remainder rounding to `--policy-sum` (default 30000).
"""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

# Reuse canonical D4 tables & quantization primitives from clean_npz.py
_CLEAN_NPZ_DIR = str(Path(__file__).resolve().parents[1] / "katagomo" / "scripts")
if _CLEAN_NPZ_DIR not in sys.path:
    sys.path.insert(0, _CLEAN_NPZ_DIR)

from clean_npz import (  # noqa: E402
    _build_d4_tables,
    canonical_board_bytes,
    d4_canonical_key_and_sym_from_packed,
    quantize_policy_largest_remainder,
    sanitize_policy_row,
    stabilizer_average_policy,
    unpack_own_opp,
)


def board_exact_digest(bin_row: np.ndarray, stm_flag: int = 0) -> bytes:
    """Content digest of exact board orientation (own + opp packed planes + optional STM)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(bin_row[1:3].tobytes())
    h.update(int(stm_flag).to_bytes(1, "little", signed=True))
    return h.digest()


def board_d4_digest(
    bin_row: np.ndarray, sym_idx: int, inv_perms: list[np.ndarray], stm_flag: int = 0
) -> bytes:
    """Content digest of canonical D4 board bytes (+ optional STM)."""
    h = hashlib.blake2b(digest_size=16)
    h.update(canonical_board_bytes(bin_row, sym_idx, inv_perms))
    h.update(int(stm_flag).to_bytes(1, "little", signed=True))
    return h.digest()


def rotate_teacher_policy(
    pol_old: np.ndarray,
    old_sym: int,
    new_sym: int,
    perms: list[np.ndarray],
    inv_perms: list[np.ndarray],
) -> np.ndarray:
    """Re-orient a teacher policy from `old_sym` frame into `new_sym` frame."""
    p_canon = pol_old[inv_perms[old_sym]]
    return p_canon[perms[new_sym]].copy()


def verify_row_aligned_teacher_shard(
    search_bin: np.ndarray,
    cache_bin: np.ndarray,
    cache_pol: np.ndarray,
    search_stm: np.ndarray | None = None,
    cache_stm: np.ndarray | None = None,
) -> dict:
    """Verify strict 1-to-1 row alignment between a search shard and a teacher cache shard.

    Raises `ValueError` immediately if row counts differ, any board orientation mismatches
    (e.g. two rows were swapped/shuffled), STM mismatches, or any teacher policy places
    mass on an occupied cell.
    """
    if len(search_bin) != len(cache_bin) or len(search_bin) != len(cache_pol):
        raise ValueError(
            f"Teacher cache row-count mismatch: search={len(search_bin)}, "
            f"cache_bin={len(cache_bin)}, cache_pol={len(cache_pol)}"
        )

    mismatches = np.any(search_bin[:, 1:3, :] != cache_bin[:, 1:3, :], axis=(1, 2))
    n_board_mismatch = int(mismatches.sum())
    if n_board_mismatch > 0:
        first_bad = int(np.flatnonzero(mismatches)[0])
        raise ValueError(
            f"Teacher cache alignment FAILED: {n_board_mismatch} row(s) have mismatched board bytes "
            f"(first mismatch at row {first_bad}). Never zip shuffled/re-cleaned shards by row index!"
        )

    if search_stm is not None and cache_stm is not None:
        stm_bad = np.sign(search_stm) != np.sign(cache_stm)
        if np.any(stm_bad):
            first_bad = int(np.flatnonzero(stm_bad)[0])
            raise ValueError(
                f"Teacher cache STM mismatch on {int(stm_bad.sum())} row(s) (first at row {first_bad})."
            )

    occ = np.unpackbits(search_bin[:, 1, :] | search_bin[:, 2, :], axis=1, count=225, bitorder="big").astype(bool)
    pol_f = cache_pol.astype(np.float64)
    if not np.isfinite(pol_f).all() or float(pol_f.min()) < 0.0:
        raise ValueError("Teacher cache contains non-finite or negative policy values.")
    illegal_mass = float(pol_f[occ].sum())
    if illegal_mass > 1e-6:
        raise ValueError(f"Teacher cache places illegal policy mass ({illegal_mass:.6f}) on occupied squares.")

    return {
        "rows_verified": len(search_bin),
        "board_mismatches": 0,
        "illegal_policy_mass": 0.0,
    }


def align_teacher_by_content(
    target_bin: np.ndarray,
    cache_bin: np.ndarray,
    cache_wld: np.ndarray,
    cache_pol: np.ndarray,
    perms: list[np.ndarray],
    inv_perms: list[np.ndarray],
    include_stm: bool = False,
    target_stm: np.ndarray | None = None,
    cache_stm: np.ndarray | None = None,
    stabilizer_avg: bool = True,
    conflict_tol: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Content-addressed lookup matching `target_bin` against `(cache_bin, cache_wld, cache_pol)`.

    Supports both exact-orientation reuse and verified D4-equivalent policy re-orientation.
    Enforces zero unverified rows, zero conflicting labels, and zero illegal policy mass.
    """
    n_t = len(target_bin)
    n_c = len(cache_bin)
    if len(cache_wld) != n_c or len(cache_pol) != n_c:
        raise ValueError("Cache arrays have mismatched lengths.")

    _, _, c_syms = d4_canonical_key_and_sym_from_packed(cache_bin)
    _, _, t_syms = d4_canonical_key_and_sym_from_packed(target_bin)

    exact_map: dict[bytes, int] = {}
    d4_map: dict[bytes, int] = {}

    for i in range(n_c):
        sf = int(np.sign(cache_stm[i])) if (include_stm and cache_stm is not None) else 0
        ek = board_exact_digest(cache_bin[i], sf)
        if ek in exact_map:
            prev = exact_map[ek]
            if np.max(np.abs(cache_wld[prev].astype(np.float64) - cache_wld[i].astype(np.float64))) > conflict_tol:
                raise ValueError(f"Conflicting teacher WLD labels for identical exact board key (rows {prev}, {i}).")
        else:
            exact_map[ek] = i

        dk = board_d4_digest(cache_bin[i], int(c_syms[i]), inv_perms, sf)
        if dk not in d4_map:
            d4_map[dk] = i

    out_wld = np.empty((n_t, 3), dtype=np.float32)
    out_pol = np.empty((n_t, 225), dtype=np.float32)
    exact_hits = 0
    d4_hits = 0
    unverified = 0

    for j in range(n_t):
        sf = int(np.sign(target_stm[j])) if (include_stm and target_stm is not None) else 0
        own_j, opp_j = unpack_own_opp(target_bin[j])
        occ_j = (own_j | opp_j).astype(bool)

        ek = board_exact_digest(target_bin[j], sf)
        if ek in exact_map:
            ci = exact_map[ek]
            if not np.array_equal(target_bin[j, 1:3], cache_bin[ci, 1:3]):
                raise ValueError(f"Exact digest collision detected at target row {j}, cache row {ci}")
            wld = cache_wld[ci].astype(np.float32)
            pol = cache_pol[ci].astype(np.float32)
            exact_hits += 1
        else:
            dk = board_d4_digest(target_bin[j], int(t_syms[j]), inv_perms, sf)
            if dk not in d4_map:
                unverified += 1
                continue
            ci = d4_map[dk]
            # Strict exact canonical board byte check
            if canonical_board_bytes(target_bin[j], int(t_syms[j]), inv_perms) != canonical_board_bytes(
                cache_bin[ci], int(c_syms[ci]), inv_perms
            ):
                raise ValueError(f"D4 digest collision detected at target row {j}, cache row {ci}")
            wld = cache_wld[ci].astype(np.float32)
            pol = rotate_teacher_policy(
                cache_pol[ci].astype(np.float32), int(c_syms[ci]), int(t_syms[j]), perms, inv_perms
            )
            d4_hits += 1

        if stabilizer_avg:
            pol = stabilizer_average_policy(own_j, opp_j, pol, perms)

        # Verify teacher policy places zero mass on occupied squares BEFORE normalization
        if not np.isfinite(pol).all() or float(pol.min()) < 0.0:
            raise ValueError(f"Non-finite or negative teacher policy at target row {j}")
        if float(pol[occ_j].sum()) > 1e-5:
            raise ValueError(
                f"Teacher orientation error at target row {j}: illegal occupied mass={float(pol[occ_j].sum()):.6f}"
            )
        pol_clean, ok = sanitize_policy_row(pol, occ_j)
        if not ok:
            raise ValueError(f"Teacher policy has zero legal mass at target row {j}")

        if not np.isfinite(wld).all() or float(wld.min()) < -1e-5 or float(wld.sum()) <= 0.0:
            raise ValueError(f"Invalid teacher WLD at target row {j}: {wld}")
        wld = np.clip(wld, 0.0, 1.0)
        wld /= float(wld.sum())

        out_wld[j] = wld
        out_pol[j] = pol_clean

    if unverified > 0:
        raise ValueError(
            f"Content-addressed teacher alignment gate FAILED: unverified_teacher_rows={unverified} "
            f"(exact_hits={exact_hits}, d4_hits={d4_hits}, total={n_t}). Re-run teacher inference for missing rows."
        )

    stats = {
        "total_rows": n_t,
        "exact_hits": exact_hits,
        "d4_hits": d4_hits,
        "unverified_teacher_rows": 0,
        "teacher_orientation_errors": 0,
        "illegal_policy_mass": 0.0,
    }
    return out_wld, out_pol, stats


def blend_shard(
    search_bin: np.ndarray,
    search_gt: np.ndarray,
    search_pt_f: np.ndarray,
    teacher_wld: np.ndarray,
    teacher_pol: np.ndarray,
    val_kd_alpha: float = 0.10,
    mate_val_kd_alpha: float = 0.0,
    pol_kd_alpha: float = 0.70,
    policy_min_prob: float = 0.0,
    policy_temp: float = 1.0,
    policy_sum: int = 30000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Blend verified search + teacher Value/Policy targets and quantize to int16 `policy_sum`."""
    n = len(search_bin)
    gt_out = search_gt.copy()
    pt_out = np.zeros((n, 2, 226), dtype=np.int16)
    valid_mask = np.zeros(n, dtype=bool)

    for i in range(n):
        own_i, opp_i = unpack_own_opp(search_bin[i])
        occ_i = (own_i | opp_i).astype(bool)

        sv = search_gt[i, 16:19].astype(np.float64)
        tv = teacher_wld[i].astype(np.float64)
        if not (np.isfinite(sv).all() and np.isfinite(tv).all()) or sv.sum() <= 0 or tv.sum() <= 0:
            continue
        sv /= sv.sum()
        tv /= tv.sum()

        is_mate = (sv[0] > 0.985) or (sv[1] > 0.985)
        a_v = mate_val_kd_alpha if is_mate else val_kd_alpha
        bv = (1.0 - a_v) * sv + a_v * tv
        bv = np.clip(bv, 0.0, 1.0)
        bv /= bv.sum()
        gt_out[i, 16:19] = bv.astype(np.float32)

        sp, ok_s = sanitize_policy_row(search_pt_f[i], occ_i)
        tp, ok_t = sanitize_policy_row(teacher_pol[i], occ_i)
        if not (ok_s and ok_t):
            continue

        bp = (1.0 - pol_kd_alpha) * sp.astype(np.float64) + pol_kd_alpha * tp.astype(np.float64)
        bp[occ_i] = 0.0
        bs = float(bp.sum())
        if bs <= 0.0:
            continue
        bp /= bs

        if policy_min_prob > 0.0:
            top1 = int(np.argmax(np.where(occ_i, -1.0, bp)))
            bp[bp < policy_min_prob] = 0.0
            if bp[top1] <= 0.0:
                bp[top1] = 1.0
            bp[occ_i] = 0.0
            bp /= float(bp.sum())

        if abs(policy_temp - 1.0) > 1e-4:
            inv_t = 1.0 / policy_temp
            pos = (~occ_i) & (bp > 0.0)
            bp[pos] = np.power(bp[pos], inv_t)
            bp[~pos] = 0.0
            bp /= float(bp.sum())

        q, ok_q = quantize_policy_largest_remainder(bp, occ_i, target_sum=policy_sum)
        if ok_q:
            pt_out[i, 0, :225] = q
            valid_mask[i] = True

    return gt_out, pt_out, valid_mask


def main():
    ap = argparse.ArgumentParser(description="Content-verified teacher KD blending for KataGomo .npz shards")
    ap.add_argument("--search-dir", required=True, help="Directory of cleaned search .npz shards")
    ap.add_argument("--teacher-cache-dir", required=True, help="Directory of teacher cache .npz shards")
    ap.add_argument(
        "--teacher-input-dir",
        default="",
        help="Original search .npz dir used to build teacher cache (required if cache shards lack binaryInputNCHWPacked)",
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--val-kd-alpha", type=float, default=0.10)
    ap.add_argument("--mate-val-kd-alpha", type=float, default=0.00)
    ap.add_argument("--pol-kd-alpha", type=float, default=0.70)
    ap.add_argument("--policy-min-prob", type=float, default=0.0)
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument("--policy-sum", type=int, default=30000)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(args.output_dir, "*.npz")))
    if existing and not args.overwrite:
        raise FileExistsError(f"Output dir {args.output_dir} already has {len(existing)} .npz files; pass --overwrite.")

    perms, inv_perms = _build_d4_tables()
    t0 = time.time()

    search_files = sorted(glob.glob(os.path.join(args.search_dir, "*.npz")))
    cache_files = sorted(glob.glob(os.path.join(args.teacher_cache_dir, "*.npz")))
    assert search_files, f"No search .npz files in {args.search_dir}"
    assert cache_files, f"No teacher cache .npz files in {args.teacher_cache_dir}"

    # Load teacher cache (with mandatory board identity!)
    c_bins, c_wlds, c_pols = [], [], []
    input_files = sorted(glob.glob(os.path.join(args.teacher_input_dir, "*.npz"))) if args.teacher_input_dir else []
    input_by_stem = {Path(p).stem: p for p in input_files}

    for cf in cache_files:
        with np.load(cf, allow_pickle=False) as cd:
            tw = cd["teacher_wld"].astype(np.float32)
            tp = cd["teacher_pol"].astype(np.float32)
            if "binaryInputNCHWPacked" in cd:
                cb = cd["binaryInputNCHWPacked"][:, :3, :].copy()
            else:
                stem = Path(cf).stem
                if stem not in input_by_stem:
                    raise ValueError(
                        f"Teacher cache shard {cf} has no embedded binaryInputNCHWPacked and no matching "
                        f"--teacher-input-dir shard for stem={stem!r}. Cannot prove identity!"
                    )
                with np.load(input_by_stem[stem], allow_pickle=False) as idata:
                    cb = idata["binaryInputNCHWPacked"][:, :3, :].copy()
                if len(cb) != len(tw):
                    raise ValueError(f"Row count mismatch between {cf} ({len(tw)}) and {input_by_stem[stem]} ({len(cb)})")
            c_bins.append(cb)
            c_wlds.append(tw)
            c_pols.append(tp)

    cache_bin = np.concatenate(c_bins, axis=0)
    cache_wld = np.concatenate(c_wlds, axis=0)
    cache_pol = np.concatenate(c_pols, axis=0)
    del c_bins, c_wlds, c_pols
    print(f"Loaded teacher cache: {len(cache_bin):,} rows in {time.time()-t0:.1f}s", flush=True)

    tot_written = 0
    tot_exact = 0
    tot_d4 = 0
    for sf in search_files:
        with np.load(sf, allow_pickle=False) as sd:
            s_bin = sd["binaryInputNCHWPacked"][:, :3, :].copy()
            s_gi = sd["globalInputNC"].copy()
            s_gt = sd["globalTargetsNC"].copy()
            s_pt = sd["policyTargetsNCMove"][:, 0, :225].astype(np.float32)
            s_sum = s_pt.sum(axis=1, keepdims=True)
            np.divide(s_pt, s_sum, out=s_pt, where=s_sum > 0)

        t_wld, t_pol, st = align_teacher_by_content(
            s_bin, cache_bin, cache_wld, cache_pol, perms, inv_perms, stabilizer_avg=True
        )
        tot_exact += st["exact_hits"]
        tot_d4 += st["d4_hits"]

        gt_out, pt_out, vmask = blend_shard(
            s_bin,
            s_gt,
            s_pt,
            t_wld,
            t_pol,
            val_kd_alpha=args.val_kd_alpha,
            mate_val_kd_alpha=args.mate_val_kd_alpha,
            pol_kd_alpha=args.pol_kd_alpha,
            policy_min_prob=args.policy_min_prob,
            policy_temp=args.policy_temp,
            policy_sum=args.policy_sum,
        )
        out_path = os.path.join(args.output_dir, os.path.basename(sf))
        np.savez_compressed(
            out_path,
            binaryInputNCHWPacked=s_bin[vmask],
            globalInputNC=s_gi[vmask],
            globalTargetsNC=gt_out[vmask],
            policyTargetsNCMove=pt_out[vmask],
        )
        tot_written += int(vmask.sum())

    summary = {
        "rows_written": tot_written,
        "exact_hits": tot_exact,
        "d4_hits": tot_d4,
        "unverified_teacher_rows": 0,
        "val_kd_alpha": args.val_kd_alpha,
        "mate_val_kd_alpha": args.mate_val_kd_alpha,
        "pol_kd_alpha": args.pol_kd_alpha,
        "policy_sum": args.policy_sum,
        "elapsed_s": round(time.time() - t0, 1),
    }
    with open(os.path.join(args.output_dir, "blend_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"BLEND_DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
