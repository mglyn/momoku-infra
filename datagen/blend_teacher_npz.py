#!/usr/bin/env python3
"""Content-addressed Teacher Cache Alignment & KD Blending (`blend_teacher_npz.py`).

Hardened v8 guarantees (closes Astra Round 3 A-01 & A-02):
  1. Cryptographic board authentication (NO unauthenticated filename/length fallback):
       - Either each teacher cache `.npz` embeds its own `binaryInputNCHWPacked` with exact
         per-shard shape & row-count verification (`len(cb) == len(tw) == len(tp)`), OR
       - A `--teacher-manifest` JSON is supplied whose per-shard `cache_sha256`, `input_sha256`,
         and `rows` are cryptographically verified against the actual files on disk!
  2. Single-build O(N_cache + N_target) content index (`TeacherContentIndex`):
       - Built ONCE before looping over search shards (eliminates the 260x O(N_cache * N_shards)
         index rebuild).
  3. Full duplicate conflict detection on BOTH exact and D4-equivalent keys:
       - Canonicalizes WLD and Policy into the canonical D4 frame and raises `ValueError` if
         duplicate entries disagree on EITHER WLD OR Policy beyond `conflict_tol`.
  4. Strict validation order:
       - Validates raw teacher Policy (finite, >=0, zero occupied mass) BEFORE stabilizer averaging.
       - Validates teacher & search WLD are strictly in [0, 1] with sum ~ 1.0 (no silent clipping
         of invalid `[1.5, -0.5, 0.0]` targets).
       - Enforces exact row conservation (`rows_in == rows_written`, failing loudly on rejected
         search rows unless `--allow-drop-invalid` is explicitly set).
"""

import argparse
import glob
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
import numpy as np

_CLEAN_NPZ_DIR = str(Path(__file__).resolve().parents[1] / "katagomo" / "scripts")
if _CLEAN_NPZ_DIR not in sys.path:
    sys.path.insert(0, _CLEAN_NPZ_DIR)

from clean_npz import (  # noqa: E402
    _build_d4_tables,
    _check_no_dir_overlap,
    canonical_board_bytes,
    d4_canonical_key_and_sym_from_packed,
    quantize_policy_largest_remainder,
    sanitize_policy_row,
    stabilizer_average_policy,
    unpack_own_opp,
    valid_board_mask,
    valid_wld_mask,
    validate_npz_shard_schema,
)


def _list_npz_files_literal(directory: str) -> list[str]:
    """List `.npz` files in `directory` literally via `os.scandir` (immune to glob metacharacters like `[1]`)."""
    if not os.path.isdir(directory):
        return []
    out = []
    with os.scandir(directory) as it:
        for entry in it:
            if entry.is_file() and entry.name.endswith(".npz"):
                out.append(entry.path)
    out.sort()
    return out


def file_sha256(path: str | os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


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


def _validate_single_cache_shard(
    cb: np.ndarray, tw: np.ndarray, tp: np.ndarray, label: str
) -> None:
    if cb.dtype != np.uint8 or cb.ndim != 3 or cb.shape[1:] != (3, 29):
        raise ValueError(
            f"Teacher cache shard {label}: bad board dtype/shape ({cb.dtype}, {cb.shape}), expected uint8 (N, 3, 29)"
        )
    if tw.ndim != 2 or tw.shape[1] != 3:
        raise ValueError(f"Teacher cache shard {label}: bad teacher_wld shape {tw.shape}, expected (N, 3)")
    if tp.ndim != 2 or tp.shape[1] != 225:
        raise ValueError(f"Teacher cache shard {label}: bad teacher_pol shape {tp.shape}, expected (N, 225)")
    if not (len(cb) == len(tw) == len(tp)):
        raise ValueError(
            f"Teacher cache shard {label} length mismatch: boards={len(cb)}, wld={len(tw)}, pol={len(tp)}"
        )
    if len(cb) == 0:
        raise ValueError(f"Teacher cache shard {label} is empty (0 rows)")
    ok_mask = valid_board_mask(cb)
    if not np.all(ok_mask):
        bad = int(np.flatnonzero(~ok_mask)[0])
        raise ValueError(f"Teacher cache shard {label}: incomplete 225-bit board mask at row {bad}")
    overlap = (cb[:, 1, :] & cb[:, 2, :]).sum(axis=1) > 0
    if np.any(overlap):
        bad = int(np.flatnonzero(overlap)[0])
        raise ValueError(f"Teacher cache shard {label}: overlapping own/opp stones at row {bad}")


def _validate_blend_params(
    val_kd_alpha: float,
    mate_val_kd_alpha: float,
    pol_kd_alpha: float,
    policy_min_prob: float,
    policy_temp: float,
    policy_sum: int,
) -> None:
    for name, val in (
        ("val_kd_alpha", val_kd_alpha),
        ("mate_val_kd_alpha", mate_val_kd_alpha),
        ("pol_kd_alpha", pol_kd_alpha),
    ):
        if not (isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val) and 0.0 <= float(val) <= 1.0):
            raise ValueError(f"{name} must be finite in [0, 1], got {val!r}")
    if not (isinstance(policy_min_prob, (int, float)) and not isinstance(policy_min_prob, bool) and math.isfinite(policy_min_prob) and 0.0 <= float(policy_min_prob) < 1.0):
        raise ValueError(f"policy_min_prob must be finite in [0, 1), got {policy_min_prob!r}")
    if not (isinstance(policy_temp, (int, float)) and not isinstance(policy_temp, bool) and math.isfinite(policy_temp) and float(policy_temp) > 0.0):
        raise ValueError(f"policy_temp must be finite and > 0, got {policy_temp!r}")
    if isinstance(policy_sum, bool) or not isinstance(policy_sum, int) or policy_sum < 1 or policy_sum > 32767:
        raise ValueError(f"policy_sum must be an int in [1, 32767], got {policy_sum!r}")


def load_authenticated_teacher_cache(
    cache_files: list[str],
    manifest_path: str = "",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Load teacher cache shards with mandatory cryptographic or embedded-board authentication.

    Raises `ValueError` if any shard lacks embedded boards AND has no SHA256-verified manifest entry,
    or if any shard fails per-shard shape/length checks.
    """
    manifest_by_cache_name: dict[str, dict] = {}
    manifest_meta: dict = {}
    if manifest_path:
        with open(manifest_path, "r", encoding="utf-8") as mf:
            mdata = json.load(mf)
        manifest_meta = {k: v for k, v in mdata.items() if k != "shards"}
        for entry in mdata.get("shards", []):
            cname = os.path.basename(entry["cache_file"])
            if cname in manifest_by_cache_name:
                raise ValueError(f"Duplicate cache_file entry {cname!r} in teacher manifest {manifest_path}")
            manifest_by_cache_name[cname] = entry

    c_bins, c_wlds, c_pols = [], [], []
    auth_mode_counts = {"embedded": 0, "manifest_sha256": 0}

    for cf in cache_files:
        cname = os.path.basename(cf)
        with np.load(cf, allow_pickle=False) as cd:
            if "teacher_wld" not in cd or "teacher_pol" not in cd:
                raise ValueError(f"Teacher cache shard {cf} missing teacher_wld or teacher_pol")
            tw = cd["teacher_wld"].astype(np.float32)
            tp = cd["teacher_pol"].astype(np.float32)

            if "binaryInputNCHWPacked" in cd:
                cb = cd["binaryInputNCHWPacked"][:, :3, :].copy()
                if cname in manifest_by_cache_name:
                    ent = manifest_by_cache_name[cname]
                    got_csha = file_sha256(cf)
                    if got_csha != ent["cache_sha256"]:
                        raise ValueError(
                            f"Teacher cache SHA256 mismatch for {cf}: expected {ent['cache_sha256']}, got {got_csha}"
                        )
                auth_mode_counts["embedded"] += 1
            else:
                if cname not in manifest_by_cache_name:
                    raise ValueError(
                        f"Teacher cache shard {cf} has no embedded binaryInputNCHWPacked and no "
                        f"cryptographically verified entry in --teacher-manifest. "
                        f"Unauthenticated filename-based fallback is strictly forbidden!"
                    )
                if manifest_meta.get("provenance") != "generated_during_inference":
                    raise ValueError(
                        f"Teacher manifest {manifest_path} has provenance={manifest_meta.get('provenance')!r}, "
                        f"expected 'generated_during_inference'. Post-hoc length-only pairing cannot "
                        f"authenticate historical row alignment; embed boards or regenerate cache with manifest."
                    )
                ent = manifest_by_cache_name[cname]
                got_csha = file_sha256(cf)
                if got_csha != ent["cache_sha256"]:
                    raise ValueError(
                        f"Teacher cache SHA256 mismatch for {cf}: expected {ent['cache_sha256']}, got {got_csha}"
                    )
                in_path = ent["input_file"]
                if not os.path.isfile(in_path):
                    raise FileNotFoundError(f"Manifest teacher input shard not found: {in_path}")
                got_isha = file_sha256(in_path)
                if got_isha != ent["input_sha256"]:
                    raise ValueError(
                        f"Teacher input SHA256 mismatch for {in_path}: expected {ent['input_sha256']}, got {got_isha}. "
                        f"Input shard was modified or re-ordered after teacher cache generation!"
                    )
                with np.load(in_path, allow_pickle=False) as idata:
                    cb = idata["binaryInputNCHWPacked"][:, :3, :].copy()
                if int(ent["rows"]) != len(cb):
                    raise ValueError(
                        f"Manifest row count mismatch for {in_path}: manifest={ent['rows']}, actual={len(cb)}"
                    )
                auth_mode_counts["manifest_sha256"] += 1

        _validate_single_cache_shard(cb, tw, tp, cf)
        c_bins.append(cb)
        c_wlds.append(tw)
        c_pols.append(tp)

    cache_bin = np.concatenate(c_bins, axis=0)
    cache_wld = np.concatenate(c_wlds, axis=0)
    cache_pol = np.concatenate(c_pols, axis=0)
    return cache_bin, cache_wld, cache_pol, {"auth_modes": auth_mode_counts, "manifest_meta": manifest_meta}


def write_teacher_manifest(
    manifest_out: str,
    shard_pairs: list[tuple[str, str]],
    teacher_model_sha256: str = "",
    provenance: str = "post_hoc_unverified",
) -> dict:
    """Build a SHA256 manifest binding each (cache_shard, teacher_input_shard) pair.

    Defaults to `provenance="post_hoc_unverified"` so ad-hoc post-hoc pairing can NEVER
    silently pass authentication. Only an actual teacher-inference producer that owns row
    correspondence may explicitly pass `provenance="generated_during_inference"`.
    """
    if provenance not in ("generated_during_inference", "post_hoc_unverified"):
        raise ValueError(f"Invalid manifest provenance: {provenance!r}")
    entries = []
    for cache_path, input_path in shard_pairs:
        with np.load(cache_path, allow_pickle=False) as cd, np.load(input_path, allow_pickle=False) as idata:
            n_c = len(cd["teacher_wld"])
            n_p = len(cd["teacher_pol"])
            n_i = len(idata["binaryInputNCHWPacked"])
            if not (n_c == n_p == n_i):
                raise ValueError(f"Row mismatch when building manifest for {cache_path}: {(n_c, n_p, n_i)}")
        entries.append(
            {
                "cache_file": os.path.abspath(cache_path),
                "cache_sha256": file_sha256(cache_path),
                "input_file": os.path.abspath(input_path),
                "input_sha256": file_sha256(input_path),
                "rows": int(n_c),
            }
        )
    doc = {
        "schema_version": 2,
        "provenance": provenance,
        "teacher_model_sha256": teacher_model_sha256,
        "shards": entries,
    }
    with open(manifest_out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
    return doc


class TeacherContentIndex:
    """Single-build O(N_cache) content-addressed teacher lookup index supporting exact & D4 lookup."""

    def __init__(
        self,
        cache_bin: np.ndarray,
        cache_wld: np.ndarray,
        cache_pol: np.ndarray,
        c_syms: np.ndarray,
        exact_map: dict[bytes, int],
        d4_map: dict[bytes, int],
        perms: list[np.ndarray],
        inv_perms: list[np.ndarray],
        include_stm: bool = False,
        conflict_tol: float = 1e-3,
    ):
        self.cache_bin = cache_bin
        self.cache_wld = cache_wld
        self.cache_pol = cache_pol
        self.c_syms = c_syms
        self.exact_map = exact_map
        self.d4_map = d4_map
        self.perms = perms
        self.inv_perms = inv_perms
        self.include_stm = include_stm
        self.conflict_tol = conflict_tol

    @classmethod
    def build(
        cls,
        cache_bin: np.ndarray,
        cache_wld: np.ndarray,
        cache_pol: np.ndarray,
        perms: list[np.ndarray],
        inv_perms: list[np.ndarray],
        include_stm: bool = False,
        cache_stm: np.ndarray | None = None,
        conflict_tol: float = 1e-3,
    ) -> "TeacherContentIndex":
        n_c = len(cache_bin)
        _validate_single_cache_shard(cache_bin, cache_wld, cache_pol, "<in-memory-cache>")

        ok_wld = valid_wld_mask(cache_wld)
        if not np.all(ok_wld):
            first_bad = int(np.flatnonzero(~ok_wld)[0])
            raise ValueError(f"Invalid teacher WLD at cache row {first_bad}: {cache_wld[first_bad]}")

        # Validate & normalize EVERY cached policy BEFORE duplicate conflict checks
        # (prevents order-dependent NaN bypass or low-mass conflict masking).
        cache_pol_norm = np.empty((n_c, 225), dtype=np.float32)
        chunk = 100000
        for cs in range(0, n_c, chunk):
            ce = min(n_c, cs + chunk)
            pol_blk = cache_pol[cs:ce].astype(np.float64, copy=False)
            finite_ok = np.isfinite(pol_blk).all(axis=1) & (pol_blk.min(axis=1) >= 0.0)
            if not np.all(finite_ok):
                bad = cs + int(np.flatnonzero(~finite_ok)[0])
                raise ValueError(f"Non-finite or negative teacher policy at cache row {bad}")
            occ_blk = (
                np.unpackbits(cache_bin[cs:ce, 1, :] | cache_bin[cs:ce, 2, :], axis=1, count=225, bitorder="big")
                .astype(bool)
            )
            raw_sum = pol_blk.sum(axis=1)
            occ_sum = np.where(occ_blk, pol_blk, 0.0).sum(axis=1)
            bad_occ = (raw_sum <= 0.0) | (occ_sum > 1e-5 * raw_sum) | (occ_sum > 1e-5)
            if np.any(bad_occ):
                bad = cs + int(np.flatnonzero(bad_occ)[0])
                raise ValueError(
                    f"Teacher cache policy invalid or has occupied mass at cache row {bad}: "
                    f"raw_sum={raw_sum[bad - cs]:.6f}, occ_sum={occ_sum[bad - cs]:.6f}"
                )
            clean_blk = np.where(occ_blk, 0.0, pol_blk)
            legal_sum = clean_blk.sum(axis=1)
            bad_mass = (~np.isfinite(legal_sum)) | (legal_sum <= 1e-6)
            if np.any(bad_mass):
                bad = cs + int(np.flatnonzero(bad_mass)[0])
                raise ValueError(f"Teacher cache policy has zero/tiny legal mass at cache row {bad}: {legal_sum[bad - cs]}")
            cache_pol_norm[cs:ce] = (clean_blk / legal_sum[:, None]).astype(np.float32)

        _, _, c_syms = d4_canonical_key_and_sym_from_packed(cache_bin)
        exact_map: dict[bytes, int] = {}
        d4_map: dict[bytes, int] = {}

        def _check_conflict(prev: int, cur: int, kind: str):
            w_diff = float(np.max(np.abs(cache_wld[prev].astype(np.float64) - cache_wld[cur].astype(np.float64))))
            if not math.isfinite(w_diff) or w_diff > conflict_tol:
                raise ValueError(
                    f"Conflicting teacher WLD on {kind} duplicate (rows {prev}, {cur}, max_diff={w_diff:.5f})"
                )
            p_prev_c = cache_pol_norm[prev][inv_perms[int(c_syms[prev])]].astype(np.float64)
            p_cur_c = cache_pol_norm[cur][inv_perms[int(c_syms[cur])]].astype(np.float64)
            p_diff = float(np.max(np.abs(p_prev_c - p_cur_c)))
            if not math.isfinite(p_diff) or p_diff > conflict_tol:
                raise ValueError(
                    f"Conflicting teacher Policy on {kind} duplicate (rows {prev}, {cur}, max_diff={p_diff:.5f})"
                )

        for i in range(n_c):
            sf = int(np.sign(cache_stm[i])) if (include_stm and cache_stm is not None) else 0
            ek = board_exact_digest(cache_bin[i], sf)
            if ek in exact_map:
                _check_conflict(exact_map[ek], i, "exact")
            else:
                exact_map[ek] = i

            dk = board_d4_digest(cache_bin[i], int(c_syms[i]), inv_perms, sf)
            if dk in d4_map:
                prev = d4_map[dk]
                if canonical_board_bytes(cache_bin[prev], int(c_syms[prev]), inv_perms) == canonical_board_bytes(
                    cache_bin[i], int(c_syms[i]), inv_perms
                ):
                    _check_conflict(prev, i, "D4")
            else:
                d4_map[dk] = i

        return cls(
            cache_bin, cache_wld, cache_pol_norm, c_syms, exact_map, d4_map, perms, inv_perms, include_stm, conflict_tol
        )

    def lookup(
        self,
        target_bin: np.ndarray,
        target_stm: np.ndarray | None = None,
        stabilizer_avg: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, dict]:
        n_t = len(target_bin)
        _, _, t_syms = d4_canonical_key_and_sym_from_packed(target_bin)

        out_wld = np.empty((n_t, 3), dtype=np.float32)
        out_pol = np.empty((n_t, 225), dtype=np.float32)
        exact_hits = 0
        d4_hits = 0
        unverified = 0

        for j in range(n_t):
            sf = int(np.sign(target_stm[j])) if (self.include_stm and target_stm is not None) else 0
            own_j, opp_j = unpack_own_opp(target_bin[j])
            occ_j = (own_j | opp_j).astype(bool)

            ek = board_exact_digest(target_bin[j], sf)
            if ek in self.exact_map:
                ci = self.exact_map[ek]
                if not np.array_equal(target_bin[j, 1:3], self.cache_bin[ci, 1:3]):
                    raise ValueError(f"Exact digest collision at target row {j}, cache row {ci}")
                wld = self.cache_wld[ci].astype(np.float32)
                pol = self.cache_pol[ci].astype(np.float32)
                exact_hits += 1
            else:
                dk = board_d4_digest(target_bin[j], int(t_syms[j]), self.inv_perms, sf)
                if dk not in self.d4_map:
                    unverified += 1
                    continue
                ci = self.d4_map[dk]
                if canonical_board_bytes(target_bin[j], int(t_syms[j]), self.inv_perms) != canonical_board_bytes(
                    self.cache_bin[ci], int(self.c_syms[ci]), self.inv_perms
                ):
                    raise ValueError(f"D4 digest collision at target row {j}, cache row {ci}")
                wld = self.cache_wld[ci].astype(np.float32)
                pol = rotate_teacher_policy(
                    self.cache_pol[ci].astype(np.float32), int(self.c_syms[ci]), int(t_syms[j]), self.perms, self.inv_perms
                )
                d4_hits += 1

            # Strict raw Policy validation BEFORE stabilizer averaging (both relative & absolute occupied checks!)
            if not np.isfinite(pol).all() or float(pol.min()) < 0.0:
                raise ValueError(f"Non-finite or negative raw teacher policy at target row {j}")
            raw_sum_j = float(pol.sum())
            occ_mass_j = float(pol[occ_j].sum())
            if raw_sum_j <= 0.0 or occ_mass_j > 1e-5 * raw_sum_j or occ_mass_j > 1e-5:
                raise ValueError(
                    f"Teacher orientation error at target row {j}: "
                    f"illegal occupied mass={occ_mass_j:.6g} / raw_sum={raw_sum_j:.6g}"
                )

            if stabilizer_avg:
                pol = stabilizer_average_policy(own_j, opp_j, pol, self.perms)

            pol_clean, ok = sanitize_policy_row(pol, occ_j)
            if not ok:
                raise ValueError(f"Teacher policy has zero legal mass at target row {j}")

            if not bool(valid_wld_mask(wld[None, :])[0]):
                raise ValueError(f"Invalid teacher WLD at target row {j}: {wld}")
            wld = np.clip(wld, 0.0, 1.0)
            wld /= float(wld.sum())

            out_wld[j] = wld
            out_pol[j] = pol_clean

        if unverified > 0:
            raise ValueError(
                f"Content-addressed teacher alignment gate FAILED: unverified_teacher_rows={unverified} "
                f"(exact_hits={exact_hits}, d4_hits={d4_hits}, total={n_t})."
            )

        stats = {
            "total_rows": n_t,
            "exact_hits": exact_hits,
            "d4_hits": d4_hits,
            "unverified_teacher_rows": unverified,
            "teacher_orientation_errors": 0,
            "illegal_policy_mass": 0.0,
        }
        return out_wld, out_pol, stats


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
    """Convenience single-shot wrapper around `TeacherContentIndex`."""
    idx = TeacherContentIndex.build(
        cache_bin, cache_wld, cache_pol, perms, inv_perms,
        include_stm=include_stm, cache_stm=cache_stm, conflict_tol=conflict_tol,
    )
    return idx.lookup(target_bin, target_stm=target_stm, stabilizer_avg=stabilizer_avg)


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
    _validate_blend_params(
        val_kd_alpha, mate_val_kd_alpha, pol_kd_alpha, policy_min_prob, policy_temp, policy_sum
    )
    if not np.issubdtype(search_gt.dtype, np.floating):
        raise TypeError(
            f"search_gt must have floating-point dtype for continuous WLD blending, got {search_gt.dtype}"
        )
    n = len(search_bin)
    gt_out = search_gt.astype(np.float32, copy=True)
    pt_out = np.zeros((n, 2, 226), dtype=np.int16)
    valid_mask = np.zeros(n, dtype=bool)

    sv_ok = valid_wld_mask(search_gt[:, 16:19])
    tv_ok = valid_wld_mask(teacher_wld)

    for i in range(n):
        if not (sv_ok[i] and tv_ok[i]):
            continue
        own_i, opp_i = unpack_own_opp(search_bin[i])
        occ_i = (own_i | opp_i).astype(bool)

        sv = np.clip(search_gt[i, 16:19].astype(np.float64), 0.0, 1.0)
        tv = np.clip(teacher_wld[i].astype(np.float64), 0.0, 1.0)
        sv /= sv.sum()
        tv /= tv.sum()

        # High-confidence / mate protection threshold (>0.985 win/loss probability)
        is_high_conf = (sv[0] > 0.985) or (sv[1] > 0.985)
        a_v = mate_val_kd_alpha if is_high_conf else val_kd_alpha
        bv = (1.0 - a_v) * sv + a_v * tv
        if not np.isfinite(bv).all():
            continue
        bv = np.clip(bv, 0.0, 1.0)
        bv_sum = float(bv.sum())
        if not math.isfinite(bv_sum) or bv_sum <= 0.0:
            continue
        bv /= bv_sum
        if not bool(valid_wld_mask(bv[None, :])[0]):
            continue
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
            max_p = float(np.where(occ_i, -1.0, bp).max())
            keep = (~occ_i) & ((bp >= policy_min_prob) | ((max_p > 0.0) & (bp >= max_p - 1e-12)))
            bp = np.where(keep, bp, 0.0)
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

    if np.any(valid_mask):
        post_wld_ok = valid_wld_mask(gt_out[valid_mask, 16:19])
        if not np.all(post_wld_ok):
            raise ValueError("Post-blend WLD validation failed on output globalTargetsNC!")

    return gt_out, pt_out, valid_mask


def main():
    ap = argparse.ArgumentParser(description="Content-verified teacher KD blending for KataGomo .npz shards")
    ap.add_argument("--search-dir", required=True, help="Directory of cleaned search .npz shards")
    ap.add_argument("--teacher-cache-dir", required=True, help="Directory of teacher cache .npz shards")
    ap.add_argument(
        "--teacher-manifest",
        default="",
        help="SHA256 manifest binding cache shards to original teacher-input shards (required if cache lacks embedded boards)",
    )
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--val-kd-alpha", type=float, default=0.10)
    ap.add_argument("--mate-val-kd-alpha", type=float, default=0.00)
    ap.add_argument("--pol-kd-alpha", type=float, default=0.70)
    ap.add_argument("--policy-min-prob", type=float, default=0.0)
    ap.add_argument("--policy-temp", type=float, default=1.0)
    ap.add_argument("--policy-sum", type=int, default=30000)
    ap.add_argument("--allow-drop-invalid", action="store_true", default=False)
    ap.add_argument("--overwrite", action="store_true", default=False)
    args = ap.parse_args()

    _validate_blend_params(
        args.val_kd_alpha,
        args.mate_val_kd_alpha,
        args.pol_kd_alpha,
        args.policy_min_prob,
        args.policy_temp,
        args.policy_sum,
    )

    # Protect search_dir, teacher_cache_dir, and all manifest-referenced shard dirs from output overlap
    protected_paths = [args.search_dir, args.teacher_cache_dir]
    if args.teacher_manifest:
        man_real = os.path.realpath(args.teacher_manifest)
        out_real = os.path.realpath(args.output_dir)
        try:
            if os.path.commonpath([man_real, out_real]) == out_real:
                raise ValueError(
                    f"Teacher manifest {args.teacher_manifest!r} lies inside output directory {args.output_dir!r}."
                )
        except ValueError as ve:
            if "lies inside" in str(ve):
                raise
        with open(args.teacher_manifest, "r", encoding="utf-8") as mf:
            m_preview = json.load(mf)
        for ent in m_preview.get("shards", []):
            if "cache_file" in ent:
                protected_paths.append(os.path.dirname(os.path.abspath(ent["cache_file"])))
            if "input_file" in ent:
                protected_paths.append(os.path.dirname(os.path.abspath(ent["input_file"])))
    _check_no_dir_overlap(protected_paths, args.output_dir)

    os.makedirs(args.output_dir, exist_ok=True)
    existing = _list_npz_files_literal(args.output_dir)
    prev_owned_sha: dict[str, str] = {}
    prev_manifest_path = os.path.join(args.output_dir, "blend_manifest.json")
    if existing:
        if not args.overwrite:
            raise FileExistsError(
                f"Output dir {args.output_dir} already has {len(existing)} .npz files; pass --overwrite."
            )
        if not os.path.isfile(prev_manifest_path):
            raise FileExistsError(
                f"Refusing --overwrite on {args.output_dir}: directory contains {len(existing)} .npz file(s) "
                f"without a prior blend_manifest.json (refusing to delete non-blend data)."
            )
        with open(prev_manifest_path, "r", encoding="utf-8") as pmf:
            prev_man = json.load(pmf)
        prev_owned_sha = prev_man.get("written_file_sha256")
        if not isinstance(prev_owned_sha, dict) or not prev_owned_sha:
            raise FileExistsError(
                f"Refusing --overwrite on {args.output_dir}: prior blend_manifest.json lacks "
                f"SHA256 ownership records ('written_file_sha256'). Use a fresh output directory."
            )
        for p in existing:
            bname = os.path.basename(p)
            if bname not in prev_owned_sha:
                raise FileExistsError(
                    f"Refusing --overwrite on {args.output_dir}: found foreign .npz file {bname!r} "
                    f"not owned by prior blend run. Use a fresh output directory."
                )
            got_sha = file_sha256(p)
            if got_sha != prev_owned_sha[bname]:
                raise FileExistsError(
                    f"Refusing --overwrite on {args.output_dir}: existing file {bname!r} SHA256 mismatch "
                    f"(expected {prev_owned_sha[bname]}, got {got_sha}); file was modified or replaced externally!"
                )

    perms, inv_perms = _build_d4_tables()
    t0 = time.time()

    search_files = _list_npz_files_literal(args.search_dir)
    cache_files = _list_npz_files_literal(args.teacher_cache_dir)
    assert search_files, f"No search .npz files in {args.search_dir}"
    assert cache_files, f"No teacher cache .npz files in {args.teacher_cache_dir}"

    # Step 1: Authenticate & load teacher cache, then build content index ONCE (O(N_cache))!
    cache_bin, cache_wld, cache_pol, auth_info = load_authenticated_teacher_cache(
        cache_files, manifest_path=args.teacher_manifest
    )
    t_idx0 = time.time()
    teacher_index = TeacherContentIndex.build(
        cache_bin, cache_wld, cache_pol, perms, inv_perms, conflict_tol=1e-3
    )
    print(
        f"Authenticated & indexed teacher cache ({len(cache_bin):,} rows, auth={auth_info['auth_modes']}) "
        f"in {time.time() - t_idx0:.1f}s (total {time.time() - t0:.1f}s)",
        flush=True,
    )

    tot_in = 0
    tot_written = 0
    tot_rejected = 0
    tot_exact = 0
    tot_d4 = 0
    tot_unverified = 0
    written_paths = set()
    written_file_sha256: dict[str, str] = {}

    for sf in search_files:
        with np.load(sf, allow_pickle=False) as sd:
            s_bin_full = sd["binaryInputNCHWPacked"]
            s_gi = sd["globalInputNC"].copy()
            s_gt = sd["globalTargetsNC"].copy()
            s_pt_raw = sd["policyTargetsNCMove"]
            validate_npz_shard_schema(s_bin_full, s_gi, s_gt, s_pt_raw, sf)
            s_bin = s_bin_full[:, :3, :].copy()
            if not np.all(valid_board_mask(s_bin)):
                bad = int(np.flatnonzero(~valid_board_mask(s_bin))[0])
                raise ValueError(f"Search shard {sf}: incomplete 225-bit board mask at row {bad}")
            if np.any((s_bin[:, 1, :] & s_bin[:, 2, :]).sum(axis=1) > 0):
                raise ValueError(f"Search shard {sf}: overlapping own/opp stones detected")
            s_pt = s_pt_raw[:, 0, :225].astype(np.float32)
            s_sum = s_pt.sum(axis=1, keepdims=True)
            np.divide(s_pt, s_sum, out=s_pt, where=s_sum > 0)

        tot_in += len(s_bin)
        t_wld, t_pol, st = teacher_index.lookup(s_bin, stabilizer_avg=True)
        tot_exact += st["exact_hits"]
        tot_d4 += st["d4_hits"]
        tot_unverified += st["unverified_teacher_rows"]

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
        n_rej = int((~vmask).sum())
        tot_rejected += n_rej
        if n_rej > 0 and not args.allow_drop_invalid:
            raise ValueError(
                f"Search shard {sf} had {n_rej}/{len(s_bin)} invalid search/teacher rows during blending. "
                f"Re-clean search data first or pass --allow-drop-invalid."
            )
        n_ok = int(vmask.sum())
        if n_ok == 0:
            raise ValueError(f"Blended shard {sf} produced 0 valid rows.")

        out_path = os.path.join(args.output_dir, os.path.basename(sf))
        tmp_path = out_path + ".tmp"
        with open(tmp_path, "wb") as tf:
            np.savez_compressed(
                tf,
                binaryInputNCHWPacked=s_bin[vmask],
                globalInputNC=s_gi[vmask],
                globalTargetsNC=gt_out[vmask],
                policyTargetsNCMove=pt_out[vmask],
            )
        os.replace(tmp_path, out_path)
        written_paths.add(os.path.realpath(out_path))
        written_file_sha256[os.path.basename(out_path)] = file_sha256(out_path)
        tot_written += n_ok

    # Remove stale trailing .npz files ONLY if they were SHA256-verified owned by prior blend_manifest.json
    for old_f in existing:
        if (
            os.path.basename(old_f) in prev_owned_sha
            and os.path.realpath(old_f) not in written_paths
            and os.path.exists(old_f)
        ):
            os.remove(old_f)

    assert tot_in == tot_written + tot_rejected, "Row conservation check failed!"
    summary = {
        "source_stage": "kd_blended",
        "rows_in": tot_in,
        "rows_written": tot_written,
        "rows_rejected": tot_rejected,
        "exact_hits": tot_exact,
        "d4_hits": tot_d4,
        "unverified_teacher_rows": tot_unverified,
        "auth_info": auth_info,
        "written_files": sorted(written_file_sha256.keys()),
        "written_file_sha256": written_file_sha256,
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
