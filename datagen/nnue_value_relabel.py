#!/usr/bin/env python3
"""Diagnostic offline Mix9sVQ static Value relabeler for existing audited KataGo .npz datasets.

Preserves `binaryInputNCHWPacked`, `globalInputNC`, and `policyTargetsNCMove` bit-for-bit,
and blends ONLY `globalTargetsNC[:, slot:slot+3]` (slots 0, 4, 8, 12, 16) with:
    wld_new = (1 - beta) * wld_old + beta * wld_nnue

Enforces:
- Strict source/destination non-overlap and fail-closed source SHA-256 verification.
- Mandatory Momoku UCI `eval` cross-check across even-ply & odd-ply boards before publish
  (catches any WDL/WLD channel swap or coordinate/color inversion fail-closed).
- Independent reload-from-disk `audit_dataset_from_disk()` before publishing.
- Locked, transactional `_publish_staged_with_rollback()` preserving any prior dataset on error,
  with `manifest.json`, `audit.json`, and `profile.json` explicitly tagged `diagnostic_only = True`.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from datagen.build_dataset import (  # noqa: E402
    AUDIT_FILENAME,
    BOARD_SIZE,
    BUILD_LOCK_FILENAME,
    DatasetAuditError,
    HW,
    MANIFEST_FILENAME,
    PACKED_BYTES,
    PROFILE_FILENAME,
    _build_lock,
    _managed_top_level_shards,
    _publish_staged_with_rollback,
    _save_npz_fast,
    audit_dataset_from_disk,
    quantize_policy_largest_remainder_batch,
    sha256_file,
)
from datagen.dataset_profile import finalize_npz_results  # noqa: E402
from training.models.mix9.preflight import validate_dataset_audit  # noqa: E402

TD_VALUE_SLOTS: tuple[int, ...] = (0, 4, 8, 12, 16)
_EVAL_LINE_RE = re.compile(r"^info eval cp (-?\d+) wdl (\d+) (\d+) (\d+) nnue ([01])$")


def _check_non_overlapping(src_dir: Path, dst_dir: Path) -> None:
    s = src_dir.resolve()
    d = dst_dir.resolve()
    if s == d or s in d.parents or d in s.parents:
        raise ValueError(f"Destination dataset {d} overlaps source dataset {s}")


def _validate_beta(beta: float, *, policy_beta: float = 0.0) -> tuple[float, float]:
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise ValueError(f"beta must be a real number in [0, 1], got {beta!r}")
    if isinstance(policy_beta, bool) or not isinstance(policy_beta, (int, float)):
        raise ValueError(f"policy_beta must be a real number in [0, 1], got {policy_beta!r}")
    val = float(beta)
    pval = float(policy_beta)
    if not math.isfinite(val) or not (0.0 <= val <= 1.0):
        raise ValueError(f"beta must be in [0, 1], got {val!r}")
    if not math.isfinite(pval) or not (0.0 <= pval <= 1.0):
        raise ValueError(f"policy_beta must be in [0, 1], got {pval!r}")
    if val <= 0.0 and pval <= 0.0:
        raise ValueError("At least one of beta or policy_beta must be > 0")
    return val, pval


def _find_momoku_root_from_engine(engine_path: Path) -> tuple[Path, Path]:
    """Locate Momoku source root and liblz4.a from a compiled Momoku binary path."""
    ep = engine_path.resolve()
    for parent in ep.parents:
        if (parent / "src" / "nnue" / "nnue_accumulator.cpp").is_file():
            build_dir = ep.parent
            while build_dir != parent and not (build_dir / "third_party" / "lz4" / "liblz4.a").is_file():
                build_dir = build_dir.parent
            lz4_a = build_dir / "third_party" / "lz4" / "liblz4.a"
            if not lz4_a.is_file():
                raise FileNotFoundError(f"Could not locate third_party/lz4/liblz4.a under {parent}")
            return parent, lz4_a
    raise FileNotFoundError(f"Could not locate Momoku source root (src/nnue/nnue_accumulator.cpp) above {ep}")


def _build_eval_compile_cmd(momoku_root: Path, lz4_a: Path, src_cpp: Path, out_bin: Path) -> tuple[list[Path], list[str]]:
    nnue_srcs = [
        momoku_root / "src" / "nnue" / "network.cpp",
        momoku_root / "src" / "nnue" / "nnue_accumulator.cpp",
        momoku_root / "src" / "nnue" / "weights.cpp",
        momoku_root / "src" / "nnue" / "weight_stream.cpp",
        momoku_root / "src" / "nnue" / "backends" / "backend_avx2.cpp",
    ]
    cmd = [
        "g++", "-O3", "-DNDEBUG", "-std=c++20",
        "-msse4.1", "-mavx2", "-mfma", "-ffp-contract=off", "-pthread",
        "-DNOMINMAX", "-DUSE_AVX2", "-DUSE_SSE",
        f"-I{momoku_root / 'src'}",
        f"-I{momoku_root / 'third_party' / 'lz4' / 'include'}",
        str(src_cpp),
        *[str(p) for p in nnue_srcs],
        str(lz4_a),
        "-o", str(out_bin),
    ]
    return nnue_srcs, cmd


def ensure_batch_eval_binary(engine_path: Path, cache_dir: Path) -> Path:
    """Compile datagen/nnue_batch_eval.cpp against Momoku's NNUE + AVX2 backend sources (cached by SHA-256)."""
    src_cpp = REPO_ROOT / "datagen" / "nnue_batch_eval.cpp"
    if not src_cpp.is_file():
        raise FileNotFoundError(f"Missing evaluator source: {src_cpp}")
    momoku_root, lz4_a = _find_momoku_root_from_engine(engine_path)
    nnue_srcs, _ = _build_eval_compile_cmd(momoku_root, lz4_a, src_cpp, cache_dir / "placeholder")
    for p in nnue_srcs:
        if not p.is_file():
            raise FileNotFoundError(f"Missing Momoku NNUE source required for linking: {p}")

    h = hashlib.sha256()
    for p in [src_cpp, *nnue_srcs, lz4_a]:
        h.update(sha256_file(p).encode("ascii"))
    tag = h.hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_bin = cache_dir / f"nnue_batch_eval_{tag}"
    if out_bin.is_file():
        return out_bin

    tmp_bin = cache_dir / f".nnue_batch_eval_{tag}.{os.getpid()}.tmp"
    _, cmd = _build_eval_compile_cmd(momoku_root, lz4_a, src_cpp, tmp_bin)
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(f"Failed compiling nnue_batch_eval:\n{proc.stderr}")
    os.replace(tmp_bin, out_bin)
    return out_bin


class SubprocessBatchEvaluator:
    """Persistent binary stdin/stdout session against `nnue_batch_eval`."""

    def __init__(
        self,
        eval_bin: Path,
        weight_path: Path,
        threads: int = 16,
        *,
        with_policy: bool = False,
        with_policy_lse: bool = False,
    ):
        self.with_policy_lse = bool(with_policy_lse)
        self.with_policy = bool(with_policy) or self.with_policy_lse
        cmd = [str(eval_bin), "--weight", str(weight_path), "--threads", str(max(1, int(threads)))]
        if self.with_policy_lse:
            cmd.append("--with-policy-lse")
        elif self.with_policy:
            cmd.append("--with-policy")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def __call__(self, packed_own_opp: np.ndarray) -> np.ndarray | tuple[np.ndarray, ...]:
        arr = np.ascontiguousarray(packed_own_opp, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[1:] != (2, PACKED_BYTES):
            raise ValueError(f"Expected (N, 2, {PACKED_BYTES}) uint8, got {arr.shape}")
        n = int(arr.shape[0])
        if n == 0:
            empty_w = np.zeros((0, 3), dtype=np.float32)
            if self.with_policy_lse:
                return empty_w, np.zeros((0, HW), dtype=np.float32), np.zeros((0,), dtype=np.float32)
            return (empty_w, np.zeros((0, HW), dtype=np.float32)) if self.with_policy else empty_w
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(struct.pack("<I", n))
        self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()
        stride = (3 + HW + 1) if self.with_policy_lse else ((3 + HW) if self.with_policy else 3)
        need = n * stride * 4
        chunks: list[bytes] = []
        got = 0
        while got < need:
            buf = self.proc.stdout.read(need - got)
            if not buf:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"nnue_batch_eval exited early ({got}/{need} bytes): {err}")
            chunks.append(buf)
            got += len(buf)
        mat = np.frombuffer(b"".join(chunks), dtype=np.float32).reshape(n, stride)
        if self.with_policy_lse:
            return mat[:, :3].copy(), mat[:, 3 : 3 + HW].copy(), mat[:, 3 + HW].copy()
        if self.with_policy:
            return mat[:, :3].copy(), mat[:, 3:].copy()
        return mat.copy()

    def close(self) -> None:
        try:
            if self.proc.stdin:
                try:
                    self.proc.stdin.write(struct.pack("<I", 0))
                    self.proc.stdin.flush()
                except OSError:
                    pass
                self.proc.stdin.close()
            rc = self.proc.wait(timeout=30)
            if rc != 0:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"nnue_batch_eval exited with rc={rc}: {err}")
        finally:
            if self.proc.poll() is None:
                self.proc.kill()


def _reconstruct_alternating_moves(own_packed: np.ndarray, opp_packed: np.ndarray) -> list[str] | None:
    """Reconstruct a valid alternating B/W move list from STM-centric (own, opp) packed planes."""
    own_bits = np.unpackbits(own_packed, bitorder="big")[:HW]
    opp_bits = np.unpackbits(opp_packed, bitorder="big")[:HW]
    own_cells = np.flatnonzero(own_bits).tolist()
    opp_cells = np.flatnonzero(opp_bits).tolist()
    diff = len(own_cells) - len(opp_cells)
    if diff == 0:
        b_cells, w_cells = own_cells, opp_cells
    elif diff == -1:
        b_cells, w_cells = opp_cells, own_cells
    else:
        return None
    moves: list[str] = []
    for i in range(len(b_cells)):
        c_b = b_cells[i]
        moves.append(f"{c_b % BOARD_SIZE},{c_b // BOARD_SIZE}")
        if i < len(w_cells):
            c_w = w_cells[i]
            moves.append(f"{c_w % BOARD_SIZE},{c_w // BOARD_SIZE}")
    return moves


def crosscheck_with_momoku_uci(
    engine_path: Path,
    weight_path: Path,
    sample_boards: np.ndarray,
    sample_wlds: np.ndarray,
    *,
    sample_policies: np.ndarray | None = None,
    require_even: bool = False,
    require_odd: bool = False,
    max_abs_tol: float = 0.0025,
) -> dict[str, Any]:
    """Verify batch WLD (and optional Policy) predictions against Momoku UCI `eval` (+ `policy`)."""
    n = len(sample_boards)
    if n == 0:
        raise ValueError("Cannot cross-check 0 positions")
    if sample_policies is not None and sample_policies.shape != (n, HW):
        raise ValueError(f"sample_policies shape {sample_policies.shape} != {(n, HW)}")
    proc = subprocess.Popen(
        [str(engine_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    assert proc.stdin is not None and proc.stdout is not None
    checked = 0
    even_checked = 0
    odd_checked = 0
    max_abs_diff = 0.0
    policy_max_abs_diff = 0.0
    policy_checked = 0
    try:
        proc.stdin.write(f"uci\nsetoption name NNUEFile value {weight_path}\nisready\n")
        proc.stdin.flush()
        for ln in proc.stdout:
            if ln.strip() == "readyok":
                break
        else:
            raise RuntimeError("Momoku engine never replied readyok during cross-check")

        for i in range(n):
            moves = _reconstruct_alternating_moves(sample_boards[i, 0], sample_boards[i, 1])
            if not moves:
                continue
            if sample_policies is not None:
                proc.stdin.write(f"position startpos moves {' '.join(moves)}\neval\npolicy\n")
            else:
                proc.stdin.write(f"position startpos moves {' '.join(moves)}\neval\n")
            proc.stdin.flush()
            m = None
            for ln in proc.stdout:
                m = _EVAL_LINE_RE.match(ln.strip())
                if m:
                    break
            if not m or m.group(5) != "1":
                raise RuntimeError(f"Momoku UCI eval failed or NNUE inactive at sample {i}")
            # Momoku prints WDL = (win, draw, loss) in permille; KataGo/Mix9s channel order is [W, L, D]!
            w_uci = int(m.group(2)) / 1000.0
            d_uci = int(m.group(3)) / 1000.0
            l_uci = int(m.group(4)) / 1000.0
            uci_wld = np.array([w_uci, l_uci, d_uci], dtype=np.float64)
            diff = float(np.max(np.abs(sample_wlds[i].astype(np.float64) - uci_wld)))
            if diff > max_abs_diff:
                max_abs_diff = diff

            if sample_policies is not None:
                pol_line = None
                for ln in proc.stdout:
                    s = ln.strip()
                    if s.startswith("info policy "):
                        pol_line = s
                        break
                if pol_line is None:
                    raise RuntimeError(f"Momoku UCI policy returned no output at sample {i}")
                parts = pol_line.split()
                if len(parts) < 5 or parts[2] != "nnue" or parts[3] != "1":
                    raise RuntimeError(f"Momoku UCI policy failed or NNUE inactive at sample {i}: {pol_line!r}")
                batch_pol = sample_policies[i].astype(np.float64)
                seen_cells: set[int] = set()
                min_seen_p = 1.0
                for tok in parts[4:]:
                    if ":" not in tok:
                        continue
                    coord_s, pm_s = tok.split(":", 1)
                    xs, ys = coord_s.split(",", 1)
                    cell = int(ys) * BOARD_SIZE + int(xs)
                    if cell < 0 or cell >= HW:
                        raise RuntimeError(f"Momoku UCI policy returned out-of-range cell {coord_s!r} at sample {i}")
                    seen_cells.add(cell)
                    p_uci = int(pm_s) / 1000.0
                    if p_uci < min_seen_p:
                        min_seen_p = p_uci
                    pdiff = abs(float(batch_pol[cell]) - p_uci)
                    if pdiff > policy_max_abs_diff:
                        policy_max_abs_diff = pdiff
                if not seen_cells:
                    raise RuntimeError(f"Momoku UCI policy emitted 0 moves at sample {i}: {pol_line!r}")
                # Check omitted moves against Momoku's exact truncation rule (top-48 or pm < 1):
                rem_mask = np.ones(HW, dtype=bool)
                for c in seen_cells:
                    rem_mask[c] = False
                if np.any(rem_mask):
                    unseen_max = float(batch_pol[rem_mask].max())
                    unseen_bound = min_seen_p if len(seen_cells) >= 48 else 0.0
                    excess = max(0.0, unseen_max - unseen_bound)
                    if excess > policy_max_abs_diff:
                        policy_max_abs_diff = excess
                policy_checked += 1

            checked += 1
            if len(moves) % 2 == 0:
                even_checked += 1
            else:
                odd_checked += 1
        proc.stdin.write("quit\n")
        proc.stdin.flush()
        proc.wait(timeout=15)
    finally:
        if proc.poll() is None:
            proc.kill()

    if checked == 0:
        raise RuntimeError("Cross-check evaluated 0 legal positions")
    if require_even and even_checked == 0:
        raise RuntimeError("Cross-check failed to cover any even-ply (Black-to-move) positions")
    if require_odd and odd_checked == 0:
        raise RuntimeError("Cross-check failed to cover any odd-ply (White-to-move) positions")
    if max_abs_diff > max_abs_tol:
        raise RuntimeError(
            f"NNUE batch vs Momoku UCI eval cross-check FAILED: max_abs_diff={max_abs_diff:.6f} > tol={max_abs_tol} "
            f"(checked={checked}, even={even_checked}, odd={odd_checked})"
        )
    if sample_policies is not None:
        if policy_checked != checked:
            raise RuntimeError(f"Policy cross-check count mismatch: {policy_checked} != {checked}")
        if policy_max_abs_diff > max_abs_tol:
            raise RuntimeError(
                f"NNUE batch vs Momoku UCI policy cross-check FAILED: "
                f"policy_max_abs_diff={policy_max_abs_diff:.6f} > tol={max_abs_tol} "
                f"(checked={policy_checked}, even={even_checked}, odd={odd_checked})"
            )
    out: dict[str, Any] = {
        "checked": checked,
        "even_ply_checked": even_checked,
        "odd_ply_checked": odd_checked,
        "max_abs_diff": round(max_abs_diff, 6),
        "tol": max_abs_tol,
        "pass": True,
    }
    if sample_policies is not None:
        out["policy_checked"] = policy_checked
        out["policy_max_abs_diff"] = round(policy_max_abs_diff, 6)
        out["policy_pass"] = True
    return out


def _preflight_dst_dir(dst_dir: Path, shard_prefix: str, overwrite: bool) -> None:
    """Reject foreign or differently prefixed .npz shards in dst_dir (prevents stale orphan shards)."""
    if not dst_dir.exists():
        return
    if not dst_dir.is_dir():
        raise ValueError(f"Destination path exists and is not a directory: {dst_dir}")
    all_npzs = sorted(p for p in dst_dir.rglob("*.npz") if p.is_file())
    if not overwrite:
        non_lock = [p for p in dst_dir.iterdir() if p.name != BUILD_LOCK_FILENAME]
        if non_lock:
            raise FileExistsError(f"Destination dataset directory already non-empty (pass --overwrite): {dst_dir}")
        return
    managed = set(_managed_top_level_shards(dst_dir, shard_prefix))
    unmanaged = [p for p in all_npzs if p not in managed]
    if unmanaged:
        raise DatasetAuditError(
            f"Refusing --overwrite on {dst_dir}: found {len(unmanaged)} unmanaged or foreign-prefix .npz file(s) "
            f"(e.g. {unmanaged[0].name}); clean directory or match shard_prefix={shard_prefix!r}"
        )


def relabel_dataset_values(
    *,
    src_dataset: Path,
    dst_dataset: Path,
    weight_path: Path,
    beta: float,
    policy_beta: float = 0.0,
    save_policy_lse: bool = False,
    shard_prefix: str,
    evaluator: Callable[[np.ndarray], Any],
    engine_path: Path | None,
    crosscheck_samples: int = 200,
    compress_level: int = 1,
    overwrite: bool = False,
    audit_workers: int = 1,
) -> dict[str, Any]:
    t0 = time.time()
    src_dir = Path(src_dataset).resolve()
    dst_dir = Path(dst_dataset).resolve()
    wp = Path(weight_path).resolve()
    beta_f, pol_beta_f = _validate_beta(beta, policy_beta=policy_beta)
    use_policy = pol_beta_f > 0.0
    if not isinstance(save_policy_lse, bool):
        raise ValueError(f"save_policy_lse must be bool, got {save_policy_lse!r}")
    if save_policy_lse and not use_policy:
        raise ValueError("save_policy_lse=True requires policy_beta > 0")
    if not shard_prefix or not re.fullmatch(r"[A-Za-z0-9._-]+", shard_prefix):
        raise ValueError(f"Invalid shard_prefix: {shard_prefix!r}")
    if crosscheck_samples < 1:
        raise ValueError(f"crosscheck_samples must be >= 1 (mandatory UCI cross-check), got {crosscheck_samples!r}")
    if engine_path is None:
        raise ValueError("engine_path is required for mandatory Momoku UCI eval cross-check")
    _check_non_overlapping(src_dir, dst_dir)
    if not wp.is_file():
        raise FileNotFoundError(f"Weight file not found: {wp}")

    # Fail-closed full source audit including per-shard SHA-256 verification (R1-03)
    src_audit_errors = validate_dataset_audit(src_dir, verify_hashes=True)
    if src_audit_errors:
        raise DatasetAuditError(
            f"Source dataset audit verification failed for {src_dir}:\n  - " + "\n  - ".join(src_audit_errors)
        )
    src_mf_p = src_dir / MANIFEST_FILENAME
    src_aud_p = src_dir / AUDIT_FILENAME
    if not src_mf_p.is_file() or not src_aud_p.is_file():
        raise FileNotFoundError(f"Source dataset missing manifest.json or audit.json: {src_dir}")
    src_mf = json.loads(src_mf_p.read_text(encoding="utf-8"))
    src_aud = json.loads(src_aud_p.read_text(encoding="utf-8"))
    if src_mf.get("audit_pass") is not True or src_aud.get("pass") is not True:
        raise DatasetAuditError(f"Source dataset is not audit_pass=True: {src_dir}")
    src_bid = str(src_mf.get("build_id") or "")
    if not src_bid or src_bid != str(src_aud.get("build_id") or ""):
        raise DatasetAuditError(f"Source manifest/audit build_id mismatch in {src_dir}")
    expected_total = int(src_aud.get("total_rows") or 0)
    if expected_total <= 0 or expected_total != int(src_mf.get("total_written") or 0):
        raise DatasetAuditError(f"Source manifest/audit row count mismatch in {src_dir}")

    src_shas = src_aud.get("shard_sha256s") or {}
    if not isinstance(src_shas, dict) or not src_shas:
        raise DatasetAuditError(f"Source audit.json missing shard_sha256s: {src_aud_p}")
    src_shards = [src_dir / name for name in sorted(src_shas.keys())]

    weight_sha = sha256_file(wp)
    src_mf_sha = sha256_file(src_mf_p)
    src_aud_sha = sha256_file(src_aud_p)
    src_cfg = src_mf.get("config") or {}
    policy_sum = int(src_cfg.get("policy_sum", 30000))
    require_parity = src_cfg.get("mcts_parity_policy") != "allow_legacy"

    build_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + hashlib.sha256(
        f"{src_bid}:{wp}:{beta_f}:{pol_beta_f}:{save_policy_lse}:{time.time_ns()}".encode("utf-8")
    ).hexdigest()[:8]

    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    with _build_lock(dst_dir):
        _preflight_dst_dir(dst_dir, shard_prefix, overwrite)
        stage_dir = dst_dir.parent / f".stage_valrelabel_{build_id}"
        stage_dir.mkdir(parents=True, exist_ok=False)

        old_wld_sum = np.zeros(3, dtype=np.float64)
        nnue_wld_sum = np.zeros(3, dtype=np.float64)
        new_wld_sum = np.zeros(3, dtype=np.float64)
        old_top1_sum = 0.0
        nnue_top1_sum = 0.0
        new_top1_sum = 0.0
        lse_sum = 0.0
        lse_sq_sum = 0.0
        lse_min = float("inf")
        lse_max = float("-inf")
        total_rows = 0
        new_shard_shas: dict[str, str] = {}

        # Balanced across-shard UCI cross-check reservoir (guarantees even-ply & odd-ply coverage, R1-05)
        even_target = max(1, crosscheck_samples // 2)
        odd_target = max(1, crosscheck_samples - even_target)
        cc_even_b: list[np.ndarray] = []
        cc_even_w: list[np.ndarray] = []
        cc_even_p: list[np.ndarray] = []
        cc_odd_b: list[np.ndarray] = []
        cc_odd_w: list[np.ndarray] = []
        cc_odd_p: list[np.ndarray] = []
        saw_even = False
        saw_odd = False

        try:
            for idx, sp in enumerate(src_shards):
                with np.load(sp) as z:
                    bn = z["binaryInputNCHWPacked"].copy()
                    gi = z["globalInputNC"].copy()
                    gt = z["globalTargetsNC"].copy()
                    pt = z["policyTargetsNCMove"].copy()
                n = int(bn.shape[0])
                if n == 0:
                    continue
                own_opp = bn[:, 1:3, :]
                ev_out = evaluator(own_opp)
                nnue_pol: np.ndarray | None = None
                nnue_lse: np.ndarray | None = None
                if save_policy_lse:
                    if not isinstance(ev_out, tuple) or len(ev_out) != 3:
                        raise RuntimeError("save_policy_lse=True requires evaluator to return (wld, policy, policy_lse) 3-tuple")
                    nnue_wld = np.asarray(ev_out[0], dtype=np.float32)
                    nnue_pol = np.asarray(ev_out[1], dtype=np.float32)
                    nnue_lse = np.asarray(ev_out[2], dtype=np.float32)
                elif use_policy:
                    if not isinstance(ev_out, tuple) or len(ev_out) not in (2, 3):
                        raise RuntimeError("policy_beta > 0 requires evaluator to return (wld, policy) tuple")
                    nnue_wld = np.asarray(ev_out[0], dtype=np.float32)
                    nnue_pol = np.asarray(ev_out[1], dtype=np.float32)
                else:
                    nnue_wld = np.asarray(ev_out[0] if isinstance(ev_out, tuple) else ev_out, dtype=np.float32)
                if nnue_wld.shape != (n, 3):
                    raise RuntimeError(f"Evaluator returned shape {nnue_wld.shape}, expected {(n, 3)}")
                if not np.all(np.isfinite(nnue_wld)) or np.any(nnue_wld < -1e-6):
                    raise RuntimeError(f"Evaluator returned non-finite or negative WLD in {sp.name}")
                nnue_wld = np.clip(nnue_wld, 0.0, 1.0)
                nnue_sums = nnue_wld.sum(axis=1, keepdims=True)
                if np.any(nnue_sums < 0.99) or np.any(nnue_sums > 1.01):
                    raise RuntimeError(f"Evaluator WLD row sum out of [0.99, 1.01] in {sp.name}")
                nnue_wld /= nnue_sums

                unp: np.ndarray | None = None
                if use_policy:
                    assert nnue_pol is not None
                    if nnue_pol.shape != (n, HW):
                        raise RuntimeError(f"Evaluator returned policy shape {nnue_pol.shape}, expected {(n, HW)}")
                    if not np.all(np.isfinite(nnue_pol)) or np.any(nnue_pol < -1e-6):
                        raise RuntimeError(f"Evaluator returned non-finite or negative policy in {sp.name}")
                    unp = np.unpackbits(own_opp, axis=2, bitorder="big")[:, :, :HW]
                    occ = (unp[:, 0, :] | unp[:, 1, :]) != 0
                    if np.any(nnue_pol[occ] > 1e-5):
                        raise RuntimeError(f"Evaluator assigned non-zero policy probability to occupied cell in {sp.name}")
                    nnue_pol = np.where(occ, 0.0, np.clip(nnue_pol, 0.0, 1.0)).astype(np.float32)
                    pol_sums = nnue_pol.sum(axis=1, keepdims=True)
                    if np.any(pol_sums < 0.99) or np.any(pol_sums > 1.01):
                        raise RuntimeError(f"Evaluator policy row sum out of [0.99, 1.01] in {sp.name}")
                    nnue_pol /= pol_sums
                    if save_policy_lse:
                        assert nnue_lse is not None
                        if nnue_lse.shape != (n,):
                            raise RuntimeError(f"Evaluator returned policy_lse shape {nnue_lse.shape}, expected {(n,)}")
                        if not np.all(np.isfinite(nnue_lse)):
                            raise RuntimeError(f"Evaluator returned non-finite policy_lse in {sp.name}")
                        if np.any((nnue_lse < -50.0) | (nnue_lse > 50.0)):
                            raise RuntimeError(
                                f"Evaluator returned out-of-range policy_lse [{float(nnue_lse.min()):.3f}, "
                                f"{float(nnue_lse.max()):.3f}] in {sp.name}"
                            )
                        lse_f64 = nnue_lse.astype(np.float64)
                        lse_sum += float(lse_f64.sum())
                        lse_sq_sum += float(np.square(lse_f64).sum())
                        lse_min = min(lse_min, float(lse_f64.min()))
                        lse_max = max(lse_max, float(lse_f64.max()))

                # Collect balanced even-ply and odd-ply samples across shards for UCI cross-check
                if len(cc_even_b) < even_target or len(cc_odd_b) < odd_target:
                    if unp is None:
                        unp = np.unpackbits(own_opp, axis=2, bitorder="big")[:, :, :HW]
                    own_cnt = unp[:, 0, :].sum(axis=1)
                    opp_cnt = unp[:, 1, :].sum(axis=1)
                    plys = own_cnt + opp_cnt
                    even_idx = np.flatnonzero((plys > 0) & (own_cnt == opp_cnt))
                    odd_idx = np.flatnonzero((plys > 0) & (own_cnt + 1 == opp_cnt))
                    if len(even_idx) > 0:
                        saw_even = True
                        need_e = even_target - len(cc_even_b)
                        if need_e > 0:
                            step = max(1, len(even_idx) // need_e)
                            for r_i in even_idx[::step][:need_e]:
                                cc_even_b.append(own_opp[int(r_i)].copy())
                                cc_even_w.append(nnue_wld[int(r_i)].copy())
                                if use_policy:
                                    assert nnue_pol is not None
                                    cc_even_p.append(nnue_pol[int(r_i)].copy())
                    if len(odd_idx) > 0:
                        saw_odd = True
                        need_o = odd_target - len(cc_odd_b)
                        if need_o > 0:
                            step = max(1, len(odd_idx) // need_o)
                            for r_i in odd_idx[::step][:need_o]:
                                cc_odd_b.append(own_opp[int(r_i)].copy())
                                cc_odd_w.append(nnue_wld[int(r_i)].copy())
                                if use_policy:
                                    assert nnue_pol is not None
                                    cc_odd_p.append(nnue_pol[int(r_i)].copy())

                # Copy old_wld BEFORE in-place overwrite of gt[:, slot:slot+3] (R1-06)
                old_wld = gt[:, 0:3].astype(np.float32, copy=True)
                if beta_f > 0.0:
                    new_wld = ((1.0 - beta_f) * old_wld + beta_f * nnue_wld).astype(np.float32)
                    new_wld /= np.maximum(new_wld.sum(axis=1, keepdims=True), 1e-12)
                    for slot in TD_VALUE_SLOTS:
                        gt[:, slot : slot + 3] = new_wld
                else:
                    new_wld = old_wld

                if use_policy:
                    assert nnue_pol is not None and unp is not None
                    occ = (unp[:, 0, :] | unp[:, 1, :]) != 0
                    old_pol = pt[:, 0, :HW].astype(np.float32, copy=True)
                    old_pol /= np.maximum(old_pol.sum(axis=1, keepdims=True), 1e-12)
                    if pol_beta_f >= 1.0:
                        new_pol = nnue_pol
                    else:
                        new_pol = ((1.0 - pol_beta_f) * old_pol + pol_beta_f * nnue_pol).astype(np.float32)
                    qpol, keep_mask = quantize_policy_largest_remainder_batch(new_pol, occ, target_sum=policy_sum)
                    if not bool(keep_mask.all()):
                        bad_n = int((~keep_mask).sum())
                        raise DatasetAuditError(f"Policy quantization rejected {bad_n} row(s) in {sp.name}")
                    pt[:, 0, :HW] = qpol
                    pt[:, 0, HW] = 0
                    old_top1_sum += float(old_pol.max(axis=1).sum())
                    nnue_top1_sum += float(nnue_pol.max(axis=1).sum())
                    new_top1_sum += float((qpol.astype(np.float64) / float(policy_sum)).max(axis=1).sum())

                old_wld_sum += old_wld.astype(np.float64).sum(axis=0)
                nnue_wld_sum += nnue_wld.astype(np.float64).sum(axis=0)
                new_wld_sum += new_wld.astype(np.float64).sum(axis=0)
                total_rows += n

                out_name = f"{shard_prefix}_{idx:04d}.npz"
                out_path = stage_dir / out_name
                out_arrays: dict[str, np.ndarray] = {
                    "binaryInputNCHWPacked": bn,
                    "globalInputNC": gi,
                    "globalTargetsNC": gt,
                    "policyTargetsNCMove": pt,
                }
                if save_policy_lse:
                    assert nnue_lse is not None
                    out_arrays["policyLseN"] = np.ascontiguousarray(nnue_lse, dtype=np.float32)
                _save_npz_fast(
                    out_path,
                    out_arrays,
                    compress_level,
                )
                new_shard_shas[out_name] = sha256_file(out_path)

            if total_rows != expected_total:
                raise DatasetAuditError(f"Row count mismatch: relabeled {total_rows} != source {expected_total}")

            # Mandatory Momoku UCI eval (+ policy when policy_beta > 0) cross-check (R1-05)
            sb_list = cc_even_b + cc_odd_b
            sw_list = cc_even_w + cc_odd_w
            sp_arr = np.stack(cc_even_p + cc_odd_p, axis=0) if use_policy else None
            if not sb_list:
                raise DatasetAuditError("Could not sample any legal non-empty positions for Momoku UCI cross-check")
            crosscheck_res = crosscheck_with_momoku_uci(
                Path(engine_path),
                wp,
                np.stack(sb_list, axis=0),
                np.stack(sw_list, axis=0),
                sample_policies=sp_arr,
                require_even=saw_even,
                require_odd=saw_odd,
            )

            # Independent reload-from-disk audit BEFORE publishing (R1-03)
            d4_keep_prob = min(1.0, 500_000.0 / float(max(total_rows, 1)))
            d4_mode = "exact" if d4_keep_prob >= 1.0 else "sampled"
            audit_payload = audit_dataset_from_disk(
                stage_dir,
                expected_total_rows=expected_total,
                max_row_deficit=0,
                policy_sum=policy_sum,
                exclude_keys=None,
                expected_shard_sha256s=new_shard_shas,
                require_valid_stone_parity=require_parity,
                require_policy_lse=save_policy_lse,
                workers=max(1, int(audit_workers)),
                collect_profile_chunks=True,
                profile_d4_keep_prob=d4_keep_prob,
                profile_seed=int(src_cfg.get("seed", 42)),
            )
            audit_profile_chunks = audit_payload.pop("_profile_chunks", None)
            if not audit_payload["pass"]:
                raise DatasetAuditError(
                    "Staged reload-from-disk audit FAILED on relabeled dataset (existing output left untouched):\n  - "
                    + "\n  - ".join(audit_payload["violations"])
                )

            new_mean_wld = [round(float(x / total_rows), 5) for x in new_wld_sum]
            old_mean_wld = [round(float(x / total_rows), 5) for x in old_wld_sum]
            nnue_mean_wld = [round(float(x / total_rows), 5) for x in nnue_wld_sum]

            relabel_meta: dict[str, Any] = {
                "diagnostic_only": True,
                "source_dataset_dir": str(src_dir),
                "source_dataset_build_id": src_bid,
                "source_manifest_sha256": src_mf_sha,
                "source_audit_sha256": src_aud_sha,
                "weight_path": str(wp),
                "weight_name": wp.name,
                "weight_sha256": weight_sha,
                "beta": beta_f,
                "policy_beta": pol_beta_f,
                "save_policy_lse": save_policy_lse,
                "td_value_slots": list(TD_VALUE_SLOTS),
                "old_mean_wld": old_mean_wld,
                "nnue_mean_wld": nnue_mean_wld,
                "new_mean_wld": new_mean_wld,
                "crosscheck": crosscheck_res,
            }
            if use_policy:
                relabel_meta["old_mean_top1"] = round(float(old_top1_sum / total_rows), 5)
                relabel_meta["nnue_mean_top1"] = round(float(nnue_top1_sum / total_rows), 5)
                relabel_meta["new_mean_top1"] = round(float(new_top1_sum / total_rows), 5)
            if save_policy_lse:
                lse_mean = lse_sum / total_rows
                lse_var = max(0.0, (lse_sq_sum / total_rows) - lse_mean * lse_mean)
                relabel_meta["policy_lse_mean"] = round(float(lse_mean), 5)
                relabel_meta["policy_lse_std"] = round(float(math.sqrt(lse_var)), 5)
                relabel_meta["policy_lse_min"] = round(float(lse_min), 5)
                relabel_meta["policy_lse_max"] = round(float(lse_max), 5)

            audit_payload["build_id"] = build_id
            audit_payload["value_relabel"] = relabel_meta

            new_cfg = json.loads(json.dumps(src_cfg))
            new_cfg["output_dir"] = str(dst_dir)
            new_cfg["shard_prefix"] = shard_prefix

            manifest_payload = {
                "schema_version": 1,
                "build_id": build_id,
                "config": new_cfg,
                "pool_lineage": src_mf.get("pool_lineage"),
                "mcts": src_mf.get("mcts"),
                "ab": src_mf.get("ab"),
                "value_relabel": relabel_meta,
                "audit_pass": True,
                "total_written": int(audit_payload["total_rows"]),
                "num_shards": int(audit_payload["num_shards"]),
                "ply_bands": audit_payload.get("ply_bands"),
                "mean_wld": audit_payload.get("mean_wld"),
                "elapsed_total_s": round(time.time() - t0, 2),
            }

            assert audit_profile_chunks is not None
            profile_payload = finalize_npz_results(
                audit_profile_chunks,
                name=dst_dir.name,
                dataset_dir=str(dst_dir),
                num_shards=int(audit_payload["num_shards"]),
                shards_discovered=int(audit_payload["num_shards"]),
                is_partial=False,
                d4_mode=d4_mode,
                elapsed_s=round(time.time() - t0, 2),
            )
            profile_payload.setdefault("provenance", {})["value_relabel"] = relabel_meta

            # Transactional same-FS publish with full rollback on error (R1-02)
            _publish_staged_with_rollback(
                stage_dir,
                dst_dir,
                build_id=build_id,
                shard_prefix=shard_prefix,
                expected_shas=new_shard_shas,
                audit_payload=audit_payload,
                manifest_payload=manifest_payload,
                overwrite=overwrite,
                allow_hardlink=True,
                profile_payload=profile_payload,
            )
            return manifest_payload
        finally:
            shutil.rmtree(stage_dir, ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline Mix9sVQ static Value (+ optional Policy) relabeler")
    ap.add_argument("--src-dataset", required=True)
    ap.add_argument("--dst-dataset", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--policy-beta", type=float, default=0.0)
    ap.add_argument("--save-policy-lse", action="store_true")
    ap.add_argument("--shard-prefix", required=True)
    ap.add_argument("--engine", required=True, help="Momoku binary for mandatory UCI eval (+ policy) cross-check (& auto-building evaluator)")
    ap.add_argument("--eval-bin", default="", help="Optional precompiled nnue_batch_eval binary")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--crosscheck-samples", type=int, default=200)
    ap.add_argument("--compress-level", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    _, pol_beta_f = _validate_beta(args.beta, policy_beta=args.policy_beta)
    if args.save_policy_lse and pol_beta_f <= 0.0:
        raise ValueError("--save-policy-lse requires --policy-beta > 0")
    engine_p = Path(args.engine).resolve()
    if args.eval_bin:
        eval_bin = Path(args.eval_bin).resolve()
    else:
        eval_bin = ensure_batch_eval_binary(engine_p, Path(args.dst_dataset).resolve().parent / ".cache_nnue_batch_eval")

    ev = SubprocessBatchEvaluator(
        eval_bin,
        Path(args.weight).resolve(),
        threads=args.threads,
        with_policy=(pol_beta_f > 0.0),
        with_policy_lse=bool(args.save_policy_lse),
    )
    try:
        mf = relabel_dataset_values(
            src_dataset=Path(args.src_dataset),
            dst_dataset=Path(args.dst_dataset),
            weight_path=Path(args.weight),
            beta=args.beta,
            policy_beta=pol_beta_f,
            save_policy_lse=bool(args.save_policy_lse),
            shard_prefix=args.shard_prefix,
            evaluator=ev,
            engine_path=engine_p,
            crosscheck_samples=args.crosscheck_samples,
            compress_level=args.compress_level,
            overwrite=args.overwrite,
            audit_workers=min(8, max(1, int(args.threads))),
        )
    finally:
        ev.close()
    vr_meta = mf["value_relabel"]
    pol_info = (
        f" old_top1={vr_meta.get('old_mean_top1')} -> new_top1={vr_meta.get('new_mean_top1')}"
        if pol_beta_f > 0.0
        else ""
    )
    print(
        f"VALUE_RELABEL_DONE: build_id={mf['build_id']} rows={mf['total_written']} "
        f"old_wld={vr_meta['old_mean_wld']} -> new_wld={vr_meta['new_mean_wld']}{pol_info} "
        f"crosscheck={vr_meta['crosscheck']} elapsed={mf['elapsed_total_s']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
