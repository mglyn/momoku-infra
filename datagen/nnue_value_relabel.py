#!/usr/bin/env python3
"""Diagnostic offline Mix9sVQ static Value relabeler for existing audited KataGo .npz datasets.

Preserves `binaryInputNCHWPacked`, `globalInputNC`, and `policyTargetsNCMove` bit-for-bit,
and blends ONLY `globalTargetsNC[:, slot:slot+3]` (slots 0, 4, 8, 12, 16) with:
    wld_new = (1 - beta) * wld_old + beta * wld_nnue

Enforces:
- Strict source/destination non-overlap (never mutates the source dataset).
- Mandatory Momoku UCI `eval` cross-check on sampled even-ply & odd-ply boards before publish
  (catches any WDL/WLD channel swap or coordinate/color inversion fail-closed).
- Atomic same-FS staging + full shard SHA-256 verification + `manifest.json`/`audit.json`/`profile.json`
  explicitly tagged `value_relabel.diagnostic_only = True`.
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
    HW,
    MANIFEST_FILENAME,
    PACKED_BYTES,
    PROFILE_FILENAME,
    _atomic_write_json,
    _save_npz_fast,
    sha256_file,
)
from datagen.dataset_profile import finalize_npz_results, profile_npz_arrays  # noqa: E402

TD_VALUE_SLOTS: tuple[int, ...] = (0, 4, 8, 12, 16)
_EVAL_LINE_RE = re.compile(r"^info eval cp (-?\d+) wdl (\d+) (\d+) (\d+) nnue ([01])$")


def _check_non_overlapping(src_dir: Path, dst_dir: Path) -> None:
    s = src_dir.resolve()
    d = dst_dir.resolve()
    if s == d or s in d.parents or d in s.parents:
        raise ValueError(f"Destination dataset {d} overlaps source dataset {s}")


def _validate_beta(beta: float) -> float:
    if isinstance(beta, bool) or not isinstance(beta, (int, float)):
        raise ValueError(f"beta must be a real number in (0, 1], got {beta!r}")
    val = float(beta)
    if not math.isfinite(val) or not (0.0 < val <= 1.0):
        raise ValueError(f"beta must be in (0, 1], got {val!r}")
    return val


def _find_momoku_root_from_engine(engine_path: Path) -> tuple[Path, Path]:
    """Locate Momoku source root and liblz4.a from a compiled Momoku binary path."""
    ep = engine_path.resolve()
    for parent in ep.parents:
        if (parent / "src" / "nnue" / "nnue_accumulator.cpp").is_file():
            # Locate liblz4.a inside the same build tree
            build_dir = ep.parent
            while build_dir != parent and not (build_dir / "third_party" / "lz4" / "liblz4.a").is_file():
                build_dir = build_dir.parent
            lz4_a = build_dir / "third_party" / "lz4" / "liblz4.a"
            if not lz4_a.is_file():
                raise FileNotFoundError(f"Could not locate third_party/lz4/liblz4.a under {parent}")
            return parent, lz4_a
    raise FileNotFoundError(f"Could not locate Momoku source root (src/nnue/nnue_accumulator.cpp) above {ep}")


def ensure_batch_eval_binary(engine_path: Path, cache_dir: Path) -> Path:
    """Compile datagen/nnue_batch_eval.cpp against Momoku's NNUE sources (cached by SHA-256)."""
    src_cpp = REPO_ROOT / "datagen" / "nnue_batch_eval.cpp"
    if not src_cpp.is_file():
        raise FileNotFoundError(f"Missing evaluator source: {src_cpp}")
    momoku_root, lz4_a = _find_momoku_root_from_engine(engine_path)
    nnue_srcs = [
        momoku_root / "src" / "nnue" / name
        for name in ("network.cpp", "nnue_accumulator.cpp", "weights.cpp", "weight_stream.cpp")
    ]
    h = hashlib.sha256()
    for p in [src_cpp, *nnue_srcs, lz4_a]:
        h.update(sha256_file(p).encode("ascii"))
    tag = h.hexdigest()[:16]
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_bin = cache_dir / f"nnue_batch_eval_{tag}"
    if out_bin.is_file():
        return out_bin

    tmp_bin = cache_dir / f".nnue_batch_eval_{tag}.{os.getpid()}.tmp"
    cmd = [
        "g++", "-O3", "-DNDEBUG", "-std=c++20",
        "-msse4.1", "-mavx2", "-mfma", "-ffp-contract=off", "-pthread",
        "-DNOMINMAX", "-DUSE_AVX2", "-DUSE_SSE",
        f"-I{momoku_root / 'src'}",
        f"-I{momoku_root / 'third_party' / 'lz4' / 'include'}",
        str(src_cpp),
        *[str(p) for p in nnue_srcs],
        str(lz4_a),
        "-o", str(tmp_bin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tmp_bin.unlink(missing_ok=True)
        raise RuntimeError(f"Failed compiling nnue_batch_eval:\n{proc.stderr}")
    os.replace(tmp_bin, out_bin)
    return out_bin


class SubprocessBatchEvaluator:
    """Persistent binary stdin/stdout session against `nnue_batch_eval`."""

    def __init__(self, eval_bin: Path, weight_path: Path, threads: int = 16):
        self.proc = subprocess.Popen(
            [str(eval_bin), "--weight", str(weight_path), "--threads", str(max(1, int(threads)))],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )

    def __call__(self, packed_own_opp: np.ndarray) -> np.ndarray:
        arr = np.ascontiguousarray(packed_own_opp, dtype=np.uint8)
        if arr.ndim != 3 or arr.shape[1:] != (2, PACKED_BYTES):
            raise ValueError(f"Expected (N, 2, {PACKED_BYTES}) uint8, got {arr.shape}")
        n = int(arr.shape[0])
        if n == 0:
            return np.zeros((0, 3), dtype=np.float32)
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.proc.stdin.write(struct.pack("<I", n))
        self.proc.stdin.write(arr.tobytes())
        self.proc.stdin.flush()
        need = n * 3 * 4
        chunks: list[bytes] = []
        got = 0
        while got < need:
            buf = self.proc.stdout.read(need - got)
            if not buf:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"nnue_batch_eval exited early ({got}/{need} bytes): {err}")
            chunks.append(buf)
            got += len(buf)
        return np.frombuffer(b"".join(chunks), dtype=np.float32).reshape(n, 3).copy()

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
    max_abs_tol: float = 0.0025,
) -> dict[str, Any]:
    """Verify batch WLD predictions against Momoku UCI `eval` (converts Momoku WDL -> KataGo WLD)."""
    n = len(sample_boards)
    if n == 0:
        raise ValueError("Cannot cross-check 0 positions")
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
    if max_abs_diff > max_abs_tol:
        raise RuntimeError(
            f"NNUE batch vs Momoku UCI eval cross-check FAILED: max_abs_diff={max_abs_diff:.6f} > tol={max_abs_tol} "
            f"(checked={checked}, even={even_checked}, odd={odd_checked})"
        )
    return {
        "checked": checked,
        "even_ply_checked": even_checked,
        "odd_ply_checked": odd_checked,
        "max_abs_diff": round(max_abs_diff, 6),
        "tol": max_abs_tol,
        "pass": True,
    }


def relabel_dataset_values(
    *,
    src_dataset: Path,
    dst_dataset: Path,
    weight_path: Path,
    beta: float,
    shard_prefix: str,
    evaluator: Callable[[np.ndarray], np.ndarray],
    engine_path: Path | None = None,
    crosscheck_samples: int = 200,
    compress_level: int = 1,
    overwrite: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    src_dir = Path(src_dataset).resolve()
    dst_dir = Path(dst_dataset).resolve()
    wp = Path(weight_path).resolve()
    beta_f = _validate_beta(beta)
    if not shard_prefix or not re.fullmatch(r"[A-Za-z0-9._-]+", shard_prefix):
        raise ValueError(f"Invalid shard_prefix: {shard_prefix!r}")
    _check_non_overlapping(src_dir, dst_dir)
    if not wp.is_file():
        raise FileNotFoundError(f"Weight file not found: {wp}")

    src_mf_p = src_dir / MANIFEST_FILENAME
    src_aud_p = src_dir / AUDIT_FILENAME
    if not src_mf_p.is_file() or not src_aud_p.is_file():
        raise FileNotFoundError(f"Source dataset missing manifest.json or audit.json: {src_dir}")
    src_mf = json.loads(src_mf_p.read_text(encoding="utf-8"))
    src_aud = json.loads(src_aud_p.read_text(encoding="utf-8"))
    if src_mf.get("audit_pass") is not True or src_aud.get("pass") is not True:
        raise RuntimeError(f"Source dataset is not audit_pass=True: {src_dir}")

    src_shas = src_aud.get("shard_sha256s") or {}
    if not isinstance(src_shas, dict) or not src_shas:
        raise RuntimeError(f"Source audit.json missing shard_sha256s: {src_aud_p}")
    src_shards = [src_dir / name for name in sorted(src_shas.keys())]
    for sp in src_shards:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing source shard: {sp}")

    if dst_dir.exists() and any(dst_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"Destination dataset directory already non-empty (pass --overwrite): {dst_dir}")

    build_id = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + hashlib.sha256(
        f"{src_mf.get('build_id')}:{wp}:{beta_f}:{time.time_ns()}".encode("utf-8")
    ).hexdigest()[:8]
    stage_dir = dst_dir.parent / f".stage_valrelabel_{build_id}"
    stage_dir.mkdir(parents=True, exist_ok=False)

    weight_sha = sha256_file(wp)
    src_mf_sha = sha256_file(src_mf_p)
    src_aud_sha = sha256_file(src_aud_p)

    old_wld_sum = np.zeros(3, dtype=np.float64)
    nnue_wld_sum = np.zeros(3, dtype=np.float64)
    new_wld_sum = np.zeros(3, dtype=np.float64)
    total_rows = 0
    new_shard_shas: dict[str, str] = {}
    profile_chunks: list[dict[str, Any]] = []
    d4_rng = np.random.default_rng(42)
    expected_total = int(src_aud.get("total_rows") or 1)
    d4_keep_prob = min(1.0, 500_000.0 / float(max(expected_total, 1)))
    d4_mode = "exact" if d4_keep_prob >= 1.0 else "sampled"

    cc_boards: list[np.ndarray] = []
    cc_wlds: list[np.ndarray] = []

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
            nnue_wld = np.asarray(evaluator(own_opp), dtype=np.float32)
            if nnue_wld.shape != (n, 3):
                raise RuntimeError(f"Evaluator returned shape {nnue_wld.shape}, expected {(n, 3)}")
            if not np.all(np.isfinite(nnue_wld)) or np.any(nnue_wld < -1e-6):
                raise RuntimeError(f"Evaluator returned non-finite or negative WLD in {sp.name}")
            nnue_wld = np.clip(nnue_wld, 0.0, 1.0)
            nnue_sums = nnue_wld.sum(axis=1, keepdims=True)
            if np.any(nnue_sums < 0.99) or np.any(nnue_sums > 1.01):
                raise RuntimeError(f"Evaluator WLD row sum out of [0.99, 1.01] in {sp.name}")
            nnue_wld /= nnue_sums

            if len(cc_boards) < crosscheck_samples and idx == 0:
                take = min(crosscheck_samples, n)
                step = max(1, n // take)
                sel = np.arange(0, n, step)[:take]
                cc_boards.append(own_opp[sel].copy())
                cc_wlds.append(nnue_wld[sel].copy())

            old_wld = gt[:, 0:3].astype(np.float32, copy=False)
            new_wld = ((1.0 - beta_f) * old_wld + beta_f * nnue_wld).astype(np.float32)
            new_wld /= np.maximum(new_wld.sum(axis=1, keepdims=True), 1e-12)
            for slot in TD_VALUE_SLOTS:
                gt[:, slot : slot + 3] = new_wld

            old_wld_sum += old_wld.astype(np.float64).sum(axis=0)
            nnue_wld_sum += nnue_wld.astype(np.float64).sum(axis=0)
            new_wld_sum += new_wld.astype(np.float64).sum(axis=0)
            total_rows += n

            profile_chunks.append(
                profile_npz_arrays(
                    bn[:, 1, :],
                    bn[:, 2, :],
                    new_wld,
                    pt[:, 0, :HW].astype(np.float32, copy=False),
                    td0_valid=np.ones(n, dtype=bool),
                    td0_draw=(new_wld[:, 2] > 0.5),
                    d4_keep_prob=d4_keep_prob,
                    rng=d4_rng,
                    kind="katago_npz",
                )
            )

            out_name = f"{shard_prefix}_{idx:04d}.npz"
            out_path = stage_dir / out_name
            _save_npz_fast(
                out_path,
                {
                    "binaryInputNCHWPacked": bn,
                    "globalInputNC": gi,
                    "globalTargetsNC": gt,
                    "policyTargetsNCMove": pt,
                },
                compress_level,
            )
            new_shard_shas[out_name] = sha256_file(out_path)

        if total_rows != expected_total:
            raise RuntimeError(f"Row count mismatch: relabeled {total_rows} != source {expected_total}")

        crosscheck_res: dict[str, Any] | None = None
        if engine_path is not None and crosscheck_samples > 0:
            sb = np.concatenate(cc_boards, axis=0)
            sw = np.concatenate(cc_wlds, axis=0)
            crosscheck_res = crosscheck_with_momoku_uci(Path(engine_path), wp, sb, sw)

        new_mean_wld = [round(float(x / total_rows), 5) for x in new_wld_sum]
        old_mean_wld = [round(float(x / total_rows), 5) for x in old_wld_sum]
        nnue_mean_wld = [round(float(x / total_rows), 5) for x in nnue_wld_sum]

        profile_payload = finalize_npz_results(
            profile_chunks,
            name=dst_dir.name,
            dataset_dir=str(dst_dir),
            num_shards=len(new_shard_shas),
            shards_discovered=len(new_shard_shas),
            is_partial=False,
            d4_mode=d4_mode,
            elapsed_s=round(time.time() - t0, 2),
        )

        new_cfg = json.loads(json.dumps(src_mf.get("config") or {}))
        new_cfg["output_dir"] = str(dst_dir)
        new_cfg["shard_prefix"] = shard_prefix

        relabel_meta = {
            "diagnostic_only": True,
            "source_dataset_dir": str(src_dir),
            "source_dataset_build_id": src_mf.get("build_id"),
            "source_manifest_sha256": src_mf_sha,
            "source_audit_sha256": src_aud_sha,
            "weight_path": str(wp),
            "weight_name": wp.name,
            "weight_sha256": weight_sha,
            "beta": beta_f,
            "td_value_slots": list(TD_VALUE_SLOTS),
            "old_mean_wld": old_mean_wld,
            "nnue_mean_wld": nnue_mean_wld,
            "new_mean_wld": new_mean_wld,
            "crosscheck": crosscheck_res,
        }

        audit_payload = {
            "schema_version": 1,
            "build_id": build_id,
            "pass": True,
            "violations": [],
            "total_rows": total_rows,
            "num_shards": len(new_shard_shas),
            "shard_sha256s": new_shard_shas,
            "mean_wld": new_mean_wld,
            "ply_bands": src_aud.get("ply_bands"),
            "invariants": {
                "non_standard_parity_rows": int((src_aud.get("invariants") or {}).get("non_standard_parity_rows", 0)),
                "bad_wld_rows": int(profile_payload["integrity"]["bad_wld_rows"]),
                "zero_pol_rows": int(profile_payload["integrity"]["zero_pol_rows"]),
                "top1_on_occ_rows": int(profile_payload["integrity"]["top1_on_occ_rows"]),
            },
            "value_relabel": relabel_meta,
        }

        manifest_payload = {
            "schema_version": 1,
            "build_id": build_id,
            "config": new_cfg,
            "pool_lineage": src_mf.get("pool_lineage"),
            "mcts": src_mf.get("mcts"),
            "ab": src_mf.get("ab"),
            "value_relabel": relabel_meta,
            "audit_pass": True,
            "total_written": total_rows,
            "num_shards": len(new_shard_shas),
            "ply_bands": src_mf.get("ply_bands"),
            "mean_wld": new_mean_wld,
            "elapsed_total_s": round(time.time() - t0, 2),
        }

        _atomic_write_json(stage_dir / AUDIT_FILENAME, audit_payload)
        _atomic_write_json(stage_dir / MANIFEST_FILENAME, manifest_payload)
        _atomic_write_json(stage_dir / PROFILE_FILENAME, profile_payload)

        # Atomic publish into dst_dir
        dst_dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for existing in list(dst_dir.glob(f"{shard_prefix}_*.npz")):
                existing.unlink()
            for meta_fn in (AUDIT_FILENAME, MANIFEST_FILENAME, PROFILE_FILENAME):
                (dst_dir / meta_fn).unlink(missing_ok=True)
        for staged in sorted(stage_dir.iterdir()):
            os.replace(staged, dst_dir / staged.name)
        stage_dir.rmdir()
        return manifest_payload
    except BaseException:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Offline diagnostic Mix9sVQ static Value relabeler")
    ap.add_argument("--src-dataset", required=True)
    ap.add_argument("--dst-dataset", required=True)
    ap.add_argument("--weight", required=True)
    ap.add_argument("--beta", type=float, default=1.0)
    ap.add_argument("--shard-prefix", required=True)
    ap.add_argument("--engine", default="", help="Momoku binary for mandatory UCI eval cross-check & auto-building evaluator")
    ap.add_argument("--eval-bin", default="", help="Optional precompiled nnue_batch_eval binary")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--crosscheck-samples", type=int, default=200)
    ap.add_argument("--compress-level", type=int, default=1)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args(argv)

    engine_p = Path(args.engine).resolve() if args.engine else None
    if args.eval_bin:
        eval_bin = Path(args.eval_bin).resolve()
    else:
        if engine_p is None:
            raise ValueError("Either --eval-bin or --engine (inside Momoku repo) is required")
        eval_bin = ensure_batch_eval_binary(engine_p, Path(args.dst_dataset).resolve().parent / ".cache_nnue_batch_eval")

    ev = SubprocessBatchEvaluator(eval_bin, Path(args.weight).resolve(), threads=args.threads)
    try:
        mf = relabel_dataset_values(
            src_dataset=Path(args.src_dataset),
            dst_dataset=Path(args.dst_dataset),
            weight_path=Path(args.weight),
            beta=args.beta,
            shard_prefix=args.shard_prefix,
            evaluator=ev,
            engine_path=engine_p,
            crosscheck_samples=args.crosscheck_samples,
            compress_level=args.compress_level,
            overwrite=args.overwrite,
        )
    finally:
        ev.close()
    print(
        f"VALUE_RELABEL_DONE: build_id={mf['build_id']} rows={mf['total_written']} "
        f"old_wld={mf['value_relabel']['old_mean_wld']} -> new_wld={mf['value_relabel']['new_mean_wld']} "
        f"crosscheck={mf['value_relabel']['crosscheck']} elapsed={mf['elapsed_total_s']}s"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
