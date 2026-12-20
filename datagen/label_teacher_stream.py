#!/usr/bin/env python3
"""Persistent streaming KataGomo b24 8-symmetry teacher cache labeler.

Streams `.npz` (MCTS) or `.jsonl.gz` (Alpha-Beta selfplay) board shards over a single
persistent `katago evalraw -stdio` process with 3-stage Disk-Read -> CPU/GPU-Eval -> Disk-Write overlap:

  - Native `.npz` and `.jsonl.gz` input support (zero intermediate `relabel-ab` conversion needed)
  - Zero process restarts (model load & CUDA autotune happen strictly once)
  - Zero temporary `/tmp/*.bin` / `/tmp/*.out` intermediate files
  - 100% full GPU batches (`avgB ~ B/B`) via direct-engine `evalraw`
  - Built-in per-shard output accuracy & invariant guard (finite WLD summing to 1,
    finite non-negative policy summing to 1, zero probability mass on occupied cells)
  - Crash-safe atomic writes + automatic provenance-checked resume (fails closed on empty/mismatched dirs)

Output `.npz` schema is directly compatible with `datagen/build_dataset.py` (`mode: evalraw_npz`)
and `datagen/blend_teacher_npz.py` (embeds `binaryInputNCHWPacked` for content-addressed alignment).
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Iterable

import numpy as np

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
PACKED_BYTES = (HW + 7) // 8  # 29
OUT_FLOATS = 3 + HW  # 228
TEACHER_CACHE_SCHEMA_VERSION = 1
ON_BOARD_PACKED = np.packbits(np.ones((1, HW), dtype=np.uint8), axis=1, bitorder="big")[0]


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError(f"Unexpected EOF from evalraw stdout: got {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def validate_teacher_shard(
    own_opp_packed: np.ndarray,
    teacher_wld: np.ndarray,
    teacher_pol: np.ndarray,
    *,
    label: str = "<shard>",
) -> None:
    """Fail-closed accuracy & legality guard on every labeled teacher shard."""
    n = own_opp_packed.shape[0]
    if teacher_wld.shape != (n, 3):
        raise ValueError(f"{label}: bad teacher_wld shape {teacher_wld.shape}, expected ({n}, 3)")
    if teacher_pol.shape != (n, HW):
        raise ValueError(f"{label}: bad teacher_pol shape {teacher_pol.shape}, expected ({n}, {HW})")
    if not np.isfinite(teacher_wld).all():
        raise ValueError(f"{label}: non-finite values in teacher_wld")
    if not np.isfinite(teacher_pol).all():
        raise ValueError(f"{label}: non-finite values in teacher_pol")
    if (teacher_wld < -1e-5).any() or (teacher_wld > 1.0 + 1e-5).any():
        raise ValueError(
            f"{label}: teacher_wld out of [0, 1] range: "
            f"[{float(teacher_wld.min()):.6f}, {float(teacher_wld.max()):.6f}]"
        )
    wld_sum = teacher_wld.sum(axis=1, dtype=np.float64)
    if np.abs(wld_sum - 1.0).max() > 1e-3:
        raise ValueError(
            f"{label}: teacher_wld sum drift > 1e-3 (max={float(np.abs(wld_sum - 1.0).max()):.6f})"
        )
    pol_f32 = teacher_pol.astype(np.float32, copy=False)
    if (pol_f32 < -1e-6).any():
        raise ValueError(f"{label}: negative policy mass min={float(pol_f32.min()):.6e}")

    # Zero probability mass on occupied cells; non-full boards must have policy sum ~ 1.0
    occ_packed = own_opp_packed[:, 0, :] | own_opp_packed[:, 1, :]
    occ = np.unpackbits(occ_packed, axis=1, count=HW, bitorder="big").astype(bool)
    occ_mass = float((pol_f32 * occ).max()) if n > 0 else 0.0
    if occ_mass > 1e-6:
        raise ValueError(f"{label}: non-zero teacher policy mass ({occ_mass:.6e}) on occupied cells")

    has_empty = (~occ).any(axis=1)
    if has_empty.any():
        pol_sum = pol_f32[has_empty].sum(axis=1, dtype=np.float64)
        max_err = float(np.abs(pol_sum - 1.0).max())
        if max_err > 5e-3:
            raise ValueError(f"{label}: teacher_pol sum drift > 5e-3 on non-full boards (max={max_err:.6f})")


def compute_file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file in streaming chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(4 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _boards_sha256(full_packed_3ch: np.ndarray) -> str:
    arr = np.ascontiguousarray(full_packed_3ch, dtype=np.uint8)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def _resolve_executable_path(bin_path: Path) -> Path:
    """Resolve an executable path identically for SHA-256 hashing and subprocess.Popen."""
    raw = str(bin_path)
    has_sep = (os.sep in raw) or (os.altsep is not None and os.altsep in raw)
    if has_sep or bin_path.is_file():
        resolved = bin_path.resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Executable not found: {bin_path}")
        return resolved
    found = shutil.which(raw)
    if not found:
        raise FileNotFoundError(f"Executable not found on PATH: {bin_path}")
    return Path(found).resolve()


def build_teacher_meta(
    *,
    model_path: Path,
    symmetries: int,
    use_vcf: int,
    shortcircuit: bool = True,
    fastcuda_mode: str | None = None,
    katago_bin: Path | None = None,
) -> dict[str, Any]:
    """Build provenance metadata binding cached teacher labels to model, binary & inference settings."""
    mode = (
        fastcuda_mode
        if fastcuda_mode is not None
        else os.environ.get("KATAGO_FASTCUDA_MODE", "")
    ).strip()
    meta: dict[str, Any] = {
        "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
        "model_sha256": compute_file_sha256(Path(model_path)),
        "symmetries": int(symmetries),
        "vcf": int(use_vcf),
        "shortcircuit": bool(shortcircuit),
        "fastcuda_mode": mode,
    }
    if katago_bin is not None:
        meta["katago_sha256"] = compute_file_sha256(_resolve_executable_path(Path(katago_bin)))
    return meta


def _check_no_dir_overlap(input_dirs: list[Path], output_dir: Path) -> None:
    out_real = os.path.realpath(output_dir)
    for d in input_dirs:
        in_real = os.path.realpath(d)
        try:
            common = os.path.commonpath([in_real, out_real])
        except ValueError:
            continue
        if common in (in_real, out_real):
            raise ValueError(
                f"Input path {str(d)!r} and output directory {str(output_dir)!r} overlap. "
                "Always write teacher cache shards to a separate directory."
            )


def _list_input_files(in_dir: Path) -> list[Path]:
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {in_dir}")
    files = sorted(
        p
        for p in in_dir.iterdir()
        if p.is_file()
        and (
            (p.name.endswith(".npz") and not p.name.endswith(".tmp.npz"))
            or p.name.endswith(".jsonl.gz")
        )
    )
    if not files:
        raise ValueError(
            f"No .npz or .jsonl.gz input shards found in {in_dir} "
            "(for KataGomo selfplay output, point --in-dir to <out>/<model>/tdata)."
        )
    return files


def _list_npz_files(in_dir: Path) -> list[Path]:
    """Backward-compatible helper listing top-level `.npz` files in `in_dir`."""
    if not in_dir.is_dir():
        raise FileNotFoundError(f"Input directory does not exist: {in_dir}")
    return sorted(
        p
        for p in in_dir.iterdir()
        if p.is_file() and p.name.endswith(".npz") and not p.name.endswith(".tmp.npz")
    )


def _output_name_for_source(src_path: Path) -> str:
    if src_path.name.endswith(".jsonl.gz"):
        return src_path.name[: -len(".jsonl.gz")] + ".npz"
    return src_path.name


def load_ab_jsonl_gz_boards_3ch(src_path: Path, *, dedup_within_shard: bool = True) -> np.ndarray:
    """Deterministically extract `(N, 3, 29)` uint8 packed boards from a Momoku AB `.jsonl.gz` shard.

    Matches `datagen/build_dataset.py::_phase2b_ingest_ab` ply/move/coordinate semantics so every
    valid AB search position (`3 <= ply < 225`) receives a 100% teacher cache hit.
    """
    chunk_size = 65_536
    buf = np.zeros((chunk_size, 2, HW), dtype=np.uint8)
    cur = 0
    packed_chunks: list[np.ndarray] = []
    seen_keys: set[bytes] = set()

    def _flush() -> None:
        nonlocal cur
        if cur == 0:
            return
        packed_2ch = np.packbits(buf[:cur], axis=2, bitorder="big")
        if dedup_within_shard:
            flat = np.ascontiguousarray(packed_2ch).reshape(cur, 2 * PACKED_BYTES)
            keep_idx: list[int] = []
            for i in range(cur):
                k = flat[i].tobytes()
                if k not in seen_keys:
                    seen_keys.add(k)
                    keep_idx.append(i)
            if keep_idx:
                packed_chunks.append(packed_2ch[keep_idx].copy())
        else:
            packed_chunks.append(packed_2ch.copy())
        buf[:cur] = 0
        cur = 0

    with gzip.open(src_path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            g = json.loads(line)
            if not isinstance(g, dict):
                continue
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
                continue
            idxs: list[int] = []
            ok = True
            seen_cells: set[int] = set()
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
                if cell in seen_cells:
                    ok = False
                    break
                seen_cells.add(cell)
                idxs.append(cell)
            if not ok:
                continue

            b_pts = idxs[0:op:2]
            w_pts = idxs[1:op:2]
            n_sc = len(scs)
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
                stm_is_b = (ply & 1) == 0
                own_l = b_pts if stm_is_b else w_pts
                opp_l = w_pts if stm_is_b else b_pts
                buf[cur, 0, own_l] = 1
                buf[cur, 1, opp_l] = 1
                cur += 1
                if cur == chunk_size:
                    _flush()
    _flush()

    if not packed_chunks:
        return np.empty((0, 3, PACKED_BYTES), dtype=np.uint8)
    own_opp = np.concatenate(packed_chunks, axis=0)
    full = np.empty((own_opp.shape[0], 3, PACKED_BYTES), dtype=np.uint8)
    full[:, 0, :] = ON_BOARD_PACKED
    full[:, 1:3, :] = own_opp
    return full


def load_source_boards_3ch(src_path: Path) -> np.ndarray:
    """Load `(N, 3, 29)` uint8 packed boards from either `.npz` or AB `.jsonl.gz`."""
    if src_path.name.endswith(".jsonl.gz"):
        return load_ab_jsonl_gz_boards_3ch(src_path)
    with np.load(src_path, allow_pickle=False) as sd:
        if "binaryInputNCHWPacked" not in sd:
            raise ValueError(f"input shard {src_path} missing binaryInputNCHWPacked")
        src_full = np.ascontiguousarray(sd["binaryInputNCHWPacked"], dtype=np.uint8)
    if src_full.ndim != 3 or src_full.shape[1] < 3 or src_full.shape[2] != PACKED_BYTES:
        raise ValueError(f"unexpected input binaryInputNCHWPacked shape {src_full.shape}")
    return np.ascontiguousarray(src_full[:, :3, :], dtype=np.uint8)


def _check_cached_shard(
    src_path: Path,
    out_path: Path,
    expected_meta: dict[str, Any] | None = None,
) -> bool:
    """Return True if `out_path` is a verified, provenance-matching cached shard for `src_path`.

    Returns False if `out_path` does not exist. Raises ValueError if `out_path` exists
    but fails provenance, input-board content, shape/dtype, or teacher invariant checks
    (preventing silent mixing of stale/corrupt/different-model teacher labels).
    """
    if not out_path.exists():
        return False
    if not out_path.is_file() or out_path.stat().st_size == 0:
        raise ValueError(
            f"Existing cached shard {out_path} is empty or not a regular file. "
            "Pass --overwrite or use a separate --out-dir."
        )

    try:
        with np.load(out_path, allow_pickle=False) as d:
            for key in ("binaryInputNCHWPacked", "teacher_wld", "teacher_pol", "teacher_meta_json"):
                if key not in d:
                    raise ValueError(f"missing required key {key!r}")
            raw_meta = d["teacher_meta_json"]
            meta_str = str(raw_meta.item()) if raw_meta.ndim == 0 else str(raw_meta)
            meta = json.loads(meta_str)
            if not isinstance(meta, dict):
                raise ValueError("teacher_meta_json is not a JSON object")
            if meta.get("schema_version") != TEACHER_CACHE_SCHEMA_VERSION:
                raise ValueError(
                    f"schema_version mismatch: cached={meta.get('schema_version')!r}, "
                    f"expected={TEACHER_CACHE_SCHEMA_VERSION!r}"
                )
            if expected_meta is not None:
                for field in ("model_sha256", "symmetries", "vcf", "shortcircuit", "fastcuda_mode"):
                    if field in expected_meta and meta.get(field) != expected_meta[field]:
                        raise ValueError(
                            f"provenance mismatch on {field!r}: "
                            f"cached={meta.get(field)!r}, expected={expected_meta[field]!r}"
                        )
                if "katago_sha256" in meta:
                    cached_ksha = meta["katago_sha256"]
                    if not isinstance(cached_ksha, str) or not cached_ksha.strip():
                        raise ValueError(f"invalid cached katago_sha256: {cached_ksha!r}")
                    if "katago_sha256" in expected_meta and cached_ksha != expected_meta["katago_sha256"]:
                        raise ValueError(
                            f"provenance mismatch on 'katago_sha256': "
                            f"cached={cached_ksha!r}, expected={expected_meta['katago_sha256']!r}"
                        )

            dst_packed = np.ascontiguousarray(d["binaryInputNCHWPacked"], dtype=np.uint8)
            teacher_wld = d["teacher_wld"]
            teacher_pol = d["teacher_pol"]
            if dst_packed.ndim != 3 or dst_packed.shape[1] != 3 or dst_packed.shape[2] != PACKED_BYTES:
                raise ValueError(f"unexpected cached binaryInputNCHWPacked shape {dst_packed.shape}")
            if dst_packed.shape[0] <= 0:
                raise ValueError("cached shard has 0 rows")
            if teacher_wld.dtype != np.float32:
                raise ValueError(f"unexpected teacher_wld dtype {teacher_wld.dtype}, expected float32")
            if teacher_pol.dtype not in (np.float16, np.float32):
                raise ValueError(f"unexpected teacher_pol dtype {teacher_pol.dtype}, expected float16/float32")

            src_packed = load_source_boards_3ch(src_path)

            if dst_packed.shape != src_packed.shape or not np.array_equal(dst_packed, src_packed):
                raise ValueError(f"cached boards do not match current input shard {src_path.name}")
            src_sha = _boards_sha256(src_packed)
            if meta.get("input_boards_sha256") != src_sha:
                raise ValueError(
                    f"input_boards_sha256 mismatch: cached={meta.get('input_boards_sha256')!r}, "
                    f"expected={src_sha!r}"
                )

            validate_teacher_shard(dst_packed[:, 1:3, :], teacher_wld, teacher_pol, label=str(out_path))
    except ValueError as exc:
        raise ValueError(
            f"Existing cached shard {out_path} is incompatible or invalid ({exc}). "
            "Pass --overwrite or use a separate --out-dir."
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Existing cached shard {out_path} could not be read or validated ({exc}). "
            "Pass --overwrite or use a separate --out-dir."
        ) from exc
    return True


def discover_shards(
    in_dirs: Iterable[Path],
    out_root: Path,
    *,
    overwrite: bool = False,
    expected_meta: dict[str, Any] | None = None,
) -> list[tuple[Path, Path]]:
    in_dirs_list = [Path(d) for d in in_dirs]
    out_root = Path(out_root)
    if not in_dirs_list:
        raise ValueError("At least one input directory must be provided.")
    _check_no_dir_overlap(in_dirs_list, out_root)

    multi_dir = len(in_dirs_list) > 1
    if multi_dir:
        seen_names: dict[str, Path] = {}
        for d in in_dirs_list:
            key = d.name
            if key in seen_names:
                raise ValueError(
                    f"Multiple input directories share the same basename {key!r} "
                    f"({seen_names[key]} and {d}), which would collide under {out_root / key}. "
                    "Run them into distinct --out-dir paths or rename parent directories."
                )
            seen_names[key] = d

    # Phase 1: discover all (src, dst) pairs and check full path uniqueness before touching disk
    all_pairs: list[tuple[Path, Path]] = []
    seen_dsts: dict[str, Path] = {}
    for in_dir in in_dirs_list:
        group_out = out_root / in_dir.name if multi_dir else out_root
        for src in _list_input_files(in_dir):
            dst = group_out / _output_name_for_source(src)
            src_real = os.path.realpath(src)
            dst_real = os.path.realpath(dst)
            if src_real == dst_real:
                raise ValueError(f"Refusing to overwrite input shard in place: {src}")
            if dst_real in seen_dsts:
                raise ValueError(
                    f"Output path collision at {dst}: both {seen_dsts[dst_real]} and {src} map to it."
                )
            seen_dsts[dst_real] = src
            all_pairs.append((src, dst))

    # Phase 2: filter verified cached shards on resume (fail closed on mismatched/corrupt cache)
    tasks: list[tuple[Path, Path]] = []
    for src, dst in all_pairs:
        if not overwrite and _check_cached_shard(src, dst, expected_meta=expected_meta):
            continue
        tasks.append((src, dst))
    return tasks


def _write_shard_atomic(
    dst: Path,
    full_packed: np.ndarray,
    teacher_wld: np.ndarray,
    teacher_pol: np.ndarray,
    *,
    teacher_meta: dict[str, Any] | None = None,
    compress: bool = True,
) -> int:
    validate_teacher_shard(full_packed[:, 1:3, :], teacher_wld, teacher_pol, label=dst.name)
    shard_meta = {
        **(teacher_meta or {}),
        "schema_version": TEACHER_CACHE_SCHEMA_VERSION,
        "num_rows": int(full_packed.shape[0]),
        "input_boards_sha256": _boards_sha256(full_packed[:, :3, :]),
    }
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    save_fn = np.savez_compressed if compress else np.savez
    try:
        with open(tmp, "wb") as fh:
            save_fn(
                fh,
                binaryInputNCHWPacked=full_packed,
                teacher_wld=teacher_wld,
                teacher_pol=teacher_pol,
                teacher_meta_json=np.asarray(json.dumps(shard_meta, sort_keys=True)),
            )
        os.replace(tmp, dst)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return int(teacher_wld.shape[0])


def run_streaming_label(
    *,
    katago_bin: Path,
    model_path: Path,
    tasks: list[tuple[Path, Path]],
    symmetries: int = 8,
    batch_size: int = 170,
    streams: int = 2,
    cpu_threads: int = 0,
    use_vcf: int = 1,
    gpu_idx: int = 0,
    writer_workers: int = 4,
    prefetch_shards: int = 3,
    compress: bool = True,
    no_shortcircuit: bool = False,
    teacher_meta: dict[str, Any] | None = None,
    extra_env: dict[str, str] | None = None,
) -> dict:
    if not tasks:
        return {"shards": 0, "rows": 0, "evals": 0, "elapsed": 0.0, "rows_per_sec": 0.0, "evals_per_sec": 0.0}

    # Defensive destination uniqueness & non-in-place guard for direct API callers
    seen_dsts: set[str] = set()
    for src, dst in tasks:
        src_r = os.path.realpath(src)
        dst_r = os.path.realpath(dst)
        if src_r == dst_r:
            raise ValueError(f"Refusing to overwrite input shard in place: {src}")
        if dst_r in seen_dsts:
            raise ValueError(f"Duplicate output shard destination in task list: {dst}")
        seen_dsts.add(dst_r)

    resolved_katago = _resolve_executable_path(Path(katago_bin))
    actual_katago_sha = compute_file_sha256(resolved_katago)

    if teacher_meta is None:
        eff_mode = (
            extra_env["KATAGO_FASTCUDA_MODE"]
            if (extra_env and "KATAGO_FASTCUDA_MODE" in extra_env)
            else os.environ.get("KATAGO_FASTCUDA_MODE", "")
        )
        teacher_meta = build_teacher_meta(
            model_path=model_path,
            symmetries=symmetries,
            use_vcf=use_vcf,
            shortcircuit=not no_shortcircuit,
            fastcuda_mode=eff_mode,
            katago_bin=resolved_katago,
        )
    else:
        teacher_meta = dict(teacher_meta)
        if "katago_sha256" in teacher_meta:
            if teacher_meta["katago_sha256"] != actual_katago_sha:
                raise ValueError(
                    f"teacher_meta katago_sha256 ({teacher_meta['katago_sha256']!r}) does not match "
                    f"resolved katago_bin {resolved_katago} ({actual_katago_sha!r})."
                )
        else:
            teacher_meta["katago_sha256"] = actual_katago_sha

    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False, encoding="utf-8") as cf:
        cf.write(
            f"nnMaxBatchSize = {batch_size}\n"
            f"nnCacheSizePowerOfTwo = 10\n"
            f"nnMutexPoolSizePowerOfTwo = 16\n"
            f"numNNServerThreadsPerModel = {streams}\n"
            f"cudaGpuToUse = {gpu_idx}\n"
            f"nnRandomize = false\n"
            f"cudaUseFP16 = auto\n"
            f"cudaUseNHWC = auto\n"
        )
        cfg_path = cf.name

    cmd = [
        str(resolved_katago),
        "evalraw",
        "-model", str(model_path),
        "-config", cfg_path,
        "-stdio",
        "-symmetries", str(symmetries),
        "-threads", str(cpu_threads),
        "-vcf", str(use_vcf),
        "-batch-size", str(batch_size),
        "-streams", str(streams),
    ]
    if no_shortcircuit:
        cmd.append("-no-shortcircuit")
    env = dict(os.environ)
    if extra_env:
        env.update(extra_env)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None

    stderr_lines: list[str] = []

    def _drain_stderr():
        for raw in proc.stderr:
            stderr_lines.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))

    stderr_thread = threading.Thread(target=_drain_stderr, daemon=True)
    stderr_thread.start()

    # Bounded queues for 3-stage overlap: Disk-Read -> evalraw stdin -> evalraw stdout -> Disk-Write
    in_q: queue.Queue = queue.Queue(maxsize=max(2, prefetch_shards))
    inflight_q: queue.Queue = queue.Queue(maxsize=max(4, prefetch_shards + 2))
    errors: list[BaseException] = []
    stop_evt = threading.Event()

    def _reader():
        try:
            for src, dst in tasks:
                if stop_evt.is_set():
                    break
                full_packed = load_source_boards_3ch(src)
                if full_packed.shape[0] == 0:
                    raise ValueError(f"{src}: contains 0 valid board positions")
                own_opp = np.ascontiguousarray(full_packed[:, 1:3, :], dtype=np.uint8)
                in_q.put((src, dst, full_packed, own_opp))
        except BaseException as exc:
            errors.append(exc)
            stop_evt.set()
        finally:
            in_q.put(None)

    def _feeder():
        try:
            while True:
                item = in_q.get()
                if item is None or stop_evt.is_set():
                    break
                src, dst, full_packed, own_opp = item
                n = int(own_opp.shape[0])
                if n == 0:
                    continue
                inflight_q.put((src, dst, full_packed, n))
                proc.stdin.write(struct.pack("<Q", n))
                proc.stdin.write(own_opp.tobytes())
                proc.stdin.flush()
            try:
                proc.stdin.write(struct.pack("<Q", 0))
                proc.stdin.flush()
            except BrokenPipeError:
                pass
        except BaseException as exc:
            errors.append(exc)
            stop_evt.set()
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
            inflight_q.put(None)

    t0 = time.perf_counter()
    reader_th = threading.Thread(target=_reader, daemon=True)
    feeder_th = threading.Thread(target=_feeder, daemon=True)
    reader_th.start()
    feeder_th.start()

    total_rows = 0
    done_shards = 0
    write_futures: list[Future] = []
    try:
        with ThreadPoolExecutor(max_workers=max(1, writer_workers)) as pool:
            while True:
                meta = inflight_q.get()
                if meta is None:
                    break
                src, dst, full_packed, expected_n = meta
                hdr = _read_exact(proc.stdout, 8)
                got_n = struct.unpack("<Q", hdr)[0]
                if got_n != expected_n:
                    raise RuntimeError(f"Frame length mismatch for {src}: expected {expected_n}, got {got_n}")
                raw = _read_exact(proc.stdout, got_n * OUT_FLOATS * 4)
                arr = np.frombuffer(raw, dtype=np.float32).reshape(got_n, OUT_FLOATS)
                t_wld = np.ascontiguousarray(arr[:, :3], dtype=np.float32)
                t_pol = np.ascontiguousarray(arr[:, 3:], dtype=np.float16)

                fut = pool.submit(
                    _write_shard_atomic,
                    dst,
                    full_packed,
                    t_wld,
                    t_pol,
                    teacher_meta=teacher_meta,
                    compress=compress,
                )
                write_futures.append(fut)
                # Bound outstanding compressed writes to cap RAM usage
                while len(write_futures) >= max(2, writer_workers * 2):
                    total_rows += write_futures.pop(0).result()
                    done_shards += 1

            for fut in write_futures:
                total_rows += fut.result()
                done_shards += 1
    except BaseException as exc:
        errors.append(exc)
        stop_evt.set()
        try:
            proc.kill()
        except Exception:
            pass
    finally:
        reader_th.join(timeout=10)
        feeder_th.join(timeout=10)
        rc = proc.wait()
        stderr_thread.join(timeout=10)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe is not None and not pipe.closed:
                    pipe.close()
            except Exception:
                pass
        try:
            os.unlink(cfg_path)
        except OSError:
            pass

    if errors:
        raise errors[0]
    if rc != 0:
        tail = "\n".join(stderr_lines[-20:])
        raise RuntimeError(f"katago evalraw exited with code {rc}:\n{tail}")

    elapsed = max(1e-6, time.perf_counter() - t0)
    total_evals = total_rows * symmetries
    return {
        "shards": done_shards,
        "rows": total_rows,
        "evals": total_evals,
        "elapsed": elapsed,
        "rows_per_sec": total_rows / elapsed,
        "evals_per_sec": total_evals / elapsed,
        "stderr_tail": stderr_lines[-5:],
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Persistent streaming KataGomo b24 teacher cache labeler")
    ap.add_argument("--katago", type=Path, required=True, help="Path to KataGomo binary with streaming evalraw")
    ap.add_argument("--model", type=Path, required=True, help="Path to teacher model (.bin.gz)")
    ap.add_argument("--in-dir", type=Path, action="append", required=True, help="Input .npz or AB .jsonl.gz shard directory (repeatable)")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output teacher cache root directory")
    ap.add_argument("--symmetries", type=int, default=8, choices=range(1, 9))
    ap.add_argument("--batch-size", type=int, default=170, help="GPU batch size per stream (default 170 for SM120 microB=85)")
    ap.add_argument("--streams", type=int, default=2, help="Concurrent GPU streams (default 2)")
    ap.add_argument("--threads", type=int, default=0, help="CPU feature producer threads inside evalraw (0=auto)")
    ap.add_argument("--vcf", type=int, default=1, choices=(0, 1))
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--writers", type=int, default=4, help="Async .npz writer threads")
    ap.add_argument("--prefetch", type=int, default=3, help="Prefetched input shards in RAM")
    ap.add_argument("--no-compress", action="store_true", help="Write uncompressed .npz for maximum disk throughput")
    ap.add_argument("--no-shortcircuit", action="store_true", help="Disable exact tactical 1-move short-circuit")
    ap.add_argument("--overwrite", action="store_true", help="Re-label existing valid output shards")
    args = ap.parse_args(argv)

    expected_meta = build_teacher_meta(
        model_path=args.model,
        symmetries=args.symmetries,
        use_vcf=args.vcf,
        shortcircuit=not args.no_shortcircuit,
        katago_bin=args.katago,
    )
    tasks = discover_shards(
        args.in_dir,
        args.out_dir,
        overwrite=args.overwrite,
        expected_meta=expected_meta,
    )
    print(f"[label_teacher_stream] Found {len(tasks)} pending shard(s) across {len(args.in_dir)} dir(s)", flush=True)
    if not tasks:
        print("[label_teacher_stream] All shards already verified in cache; nothing to do.", flush=True)
        return 0

    stats = run_streaming_label(
        katago_bin=args.katago,
        model_path=args.model,
        tasks=tasks,
        symmetries=args.symmetries,
        batch_size=args.batch_size,
        streams=args.streams,
        cpu_threads=args.threads,
        use_vcf=args.vcf,
        gpu_idx=args.gpu,
        writer_workers=args.writers,
        prefetch_shards=args.prefetch,
        compress=not args.no_compress,
        no_shortcircuit=args.no_shortcircuit,
        teacher_meta=expected_meta,
    )
    print(
        f"[label_teacher_stream] DONE: shards={stats['shards']} rows={stats['rows']:,} "
        f"evals={stats['evals']:,} elapsed={stats['elapsed']:.2f}s "
        f"rows/s={stats['rows_per_sec']:.1f} evals/s={stats['evals_per_sec']:.1f}",
        flush=True,
    )
    for ln in stats["stderr_tail"]:
        if "EVALRAW_DONE" in ln:
            print(f"  {ln}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
