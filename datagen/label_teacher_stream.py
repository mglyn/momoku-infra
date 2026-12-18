#!/usr/bin/env python3
"""Persistent streaming KataGomo b24 8-symmetry teacher cache labeler.

Streams `.npz` board shards over a single persistent `katago evalraw -stdio`
process with 3-stage Disk-Read -> CPU/GPU-Eval -> Disk-Write overlap:

  - Zero process restarts (model load & CUDA autotune happen strictly once)
  - Zero temporary `/tmp/*.bin` / `/tmp/*.out` intermediate files
  - 100% full GPU batches (`avgB ~ B/B`) via direct-engine `evalraw`
  - Built-in per-shard output accuracy & invariant guard (finite WLD summing to 1,
    finite non-negative policy summing to 1, zero probability mass on occupied cells)
  - Crash-safe atomic writes + automatic resume (skips valid existing output shards)

Output `.npz` schema is directly compatible with `datagen/blend_teacher_npz.py`
(embeds `binaryInputNCHWPacked` for content-addressed alignment).
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
import glob
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Iterable

import numpy as np

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
PACKED_BYTES = (HW + 7) // 8  # 29
OUT_FLOATS = 3 + HW  # 228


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


def _is_valid_cached_shard(out_path: Path) -> bool:
    if not out_path.is_file() or out_path.stat().st_size == 0:
        return False
    try:
        with np.load(out_path, allow_pickle=False) as d:
            return (
                "teacher_wld" in d
                and "teacher_pol" in d
                and "binaryInputNCHWPacked" in d
                and d["teacher_wld"].shape[0] > 0
                and d["teacher_wld"].shape[0] == d["teacher_pol"].shape[0]
                and d["teacher_wld"].shape[0] == d["binaryInputNCHWPacked"].shape[0]
            )
    except Exception:
        return False


def discover_shards(in_dirs: Iterable[Path], out_root: Path, *, overwrite: bool = False) -> list[tuple[Path, Path]]:
    tasks: list[tuple[Path, Path]] = []
    for in_dir in in_dirs:
        in_dir = Path(in_dir)
        group_out = out_root / in_dir.name if len(list(in_dirs)) > 1 else out_root
        group_out.mkdir(parents=True, exist_ok=True)
        for fp in sorted(glob.glob(str(in_dir / "*.npz"))):
            src = Path(fp)
            dst = group_out / src.name
            if not overwrite and _is_valid_cached_shard(dst):
                continue
            tasks.append((src, dst))
    return tasks


def _write_shard_atomic(
    dst: Path,
    full_packed: np.ndarray,
    teacher_wld: np.ndarray,
    teacher_pol: np.ndarray,
    *,
    compress: bool = True,
) -> int:
    validate_teacher_shard(full_packed[:, 1:3, :], teacher_wld, teacher_pol, label=dst.name)
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp.npz")
    save_fn = np.savez_compressed if compress else np.savez
    save_fn(
        tmp,
        binaryInputNCHWPacked=full_packed,
        teacher_wld=teacher_wld,
        teacher_pol=teacher_pol,
    )
    os.replace(tmp, dst)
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
    extra_env: dict[str, str] | None = None,
) -> dict:
    if not tasks:
        return {"shards": 0, "rows": 0, "evals": 0, "elapsed": 0.0, "rows_per_sec": 0.0, "evals_per_sec": 0.0}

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
        str(katago_bin),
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
                with np.load(src, allow_pickle=False) as d:
                    full_packed = np.ascontiguousarray(d["binaryInputNCHWPacked"], dtype=np.uint8)
                if full_packed.ndim != 3 or full_packed.shape[1] < 3 or full_packed.shape[2] != PACKED_BYTES:
                    raise ValueError(f"{src}: unexpected binaryInputNCHWPacked shape {full_packed.shape}")
                own_opp = np.ascontiguousarray(full_packed[:, 1:3, :], dtype=np.uint8)
                in_q.put((src, dst, full_packed[:, :3, :].copy(), own_opp))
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

                fut = pool.submit(_write_shard_atomic, dst, full_packed, t_wld, t_pol, compress=compress)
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
    ap.add_argument("--in-dir", type=Path, action="append", required=True, help="Input .npz shard directory (repeatable)")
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
    ap.add_argument("--overwrite", action="store_true", help="Re-label existing valid output shards")
    args = ap.parse_args(argv)

    tasks = discover_shards(args.in_dir, args.out_dir, overwrite=args.overwrite)
    print(f"[label_teacher_stream] Found {len(tasks)} pending shard(s) across {len(args.in_dir)} dir(s)", flush=True)
    if not tasks:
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
