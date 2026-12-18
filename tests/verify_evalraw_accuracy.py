#!/usr/bin/env python3
"""End-to-end GPU accuracy & invariance guard for KataGomo streaming `evalraw`.

Verifies EVERY critical correctness contract on real 15x15 Freestyle positions:
  1. Tactical 1-move short-circuit vs --no-shortcircuit: exact 0.00e+00 bit-parity.
  2. File mode (-in/-out) vs -manifest multi-shard vs -stdio pipe mode: exact 0.00e+00 bit-parity.
  3. 8-way D4 Symmetry Equivariance: rotating any board by any D4 op g produces
     identical WLD and g-rotated policy under -symmetries 8 (within tight float tol).
  4. Tactical & Probability Invariants:
     - All WLD & policy values finite, non-negative, sum to 1.0
     - Strictly 0.0 policy probability mass on occupied cells
     - Immediate 5-in-a-row winning position yields W=1.0 and policy[win_cell]=1.0
  5. Optional FP32 / reference comparison (--ref-out or --ref-mode):
     asserts Top-1 agreement >= 99.5%, Policy KL <= 0.0025, Value MeanP diff <= 0.006.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading

import numpy as np

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
PACKED_BYTES = 29
OUT_FLOATS = 228


def _d4_perm(sym: int) -> np.ndarray:
    """Return gather permutation p such that rotated[dst] = orig[p[dst]]."""
    grid = np.arange(HW, dtype=np.int32).reshape(BOARD_SIZE, BOARD_SIZE)
    tr = (sym & 4) != 0
    fx = (sym & 2) != 0
    fy = (sym & 1) != 0
    out = grid.copy()
    if fy:
        out = out[::-1, :]
    if fx:
        out = out[:, ::-1]
    if tr:
        out = out.T
    return out.reshape(-1)


def rotate_packed_boards(own_opp: np.ndarray, sym: int) -> np.ndarray:
    """Apply D4 symmetry `sym` (0..7) to packed (N, 2, 29) big-endian boards."""
    perm = _d4_perm(sym)
    n = own_opp.shape[0]
    own = np.unpackbits(own_opp[:, 0, :], axis=1, count=HW, bitorder="big")[:, perm]
    opp = np.unpackbits(own_opp[:, 1, :], axis=1, count=HW, bitorder="big")[:, perm]
    return np.stack(
        [np.packbits(own, axis=1, bitorder="big"), np.packbits(opp, axis=1, bitorder="big")],
        axis=1,
    )


def rotate_policy(pol: np.ndarray, sym: int) -> np.ndarray:
    """Apply the same D4 symmetry `sym` to (N, 225) policy distributions."""
    return pol[:, _d4_perm(sym)]


def _has_five_in_row(grid: np.ndarray) -> bool:
    """Return True if a (15, 15) binary stone plane already contains >= 5 in a row."""
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        for r in range(BOARD_SIZE):
            r_end = r + 4 * dr
            if not (0 <= r_end < BOARD_SIZE):
                continue
            for c in range(BOARD_SIZE):
                c_end = c + 4 * dc
                if not (0 <= c_end < BOARD_SIZE):
                    continue
                if all(grid[r + k * dr, c + k * dc] for k in range(5)):
                    return True
    return False


def make_synthetic_test_boards(n_random: int = 128, seed: int = 20261218) -> tuple[np.ndarray, int]:
    """Build legal non-terminal midgame positions + deterministic immediate 5-in-a-row win at row 0.

    Side-to-move parity is enforced on every random board: n_opp - n_own in {0, 1}
    (either Black to move with equal stones, or White to move with Opp having +1 stone),
    and no random board has a pre-existing 5-in-a-row.
    """
    rng = np.random.default_rng(seed)
    n = n_random + 1
    own = np.zeros((n, HW), dtype=np.uint8)
    opp = np.zeros((n, HW), dtype=np.uint8)

    # Row 0: Unique immediate 5-in-a-row win for side-to-move: own at (7,5..8), opp blocks (7,4), unique win at (7,9)
    win_cell = 7 * BOARD_SIZE + 9
    for c in (5, 6, 7, 8):
        own[0, 7 * BOARD_SIZE + c] = 1
    opp[0, 7 * BOARD_SIZE + 4] = 1
    for c in (5, 6, 7):
        opp[0, 5 * BOARD_SIZE + c] = 1

    # Rows 1..n_random: legal alternating-turn non-terminal midgame positions (12..40 stones)
    for i in range(1, n):
        while True:
            k = int(rng.integers(12, 41))
            n_own = k // 2
            cells = rng.choice(HW, size=k, replace=False)
            own_row = np.zeros(HW, dtype=np.uint8)
            opp_row = np.zeros(HW, dtype=np.uint8)
            own_row[cells[:n_own]] = 1
            opp_row[cells[n_own:]] = 1
            if not _has_five_in_row(own_row.reshape(BOARD_SIZE, BOARD_SIZE)) and not _has_five_in_row(
                opp_row.reshape(BOARD_SIZE, BOARD_SIZE)
            ):
                own[i] = own_row
                opp[i] = opp_row
                break

    packed = np.stack(
        [np.packbits(own, axis=1, bitorder="big"), np.packbits(opp, axis=1, bitorder="big")],
        axis=1,
    )
    return packed, win_cell


def compute_accuracy_metrics(ref: np.ndarray, cand: np.ndarray) -> dict[str, float]:
    """Compute Top-1 agreement, mean Policy KL(ref || cand), and Value MeanP diff."""
    ref_v, cand_v = ref[:, :3].astype(np.float64), cand[:, :3].astype(np.float64)
    ref_p, cand_p = ref[:, 3:].astype(np.float64), cand[:, 3:].astype(np.float64)

    val_max = float(np.abs(ref_v - cand_v).max())
    val_mean = float(np.abs(ref_v - cand_v).mean())
    top1 = float((ref_p.argmax(axis=1) == cand_p.argmax(axis=1)).mean())
    eps = 1e-12
    p = np.clip(ref_p, eps, 1.0)
    q = np.clip(cand_p, eps, 1.0)
    kl = float(np.where(ref_p > 1e-9, ref_p * np.log(p / q), 0.0).sum(axis=1).mean())
    return {
        "top1_agreement": top1,
        "policy_kl": kl,
        "value_mean_diff": val_mean,
        "value_max_diff": val_max,
        "policy_max_diff": float(np.abs(ref_p - cand_p).max()),
    }


def _run_evalraw_file(
    katago: Path, model: Path, cfg: Path, in_bin: Path, out_bin: Path, extra_args: list[str], env: dict[str, str]
) -> np.ndarray:
    cmd = [
        str(katago), "evalraw",
        "-model", str(model),
        "-config", str(cfg),
        "-in", str(in_bin),
        "-out", str(out_bin),
        *extra_args,
    ]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"evalraw failed (rc={res.returncode}):\n{res.stdout}\n{res.stderr}")
    return np.fromfile(out_bin, dtype=np.float32).reshape(-1, OUT_FLOATS)


def _read_exact_pipe(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise RuntimeError(f"Unexpected EOF from evalraw stdout: got {len(buf)}/{nbytes} bytes")
        buf.extend(chunk)
    return bytes(buf)


def _run_evalraw_stdio(
    katago: Path,
    model: Path,
    cfg: Path,
    chunks: list[np.ndarray],
    extra_args: list[str],
    env: dict[str, str],
    *,
    request_response: bool = False,
    timeout_s: float = 120.0,
) -> np.ndarray:
    cmd = [
        str(katago), "evalraw",
        "-model", str(model),
        "-config", str(cfg),
        "-stdio",
        *extra_args,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env)
    assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
    timed_out = threading.Event()

    def _on_timeout() -> None:
        timed_out.set()
        try:
            if sys.platform == "win32":
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    check=False,
                )
            proc.kill()
        except Exception:
            pass

    timer = threading.Timer(timeout_s, _on_timeout)
    timer.daemon = True
    timer.start()
    outs = []
    try:
        if request_response:
            # Keep stdin open between frames to verify non-full-batch flushing without deadlock
            for ch in chunks:
                c = np.ascontiguousarray(ch, dtype=np.uint8)
                proc.stdin.write(struct.pack("<Q", len(c)))
                proc.stdin.write(c.tobytes())
                proc.stdin.flush()
                hdr = _read_exact_pipe(proc.stdout, 8)
                n = struct.unpack("<Q", hdr)[0]
                assert n == len(ch), f"Expected frame len {len(ch)}, got {n}"
                raw = _read_exact_pipe(proc.stdout, n * OUT_FLOATS * 4)
                outs.append(np.frombuffer(raw, dtype=np.float32).reshape(n, OUT_FLOATS).copy())
            proc.stdin.write(struct.pack("<Q", 0))
            proc.stdin.flush()
            proc.stdin.close()
        else:
            for ch in chunks:
                c = np.ascontiguousarray(ch, dtype=np.uint8)
                proc.stdin.write(struct.pack("<Q", len(c)))
                proc.stdin.write(c.tobytes())
            proc.stdin.write(struct.pack("<Q", 0))
            proc.stdin.flush()
            proc.stdin.close()
            for ch in chunks:
                hdr = _read_exact_pipe(proc.stdout, 8)
                n = struct.unpack("<Q", hdr)[0]
                assert n == len(ch), f"Expected frame len {len(ch)}, got {n}"
                raw = _read_exact_pipe(proc.stdout, n * OUT_FLOATS * 4)
                outs.append(np.frombuffer(raw, dtype=np.float32).reshape(n, OUT_FLOATS).copy())
        err = proc.stderr.read().decode("utf-8", errors="replace")
        rc = proc.wait(timeout=30)
        if timed_out.is_set():
            raise TimeoutError(f"evalraw -stdio timed out after {timeout_s:.1f}s:\n{err}")
        if rc != 0:
            raise RuntimeError(f"evalraw -stdio failed (rc={rc}):\n{err}")
    except BaseException:
        if timed_out.is_set():
            try:
                proc.wait(timeout=10)
            except Exception:
                pass
            raise TimeoutError(f"evalraw -stdio timed out after {timeout_s:.1f}s (possible pipe/batch deadlock)")
        raise
    finally:
        timer.cancel()
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=10)
            except Exception:
                pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if pipe is not None and not pipe.closed:
                    pipe.close()
            except Exception:
                pass
    return np.concatenate(outs, axis=0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end GPU accuracy & invariance guard for KataGomo evalraw")
    ap.add_argument("--katago", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--boards-npz", type=Path, help="Optional real .npz shard to sample boards from")
    ap.add_argument("--num-boards", type=int, default=256)
    ap.add_argument("--batch-size", type=int, default=170)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--mode", type=str, default="", help="Optional KATAGO_FASTCUDA_MODE override")
    ap.add_argument("--ref-mode", type=str, default="", help="Optional reference mode (e.g. int8) to compare --mode against")
    ap.add_argument("--max-kl", type=float, default=0.0025)
    ap.add_argument("--min-top1", type=float, default=0.995)
    ap.add_argument("--max-val-mean", type=float, default=0.006)
    args = ap.parse_args(argv)

    # Import validate_teacher_shard from datagen/label_teacher_stream.py
    repo_root = Path(__file__).resolve().parents[1]
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from datagen.label_teacher_stream import validate_teacher_shard

    synth_boards, win_cell = make_synthetic_test_boards(n_random=max(32, args.num_boards // 2))
    if args.boards_npz is not None:
        with np.load(args.boards_npz, allow_pickle=False) as d:
            real_b = np.ascontiguousarray(d["binaryInputNCHWPacked"][: args.num_boards, 1:3, :], dtype=np.uint8)
        boards = np.concatenate([synth_boards[:1], real_b], axis=0)
    else:
        boards = synth_boards

    env = dict(os.environ)
    if args.mode:
        env["KATAGO_FASTCUDA_MODE"] = args.mode

    report: dict = {"num_boards": int(len(boards)), "mode": args.mode or "default"}
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg = tdp / "evalraw_guard.cfg"
        cfg.write_text(
            f"nnMaxBatchSize = {args.batch_size}\n"
            f"nnCacheSizePowerOfTwo = 10\n"
            f"nnMutexPoolSizePowerOfTwo = 16\n"
            f"numNNServerThreadsPerModel = {args.streams}\n"
            f"nnRandomize = false\n"
            f"cudaUseFP16 = auto\n"
            f"cudaUseNHWC = auto\n",
            encoding="utf-8",
        )
        in_bin = tdp / "boards.bin"
        boards.tofile(in_bin)
        common = ["-symmetries", "8", "-vcf", "1", "-batch-size", str(args.batch_size), "-streams", str(args.streams)]

        # 1. File mode (short-circuit ON vs OFF): exact 0.0 bit-parity
        out_sc = _run_evalraw_file(args.katago, args.model, cfg, in_bin, tdp / "out_sc.bin", common, env)
        out_nosc = _run_evalraw_file(
            args.katago, args.model, cfg, in_bin, tdp / "out_nosc.bin", [*common, "-no-shortcircuit"], env
        )
        sc_diff = float(np.abs(out_sc - out_nosc).max())
        report["short_circuit_max_diff"] = sc_diff
        assert sc_diff == 0.0, f"Short-circuit diverged from full NN eval: max_diff={sc_diff}"

        # 2. Tactical 5-in-a-row & legality/probability invariants
        validate_teacher_shard(boards, out_sc[:, :3], out_sc[:, 3:], label="evalraw_guard")
        assert abs(float(out_sc[0, 0]) - 1.0) < 1e-6, f"Winning 5-in-a-row must have W=1.0, got {out_sc[0, :3]}"
        assert abs(float(out_sc[0, 3 + win_cell]) - 1.0) < 1e-6, (
            f"Winning 5-in-a-row must put policy=1.0 on win_cell={win_cell}, got {out_sc[0, 3 + win_cell]}"
        )
        report["tactical_5_in_row_pass"] = True

        # 3. -stdio multi-frame pipe parity vs file mode (exact 0.0 bit-parity)
        mid = len(boards) // 2
        out_stdio = _run_evalraw_stdio(
            args.katago, args.model, cfg, [boards[:mid], boards[mid:]], common, env
        )
        stdio_diff = float(np.abs(out_stdio - out_sc).max())
        report["stdio_vs_file_max_diff"] = stdio_diff
        assert stdio_diff == 0.0, f"-stdio pipe diverged from file mode: max_diff={stdio_diff}"

        # 4. -manifest multi-shard parity vs file mode (exact 0.0 bit-parity)
        b0, b1 = tdp / "s0.bin", tdp / "s1.bin"
        o0, o1 = tdp / "o0.bin", tdp / "o1.bin"
        boards[:mid].tofile(b0)
        boards[mid:].tofile(b1)
        mf = tdp / "manifest.tsv"
        mf.write_text(f"{b0}\t{o0}\n{b1}\t{o1}\n", encoding="utf-8")
        res = subprocess.run(
            [str(args.katago), "evalraw", "-model", str(args.model), "-config", str(cfg), "-manifest", str(mf), *common],
            env=env, capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"evalraw -manifest failed:\n{res.stdout}\n{res.stderr}")
        out_mf = np.concatenate(
            [np.fromfile(o0, dtype=np.float32).reshape(-1, OUT_FLOATS), np.fromfile(o1, dtype=np.float32).reshape(-1, OUT_FLOATS)],
            axis=0,
        )
        mf_diff = float(np.abs(out_mf - out_sc).max())
        report["manifest_vs_file_max_diff"] = mf_diff
        assert mf_diff == 0.0, f"-manifest mode diverged from file mode: max_diff={mf_diff}"

        # 5. 8-way D4 symmetry equivariance guard (first 32 boards x all 8 D4 rotations)
        sub_n = min(32, len(boards))
        sub_b = boards[:sub_n]
        rot_chunks = [rotate_packed_boards(sub_b, sym) for sym in range(8)]
        rot_out = _run_evalraw_stdio(args.katago, args.model, cfg, rot_chunks, common, env)
        assert np.isfinite(rot_out).all(), "Non-finite values in D4 rotated evalraw outputs"
        max_sym_v = 0.0
        max_sym_p = 0.0
        for sym in range(8):
            seg = rot_out[sym * sub_n : (sym + 1) * sub_n]
            validate_teacher_shard(rot_chunks[sym], seg[:, :3], seg[:, 3:], label=f"d4_sym_{sym}")
            exp_v = out_sc[:sub_n, :3]
            exp_p = rotate_policy(out_sc[:sub_n, 3:], sym)
            dv = float(np.abs(seg[:, :3] - exp_v).max())
            dp = float(np.abs(seg[:, 3:] - exp_p).max())
            assert np.isfinite(dv) and np.isfinite(dp), f"Non-finite D4 diff at sym={sym}"
            max_sym_v = max(max_sym_v, dv)
            max_sym_p = max(max_sym_p, dp)
        report["d4_equivariance_val_max_diff"] = max_sym_v
        report["d4_equivariance_pol_max_diff"] = max_sym_p
        assert max_sym_v < 2e-4, f"D4 equivariance value drift too high: {max_sym_v}"
        assert max_sym_p < 2e-4, f"D4 equivariance policy drift too high: {max_sym_p}"

        # 5b. Deadlock regression guard: interactive open-stdin request-response (< batchSize remainder)
        #     + 4 tiny shards in -manifest (> kMaxInflightJobs=3, total slots < batchSize)
        req_n = min(32, len(boards))
        out_rr = _run_evalraw_stdio(
            args.katago, args.model, cfg, [boards[:req_n]], common, env, request_response=True
        )
        rr_diff = float(np.abs(out_rr - out_sc[:req_n]).max())
        report["stdio_request_response_max_diff"] = rr_diff
        assert rr_diff == 0.0, f"-stdio open-stdin request-response diverged: max_diff={rr_diff}"

        if len(boards) >= 28:
            mf_small = tdp / "manifest_small.tsv"
            lines = []
            outs_small = []
            for k in range(4):
                sb = tdp / f"small_{k}.bin"
                so = tdp / f"small_out_{k}.bin"
                boards[k * 7 : (k + 1) * 7].tofile(sb)
                lines.append(f"{sb}\t{so}")
                outs_small.append(so)
            mf_small.write_text("\n".join(lines) + "\n", encoding="utf-8")
            res_sm = subprocess.run(
                [str(args.katago), "evalraw", "-model", str(args.model), "-config", str(cfg), "-manifest", str(mf_small), *common],
                env=env, capture_output=True, text=True, timeout=120,
            )
            if res_sm.returncode != 0:
                raise RuntimeError(f"evalraw -manifest small-shard test failed:\n{res_sm.stdout}\n{res_sm.stderr}")
            out_sm = np.concatenate(
                [np.fromfile(so, dtype=np.float32).reshape(-1, OUT_FLOATS) for so in outs_small],
                axis=0,
            )
            sm_diff = float(np.abs(out_sm - out_sc[:28]).max())
            report["manifest_small_shards_max_diff"] = sm_diff
            assert sm_diff == 0.0, f"-manifest 4x7 small-shard test diverged: max_diff={sm_diff}"

        # 6. Optional reference-mode accuracy gate (for kernel/quantization PRs)
        if args.ref_mode:
            ref_env = dict(os.environ)
            ref_env["KATAGO_FASTCUDA_MODE"] = args.ref_mode
            out_ref = _run_evalraw_file(args.katago, args.model, cfg, in_bin, tdp / "out_ref.bin", common, ref_env)
            metrics = compute_accuracy_metrics(out_ref, out_sc)
            report["vs_ref_mode"] = {"ref_mode": args.ref_mode, **metrics}
            assert metrics["top1_agreement"] >= args.min_top1, f"Top-1 {metrics['top1_agreement']} < {args.min_top1}"
            assert metrics["policy_kl"] <= args.max_kl, f"Policy KL {metrics['policy_kl']} > {args.max_kl}"
            assert metrics["value_mean_diff"] <= args.max_val_mean, (
                f"Value mean diff {metrics['value_mean_diff']} > {args.max_val_mean}"
            )

    report["pass"] = True
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
