#!/usr/bin/env python3
"""End-to-end GPU bit-exact parity guard for KataGomo U8 bitpacked spatial H2D + GPU D4 symmetry.

Verifies on 15x15 boards that the compact 384-byte/board uint8_t[225] + GPU-side D4 symmetry
path (`KATAGO_FASTCUDA_NO_U8_SPATIAL=0`) is strictly bit-identical (`max_diff == 0.0`) to the
legacy float32 spatial + CPU AVX2 symmetry path (`KATAGO_FASTCUDA_NO_U8_SPATIAL=1`):
  1. `evalraw` 8-symmetry parity on BOTH single-chunk (`B=85`, `graphExecU8`) and multi-chunk
     (`B=170`, `chunkGraphExecsU8`) paths across real `.npz` + asymmetric synthetic boards
     (including partial batch tail).
  2. `evalraw` per-symmetry D4 equivariance on all 8 rotations.
  3. `katago analysis` (`requireMaxBoardSize=true`, `nnMaxBatchSize=85`, `S=2`) exercising
     `NNEvaluator::evaluate -> NNInputs::fillRowV101U8 -> FastCudaBackend::getOutput`:
     covers ALL 7 binary spatial bits (0=onBoard, 1=pla, 2=opp, 3/4=Renju forbidden,
     5=VCF only-loc, 6=last-move history via non-empty `moves`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.verify_evalraw_accuracy import make_synthetic_test_boards, rotate_packed_boards, rotate_policy  # noqa: E402

BOARD_SIZE = 15
COLS = "ABCDEFGHJKLMNOP"  # GTP skips 'I'


def _gtp_to_pos(gtp: str) -> int:
    col = COLS.index(gtp[0])
    row = BOARD_SIZE - int(gtp[1:])
    return row * BOARD_SIZE + col


def _parse_u8_stats(stderr_text: str) -> dict[str, int]:
    matches = re.findall(r"\[FC_U8_STATS\]\s+u8Full=(\d+)\s+u8Chunk=(\d+)\s+f32=(\d+)", stderr_text)
    if not matches:
        raise RuntimeError("Missing [FC_U8_STATS] telemetry in stderr (stale binary or non-FastCUDA backend?)")
    u8_full = max(int(m[0]) for m in matches)
    u8_chunk = max(int(m[1]) for m in matches)
    f32 = max(int(m[2]) for m in matches)
    return {"u8Full": u8_full, "u8Chunk": u8_chunk, "f32": f32}


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _run_evalraw(
    katago: Path,
    model: Path,
    boards: np.ndarray,
    *,
    batch_size: int,
    streams: int,
    symmetries: int,
    use_u8: bool,
    shortcircuit: int = 0,
    vcf: int = 1,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    env = dict(os.environ)
    env["KATAGO_FASTCUDA_NO_U8_SPATIAL"] = "0" if use_u8 else "1"
    env["KATAGO_FASTCUDA_FORCE_MASK"] = "0"
    env["KATAGO_FASTCUDA_MICROB"] = "85"
    env["KATAGO_FASTCUDA_VERBOSE"] = "1"
    # Pin quantization-granularity autotune choices so separate processes cannot flip Grp32/Grp64/FusedRMS
    env["KATAGO_FASTCUDA_FORCE_GRP32"] = "1"
    env["KATAGO_FASTCUDA_FORCE_GRP64"] = "1"
    env["KATAGO_FASTCUDA_FORCE_FUSED_RMS"] = "0"
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg_path = tdp / "eval.cfg"
        cfg_path.write_text("cudaUseFP16 = auto\ncudaUseNHWC = auto\n", encoding="utf-8")
        in_path = tdp / "in.bin"
        out_path = tdp / "out.bin"
        in_path.write_bytes(np.ascontiguousarray(boards, dtype=np.uint8).tobytes())
        cmd = [
            str(katago),
            "evalraw",
            "-model",
            str(model),
            "-config",
            str(cfg_path),
            "-in",
            str(in_path),
            "-out",
            str(out_path),
            "-batch-size",
            str(batch_size),
            "-streams",
            str(streams),
            "-symmetries",
            str(symmetries),
            "-vcf",
            str(vcf),
            "-threads",
            "4",
        ]
        if not shortcircuit:
            cmd.append("-no-shortcircuit")
        res = subprocess.run(cmd, text=True, capture_output=True, errors="replace", env=env, timeout=180.0)
        if res.returncode != 0:
            raise RuntimeError(f"evalraw failed (use_u8={use_u8}, B={batch_size}, rc={res.returncode}):\n{res.stderr[-1500:]}")
        raw = out_path.read_bytes()
        n = len(boards)
        rec = (3 + 225) * 4
        _require(len(raw) == n * rec, f"Unexpected evalraw output bytes: {len(raw)} vs {n * rec}")
        arr = np.frombuffer(raw, dtype=np.float32).reshape(n, 228)
        stats = _parse_u8_stats(res.stderr)
        return arr[:, :3].copy(), arr[:, 3:].copy(), stats


def _build_analysis_queries() -> list[dict]:
    """Queries covering Freestyle, Standard, Renju (bits 3/4 forbidden), VCF (bit 5), and move history (bit 6)."""
    return [
        # Asymmetric Freestyle with move history (exercises bit 0, 1, 2, 6 + asymmetric geometry)
        {
            "id": "an_free_hist",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 1,
            "includePolicy": True,
            "initialStones": [["B", "A15"], ["W", "C14"], ["B", "B13"], ["W", "N2"]],
            "moves": [["B", "H8"], ["W", "J9"], ["B", "K7"]],
            "initialPlayer": "B",
        },
        # Freestyle forced 4 defense / VCF bit-5 + history bit-6 check:
        # After B plays G10, Black has D10..G10 blocked at C10 -> White-to-move MUST defend at H10 (bit 5 = H10, bit 6 = G10)
        {
            "id": "an_free_vcf",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 1,
            "includePolicy": True,
            "initialStones": [
                ["B", "D10"], ["B", "E10"], ["B", "F10"],
                ["W", "C10"], ["W", "H8"], ["W", "J8"],
            ],
            "moves": [["B", "G10"]],
            "initialPlayer": "B",
        },
        # Renju Black-to-move with double-three / double-four forbidden points (exercises bit 3)
        {
            "id": "an_renju_b",
            "rules": {"basicRule": "RENJU"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 1,
            "includePolicy": True,
            "initialStones": [
                ["B", "H8"], ["B", "J8"], ["B", "K9"], ["B", "K10"],
                ["W", "D4"], ["W", "E4"], ["W", "F5"], ["W", "G6"],
            ],
            "moves": [["W", "M3"]],
            "initialPlayer": "W",
        },
        # Renju White-to-move (exercises bit 4)
        {
            "id": "an_renju_w",
            "rules": {"basicRule": "RENJU"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 1,
            "includePolicy": True,
            "initialStones": [
                ["B", "H8"], ["B", "J8"], ["B", "K9"], ["B", "K10"],
                ["W", "D4"], ["W", "E4"], ["W", "F5"],
            ],
            "moves": [["B", "G7"]],
            "initialPlayer": "B",
        },
        # Standard rule with history
        {
            "id": "an_std",
            "rules": {"basicRule": "STANDARD"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 1,
            "includePolicy": True,
            "initialStones": [["B", "H8"], ["W", "J8"], ["B", "G9"], ["W", "H9"]],
            "moves": [["B", "K10"], ["W", "L11"]],
            "initialPlayer": "B",
        },
    ]


def _run_analysis(
    katago: Path,
    model: Path,
    queries: list[dict],
    *,
    batch_size: int,
    streams: int,
    use_u8: bool,
) -> tuple[dict[str, dict], dict[str, int]]:
    env = dict(os.environ)
    env["KATAGO_FASTCUDA_NO_U8_SPATIAL"] = "0" if use_u8 else "1"
    env["KATAGO_FASTCUDA_FORCE_MASK"] = "0"
    env["KATAGO_FASTCUDA_MICROB"] = "85"
    env["KATAGO_FASTCUDA_VERBOSE"] = "1"
    # Pin quantization-granularity autotune choices so separate processes cannot flip Grp32/Grp64/FusedRMS
    env["KATAGO_FASTCUDA_FORCE_GRP32"] = "1"
    env["KATAGO_FASTCUDA_FORCE_GRP64"] = "1"
    env["KATAGO_FASTCUDA_FORCE_FUSED_RMS"] = "0"
    with tempfile.TemporaryDirectory() as td:
        cfg = Path(td) / "an.cfg"
        cfg.write_text(
            f"nnMaxBatchSize = {batch_size}\n"
            f"numNNServerThreadsPerModel = {streams}\n"
            f"numAnalysisThreads = 5\n"
            f"numSearchThreadsPerAnalysisThread = 1\n"
            f"nnRandomize = false\n"
            f"analysisWideRootNoise = 0.0\n"
            f"requireMaxBoardSize = true\n"
            f"nnCacheSizePowerOfTwo = 16\n"
            f"cudaUseFP16 = auto\n"
            f"cudaUseNHWC = auto\n"
            f"logToStderr = true\n",
            encoding="utf-8",
        )
        req = "\n".join(json.dumps(q) for q in queries) + "\n"
        res = subprocess.run(
            [str(katago), "analysis", "-model", str(model), "-config", str(cfg)],
            input=req,
            text=True,
            capture_output=True,
            errors="replace",
            env=env,
            timeout=120.0,
        )
        if res.returncode != 0:
            raise RuntimeError(f"analysis failed (use_u8={use_u8}, rc={res.returncode}):\n{res.stderr[-1500:]}")
        out: dict[str, dict] = {}
        for ln in res.stdout.splitlines():
            ln = ln.strip()
            if ln.startswith("{"):
                j = json.loads(ln)
                if "error" in j:
                    raise RuntimeError(f"analysis error for {j.get('id')}: {j['error']}")
                out[j["id"]] = j
        _require(len(out) == len(queries), f"Expected {len(queries)} responses, got {len(out)}")
        stats = _parse_u8_stats(res.stderr)
        return out, stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end GPU bit-exact parity guard for U8 spatial H2D + GPU D4 symmetry")
    ap.add_argument("--katago", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--boards-npz", type=Path, help="Optional real .npz shard to include real Freestyle boards")
    ap.add_argument("--num-real", type=int, default=64)
    ap.add_argument("--streams", type=int, default=2)
    args = ap.parse_args(argv)

    syn_boards, _ = make_synthetic_test_boards(n_random=24, seed=2026)
    if args.boards_npz is not None:
        with np.load(args.boards_npz, allow_pickle=False) as d:
            real_b = np.ascontiguousarray(d["binaryInputNCHWPacked"][: args.num_real, 1:3, :], dtype=np.uint8)
        boards = np.concatenate([syn_boards, real_b], axis=0)
    else:
        boards = syn_boards

    # 1. Single-chunk (B=85, graphExecU8) evalraw 8-symmetry bit-exactness (with shortcircuit=0 so ALL boards hit GPU)
    v85_ref, p85_ref, st85_ref = _run_evalraw(args.katago, args.model, boards, batch_size=85, streams=args.streams, symmetries=8, use_u8=False, shortcircuit=0)
    v85_u8, p85_u8, st85_u8 = _run_evalraw(args.katago, args.model, boards, batch_size=85, streams=args.streams, symmetries=8, use_u8=True, shortcircuit=0)
    _require(st85_ref["u8Full"] == 0 and st85_ref["u8Chunk"] == 0 and st85_ref["f32"] > 0, f"B=85 ref did not run F32: {st85_ref}")
    _require(st85_u8["u8Full"] > 0 and st85_u8["f32"] == 0, f"B=85 U8 did not execute graphExecU8: {st85_u8}")
    b85_val_diff = float(np.abs(v85_ref - v85_u8).max())
    b85_pol_diff = float(np.abs(p85_ref - p85_u8).max())
    _require(np.isfinite(v85_u8).all() and np.isfinite(p85_u8).all(), "B=85 U8 non-finite output")
    _require(b85_val_diff == 0.0, f"B=85 U8 vs F32 value mismatch: {b85_val_diff}")
    _require(b85_pol_diff == 0.0, f"B=85 U8 vs F32 policy mismatch: {b85_pol_diff}")

    # 2. Multi-chunk (B=170, microB=85 -> chunkGraphExecsU8 + partial tail graphExecU8) evalraw 8-symmetry bit-exactness
    v170_ref, p170_ref, st170_ref = _run_evalraw(args.katago, args.model, boards, batch_size=170, streams=args.streams, symmetries=8, use_u8=False, shortcircuit=0)
    v170_u8, p170_u8, st170_u8 = _run_evalraw(args.katago, args.model, boards, batch_size=170, streams=args.streams, symmetries=8, use_u8=True, shortcircuit=0)
    _require(st170_ref["u8Full"] == 0 and st170_ref["u8Chunk"] == 0 and st170_ref["f32"] > 0, f"B=170 ref did not run F32: {st170_ref}")
    _require(st170_u8["u8Chunk"] > 0 and st170_u8["u8Full"] > 0 and st170_u8["f32"] == 0, f"B=170 U8 must execute BOTH chunkGraphExecsU8 and tail graphExecU8: {st170_u8}")
    b170_val_diff = float(np.abs(v170_ref - v170_u8).max())
    b170_pol_diff = float(np.abs(p170_ref - p170_u8).max())
    _require(np.isfinite(v170_u8).all() and np.isfinite(p170_u8).all(), "B=170 U8 non-finite output")
    _require(b170_val_diff == 0.0, f"B=170 U8 vs F32 value mismatch: {b170_val_diff}")
    _require(b170_pol_diff == 0.0, f"B=170 U8 vs F32 policy mismatch: {b170_pol_diff}")

    # 3. Per-symmetry D4 equivariance on all 8 rotations under U8 path (exclude random multi-win
    #    tactical boards where raster-order myOnlyLoc tie-breaking picks a different equally-winning cell)
    d4_pool = boards[len(syn_boards) : len(syn_boards) + 16] if args.boards_npz is not None else boards[:16]
    v_d4_all, p_d4_all, _ = _run_evalraw(args.katago, args.model, d4_pool, batch_size=85, streams=args.streams, symmetries=8, use_u8=True, shortcircuit=0, vcf=0)
    keep_idx = np.flatnonzero(p_d4_all.max(axis=1) < 0.99)[:8]
    _require(len(keep_idx) >= 4, f"Expected >=4 non-forced boards for D4 equivariance, got {len(keep_idx)}")
    sub_boards = d4_pool[keep_idx]
    v_d4_base, p_d4_base = v_d4_all[keep_idx], p_d4_all[keep_idx]
    d4_val_max = 0.0
    d4_pol_max = 0.0
    for sym in range(1, 8):
        rot_b = rotate_packed_boards(sub_boards, sym)
        vr, pr, st_r = _run_evalraw(args.katago, args.model, rot_b, batch_size=85, streams=args.streams, symmetries=8, use_u8=True, shortcircuit=0, vcf=0)
        _require(st_r["u8Full"] > 0 and st_r["f32"] == 0, f"D4 sym={sym} did not run U8: {st_r}")
        d4_val_max = max(d4_val_max, float(np.abs(v_d4_base - vr).max()))
        d4_pol_max = max(d4_pol_max, float(np.abs(rotate_policy(p_d4_base, sym) - pr).max()))
    _require(d4_val_max < 1e-5, f"U8 D4 equivariance value drift: {d4_val_max}")
    _require(d4_pol_max < 1e-5, f"U8 D4 equivariance policy drift: {d4_pol_max}")

    # 4. NNEvaluator -> fillRowV101U8 -> FastCudaBackend parity (Freestyle + Standard + Renju + history + forced-defense bit 5)
    an_queries = _build_analysis_queries()
    an_ref, st_an_ref = _run_analysis(args.katago, args.model, an_queries, batch_size=85, streams=args.streams, use_u8=False)
    an_u8, st_an_u8 = _run_analysis(args.katago, args.model, an_queries, batch_size=85, streams=args.streams, use_u8=True)
    _require(st_an_ref["u8Full"] == 0 and st_an_ref["f32"] > 0, f"Analysis ref did not run F32: {st_an_ref}")
    _require(st_an_u8["u8Full"] > 0 and st_an_u8["f32"] == 0, f"Analysis U8 did not execute U8 path: {st_an_u8}")
    an_wr_diff = 0.0
    an_pol_diff = 0.0
    for q in an_queries:
        qid = q["id"]
        r0, r1 = an_ref[qid], an_u8[qid]
        an_wr_diff = max(an_wr_diff, abs(float(r0["rootInfo"]["winrate"]) - float(r1["rootInfo"]["winrate"])))
        p0 = np.asarray(r0["policy"], dtype=np.float64)
        p1 = np.asarray(r1["policy"], dtype=np.float64)
        _require(bool(np.isfinite(p1).all()), f"{qid}: non-finite analysis policy")
        an_pol_diff = max(an_pol_diff, float(np.abs(p0 - p1).max()))
    h10_pos = _gtp_to_pos("H10")
    vcf_h10_prob = float(an_u8["an_free_vcf"]["policy"][h10_pos])
    _require(vcf_h10_prob > 0.99, f"an_free_vcf expected forced defense H10 prob > 0.99 (bit 5), got {vcf_h10_prob}")
    _require(an_wr_diff == 0.0, f"Analysis NNEvaluator U8 vs F32 winrate mismatch: {an_wr_diff}")
    _require(an_pol_diff == 0.0, f"Analysis NNEvaluator U8 vs F32 policy mismatch: {an_pol_diff}")

    report = {
        "evalraw_boards": int(len(boards)),
        "evalraw_b85_sym8_val_max_diff": b85_val_diff,
        "evalraw_b85_sym8_pol_max_diff": b85_pol_diff,
        "evalraw_b85_u8_stats": st85_u8,
        "evalraw_b170_sym8_val_max_diff": b170_val_diff,
        "evalraw_b170_sym8_pol_max_diff": b170_pol_diff,
        "evalraw_b170_u8_stats": st170_u8,
        "u8_d4_equivariance_val_max_diff": d4_val_max,
        "u8_d4_equivariance_pol_max_diff": d4_pol_max,
        "analysis_queries": len(an_queries),
        "analysis_vcf_h10_prob": vcf_h10_prob,
        "analysis_u8_stats": st_an_u8,
        "analysis_nneval_wr_max_diff": an_wr_diff,
        "analysis_nneval_pol_max_diff": an_pol_diff,
        "pass": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
