#!/usr/bin/env python3
"""End-to-end GPU accuracy & determinism guard for KataGomo fused Residual+RMSNorm & algebraic RMSNorm.

Verifies on 15x15 Freestyle boards (real `.npz` shard + legal synthetic boards):
  1. Fused Residual+RMSNorm (`gemmGrpResRmsKernel` V3) activates and logs `[FC_AUTOTUNE]`
     `fRms=1` telemetry under `KATAGO_FASTCUDA_VERBOSE=1` (fails closed if unfused).
  2. Single-chunk (`B=85`) vs multi-chunk (`B=170`) determinism with `FORCE_FUSED_RMS=1`
     is strictly bit-exact (`max_diff == 0.0`) and reports the autotuned tile variants covered.
  3. Fused (`FORCE_FUSED_RMS=1`) vs unfused (`FORCE_FUSED_RMS=0`) parity under pinned
     `FORCE_GRP32=1, FORCE_GRP64=1, MICROB=85` meets tight distributional bounds
     (`Top-1 >= 98.0%`, `Policy KL <= 5e-4`, `Value MeanP <= 2.5e-3`, finite & legal outputs).
  4. 8-way D4 symmetry equivariance with `FORCE_FUSED_RMS=1` (`val_max < 1e-4`, `pol_max < 1e-4`).
  5. Optional baseline binary comparison (`--ref-katago`) against the unpatched engine.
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

from tests.verify_evalraw_accuracy import (  # noqa: E402
    compute_accuracy_metrics,
    make_synthetic_test_boards,
    rotate_packed_boards,
    rotate_policy,
)

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE
OUT_FLOATS = 3 + HW


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _load_real_boards(npz_path: Path, count: int) -> np.ndarray:
    with np.load(npz_path) as data:
        _require("binaryInputNCHWPacked" in data.files, f"Missing binaryInputNCHWPacked in {npz_path}")
        arr = data["binaryInputNCHWPacked"]
        _require(arr.ndim == 3 and arr.shape[1] >= 3 and arr.shape[2] == 29, f"Unexpected shape {arr.shape}")
        return np.ascontiguousarray(arr[:count, 1:3, :], dtype=np.uint8)


def _parse_autotune_frms(stderr_text: str) -> dict[str, int]:
    m = re.search(
        r"\[FC_AUTOTUNE\][^\n]*g32=\d+\(v=\d+,fRms=(\d+):(\d+)\)\s+ffnM=\d+\([^)]*fRms=(\d+):(\d+)\)",
        stderr_text,
    )
    _require(m is not None, f"Missing [FC_AUTOTUNE] fRms telemetry in stderr:\n{stderr_text[-800:]}")
    return {
        "out_frms": int(m.group(1)),
        "out_var": int(m.group(2)),
        "dn_frms": int(m.group(3)),
        "dn_var": int(m.group(4)),
    }


def _check_valid_outputs(boards: np.ndarray, out: np.ndarray, label: str) -> None:
    _require(out.shape == (len(boards), OUT_FLOATS), f"{label}: unexpected shape {out.shape}")
    _require(bool(np.isfinite(out).all()), f"{label}: non-finite values detected")
    vals = out[:, :3]
    pols = out[:, 3:]
    _require(float(vals.min()) >= -1e-6 and float(vals.max()) <= 1.0 + 1e-4, f"{label}: value WLD out of [0, 1]")
    _require(float(pols.min()) >= -1e-6 and float(pols.max()) <= 1.0 + 1e-4, f"{label}: policy out of [0, 1]")
    _require(float(np.abs(vals.sum(axis=1) - 1.0).max()) < 1e-4, f"{label}: value WLD does not sum to 1")
    _require(float(np.abs(pols.sum(axis=1) - 1.0).max()) < 1e-4, f"{label}: policy does not sum to 1")
    own = np.unpackbits(boards[:, 0, :], axis=1, count=HW, bitorder="big")
    opp = np.unpackbits(boards[:, 1, :], axis=1, count=HW, bitorder="big")
    occ = (own | opp) > 0
    occ_mass = float(np.where(occ, pols, 0.0).max()) if bool(occ.any()) else 0.0
    _require(occ_mass < 1e-5, f"{label}: non-zero policy mass {occ_mass} on occupied cell")


def _run_evalraw(
    katago: Path,
    model: Path,
    boards: np.ndarray,
    *,
    batch_size: int,
    streams: int,
    symmetries: int,
    force_fused_rms: int | None,
) -> tuple[np.ndarray, dict[str, int]]:
    env = dict(os.environ)
    env["KATAGO_FASTCUDA_FORCE_GRP32"] = "1"
    env["KATAGO_FASTCUDA_FORCE_GRP64"] = "1"
    env["KATAGO_FASTCUDA_MICROB"] = "85"
    env["KATAGO_FASTCUDA_VERBOSE"] = "1"
    if force_fused_rms is None:
        env.pop("KATAGO_FASTCUDA_FORCE_FUSED_RMS", None)
    else:
        env["KATAGO_FASTCUDA_FORCE_FUSED_RMS"] = str(force_fused_rms)

    with tempfile.TemporaryDirectory(prefix="verify_fused_rms_") as td:
        tdp = Path(td)
        cfg = tdp / "eval.cfg"
        cfg.write_text("cudaUseFP16 = auto\ncudaUseNHWC = auto\n", encoding="utf-8")
        in_bin = tdp / "in.bin"
        out_bin = tdp / "out.bin"
        in_bin.write_bytes(np.ascontiguousarray(boards, dtype=np.uint8).tobytes())
        cmd = [
            str(katago),
            "evalraw",
            "-model",
            str(model),
            "-config",
            str(cfg),
            "-in",
            str(in_bin),
            "-out",
            str(out_bin),
            "-batch-size",
            str(batch_size),
            "-streams",
            str(streams),
            "-symmetries",
            str(symmetries),
            "-vcf",
            "0",
            "-no-shortcircuit",
            "-threads",
            "4",
        ]
        res = subprocess.run(cmd, env=env, text=True, capture_output=True, errors="replace", timeout=180.0)
        _require(
            res.returncode == 0,
            f"evalraw failed (B={batch_size}, fRms={force_fused_rms}, rc={res.returncode}):\n{res.stderr[-1200:]}",
        )
        raw = out_bin.read_bytes()
        _require(len(raw) == len(boards) * OUT_FLOATS * 4, f"Unexpected output bytes {len(raw)}")
        arr = np.frombuffer(raw, dtype=np.float32).reshape(len(boards), OUT_FLOATS).copy()
        telemetry = _parse_autotune_frms(res.stdout + "\n" + res.stderr)
        return arr, telemetry


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-end GPU accuracy & determinism guard for fused Residual+RMSNorm")
    ap.add_argument("--katago", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ref-katago", type=Path, default=None, help="Optional baseline binary for A/B accuracy check")
    ap.add_argument("--boards-npz", type=Path, default=None, help="Optional real 15x15 Freestyle .npz shard")
    ap.add_argument("--num-real", type=int, default=128)
    ap.add_argument("--streams", type=int, default=2)
    ap.add_argument("--min-top1", type=float, default=0.98)
    ap.add_argument("--min-ref-top1", type=float, default=0.97)
    ap.add_argument("--max-kl", type=float, default=5e-4)
    ap.add_argument("--max-val-mean", type=float, default=2.5e-3)
    args = ap.parse_args()

    synth, _ = make_synthetic_test_boards(n_random=64, seed=20261219)
    synth_non_term = synth[1:]  # skip row-0 immediate 5-in-a-row synthetic win
    num_real = 0
    if args.boards_npz is not None:
        _require(args.boards_npz.is_file(), f"Explicitly requested --boards-npz does not exist: {args.boards_npz}")
        real_b = _load_real_boards(args.boards_npz, args.num_real)
        num_real = int(len(real_b))
        boards = np.concatenate([real_b, synth_non_term], axis=0)
    else:
        boards = synth_non_term

    # 1. Verify default auto mode activates fused OUT+Res+RMSNorm at B=170 S=2
    out_auto, tel_auto = _run_evalraw(
        args.katago, args.model, boards, batch_size=170, streams=args.streams, symmetries=8, force_fused_rms=None
    )
    _check_valid_outputs(boards, out_auto, "auto_B170")
    _require(tel_auto["out_frms"] == 1, f"Expected default auto mode to enable OUT fRms=1, got {tel_auto}")

    # 2. Verify FORCE_FUSED_RMS=1 determinism across B=85 (graphExec) vs B=170 (chunkGraphExecs)
    out_f1_b85, tel_f1_b85 = _run_evalraw(
        args.katago, args.model, boards, batch_size=85, streams=args.streams, symmetries=8, force_fused_rms=1
    )
    out_f1_b170, tel_f1_b170 = _run_evalraw(
        args.katago, args.model, boards, batch_size=170, streams=args.streams, symmetries=8, force_fused_rms=1
    )
    _check_valid_outputs(boards, out_f1_b85, "f1_B85")
    _check_valid_outputs(boards, out_f1_b170, "f1_B170")
    _require(tel_f1_b85["out_frms"] == 1 and tel_f1_b85["dn_frms"] == 1, f"B85 fRms=1 not active: {tel_f1_b85}")
    _require(tel_f1_b170["out_frms"] == 1 and tel_f1_b170["dn_frms"] == 1, f"B170 fRms=1 not active: {tel_f1_b170}")
    b85_vs_b170 = compute_accuracy_metrics(out_f1_b85, out_f1_b170)
    _require(
        b85_vs_b170["value_max_diff"] == 0.0 and b85_vs_b170["policy_max_diff"] == 0.0,
        f"B85 vs B170 fused determinism mismatch: {b85_vs_b170}",
    )

    # 3. Verify fused (fRms=1) vs unfused (fRms=0) parity within candidate binary
    out_f0_b85, tel_f0_b85 = _run_evalraw(
        args.katago, args.model, boards, batch_size=85, streams=args.streams, symmetries=8, force_fused_rms=0
    )
    _check_valid_outputs(boards, out_f0_b85, "f0_B85")
    _require(tel_f0_b85["out_frms"] == 0 and tel_f0_b85["dn_frms"] == 0, f"fRms=0 not active: {tel_f0_b85}")
    f1_vs_f0 = compute_accuracy_metrics(out_f0_b85, out_f1_b85)
    _require(f1_vs_f0["top1_agreement"] >= args.min_top1, f"f1 vs f0 Top-1 {f1_vs_f0['top1_agreement']} < {args.min_top1}")
    _require(f1_vs_f0["policy_kl"] <= args.max_kl, f"f1 vs f0 KL {f1_vs_f0['policy_kl']} > {args.max_kl}")
    _require(
        f1_vs_f0["value_mean_diff"] <= args.max_val_mean,
        f"f1 vs f0 val_mean {f1_vs_f0['value_mean_diff']} > {args.max_val_mean}",
    )

    # 4. Verify 8-way D4 symmetry equivariance with fRms=1 (exclude forced multi-win ties
    #    where resultsBeforeNN deterministically selects the first winning move in raster order)
    non_forced_idx = np.flatnonzero(out_f1_b85[:, 3:].max(axis=1) < 0.99)
    _require(len(non_forced_idx) >= 16, f"Too few non-forced boards for D4 check: {len(non_forced_idx)}")
    sel_idx = non_forced_idx[: min(32, len(non_forced_idx))]
    sub_n = int(len(sel_idx))
    sub_b = boards[sel_idx]
    rot_stack = np.concatenate([rotate_packed_boards(sub_b, s) for s in range(8)], axis=0)
    rot_out, rot_tel = _run_evalraw(
        args.katago, args.model, rot_stack, batch_size=85, streams=args.streams, symmetries=8, force_fused_rms=1
    )
    _check_valid_outputs(rot_stack, rot_out, "d4_rot")
    _require(rot_tel["out_frms"] == 1 and rot_tel["dn_frms"] == 1, f"D4 rot fRms=1 not active: {rot_tel}")
    d4_val_max = 0.0
    d4_pol_max = 0.0
    for s in range(8):
        seg = rot_out[s * sub_n : (s + 1) * sub_n]
        exp_v = out_f1_b85[sel_idx, :3]
        exp_p = rotate_policy(out_f1_b85[sel_idx, 3:], s)
        dv = float(np.abs(seg[:, :3] - exp_v).max())
        dp = float(np.abs(seg[:, 3:] - exp_p).max())
        _require(np.isfinite(dv) and np.isfinite(dp), f"Non-finite D4 diff at sym={s}")
        d4_val_max = max(d4_val_max, dv)
        d4_pol_max = max(d4_pol_max, dp)
    _require(d4_val_max < 1e-4, f"D4 equivariance value drift {d4_val_max} >= 1e-4")
    _require(d4_pol_max < 1e-4, f"D4 equivariance policy drift {d4_pol_max} >= 1e-4")

    report: dict[str, object] = {
        "boards": int(len(boards)),
        "num_real_boards": num_real,
        "num_synth_boards": int(len(synth_non_term)),
        "auto_b170_telemetry": tel_auto,
        "f1_b85_telemetry": tel_f1_b85,
        "f1_b170_telemetry": tel_f1_b170,
        "distinct_tile_variants_covered": (
            tel_f1_b85["out_var"] != tel_f1_b170["out_var"] or tel_f1_b85["dn_var"] != tel_f1_b170["dn_var"]
        ),
        "b85_vs_b170_val_max_diff": b85_vs_b170["value_max_diff"],
        "b85_vs_b170_pol_max_diff": b85_vs_b170["policy_max_diff"],
        "f1_vs_f0": f1_vs_f0,
        "d4_equivariance_val_max_diff": d4_val_max,
        "d4_equivariance_pol_max_diff": d4_pol_max,
    }

    # 5. Optional comparison against unpatched baseline binary
    if args.ref_katago is not None:
        out_ref, tel_ref = _run_evalraw(
            args.ref_katago, args.model, boards, batch_size=85, streams=args.streams, symmetries=8, force_fused_rms=0
        )
        _check_valid_outputs(boards, out_ref, "ref_B85")
        vs_ref = compute_accuracy_metrics(out_ref, out_f1_b85)
        _require(
            vs_ref["top1_agreement"] >= args.min_ref_top1,
            f"vs ref Top-1 {vs_ref['top1_agreement']} < {args.min_ref_top1}",
        )
        _require(vs_ref["policy_kl"] <= args.max_kl, f"vs ref KL {vs_ref['policy_kl']} > {args.max_kl}")
        _require(
            vs_ref["value_mean_diff"] <= args.max_val_mean,
            f"vs ref val_mean {vs_ref['value_mean_diff']} > {args.max_val_mean}",
        )
        report["ref_telemetry"] = tel_ref
        report["cand_f1_vs_ref"] = vs_ref

    report["pass"] = True
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
