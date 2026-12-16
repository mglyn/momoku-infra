"""Run a same-binary Mix9sVQ STC and, on audited acceptance only, held-out LTC."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def identities(engine, base, candidate):
    engine_hash = digest(engine)
    base_hash, candidate_hash = digest(base), digest(candidate)
    if base_hash == candidate_hash:
        raise ValueError("Identical weight files")
    return {"base_sha256": engine_hash, "cand_sha256": engine_hash,
            "base_NNUEFile_sha256": base_hash, "cand_NNUEFile_sha256": candidate_hash}


def check_result(directory, preset, book, expected, workers):
    report = json.loads((directory / "report.json").read_text())
    audit = json.loads((directory / "audit.json").read_text())
    if audit["status"] != "PASS" or audit["games_sha256"] != report["games_sha256"]:
        raise ValueError("Missing matching PASS audit")
    tc, cap, seconds = {"stc": ("10+0.1", 10000, 10), "ltc": ("60+0.6", 8000, 60)}[preset]
    required = dict(expected, preset=preset, mode="clock", tc=tc, rule="freestyle",
                    nnue_sha256=expected["base_NNUEFile_sha256"], openings_sha256=digest(book),
                    planned_pairs=cap, elo0=0, elo1=8, alpha=.05, beta=.05,
                    workers=workers, time_forfeits=0, run_errors=[])
    for key, value in required.items():
        if report.get(key) != value:
            raise ValueError(f"Unexpected {key} in {directory}")
    for side in ("base", "cand"):
        if report[side + "_options"] != {"Threads": 1, "Hash": 32, "NNUEFile": report[side + "_NNUEFile"]}:
            raise ValueError(f"Unexpected {side} settings")
    probe = report["nps_probe"]
    if probe["concurrency"] != workers or min(probe["median_nps"], report["reference_nps"]) <= 0:
        raise ValueError("Bad NPS calibration")
    clock = 1000 * seconds * report["reference_nps"] / probe["median_nps"]
    if not all(math.isclose(x, y, abs_tol=.051) for x, y in
               zip(report["tc_ms"], [clock, clock / 100], strict=True)):
        raise ValueError("Clock differs from calibration")
    return report["sprt"]["status"]


def run(root, engine, base, candidate, output, workers):
    available = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count()
    if not 1 <= workers <= min(32, (os.cpu_count() or 1)//2, available or 1):
        raise ValueError("Workers must fit the CPU affinity, half the host threads and the 32-worker limit")
    expected = identities(engine, base, candidate)
    output.mkdir(parents=True, exist_ok=False)
    harness = [sys.executable, "-u", str(root / "scripts/momoku_tune.py")]
    for preset, book in (("stc", "stc_tune_256.json"), ("ltc", "ltc_validate_256.json")):
        if identities(engine, base, candidate) != expected:
            raise ValueError("Engine or weights changed between stages")
        directory = output / preset
        openings = root / "bench/openings" / book
        subprocess.run(harness + ["match", "--preset", preset, "--mode", "clock",
                       "--base", str(engine), "--cand", str(engine), "--nnue", str(base),
                       "--cand-opt", f"NNUEFile={candidate}", "--workers", str(workers),
                       "--openings", str(openings), "--output", str(directory)], cwd=root, check=True)
        subprocess.run(harness + ["verify-games", "--dir", str(directory), "--no-write"],
                       cwd=root, check=True)
        result = check_result(directory, preset, openings, expected, workers)
        print(f"{preset}: {result} | {directory / 'report.html'}", flush=True)
        if result != "H1_ACCEPTED":
            return result
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("momoku", "engine", "base", "candidate", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    run(args.momoku.resolve(), args.engine.resolve(), args.base.resolve(),
        args.candidate.resolve(), args.output.resolve(), args.workers)
