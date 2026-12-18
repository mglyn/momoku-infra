#!/usr/bin/env python3
"""End-to-end GPU accuracy & deadlock guard for KataGomo MCTS NNEvaluator optimizations.

Verifies on 15x15 Freestyle positions via `katago analysis` (`includePolicy=true`,
`analysisWideRootNoise=0.0`, `nnRandomize=false`):
  1. Single-visit exact parity (tactical short-circuit + stream-aware coalescing +
     zero-malloc serve vs all opt-out flags = 1) across tactical wins (5-in-a-row,
     live-4) and midgame/real boards:
     - Root winrate diff < 1e-6, full policy diff < 1e-6, 100% identical top-1 policy
     - Confirms tactical short-circuit fires (`shortCircuit > 0`)
  2. Multi-visit (32 visits) concurrent parity across default + real boards:
     - Exact raw root policy (< 1e-6) for both coalesce+fastServe and full-opt paths
     - Exact forced wins & winning moves on tactical positions (`q_five`, `q_live4`)
     - Bounded root winrate (< 2e-2) and visit-distribution L1 consistency (matching
       natural multi-visit search tie-break variance; short-circuited proven wins carry
       zero uncertainty)
  3. Full-batch concurrent coalescing stress (`B=4`, `S=2`, `numAnalysisThreads=8`)
     confirming `fullBatches > 0` and exact 1-visit parity (< 1e-6).
  4. Low-concurrency deadlock guard (`numAnalysisThreads=1`, `B=85`, `S=2`) proving
     stream-aware coalescing flushes partial batches immediately when `numOngoingEvals == 0`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

BOARD_SIZE = 15
COLS = "ABCDEFGHJKLMNOP"  # GTP skips 'I'


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _visit_distribution(resp: dict) -> dict[str, float]:
    infos = resp.get("moveInfos", [])
    total = sum(int(m.get("visits", 0)) for m in infos)
    if total <= 0:
        return {}
    return {str(m["move"]): int(m.get("visits", 0)) / float(total) for m in infos}


def _visit_l1_diff(r0: dict, r1: dict) -> float:
    d0 = _visit_distribution(r0)
    d1 = _visit_distribution(r1)
    keys = set(d0) | set(d1)
    return 0.5 * sum(abs(d0.get(k, 0.0) - d1.get(k, 0.0)) for k in keys)


def rc_to_gtp(r: int, c: int) -> str:
    if not (0 <= r < BOARD_SIZE and 0 <= c < BOARD_SIZE):
        raise ValueError(f"Out of bounds (r={r}, c={c}) for {BOARD_SIZE}x{BOARD_SIZE}")
    return f"{COLS[c]}{BOARD_SIZE - r}"


def packed_board_to_initial_stones(own_opp_packed: np.ndarray) -> tuple[list[list[str]], str]:
    """Convert a single (2, 29) big-endian packed board (own=side-to-move, opp) to GTP stones."""
    own = np.unpackbits(own_opp_packed[0], count=BOARD_SIZE * BOARD_SIZE, bitorder="big")
    opp = np.unpackbits(own_opp_packed[1], count=BOARD_SIZE * BOARD_SIZE, bitorder="big")
    if int((own & opp).sum()) != 0:
        raise ValueError("Overlapping own/opp stones in packed board")
    # Own is side-to-move ("B" if equal stones, "W" if opp has +1 stone; default "B" otherwise)
    stm = "W" if int(opp.sum()) == int(own.sum()) + 1 else "B"
    other = "B" if stm == "W" else "W"
    stones: list[list[str]] = []
    for idx in np.flatnonzero(own):
        stones.append([stm, rc_to_gtp(int(idx) // BOARD_SIZE, int(idx) % BOARD_SIZE)])
    for idx in np.flatnonzero(opp):
        stones.append([other, rc_to_gtp(int(idx) // BOARD_SIZE, int(idx) % BOARD_SIZE)])
    return stones, stm


def build_default_queries() -> list[dict]:
    """Build deterministic tactical (5-in-a-row, live-4, VCF) + midgame Freestyle 15x15 queries."""
    return [
        # Immediate 5-in-a-row win: Black has 4 at H8,J8,K8,L8, White blocks G8 -> M8 wins immediately
        {
            "id": "q_five",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 16,
            "includePolicy": True,
            "moves": [],
            "initialStones": [
                ["B", "H8"], ["B", "J8"], ["B", "K8"], ["B", "L8"],
                ["W", "G8"], ["W", "H6"], ["W", "J6"], ["W", "K6"],
            ],
            "initialPlayer": "B",
        },
        # Immediate open-4 win: Black has open-3 at H8,J8,K8, White has no 4 -> L8/G8 makes open-4
        {
            "id": "q_live4",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 16,
            "includePolicy": True,
            "moves": [],
            "initialStones": [
                ["B", "H8"], ["B", "J8"], ["B", "K8"],
                ["W", "D4"], ["W", "E4"], ["W", "F4"],
            ],
            "initialPlayer": "B",
        },
        # Normal midgames (non-shortcircuit path, tests bit-exactness across multi-visit search)
        {
            "id": "q_mid1",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 32,
            "includePolicy": True,
            "moves": [],
            "initialStones": [
                ["B", "H8"], ["W", "J9"], ["B", "J8"], ["W", "G8"], ["B", "H9"], ["W", "H7"],
            ],
            "initialPlayer": "B",
        },
        {
            "id": "q_mid2",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 32,
            "includePolicy": True,
            "moves": [],
            "initialStones": [
                ["B", "H8"], ["W", "J8"], ["B", "J9"], ["W", "G7"],
                ["B", "G9"], ["W", "H9"], ["B", "K8"], ["W", "F9"],
            ],
            "initialPlayer": "B",
        },
        {
            "id": "q_mid3",
            "rules": {"basicRule": "FREESTYLE"},
            "boardXSize": 15,
            "boardYSize": 15,
            "maxVisits": 32,
            "includePolicy": True,
            "moves": [],
            "initialStones": [
                ["B", "H8"], ["W", "H9"], ["B", "J8"], ["W", "G8"], ["B", "J7"],
                ["W", "K6"], ["B", "G7"], ["W", "H7"], ["B", "K8"], ["W", "L8"],
            ],
            "initialPlayer": "B",
        },
    ]


def _run_analysis(
    katago: Path,
    model: Path,
    cfg: Path,
    queries: list[dict],
    extra_env: dict[str, str],
    *,
    timeout_s: float = 120.0,
) -> tuple[dict[str, dict], str]:
    req = "\n".join(json.dumps(q) for q in queries) + "\n"
    env = dict(os.environ, **extra_env)
    res = subprocess.run(
        [str(katago), "analysis", "-model", str(model), "-config", str(cfg)],
        input=req,
        text=True,
        capture_output=True,
        env=env,
        timeout=timeout_s,
    )
    if res.returncode != 0:
        raise RuntimeError(f"katago analysis failed (rc={res.returncode}):\n{res.stderr[-1500:]}")
    out: dict[str, dict] = {}
    for ln in res.stdout.splitlines():
        ln = ln.strip()
        if ln.startswith("{"):
            j = json.loads(ln)
            if "error" in j:
                raise RuntimeError(f"katago analysis error for id={j.get('id')!r}: {j['error']}")
            out[j["id"]] = j
    if len(out) != len(queries):
        raise RuntimeError(f"Expected {len(queries)} analysis responses, got {len(out)}")
    return out, res.stderr


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end GPU accuracy & deadlock guard for MCTS NNEvaluator opt")
    ap.add_argument("--katago", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--boards-npz", type=Path, help="Optional real .npz shard to sample additional Freestyle boards")
    ap.add_argument("--num-real", type=int, default=32, help="Number of real boards to include if --boards-npz is set")
    ap.add_argument("--batch-size", type=int, default=85)
    ap.add_argument("--streams", type=int, default=2)
    args = ap.parse_args(argv)

    queries = build_default_queries()
    if args.boards_npz is not None:
        with np.load(args.boards_npz, allow_pickle=False) as d:
            real_b = np.ascontiguousarray(d["binaryInputNCHWPacked"][: args.num_real, 1:3, :], dtype=np.uint8)
        for i in range(len(real_b)):
            stones, stm = packed_board_to_initial_stones(real_b[i])
            queries.append(
                {
                    "id": f"q_real_{i}",
                    "rules": {"basicRule": "FREESTYLE"},
                    "boardXSize": 15,
                    "boardYSize": 15,
                    "maxVisits": 16,
                    "includePolicy": True,
                    "moves": [],
                    "initialStones": stones,
                    "initialPlayer": stm,
                }
            )

    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        cfg_multi = tdp / "an_multi.cfg"
        cfg_multi.write_text(
            f"nnMaxBatchSize = {args.batch_size}\n"
            f"numNNServerThreadsPerModel = {args.streams}\n"
            f"numAnalysisThreads = 8\n"
            f"numSearchThreadsPerAnalysisThread = 1\n"
            f"nnRandomize = false\n"
            f"analysisWideRootNoise = 0.0\n"
            f"nnCacheSizePowerOfTwo = 16\n"
            f"cudaUseFP16 = auto\n"
            f"cudaUseNHWC = auto\n"
            f"logToStderr = true\n",
            encoding="utf-8",
        )
        cfg_single = tdp / "an_single.cfg"
        cfg_single.write_text(
            f"nnMaxBatchSize = {args.batch_size}\n"
            f"numNNServerThreadsPerModel = {args.streams}\n"
            f"numAnalysisThreads = 1\n"
            f"numSearchThreadsPerAnalysisThread = 1\n"
            f"nnRandomize = false\n"
            f"analysisWideRootNoise = 0.0\n"
            f"nnCacheSizePowerOfTwo = 16\n"
            f"cudaUseFP16 = auto\n"
            f"cudaUseNHWC = auto\n"
            f"logToStderr = true\n",
            encoding="utf-8",
        )

        cfg_fullbatch = tdp / "an_fullbatch.cfg"
        cfg_fullbatch.write_text(
            f"nnMaxBatchSize = 4\n"
            f"numNNServerThreadsPerModel = {args.streams}\n"
            f"numAnalysisThreads = 8\n"
            f"numSearchThreadsPerAnalysisThread = 1\n"
            f"nnRandomize = false\n"
            f"analysisWideRootNoise = 0.0\n"
            f"nnCacheSizePowerOfTwo = 16\n"
            f"cudaUseFP16 = auto\n"
            f"cudaUseNHWC = auto\n"
            f"logToStderr = true\n",
            encoding="utf-8",
        )

        legacy_env = {
            "KATAGO_NNEVAL_NO_SHORTCIRCUIT": "1",
            "KATAGO_NNEVAL_NO_COALESCE": "1",
            "KATAGO_NNEVAL_NO_FASTSERVE": "1",
            "KATAGO_NNEVAL_VERBOSE": "1",
        }
        opt_all_env = {
            "KATAGO_NNEVAL_NO_SHORTCIRCUIT": "0",
            "KATAGO_NNEVAL_NO_COALESCE": "0",
            "KATAGO_NNEVAL_NO_FASTSERVE": "0",
            "KATAGO_NNEVAL_VERBOSE": "1",
        }
        opt_cf_env = {
            "KATAGO_NNEVAL_NO_SHORTCIRCUIT": "1",
            "KATAGO_NNEVAL_NO_COALESCE": "0",
            "KATAGO_NNEVAL_NO_FASTSERVE": "0",
            "KATAGO_NNEVAL_VERBOSE": "1",
        }
        v1_queries = [dict(q, maxVisits=1) for q in queries]

        # 1. Single-visit exact parity (all optimizations ON vs legacy) across all queries
        ref_v1, _ = _run_analysis(args.katago, args.model, cfg_multi, v1_queries, legacy_env)
        opt_v1, opt_v1_err = _run_analysis(args.katago, args.model, cfg_multi, v1_queries, opt_all_env)

        max_wr_diff = 0.0
        max_pol_diff = 0.0
        for q in v1_queries:
            qid = q["id"]
            r0, r1 = ref_v1[qid], opt_v1[qid]
            wr0, wr1 = float(r0["rootInfo"]["winrate"]), float(r1["rootInfo"]["winrate"])
            p0 = np.asarray(r0["policy"], dtype=np.float64)
            p1 = np.asarray(r1["policy"], dtype=np.float64)
            _require(bool(np.isfinite(wr1) and np.isfinite(p1).all()), f"{qid}: non-finite output")
            max_wr_diff = max(max_wr_diff, abs(wr0 - wr1))
            max_pol_diff = max(max_pol_diff, float(np.abs(p0 - p1).max()))
            _require(
                int(np.argmax(p0)) == int(np.argmax(p1)),
                f"{qid}: v1 top policy move diverged ({int(np.argmax(p0))} vs {int(np.argmax(p1))})",
            )

        _require(max_wr_diff < 1e-6, f"v1 root winrate diverged: {max_wr_diff}")
        _require(max_pol_diff < 1e-6, f"v1 policy diverged: {max_pol_diff}")

        # Confirm tactical short-circuit actually fired
        m_stat = re.search(r"\[NNEVAL_OPT\] nonCache=(\d+) shortCircuit=(\d+)", opt_v1_err)
        sc_count = int(m_stat.group(2)) if m_stat else 0
        _require(sc_count > 0, f"Expected tactical short-circuit to fire on winning queries, got {sc_count}")

        # 2. Multi-visit (32 visits) concurrent parity across default + up to 8 real boards
        multi_queries = [dict(q, maxVisits=32) for q in queries[: min(len(queries), 13)]]
        ref_m, _ = _run_analysis(args.katago, args.model, cfg_multi, multi_queries, legacy_env)
        cf_m, _ = _run_analysis(args.katago, args.model, cfg_multi, multi_queries, opt_cf_env)
        mv_cf_wr_diff = 0.0
        mv_cf_pol_diff = 0.0
        mv_cf_visit_tvd_sum = 0.0
        for q in multi_queries:
            qid = q["id"]
            r0, r1 = ref_m[qid], cf_m[qid]
            mv_cf_wr_diff = max(mv_cf_wr_diff, abs(float(r0["rootInfo"]["winrate"]) - float(r1["rootInfo"]["winrate"])))
            mv_cf_pol_diff = max(
                mv_cf_pol_diff,
                float(np.abs(np.asarray(r0["policy"], dtype=np.float64) - np.asarray(r1["policy"], dtype=np.float64)).max()),
            )
            mv_cf_visit_tvd_sum += _visit_l1_diff(r0, r1)
            if qid in ("q_five", "q_live4"):
                _require(float(r1["rootInfo"]["winrate"]) > 0.999999, f"{qid}: tactical win lost")
                _require(r0["moveInfos"][0]["move"] == r1["moveInfos"][0]["move"], f"{qid}: tactical move diverged")
        mv_cf_visit_tvd_mean = mv_cf_visit_tvd_sum / len(multi_queries)
        _require(mv_cf_pol_diff < 1e-6, f"Multi-visit coalesce+fastServe policy diverged: {mv_cf_pol_diff}")
        _require(mv_cf_wr_diff < 2e-2, f"Multi-visit coalesce+fastServe winrate diverged: {mv_cf_wr_diff}")
        _require(mv_cf_visit_tvd_mean < 0.25, f"Multi-visit coalesce+fastServe visit TVD too high: {mv_cf_visit_tvd_mean}")

        # 3. Multi-visit soundness with all optimizations ON (including short-circuit)
        opt_m, opt_m_err = _run_analysis(args.katago, args.model, cfg_multi, multi_queries, opt_all_env)
        m_stat_m = re.search(r"\[NNEVAL_OPT\] nonCache=(\d+) shortCircuit=(\d+)", opt_m_err)
        sc_multi = int(m_stat_m.group(2)) if m_stat_m else 0
        _require(sc_multi > 0, f"Expected multi-visit short-circuit hits > 0, got {sc_multi}")
        mv_all_pol_diff = 0.0
        mv_all_wr_diff = 0.0
        mv_all_visit_tvd_sum = 0.0
        for q in multi_queries:
            qid = q["id"]
            r0, r1 = ref_m[qid], opt_m[qid]
            mv_all_wr_diff = max(mv_all_wr_diff, abs(float(r0["rootInfo"]["winrate"]) - float(r1["rootInfo"]["winrate"])))
            mv_all_pol_diff = max(
                mv_all_pol_diff,
                float(np.abs(np.asarray(r0["policy"], dtype=np.float64) - np.asarray(r1["policy"], dtype=np.float64)).max()),
            )
            mv_all_visit_tvd_sum += _visit_l1_diff(r0, r1)
            if qid in ("q_five", "q_live4"):
                _require(float(r1["rootInfo"]["winrate"]) > 0.999999, f"{qid}: tactical win lost")
                _require(r0["moveInfos"][0]["move"] == r1["moveInfos"][0]["move"], f"{qid}: tactical move diverged")
        mv_all_visit_tvd_mean = mv_all_visit_tvd_sum / len(multi_queries)
        _require(mv_all_pol_diff < 1e-6, f"Multi-visit root policy diverged: {mv_all_pol_diff}")
        _require(mv_all_wr_diff < 2e-2, f"Multi-visit winrate drift too large: {mv_all_wr_diff}")
        _require(mv_all_visit_tvd_mean < 0.25, f"Multi-visit all-opt visit TVD too high: {mv_all_visit_tvd_mean}")

        # 4. Full-batch concurrent coalescing stress (B=4, S=2, 8 threads) -> verifies fullBatches > 0
        # Compare against a B=4 legacy baseline so FastCuda autotune kernel selection matches identically.
        ref_fb, _ = _run_analysis(
            args.katago, args.model, cfg_fullbatch, v1_queries, legacy_env, timeout_s=60.0
        )
        fb_out, fb_err = _run_analysis(
            args.katago, args.model, cfg_fullbatch, v1_queries, opt_all_env, timeout_s=60.0
        )
        m_fb = re.search(
            r"\[NNEVAL_OPT\] nonCache=(\d+) shortCircuit=(\d+) fullBatches=(\d+) partBatches=(\d+)",
            fb_err,
        )
        full_batches_stress = int(m_fb.group(3)) if m_fb else 0
        _require(full_batches_stress > 0, f"Expected fullBatches > 0 in B=4 stress run, got {full_batches_stress}")
        fb_wr_diff = max(
            abs(float(fb_out[q["id"]]["rootInfo"]["winrate"]) - float(ref_fb[q["id"]]["rootInfo"]["winrate"]))
            for q in v1_queries
        )
        _require(fb_wr_diff < 1e-6, f"Full-batch stress winrate drift: {fb_wr_diff}")

        # 5. Low-concurrency deadlock guard: 1 analysis thread with B=85, S=2 must finish promptly
        single_out, _ = _run_analysis(
            args.katago,
            args.model,
            cfg_single,
            v1_queries[:3],
            opt_all_env,
            timeout_s=60.0,
        )
        single_wr_diff = max(
            abs(float(single_out[q["id"]]["rootInfo"]["winrate"]) - float(ref_v1[q["id"]]["rootInfo"]["winrate"]))
            for q in v1_queries[:3]
        )
        _require(single_wr_diff < 1e-6, f"Single-thread coalescing parity drift: {single_wr_diff}")

    report = {
        "queries": len(queries),
        "multi_queries": len(multi_queries),
        "short_circuit_hits_v1": sc_count,
        "short_circuit_hits_multi": sc_multi,
        "full_batches_stress": full_batches_stress,
        "v1_max_wr_diff": max_wr_diff,
        "v1_max_pol_diff": max_pol_diff,
        "full_batch_stress_wr_diff": fb_wr_diff,
        "mv_coalesce_fastserve_wr_diff": mv_cf_wr_diff,
        "mv_coalesce_fastserve_pol_diff": mv_cf_pol_diff,
        "mv_coalesce_fastserve_visit_tvd_mean": mv_cf_visit_tvd_mean,
        "mv_all_wr_diff": mv_all_wr_diff,
        "mv_all_pol_diff": mv_all_pol_diff,
        "mv_all_visit_tvd_mean": mv_all_visit_tvd_mean,
        "single_thread_wr_diff": single_wr_diff,
        "pass": True,
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
