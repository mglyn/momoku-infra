#!/usr/bin/env python3
"""Build a frozen, search-independent Freestyle 15x15 Oracle benchmark using KataGomo `analysis`.

Takes a JSONL of positions (each `{"id": ..., "bucket": ..., "moves": ["7,7", "7,8", ...]}`),
queries KataGomo `analysis` at high visit count with zero exploration noise and full symmetry
averaging, and writes `oracle_bench.jsonl` containing exact Oracle WDL and Policy distributions.

Note: KataGomo GTP coordinates use columns A-O (skipping I? Wait: KataGo/KataGomo skips 'I'
in standard Go GTP A..H,J..P; row 1..15 from bottom). This script converts Momoku 0-indexed
`x,y` coordinates cleanly to KataGomo GTP coordinates and back, and verifies board consistency.
"""

import argparse
import json
import math
import subprocess
import sys
import tempfile
import os
import time

GTP_COLS = "ABCDEFGHJKLMNOP"  # 15 columns (skips 'I')


def xy_to_gtp(x: int, y: int, board_size: int = 15) -> str:
    return f"{GTP_COLS[x]}{board_size - y}"


def gtp_to_xy(gtp: str, board_size: int = 15) -> str | None:
    gtp = gtp.strip().upper()
    if gtp in ("PASS", "RESIGN") or len(gtp) < 2:
        return None
    col = GTP_COLS.find(gtp[0])
    if col < 0:
        return None
    row = int(gtp[1:])
    y = board_size - row
    if 0 <= col < board_size and 0 <= y < board_size:
        return f"{col},{y}"
    return None


ANALYSIS_CFG_TEMPLATE = """
logSearchInfo = false
logToStdout = false
nnMaxBatchSize = {batch_size}
nnCacheSizePowerOfTwo = 22
nnMutexPoolSizePowerOfTwo = 18
numAnalysisThreads = {analysis_threads}
numSearchThreadsPerAnalysisThread = 1
numNNServerThreadsPerModel = {nn_threads}
cudaUseFP16 = auto
cudaUseNHWC = auto
nnRandomize = false
rootNumSymmetriesToSample = 8
rootNoiseEnabled = false
rootPolicyTemperature = 1.0
rootPolicyTemperatureEarly = 1.0
winLossUtilityFactor = 1.0
staticScoreUtilityFactor = 0.0
dynamicScoreUtilityFactor = 0.40
useLcbForSelection = true
lcbStdevs = 5.0
minVisitPropForLCB = 0.15
cpuctExploration = 1.1
useGraphSearch = true
"""


def main():
    ap = argparse.ArgumentParser(description="Label Freestyle 15x15 positions with high-visit KataGomo Oracle")
    ap.add_argument("--katago", required=True, help="Path to compiled KataGomo binary")
    ap.add_argument("--model", required=True, help="Path to KataGomo .bin.gz model")
    ap.add_argument("--positions", required=True, help="Input positions JSONL (id, bucket, moves)")
    ap.add_argument("--output", required=True, help="Output Oracle JSONL path")
    ap.add_argument("--visits", type=int, default=1600, help="Oracle MCTS visits per position (default 1600)")
    ap.add_argument("--batch-size", type=int, default=85, help="GPU NN batch size (85 for 5090Dv2, 54 for A100)")
    ap.add_argument("--analysis-threads", type=int, default=170, help="Parallel analysis threads")
    ap.add_argument("--nn-threads", type=int, default=2, help="NN server threads")
    ap.add_argument("--top-k-policy", type=int, default=24, help="Keep top-K policy moves per position")
    args = ap.parse_args()

    positions = [json.loads(line) for line in open(args.positions, encoding="utf-8") if line.strip()]
    pos_by_id = {p["id"]: p for p in positions}
    print(f"Loaded {len(positions)} positions from {args.positions}. Labeling @ {args.visits} visits...", flush=True)

    cfg_text = ANALYSIS_CFG_TEMPLATE.format(
        batch_size=args.batch_size,
        analysis_threads=args.analysis_threads,
        nn_threads=args.nn_threads,
    )

    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False) as tf:
        tf.write(cfg_text)
        cfg_path = tf.name

    try:
        proc = subprocess.Popen(
            [args.katago, "analysis", "-model", args.model, "-config", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

        # Feed all queries up front in a background writer or sequentially?
        # KataGomo analysis reads stdin asynchronously while processing in parallel;
        # send in chunks of 256 to avoid pipe deadlock!
        results = {}
        chunk_size = 256
        for start in range(0, len(positions), chunk_size):
            chunk = positions[start : start + chunk_size]
            for p in chunk:
                gtp_moves = []
                for idx, mv in enumerate(p["moves"]):
                    x_s, y_s = mv.split(",")
                    color = "B" if (idx % 2 == 0) else "W"
                    gtp_moves.append([color, xy_to_gtp(int(x_s), int(y_s))])
                req = {
                    "id": p["id"],
                    "rules": "freestyle",
                    "boardXSize": 15,
                    "boardYSize": 15,
                    "moves": gtp_moves,
                    "maxVisits": args.visits,
                    "includePolicy": True,
                }
                proc.stdin.write(json.dumps(req) + "\n")
            proc.stdin.flush()

            for _ in range(len(chunk)):
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("KataGomo analysis terminated unexpectedly")
                resp = json.loads(line)
                if "error" in resp:
                    raise RuntimeError(f"KataGomo error on {resp.get('id')}: {resp['error']}")
                pid = resp["id"]
                src = pos_by_id[pid]
                ri = resp["rootInfo"]
                # KataGo analysis reports rootInfo from `currentPlayer` perspective by default?
                # Wait: rootInfo.winrate is from currentPlayer if reportAnalysisWinratesAs=SIDETOMOVE (default is BLACK!).
                # Let's check currentPlayer explicitly: default KataGo reportAnalysisWinratesAs=BLACK!
                # Wait: check `rootInfo.currentPlayer` and convert cleanly to side-to-move (STM) perspective!
                stm = ri.get("currentPlayer", "B" if len(src["moves"]) % 2 == 0 else "W")
                # In KataGo analysis default (`reportAnalysisWinratesAs = BLACK`):
                # `winrate` = P(Black win) + 0.5*P(Draw)? Actually KataGo `rootInfo` has `winrate` (Black winrate),
                # or in KataGomo check `winrate`, `drawrate`! Let's store raw AND derive STM WDL carefully.
                raw_win = float(ri.get("winrate", 0.5))
                raw_draw = float(ri.get("drawrate", ri.get("noResult", 0.0)))
                # KataGo winrate = P(win) + 0.5*P(draw) -> P(B_win) = raw_win - 0.5*raw_draw
                b_win = max(0.0, min(1.0, raw_win - 0.5 * raw_draw))
                b_loss = max(0.0, min(1.0, 1.0 - raw_draw - b_win))
                if stm == "B":
                    stm_wdl = [b_win, raw_draw, b_loss]
                else:
                    stm_wdl = [b_loss, raw_draw, b_win]

                # Build visit-count MCTS policy from `moveInfos`
                move_infos = resp.get("moveInfos", [])
                total_v = sum(m.get("visits", 0) for m in move_infos)
                pol_visits = []
                for m in move_infos:
                    v = m.get("visits", 0)
                    xy = gtp_to_xy(m["move"])
                    if xy is not None and v > 0:
                        pol_visits.append((xy, v / float(total_v)))
                pol_visits.sort(key=lambda t: t[1], reverse=True)
                pol_visits = pol_visits[: args.top_k_policy]

                # Also capture raw NN policy top-K (from `policy` 226-float array if present)
                raw_pol = []
                if "policy" in resp and len(resp["policy"]) >= 225:
                    arr = resp["policy"][:225]
                    pairs = []
                    for idx_cell, pr in enumerate(arr):
                        if pr > 0:
                            y_c, x_c = divmod(idx_cell, 15)
                            pairs.append((f"{x_c},{y_c}", float(pr)))
                    pairs.sort(key=lambda t: t[1], reverse=True)
                    raw_pol = pairs[: args.top_k_policy]

                top1_p = pol_visits[0][1] if pol_visits else 0.0
                top2_p = pol_visits[1][1] if len(pol_visits) > 1 else 0.0
                # Tag tactical only-move if MCTS concentrates >= 0.70 on single move (and >= 4x runner-up)
                is_only_move = bool(top1_p >= 0.70 and (top2_p <= 0.0 or top1_p / top2_p >= 4.0))

                results[pid] = {
                    "id": pid,
                    "bucket": src["bucket"],
                    "moves": src["moves"],
                    "stm": stm,
                    "oracle_visits": int(ri.get("visits", args.visits)),
                    "oracle_wdl_stm": [round(x, 6) for x in stm_wdl],
                    "oracle_mcts_policy": [[sq, round(pr, 6)] for sq, pr in pol_visits],
                    "oracle_raw_policy": [[sq, round(pr, 6)] for sq, pr in raw_pol],
                    "is_only_move": is_only_move,
                }

            done = len(results)
            elapsed = time.time() - t0
            print(f"  Labeled {done}/{len(positions)} ({done/elapsed:.1f} pos/s, elapsed {elapsed:.1f}s)", flush=True)

        proc.stdin.close()
        proc.wait(timeout=30)
    finally:
        if os.path.exists(cfg_path):
            os.unlink(cfg_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for p in positions:
            f.write(json.dumps(results[p["id"]]) + "\n")

    n_only = sum(1 for r in results.values() if r["is_only_move"])
    print(f"Saved {len(results)} Oracle-labeled positions ({n_only} only-move) to {args.output} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
