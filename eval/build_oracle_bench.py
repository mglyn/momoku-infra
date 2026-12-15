#!/usr/bin/env python3
"""Build a frozen, search-independent Freestyle 15x15 Oracle benchmark using KataGomo `analysis`.

Hardened v8 checks:
  - Rejects duplicate input position IDs and validates non-overlapping board moves.
  - REQUIRES `rootInfo.currentPlayer` present and matching move-count parity (`B` on even ply, `W` on odd ply).
  - Rejects any `moveInfos` candidate that points to an occupied square.
  - Keeps `drawrate` strictly separate from unverified `noResult` (uses `rootInfo.drawrate` or
    visit-weighted `moveInfos[*].drawrate`, recording `draw_diag` explicitly).
  - Uses a background writer thread + reader timeout to prevent stdin/stdout pipe deadlocks.
"""

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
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


def load_unique_positions(path: str) -> tuple[list[dict], dict[str, dict]]:
    """Load positions JSONL and reject duplicate IDs."""
    positions = []
    pos_by_id: dict[str, dict] = {}
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            p = json.loads(line)
            pid = p.get("id")
            if pid is None or pid == "":
                raise ValueError(f"Missing position id at line {lineno} of {path}")
            if pid in pos_by_id:
                raise ValueError(f"Duplicate Oracle position id={pid!r} at line {lineno} of {path}")
            positions.append(p)
            pos_by_id[pid] = p
    return positions, pos_by_id


def parse_oracle_response(src: dict, resp: dict, top_k_policy: int = 24, default_visits: int = 1600) -> dict:
    """Validate and parse a single KataGomo analysis response against its input position."""
    if "error" in resp:
        raise RuntimeError(f"KataGomo error on {resp.get('id')}: {resp['error']}")
    pid = resp["id"]
    if pid != src["id"]:
        raise RuntimeError(f"Response id mismatch: expected {src['id']!r}, got {pid!r}")

    occupied = set()
    for mv in src["moves"]:
        x_s, y_s = mv.split(",")
        x, y = int(x_s), int(y_s)
        if not (0 <= x < 15 and 0 <= y < 15):
            raise ValueError(f"Oracle position id={pid!r} has out-of-bounds move {mv!r}")
        key = f"{x},{y}"
        if key in occupied:
            raise ValueError(f"Oracle position id={pid!r} has duplicate move {mv!r}")
        occupied.add(key)

    ri = resp["rootInfo"]
    expected_stm = "B" if (len(src["moves"]) % 2 == 0) else "W"
    got_stm = ri.get("currentPlayer")
    if got_stm is None:
        raise RuntimeError(f"Oracle response id={pid!r} missing mandatory rootInfo.currentPlayer")
    if got_stm != expected_stm:
        raise RuntimeError(
            f"Oracle STM mismatch on id={pid!r}: len(moves)={len(src['moves'])} expects {expected_stm}, got {got_stm}"
        )
    stm = expected_stm

    if "winrate" not in ri:
        raise ValueError(f"Oracle response id={pid!r} missing rootInfo.winrate")
    stm_wr = float(ri["winrate"])
    if not math.isfinite(stm_wr) or stm_wr < -1e-4 or stm_wr > 1.0 + 1e-4:
        raise ValueError(f"Oracle response id={pid!r} has invalid winrate={stm_wr}")
    stm_wr = max(0.0, min(1.0, stm_wr))

    move_infos = resp.get("moveInfos", [])
    total_v = sum(int(m.get("visits", 0)) for m in move_infos)

    missing_dr_moves = 0
    if "drawrate" in ri:
        raw_draw = float(ri["drawrate"])
        draw_source = "root_drawrate"
    elif total_v > 0:
        acc_d = 0.0
        v_with_dr = 0
        for m in move_infos:
            v = int(m.get("visits", 0))
            if v <= 0:
                continue
            if "drawrate" in m:
                acc_d += v * float(m["drawrate"])
                v_with_dr += v
            else:
                missing_dr_moves += 1
        if v_with_dr == 0:
            raw_draw = 0.0
            draw_source = "missing_all_move_drawrate"
        elif missing_dr_moves > 0:
            raw_draw = acc_d / float(v_with_dr)
            draw_source = "moveInfos_partial_drawrate"
        else:
            raw_draw = acc_d / float(total_v)
            draw_source = "moveInfos_weighted_drawrate"
    else:
        raw_draw = 0.0
        draw_source = "missing_zero_visits"

    if not math.isfinite(raw_draw):
        raise ValueError(f"Oracle response id={pid!r} has non-finite drawrate={raw_draw}")

    max_feasible_draw = 2.0 * min(stm_wr, 1.0 - stm_wr)
    clamped_draw = max(0.0, min(max_feasible_draw, raw_draw))
    draw_clamped = abs(clamped_draw - raw_draw) > 1e-7

    stm_w = stm_wr - 0.5 * clamped_draw
    stm_l = 1.0 - stm_wr - 0.5 * clamped_draw
    stm_wdl = [stm_w, clamped_draw, stm_l]

    pol_visits = []
    if total_v > 0:
        for m in move_infos:
            v = int(m.get("visits", 0))
            xy = gtp_to_xy(m["move"])
            if xy is not None and v > 0:
                if xy in occupied:
                    raise ValueError(
                        f"Oracle response id={pid!r} returned occupied move {m['move']} ({xy}) in moveInfos!"
                    )
                pol_visits.append((xy, v / float(total_v)))
        pol_visits.sort(key=lambda t: t[1], reverse=True)
        pol_visits = pol_visits[:top_k_policy]

    raw_pol = []
    if "policy" in resp and len(resp["policy"]) >= 225:
        arr = resp["policy"][:225]
        pairs = []
        for idx_cell, pr in enumerate(arr):
            if pr > 0:
                y_c, x_c = divmod(idx_cell, 15)
                sq = f"{x_c},{y_c}"
                if sq not in occupied:
                    pairs.append((sq, float(pr)))
        pairs.sort(key=lambda t: t[1], reverse=True)
        raw_pol = pairs[:top_k_policy]

    top1_p = pol_visits[0][1] if pol_visits else 0.0
    top2_p = pol_visits[1][1] if len(pol_visits) > 1 else 0.0
    is_only_move = bool(top1_p >= 0.70 and (top2_p <= 0.0 or top1_p / top2_p >= 4.0))

    return {
        "id": pid,
        "bucket": src["bucket"],
        "moves": src["moves"],
        "stm": stm,
        "oracle_visits": int(ri.get("visits", default_visits)),
        "oracle_wdl_stm": [round(x, 6) for x in stm_wdl],
        "oracle_mcts_policy": [[sq, round(pr, 6)] for sq, pr in pol_visits],
        "oracle_raw_policy": [[sq, round(pr, 6)] for sq, pr in raw_pol],
        "is_only_move": is_only_move,
        "draw_diag": {
            "source": draw_source,
            "missing_moves": missing_dr_moves,
            "clamped": draw_clamped,
            "raw_draw": round(raw_draw, 6),
            "root_noResult": round(float(ri["noResult"]), 6) if "noResult" in ri else None,
        },
    }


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
useLcbForSelection = true
lcbStdevs = 5.0
minVisitPropForLCB = 0.15
cpuctExploration = 1.1
reportAnalysisWinratesAs = SIDETOMOVE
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
    ap.add_argument("--response-timeout", type=float, default=180.0, help="Timeout waiting for next analysis response")
    args = ap.parse_args()

    positions, pos_by_id = load_unique_positions(args.positions)
    print(f"Loaded {len(positions)} unique positions from {args.positions}. Labeling @ {args.visits} visits...", flush=True)

    cfg_text = ANALYSIS_CFG_TEMPLATE.format(
        batch_size=args.batch_size,
        analysis_threads=args.analysis_threads,
        nn_threads=args.nn_threads,
    )

    t0 = time.time()
    with tempfile.NamedTemporaryFile("w", suffix=".cfg", delete=False) as tf:
        tf.write(cfg_text)
        cfg_path = tf.name

    proc = None
    try:
        proc = subprocess.Popen(
            [args.katago, "analysis", "-model", args.model, "-config", cfg_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
        )

        resp_q: queue.Queue[str | None] = queue.Queue(maxsize=1024)
        writer_err: list[BaseException] = []

        def _reader():
            try:
                for ln in proc.stdout:
                    resp_q.put(ln)
            finally:
                resp_q.put(None)

        def _writer():
            try:
                for p in positions:
                    gtp_moves = []
                    for idx, mv in enumerate(p["moves"]):
                        x_s, y_s = mv.split(",")
                        color = "B" if (idx % 2 == 0) else "W"
                        gtp_moves.append([color, xy_to_gtp(int(x_s), int(y_s))])
                    req = {
                        "id": p["id"],
                        "rules": {"basicRule": "FREESTYLE"},
                        "boardXSize": 15,
                        "boardYSize": 15,
                        "moves": gtp_moves,
                        "maxVisits": args.visits,
                        "includePolicy": True,
                    }
                    proc.stdin.write(json.dumps(req) + "\n")
                    proc.stdin.flush()
                proc.stdin.close()
            except BaseException as exc:
                writer_err.append(exc)

        rt = threading.Thread(target=_reader, daemon=True)
        wt = threading.Thread(target=_writer, daemon=True)
        rt.start()
        wt.start()

        results = {}
        while len(results) < len(positions):
            if writer_err:
                raise RuntimeError(f"Oracle writer thread failed: {writer_err[0]}") from writer_err[0]
            try:
                line = resp_q.get(timeout=args.response_timeout)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"KataGomo Oracle timed out after {args.response_timeout:.1f}s ({len(results)}/{len(positions)})"
                ) from exc
            if line is None:
                raise RuntimeError(f"KataGomo analysis terminated unexpectedly ({len(results)}/{len(positions)})")
            if not line.strip():
                continue
            resp = json.loads(line)
            pid = resp.get("id")
            if pid not in pos_by_id:
                raise RuntimeError(f"Unexpected response id={pid!r}")
            if pid in results:
                raise RuntimeError(f"Duplicate response id={pid!r}")
            results[pid] = parse_oracle_response(
                pos_by_id[pid], resp, top_k_policy=args.top_k_policy, default_visits=args.visits
            )
            if len(results) % 256 == 0 or len(results) == len(positions):
                elapsed = max(1e-6, time.time() - t0)
                print(
                    f"  Labeled {len(results)}/{len(positions)} ({len(results)/elapsed:.1f} pos/s, elapsed {elapsed:.1f}s)",
                    flush=True,
                )

        wt.join(timeout=30)
        if writer_err:
            raise RuntimeError(f"Oracle writer thread failed: {writer_err[0]}") from writer_err[0]
        rc = proc.wait(timeout=30)
        if rc != 0:
            raise RuntimeError(f"KataGomo analysis exited with non-zero code {rc}")
    finally:
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                    proc.wait(timeout=5)
                except Exception:
                    pass
        if os.path.exists(cfg_path):
            os.unlink(cfg_path)

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        for p in positions:
            f.write(json.dumps(results[p["id"]]) + "\n")

    n_only = sum(1 for r in results.values() if r["is_only_move"])
    src_counts: dict[str, int] = {}
    n_clamped = 0
    for r in results.values():
        d = r["draw_diag"]
        src_counts[d["source"]] = src_counts.get(d["source"], 0) + 1
        n_clamped += int(d["clamped"])
    print(
        f"Saved {len(results)} Oracle-labeled positions ({n_only} only-move, draw_clamped={n_clamped}, "
        f"draw_sources={src_counts}) to {args.output} in {time.time()-t0:.1f}s."
    )


if __name__ == "__main__":
    main()
