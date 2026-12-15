#!/usr/bin/env python3
"""High-throughput persistent-process Momoku Alpha-Beta selfplay datagen.

Designed for multi-core CPU servers (e.g., 64-core EPYC AVX512_VNNI).
Each worker keeps two persistent Momoku UCI processes alive (zero weight reload
or process-spawn overhead), plays games from a calibrated SGF opening pool with
optional top-K policy perturbation on non-forced early/mid moves, and emits
compact gzipped JSONL shards containing full move sequences + per-ply AB search
scores, depths, and outcomes for downstream GPU MCTS/KD relabeling.
"""

import argparse
import glob
import gzip
import json
import math
import multiprocessing as mp
import os
import random
import re
import signal
import subprocess
import sys
import time
from datetime import datetime


BOARD_SIZE = 15
SGF_MOVE_RE = re.compile(r";[BW]\[([a-o])([a-o])\]")
SGF_SETUP_RE = re.compile(r"\(;AB((?:\[[a-o]{2}\])+)AW((?:\[[a-o]{2}\])+)(?:PL\[([BW])\])?\)")
SGF_COORD_RE = re.compile(r"\[([a-o])([a-o])\]")


def load_sgf_openings(openings_dir: str) -> list[list[str]]:
    """Load opening move sequences from KataGomo SGF files (supports AB/AW setup trees and ;B/;W)."""
    files = sorted(glob.glob(os.path.join(openings_dir, "*.sgf")))
    if not files:
        raise FileNotFoundError(f"No .sgf files found in {openings_dir}")
    openings = []
    for path in files:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        # 1. KataGomo multi-branch setup format: (;AB[lh][ni][gd]AW[nh][mj]PL[W])
        for ab_s, aw_s, _pl in SGF_SETUP_RE.findall(txt):
            blacks = [f"{ord(x) - ord('a')},{ord(y) - ord('a')}" for x, y in SGF_COORD_RE.findall(ab_s)]
            whites = [f"{ord(x) - ord('a')},{ord(y) - ord('a')}" for x, y in SGF_COORD_RE.findall(aw_s)]
            if len(blacks) == len(whites) + 1:
                seq = []
                for b, w in zip(blacks, whites):
                    seq.append(b)
                    seq.append(w)
                seq.append(blacks[-1])
                openings.append(seq)
            elif len(blacks) == len(whites):
                seq = []
                for b, w in zip(blacks, whites):
                    seq.append(b)
                    seq.append(w)
                openings.append(seq)
        # 2. Fallback: line-by-line ;B[..];W[..]
        if not openings:
            for line in txt.splitlines():
                mvs = SGF_MOVE_RE.findall(line)
                if mvs:
                    openings.append([f"{ord(x) - ord('a')},{ord(y) - ord('a')}" for x, y in mvs])
    if not openings:
        raise RuntimeError(f"Loaded 0 openings from {openings_dir}")
    return openings


def check_five(board: list[int], x: int, y: int, color: int) -> bool:
    for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            nx, ny = x + dx * s, y + dy * s
            while 0 <= nx < BOARD_SIZE and 0 <= ny < BOARD_SIZE and board[ny * BOARD_SIZE + nx] == color:
                cnt += 1
                nx += dx * s
                ny += dy * s
        if cnt >= 5:
            return True
    return False


def parse_uci_info_line(line: str) -> dict | None:
    """Parse a UCI `info` line, preserving score bound (`lowerbound`/`upperbound`),
    depth, seldepth, and first PV move so aspiration bounds are never mistaken for exact scores."""
    s = line.strip()
    if not s.startswith("info "):
        return None
    toks = s.split()
    out: dict = {"depth": None, "seldepth": None, "score": None, "bound": None, "pv_first": None}
    i = 1
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok == "depth" and i + 1 < n:
            try:
                out["depth"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok == "seldepth" and i + 1 < n:
            try:
                out["seldepth"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok == "score" and i + 2 < n:
            kind = toks[i + 1]
            try:
                val = int(toks[i + 2])
                if kind == "cp":
                    out["score"] = val
                elif kind == "mate":
                    out["score"] = (32000 - abs(val)) if val > 0 else -(32000 - abs(val))
            except ValueError:
                pass
            if i + 3 < n and toks[i + 3] in ("lowerbound", "upperbound"):
                out["bound"] = toks[i + 3]
                i += 4
            else:
                i += 3
        elif tok == "pv" and i + 1 < n:
            out["pv_first"] = toks[i + 1]
            break
        else:
            i += 1
    return out


class PersistentMomoku:
    """Thin persistent UCI wrapper around a single Momoku process."""

    def __init__(self, engine_bin: str, nnue_path: str, hash_mb: int = 32):
        self.engine_bin = engine_bin
        self.nnue_path = nnue_path
        self.hash_mb = hash_mb
        self.proc = None
        self._start()

    def _start(self):
        self.proc = subprocess.Popen(
            [self.engine_bin],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("uci")
        self._read_until("uciok")
        self._send("setoption name Threads value 1")
        self._send(f"setoption name Hash value {self.hash_mb}")
        if self.nnue_path:
            self._send(f"setoption name NNUEFile value {self.nnue_path}")
        self._send("isready")
        self._read_until("readyok")

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Momoku process exited unexpectedly")
            if line.strip() == token:
                return

    def new_game(self):
        self._send("ucinewgame")
        self._send("isready")
        self._read_until("readyok")

    def get_policy(self, moves: list[str]) -> list[tuple[str, float]]:
        pos = "position startpos moves " + " ".join(moves) if moves else "position startpos"
        self._send(pos)
        self._send("policy")
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Momoku exited during policy")
            s = line.strip()
            if s.startswith("info policy "):
                toks = s.split()[4:]
                out = []
                for t in toks:
                    if ":" in t:
                        sq, pm = t.split(":", 1)
                        out.append((sq, int(pm) / 1000.0))
                return out

    def search_nodes(self, moves: list[str], nodes: int) -> dict:
        """Run a fixed-node search and return exact-vs-bound score metadata.

        When aspiration search finishes on a `lowerbound` or `upperbound`, prefer the latest
        unbounded (exact) score whose PV starts with `bestmove` (recorded with `bound="exact_prev"`);
        otherwise preserve the raw bound (`"lowerbound"` / `"upperbound"`) explicitly so downstream
        draw adjudication and relabelers never treat an aspiration bound as an exact centipawn score.
        """
        pos = "position startpos moves " + " ".join(moves) if moves else "position startpos"
        self._send(pos)
        self._send(f"go nodes {nodes}")
        last_depth = 0
        last_seldepth = 0
        last_score = 0
        last_bound: str | None = None
        last_pv_first: str | None = None
        last_exact_depth = 0
        last_exact_score: int | None = None
        last_exact_pv_first: str | None = None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Momoku exited during go nodes")
            s = line.strip()
            if s.startswith("info "):
                parsed = parse_uci_info_line(s)
                if parsed is not None:
                    if parsed["depth"] is not None:
                        last_depth = parsed["depth"]
                    if parsed["seldepth"] is not None:
                        last_seldepth = parsed["seldepth"]
                    if parsed["score"] is not None:
                        last_score = parsed["score"]
                        last_bound = parsed["bound"]
                        last_pv_first = parsed["pv_first"]
                        if parsed["bound"] is None:
                            last_exact_score = parsed["score"]
                            last_exact_depth = last_depth
                            last_exact_pv_first = parsed["pv_first"]
            elif s.startswith("bestmove "):
                bm = s.split()[1]
                if last_bound is None:
                    eff_score, eff_depth, eff_bound = last_score, last_depth, ""
                elif (
                    last_exact_score is not None
                    and (last_exact_pv_first is None or last_exact_pv_first == bm)
                ):
                    eff_score, eff_depth, eff_bound = last_exact_score, last_exact_depth, "E"
                else:
                    eff_score = last_score
                    eff_depth = last_depth
                    eff_bound = "L" if last_bound == "lowerbound" else "U"
                return {
                    "move": bm,
                    "score": eff_score,
                    "depth": eff_depth,
                    "seldepth": last_seldepth,
                    "bound": eff_bound,
                    "raw_score": last_score,
                    "raw_bound": last_bound,
                    "pv_first": last_pv_first,
                }

    def close(self):
        if self.proc is not None:
            try:
                self._send("quit")
                self.proc.wait(timeout=3)
            except Exception:
                try:
                    self.proc.kill()
                except Exception:
                    pass
            self.proc = None


def play_one_game(
    eng_b: PersistentMomoku,
    eng_w: PersistentMomoku,
    opening: list[str],
    nodes: int,
    rng: random.Random,
    perturb_prob: float,
    perturb_max_ply: int,
    perturb_topk: int,
    perturb_max_top1: float,
    draw_min_ply: int,
    draw_consec: int,
    draw_max_cp: int,
    draw_max_ply: int,
    draw_grace_max_ply: int,
) -> dict | None:
    board = [0] * (BOARD_SIZE * BOARD_SIZE)
    moves = []
    for idx, sq in enumerate(opening):
        x, y = map(int, sq.split(","))
        color = 1 if (idx % 2 == 0) else 2
        if board[y * BOARD_SIZE + x] != 0:
            return None
        board[y * BOARD_SIZE + x] = color
        moves.append(sq)
        if check_five(board, x, y, color):
            return None

    eng_b.new_game()
    if eng_w is not eng_b:
        eng_w.new_game()

    scores = []
    depths = []
    bounds = []
    perturbed = []
    consec_draw = 0
    winner = "D"
    end_reason = "full"

    while len(moves) < BOARD_SIZE * BOARD_SIZE:
        ply = len(moves)
        color = 1 if (ply % 2 == 0) else 2
        eng = eng_b if color == 1 else eng_w

        # Optional off-policy top-K policy perturbation on non-forced early/mid moves
        did_perturb = False
        chosen = None
        sc = 0
        dp = 0
        bd = ""

        if (
            perturb_prob > 0.0
            and ply < perturb_max_ply
            and (not scores or abs(scores[-1]) < 20000)
            and rng.random() < perturb_prob
        ):
            pol = eng.get_policy(moves)
            if pol and pol[0][1] < perturb_max_top1:
                cands = []
                for sq, pr in pol[:perturb_topk]:
                    if pr <= 0.0:
                        continue
                    px, py = map(int, sq.split(","))
                    if board[py * BOARD_SIZE + px] == 0:
                        cands.append((sq, pr))
                if len(cands) >= 2:
                    # Pick from top-K (preferring 2nd..Kth or weighted over top-K)
                    tot = sum(p for _, p in cands)
                    r = rng.random() * tot
                    acc = 0.0
                    for sq, p in cands:
                        acc += p
                        if acc >= r:
                            chosen = sq
                            break
                    if chosen is None:
                        chosen = cands[-1][0]
                    # Still evaluate depth-shallow or record sc=0, dp=0 with pt=1
                    did_perturb = True

        if not did_perturb:
            sr = eng.search_nodes(moves, nodes)
            chosen, sc, dp, bd = sr["move"], sr["score"], sr["depth"], sr["bound"]

        x, y = map(int, chosen.split(","))
        if not (0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE) or board[y * BOARD_SIZE + x] != 0:
            raise RuntimeError(f"Illegal move {chosen} at ply {ply}")

        board[y * BOARD_SIZE + x] = color
        moves.append(chosen)
        scores.append(sc)
        depths.append(dp)
        bounds.append(bd)
        perturbed.append(1 if did_perturb else 0)

        if check_five(board, x, y, color):
            winner = "B" if color == 1 else "W"
            end_reason = "five"
            break

        # Draw adjudication: only exact scores (never raw lowerbound/upperbound) count toward draw_score
        is_exact_score = (bd in ("", "E"))
        if not did_perturb and is_exact_score and len(moves) >= draw_min_ply and abs(sc) <= draw_max_cp:
            consec_draw += 1
            if consec_draw >= draw_consec:
                winner = "D"
                end_reason = "draw_score"
                break
        else:
            consec_draw = 0

        if len(moves) >= draw_max_ply:
            if abs(sc) >= 20000:
                pass  # play out forced mate
            elif abs(sc) >= 300 and len(moves) < draw_grace_max_ply:
                pass  # grace period for decisive eval
            else:
                winner = "D"
                end_reason = "draw_cap"
                break

    return {
        "op": len(opening),
        "w": winner,
        "end": end_reason,
        "mv": moves,
        "sc": scores,
        "dp": depths,
        "bd": bounds,
        "pt": perturbed,
    }


def worker_loop(
    wid: int,
    role: str,
    w_a: str,
    w_b: str,
    args_dict: dict,
    openings: list[list[str]],
    stop_event,
    stats_queue,
):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    rng = random.Random(args_dict["seed"] + wid * 1000003)
    out_dir = args_dict["output_dir"]
    shard_games = args_dict["shard_games"]
    stop_epoch = args_dict["stop_epoch"]

    eng_a = PersistentMomoku(args_dict["engine"], w_a, hash_mb=args_dict["hash_mb"])
    eng_b = eng_a if (w_a == w_b) else PersistentMomoku(args_dict["engine"], w_b, hash_mb=args_dict["hash_mb"])

    buf = []
    shard_idx = 0
    total_games = 0
    total_plies = 0
    last_report = time.time()

    def flush_shard():
        nonlocal buf, shard_idx
        if not buf:
            return
        tmp_path = os.path.join(out_dir, f"w{wid:02d}_s{shard_idx:04d}.jsonl.gz.tmp")
        final_path = os.path.join(out_dir, f"w{wid:02d}_s{shard_idx:04d}.jsonl.gz")
        with gzip.open(tmp_path, "wt", encoding="utf-8", compresslevel=4) as gz:
            for rec in buf:
                gz.write(json.dumps(rec, separators=(",", ":")) + "\n")
        os.replace(tmp_path, final_path)
        buf = []
        shard_idx += 1

    try:
        while not stop_event.is_set():
            if stop_epoch > 0 and time.time() >= stop_epoch:
                break
            opening = openings[rng.randrange(len(openings))]
            # Alternate colors when role is asymmetric (off_vs_v4)
            swap = (role == "off_vs_v4") and ((total_games % 2) == 1)
            eb, ew = (eng_b, eng_a) if swap else (eng_a, eng_b)
            try:
                rec = play_one_game(
                    eb,
                    ew,
                    opening,
                    nodes=args_dict["nodes"],
                    rng=rng,
                    perturb_prob=args_dict["perturb_prob"],
                    perturb_max_ply=args_dict["perturb_max_ply"],
                    perturb_topk=args_dict["perturb_topk"],
                    perturb_max_top1=args_dict["perturb_max_top1"],
                    draw_min_ply=args_dict["draw_min_ply"],
                    draw_consec=args_dict["draw_consec"],
                    draw_max_cp=args_dict["draw_max_cp"],
                    draw_max_ply=args_dict["draw_max_ply"],
                    draw_grace_max_ply=args_dict["draw_grace_max_ply"],
                )
            except Exception as e:
                # Restart engine processes on unexpected error and continue
                eng_a.close()
                if eng_b is not eng_a:
                    eng_b.close()
                eng_a = PersistentMomoku(args_dict["engine"], w_a, hash_mb=args_dict["hash_mb"])
                eng_b = eng_a if (w_a == w_b) else PersistentMomoku(args_dict["engine"], w_b, hash_mb=args_dict["hash_mb"])
                stats_queue.put(("err", wid, str(e)))
                continue

            if rec is None:
                continue
            rec["m"] = ("v4_vs_off" if swap else "off_vs_v4") if role == "off_vs_v4" else role
            buf.append(rec)
            total_games += 1
            total_plies += len(rec["sc"])

            if len(buf) >= shard_games:
                flush_shard()

            now = time.time()
            if now - last_report >= 30.0:
                stats_queue.put(("prog", wid, total_games, total_plies))
                last_report = now
    finally:
        flush_shard()
        eng_a.close()
        if eng_b is not eng_a:
            eng_b.close()
        stats_queue.put(("done", wid, total_games, total_plies))


def main():
    ap = argparse.ArgumentParser(description="Multi-worker Momoku Alpha-Beta selfplay datagen")
    ap.add_argument("--engine", required=True)
    ap.add_argument("--openings-dir", required=True)
    ap.add_argument("--official-weight", required=True)
    ap.add_argument("--cand-weight", default="")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--frac-off-vs-off", type=float, default=0.55)
    ap.add_argument("--frac-off-vs-cand", type=float, default=0.35)
    ap.add_argument("--nodes", type=int, default=50000)
    ap.add_argument("--hash-mb", type=int, default=32)
    ap.add_argument("--perturb-prob", type=float, default=0.10)
    ap.add_argument("--perturb-max-ply", type=int, default=28)
    ap.add_argument("--perturb-topk", type=int, default=4)
    ap.add_argument("--perturb-max-top1", type=float, default=0.80)
    ap.add_argument("--draw-min-ply", type=int, default=65)
    ap.add_argument("--draw-consec", type=int, default=6)
    ap.add_argument("--draw-max-cp", type=int, default=25)
    ap.add_argument("--draw-max-ply", type=int, default=95)
    ap.add_argument("--draw-grace-max-ply", type=int, default=125)
    ap.add_argument("--shard-games", type=int, default=500)
    ap.add_argument("--stop-epoch", type=float, default=0.0, help="Unix timestamp to stop cleanly (0=run forever)")
    ap.add_argument("--max-plies", type=int, default=0, help="Optional global search-ply cap (0=unlimited)")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    openings = load_sgf_openings(args.openings_dir)
    print(f"[{datetime.now().strftime('%F %T')}] Loaded {len(openings):,} openings from {args.openings_dir}", flush=True)

    # Assign fixed roles across workers so engines NEVER reload weights
    roles = []
    if not args.cand_weight:
        roles = [("off_vs_off", args.official_weight, args.official_weight)] * args.workers
    else:
        n_oo = max(1, int(round(args.workers * args.frac_off_vs_off)))
        n_oc = max(0, int(round(args.workers * args.frac_off_vs_cand)))
        n_cc = max(0, args.workers - n_oo - n_oc)
        roles = (
            [("off_vs_off", args.official_weight, args.official_weight)] * n_oo
            + [("off_vs_v4", args.official_weight, args.cand_weight)] * n_oc
            + [("v4_vs_v4", args.cand_weight, args.cand_weight)] * n_cc
        )

    role_counts = {}
    for r, _, _ in roles:
        role_counts[r] = role_counts.get(r, 0) + 1
    stop_str = datetime.fromtimestamp(args.stop_epoch).strftime("%F %T") if args.stop_epoch > 0 else "unlimited"
    print(
        f"[{datetime.now().strftime('%F %T')}] Starting {args.workers} workers | nodes={args.nodes} | "
        f"roles={role_counts} | perturb={args.perturb_prob} (ply<{args.perturb_max_ply}) | stop={stop_str}",
        flush=True,
    )

    stop_event = mp.Event()
    stats_queue = mp.Queue()

    def handle_sig(signum, _frame):
        print(f"[{datetime.now().strftime('%F %T')}] Signal {signum} received; flushing shards cleanly...", flush=True)
        stop_event.set()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    args_dict = vars(args)
    procs = []
    for wid, (role, wa, wb) in enumerate(roles):
        p = mp.Process(
            target=worker_loop,
            args=(wid, role, wa, wb, args_dict, openings, stop_event, stats_queue),
            daemon=False,
        )
        p.start()
        procs.append(p)

    t0 = time.time()
    w_games = [0] * args.workers
    w_plies = [0] * args.workers
    done_cnt = 0
    err_cnt = 0
    last_log = t0

    while done_cnt < args.workers:
        try:
            msg = stats_queue.get(timeout=5.0)
            kind = msg[0]
            if kind == "prog":
                _, wid, g, pl = msg
                w_games[wid] = g
                w_plies[wid] = pl
            elif kind == "done":
                _, wid, g, pl = msg
                w_games[wid] = g
                w_plies[wid] = pl
                done_cnt += 1
            elif kind == "err":
                _, wid, emsg = msg
                err_cnt += 1
                print(f"[{datetime.now().strftime('%F %T')}] WARN worker {wid} restarted: {emsg}", flush=True)
        except Exception:
            pass

        tot_g = sum(w_games)
        tot_p = sum(w_plies)
        if args.max_plies > 0 and tot_p >= args.max_plies and not stop_event.is_set():
            print(f"[{datetime.now().strftime('%F %T')}] Reached max_plies={args.max_plies:,}; stopping cleanly...", flush=True)
            stop_event.set()

        now = time.time()
        if now - last_log >= 60.0:
            dt = max(1e-6, now - t0)
            print(
                f"[{datetime.now().strftime('%F %T')}] elapsed={dt/60:.1f}m | games={tot_g:,} ({tot_g/(dt/3600):,.0f}/h) | "
                f"plies={tot_p:,} ({tot_p/(dt/3600):,.0f}/h) | errs={err_cnt}",
                flush=True,
            )
            last_log = now

        if all(not p.is_alive() for p in procs) and stats_queue.empty():
            break

    for p in procs:
        p.join(timeout=15)

    dt = max(1e-6, time.time() - t0)
    tot_g = sum(w_games)
    tot_p = sum(w_plies)
    summary = {
        "finished_at": datetime.now().strftime("%F %T"),
        "elapsed_s": round(dt, 1),
        "workers": args.workers,
        "nodes": args.nodes,
        "roles": role_counts,
        "total_games": tot_g,
        "total_search_plies": tot_p,
        "plies_per_hour": round(tot_p / (dt / 3600.0), 1),
        "errors": err_cnt,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[{datetime.now().strftime('%F %T')}] DATAGEN_ALL_DONE: {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
