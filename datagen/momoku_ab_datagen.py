#!/usr/bin/env python3
"""High-throughput persistent-process Momoku Alpha-Beta selfplay datagen.

Designed for multi-core CPU servers (e.g., 64-core EPYC AVX512_VNNI).
Each worker keeps persistent Momoku UCI processes alive (zero weight reload
or process-spawn overhead), verifies NNUE activation on startup via `eval` +
`policy` probes, plays games from a calibrated SGF opening pool with optional
top-K policy perturbation, and emits gzipped JSONL v2 shards containing full
move sequences + exact/bound search metadata.
"""

import argparse
import glob
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import random
import re
import signal
import subprocess
import time
from datetime import datetime


BOARD_SIZE = 15
RECORD_VERSION = 2
SGF_MOVE_RE = re.compile(r";[BW]\[([a-o])([a-o])\]")
SGF_SETUP_RE = re.compile(r"\(;AB((?:\[[a-o]{2}\])+)AW((?:\[[a-o]{2}\])+)(?:PL\[([BW])\])?\)")
SGF_COORD_RE = re.compile(r"\[([a-o])([a-o])\]")


def _file_sha256(path: str) -> str:
    if not path or not os.path.isfile(path):
        return ""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_sgf_openings(openings_dir: str) -> list[list[str]]:
    """Load opening move sequences from KataGomo SGF files (supports AB/AW setup trees and ;B/;W)."""
    files = sorted(glob.glob(os.path.join(openings_dir, "*.sgf")))
    if not files:
        raise FileNotFoundError(f"No .sgf files found in {openings_dir}")
    openings = []
    for path in files:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            txt = f.read()
        file_openings = []
        # 1. KataGomo multi-branch setup format: (;AB[lh][ni][gd]AW[nh][mj]PL[W])
        for ab_s, aw_s, pl in SGF_SETUP_RE.findall(txt):
            blacks = [f"{ord(x) - ord('a')},{ord(y) - ord('a')}" for x, y in SGF_COORD_RE.findall(ab_s)]
            whites = [f"{ord(x) - ord('a')},{ord(y) - ord('a')}" for x, y in SGF_COORD_RE.findall(aw_s)]
            if len(blacks) == len(whites) + 1:
                if pl == "B":
                    continue  # parity conflict with alternating play
                seq = []
                for b, w in zip(blacks, whites):
                    seq.append(b)
                    seq.append(w)
                seq.append(blacks[-1])
                file_openings.append(seq)
            elif len(blacks) == len(whites):
                if pl == "W":
                    continue  # parity conflict with alternating play
                seq = []
                for b, w in zip(blacks, whites):
                    seq.append(b)
                    seq.append(w)
                file_openings.append(seq)
        # 2. Per-file fallback: line-by-line ;B[..];W[..]
        if not file_openings:
            for line in txt.splitlines():
                mvs = SGF_MOVE_RE.findall(line)
                if mvs:
                    file_openings.append([f"{ord(x) - ord('a')},{ord(y) - ord('a')}" for x, y in mvs])
        openings.extend(file_openings)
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
    """Parse a UCI search `info` line, ignoring `info string` and `multipv > 1`.

    Preserves score type (`cp` vs `mate`), raw mate plies/moves, bound
    (`lowerbound`/`upperbound`/None), depth, seldepth, and first PV move.
    """
    s = line.strip()
    if not s.startswith("info "):
        return None
    toks = s.split()
    if len(toks) < 2 or toks[1] in ("string", "eval", "policy"):
        return None

    out: dict = {
        "depth": None,
        "seldepth": None,
        "multipv": 1,
        "score": None,
        "score_kind": None,
        "raw_mate": None,
        "bound": None,
        "pv_first": None,
    }
    i = 1
    n = len(toks)
    while i < n:
        tok = toks[i]
        if tok == "string":
            return None
        if tok == "multipv" and i + 1 < n:
            try:
                out["multipv"] = int(toks[i + 1])
            except ValueError:
                pass
            i += 2
        elif tok == "depth" and i + 1 < n:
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
                    out["score_kind"] = "cp"
                elif kind == "mate":
                    out["score_kind"] = "mate"
                    out["raw_mate"] = val
                    if val > 0:
                        out["score"] = 32000 - abs(val)
                    elif val < 0:
                        out["score"] = -(32000 - abs(val))
                    else:
                        # mate 0 is terminal/degenerate: do not fabricate a signed winning/losing score
                        out["score"] = None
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

    if out["multipv"] != 1:
        return None
    return out


class PersistentMomoku:
    """Thin persistent UCI wrapper around a single Momoku process."""

    def __init__(self, engine_bin: str, nnue_path: str, hash_mb: int = 32, verify_nnue: bool = True):
        self.engine_bin = engine_bin
        self.nnue_path = nnue_path
        self.hash_mb = hash_mb
        self.verify_nnue = verify_nnue
        self.proc = None
        self.startup_probe: dict = {}
        self._start()

    def _start(self):
        if self.nnue_path and self.nnue_path != "<internal>" and not os.path.isfile(self.nnue_path):
            raise FileNotFoundError(f"NNUE weight file not found: {self.nnue_path}")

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
        init_lines = self._read_until("readyok")

        if self.verify_nnue and self.nnue_path and self.nnue_path != "<internal>":
            self.startup_probe = self._verify_nnue_active(init_lines)

    def _verify_nnue_active(self, init_lines: list[str] | None = None) -> dict:
        """Probe `eval` and `policy` on a known board and assert `nnue 1` on both."""
        self._send("position startpos moves 7,7")
        self._send("eval")
        self._send("policy")
        self._send("isready")
        lines = self._read_until("readyok")

        eval_line = next((l for l in lines if l.startswith("info eval ")), "")
        pol_line = next((l for l in lines if l.startswith("info policy ")), "")

        def _has_nnue_1(s: str) -> bool:
            toks = s.split()
            for idx, tok in enumerate(toks[:-1]):
                if tok == "nnue" and toks[idx + 1] == "1":
                    return True
            return False

        if not eval_line or not _has_nnue_1(eval_line) or not pol_line or not _has_nnue_1(pol_line):
            self.close()
            raise RuntimeError(
                f"NNUE startup probe failed for weight={self.nnue_path!r}: "
                f"eval={eval_line!r}, policy={pol_line!r}, init={init_lines!r}"
            )
        return {"eval_line": eval_line, "policy_line": pol_line[:160]}

    def _send(self, cmd: str):
        self.proc.stdin.write(cmd + "\n")
        self.proc.stdin.flush()

    def _read_until(self, token: str) -> list[str]:
        collected = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Momoku process exited unexpectedly")
            s = line.strip()
            if s == token:
                return collected
            collected.append(s)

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
        """Run a fixed-node search and return atomic exact-vs-bound score metadata.

        Invariants:
          - If no valid score line is received before `bestmove`, returns `bound="?"`
            (`UNKNOWN`), `draw_eligible=False`, never fabricating an exact `0 cp`.
          - Only an unbounded score line whose `pv_first == bestmove` and `depth > 0`
            produces `bound=""` and `draw_eligible=True`.
          - If the latest score line is a `lowerbound`/`upperbound` (or mismatched/missing PV),
            looks up the latest atomic exact record in `exact_by_pv[bestmove]` as diagnostic
            fallback `bound="E"` with `draw_eligible=False`; otherwise returns `"L"`/`"U"`/`"?"`
            with `draw_eligible=False`.
          - Never mixes `depth` from a fallback record with `seldepth` from a later record.
        """
        pos = "position startpos moves " + " ".join(moves) if moves else "position startpos"
        self._send(pos)
        self._send(f"go nodes {nodes}")

        last_record: dict | None = None
        exact_by_pv: dict[str, dict] = {}

        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Momoku exited during go nodes")
            s = line.strip()
            if s.startswith("info "):
                parsed = parse_uci_info_line(s)
                if parsed is not None and parsed["score"] is not None:
                    rec = {
                        "depth": parsed["depth"] if parsed["depth"] is not None else 0,
                        "seldepth": parsed["seldepth"] if parsed["seldepth"] is not None else 0,
                        "score": parsed["score"],
                        "score_kind": parsed["score_kind"],
                        "raw_mate": parsed["raw_mate"],
                        "bound": parsed["bound"],
                        "pv_first": parsed["pv_first"],
                    }
                    last_record = rec
                    if rec["bound"] is None and rec["pv_first"] is not None and rec["depth"] > 0:
                        exact_by_pv[rec["pv_first"]] = rec
            elif s.startswith("bestmove "):
                bm = s.split()[1]
                if last_record is None:
                    return {
                        "move": bm,
                        "score": 0,
                        "depth": 0,
                        "seldepth": 0,
                        "bound": "?",
                        "score_kind": "UNKNOWN",
                        "raw_mate": None,
                        "raw_score": None,
                        "raw_bound": None,
                        "raw_depth": 0,
                        "pv_first": None,
                        "draw_eligible": False,
                    }

                fb = exact_by_pv.get(bm)
                if (
                    last_record["bound"] is None
                    and last_record["pv_first"] == bm
                    and last_record["depth"] > 0
                ):
                    eff = last_record
                    eff_bound = ""
                    draw_eligible = True
                elif fb is not None:
                    eff = fb
                    eff_bound = "E"
                    draw_eligible = False
                elif last_record["bound"] == "lowerbound":
                    eff = last_record
                    eff_bound = "L"
                    draw_eligible = False
                elif last_record["bound"] == "upperbound":
                    eff = last_record
                    eff_bound = "U"
                    draw_eligible = False
                else:
                    # Unbounded line with missing/mismatched PV or depth<=0 and no matching exact fallback
                    eff = last_record
                    eff_bound = "?"
                    draw_eligible = False

                return {
                    "move": bm,
                    "score": eff["score"],
                    "depth": eff["depth"],
                    "seldepth": eff["seldepth"],
                    "bound": eff_bound,
                    "score_kind": eff["score_kind"] if eff_bound != "?" else "UNKNOWN",
                    "raw_mate": eff["raw_mate"],
                    "raw_score": last_record["score"],
                    "raw_bound": last_record["bound"],
                    "raw_depth": last_record["depth"],
                    "pv_first": last_record["pv_first"],
                    "draw_eligible": draw_eligible,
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

        did_perturb = False
        chosen = None
        sc = 0
        raw_sc: int | None = None
        dp = 0
        bd = "?"
        draw_eligible = False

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
                    did_perturb = True
                    bd = "P"

        if not did_perturb:
            sr = eng.search_nodes(moves, nodes)
            chosen = sr["move"]
            sc = sr["score"]
            raw_sc = sr["raw_score"]
            dp = sr["depth"]
            bd = sr["bound"]
            draw_eligible = bool(sr["draw_eligible"])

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

        # Strict draw adjudication: ONLY current exact scores (`bd == ""`, `draw_eligible == True`)
        # advance `consec_draw`. Any unresolved bound ("L"/"U"), shallow fallback ("E"), missing
        # score ("?"), or perturbed move ("P") immediately resets `consec_draw`.
        if not did_perturb and draw_eligible and bd == "" and len(moves) >= draw_min_ply and abs(sc) <= draw_max_cp:
            consec_draw += 1
            if consec_draw >= draw_consec:
                winner = "D"
                end_reason = "draw_score"
                break
        else:
            consec_draw = 0

        if len(moves) >= draw_max_ply:
            # Check both effective and raw score so shallow 0 cp fallback never hides a deep mate/decisive bound
            peak_abs = max(abs(sc), abs(raw_sc) if raw_sc is not None else 0)
            if peak_abs >= 20000:
                pass  # play out forced mate
            elif peak_abs >= 300 and len(moves) < draw_grace_max_ply:
                pass  # grace period for decisive eval
            else:
                winner = "D"
                end_reason = "draw_cap"
                break

    return {
        "v": RECORD_VERSION,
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
    cand_label = args_dict["cand_label"]
    max_consec_errors = args_dict["max_consec_errors"]

    eng_a = PersistentMomoku(args_dict["engine"], w_a, hash_mb=args_dict["hash_mb"])
    eng_b = eng_a if (w_a == w_b) else PersistentMomoku(args_dict["engine"], w_b, hash_mb=args_dict["hash_mb"])

    buf = []
    shard_idx = 0
    total_games = 0
    total_plies = 0
    consec_errors = 0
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
            is_asym = role == f"off_vs_{cand_label}"
            swap = is_asym and ((total_games % 2) == 1)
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
                consec_errors = 0
            except Exception as e:
                consec_errors += 1
                stats_queue.put(("err", wid, str(e)))
                if consec_errors >= max_consec_errors:
                    raise RuntimeError(f"Worker {wid} hit {consec_errors} consecutive errors: {e}") from e
                eng_a.close()
                if eng_b is not eng_a:
                    eng_b.close()
                eng_a = PersistentMomoku(args_dict["engine"], w_a, hash_mb=args_dict["hash_mb"])
                eng_b = eng_a if (w_a == w_b) else PersistentMomoku(args_dict["engine"], w_b, hash_mb=args_dict["hash_mb"])
                continue

            if rec is None:
                continue
            rec["m"] = (f"{cand_label}_vs_off" if swap else f"off_vs_{cand_label}") if is_asym else role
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
    ap.add_argument("--cand-label", default="cand", help="Label for candidate weight in matchup metadata")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--overwrite", action="store_true", default=False, help="Allow writing into non-empty output-dir")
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
    ap.add_argument("--max-consec-errors", type=int, default=5)
    ap.add_argument("--stop-epoch", type=float, default=0.0, help="Unix timestamp to stop cleanly (0=run forever)")
    ap.add_argument("--max-plies", type=int, default=0, help="Optional global search-ply cap (0=unlimited)")
    ap.add_argument("--seed", type=int, default=20261215)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    existing = sorted(glob.glob(os.path.join(args.output_dir, "w*_s*.jsonl.gz")))
    if existing and not args.overwrite:
        raise FileExistsError(
            f"Output directory {args.output_dir} already contains {len(existing)} shard(s). "
            f"Pass --overwrite or use a fresh output directory."
        )

    # Pre-flight NNUE verification before launching workers
    probe_results = {}
    for name, wpath in [("official", args.official_weight)] + ([("cand", args.cand_weight)] if args.cand_weight else []):
        eng = PersistentMomoku(args.engine, wpath, hash_mb=args.hash_mb, verify_nnue=True)
        probe_results[name] = {
            "weight_path": wpath,
            "weight_sha256": _file_sha256(wpath),
            "probe": eng.startup_probe,
        }
        eng.close()

    openings = load_sgf_openings(args.openings_dir)
    print(f"[{datetime.now().strftime('%F %T')}] Loaded {len(openings):,} openings from {args.openings_dir}", flush=True)

    cl = args.cand_label
    if not args.cand_weight:
        roles = [("off_vs_off", args.official_weight, args.official_weight)] * args.workers
    else:
        n_oo = max(1, int(round(args.workers * args.frac_off_vs_off)))
        n_oc = max(0, int(round(args.workers * args.frac_off_vs_cand)))
        n_cc = max(0, args.workers - n_oo - n_oc)
        roles = (
            [("off_vs_off", args.official_weight, args.official_weight)] * n_oo
            + [(f"off_vs_{cl}", args.official_weight, args.cand_weight)] * n_oc
            + [(f"{cl}_vs_{cl}", args.cand_weight, args.cand_weight)] * n_cc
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
                print(f"[{datetime.now().strftime('%F %T')}] WARN worker {wid} error: {emsg}", flush=True)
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

    failed_workers = []
    for wid, p in enumerate(procs):
        p.join(timeout=15)
        if p.exitcode not in (0, None):
            failed_workers.append((wid, p.exitcode))

    dt = max(1e-6, time.time() - t0)
    tot_g = sum(w_games)
    tot_p = sum(w_plies)
    summary = {
        "record_version": RECORD_VERSION,
        "finished_at": datetime.now().strftime("%F %T"),
        "elapsed_s": round(dt, 1),
        "engine_sha256": _file_sha256(args.engine),
        "weights": probe_results,
        "workers": args.workers,
        "nodes": args.nodes,
        "roles": role_counts,
        "total_games": tot_g,
        "total_search_plies": tot_p,
        "plies_per_hour": round(tot_p / (dt / 3600.0), 1),
        "errors": err_cnt,
        "failed_workers": failed_workers,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[{datetime.now().strftime('%F %T')}] DATAGEN_ALL_DONE: {json.dumps(summary)}", flush=True)
    if failed_workers:
        raise RuntimeError(f"Some datagen workers failed: {failed_workers}")


if __name__ == "__main__":
    main()
