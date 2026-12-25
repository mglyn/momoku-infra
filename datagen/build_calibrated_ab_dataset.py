#!/usr/bin/env python3
"""Build temperature-calibrated, draw-preserving KataGo `.npz` shards from Momoku AB v2 games.

Implements P2 (Stockfish `perf_sigmoid_fitter`-style calibration + zero hard `{0,1}` outcome
contamination + draw-head preservation + optional anchor replay mixing) for fine-tuning
`Mix9sVQDictionaryNet` from `OFFICIAL` (`0.00 Elo`) with L2-SP anchoring.
"""

from __future__ import annotations

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_ROOT = REPO_ROOT / "training" / "trainer"
for _p in (str(REPO_ROOT), str(TRAINER_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from datagen.dataset_profile import _d4_canonical_keys_58  # noqa: E402
from datagen.momoku_ab_datagen import check_five  # noqa: E402
from model import build_model  # noqa: E402
from model.serialization.mixnet_vq_loader import load_mix9svq_binary_to_state_dict  # noqa: E402

BOARD_SIZE = 15
HW = BOARD_SIZE * BOARD_SIZE  # 225
PACKED_BYTES = (HW + 7) // 8  # 29
POLICY_QUANT_SUM = 30000
MATE_CP_THRESHOLD = 20000
MATE_TARGET_Q = 0.998
NON_MATE_Q_EPS = 1e-4


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_move_idx(mv: Any) -> int | None:
    """Parse move in 'x,y', [x, y], or flat int [0, 224] into cell index y*15 + x."""
    if isinstance(mv, str) and "," in mv:
        parts = mv.split(",", 1)
        try:
            x, y = int(parts[0]), int(parts[1])
        except ValueError:
            return None
        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
            return y * BOARD_SIZE + x
        return None
    if isinstance(mv, (list, tuple)) and len(mv) == 2:
        try:
            x, y = int(mv[0]), int(mv[1])
        except (TypeError, ValueError):
            return None
        if 0 <= x < BOARD_SIZE and 0 <= y < BOARD_SIZE:
            return y * BOARD_SIZE + x
        return None
    if isinstance(mv, int) and not isinstance(mv, bool):
        if 0 <= mv < HW:
            return mv
        return None
    return None


def _pack_boards_3ch(own_u8: np.ndarray, opp_u8: np.ndarray) -> np.ndarray:
    """Pack [N, 225] uint8 own/opp into KataGo [N, 3, 29] big-endian bit-packed uint8."""
    n = int(own_u8.shape[0])
    planes = np.empty((n, 3, HW), dtype=np.uint8)
    planes[:, 0, :] = 1
    planes[:, 1, :] = own_u8
    planes[:, 2, :] = opp_u8
    return np.ascontiguousarray(np.packbits(planes, axis=2, bitorder="big"), dtype=np.uint8)


def _d4_keys_58_bytes(own_u8: np.ndarray, opp_u8: np.ndarray) -> list[bytes]:
    """Compute fixed-length 58-byte D4 canonical keys matching dataset_profile.py (P1-01)."""
    if own_u8.shape[0] == 0:
        return []
    keys_s58 = _d4_canonical_keys_58(
        own_u8.astype(np.uint8, copy=False),
        opp_u8.astype(np.uint8, copy=False),
    )
    # Extract exact 58-byte rows (never strip trailing null bytes via S58.tolist())
    raw_u8 = keys_s58.view(np.uint8).reshape(own_u8.shape[0], 58)
    return [raw_u8[i].tobytes() for i in range(raw_u8.shape[0])]


def _game_content_key(moves: list[str]) -> int:
    """Stable 64-bit signed game identity from full move sequence (P1-04)."""
    digest = hashlib.blake2b(" ".join(moves).encode("ascii"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=True)


def load_holdout_d4_keys(
    exclude_jsonl: list[str] | None = None,
    exclude_openings_json: list[str] | None = None,
) -> set[bytes]:
    """Load fixed 58-byte D4 canonical keys from held-out Oracle JSONL & opening books."""
    own_rows: list[np.ndarray] = []
    opp_rows: list[np.ndarray] = []

    for jp in exclude_jsonl or ():
        if not jp:
            continue
        p = Path(jp)
        if not p.is_file():
            raise FileNotFoundError(f"Holdout JSONL not found: {p}")
        with p.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                if "moves" in obj:
                    mvs = obj["moves"]
                elif "move_list" in obj:
                    mvs = obj["move_list"]
                else:
                    continue
                if not isinstance(mvs, list):
                    raise ValueError(f"Holdout JSONL {p}:{line_no} has non-list moves: {mvs!r}")
                pts = []
                for mv in mvs:
                    idx = _parse_move_idx(mv)
                    if idx is None:
                        raise ValueError(f"Holdout JSONL {p}:{line_no} has unparseable move {mv!r}")
                    pts.append(idx)
                own = np.zeros(HW, dtype=np.uint8)
                opp = np.zeros(HW, dtype=np.uint8)
                stm = len(pts) & 1
                for ply, idx in enumerate(pts):
                    if (ply & 1) == stm:
                        own[idx] = 1
                    else:
                        opp[idx] = 1
                own_rows.append(own)
                opp_rows.append(opp)

    for op in exclude_openings_json or ():
        if not op:
            continue
        p = Path(op)
        if not p.is_file():
            raise FileNotFoundError(f"Holdout openings JSON not found: {p}")
        data = json.loads(p.read_text(encoding="utf-8"))
        entries = data.get("openings", data) if isinstance(data, dict) else data
        for item in entries:
            mvs = item.get("moves", item) if isinstance(item, dict) else item
            if not isinstance(mvs, list):
                continue
            pts = []
            for mv in mvs:
                idx = _parse_move_idx(mv)
                if idx is None:
                    raise ValueError(f"Holdout openings JSON {p} has unparseable move {mv!r}")
                pts.append(idx)
            for k in range(3, len(pts) + 1):
                own = np.zeros(HW, dtype=np.uint8)
                opp = np.zeros(HW, dtype=np.uint8)
                stm = k & 1
                for ply in range(k):
                    if (ply & 1) == stm:
                        own[pts[ply]] = 1
                    else:
                        opp[pts[ply]] = 1
                own_rows.append(own)
                opp_rows.append(opp)

    if not own_rows:
        return set()
    return set(_d4_keys_58_bytes(np.stack(own_rows, axis=0), np.stack(opp_rows, axis=0)))


def fit_sigmoid_temperature(
    scores_cp: np.ndarray,
    targets_q: np.ndarray,
    *,
    t_min: float = 50.0,
    t_max: float = 1200.0,
    tol: float = 1e-3,
) -> tuple[float, float]:
    """Find T in [t_min, t_max] minimizing exact unclipped BCE(targets_q, sigmoid(scores_cp / T)).

    Unclipped BCE is strictly convex in 1/T (unimodal in log T); max(z, 0) - z*y + log1p(exp(-|z|))
    is numerically stable for arbitrarily large finite |z| without distorting extreme-score convexity (P2-02).
    """
    sc = np.asarray(scores_cp, dtype=np.float64)
    y = np.clip(np.asarray(targets_q, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    if sc.size == 0 or sc.shape != y.shape:
        raise ValueError(f"Invalid shapes for fit_sigmoid_temperature: {sc.shape} vs {y.shape}")
    if not (t_min > 0.0 and t_max > t_min):
        raise ValueError(f"Invalid temperature bracket [{t_min}, {t_max}]")

    def _bce(temp: float) -> float:
        z = sc / temp
        loss = np.maximum(z, 0.0) - z * y + np.log1p(np.exp(-np.abs(z)))
        return float(np.mean(loss))

    lo = math.log(t_min)
    hi = math.log(t_max)
    phi = (math.sqrt(5.0) - 1.0) / 2.0
    x1 = hi - phi * (hi - lo)
    x2 = lo + phi * (hi - lo)
    f1 = _bce(math.exp(x1))
    f2 = _bce(math.exp(x2))
    for _ in range(80):
        if math.exp(hi) - math.exp(lo) <= tol:
            break
        if f1 < f2:
            hi, x2, f2 = x2, x1, f1
            x1 = hi - phi * (hi - lo)
            f1 = _bce(math.exp(x1))
        else:
            lo, x1, f1 = x1, x2, f2
            x2 = lo + phi * (hi - lo)
            f2 = _bce(math.exp(x2))
    best_t = math.exp(0.5 * (lo + hi))
    return best_t, _bce(best_t)


def reconstruct_wld_preserving_draw(
    q_target: np.ndarray,
    wld_off: np.ndarray,
    is_mate: np.ndarray,
    *,
    max_draw_ratio: float = 0.9995,
    max_draw_cap: float = 0.9995,
) -> np.ndarray:
    """Reconstruct valid 3-class (W, L, D) preserving OFFICIAL draw propensity and exact W+0.5*D=q.

    Guarantees on every row:
      - W >= 0, L >= 0, D >= 0, W + L + D == 1.0
      - W + 0.5 * D == q_target (up to FP32 rounding)
      - Exact identity: when not is_mate and |q_target - q_off| <= 1e-7, preserves wld_off exactly (P2-03)
      - Preserves late-game D -> 0.999 on quiet drawn boards (essential so Momoku Nnue::evaluate
        keeps W-L -> 0 -> 0 cp and avoids endgame PVS/Aspiration depth collapse)
      - For shifted non-mate rows, strictly enforces D <= min(max_draw_ratio * D_max(q), max_draw_cap)
      - When is_mate is True, D == 0.0
    """
    q_in = np.asarray(q_target, dtype=np.float64)
    off = np.asarray(wld_off, dtype=np.float64)
    mate = np.asarray(is_mate, dtype=bool)

    d_off = np.clip(off[:, 2], 0.0, 1.0)
    w_off = np.clip(off[:, 0], 0.0, 1.0)
    l_off = np.clip(off[:, 1], 0.0, 1.0)
    off_sum = np.maximum(w_off + l_off + d_off, 1e-12)
    off_norm = np.stack([w_off / off_sum, l_off / off_sum, d_off / off_sum], axis=1)
    q_off = off_norm[:, 0] + 0.5 * off_norm[:, 2]

    q = np.clip(q_in, NON_MATE_Q_EPS, 1.0 - NON_MATE_Q_EPS)
    d_max_off = np.maximum(2.0 * np.minimum(q_off, 1.0 - q_off), 1e-6)
    d_max_tgt = 2.0 * np.minimum(q, 1.0 - q)

    d_scaled = off_norm[:, 2] * (d_max_tgt / d_max_off)
    d_upper = np.minimum(max_draw_ratio * d_max_tgt, max_draw_cap)
    d_tgt = np.where(mate, 0.0, np.clip(d_scaled, 0.0, np.maximum(d_upper, 0.0)))

    w_tgt = np.clip(q - 0.5 * d_tgt, 0.0, 1.0)
    l_tgt = np.clip((1.0 - q) - 0.5 * d_tgt, 0.0, 1.0)
    s = w_tgt + l_tgt + d_tgt
    out = np.stack([w_tgt / s, l_tgt / s, d_tgt / s], axis=1)

    # Exact identity rows (non-mate and unshifted q within FP32 rounding) preserve normalized OFFICIAL WLD directly
    is_identity = (~mate) & (np.abs(q_in - q_off) <= 1e-7)
    if np.any(is_identity):
        out[is_identity] = off_norm[is_identity]
    return out.astype(np.float32)


def quantize_policy_probs_i16(probs: np.ndarray, total_sum: int = POLICY_QUANT_SUM) -> np.ndarray:
    """Quantize empty-cell probabilities [N, 225] into int16 [N, 2, 226] summing to total_sum."""
    n = int(probs.shape[0])
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    row_sums = p.sum(axis=1, keepdims=True)
    p = np.where(row_sums > 0.0, p / np.maximum(row_sums, 1e-12), 1.0 / HW)

    scaled = p * float(total_sum)
    floored = np.floor(scaled).astype(np.int32)
    rem = total_sum - floored.sum(axis=1)
    frac = scaled - floored
    for i in range(n):
        r = int(rem[i])
        if r > 0:
            # Only allocate remainder onto positive-probability cells (never occupied 0-prob cells)
            nz = np.flatnonzero(p[i] > 0.0)
            if nz.size >= r:
                order = np.argpartition(-frac[i, nz], r - 1)[:r]
                floored[i, nz[order]] += 1
            else:
                floored[i, nz] += 1
                left = r - int(nz.size)
                if left > 0 and nz.size > 0:
                    floored[i, nz[int(np.argmax(p[i, nz]))]] += left
        elif r < 0:
            nz = np.flatnonzero(floored[i] > 0)
            drop_idx = nz[np.argsort(frac[i, nz])[: (-r)]]
            floored[i, drop_idx] -= 1

    out = np.zeros((n, 2, HW + 1), dtype=np.int16)
    out[:, 0, :HW] = np.clip(floored, 0, 32767).astype(np.int16)
    return out


def load_official_dict_model(weight_path: Path, device: torch.device) -> torch.nn.Module:
    """Load Mix9sVQDictionaryNet from either a `.bin`/`.bin.lz4` weight or `.pt` checkpoint."""
    model = build_model("mix9svq_dictionary")
    if weight_path.suffix == ".pt":
        ckpt = torch.load(str(weight_path), map_location="cpu", weights_only=True)
        sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    else:
        sd, _ = load_mix9svq_binary_to_state_dict(weight_path, require_freestyle_15=True)
    model.load_state_dict(sd, strict=True)
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def evaluate_official_reference(
    model: torch.nn.Module,
    own_u8: np.ndarray,
    opp_u8: np.ndarray,
    *,
    device: torch.device,
    batch_size: int = 4096,
    move_idx: np.ndarray | None = None,
    ab_policy_blend: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate exact OFFICIAL static WLD [N, 3] and quantized empty-only policy [N, 2, 226] int16.

    When `ab_policy_blend > 0` and `move_idx` is supplied, mixes `(1 - alpha) * P_official +
    alpha * one_hot(ab_bestmove)` inside each batch before int16 quantization, injecting deep-AB
    tactical move supervision while keeping occupied cells strictly 0 and RAM bounded (P3-03).
    """
    n = int(own_u8.shape[0])
    wld_out = np.empty((n, 3), dtype=np.float32)
    pol_i16_out = np.empty((n, 2, HW + 1), dtype=np.int16)
    alpha = float(ab_policy_blend)

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_own = own_u8[start:end].reshape(-1, BOARD_SIZE, BOARD_SIZE)
        b_opp = opp_u8[start:end].reshape(-1, BOARD_SIZE, BOARD_SIZE)
        boards = np.stack([b_own, b_opp], axis=1).astype(np.float32)
        bt = torch.from_numpy(boards).to(device=device, non_blocking=True)
        res = model({"board_input": bt})
        wld = torch.softmax(res["value"].float(), dim=1)  # [B, 3] (W, L, D)
        logits = res["policy"].float().reshape(-1, HW)
        occ = (bt[:, 0] + bt[:, 1]).reshape(-1, HW) > 0
        logits = logits.masked_fill(occ, -1e9)
        probs = torch.softmax(logits, dim=1)
        probs = probs.masked_fill(occ, 0.0)
        probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)
        if alpha > 0.0 and move_idx is not None:
            bm = torch.as_tensor(move_idx[start:end], dtype=torch.long, device=device)
            ar = torch.arange(bm.shape[0], device=device)
            if bool(occ[ar, bm].any()):
                raise ValueError("ab_policy_blend encountered an occupied move_idx")
            probs = probs * (1.0 - alpha)
            probs[ar, bm] += alpha
            probs = probs / probs.sum(dim=1, keepdim=True).clamp(min=1e-12)

        wld_out[start:end] = wld.cpu().numpy()
        pol_i16_out[start:end] = quantize_policy_probs_i16(probs.cpu().numpy())

    return wld_out, pol_i16_out


def extract_ab_positions(
    ab_dirs: list[Path],
    *,
    min_ply: int = 6,
    max_ply: int = 110,
    min_depth: int = 8,
    max_rows_per_game: int = 16,
    decided_cp: int = 1000,
    decided_keep_prob: float = 0.30,
    max_positions: int = 0,
    holdout_keys: set[bytes] | None = None,
    seed: int = 20261226,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Stream Momoku AB v2 `.jsonl.gz` shards into validated position arrays."""
    files: list[Path] = []
    for d in ab_dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"AB input directory not found: {d}")
        files.extend(sorted(p for p in d.iterdir() if p.is_file() and p.name.endswith(".jsonl.gz")))
    if not files:
        raise FileNotFoundError(f"No .jsonl.gz files found in {[str(d) for d in ab_dirs]}")

    rng = np.random.default_rng(seed)
    holdout = holdout_keys or set()

    own_list: list[np.ndarray] = []
    opp_list: list[np.ndarray] = []
    stm_list: list[int] = []
    sc_list: list[int] = []
    dp_list: list[int] = []
    ply_list: list[int] = []
    y_game_list: list[float] = []
    gid_list: list[int] = []
    mv_list: list[int] = []

    stats = {
        "files_scanned": 0,
        "games_total": 0,
        "games_valid": 0,
        "games_rejected_schema": 0,
        "games_rejected_illegal": 0,
        "rows_seen_exact": 0,
        "rows_dropped_decided": 0,
        "rows_dropped_holdout": 0,
        "rows_kept": 0,
    }

    stop_early = False
    for fp in files:
        if stop_early:
            break
        stats["files_scanned"] += 1
        with gzip.open(fp, "rt", encoding="utf-8") as gz:
            for line in gz:
                if stop_early:
                    break
                s = line.strip()
                if not s:
                    continue
                stats["games_total"] += 1
                try:
                    rec = json.loads(s)
                except json.JSONDecodeError:
                    stats["games_rejected_schema"] += 1
                    continue

                if int(rec.get("v", 0)) < 2:
                    stats["games_rejected_schema"] += 1
                    continue
                op = int(rec.get("op", -1))
                w_str = rec.get("w")
                mv = rec.get("mv")
                sc = rec.get("sc")
                dp = rec.get("dp")
                bd = rec.get("bd")
                pt = rec.get("pt")
                if (
                    w_str not in ("B", "W", "D")
                    or op < 0
                    or not isinstance(mv, list)
                    or not isinstance(sc, list)
                    or not isinstance(dp, list)
                    or not isinstance(bd, list)
                    or not isinstance(pt, list)
                    or not (len(sc) == len(dp) == len(bd) == len(pt))
                    or len(mv) != op + len(sc)
                ):
                    stats["games_rejected_schema"] += 1
                    continue

                board = [0] * HW
                cand_rows: list[tuple[np.ndarray, np.ndarray, int, int, int, int, float]] = []
                illegal = False
                game_over = False

                for ply, sq in enumerate(mv):
                    idx = _parse_move_idx(sq)
                    if idx is None or board[idx] != 0 or game_over:
                        illegal = True
                        break
                    x, y = idx % BOARD_SIZE, idx // BOARD_SIZE

                    if ply >= op:
                        k = ply - op
                        if (
                            min_ply <= ply <= max_ply
                            and bd[k] == ""
                            and int(pt[k]) == 0
                            and int(dp[k]) >= min_depth
                        ):
                            score_val = int(sc[k])
                            stats["rows_seen_exact"] += 1
                            keep_row = True
                            if abs(score_val) >= decided_cp and decided_keep_prob < 1.0:
                                if rng.random() >= decided_keep_prob:
                                    stats["rows_dropped_decided"] += 1
                                    keep_row = False
                            if keep_row:
                                stm_is_black = (ply & 1) == 0
                                own_c = 1 if stm_is_black else 2
                                opp_c = 2 if stm_is_black else 1
                                b_arr = np.asarray(board, dtype=np.uint8)
                                own_v = (b_arr == own_c).astype(np.uint8)
                                opp_v = (b_arr == opp_c).astype(np.uint8)
                                if w_str == "D":
                                    yg = 0.5
                                elif (w_str == "B") == stm_is_black:
                                    yg = 1.0
                                else:
                                    yg = 0.0
                                cand_rows.append(
                                    (own_v, opp_v, -1 if stm_is_black else 1, score_val, int(dp[k]), ply, yg, idx)
                                )

                    color = 1 if (ply & 1) == 0 else 2
                    board[idx] = color
                    if check_five(board, x, y, color):
                        game_over = True

                if illegal:
                    stats["games_rejected_illegal"] += 1
                    continue

                stats["games_valid"] += 1
                if not cand_rows:
                    continue

                if max_rows_per_game > 0 and len(cand_rows) > max_rows_per_game:
                    pick = rng.choice(len(cand_rows), size=max_rows_per_game, replace=False)
                    cand_rows = [cand_rows[int(i)] for i in sorted(pick)]

                if holdout:
                    b_own = np.stack([r[0] for r in cand_rows], axis=0)
                    b_opp = np.stack([r[1] for r in cand_rows], axis=0)
                    keys = _d4_keys_58_bytes(b_own, b_opp)
                    filtered = []
                    for r, key in zip(cand_rows, keys):
                        if key in holdout:
                            stats["rows_dropped_holdout"] += 1
                        else:
                            filtered.append(r)
                    cand_rows = filtered

                gkey = _game_content_key([str(m) for m in mv])
                for own_v, opp_v, stm_v, score_v, depth_v, ply_v, yg_v, mv_v in cand_rows:
                    own_list.append(own_v)
                    opp_list.append(opp_v)
                    stm_list.append(stm_v)
                    sc_list.append(score_v)
                    dp_list.append(depth_v)
                    ply_list.append(ply_v)
                    y_game_list.append(yg_v)
                    gid_list.append(gkey)
                    mv_list.append(mv_v)
                    stats["rows_kept"] += 1
                    if max_positions > 0 and stats["rows_kept"] >= max_positions:
                        stop_early = True
                        break

    if not own_list:
        raise RuntimeError("Extracted 0 valid AB positions after filtering")

    arrays = {
        "own": np.stack(own_list, axis=0),
        "opp": np.stack(opp_list, axis=0),
        "stm": np.asarray(stm_list, dtype=np.int8),
        "score": np.asarray(sc_list, dtype=np.int32),
        "depth": np.asarray(dp_list, dtype=np.int16),
        "ply": np.asarray(ply_list, dtype=np.int16),
        "y_game": np.asarray(y_game_list, dtype=np.float32),
        "game_id": np.asarray(gid_list, dtype=np.int64),
        "move_idx": np.asarray(mv_list, dtype=np.int16),
    }
    return arrays, stats


def _normalize_replay_chunk(
    pk: np.ndarray,
    gi: np.ndarray,
    pt: np.ndarray,
    gt: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize both compact ([N,1]/[N,1,226]/[N,27]) and full ([N,19]/[N,2,226]/[N,64]) shards (P1-02)."""
    n = int(pk.shape[0])
    if pk.ndim != 3 or pk.shape[1:] != (3, PACKED_BYTES):
        raise ValueError(f"Unsupported replay binaryInputNCHWPacked shape {pk.shape}")

    # Normalize globalInputNC -> [N, 19] float32 with STM at col 5
    if gi.ndim != 2 or gi.shape[0] != n:
        raise ValueError(f"Unsupported replay globalInputNC shape {gi.shape}")
    if gi.shape[1] == 1:
        gi_out = np.zeros((n, 19), dtype=np.float32)
        gi_out[:, 5] = gi[:, 0].astype(np.float32)
    elif gi.shape[1] == 19:
        gi_out = np.ascontiguousarray(gi, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported replay globalInputNC width {gi.shape[1]} (expected 1 or 19)")

    # Normalize policyTargetsNCMove -> [N, 2, 226] int16
    if pt.ndim != 3 or pt.shape[0] != n or pt.shape[2] != HW + 1:
        raise ValueError(f"Unsupported replay policyTargetsNCMove shape {pt.shape}")
    if pt.shape[1] == 1:
        pt_out = np.zeros((n, 2, HW + 1), dtype=np.int16)
        pt_out[:, 0, :] = pt[:, 0, :].astype(np.int16)
    elif pt.shape[1] == 2:
        pt_out = np.ascontiguousarray(pt, dtype=np.int16)
    else:
        raise ValueError(f"Unsupported replay policyTargetsNCMove channels {pt.shape[1]} (expected 1 or 2)")

    # Normalize globalTargetsNC -> [N, 64] float32 preserving value_td_level 0..4 slots
    if gt.ndim != 2 or gt.shape[0] != n or gt.shape[1] < 19:
        raise ValueError(f"Unsupported replay globalTargetsNC shape {gt.shape} (expected width >= 19)")
    if gt.shape[1] == 64:
        gt_out = np.ascontiguousarray(gt, dtype=np.float32)
    else:
        gt_out = np.zeros((n, 64), dtype=np.float32)
        copy_w = min(int(gt.shape[1]), 64)
        gt_out[:, :copy_w] = gt[:, :copy_w].astype(np.float32)

    return np.ascontiguousarray(pk, dtype=np.uint8), gi_out, pt_out, gt_out


def _load_replay_sample(
    replay_dir: Path,
    target_rows: int,
    *,
    holdout_keys: set[bytes],
    seed: int,
) -> dict[str, np.ndarray]:
    """Deterministically sample anchor-replay rows across shards with two-pass remainder fill (P2-05)."""
    if target_rows <= 0:
        return {}
    shards = sorted(p for p in replay_dir.iterdir() if p.is_file() and p.name.endswith(".npz"))
    if not shards:
        raise FileNotFoundError(f"No .npz replay shards found in {replay_dir}")

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(shards))
    per_shard_quota = max(1, math.ceil((target_rows * 1.15) / len(shards)))

    packed_chunks = []
    gin_chunks = []
    pol_chunks = []
    gtgt_chunks = []
    leftover_pool: list[tuple[Path, np.ndarray]] = []
    collected = 0

    def _take_indices(sp: Path, sel: np.ndarray, need: int):
        with np.load(sp) as z:
            pk = z["binaryInputNCHWPacked"][sel]
            gi = z["globalInputNC"][sel]
            pt = z["policyTargetsNCMove"][sel]
            gt = z["globalTargetsNC"][sel]
        pk, gi, pt, gt = _normalize_replay_chunk(pk, gi, pt, gt)
        if holdout_keys and pk.shape[0] > 0:
            own_u8 = np.unpackbits(pk[:, 1, :], axis=1, count=HW, bitorder="big")
            opp_u8 = np.unpackbits(pk[:, 2, :], axis=1, count=HW, bitorder="big")
            keys = _d4_keys_58_bytes(own_u8, opp_u8)
            keep = np.array([k not in holdout_keys for k in keys], dtype=bool)
            pk, gi, pt, gt = pk[keep], gi[keep], pt[keep], gt[keep]
        if pk.shape[0] > need:
            pk, gi, pt, gt = pk[:need], gi[:need], pt[:need], gt[:need]
        return pk, gi, pt, gt

    # Pass 1: balanced per-shard quota
    for idx in order:
        if collected >= target_rows:
            break
        sp = shards[int(idx)]
        with np.load(sp) as z:
            n = int(z["binaryInputNCHWPacked"].shape[0])
        if n == 0:
            continue
        perm_rows = rng.permutation(n)
        take = min(n, per_shard_quota, target_rows - collected + 64)
        sel = perm_rows[:take]
        if take < n:
            leftover_pool.append((sp, perm_rows[take:]))
        pk, gi, pt, gt = _take_indices(sp, sel, target_rows - collected)
        if pk.shape[0] > 0:
            packed_chunks.append(pk)
            gin_chunks.append(gi)
            pol_chunks.append(pt)
            gtgt_chunks.append(gt)
            collected += int(pk.shape[0])

    # Pass 2: top up deficit from unpicked rows in chunks (handles heavy holdout exclusions, P2-06)
    if collected < target_rows and leftover_pool:
        for sp, rem_idx in leftover_pool:
            offset = 0
            while collected < target_rows and offset < rem_idx.size:
                need = target_rows - collected
                chunk_len = min(rem_idx.size - offset, max(need + 64, 256))
                sel = rem_idx[offset : offset + chunk_len]
                offset += chunk_len
                pk, gi, pt, gt = _take_indices(sp, sel, need)
                if pk.shape[0] > 0:
                    packed_chunks.append(pk)
                    gin_chunks.append(gi)
                    pol_chunks.append(pt)
                    gtgt_chunks.append(gt)
                    collected += int(pk.shape[0])

    if not packed_chunks:
        raise RuntimeError(f"Collected 0 replay rows from {replay_dir}")

    return {
        "binaryInputNCHWPacked": np.concatenate(packed_chunks, axis=0),
        "globalInputNC": np.concatenate(gin_chunks, axis=0),
        "policyTargetsNCMove": np.concatenate(pol_chunks, axis=0),
        "globalTargetsNC": np.concatenate(gtgt_chunks, axis=0),
    }


def _pack_gtgt_all_td(wld: np.ndarray) -> np.ndarray:
    """Populate KataGo globalTargetsNC [N, 64] slots for value_td_level 0..4 with exact (W, L, D)."""
    n = int(wld.shape[0])
    out = np.zeros((n, 64), dtype=np.float32)
    for td in range(5):
        out[:, td * 4 : td * 4 + 3] = wld
    return out


def _pack_gin_19(stm_i8: np.ndarray) -> np.ndarray:
    n = int(stm_i8.shape[0])
    g = np.zeros((n, 19), dtype=np.float32)
    g[:, 5] = stm_i8.astype(np.float32)
    return g


def _prepare_clean_split_dir(split_dir: Path, *, overwrite: bool) -> None:
    """Guard against mixing stale shards into reused output directories (P1-03)."""
    if not split_dir.exists():
        split_dir.mkdir(parents=True, exist_ok=True)
        return
    existing = sorted(p for p in split_dir.iterdir() if p.is_file() and p.name.endswith(".npz"))
    if existing:
        if not overwrite:
            raise FileExistsError(
                f"Output split directory {split_dir} already contains {len(existing)} .npz shard(s); "
                "use a fresh --output-dir or pass --overwrite explicitly."
            )
        for p in existing:
            p.unlink()


def _write_npz_shards(
    out_dir: Path,
    *,
    packed: np.ndarray,
    g_in: np.ndarray,
    p_tgt: np.ndarray,
    g_tgt: np.ndarray,
    rows_per_shard: int,
    prefix: str,
    shuffle_seed: int | None = None,
    overwrite: bool = False,
) -> list[str]:
    _prepare_clean_split_dir(out_dir, overwrite=overwrite)
    n = int(packed.shape[0])
    if shuffle_seed is not None and n > 1:
        perm = np.random.default_rng(shuffle_seed).permutation(n)
        packed = packed[perm]
        g_in = g_in[perm]
        p_tgt = p_tgt[perm]
        g_tgt = g_tgt[perm]

    written = []
    shard_idx = 0
    for start in range(0, n, rows_per_shard):
        end = min(start + rows_per_shard, n)
        final_p = out_dir / f"{prefix}_{shard_idx:04d}.npz"
        tmp_p = out_dir / f".{prefix}_{shard_idx:04d}.tmp.npz"
        np.savez_compressed(
            tmp_p,
            binaryInputNCHWPacked=packed[start:end],
            globalInputNC=g_in[start:end],
            policyTargetsNCMove=p_tgt[start:end],
            globalTargetsNC=g_tgt[start:end],
        )
        os.replace(tmp_p, final_p)
        written.append(final_p.name)
        shard_idx += 1
    return written


def build_calibrated_ab_dataset(
    *,
    ab_dirs: list[Path],
    official_weight: Path,
    output_dir: Path,
    min_ply: int = 6,
    max_ply: int = 110,
    min_depth: int = 8,
    max_rows_per_game: int = 16,
    decided_cp: int = 1000,
    decided_keep_prob: float = 0.30,
    max_positions: int = 0,
    cp_scale: str = "auto-off",
    ab_blend: float = 1.0,
    ab_policy_blend: float = 0.0,
    outcome_weight: float = 0.0,
    max_draw_ratio: float = 0.9995,
    max_draw_cap: float = 0.9995,
    val_frac: float = 0.03,
    replay_dir: Path | None = None,
    replay_ratio: float = 0.0,
    rows_per_shard: int = 100_000,
    exclude_jsonl: list[str] | None = None,
    exclude_openings_json: list[str] | None = None,
    batch_size: int = 4096,
    seed: int = 20261226,
    use_cpu: bool = False,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run full P2 calibrated AB dataset pipeline and return calibration_report dict."""
    if not (0.0 <= ab_blend <= 1.0):
        raise ValueError(f"ab_blend must be in [0, 1], got {ab_blend}")
    if not (0.0 <= ab_policy_blend <= 1.0):
        raise ValueError(f"ab_policy_blend must be in [0, 1], got {ab_policy_blend}")
    if not (0.0 <= outcome_weight <= 1.0):
        raise ValueError(f"outcome_weight must be in [0, 1], got {outcome_weight}")
    if not (0.0 < max_draw_ratio <= 1.0):
        raise ValueError(f"max_draw_ratio must be in (0, 1], got {max_draw_ratio}")
    if not (0.0 < max_draw_cap <= 1.0):
        raise ValueError(f"max_draw_cap must be in (0, 1], got {max_draw_cap}")
    if not (0.0 < val_frac < 0.5):
        raise ValueError(f"val_frac must be in (0, 0.5), got {val_frac}")
    if not (0.0 <= replay_ratio < 1.0):
        raise ValueError(f"replay_ratio must be in [0, 1), got {replay_ratio}")
    if replay_ratio > 0.0 and replay_dir is None:
        raise ValueError("replay_ratio > 0 requires --replay-dir")
    if int(rows_per_shard) <= 0:
        raise ValueError(f"rows_per_shard must be > 0, got {rows_per_shard}")
    if int(batch_size) <= 0:
        raise ValueError(f"batch_size must be > 0, got {batch_size}")

    # Fail fast before expensive GPU pass if output directory already contains stale shards (P1-03)
    for sub in ("tdata", "vdata"):
        sub_p = output_dir / sub
        if sub_p.exists() and not overwrite:
            if any(p.is_file() and p.name.endswith(".npz") for p in sub_p.iterdir()):
                raise FileExistsError(
                    f"Output split directory {sub_p} already contains .npz shards; "
                    "use a fresh --output-dir or pass --overwrite."
                )

    holdout_keys = load_holdout_d4_keys(exclude_jsonl, exclude_openings_json)
    arrays, extract_stats = extract_ab_positions(
        ab_dirs,
        min_ply=min_ply,
        max_ply=max_ply,
        min_depth=min_depth,
        max_rows_per_game=max_rows_per_game,
        decided_cp=decided_cp,
        decided_keep_prob=decided_keep_prob,
        max_positions=max_positions,
        holdout_keys=holdout_keys,
        seed=seed,
    )

    device = torch.device("cuda" if (not use_cpu and torch.cuda.is_available()) else "cpu")
    off_model = load_official_dict_model(official_weight, device)
    wld_off, pol_all = evaluate_official_reference(
        off_model,
        arrays["own"],
        arrays["opp"],
        device=device,
        batch_size=batch_size,
        move_idx=arrays["move_idx"],
        ab_policy_blend=ab_policy_blend,
    )

    # Content-keyed game-grouped split so identical games never cross train/val (P1-04)
    unique_games = np.unique(arrays["game_id"])
    if unique_games.size < 2:
        raise ValueError("Need at least 2 distinct valid games to form disjoint train/val splits")
    g_rng = np.random.default_rng(seed + 17)
    g_perm = g_rng.permutation(unique_games)
    n_val_games = max(1, int(round(unique_games.size * val_frac)))
    if n_val_games >= unique_games.size:
        n_val_games = unique_games.size - 1
    val_game_set = set(int(g) for g in g_perm[:n_val_games].tolist())
    is_val = np.array([int(g) in val_game_set for g in arrays["game_id"].tolist()], dtype=bool)
    is_train = ~is_val

    scores = arrays["score"].astype(np.float64)
    is_mate = np.abs(scores) >= MATE_CP_THRESHOLD
    q_off = np.clip(
        wld_off[:, 0].astype(np.float64) + 0.5 * wld_off[:, 2].astype(np.float64),
        NON_MATE_Q_EPS,
        1.0 - NON_MATE_Q_EPS,
    )
    y_game = arrays["y_game"].astype(np.float64)

    # Fit temperatures strictly on TRAIN non-mate exact positions — never leak val (P2-04)
    fit_mask = is_train & (~is_mate)
    has_fit = int(fit_mask.sum()) >= 2
    if has_fit:
        t_game, bce_game = fit_sigmoid_temperature(scores[fit_mask], y_game[fit_mask])
        t_off, bce_off = fit_sigmoid_temperature(scores[fit_mask], q_off[fit_mask])
        cp_off_fit = 200.0 * np.log(q_off[fit_mask] / (1.0 - q_off[fit_mask]))
        med_sc = float(np.median(np.abs(scores[fit_mask])))
        med_off = float(np.median(np.abs(cp_off_fit)))
        t_cp_median = 200.0 * (med_sc / med_off) if med_off > 1e-6 else 200.0
    else:
        t_game = bce_game = t_off = bce_off = t_cp_median = None

    if cp_scale in ("auto-off", "auto-game", "auto-geo"):
        if not has_fit:
            raise RuntimeError(
                f"--cp-scale={cp_scale!r} requires at least 2 non-mate exact rows in train split, "
                f"got {int(fit_mask.sum())}"
            )
        if cp_scale == "auto-off":
            t_used = float(t_off)
        elif cp_scale == "auto-game":
            t_used = float(t_game)
        else:
            t_used = math.sqrt(float(t_game) * float(t_off))
    else:
        t_used = float(cp_scale)
        if not (math.isfinite(t_used) and t_used > 0.0):
            raise ValueError(f"Invalid --cp-scale {cp_scale!r}")

    q_ab = np.where(
        is_mate,
        np.where(scores > 0, MATE_TARGET_Q, 1.0 - MATE_TARGET_Q),
        1.0 / (1.0 + np.exp(-np.clip(scores / t_used, -40.0, 40.0))),
    )
    q_ab = np.clip(q_ab, NON_MATE_Q_EPS, 1.0 - NON_MATE_Q_EPS)
    q_target = ab_blend * q_ab + (1.0 - ab_blend) * q_off
    if outcome_weight > 0.0:
        q_target = (1.0 - outcome_weight) * q_target + outcome_weight * y_game
    q_target = np.clip(q_target, NON_MATE_Q_EPS, 1.0 - NON_MATE_Q_EPS)

    wld_target = reconstruct_wld_preserving_draw(
        q_target,
        wld_off,
        is_mate,
        max_draw_ratio=max_draw_ratio,
        max_draw_cap=max_draw_cap,
    )

    packed_all = _pack_boards_3ch(arrays["own"], arrays["opp"])
    gin_all = _pack_gin_19(arrays["stm"])
    gtgt_all = _pack_gtgt_all_td(wld_target)

    tr_packed = packed_all[is_train]
    tr_gin = gin_all[is_train]
    tr_pol = pol_all[is_train]
    tr_gtgt = gtgt_all[is_train]

    va_packed = packed_all[is_val]
    va_gin = gin_all[is_val]
    va_pol = pol_all[is_val]
    va_gtgt = gtgt_all[is_val]

    replay_rows_requested = 0
    replay_rows_added = 0
    if replay_ratio > 0.0 and replay_dir is not None:
        n_ab_train = int(tr_packed.shape[0])
        replay_rows_requested = int(round(n_ab_train * (replay_ratio / (1.0 - replay_ratio))))
        rep = _load_replay_sample(
            replay_dir,
            replay_rows_requested,
            holdout_keys=holdout_keys,
            seed=seed + 99,
        )
        replay_rows_added = int(rep["binaryInputNCHWPacked"].shape[0])
        tr_packed = np.concatenate([tr_packed, rep["binaryInputNCHWPacked"]], axis=0)
        tr_gin = np.concatenate([tr_gin, rep["globalInputNC"]], axis=0)
        tr_pol = np.concatenate([tr_pol, rep["policyTargetsNCMove"]], axis=0)
        tr_gtgt = np.concatenate([tr_gtgt, rep["globalTargetsNC"]], axis=0)

    output_dir.mkdir(parents=True, exist_ok=True)
    train_shards = _write_npz_shards(
        output_dir / "tdata",
        packed=tr_packed,
        g_in=tr_gin,
        p_tgt=tr_pol,
        g_tgt=tr_gtgt,
        rows_per_shard=rows_per_shard,
        prefix="p2_ab_train",
        shuffle_seed=seed + 101,
        overwrite=overwrite,
    )
    val_shards = _write_npz_shards(
        output_dir / "vdata",
        packed=va_packed,
        g_in=va_gin,
        p_tgt=va_pol,
        g_tgt=va_gtgt,
        rows_per_shard=rows_per_shard,
        prefix="p2_ab_val",
        shuffle_seed=None,
        overwrite=overwrite,
    )

    q_tgt_nm = q_target[~is_mate]
    q_off_nm = q_off[~is_mate]
    cp_tgt_nm = 200.0 * np.log(q_tgt_nm / (1.0 - q_tgt_nm))
    cp_off_nm = 200.0 * np.log(q_off_nm / (1.0 - q_off_nm))
    diff_abs = np.abs(q_ab - q_off)
    ply_arr = arrays["ply"]
    ply_bands = {}
    for bname, lo, hi in (("6-12", 6, 12), ("13-24", 13, 24), ("25-40", 25, 40), ("41-64", 41, 64), ("65+", 65, 225)):
        m = (ply_arr >= lo) & (ply_arr <= hi)
        ply_bands[bname] = {
            "count": int(m.sum()),
            "frac": round(float(m.mean()), 4),
            "mean_abs_q_diff": round(float(diff_abs[m].mean()), 4) if int(m.sum()) > 0 else None,
        }

    train_total = int(tr_packed.shape[0])
    report = {
        "schema": "momoku-p2-calibrated-ab-v1",
        "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "official_weight": str(official_weight.resolve()),
        "official_weight_sha256": _file_sha256(official_weight),
        "ab_dirs": [str(d.resolve()) for d in ab_dirs],
        "holdout_keys_loaded": len(holdout_keys),
        "extract_stats": extract_stats,
        "split": {
            "total_ab_rows": int(scores.size),
            "train_ab_rows": int(is_train.sum()),
            "val_ab_rows": int(is_val.sum()),
            "replay_rows_requested": replay_rows_requested,
            "replay_rows_added": replay_rows_added,
            "replay_ratio_target": replay_ratio,
            "replay_ratio_actual": round(replay_rows_added / train_total, 4) if train_total > 0 else 0.0,
            "train_total_rows": train_total,
            "train_shards": train_shards,
            "val_shards": val_shards,
            "unique_games": int(unique_games.size),
            "val_games": int(n_val_games),
        },
        "calibration": {
            "cp_scale_mode": cp_scale,
            "T_game": round(t_game, 3) if t_game is not None else None,
            "bce_game": round(bce_game, 5) if bce_game is not None else None,
            "T_off": round(t_off, 3) if t_off is not None else None,
            "bce_off": round(bce_off, 5) if bce_off is not None else None,
            "T_cp_median_diag": round(t_cp_median, 3) if t_cp_median is not None else None,
            "T_used": round(t_used, 3),
            "ab_blend": ab_blend,
            "ab_policy_blend": ab_policy_blend,
            "outcome_weight": outcome_weight,
            "max_draw_ratio": max_draw_ratio,
            "max_draw_cap": max_draw_cap,
            "mate_frac": round(float(is_mate.mean()), 5),
            "mean_depth": round(float(arrays["depth"].mean()), 2),
            "median_abs_cp_target_nonmate": round(float(np.median(np.abs(cp_tgt_nm))), 2) if cp_tgt_nm.size else None,
            "median_abs_cp_off_nonmate": round(float(np.median(np.abs(cp_off_nm))), 2) if cp_off_nm.size else None,
            "p90_abs_cp_target_nonmate": round(float(np.percentile(np.abs(cp_tgt_nm), 90)), 2) if cp_tgt_nm.size else None,
            "p90_abs_cp_off_nonmate": round(float(np.percentile(np.abs(cp_off_nm), 90)), 2) if cp_off_nm.size else None,
            "mean_D_target": round(float(wld_target[:, 2].mean()), 4),
            "mean_D_off": round(float(wld_off[:, 2].mean()), 4),
            "mean_abs_q_ab_minus_q_off": round(float(diff_abs.mean()), 4),
            "frac_disagree_gt_015": round(float((diff_abs > 0.15).mean()), 4),
            "frac_disagree_gt_025": round(float((diff_abs > 0.25).mean()), 4),
            "corr_q_ab_q_off": round(float(np.corrcoef(q_ab, q_off)[0, 1]), 5) if q_ab.size > 1 else None,
        },
        "ply_bands": ply_bands,
    }
    rep_path = output_dir / "calibration_report.json"
    tmp_rep = output_dir / ".calibration_report.tmp.json"
    tmp_rep.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp_rep, rep_path)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ab-dir", action="append", required=True, help="Directory with Momoku AB v2 .jsonl.gz shards (repeatable)")
    ap.add_argument("--official-weight", required=True, help="OFFICIAL Mix9sVQ .bin.lz4 or Mix9sVQDictionaryNet .pt")
    ap.add_argument("--output-dir", required=True, help="Output directory for tdata/, vdata/, calibration_report.json")
    ap.add_argument("--min-ply", type=int, default=6)
    ap.add_argument("--max-ply", type=int, default=110)
    ap.add_argument("--min-depth", type=int, default=8)
    ap.add_argument("--max-rows-per-game", type=int, default=16)
    ap.add_argument("--decided-cp", type=int, default=1000)
    ap.add_argument("--decided-keep-prob", type=float, default=0.30)
    ap.add_argument("--max-positions", type=int, default=0, help="Optional cap on extracted AB rows (0=unlimited)")
    ap.add_argument("--cp-scale", default="auto-off", help="auto-off | auto-game | auto-geo | <float cp>")
    ap.add_argument("--ab-blend", type=float, default=1.0, help="Blend weight on calibrated AB q vs OFFICIAL q (default 1.0)")
    ap.add_argument("--ab-policy-blend", type=float, default=0.0, help="Optional soft residual blend onto exact AB bestmove one-hot (0=pure OFFICIAL policy)")
    ap.add_argument("--outcome-weight", type=float, default=0.0, help="Optional hard game-outcome weight (default 0.0)")
    ap.add_argument("--max-draw-ratio", type=float, default=0.9995, help="Max D / D_max(q) ratio on shifted non-mate rows")
    ap.add_argument("--max-draw-cap", type=float, default=0.9995, help="Max draw probability cap on shifted non-mate rows")
    ap.add_argument("--val-frac", type=float, default=0.03)
    ap.add_argument("--replay-dir", default=None, help="Optional directory of OFFICIAL-labeled KataGo .npz shards for anchor replay")
    ap.add_argument("--replay-ratio", type=float, default=0.0, help="Target fraction of replay rows in train split (e.g. 0.25)")
    ap.add_argument("--rows-per-shard", type=int, default=100_000)
    ap.add_argument("--exclude-jsonl", action="append", default=[], help="Held-out JSONL benchmark(s) to exclude by D4 key")
    ap.add_argument("--exclude-openings-json", action="append", default=[], help="Held-out opening book JSON(s) to exclude by D4 key")
    ap.add_argument("--batch-size", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=20261226)
    ap.add_argument("--use-cpu", action="store_true")
    ap.add_argument("--overwrite", action="store_true", help="Remove existing .npz shards in output-dir before writing")
    args = ap.parse_args(argv)

    report = build_calibrated_ab_dataset(
        ab_dirs=[Path(d) for d in args.ab_dir],
        official_weight=Path(args.official_weight),
        output_dir=Path(args.output_dir),
        min_ply=args.min_ply,
        max_ply=args.max_ply,
        min_depth=args.min_depth,
        max_rows_per_game=args.max_rows_per_game,
        decided_cp=args.decided_cp,
        decided_keep_prob=args.decided_keep_prob,
        max_positions=args.max_positions,
        cp_scale=args.cp_scale,
        ab_blend=args.ab_blend,
        ab_policy_blend=args.ab_policy_blend,
        outcome_weight=args.outcome_weight,
        max_draw_ratio=args.max_draw_ratio,
        max_draw_cap=args.max_draw_cap,
        val_frac=args.val_frac,
        replay_dir=Path(args.replay_dir) if args.replay_dir else None,
        replay_ratio=args.replay_ratio,
        rows_per_shard=args.rows_per_shard,
        exclude_jsonl=args.exclude_jsonl,
        exclude_openings_json=args.exclude_openings_json,
        batch_size=args.batch_size,
        seed=args.seed,
        use_cpu=args.use_cpu,
        overwrite=args.overwrite,
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
