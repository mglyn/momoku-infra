#!/usr/bin/env python3
"""L1 Search-Independent NNUE Benchmark Suite (`momoku-nnue-bench`).

Hardened v8 metrics & invariants:
  - Enforces `nnue 1` on EVERY `eval` and `policy` line (not just the first row!),
    and refuses `<internal>` / empty weights unless `--allow-classical` is passed.
  - Rejects duplicate Oracle position IDs and duplicate weight labels.
  - Guarantees mathematically non-negative KL divergences (`>= 0`) by smoothing and
    renormalizing predicted distributions before computing `wr_kl`, `wld_kl_3class`,
    and `pol_kl_with_other` (adds explicit `OTHER` tail bucket for top-K truncated policies).
"""

import argparse
import json
import math
import os
import statistics
import subprocess


def _has_nnue_1(line: str) -> bool:
    toks = line.split()
    for i in range(len(toks) - 1):
        if toks[i] == "nnue" and toks[i + 1] == "1":
            return True
    return False


def _kl_divergence(p: list[float], q: list[float], eps: float = 1e-6) -> float:
    """Strictly non-negative KL(p || q_smooth) where both p and q_smooth sum to 1."""
    ps = sum(max(0.0, x) for x in p)
    if ps <= 0.0:
        return 0.0
    p_norm = [max(0.0, x) / ps for x in p]
    q_sm = [max(0.0, x) + eps for x in q]
    qs = sum(q_sm)
    q_norm = [x / qs for x in q_sm]
    kl = 0.0
    for a, b in zip(p_norm, q_norm):
        if a > 0.0:
            kl += a * math.log(a / b)
    return max(0.0, kl)


def probe_momoku_weight(
    engine_bin: str,
    nnue_path: str,
    positions: list[dict],
    allow_classical: bool = False,
    timeout: float = 600.0,
) -> list[dict]:
    """Run Momoku UCI `eval` and `policy` across all positions in a single subprocess."""
    is_classical = (not nnue_path) or (nnue_path in ("<internal>", "default"))
    if is_classical and not allow_classical:
        raise ValueError(
            f"Refusing classical/unweighted NNUEFile={nnue_path!r}. Pass --allow-classical explicitly."
        )
    if not is_classical and not os.path.isfile(nnue_path):
        raise FileNotFoundError(f"NNUE weight file not found: {nnue_path}")

    cmds = ["uci", f"setoption name NNUEFile value {nnue_path}", "isready"]
    for p in positions:
        mstr = " ".join(p["moves"])
        cmds.append(f"position startpos moves {mstr}" if mstr else "position startpos")
        cmds.append("eval")
        cmds.append("policy")
    cmds.append("quit")

    proc = subprocess.run(
        [engine_bin],
        input="\n".join(cmds) + "\n",
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    )
    eval_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info eval ")]
    pol_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info policy ")]
    if len(eval_lines) != len(positions) or len(pol_lines) != len(positions):
        raise RuntimeError(
            f"Momoku output mismatch: expected {len(positions)} eval/policy lines, "
            f"got {len(eval_lines)} eval and {len(pol_lines)} policy."
        )

    if not is_classical:
        for idx, (ev_l, pol_l) in enumerate(zip(eval_lines, pol_lines)):
            if not _has_nnue_1(ev_l) or not _has_nnue_1(pol_l):
                raise RuntimeError(
                    f"Weight {nnue_path!r} failed NNUE activation at row {idx}: "
                    f"eval={ev_l!r}, policy={pol_l[:120]!r}"
                )

    out = []
    for row_idx, (pos, ev_l, pol_l) in enumerate(zip(positions, eval_lines, pol_lines)):
        ep = ev_l.split()
        cp = int(ep[ep.index("cp") + 1])
        wi = ep.index("wdl")
        w, d, l = int(ep[wi + 1]) / 1000.0, int(ep[wi + 2]) / 1000.0, int(ep[wi + 3]) / 1000.0
        if min(w, d, l) < 0.0 or abs((w + d + l) - 1.0) > 0.01:
            raise ValueError(f"Row {row_idx}: invalid WDL {(w, d, l)} in {ev_l!r}")
        occ = set()
        for mv in pos.get("moves", []):
            mx_s, my_s = mv.split(",")
            occ.add(f"{int(mx_s)},{int(my_s)}")
        pp = pol_l.split()
        if len(pp) < 4 or pp[0] != "info" or pp[1] != "policy" or pp[2] != "nnue":
            raise ValueError(f"Row {row_idx}: malformed policy header in {pol_l!r}")
        pol = []
        seen_sq = set()
        pm_total = 0
        for tok in pp[4:]:
            if ":" not in tok:
                raise ValueError(f"Row {row_idx}: unexpected non-policy token {tok!r} in {pol_l!r}")
            sq, pm_s = tok.split(":", 1)
            parts = sq.split(",")
            if len(parts) != 2:
                raise ValueError(f"Row {row_idx}: malformed policy coordinate {sq!r}")
            x, y = int(parts[0]), int(parts[1])
            if not (0 <= x < 15 and 0 <= y < 15):
                raise ValueError(f"Row {row_idx}: out-of-bounds policy coordinate {(x, y)}")
            norm_sq = f"{x},{y}"
            if norm_sq in occ:
                raise ValueError(f"Row {row_idx}: policy contains occupied cell {norm_sq!r}")
            if norm_sq in seen_sq:
                raise ValueError(f"Row {row_idx}: duplicate policy coordinate {norm_sq!r}")
            pm_val = int(pm_s)
            if pm_val < 0 or pm_val > 1000:
                raise ValueError(f"Row {row_idx}: out-of-range policy permille {pm_val} at {norm_sq!r}")
            seen_sq.add(norm_sq)
            pm_total += pm_val
            pol.append((norm_sq, pm_val / 1000.0))
        if not pol or pm_total <= 0 or pm_total > 1005:
            raise ValueError(f"Row {row_idx}: empty or invalid-sum (pm_total={pm_total}) policy line: {pol_l!r}")
        out.append({"cp": cp, "wdl": (w, d, l), "policy": pol})
    return out


def compute_auc(scores: list[float], labels: list[int]) -> float:
    """Exact Mann-Whitney U ROC-AUC for binary labels {0, 1}."""
    pairs = sorted(zip(scores, labels), key=lambda t: t[0])
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    rank_sum = 0.0
    i = 0
    while i < len(pairs):
        j = i
        while j < len(pairs) and pairs[j][0] == pairs[i][0]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        pos_in_tie = sum(pairs[k][1] for k in range(i, j))
        rank_sum += pos_in_tie * avg_rank
        i = j
    return (rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def score_subset(oracle_rows: list[dict], preds: list[dict]) -> dict:
    eps = 1e-4
    wr_kls, wld_kls_3class, wr_mses, wr_maes, draw_maes, pred_draws = [], [], [], [], [], []
    auc_scores, auc_labels = [], []
    draw_correct = 0
    cal_x, cal_y = [], []

    pol_kls_other, pol_kls_cond, top1_hits, top3_hits, top5_hits = [], [], 0, 0, 0
    only_n, only_r1, only_r3, only_r5 = 0, 0, 0, 0
    p1_sharp, p_ents = [], []

    for o, pr in zip(oracle_rows, preds):
        ow, od, ol = o["oracle_wdl_stm"]
        pw, pd, pl = pr["wdl"]
        o_wr = ow + 0.5 * od
        p_wr = pw + 0.5 * pd

        # Properly normalized, strictly non-negative KL divergences
        wr_kls.append(_kl_divergence([o_wr, 1.0 - o_wr], [p_wr, 1.0 - p_wr], eps=eps))
        wld_kls_3class.append(_kl_divergence([ow, od, ol], [pw, pd, pl], eps=eps))

        wr_mses.append((p_wr - o_wr) ** 2)
        wr_maes.append(abs(p_wr - o_wr))
        draw_maes.append(abs(pd - od))
        pred_draws.append(pd)

        if o_wr >= 0.65:
            auc_scores.append(p_wr)
            auc_labels.append(1)
        elif o_wr <= 0.35:
            auc_scores.append(p_wr)
            auc_labels.append(0)

        o_is_draw = od >= max(ow, ol)
        p_is_draw = pd >= max(pw, pl)
        if o_is_draw == p_is_draw:
            draw_correct += 1

        if 0.02 < o_wr < 0.98 and abs(pr["cp"]) < 10000:
            o_logit = math.log(o_wr / (1.0 - o_wr))
            cal_x.append(o_logit)
            cal_y.append(float(pr["cp"]))

        om = o["oracle_mcts_policy"]
        if om:
            best_sq = om[0][0]
            pred_sqs = [sq for sq, _ in pr["policy"]]
            hit1 = len(pred_sqs) >= 1 and pred_sqs[0] == best_sq
            hit3 = best_sq in pred_sqs[:3]
            hit5 = best_sq in pred_sqs[:5]
            top1_hits += int(hit1)
            top3_hits += int(hit3)
            top5_hits += int(hit5)
            if o.get("is_only_move"):
                only_n += 1
                only_r1 += int(hit1)
                only_r3 += int(hit3)
                only_r5 += int(hit5)

            pred_map = dict(pr["policy"])
            # Top-K distribution with explicit OTHER bucket for truncated tail mass (strictly >= 0!)
            o_probs = [max(0.0, op) for _, op in om]
            p_probs = [max(0.0, pred_map.get(sq, 0.0)) for sq, _ in om]
            o_other = max(0.0, 1.0 - sum(o_probs))
            p_other = max(0.0, 1.0 - sum(p_probs))
            pol_kls_other.append(_kl_divergence(o_probs + [o_other], p_probs + [p_other], eps=eps))
            pol_kls_cond.append(_kl_divergence(o_probs, p_probs, eps=eps))

            if pr["policy"]:
                p1_sharp.append(pr["policy"][0][1])
                ps_sum = sum(q for _, q in pr["policy"] if q > 0)
                if ps_sum > 0:
                    ent = -sum((q / ps_sum) * math.log(max(q / ps_sum, 1e-9)) for _, q in pr["policy"] if q > 0)
                    p_ents.append(ent)

    n = len(oracle_rows)
    slope, corr = float("nan"), float("nan")
    if len(cal_x) >= 10:
        mx, my = statistics.mean(cal_x), statistics.mean(cal_y)
        vx = sum((x - mx) ** 2 for x in cal_x)
        vy = sum((y - my) ** 2 for y in cal_y)
        cov = sum((x - mx) * (y - my) for x, y in zip(cal_x, cal_y))
        if vx > 1e-9:
            slope = cov / vx
        if vx > 1e-9 and vy > 1e-9:
            corr = cov / math.sqrt(vx * vy)

    return {
        "n": n,
        "wdl_kl": statistics.mean(wr_kls),
        "wr_kl": statistics.mean(wr_kls),
        "wld_kl_3class": statistics.mean(wld_kls_3class),
        "wr_mse": statistics.mean(wr_mses),
        "wr_mae": statistics.mean(wr_maes),
        "draw_mae": statistics.mean(draw_maes),
        "mean_pred_draw": statistics.mean(pred_draws),
        "val_auc": compute_auc(auc_scores, auc_labels),
        "val_r": corr,
        "cal_slope": slope,
        "draw_acc": draw_correct / n,
        "pol_kl": statistics.mean(pol_kls_other) if pol_kls_other else float("nan"),
        "pol_kl_with_other": statistics.mean(pol_kls_other) if pol_kls_other else float("nan"),
        "pol_kl_topk_cond": statistics.mean(pol_kls_cond) if pol_kls_cond else float("nan"),
        "pol_top1": top1_hits / n,
        "pol_top3": top3_hits / n,
        "pol_top5": top5_hits / n,
        "only_n": only_n,
        "only_r1": only_r1 / only_n if only_n else float("nan"),
        "only_r3": only_r3 / only_n if only_n else float("nan"),
        "only_r5": only_r5 / only_n if only_n else float("nan"),
        "pol_p1_sharp": statistics.mean(p1_sharp) if p1_sharp else float("nan"),
        "pol_entropy": statistics.mean(p_ents) if p_ents else float("nan"),
    }


def main():
    ap = argparse.ArgumentParser(description="Search-independent L1 NNUE benchmark via Momoku UCI eval+policy")
    ap.add_argument("--engine", required=True, help="Path to Momoku binary (built with eval+policy UCI commands)")
    ap.add_argument("--oracle", required=True, help="Path to oracle_bench.jsonl")
    ap.add_argument("--weights", nargs="+", required=True, help="List of LABEL=PATH or PATH .bin.lz4 weights")
    ap.add_argument("--allow-classical", action="store_true", default=False)
    ap.add_argument("--timeout", type=float, default=600.0, help="Subprocess timeout in seconds per weight")
    ap.add_argument("--json-out", default="", help="Optional path to save full JSON report")
    args = ap.parse_args()

    oracle_rows = []
    seen_ids = set()
    with open(args.oracle, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            r = json.loads(line)
            pid = r.get("id")
            if pid is None or pid == "":
                raise ValueError(f"Missing Oracle id at line {lineno}")
            if pid in seen_ids:
                raise ValueError(f"Duplicate Oracle id={pid!r} at line {lineno}")
            seen_ids.add(pid)
            oracle_rows.append(r)

    buckets = sorted({r["bucket"] for r in oracle_rows})
    print(f"Loaded {len(oracle_rows)} unique Oracle positions across buckets: {buckets}")

    all_reports = {}
    for spec in args.weights:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            path = spec
            label = os.path.basename(path)
        if label in all_reports:
            raise ValueError(f"Duplicate weight label: {label!r}")
        preds = probe_momoku_weight(
            args.engine, path, oracle_rows, allow_classical=args.allow_classical, timeout=args.timeout
        )
        rep = {"overall": score_subset(oracle_rows, preds), "buckets": {}}
        for b in buckets:
            idx = [i for i, r in enumerate(oracle_rows) if r["bucket"] == b]
            rep["buckets"][b] = score_subset([oracle_rows[i] for i in idx], [preds[i] for i in idx])
        all_reports[label] = rep

    print("\n=== L1 Overall NNUE Benchmark (vs High-Visit Zero-Noise KataGomo Oracle) ===")
    hdr = (
        f"{'Weight':22s} | {'WR_KL':>6s} {'WLD3KL':>6s} {'WR_MSE':>6s} {'AUC':>6s} {'Slope':>6s} {'D_MAE':>5s} | "
        f"{'PolKL':>6s} {'Top1':>6s} {'Top3':>6s} {'Top5':>6s} | {'Only@1':>6s} {'Only@3':>6s} | {'P1':>5s} {'Ent':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, rep in all_reports.items():
        m = rep["overall"]
        print(
            f"{label:22s} | {m['wr_kl']:6.3f} {m['wld_kl_3class']:6.3f} {m['wr_mse']:6.4f} {m['val_auc']:6.4f} "
            f"{m['cal_slope']:6.1f} {m['draw_mae']:5.3f} | "
            f"{m['pol_kl_with_other']:6.3f} {100*m['pol_top1']:5.1f}% {100*m['pol_top3']:5.1f}% {100*m['pol_top5']:5.1f}% | "
            f"{100*m['only_r1']:5.1f}% {100*m['only_r3']:5.1f}% | "
            f"{m['pol_p1_sharp']:5.3f} {m['pol_entropy']:5.2f}"
        )

    for b in buckets:
        print(f"\n--- Bucket: {b} ---")
        for label, rep in all_reports.items():
            m = rep["buckets"][b]
            print(
                f"  {label:20s} (n={m['n']:4d}) | WR_KL={m['wr_kl']:.3f} WLD3KL={m['wld_kl_3class']:.3f} "
                f"WR_MSE={m['wr_mse']:.4f} AUC={m['val_auc']:.4f} | "
                f"PolKL={m['pol_kl_with_other']:.3f} Top1={100*m['pol_top1']:5.1f}% Top3={100*m['pol_top3']:5.1f}% "
                f"Only@3={100*m['only_r3']:5.1f}%"
            )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_reports, f, indent=2)
        print(f"\nSaved full JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
