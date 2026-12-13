#!/usr/bin/env python3
"""L1 Search-Independent NNUE Benchmark Suite (`momoku-nnue-bench`).

Evaluates any exported `.bin.lz4` NNUE weight directly through Momoku's C++ `eval` and `policy`
UCI commands (measuring true quantized inference, zero Python/C++ mismatch) against a frozen
high-visit KataGomo Oracle benchmark (`oracle_bench.jsonl`).

Metrics reported overall and per bucket (opening / midgame / endgame / only-move):
  Value (search-param decoupled):
    - WDL KL(Oracle || NNUE)
    - Winrate MSE & MAE  (winrate = W + 0.5*D)
    - Pairwise Ranking AUC (scale-invariant accuracy on decisive pairs!)
    - Calibration Slope k (nnue_cp ~ k * oracle_cp; shows exact NNUEValueScale ratio)
    - Draw Accuracy
  Policy (search-param decoupled):
    - Policy KL(Oracle || NNUE)
    - Top-1 / Top-3 / Top-5 agreement with Oracle MCTS best move
    - Only-Move Recall@1 / @3 / @5 (predicts Policy-LMR blunder_to_mate risk!)
    - Top-1 Sharpness & Entropy (shows PolicyLmrBias/Scale calibration vs Official Mix9)
"""

import argparse
import json
import math
import os
import statistics
import subprocess


def probe_momoku_weight(engine_bin: str, nnue_path: str, positions: list[dict]) -> list[dict]:
    """Run Momoku UCI `eval` and `policy` across all positions in a single subprocess."""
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
    )
    eval_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info eval ")]
    pol_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info policy ")]
    if len(eval_lines) != len(positions) or len(pol_lines) != len(positions):
        raise RuntimeError(
            f"Momoku output mismatch: expected {len(positions)} eval/policy lines, "
            f"got {len(eval_lines)} eval and {len(pol_lines)} policy. "
            f"Ensure Momoku binary is built with UCI `eval` and `policy` commands."
        )

    out = []
    for ev_l, pol_l in zip(eval_lines, pol_lines):
        ep = ev_l.split()
        cp = int(ep[ep.index("cp") + 1])
        wi = ep.index("wdl")
        w, d, l = int(ep[wi + 1]) / 1000.0, int(ep[wi + 2]) / 1000.0, int(ep[wi + 3]) / 1000.0
        pp = pol_l.split()
        pol = []
        for tok in pp[4:]:
            if ":" in tok:
                sq, pm = tok.split(":")
                pol.append((sq, int(pm) / 1000.0))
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
    wdl_kls, wr_mses, wr_maes = [], [], []
    auc_scores, auc_labels = [], []
    draw_correct = 0
    cal_x, cal_y = [], []

    pol_kls, top1_hits, top3_hits, top5_hits = [], 0, 0, 0
    only_n, only_r1, only_r3, only_r5 = 0, 0, 0, 0
    p1_sharp, p_ents = [], []

    for o, pr in zip(oracle_rows, preds):
        ow, od, ol = o["oracle_wdl_stm"]
        pw, pd, pl = pr["wdl"]
        o_wr = ow + 0.5 * od
        p_wr = pw + 0.5 * pd
        # Binary winrate KL(o_wr || p_wr) - exact with KataGomo analysis winrate!
        kl_v = 0.0
        for a, b in ((o_wr, p_wr), (1.0 - o_wr, 1.0 - p_wr)):
            if a > 1e-6:
                kl_v += a * math.log(a / max(b, eps))
        wdl_kls.append(kl_v)

        wr_mses.append((p_wr - o_wr) ** 2)
        wr_maes.append(abs(p_wr - o_wr))

        if o_wr >= 0.65:
            auc_scores.append(p_wr); auc_labels.append(1)
        elif o_wr <= 0.35:
            auc_scores.append(p_wr); auc_labels.append(0)

        o_is_draw = od >= max(ow, ol)
        p_is_draw = pd >= max(pw, pl)
        if o_is_draw == p_is_draw:
            draw_correct += 1

        # Logit calibration on non-extreme positions
        if 0.02 < o_wr < 0.98 and abs(pr["cp"]) < 10000:
            o_logit = math.log(o_wr / (1.0 - o_wr))
            cal_x.append(o_logit)
            cal_y.append(float(pr["cp"]))

        # Policy metrics vs Oracle MCTS policy
        om = o["oracle_mcts_policy"]
        if om:
            best_sq = om[0][0]
            pred_sqs = [sq for sq, _ in pr["policy"]]
            hit1 = (len(pred_sqs) >= 1 and pred_sqs[0] == best_sq)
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
            kl_p = 0.0
            for sq, op in om:
                if op > 1e-6:
                    kl_p += op * math.log(op / max(pred_map.get(sq, 0.0), eps))
            pol_kls.append(kl_p)

            if pr["policy"]:
                p1_sharp.append(pr["policy"][0][1])
                ent = -sum(q * math.log(max(q, 1e-9)) for _, q in pr["policy"] if q > 0)
                p_ents.append(ent)

    n = len(oracle_rows)
    # Fit nnue_cp = slope * oracle_logit + intercept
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
        "wdl_kl": statistics.mean(wdl_kls),
        "wr_mse": statistics.mean(wr_mses),
        "wr_mae": statistics.mean(wr_maes),
        "val_auc": compute_auc(auc_scores, auc_labels),
        "val_r": corr,
        "cal_slope": slope,
        "draw_acc": draw_correct / n,
        "pol_kl": statistics.mean(pol_kls) if pol_kls else float("nan"),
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
    ap.add_argument("--json-out", default="", help="Optional path to save full JSON report")
    args = ap.parse_args()

    oracle_rows = [json.loads(l) for l in open(args.oracle, encoding="utf-8") if l.strip()]
    buckets = sorted({r["bucket"] for r in oracle_rows})
    print(f"Loaded {len(oracle_rows)} Oracle positions across buckets: {buckets}")

    all_reports = {}
    for spec in args.weights:
        if "=" in spec:
            label, path = spec.split("=", 1)
        else:
            path = spec
            label = os.path.basename(path)
        preds = probe_momoku_weight(args.engine, path, oracle_rows)
        rep = {"overall": score_subset(oracle_rows, preds), "buckets": {}}
        for b in buckets:
            idx = [i for i, r in enumerate(oracle_rows) if r["bucket"] == b]
            rep["buckets"][b] = score_subset([oracle_rows[i] for i in idx], [preds[i] for i in idx])
        all_reports[label] = rep

    # Print crisp overall comparison table
    print("\n=== L1 Overall NNUE Benchmark (vs High-Visit Zero-Noise KataGomo Oracle) ===")
    hdr = (
        f"{'Weight':22s} | {'WDL_KL':>6s} {'WR_MSE':>6s} {'AUC':>6s} {'Val_r':>6s} {'Slope':>6s} | "
        f"{'Pol_KL':>6s} {'Top1':>6s} {'Top3':>6s} {'Top5':>6s} | {'Only@1':>6s} {'Only@3':>6s} {'Only@5':>6s} | {'P1':>5s} {'Ent':>5s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, rep in all_reports.items():
        m = rep["overall"]
        print(
            f"{label:22s} | {m['wdl_kl']:6.3f} {m['wr_mse']:6.4f} {m['val_auc']:6.4f} {m['val_r']:6.3f} {m['cal_slope']:6.1f} | "
            f"{m['pol_kl']:6.3f} {100*m['pol_top1']:5.1f}% {100*m['pol_top3']:5.1f}% {100*m['pol_top5']:5.1f}% | "
            f"{100*m['only_r1']:5.1f}% {100*m['only_r3']:5.1f}% {100*m['only_r5']:5.1f}% | "
            f"{m['pol_p1_sharp']:5.3f} {m['pol_entropy']:5.2f}"
        )

    for b in buckets:
        print(f"\n--- Bucket: {b} ---")
        for label, rep in all_reports.items():
            m = rep["buckets"][b]
            print(
                f"  {label:20s} (n={m['n']:4d}) | WDL_KL={m['wdl_kl']:.3f} WR_MSE={m['wr_mse']:.4f} AUC={m['val_auc']:.4f} | "
                f"Pol_KL={m['pol_kl']:.3f} Top1={100*m['pol_top1']:5.1f}% Top3={100*m['pol_top3']:5.1f}% "
                f"Only@3={100*m['only_r3']:5.1f}%"
            )

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(all_reports, f, indent=2)
        print(f"\nSaved full JSON report to {args.json_out}")


if __name__ == "__main__":
    main()
