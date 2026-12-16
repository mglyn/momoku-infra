"""Extract evaluation-only positions from an audited paired Freestyle STC match."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def canonical(moves):
    """D4 equivalence includes stone color, but ignores transposed move order."""
    points = [(int(x)-7, int(y)-7, i % 2)
              for i, (x, y) in enumerate(m.split(",") for m in moves)]
    return min(tuple(sorted((c, sx*(y if swap else x), sy*(x if swap else y))
                            for x, y, c in points))
               for sx in (-1, 1) for sy in (-1, 1) for swap in (False, True))


def read_pairs(directory):
    meta = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    if (meta["preset"], meta["mode"], meta["rule"], meta["tc"]) != ("stc", "clock", "freestyle", "10+0.1"):
        raise ValueError("Only Freestyle STC clock games are eligible")
    if Path(meta["openings"]).name != "stc_tune_256.json":
        raise ValueError("Unexpected opening book")
    audit = json.loads((directory / "audit.json").read_text(encoding="utf-8"))
    path = directory / "games.jsonl"
    if audit["status"] != "PASS" or audit["games_sha256"] != meta["games_sha256"]:
        raise ValueError("Missing matching PASS audit")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != audit["games_sha256"]:
            raise ValueError("Game log has changed")
        f.seek(0)
        for line in f:
            pair = json.loads(line)
            if not pair["opening_id"].startswith("stc-"):
                raise ValueError("Unexpected opening id")
            yield pair


def decisions(pairs, seen):
    # Sample before looking at results. Reserve the separate swing cohort for diagnosis.
    difficult = []
    for pair in pairs:
        for side in ("black", "white"):
            g = pair["game_cand_" + side]
            moves, start, search = g["moves"], g["opening_plies"], g["search"]
            if len(search) + start != len(moves):
                raise ValueError("Search telemetry does not align with moves")
            for player in ("cand", "base"):
                black = (player == "cand") == (side == "black")
                prefix = f"{pair['opening_id']}_{side}_{player}"
                plies = [i for i in range(max(13, start), min(46, len(moves)))
                         if (i % 2 == 0) == black]
                if not plies:
                    continue
                i = min(plies, key=lambda n: hashlib.sha256(f"{prefix}_{n}".encode()).digest())
                key = canonical(moves[:i])
                if key not in seen:
                    seen.add(key)
                    yield {"id": f"{prefix}_{i}", "bucket": f"sample_{player}",
                           "moves": moves[:i], "played": moves[i]}
                swings = []
                for i in plies:
                    j = i - start
                    if j + 2 >= len(search):
                        continue
                    now, later = search[j]["score"], search[j+2]["score"]
                    if now is None or later is None or abs(now) > 500:
                        continue
                    drop = now - later
                    if drop >= 200:
                        swings.append((drop, i))
                if swings:
                    drop, i = max(swings)
                    difficult.append({"id": f"{prefix}_{i}", "bucket": f"swing_{player}",
                                      "moves": moves[:i], "played": moves[i], "drop_cp": drop})
    for row in difficult:
        key = canonical(row["moves"])
        if key not in seen:
            seen.add(key)
            yield row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--match", type=Path, required=True)
    parser.add_argument("--exclude", type=Path, required=True, help="Existing Oracle JSONL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.exclude.open(encoding="utf-8") as f:
        seen = {canonical(json.loads(line)["moves"]) for line in f if line.strip()}
    rows = list(decisions(read_pairs(args.match), seen))
    if not rows:
        parser.error("No eligible positions")
    with args.output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(Counter(r["bucket"] for r in rows))
