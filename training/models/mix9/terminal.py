"""Train-only TD0 interpolation without changing the source ordering or sampler."""
import hashlib
import json
import os
from pathlib import Path

from datagen.mix_terminal import MCTS, UNCHANGED, mix


def decode_target(canonical, targets, level):
    parent = Path(canonical).parent.name
    if level != 4 or parent not in MCTS + UNCHANGED:
        raise ValueError("Expected a blended_v7 shard at TD4")
    if parent not in MCTS:
        return targets
    fraction = float(os.environ["MOMOKU_TD_FRACTION"])
    return mix(targets, fraction)[0]


def trace_batch(data):
    """Hash actual, ordered training tensors after augmentation, outside compilation."""
    if "MOMOKU_TD_RUN" not in os.environ:
        return
    record = {}
    for name in ("board_input", "policy_target", "value_target"):
        x = data[name].detach().cpu().contiguous().numpy()
        record[name] = hashlib.sha256(x.tobytes()).hexdigest()
    record["rows"] = len(x)
    with (Path(os.environ["MOMOKU_TD_RUN"]) / "batches.jsonl").open("a") as f:
        f.write(json.dumps(record)+"\n")


def compare_runs(root):
    root = Path(root)
    a, b = [root / arm for arm in ("control", "td25")]
    records = []
    for arm in (a, b):
        history = [json.loads(s) for s in (arm/"batches.jsonl").read_text().splitlines()]
        if len(history) != 4096 or any(row["rows"] != 1024 for row in history):
            raise ValueError(f"Incomplete training trace for {arm}")
        records.append(history)
    counts = {k: sum(x[k] != y[k] for x, y in zip(*records, strict=True))
              for k in ("board_input", "policy_target", "value_target")}
    if counts["board_input"] or counts["policy_target"] or not counts["value_target"]:
        raise ValueError(f"Unsuitable paired comparison: {counts}")
    return counts
