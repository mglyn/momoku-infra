"""Profile warmed-up Mix9s/VQ steps in fresh directories with the pinned trainer."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import statistics
import subprocess
from collections import Counter

import yaml


def launch_labels(events):
    # CUDA kernels are asynchronous. Attribute via the host launch correlation,
    # never by intersecting device timestamps with a CPU scope.
    scopes = {}
    for e in events:
        if e.get("ph") != "X":
            continue
        name = e.get("name", "")
        if name.startswith("mix9/") and e.get("cat") != "gpu_user_annotation":
            phase = name.split("/", 1)[1]
        elif name.startswith("autograd::engine::evaluate_function:"):
            # The autograd worker launches CUDA operations on a separate thread.
            phase = "bwd"
        else:
            continue
        scopes.setdefault((e["pid"], e["tid"]), []).append((e["ts"], e["ts"] + e["dur"], phase))
    labels = {}
    for e in events:
        if e.get("cat") not in ("cuda_runtime", "cuda_driver") or e.get("ph") != "X":
            continue
        corr = e.get("args", {}).get("correlation")
        if corr is None:
            continue
        for start, end, name in scopes.get((e["pid"], e["tid"]), []):
            if start <= e["ts"] < end:
                labels[corr] = name
                break
    return labels


def summarize_events(events):
    """Cumulative GPU kernel time is not wall time. Merge intervals for overlap."""
    us, launches = Counter(), Counter()
    labels = launch_labels(events)
    phases = {}
    spans = []
    for e in events:
        if e.get("cat") != "kernel" or e.get("ph") != "X" or e.get("dur", 0) <= 0:
            continue
        name = e["name"]
        phase = labels.get(e.get("args", {}).get("correlation"), "unattributed")
        phases.setdefault(phase, Counter())[name] += e["dur"]
        us[name] += e["dur"]
        launches[name] += 1
        spans.append((e["ts"], e["ts"] + e["dur"]))
    if not spans:
        return {"kernel_count": 0, "warning": "Trace lacks CUDA kernel events. Check CUPTI access."}
    total = sum(us.values())
    spans.sort()
    busy = 0.0
    end = spans[0][0]
    for start, stop in spans:
        busy += max(0, stop - max(end, start))
        end = max(end, stop)
    return {
        "kernel_count": len(spans),
        "kernel_sum_ms": total / 1000,
        "kernel_union_ms": busy / 1000,
        "kernel_span_ms": (end - spans[0][0]) / 1000,
        "phase_kernels_ms": {
            phase: {name: dur / 1000 for name, dur in times.most_common()}
            for phase, times in phases.items()
        },
        "kernels": [{"name": name, "calls": launches[name], "total_ms": dur / 1000,
                     "fraction_of_sum": dur / total} for name, dur in us.most_common()],
    }


def summarize_run(directory):
    with (directory / "training_log.jsonl").open() as f:
        # 1..32 includes compilation, 129..160 includes profiling overhead.
        windows = [r["running_stat"] for r in map(json.loads, f)
                   if "train_loss" in r and r["it"] in (64, 96, 128)]
    if len(windows) != 3:
        raise RuntimeError(f"Missing steady-state timing windows in {directory}")
    keys = [k for k in windows[-1] if k.startswith("prof/") or k in ("it/s", "entry/s")]
    timing = {k: statistics.median(w[k] for w in windows) for k in keys}
    (trace,) = (directory / "profile_trace").glob("*.json.gz")
    with gzip.open(trace, "rt", encoding="utf-8") as f:
        summary = summarize_events(json.load(f)["traceEvents"])
    summary["median_untraced"] = timing
    return summary


def prepare(config, checkpoint, out):
    cfg = yaml.safe_load(config.read_text())
    if cfg["model_type"] not in ("mix9s", "mix9svq"):
        raise ValueError("Expected Mix9s or Mix9sVQ")
    cfg.update(rundir=str(out), load_from=str(checkpoint.resolve(strict=True)),
               iterations=160, log_interval=32, show_interval=32, val_interval=160,
               save_interval=160, temp_save_interval=160,
               profiler_args={"timing": True, "trace_at": [128], "trace_iters": 8})
    for k in ("val_datas", "val_dataset_args", "val_dataset_type"):
        cfg.pop(k, None)
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trainer", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ema", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    directory = args.out.resolve()
    config = prepare(args.config, args.ema, directory)
    directory.mkdir(parents=True, exist_ok=False)
    cfg_path = directory / "profile.yaml"
    cfg_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    trainer = args.trainer.resolve()
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    subprocess.run([
        str(trainer / ".venv/bin/accelerate"), "launch", "--mixed_precision", "bf16",
        "--num_processes", "1", "--num_machines", "1", "--dynamo_backend", "inductor",
        "--dynamo_mode", "default", str(Path(__file__).resolve()), "--train", "-c", str(cfg_path),
    ], cwd=trainer, check=True, env=env)
    result = summarize_run(directory)
    result.update(model=config["model_type"], batch_size=config["batch_size"],
                  checkpoint=args.ema.name, sha256=hashlib.sha256(args.ema.read_bytes()).hexdigest())
    (directory / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(result["median_untraced"], result["kernel_count"], "CUDA kernels")


def labelled_train():
    from contextlib import contextmanager, nullcontext
    import runpy
    import torch
    sys.path.insert(0, os.getcwd())
    from trainer.profiler import TrainerProfiler

    original = TrainerProfiler.region

    @contextmanager
    def region(self, name):
        # Only this diagnostic child process is modified. Clip is nested under opt.
        trace = self._trace is not None and name != "clip"
        with original(self, name), (torch.profiler.record_function("mix9/" + name) if trace else nullcontext()):
            yield

    TrainerProfiler.region = region
    sys.argv.pop(1)
    runpy.run_path("train.py", run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--train"]:
        labelled_train()
    else:
        main()
