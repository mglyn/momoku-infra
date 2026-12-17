"""[LEGACY] Prepare a historical B1024 config for archive ablations.

For production RTX 5090 / 5090 D v2 training, use ``python -m training.models.mix9 train``
which enforces BS=4096 + fused LineTable + Inductor reduce-overhead (3.13x faster) and
runs fail-fast hardware/efficiency preflight checks.
"""

import argparse
from pathlib import Path

import yaml


def config(data, out, stage, pilot, reversal_pool=False, screen=False):
    model = "mix9s" if stage == 1 else "mix9svq"
    template = Path(__file__).resolve().parents[1] / "configs" / f"{model}_f15_stage{stage}.yaml"
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    cfg.pop("load_from", None)  # Launcher selects the verified stage 1 EMA.
    cfg["train_datas"] = [str(data / d) for d in ("mcts_v5", "mcts_inc", "ab_w1", "ab_w2")]
    cfg["val_datas"] = [str(data / d) for d in ("vdata_mcts", "vdata_ab")]
    cfg["dataset_args"]["shuffle_window_size"] = 524288
    cfg["data_pipeline"] = {
        "host_memory_budget": "24GiB", "data_cpu_budget": 12, "adaptation": "manual",
        "advanced": {"decoded_cache_bytes": "15GiB", "decode_workers": 8,
                     "decode_chunk_batches": 4, "ready_queue_batches": 32, "pin_memory": True},
    }
    steps = (192000, 56000)[stage - 1] if not pilot else (512, 256)[stage - 1]
    if screen:
        steps = (4096, 1024)[stage - 1]
    interval = steps if pilot else steps // 8
    # Match decay per 4096 samples. Scale peak AdamW LR by sqrt(batch ratio).
    cfg.update(rundir=str(out / model), batch_size=1024, iterations=steps,
               learning_rate=(0.0014, 0.00035)[stage - 1], ema_decay=0.999 ** 0.25,
               random_seed=42, log_interval=64 if pilot else 1000,
               show_interval=64 if pilot else 1000, val_interval=interval,
               save_interval=interval, temp_save_interval=interval)
    if stage == 2:
        cfg["model_args"]["ema_decay"] = 0.995 ** 0.25
    if screen:
        # Short schedule for paired convergence and throughput tests only.
        cfg.update(log_interval=256, show_interval=256, save_interval=steps,
                   temp_save_interval=steps, val_interval=steps, ema_decay=0.998)
    if reversal_pool:
        cfg["model_args"]["reversal_pool"] = True
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    duration = parser.add_mutually_exclusive_group()
    duration.add_argument("--pilot", action="store_true")
    duration.add_argument("--screen", action="store_true",
                          help="4096 + 1024 steps for matched short comparisons, not release evaluation")
    parser.add_argument("--reversal-pool", action="store_true",
                        help="Requires trainer-reversal-pool.patch in the trainer checkout")
    args = parser.parse_args()
    out = args.output.resolve()
    configs = [config(args.data.resolve(), out, stage, args.pilot, args.reversal_pool, args.screen)
               for stage in (1, 2)]
    for path in configs[0]["train_datas"] + configs[0]["val_datas"]:
        if not any(Path(path).glob("*.npz")):
            parser.error(f"No shards under {path}")
    out.mkdir(parents=True, exist_ok=False)
    for stage, cfg in enumerate(configs, 1):
        (out / f"stage{stage}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


if __name__ == "__main__":
    main()
