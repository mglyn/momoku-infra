"""Compare nested training sets at equal S1 compute on RTX 5090 / 5090 D v2."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import yaml

from training.models.mix9.__main__ import ROOT, build_stage_config, verify_trainer
from training.models.mix9.preflight import PROFILES, validate_training_plan


def configs(data, source, out, profile="5090dv2"):
    s1, s2 = [build_stage_config(data, out, i, profile, "screen", batch_size=4096) for i in (1, 2)]
    for cfg in (s1, s2):
        cfg["val_datas"] = [str(source / Path(d).name) for d in cfg["val_datas"]]
    # 8,192 * 4,096 = 33,554,432 samples (matched compute to historical 32,768 * 1,024).
    s1.update(iterations=8192, ema_decay=0.999, log_interval=256, show_interval=256,
              val_interval=2048, save_interval=2048, temp_save_interval=2048)
    return s1, s2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trainer", type=Path, required=True)
    p.add_argument("--subsets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", choices=sorted(PROFILES), default="5090dv2")
    p.add_argument("--arms", nargs="+", choices=("quarter", "half", "full"),
                   default=["quarter", "half", "full"])
    args = p.parse_args()
    trainer = args.trainer.resolve()
    verify_trainer(trainer)
    subsets = args.subsets.resolve()
    meta = json.loads((subsets / "manifest.json").read_text(encoding="utf-8"))
    source = Path(meta["source"])
    env = os.environ.copy()
    for key in ("STAGE1_IMPORT", "STAGE1_SHA256"):
        env.pop(key, None)
    env.update(
        PYTHONPATH=os.pathsep.join([str(ROOT), str(trainer)]),
        TRAINER_DIR=str(trainer),
        MOMOKU_GPU_PROFILE=args.profile,
        NUM_PROCESSES="1",
        STAGE1_ONLY="1",
        RESUME_STAGE2="0",
        ALLOW_NONFINAL_EMA="0",
        STAGE1_DYNAMO_MODE="reduce-overhead",
        STAGE2_DYNAMO_MODE="reduce-overhead",
        DYNAMO_BACKEND="inductor",
        PYTHONUNBUFFERED="1",
        MOMOKU_GRAPH_LINES="0",
        MOMOKU_FUSE_LINES="1",
    )
    for arm in args.arms:
        out = args.output.resolve() / arm
        data = source if arm == "full" else subsets / arm
        expected = {r["name"] for r in meta["files"]}
        cfgs = configs(data, source, out, profile=args.profile)
        actual = {
            f"{f.parent.name}/{f.name}"
            for key in ("train_datas", "val_datas")
            for d in cfgs[0][key]
            for f in Path(d).glob("*.npz")
        }
        if actual != expected:
            raise ValueError(f"Unexpected shards for {arm}: {actual ^ expected}")
        validate_training_plan(
            cfgs[0], cfgs[1], env, profile=args.profile, stage1_only=True, check_shards_exist=True
        )
        out.mkdir(parents=True, exist_ok=False)
        for i, cfg in enumerate(cfgs, 1):
            path = out / f"stage{i}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            env[f"STAGE{i}_CFG"] = str(path)
        env["OUT_WEIGHT"] = str(out / "unused.bin.lz4")
        print(f'Start {arm} training rows={meta["rows"][arm]}', flush=True)
        with (out / "train.log").open("x", encoding="utf-8") as log:
            subprocess.run(
                ["bash", str(ROOT / "training/scripts/train_mix9svq.sh")],
                env=env,
                check=True,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        (out / "complete").touch()
        print(f"Verified {arm} EMA", flush=True)


if __name__ == "__main__":
    main()
