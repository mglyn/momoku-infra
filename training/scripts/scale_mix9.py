"""Compare nested training sets at equal S1 compute on one reserved GPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess

import yaml

from training.models.mix9.__main__ import ROOT, verify_trainer
from training.scripts.b1024 import config


def configs(data, source, out):
    s1, s2 = [config(data, out, i, False) for i in (1, 2)]
    for cfg in (s1, s2):
        cfg["val_datas"] = [str(source / Path(d).name) for d in cfg["val_datas"]]
        cfg["data_pipeline"]["advanced"]["decoded_cache_bytes"] = "9GiB"
    s1.update(iterations=32768, ema_decay=0.999, log_interval=512, show_interval=512,
              val_interval=8192, save_interval=8192, temp_save_interval=8192)
    return s1, s2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--trainer", type=Path, required=True)
    p.add_argument("--subsets", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arms", nargs="+", choices=("quarter", "half", "full"),
                   default=["quarter", "half", "full"])
    args = p.parse_args()
    trainer = args.trainer.resolve()
    verify_trainer(trainer)
    subsets = args.subsets.resolve()
    meta = json.loads((subsets/"manifest.json").read_text())
    source = Path(meta["source"])
    env = os.environ.copy()
    for key in ("STAGE1_IMPORT", "STAGE1_SHA256"):
        env.pop(key, None)
    env.update(PYTHONPATH=os.pathsep.join([str(ROOT), str(trainer)]), TRAINER_DIR=str(trainer),
               NUM_PROCESSES="1", STAGE1_ONLY="1", RESUME_STAGE2="0", ALLOW_NONFINAL_EMA="0",
               STAGE1_DYNAMO_MODE="default", DYNAMO_BACKEND="inductor", PYTHONUNBUFFERED="1",
               MOMOKU_GRAPH_LINES="1", MOMOKU_FUSE_LINES="1")
    for arm in args.arms:
        out = args.output.resolve()/arm
        data = source if arm == "full" else subsets/arm
        expected = {r["name"] for r in meta["files"]}
        cfgs = configs(data, source, out)
        actual = {f"{f.parent.name}/{f.name}" for key in ("train_datas", "val_datas")
                  for d in cfgs[0][key] for f in Path(d).glob("*.npz")}
        if actual != expected:
            raise ValueError(f"Unexpected shards for {arm}: {actual ^ expected}")
        out.mkdir(parents=True, exist_ok=False)
        for i, cfg in enumerate(cfgs, 1):
            path = out/f"stage{i}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            env[f"STAGE{i}_CFG"] = str(path)
        env["OUT_WEIGHT"] = str(out/"unused.bin.lz4")
        print(f'Start {arm} training rows={meta["rows"][arm]}', flush=True)
        with (out/"train.log").open("x") as log:
            subprocess.run(["bash", str(ROOT/"training/scripts/train_mix9svq.sh")], env=env,
                           check=True, stdout=log, stderr=subprocess.STDOUT)
        (out/"complete").touch()
        print(f"Verified {arm} EMA", flush=True)


if __name__ == "__main__":
    main()
