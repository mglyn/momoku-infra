"""Install the Mix9 trainer adapter or train and export one B1024 experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

import yaml

from training.scripts.b1024 import config


ROOT = Path(__file__).resolve().parents[3]
TRAINER_REV = "3aaf991663bd415fae10618588acf6eead7e35de"
PATCHES = [ROOT / "patches" / f"trainer-{p}.patch" for p in ("vq-metrics", "line-table")]
# Defaults describe tested software environments. Both switches are overridable.
PROFILES = {"5090": ("graph", "keops"), "5090dv2": ("graph-fused", "triton")}
BACKENDS = ("table", "fused", "graph", "graph-fused")


def verify_trainer(trainer, install=False):
    def git(*args, check=True):
        return subprocess.run(["git", "-C", str(trainer), *args], text=True,
                              capture_output=True, check=check)

    if git("rev-parse", "HEAD").stdout.strip() != TRAINER_REV:
        raise ValueError(f"Expected a dedicated trainer checkout at {TRAINER_REV}")
    opts = ("apply", "--ignore-whitespace")
    if git(*opts, "--reverse", "--check", *PATCHES, check=False).returncode == 0:
        return
    if not install:
        raise ValueError("Missing Mix9 patches. Run the prepare command first.")
    if git("status", "--porcelain", "--untracked-files=no").stdout.strip():
        raise ValueError("Use a clean, separate trainer checkout for the Mix9 adapter")
    git(*opts, "--check", *PATCHES)
    git(*opts, *PATCHES)


def recipe(profile, mode, backend, vq, data, output):
    default_backend, default_vq = PROFILES[profile]
    backend, vq = backend or default_backend, vq or default_vq
    settings = {"profile": profile, "mode": mode, "backend": backend, "vq": vq,
                "trainer_rev": TRAINER_REV, "data": str(data)}
    configs = [config(data, output, stage, mode == "pilot", screen=mode == "screen")
               for stage in (1, 2)]
    configs[1]["model_args"]["accelerated_search"] = vq == "triton"
    return settings, configs


def launch(args):
    trainer = args.trainer.resolve(strict=True)
    verify_trainer(trainer, args.action == "prepare")
    if args.action == "prepare":
        print(f"Mix9 adapter ready in {trainer}")
        return
    if not (trainer / ".venv/bin/accelerate").is_file():
        raise ValueError("Install the trainer dependencies in TRAINER_DIR/.venv")
    out = args.output.resolve()
    settings, configs = recipe(args.profile, args.mode, args.backend, args.vq,
                               args.data.resolve(), out)
    for folder in configs[0]["train_datas"] + configs[0]["val_datas"]:
        if not any(Path(folder).glob("*.npz")):
            raise ValueError(f"No shards under {folder}")
    manifest = out / "recipe.json"
    files = {out / f"stage{i}.yaml": cfg for i, cfg in enumerate(configs, 1)}
    weight = out / "model.bin.lz4"
    if args.resume:
        if weight.exists() or json.loads(manifest.read_text()) != settings:
            raise ValueError("Run complete or recipe changed. Use a new output directory.")
        for path, cfg in files.items():
            if yaml.safe_load(path.read_text()) != cfg:
                raise ValueError(f"Resume config differs: {path}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        for path, cfg in files.items():
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    env = os.environ.copy()
    for key in ("STAGE1_IMPORT", "STAGE1_SHA256"):
        env.pop(key, None)
    backend = settings["backend"]
    env.update(
        PYTHONPATH=os.pathsep.join([str(ROOT), str(trainer)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])),
        TRAINER_DIR=str(trainer), OUT_WEIGHT=str(weight),
        STAGE1_CFG=str(out / "stage1.yaml"), STAGE2_CFG=str(out / "stage2.yaml"),
        NUM_PROCESSES="1", STAGE1_ONLY="0", RESUME_STAGE2=str(int(args.resume)),
        STAGE1_DYNAMO_MODE="default", STAGE2_DYNAMO_MODE="default", DYNAMO_BACKEND="inductor",
        ALLOW_NONFINAL_EMA="0", PYTHONUNBUFFERED="1",
        MOMOKU_GRAPH_LINES=str(int(backend.startswith("graph"))),
        MOMOKU_FUSE_LINES=str(int(backend.endswith("fused"))),
    )
    print(json.dumps(settings), flush=True)
    subprocess.run(["bash", str(ROOT / "training/scripts/train_mix9svq.sh")], env=env, check=True)
    sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    (out / "model.sha256").write_text(f"{sha}  {weight.name}\n")
    print(f"Exported {weight} ({sha})")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Apply patches to a pinned, isolated checkout")
    train = commands.add_parser("train", help="Train S1, load final S1 EMA, train S2 and export")
    for cmd in (prepare, train):
        cmd.add_argument("--trainer", type=Path, required=True)
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--profile", choices=PROFILES, required=True)
    train.add_argument("--mode", choices=("pilot", "screen", "full"), default="pilot")
    train.add_argument("--backend", choices=BACKENDS)
    train.add_argument("--vq", choices=("keops", "triton"))
    train.add_argument("--resume", action="store_true")
    try:
        launch(p.parse_args())
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.error(getattr(exc, "stderr", None) or str(exc))


if __name__ == "__main__":
    main()
