"""Install the Mix9 trainer adapter or train and export on RTX 5090 / 5090 D v2."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import yaml

from training.models.mix9.preflight import (
    BACKENDS,
    PROFILES,
    PreflightError,
    code_fingerprint,
    validate_training_plan,
)


ROOT = Path(__file__).resolve().parents[3]
DEFAULT_TRAINER = ROOT / "training" / "trainer"
REQUIRED_TRAINER_FILES = (
    "train.py",
    "export.py",
    "model/mixnet.py",
    "model/mixnet_vq.py",
    "model/ops/vector_quantization.py",
)
V7_TRAIN_SUBDIRS = ("mcts_v5", "mcts_inc", "ab_w1", "ab_w2")
V7_VAL_SUBDIRS = ("vdata_mcts", "vdata_ab")


def verify_trainer(trainer: Path) -> None:
    """Verify the native in-repo Mix9 trainer tree is present and intact."""
    missing = [rel for rel in REQUIRED_TRAINER_FILES if not (trainer / rel).is_file()]
    if missing:
        raise ValueError(
            f"Incomplete Mix9 trainer directory {trainer}: missing {', '.join(missing)}"
        )


def resolve_trainer_tools(trainer: Path) -> tuple[Path, Path]:
    """Resolve (python, accelerate) for running the native Mix9 trainer."""
    venv_py = trainer / ".venv/bin/python"
    env_py = os.environ.get("MOMOKU_TRAINER_PYTHON")
    if venv_py.is_file():
        py = venv_py
    elif env_py and Path(env_py).is_file():
        py = Path(env_py)
    else:
        py = Path(sys.executable)

    venv_acc = trainer / ".venv/bin/accelerate"
    sibling_acc = py.parent / "accelerate"
    which_acc = shutil.which("accelerate")
    if venv_acc.is_file():
        acc = venv_acc
    elif sibling_acc.is_file():
        acc = sibling_acc
    elif which_acc:
        acc = Path(which_acc)
    else:
        raise ValueError(
            f"Could not find 'accelerate' alongside {py} or in {trainer / '.venv/bin'}"
        )
    return py, acc


def resolve_data_dirs(
    data: Path,
    train_dirs: list[str] | None = None,
    val_dirs: list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve train/val shard directories (v7 4+2 layout, train/val layout, or explicit)."""
    if train_dirs is not None:
        trains = [str(Path(d) if Path(d).is_absolute() else data / d) for d in train_dirs]
    elif (data / "train").is_dir() and not (data / V7_TRAIN_SUBDIRS[0]).is_dir():
        trains = [str(data / "train")]
    else:
        trains = [str(data / d) for d in V7_TRAIN_SUBDIRS]

    if val_dirs is not None:
        vals = [str(Path(d) if Path(d).is_absolute() else data / d) for d in val_dirs]
    elif (data / "val").is_dir() and not (data / V7_VAL_SUBDIRS[0]).is_dir():
        vals = [str(data / "val")]
    else:
        vals = [str(data / d) for d in V7_VAL_SUBDIRS]
    return trains, vals


def build_stage_config(
    data: Path,
    out: Path,
    stage: int,
    profile_name: str,
    mode: str,
    *,
    batch_size: int = 4096,
    seed: int = 42,
    dataset_type: str = "gpu_katago_tensor",
    train_dirs: list[str] | None = None,
    val_dirs: list[str] | None = None,
    lr_scheduler: str = "cosine",
    s1_iterations: int | None = None,
    wsd_args: dict | None = None,
) -> dict:
    """Build a canonical RTX 5090 / 5090 D v2 Mix9s or Mix9sVQ YAML config."""
    if profile_name not in PROFILES:
        raise ValueError(f"Unsupported profile {profile_name!r}. Supported: {sorted(PROFILES)}")
    if dataset_type not in ("gpu_katago_tensor", "batched_katago_numpy"):
        raise ValueError(f"Unsupported dataset_type {dataset_type!r}")
    prof = PROFILES[profile_name]
    model = "mix9s" if stage == 1 else "mix9svq"
    template = ROOT / "training" / "configs" / f"{model}_f15_stage{stage}.yaml"
    cfg = yaml.safe_load(template.read_text(encoding="utf-8"))
    cfg.pop("load_from", None)  # Launcher selects the verified Stage 1 EMA.

    trains, vals = resolve_data_dirs(data, train_dirs, val_dirs)
    cfg["dataset_type"] = dataset_type
    cfg["train_datas"] = trains
    cfg["val_datas"] = vals
    cfg["val_dataset_type"] = "batched_katago_numpy"
    cfg["data_pipelines"] = {}
    cfg["dataset_args"]["apply_symmetry"] = True
    cfg["val_dataset_args"]["apply_symmetry"] = False
    cfg["num_worker"] = 0
    if dataset_type == "gpu_katago_tensor":
        cfg["dataset_args"].pop("shuffle_window_size", None)
        cfg.pop("data_pipeline", None)
        cfg["cuda_prefetch_batches"] = 0
    else:
        cfg["dataset_args"]["shuffle_window_size"] = 524288
        cfg["cuda_prefetch_batches"] = 4
        cfg["data_pipeline"] = {
            "host_memory_budget": prof.host_memory_budget,
            "data_cpu_budget": prof.data_cpu_budget,
            "adaptation": "manual",
            "advanced": {
                "decoded_cache_bytes": prof.decoded_cache_bytes,
                "decode_workers": prof.decode_workers,
                "decode_chunk_batches": prof.decode_chunk_batches,
                "ready_queue_batches": prof.ready_queue_batches,
                "pin_memory": True,
            },
        }

    # Exact v7 sample exposure scaled to batch_size (canonical BS=4096: 48k+14k full, 128+64 pilot).
    ratio = 4096.0 / float(batch_size)
    if mode == "pilot":
        steps = max(16, int(round((128, 64)[stage - 1] * ratio)))
        interval = steps
        log_interval = max(16, steps // 4)
    elif mode == "full":
        steps = int(round((48000, 14000)[stage - 1] * ratio))
        if stage == 1 and s1_iterations is not None:
            steps = int(s1_iterations)
        elif stage == 1 and lr_scheduler == "wsd":
            steps = int(round(192000 * ratio))
        interval = steps // 8 if steps % 8 == 0 else steps
        if stage == 1 and lr_scheduler == "wsd" and steps % 8000 == 0:
            interval = 8000
        log_interval = 250 if batch_size >= 4096 else 1000
    else:
        raise ValueError(f"Unknown mode: {mode!r}")

    # Sqrt LR scaling and per-4096-sample matched EMA decay.
    lr_scale = (batch_size / 4096.0) ** 0.5
    ema_exp = batch_size / 4096.0
    base_lr = (0.0028, 0.0007)[stage - 1]
    if stage == 1 and lr_scheduler == "wsd":
        base_lr = 0.0016
    cfg.update(
        rundir=str(out / model),
        batch_size=batch_size,
        iterations=steps,
        learning_rate=round(base_lr * lr_scale, 7),
        ema_decay=0.999 ** ema_exp,
        random_seed=seed,
        log_interval=log_interval,
        show_interval=log_interval,
        val_interval=interval,
        save_interval=interval,
        temp_save_interval=interval,
    )
    if stage == 1 and lr_scheduler == "wsd":
        default_wsd = {
            "warmup_iters": min(2000, max(1, steps // 10)),
            "min_stable_iters": min(64000, max(1, steps // 3)),
            "decay_iters": min(24000, max(1, steps // 4)),
            "eta_min": 1e-5,
            "auto_stop": True,
            "patience": 3,
            "min_delta": 0.0008,
            "val_ema_alpha": 0.5,
        }
        if wsd_args:
            default_wsd.update({k: v for k, v in wsd_args.items() if v is not None})
        cfg["lr_scheduler_type"] = "wsd"
        cfg["lr_scheduler_args"] = default_wsd
    if stage == 2:
        cfg["model_args"]["ema_decay"] = 0.995 ** ema_exp
    return cfg


def recipe(
    profile: str,
    mode: str,
    backend: str | None,
    vq: str | None,
    data: Path,
    output: Path,
    *,
    batch_size: int = 4096,
    dynamo_mode: str = "reduce-overhead",
    seed: int = 42,
    dataset_type: str = "gpu_katago_tensor",
    train_dirs: list[str] | None = None,
    val_dirs: list[str] | None = None,
    lr_scheduler: str = "cosine",
    s1_iterations: int | None = None,
    wsd_args: dict | None = None,
):
    if profile not in PROFILES:
        raise ValueError(f"Unsupported profile {profile!r}. Supported: {sorted(PROFILES)}")
    prof = PROFILES[profile]
    backend = backend or prof.backend
    vq = vq or prof.vq
    settings = {
        "profile": profile,
        "mode": mode,
        "batch_size": batch_size,
        "backend": backend,
        "vq": vq,
        "dynamo_mode": dynamo_mode,
        "dataset_type": dataset_type,
        "lr_scheduler": lr_scheduler,
        "seed": seed,
        "trainer": "native",
        "code_sha256": code_fingerprint(),
        "data": str(data),
    }
    if s1_iterations is not None:
        settings["s1_iterations"] = int(s1_iterations)
    if lr_scheduler == "wsd" and wsd_args:
        settings["wsd_args"] = {k: v for k, v in wsd_args.items() if v is not None}
    configs = [
        build_stage_config(
            data,
            output,
            stage,
            profile,
            mode,
            batch_size=batch_size,
            seed=seed,
            dataset_type=dataset_type,
            train_dirs=train_dirs,
            val_dirs=val_dirs,
            lr_scheduler=lr_scheduler,
            s1_iterations=s1_iterations,
            wsd_args=wsd_args,
        )
        for stage in (1, 2)
    ]
    # Keep accelerated_search=True for both flash and triton so flash automatically
    # falls back to chunked Triton VQ (never PyKeOps) if nvcc is absent.
    configs[1]["model_args"]["accelerated_search"] = vq in ("flash", "triton")
    return settings, configs


def build_launch_env(
    base_env: dict[str, str],
    trainer: Path,
    out: Path,
    weight: Path,
    settings: dict,
    *,
    resume: bool = False,
    allow_inefficient: bool = False,
) -> dict[str, str]:
    env = base_env.copy()
    for key in ("STAGE1_IMPORT", "STAGE1_SHA256"):
        env.pop(key, None)
    backend = settings["backend"]
    dynamo_mode = settings["dynamo_mode"]
    env.update(
        PYTHONPATH=os.pathsep.join(
            [str(ROOT), str(trainer)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        ),
        TRAINER_DIR=str(trainer),
        OUT_WEIGHT=str(weight),
        STAGE1_CFG=str(out / "stage1.yaml"),
        STAGE2_CFG=str(out / "stage2.yaml"),
        MOMOKU_GPU_PROFILE=settings["profile"],
        NUM_PROCESSES="1",
        STAGE1_ONLY="0",
        RESUME_STAGE2=str(int(resume)),
        STAGE1_DYNAMO_MODE=dynamo_mode,
        STAGE2_DYNAMO_MODE=dynamo_mode,
        DYNAMO_BACKEND="inductor",
        ALLOW_NONFINAL_EMA="0",
        PYTHONUNBUFFERED="1",
        MOMOKU_GRAPH_LINES=str(int(backend.startswith("graph"))),
        MOMOKU_FUSE_LINES=str(int(backend.endswith("fused"))),
        MOMOKU_FLASH_VQ=str(int(settings["vq"] == "flash")),
        MOMOKU_ALLOW_INEFFICIENT=str(int(allow_inefficient)),
    )
    return env


def launch(args) -> None:
    trainer = args.trainer.resolve(strict=True)
    verify_trainer(trainer)
    if args.action == "prepare":
        if getattr(args, "build_ext", False):
            py, _ = resolve_trainer_tools(trainer)
            subprocess.run([str(py), "setup.py", "build_ext", "--inplace"], cwd=trainer, check=True)
        print(f"Native Mix9 trainer ready in {trainer} (code_sha256={code_fingerprint()[:12]})")
        return
    py, acc = resolve_trainer_tools(trainer)
    if args.action == "verify-parity":
        prof = PROFILES[args.profile]
        vq = args.vq or prof.vq
        stamp = args.stamp.resolve() if args.stamp else (trainer / ".mix9_parity_ok.json")
        cmd = [
            str(py), str(ROOT / "tests/verify_mix9_parity.py"),
            "--trainer", str(trainer),
            "--batch-size", str(args.batch_size),
            "--steps", str(args.steps),
            "--vq", vq,
            "--graph" if prof.backend.startswith("graph") else "--no-graph",
            "--stamp", str(stamp),
        ]
        if args.data is not None:
            cmd.extend(["--data", str(args.data.resolve())])
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(
            [str(ROOT), str(trainer)] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else [])
        )
        subprocess.run(cmd, env=env, check=True)
        return
    out = args.output.resolve()
    batch_size = getattr(args, "batch_size", 4096)
    dynamo_mode = getattr(args, "dynamo_mode", "reduce-overhead")
    seed = getattr(args, "seed", 42)
    dataset_type = getattr(args, "dataset_type", "gpu_katago_tensor")
    train_dirs = getattr(args, "train_dirs", None)
    val_dirs = getattr(args, "val_dirs", None)
    lr_scheduler = getattr(args, "lr_scheduler", "cosine")
    s1_iterations = getattr(args, "s1_iterations", None)
    wsd_args = {
        "warmup_iters": getattr(args, "wsd_warmup_iters", None),
        "min_stable_iters": getattr(args, "wsd_min_stable_iters", None),
        "decay_iters": getattr(args, "wsd_decay_iters", None),
        "patience": getattr(args, "wsd_patience", None),
        "min_delta": getattr(args, "wsd_min_delta", None),
        "val_ema_alpha": getattr(args, "wsd_val_ema_alpha", None),
    }
    wsd_args = {k: v for k, v in wsd_args.items() if v is not None} or None
    allow_inefficient = bool(getattr(args, "allow_inefficient", False)) or (
        os.environ.get("MOMOKU_ALLOW_INEFFICIENT") == "1"
    )

    settings, configs = recipe(
        args.profile,
        args.mode,
        args.backend,
        args.vq,
        args.data.resolve(),
        out,
        batch_size=batch_size,
        dynamo_mode=dynamo_mode,
        seed=seed,
        dataset_type=dataset_type,
        train_dirs=train_dirs,
        val_dirs=val_dirs,
        lr_scheduler=lr_scheduler,
        s1_iterations=s1_iterations,
        wsd_args=wsd_args,
    )
    weight = out / "model.bin.lz4"
    env = build_launch_env(
        os.environ,
        trainer,
        out,
        weight,
        settings,
        resume=args.resume,
        allow_inefficient=allow_inefficient,
    )
    env["MOMOKU_TRAINER_PYTHON"] = str(py)
    env["MOMOKU_TRAINER_ACCELERATE"] = str(acc)

    require_parity = bool(getattr(args, "require_parity", False)) or (
        os.environ.get("MOMOKU_REQUIRE_PARITY") == "1"
    )
    parity_stamp = (trainer / ".mix9_parity_ok.json") if require_parity else None
    if parity_stamp is not None:
        env["MOMOKU_PARITY_STAMP"] = str(parity_stamp)

    # Static + shard preflight BEFORE touching disk or launching subprocesses.
    warnings = validate_training_plan(
        configs[0],
        configs[1],
        env,
        profile=args.profile,
        stage1_only=False,
        check_shards_exist=True,
        parity_stamp=parity_stamp,
        allow_inefficient=allow_inefficient,
    )
    for w in warnings:
        print(f"[PREFLIGHT WARNING] {w}", file=sys.stderr)

    manifest = out / "recipe.json"
    files = {out / f"stage{i}.yaml": cfg for i, cfg in enumerate(configs, 1)}
    if args.resume:
        if weight.exists() or json.loads(manifest.read_text(encoding="utf-8")) != settings:
            raise ValueError("Run complete or recipe changed. Use a new output directory.")
        for path, cfg in files.items():
            if yaml.safe_load(path.read_text(encoding="utf-8")) != cfg:
                raise ValueError(f"Resume config differs: {path}")
    else:
        out.mkdir(parents=True, exist_ok=False)
        for path, cfg in files.items():
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
        manifest.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(settings), flush=True)
    subprocess.run(["bash", str(ROOT / "training/scripts/train_mix9svq.sh")], env=env, check=True)
    sha = hashlib.sha256(weight.read_bytes()).hexdigest()
    (out / "model.sha256").write_text(f"{sha}  {weight.name}\n", encoding="utf-8")
    print(f"Exported {weight} ({sha})")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="action", required=True)
    prepare = commands.add_parser("prepare", help="Verify the native in-repo Mix9 trainer (and optionally build C++ extensions)")
    prepare.add_argument("--build-ext", action="store_true", help="Compile line_encoding_cpp in-place")
    parity = commands.add_parser(
        "verify-parity",
        help="Run end-to-end GPU numerical parity gate (S1+S2 vs eager reference) and write stamp",
    )
    train = commands.add_parser(
        "train",
        help="Validate 5090/5090Dv2 efficiency, train S1, load final S1 EMA, train S2 and export",
    )
    for cmd in (prepare, parity, train):
        cmd.add_argument("--trainer", type=Path, default=DEFAULT_TRAINER)
    parity.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parity.add_argument("--data", type=Path, help="Optional real .npz shard directory")
    parity.add_argument("--batch-size", type=int, default=4096)
    parity.add_argument("--steps", type=int, default=5)
    parity.add_argument("--vq", choices=("flash", "keops", "triton"))
    parity.add_argument("--stamp", type=Path, help="Output parity stamp path (default: TRAINER/.mix9_parity_ok.json)")
    train.add_argument("--data", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--profile", choices=sorted(PROFILES), required=True)
    train.add_argument("--mode", choices=("pilot", "full"), default="full")
    train.add_argument("--batch-size", type=int, default=4096)
    train.add_argument("--backend", choices=BACKENDS)
    train.add_argument("--vq", choices=("flash", "keops", "triton"))
    train.add_argument("--dynamo-mode", default="reduce-overhead")
    train.add_argument(
        "--dataset-type",
        choices=("gpu_katago_tensor", "batched_katago_numpy"),
        default="gpu_katago_tensor",
    )
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--lr-scheduler", choices=("cosine", "wsd"), default="cosine")
    train.add_argument("--s1-iterations", type=int, help="Override Stage 1 max iterations")
    train.add_argument("--wsd-warmup-iters", type=int, help="WSD warmup iterations")
    train.add_argument("--wsd-min-stable-iters", type=int, help="WSD minimum stable steps before auto-stop")
    train.add_argument("--wsd-decay-iters", type=int, help="WSD cosine cooldown iterations")
    train.add_argument("--wsd-patience", type=int, help="WSD non-improving validations before triggering decay")
    train.add_argument("--wsd-min-delta", type=float, help="WSD minimum EMA val_loss improvement")
    train.add_argument("--wsd-val-ema-alpha", type=float, help="WSD EMA smoothing factor for val_loss in (0, 1]")
    train.add_argument("--train-dirs", nargs="+", help="Override train shard subdirs under --data")
    train.add_argument("--val-dirs", nargs="+", help="Override val shard subdirs under --data")
    train.add_argument("--resume", action="store_true")
    train.add_argument("--require-parity", action="store_true", help="Fail unless TRAINER/.mix9_parity_ok.json matches current code")
    train.add_argument(
        "--allow-inefficient",
        action="store_true",
        help="Downgrade efficiency guardrails to warnings (for intentional profiling/ablations only)",
    )
    try:
        launch(p.parse_args())
    except (PreflightError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        p.error(getattr(exc, "stderr", None) or str(exc))


if __name__ == "__main__":
    main()
