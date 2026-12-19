"""Fail-fast hardware, config, and efficiency preflight for Mix9s/VQ on RTX 5090 / 5090 D v2.

This module is the single source of truth enforced by both:
  - ``python -m training.models.mix9 train``
  - ``training/scripts/train_mix9svq.sh`` (before Stage 1 starts)

Any misconfiguration that would cause low GPU utilization (e.g., BS < 4096 launch
bubbles, non-``reduce-overhead`` Inductor mode, unfused LineTable, auto-tuned
data pipeline, wrong GPU, or Linux page-cache MemFree exhaustion) fails fast with
an explicit diagnostic report instead of silently wasting GPU hours.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Mapping, Sequence

import yaml

ROOT = Path(__file__).resolve().parents[3]
UNIFIED_TORCH_VERSION = "2.14.0"
UNIFIED_CUDA_TAG = "cu132"
SUPPORTED_GRAPH_BATCH_SIZES = (1024, 2048, 4096, 8192)
PARITY_HASH_FILES = (
    ROOT / "training/models/mix9/line_table.py",
    ROOT / "training/models/mix9/fused_lines.py",
    ROOT / "training/models/mix9/flash_vq.py",
    ROOT / "training/trainer/dataset/gpu_katago_tensor.py",
    ROOT / "training/trainer/model/mixnet.py",
    ROOT / "training/trainer/model/mixnet_vq.py",
    ROOT / "training/trainer/model/vq.py",
    ROOT / "training/trainer/model/ops/vector_quantization.py",
    ROOT / "training/trainer/trainer/fullstep_graph.py",
    ROOT / "training/trainer/trainer/supervised.py",
)


def code_fingerprint() -> str:
    """SHA-256 over the Mix9 optimized operator + trainer patch files."""
    h = hashlib.sha256()
    for p in PARITY_HASH_FILES:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(p.read_bytes())
        h.update(b"\0")
    return h.hexdigest()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def validate_dataset_audit(train_dir: Path, *, verify_hashes: bool = True) -> list[str]:
    """Verify a training dataset directory carries a passing audit.json matching on-disk `.npz` shards."""
    errors: list[str] = []
    if not train_dir.is_dir():
        return [f"Training dataset directory does not exist: {train_dir}"]
    audit_path = train_dir / "audit.json"
    if not audit_path.is_file():
        return [
            f"Missing dataset audit stamp {audit_path}. Build via datagen/build_official_dataset.py "
            f"or pass --allow-unaudited-dataset explicitly for legacy directories."
        ]
    try:
        data = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Unreadable dataset audit {audit_path}: {exc}"]
    if data.get("pass") is not True:
        errors.append(
            f"Dataset audit {audit_path} did not pass (pass={data.get('pass')!r}, violations={data.get('violations')})."
        )
    shard_shas = data.get("shard_sha256s")
    if not isinstance(shard_shas, Mapping) or not shard_shas:
        errors.append(f"Dataset audit {audit_path} is missing non-empty 'shard_sha256s'.")
        return errors

    actual_files = sorted(p for p in train_dir.rglob("*.npz") if p.is_file())
    actual_rel = [p.relative_to(train_dir).as_posix() for p in actual_files]
    nested = [rn for rn in actual_rel if "/" in rn]
    if nested:
        errors.append(f"Unexpected nested .npz shard(s) under {train_dir}: {nested[:4]}")
    if set(actual_rel) != set(shard_shas.keys()):
        extra = sorted(set(actual_rel) - set(shard_shas.keys()))
        missing = sorted(set(shard_shas.keys()) - set(actual_rel))
        errors.append(
            f"Dataset shard set in {train_dir} differs from {audit_path}: extra={extra[:4]}, missing={missing[:4]}"
        )
    elif verify_hashes:
        for sp, rel in zip(actual_files, actual_rel):
            if _sha256_file(sp) != shard_shas[rel]:
                errors.append(f"SHA-256 mismatch on training shard {sp} vs {audit_path}")
                break
    return errors


def validate_parity_stamp(
    stamp_path: Path,
    expected_batch_size: int | None = None,
    expected_code_sha256: str | None = None,
    expected_batch_sizes: Sequence[int] | None = None,
    expected_stage_batch_sizes: Mapping[str, int] | None = None,
) -> list[str]:
    """Return fatal errors if a GPU parity stamp is missing, failed, or stale."""
    errors: list[str] = []
    if not stamp_path.is_file():
        return [
            f"Missing GPU parity gate stamp at {stamp_path}. "
            f"Run: python -m training.models.mix9 verify-parity --profile <5090|5090dv2>"
        ]
    try:
        data = json.loads(stamp_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Corrupt GPU parity stamp {stamp_path}: {exc}"]
    if data.get("pass") is not True:
        errors.append(f"GPU parity stamp {stamp_path} did not pass (pass={data.get('pass')!r}).")
    expected_sha = expected_code_sha256 or code_fingerprint()
    if data.get("code_sha256") != expected_sha:
        errors.append(
            f"Stale GPU parity stamp {stamp_path}: code_sha256={data.get('code_sha256')!r} != "
            f"current {expected_sha!r}. Re-run verify-parity after editing Mix9 trainer or LineTable kernels."
        )
    # Prefer exact per-stage matching when the stamp records `stage_batch_sizes` (prevents cross-stage BS reuse).
    recorded_stages = data.get("stage_batch_sizes")
    if isinstance(recorded_stages, Mapping) and expected_stage_batch_sizes:
        stage_mismatches: list[str] = []
        for stage_key, exp_bs in expected_stage_batch_sizes.items():
            got_bs = recorded_stages.get(stage_key)
            if type(got_bs) is not int or got_bs != int(exp_bs):
                stage_mismatches.append(f"{stage_key}: stamp={got_bs!r} != configured={int(exp_bs)}")
        if stage_mismatches:
            errors.append(
                f"GPU parity stamp stage_batch_sizes mismatch ({'; '.join(stage_mismatches)}). "
                f"Re-run verify-parity matching the configured stage batch sizes."
            )
        return errors

    req_sizes: list[int] = []
    if expected_batch_sizes is not None:
        req_sizes.extend(dict.fromkeys(int(bs) for bs in expected_batch_sizes))
    elif expected_batch_size is not None:
        req_sizes.append(int(expected_batch_size))
    elif expected_stage_batch_sizes:
        req_sizes.extend(dict.fromkeys(int(bs) for bs in expected_stage_batch_sizes.values()))
    if req_sizes:
        recorded_list = data.get("batch_sizes")
        if isinstance(recorded_list, list) and all(type(x) is int for x in recorded_list):
            covered = set(recorded_list)
        elif type(data.get("batch_size")) is int:
            covered = {int(data["batch_size"])}
        else:
            covered = set()
        missing = [bs for bs in req_sizes if bs not in covered]
        if missing:
            if len(req_sizes) == 1:
                errors.append(
                    f"GPU parity stamp batch_size={data.get('batch_size')!r} != configured {req_sizes[0]}."
                )
            else:
                errors.append(
                    f"GPU parity stamp covers batch_sizes={sorted(covered)} which is missing "
                    f"configured stage batch size(s) {missing}."
                )
    return errors


class PreflightError(ValueError):
    """Raised when a training plan violates safety or 5090/5090Dv2 efficiency rules."""


@dataclass(frozen=True)
class GpuProfile:
    """Tested single-GPU software & host-memory profile for RTX 5090 / 5090 D v2."""

    name: str
    gpu_label: str
    min_vram_gib: float
    max_vram_gib: float
    backend: str
    vq: str
    host_memory_budget: str
    decoded_cache_bytes: str
    data_cpu_budget: int
    decode_workers: int
    decode_chunk_batches: int = 4
    ready_queue_batches: int = 32


# Only RTX 5090 (32 GiB) and RTX 5090 D v2 (24 GiB) single-GPU training are maintained.
# Both profiles run the unified vLLM-aligned stack (Python 3.12 + torch==2.14.0+cu132 + triton 3.8.0):
# Inductor-graphed dual-tower LineTable (graph-fused) + GPU line_encoding + SM80+ PTX Flash-VQ
# (with automatic chunked Triton VQ fallback when nvcc is absent; zero PyKeOps required).
PROFILES: dict[str, GpuProfile] = {
    "5090": GpuProfile(
        name="5090",
        gpu_label="NVIDIA GeForce RTX 5090 (32 GiB)",
        min_vram_gib=28.0,
        max_vram_gib=36.0,
        backend="graph-fused",
        vq="flash",
        host_memory_budget="48GiB",
        decoded_cache_bytes="36GiB",
        data_cpu_budget=16,
        decode_workers=8,
    ),
    "5090dv2": GpuProfile(
        name="5090dv2",
        gpu_label="NVIDIA GeForce RTX 5090 D v2 (24 GiB)",
        min_vram_gib=20.0,
        max_vram_gib=28.0,
        backend="graph-fused",
        vq="flash",
        host_memory_budget="20GiB",
        decoded_cache_bytes="9GiB",
        data_cpu_budget=10,
        decode_workers=6,
    ),
}

BACKENDS = ("table", "fused", "graph", "graph-fused")
MIN_BATCH_SIZE = 4096
MIN_DECODED_CACHE_GIB = 8.0
MIN_MEMFREE_HEADROOM_GIB = 2.0
FORBIDDEN_HOLDOUT_TOKENS = ("stc_tune_256", "ltc_validate_256")
_SUPPORTED_GPU_RE = re.compile(r"rtx\s*5090", re.IGNORECASE)
_SIZE_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*([kmgti]?i?b)?\s*$", re.IGNORECASE)


def parse_size_gib(value) -> float:
    """Parse a byte-size string like '36GiB', '9GB', or integer bytes into GiB."""
    if isinstance(value, bool):
        raise ValueError(f"Invalid byte size: {value!r}")
    if isinstance(value, (int, float)):
        return float(value) / (1024 ** 3)
    if not isinstance(value, str):
        raise ValueError(f"Invalid byte size: {value!r}")
    m = _SIZE_RE.match(value)
    if not m:
        raise ValueError(f"Cannot parse byte size: {value!r}")
    num = float(m.group(1))
    unit = (m.group(2) or "b").lower()
    factors = {
        "b": 1.0 / (1024 ** 3),
        "kb": 1e3 / (1024 ** 3),
        "kib": 1024.0 / (1024 ** 3),
        "mb": 1e6 / (1024 ** 3),
        "mib": (1024.0 ** 2) / (1024 ** 3),
        "gb": 1e9 / (1024 ** 3),
        "gib": 1.0,
        "tb": 1e12 / (1024 ** 3),
        "tib": 1024.0,
    }
    if unit not in factors:
        raise ValueError(f"Unsupported size unit in {value!r}")
    return num * factors[unit]


def read_linux_meminfo_gib(meminfo_path: Path = Path("/proc/meminfo")) -> dict[str, float] | None:
    """Return MemFree/MemAvailable/MemTotal in GiB on Linux, or None if unavailable."""
    if not meminfo_path.is_file():
        return None
    out: dict[str, float] = {}
    for line in meminfo_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].rstrip(":") in ("MemTotal", "MemFree", "MemAvailable"):
            key = parts[0].rstrip(":")
            out[key] = int(parts[1]) / (1024.0 * 1024.0)  # kB -> GiB
    return out or None


def _parse_torch_major_minor(version_str: str) -> tuple[int, int] | None:
    m = re.match(r"^\s*(\d+)\.(\d+)", str(version_str))
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def _paths_overlap_tree(p1: Path, p2: Path) -> bool:
    """Return True if p1 and p2 are identical or one is an ancestor of the other (since loader uses os.walk)."""
    r1 = os.path.normcase(os.path.realpath(str(p1)))
    r2 = os.path.normcase(os.path.realpath(str(p2)))
    if r1 == r2:
        return True
    try:
        common = os.path.commonpath([r1, r2])
    except ValueError:
        return False
    return common == r1 or common == r2


def _check_paths_safety(cfg: Mapping, stage_label: str, safety_errors: list[str],
                        check_shards_exist: bool) -> None:
    train_datas = list(cfg.get("train_datas") or [])
    val_datas = list(cfg.get("val_datas") or [])
    if not train_datas:
        safety_errors.append(f"[{stage_label}] train_datas must be non-empty.")

    overlaps: list[str] = []
    for td in train_datas:
        for vd in val_datas:
            if _paths_overlap_tree(Path(str(td)), Path(str(vd))):
                overlaps.append(f"{td} <-> {vd}")
    if overlaps:
        safety_errors.append(
            f"[{stage_label}] train_datas and val_datas overlap (identical or nested directory tree): {overlaps}"
        )

    for path_str in train_datas + val_datas:
        lower = str(path_str).lower()
        for token in FORBIDDEN_HOLDOUT_TOKENS:
            if token in lower:
                safety_errors.append(
                    f"[{stage_label}] Forbidden held-out evaluation path referenced: {path_str}"
                )
        if check_shards_exist:
            folder = Path(path_str)
            if not folder.is_dir() or not any(folder.glob("*.npz")):
                safety_errors.append(f"[{stage_label}] No .npz shards found under {path_str}")


def _validate_stage_config(
    cfg: Mapping,
    stage: int,
    safety_errors: list[str],
    efficiency_errors: list[str],
    check_shards_exist: bool,
    *,
    fullstep_enabled: bool = True,
) -> float:
    """Validate one stage YAML config and return parsed decoded_cache_bytes in GiB (or 0)."""
    label = f"stage{stage}"
    expected_model = "mix9s" if stage == 1 else "mix9svq"
    if cfg.get("model_type") != expected_model:
        safety_errors.append(
            f"[{label}] Expected model_type={expected_model!r}, got {cfg.get('model_type')!r}."
        )

    _check_paths_safety(cfg, label, safety_errors, check_shards_exist)

    dataset_type_early = cfg.get("dataset_type")
    batch_size = cfg.get("batch_size")
    bs2048_fullstep_ok = (
        batch_size == 2048
        and dataset_type_early == "gpu_katago_tensor"
        and fullstep_enabled
    )
    if not isinstance(batch_size, int) or batch_size <= 0:
        safety_errors.append(f"[{label}] Invalid batch_size={batch_size!r}.")
    elif batch_size < MIN_BATCH_SIZE and not bs2048_fullstep_ok:
        efficiency_errors.append(
            f"[{label}] batch_size={batch_size} < {MIN_BATCH_SIZE}. On RTX 5090 / 5090 D v2, "
            f"BS<4096 causes severe CUDA kernel launch bubbles without Full-Step CUDA Graph "
            f"(gpu_katago_tensor + MOMOKU_FULLSTEP_GRAPH=1 enables BS=2048; otherwise use BS>=4096)."
        )

    iterations = cfg.get("iterations")
    save_interval = cfg.get("save_interval")
    if not isinstance(iterations, int) or iterations <= 0:
        safety_errors.append(f"[{label}] Invalid iterations={iterations!r}.")
    elif not isinstance(save_interval, int) or save_interval <= 0 or iterations % save_interval != 0:
        safety_errors.append(
            f"[{label}] iterations ({iterations}) must be a positive multiple of "
            f"save_interval ({save_interval}) so the final EMA checkpoint is saved."
        )

    ema_decay = cfg.get("ema_decay")
    if not isinstance(ema_decay, (int, float)) or not (0.0 < float(ema_decay) < 1.0):
        safety_errors.append(f"[{label}] ema_decay must be in (0, 1), got {ema_decay!r}.")

    sched_type = cfg.get("lr_scheduler_type", "constant")
    if sched_type == "wsd":
        s_args = cfg.get("lr_scheduler_args") or {}
        if not isinstance(s_args, Mapping):
            safety_errors.append(f"[{label}] lr_scheduler_args must be a mapping for wsd.")
        else:
            warmup_iters = s_args.get("warmup_iters", 2000)
            min_stable_iters = s_args.get("min_stable_iters", 48000)
            decay_iters = s_args.get("decay_iters", 24000)
            patience = s_args.get("patience", 3)
            min_delta = s_args.get("min_delta", 0.0008)
            val_ema_alpha = s_args.get("val_ema_alpha", 0.5)
            auto_stop = bool(s_args.get("auto_stop", True))
            if type(warmup_iters) is not int or warmup_iters < 0:
                safety_errors.append(f"[{label}] wsd warmup_iters must be an int >= 0, got {warmup_iters!r}.")
            if type(decay_iters) is not int or decay_iters <= 0 or (
                type(iterations) is int and decay_iters >= iterations
            ):
                safety_errors.append(
                    f"[{label}] wsd decay_iters ({decay_iters!r}) must be in [1, iterations - 1] "
                    f"(iterations={iterations!r})."
                )
            if type(min_stable_iters) is not int or (
                type(warmup_iters) is int and min_stable_iters < warmup_iters
            ):
                safety_errors.append(
                    f"[{label}] wsd min_stable_iters ({min_stable_iters!r}) must be >= warmup_iters ({warmup_iters!r})."
                )
            if type(patience) is not int or patience < 1:
                safety_errors.append(f"[{label}] wsd patience must be an int >= 1, got {patience!r}.")
            if not isinstance(min_delta, (int, float)) or isinstance(min_delta, bool) or float(min_delta) < 0.0:
                safety_errors.append(f"[{label}] wsd min_delta must be >= 0, got {min_delta!r}.")
            if (
                not isinstance(val_ema_alpha, (int, float))
                or isinstance(val_ema_alpha, bool)
                or not (0.0 < float(val_ema_alpha) <= 1.0)
            ):
                safety_errors.append(f"[{label}] wsd val_ema_alpha must be in (0, 1], got {val_ema_alpha!r}.")
            if auto_stop:
                val_interval = cfg.get("val_interval")
                if not cfg.get("val_datas"):
                    safety_errors.append(
                        f"[{label}] wsd auto_stop=true requires non-empty val_datas."
                    )
                if type(val_interval) is not int or val_interval <= 0:
                    safety_errors.append(
                        f"[{label}] wsd auto_stop=true requires val_interval > 0, got {val_interval!r}."
                    )

    # Dataset & pipeline checks (PITFALLS.md 2.2)
    dataset_type = cfg.get("dataset_type")
    num_worker = cfg.get("num_worker", 0)
    if dataset_type in ("batched_katago_numpy", "gpu_katago_tensor") and num_worker != 0:
        safety_errors.append(
            f"[{label}] num_worker={num_worker} is forbidden with {dataset_type} "
            f"(causes worker thrashing/corruption; must be 0)."
        )

    ds_args = cfg.get("dataset_args") or {}
    if ds_args.get("apply_symmetry") is not True:
        efficiency_errors.append(
            f"[{label}] dataset_args.apply_symmetry must be true (D4 8-symmetry augmentation)."
        )
    if cfg.get("val_datas"):
        val_args = cfg.get("val_dataset_args") or {}
        if val_args.get("apply_symmetry") is not False:
            safety_errors.append(
                f"[{label}] val_dataset_args.apply_symmetry must be false for deterministic validation."
            )

    cpu_pipelines = cfg.get("data_pipelines")
    if isinstance(cpu_pipelines, Mapping) and "line_encoding" in cpu_pipelines:
        efficiency_errors.append(
            f"[{label}] data_pipelines.line_encoding is enabled on CPU. Move 11-cell line encoding "
            f"to GPU (set data_pipelines: {{}}) to eliminate ~19 ms/batch CPU + GIL contention and "
            f"3.6x H2D traffic (5.66 MB vs 20.41 MB/batch)."
        )

    cache_gib = 0.0
    if dataset_type != "gpu_katago_tensor":
        prefetch = cfg.get("cuda_prefetch_batches", 0)
        if not isinstance(prefetch, int) or prefetch < 1:
            efficiency_errors.append(
                f"[{label}] cuda_prefetch_batches={prefetch!r} must be >= 1 to hide H2D transfer."
            )

        dp = cfg.get("data_pipeline")
        if not isinstance(dp, Mapping) or dp.get("adaptation") != "manual":
            efficiency_errors.append(
                f"[{label}] data_pipeline.adaptation must be 'manual' with explicit cache/workers "
                f"(empty or auto-adapted pipeline starves RTX 5090 / 5090 D v2)."
            )
        else:
            adv = dp.get("advanced") if isinstance(dp.get("advanced"), Mapping) else {}
            raw_cache = adv.get("decoded_cache_bytes")
            if raw_cache is None:
                efficiency_errors.append(
                    f"[{label}] data_pipeline.advanced.decoded_cache_bytes must be set (>= {MIN_DECODED_CACHE_GIB:.0f}GiB)."
                )
            else:
                try:
                    cache_gib = parse_size_gib(raw_cache)
                except ValueError as exc:
                    safety_errors.append(f"[{label}] {exc}")
                else:
                    if cache_gib < MIN_DECODED_CACHE_GIB:
                        efficiency_errors.append(
                            f"[{label}] decoded_cache_bytes={raw_cache} ({cache_gib:.1f} GiB) < "
                            f"{MIN_DECODED_CACHE_GIB:.0f} GiB minimum."
                        )
            decode_workers = adv.get("decode_workers", 0)
            if not isinstance(decode_workers, int) or decode_workers < 4:
                efficiency_errors.append(
                    f"[{label}] data_pipeline.advanced.decode_workers={decode_workers!r} must be >= 4."
                )
            if adv.get("pin_memory") is not True:
                efficiency_errors.append(
                    f"[{label}] data_pipeline.advanced.pin_memory must be true."
                )

    if stage == 2:
        margs = cfg.get("model_args") or {}
        if margs.get("codebook_size") != 65536:
            safety_errors.append(
                f"[{label}] Mix9sVQ codebook_size must be 65536, got {margs.get('codebook_size')!r}."
            )
        for flag in ("kmeans_init", "ema_update"):
            if margs.get(flag) is not True:
                safety_errors.append(f"[{label}] Mix9sVQ model_args.{flag} must be true.")
        if not isinstance(margs.get("rotation_trick"), bool):
            safety_errors.append(
                f"[{label}] Mix9sVQ model_args.rotation_trick must be a bool, got {margs.get('rotation_trick')!r}."
            )

    return cache_gib


def validate_training_plan(
    stage1_cfg: Mapping,
    stage2_cfg: Mapping | None,
    env: Mapping[str, str],
    *,
    profile: str | None = None,
    stage1_only: bool = False,
    check_shards_exist: bool = False,
    gpu_info: Mapping | None = None,
    meminfo_gib: Mapping[str, float] | None = None,
    parity_stamp: Path | None = None,
    require_dataset_audit: bool = False,
    verify_dataset_hashes: bool = True,
    allow_inefficient: bool = False,
) -> list[str]:
    """Validate configs, launch env, GPU hardware, and Linux MemFree.

    Raises ``PreflightError`` on any safety violation, and on any efficiency
    violation unless ``allow_inefficient=True`` (in which case efficiency
    warnings are returned as a list of strings).
    """
    safety_errors: list[str] = []
    efficiency_errors: list[str] = []

    if profile is not None and profile not in PROFILES:
        safety_errors.append(
            f"Unsupported profile {profile!r}. Only RTX 5090 / 5090 D v2 profiles are maintained: "
            f"{sorted(PROFILES)}."
        )

    num_procs = str(env.get("NUM_PROCESSES", "1"))
    if num_procs != "1":
        efficiency_errors.append(
            f"NUM_PROCESSES={num_procs!r} is unsupported. Only single-GPU RTX 5090 / 5090 D v2 "
            f"(NUM_PROCESSES=1) is maintained."
        )

    dynamo_backend = str(env.get("DYNAMO_BACKEND", "inductor"))
    if dynamo_backend != "inductor":
        efficiency_errors.append(
            f"DYNAMO_BACKEND={dynamo_backend!r} must be 'inductor' (eager/no loses >2x throughput)."
        )

    s1_mode = str(env.get("STAGE1_DYNAMO_MODE", ""))
    if s1_mode != "reduce-overhead":
        efficiency_errors.append(
            f"STAGE1_DYNAMO_MODE={s1_mode!r} must be 'reduce-overhead' "
            f"(default leaves heads un-graphed with ~384 cuLaunchKernel/step; max-autotune stalls startup)."
        )

    if not stage1_only:
        s2_mode = str(env.get("STAGE2_DYNAMO_MODE", ""))
        if s2_mode != "reduce-overhead":
            efficiency_errors.append(
                f"STAGE2_DYNAMO_MODE={s2_mode!r} must be 'reduce-overhead'."
            )
        flash_vq = str(env.get("MOMOKU_FLASH_VQ", "0"))
        s2_accel = bool(((stage2_cfg or {}).get("model_args") or {}).get("accelerated_search", False))
        if flash_vq != "1" and not s2_accel:
            efficiency_errors.append(
                f"MOMOKU_FLASH_VQ={flash_vq!r} with accelerated_search=false falls back to pyKeOps. "
                f"Use --vq flash (default) or --vq triton."
            )

    fuse_lines = str(env.get("MOMOKU_FUSE_LINES", "0"))
    if fuse_lines != "1":
        efficiency_errors.append(
            f"MOMOKU_FUSE_LINES={fuse_lines!r} must be '1' (Triton fused gather/scatter gives +9% free throughput)."
        )

    fullstep_env = str(env.get("MOMOKU_FULLSTEP_GRAPH", "1")).strip().lower()
    fullstep_enabled = fullstep_env not in ("0", "false", "no", "off")
    cache_gib = _validate_stage_config(
        stage1_cfg,
        1,
        safety_errors,
        efficiency_errors,
        check_shards_exist,
        fullstep_enabled=fullstep_enabled,
    )
    s1_bs = stage1_cfg.get("batch_size")
    s2_bs = None

    if not stage1_only:
        if stage2_cfg is None:
            safety_errors.append("Stage 2 config is required unless STAGE1_ONLY=1.")
        else:
            c2 = _validate_stage_config(
                stage2_cfg,
                2,
                safety_errors,
                efficiency_errors,
                check_shards_exist,
                fullstep_enabled=fullstep_enabled,
            )
            cache_gib = max(cache_gib, c2)
            s2_bs = stage2_cfg.get("batch_size")

    graph_lines = str(env.get("MOMOKU_GRAPH_LINES", "0"))
    torch_ver = _parse_torch_major_minor(str(gpu_info.get("torch_version", ""))) if gpu_info else None
    # With MOMOKU_FUSE_LINES=1, LineTable.dual_unique_features compiles both towers via
    # TorchInductor CUDAGraphTrees (safe on PyTorch >= 2.10). Only unfused legacy
    # make_graphed_callables (MOMOKU_FUSE_LINES=0 + MOMOKU_GRAPH_LINES=1) conflicts with
    # CUDAGraphTrees on PyTorch >= 2.10.
    is_legacy_nested_unsafe = ((torch_ver is None) or (torch_ver >= (2, 10))) and (fuse_lines != "1")
    active_bs_list = [bs for bs in (s1_bs, s2_bs) if isinstance(bs, int)]
    if active_bs_list:
        if is_legacy_nested_unsafe and graph_lines == "1" and s1_mode == "reduce-overhead":
            safety_errors.append(
                f"MOMOKU_GRAPH_LINES=1 with MOMOKU_FUSE_LINES=0 combined with reduce-overhead causes "
                f"CUDA_ERROR_ILLEGAL_ADDRESS on PyTorch >= 2.10 (legacy make_graphed_callables + CUDAGraphTrees). "
                f"Enable MOMOKU_FUSE_LINES=1 (graph-fused) or set MOMOKU_GRAPH_LINES=0."
            )
        else:
            for bs in dict.fromkeys(active_bs_list):
                if bs in SUPPORTED_GRAPH_BATCH_SIZES and graph_lines != "1":
                    efficiency_errors.append(
                        f"MOMOKU_GRAPH_LINES={graph_lines!r} must be '1' at batch_size={bs} "
                        f"(Inductor dual-tower CUDAGraphTrees / Full-Step CUDA Graph cuts ~500 eager kernels/step to 1)."
                    )
                elif bs not in SUPPORTED_GRAPH_BATCH_SIZES and graph_lines == "1":
                    efficiency_errors.append(
                        f"MOMOKU_GRAPH_LINES=1 has no bucket ladder for batch_size={bs} "
                        f"(supported: {list(SUPPORTED_GRAPH_BATCH_SIZES)})."
                    )

    if parity_stamp is not None:
        stage_bs_map: dict[str, int] = {}
        if isinstance(s1_bs, int):
            stage_bs_map["stage1"] = s1_bs
        if not stage1_only and isinstance(s2_bs, int):
            stage_bs_map["stage2"] = s2_bs
        safety_errors.extend(
            validate_parity_stamp(
                parity_stamp,
                expected_batch_sizes=active_bs_list if active_bs_list else None,
                expected_stage_batch_sizes=stage_bs_map if stage_bs_map else None,
            )
        )

    if require_dataset_audit:
        checked_dirs: set[str] = set()
        for td in list(stage1_cfg.get("train_datas") or []) + (
            list((stage2_cfg or {}).get("train_datas") or []) if not stage1_only else []
        ):
            norm = os.path.normcase(os.path.normpath(str(td)))
            if norm in checked_dirs:
                continue
            checked_dirs.add(norm)
            safety_errors.extend(validate_dataset_audit(Path(td), verify_hashes=verify_dataset_hashes))

    # Hardware validation (when live CUDA info is supplied)
    if gpu_info is not None:
        if not gpu_info.get("cuda_available"):
            safety_errors.append("CUDA is not available. Mix9 training requires an RTX 5090 or RTX 5090 D v2 GPU.")
        else:
            gpu_name = str(gpu_info.get("name", ""))
            vram_gib = float(gpu_info.get("vram_gib", 0.0))
            cc = tuple(gpu_info.get("compute_capability", (0, 0)))
            if not _SUPPORTED_GPU_RE.search(gpu_name):
                efficiency_errors.append(
                    f"Unsupported GPU {gpu_name!r} ({vram_gib:.1f} GiB). "
                    f"This training facility only maintains RTX 5090 and RTX 5090 D v2."
                )
            elif cc and cc[0] != 12:
                efficiency_errors.append(
                    f"Unexpected compute capability SM {cc[0]}.{cc[1]} on {gpu_name!r} (expected SM 12.x)."
                )

            if profile in PROFILES:
                prof = PROFILES[profile]
                if not (prof.min_vram_gib <= vram_gib <= prof.max_vram_gib):
                    safety_errors.append(
                        f"Profile {profile!r} expects {prof.gpu_label} "
                        f"({prof.min_vram_gib:.0f}-{prof.max_vram_gib:.0f} GiB VRAM), "
                        f"but detected {gpu_name!r} ({vram_gib:.1f} GiB). "
                        f"Use the matching --profile to prevent host RAM / VRAM OOM."
                    )

            # Check known SM120 + torch<2.8 Triton VQ compilation failure
            if not stage1_only and stage2_cfg is not None:
                accel_vq = bool((stage2_cfg.get("model_args") or {}).get("accelerated_search", False))
                ver = _parse_torch_major_minor(str(gpu_info.get("torch_version", "")))
                if accel_vq and ver is not None and ver < (2, 8) and cc and cc[0] >= 12:
                    safety_errors.append(
                        f"Stage 2 accelerated_search=true (Triton VQ) fails on SM {cc[0]}.{cc[1]} "
                        f"with PyTorch {gpu_info.get('torch_version')}. Use --vq keops or PyTorch >= 2.8."
                    )

    # Linux MemFree check (pytorch-nnue-trainer checks MemFree, NOT MemAvailable!)
    if meminfo_gib is not None and cache_gib > 0.0:
        mem_free = meminfo_gib.get("MemFree")
        mem_avail = meminfo_gib.get("MemAvailable")
        required_free = cache_gib + MIN_MEMFREE_HEADROOM_GIB
        if mem_free is not None and mem_free < required_free:
            avail_note = f", MemAvailable={mem_avail:.1f} GiB" if mem_avail is not None else ""
            safety_errors.append(
                f"Insufficient Linux MemFree ({mem_free:.1f} GiB < {required_free:.1f} GiB needed "
                f"for decoded_cache_bytes={cache_gib:.1f} GiB + {MIN_MEMFREE_HEADROOM_GIB:.0f} GiB headroom"
                f"{avail_note}). pytorch-nnue-trainer inspects MemFree and will crash with "
                f"PipelineCapacityError. Drop page cache first: sync && echo 3 > /proc/sys/vm/drop_caches"
            )

    if safety_errors or (efficiency_errors and not allow_inefficient):
        lines = ["MIX9 PREFLIGHT FAILED — refusing to launch misconfigured or inefficient training:"]
        for err in safety_errors:
            lines.append(f"  [FATAL] {err}")
        for err in efficiency_errors:
            lines.append(f"  [INEFFICIENT] {err}")
        if efficiency_errors and not safety_errors:
            lines.append(
                "  Set MOMOKU_ALLOW_INEFFICIENT=1 (or --allow-inefficient) ONLY for intentional profiling/ablations."
            )
        raise PreflightError("\n".join(lines))

    return efficiency_errors


def probe_cuda_hardware() -> dict:
    """Inspect active CUDA device 0 via PyTorch."""
    import torch

    if not torch.cuda.is_available():
        return {"cuda_available": False, "torch_version": torch.__version__}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda_available": True,
        "name": props.name,
        "vram_gib": props.total_memory / (1024.0 ** 3),
        "compute_capability": (props.major, props.minor),
        "torch_version": torch.__version__,
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Validate Mix9s/VQ 5090/5090Dv2 config & runtime efficiency.")
    p.add_argument("--stage1", type=Path, required=True)
    p.add_argument("--stage2", type=Path)
    p.add_argument("--profile", choices=sorted(PROFILES))
    p.add_argument("--stage1-only", action="store_true")
    p.add_argument("--check-shards", action="store_true")
    p.add_argument("--skip-hardware", action="store_true")
    p.add_argument("--parity-stamp", type=Path, help="Require a matching passed GPU parity gate stamp JSON")
    p.add_argument("--require-dataset-audit", action="store_true", help="Require passing audit.json & SHA-256 match in train_datas")
    p.add_argument("--allow-inefficient", action="store_true")
    args = p.parse_args(argv)

    env = os.environ
    stage1_only = args.stage1_only or env.get("STAGE1_ONLY") == "1"
    allow_inefficient = args.allow_inefficient or env.get("MOMOKU_ALLOW_INEFFICIENT") == "1"
    require_dataset_audit = args.require_dataset_audit or env.get("MOMOKU_REQUIRE_DATASET_AUDIT") == "1"
    profile = args.profile or env.get("MOMOKU_GPU_PROFILE") or None
    skip_hw = args.skip_hardware or env.get("MOMOKU_SKIP_HARDWARE_CHECK") == "1"
    parity_stamp = args.parity_stamp or (Path(env["MOMOKU_PARITY_STAMP"]) if env.get("MOMOKU_PARITY_STAMP") else None)

    s1 = yaml.safe_load(args.stage1.read_text(encoding="utf-8"))
    s2 = yaml.safe_load(args.stage2.read_text(encoding="utf-8")) if (args.stage2 and not stage1_only) else None
    gpu_info = None if skip_hw else probe_cuda_hardware()
    meminfo = None if skip_hw else read_linux_meminfo_gib()

    try:
        warnings = validate_training_plan(
            s1,
            s2,
            env,
            profile=profile,
            stage1_only=stage1_only,
            check_shards_exist=args.check_shards,
            gpu_info=gpu_info,
            meminfo_gib=meminfo,
            parity_stamp=parity_stamp,
            require_dataset_audit=require_dataset_audit,
            allow_inefficient=allow_inefficient,
        )
    except PreflightError as exc:
        print(str(exc), file=sys.stderr)
        return 2

    for w in warnings:
        print(f"[PREFLIGHT WARNING] {w}", file=sys.stderr)
    hw_desc = (
        f"{gpu_info['name']} ({gpu_info['vram_gib']:.1f} GiB, torch {gpu_info['torch_version']})"
        if gpu_info and gpu_info.get("cuda_available")
        else "hardware check skipped"
    )
    print(
        f"[PREFLIGHT OK] profile={profile or 'auto'} BS={s1['batch_size']} "
        f"dynamo={env.get('DYNAMO_BACKEND','inductor')}/{env.get('STAGE1_DYNAMO_MODE')} "
        f"fused={env.get('MOMOKU_FUSE_LINES')} graph={env.get('MOMOKU_GRAPH_LINES','0')} "
        f"flash_vq={env.get('MOMOKU_FLASH_VQ','0')} | {hw_desc}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
