#!/usr/bin/env python3
"""Canonical versioned 5-stage experiment runner for mglyn/momoku-infra.

Enforces strict reproducibility and zero ad-hoc scripts/configs:
  0. Clean Git Gate: refuses to run if the repository has uncommitted changes (unless --allow-dirty).
  1. validate: runs `datagen/validate_pool.py` on input pools / built dataset (with optional Momoku cross-check).
  2. build: resolves placeholders in the versioned `dataset.yaml` and runs `datagen/build_dataset.py build`
            (or strictly verifies an existing audited dataset when `dataset_mode: reuse_only` or `--reuse-dataset`).
  3. train: runs Mix9 preflight + audited-dataset verification + clean-rundir guard, then
            Stage 1 (`mix9s`) -> Stage 2 (`mix9svq`) -> `export.py` (`--export_type bin-lz4`)
            and writes `model_lineage.json` via `datagen/lineage.py`.
  4. checkup: runs Track 1 `eval/model_checkup.py compare` against OFFICIAL + Oracle 1600v + raw logit probe.
  5. archive: writes a self-contained `experiment_record.json` and `SUMMARY.md` ready for git archival.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import datetime
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datagen.build_dataset import load_build_config, validate_build_config  # noqa: E402
from datagen.dataset_profile import load_yaml_strict  # noqa: E402
from datagen.lineage import build_model_lineage  # noqa: E402
from training.models.mix9.preflight import (  # noqa: E402
    validate_dataset_audit,
    validate_training_plan,
)

ALL_STAGES: tuple[str, ...] = ("validate", "build", "train", "checkup", "archive")
VALID_DATASET_MODES: tuple[str, ...] = ("build", "reuse_only", "value_relabel")
_PLACEHOLDER_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")
_ANY_PLACEHOLDER_RE = re.compile(r"\$\{[^}]*\}")
_CKPT_EXTS: tuple[str, ...] = (".pt", ".pth", ".sft", ".safetensors")

_RECIPE_RUNTIME_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "output_dir",
        "temp_root",
        "teacher_cache_dir",
        "workers",
        "npz_compress_level",
        "shard_prefix",
        "shard_size",
        "num_buckets",
        "overwrite",
        "keep_temp",
        "auto_profile",
        "registry_path",
    }
)
_RECIPE_STRUCTURED_KEYS: frozenset[str] = frozenset(
    {
        "teacher_sources",
        "raw_mcts_sources",
        "raw_ab_sources",
        "exclude_json_books",
        "exclude_jsonl_bench",
        "contract_path",
    }
)

_RESUME_IDENTITY_KEYS: tuple[str, ...] = (
    "model_type",
    "model_args",
    "train_datas",
    "loss_type",
    "loss_args",
    "batch_size",
    "iterations",
    "ema_decay",
    "random_seed",
)


def _sha256_file(path: Path) -> str:
    with path.open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except BaseException:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(payload, indent=2, allow_nan=False) + "\n")


def _resolve_placeholders(obj: Any, mapping: dict[str, str]) -> Any:
    """Recursively expand `${VAR}` placeholders in YAML structures; fail closed on unknown or malformed variables."""
    if isinstance(obj, str):
        def _sub(m: re.Match[str]) -> str:
            key = m.group(1)
            if key not in mapping:
                raise ValueError(f"Unknown template variable ${{{key}}} (available: {sorted(mapping)})")
            return mapping[key]
        resolved = _PLACEHOLDER_RE.sub(_sub, obj)
        leftover = _ANY_PLACEHOLDER_RE.findall(resolved)
        if leftover:
            raise ValueError(
                f"Unresolved or malformed template placeholder(s) {leftover} in {resolved!r} "
                f"(placeholders must be uppercase ${{VAR}} from {sorted(mapping)})"
            )
        return resolved
    if isinstance(obj, list):
        return [_resolve_placeholders(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _resolve_placeholders(v, mapping) for k, v in obj.items()}
    return obj


def check_git_clean(repo_root: Path, *, allow_dirty: bool = False) -> dict[str, Any]:
    """Verify repository git state; fail closed if dirty unless allow_dirty=True."""
    sha = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"], text=True
    ).strip()
    branch = subprocess.check_output(
        ["git", "-C", str(repo_root), "rev-parse", "--abbrev-ref", "HEAD"], text=True
    ).strip()
    status_lines = [
        ln for ln in subprocess.check_output(
            ["git", "-C", str(repo_root), "status", "--porcelain"], text=True
        ).splitlines()
        if ln.strip()
    ]
    dirty = len(status_lines) > 0
    if dirty and not allow_dirty:
        raise RuntimeError(
            f"Refusing to run experiment on dirty git worktree ({len(status_lines)} modified/untracked files). "
            "Commit, audit, and merge all changes into the repo first, or pass --allow-dirty for dry debugging."
        )
    return {"git_sha": sha, "git_branch": branch, "git_dirty": dirty, "dirty_count": len(status_lines)}


def load_experiment_spec(spec_path: Path) -> dict[str, Any]:
    spec_path = Path(spec_path).resolve()
    if not spec_path.is_file():
        raise FileNotFoundError(f"Experiment spec not found: {spec_path}")
    raw = load_yaml_strict(spec_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Experiment spec must be a YAML mapping: {spec_path}")
    for req in ("experiment_id", "hypothesis", "dataset_config", "stage1_config", "stage2_config"):
        if not raw.get(req):
            raise ValueError(f"Experiment spec {spec_path} missing required field {req!r}")
    ds_mode = raw.get("dataset_mode", "build")
    if ds_mode not in VALID_DATASET_MODES:
        raise ValueError(
            f"Experiment spec {spec_path} has invalid dataset_mode={ds_mode!r}; "
            f"expected one of {VALID_DATASET_MODES}"
        )
    if ds_mode == "value_relabel":
        vr = raw.get("value_relabel")
        if not isinstance(vr, dict):
            raise ValueError(f"Experiment spec {spec_path} with dataset_mode='value_relabel' requires value_relabel mapping")
        if vr.get("diagnostic_only") is not True:
            raise ValueError(f"Experiment spec {spec_path} value_relabel requires diagnostic_only: true")
        for req_vr in ("source_dataset", "weight", "shard_prefix", "beta"):
            if req_vr not in vr or vr[req_vr] in (None, ""):
                raise ValueError(f"Experiment spec {spec_path} value_relabel missing required field {req_vr!r}")
        beta_raw = vr["beta"]
        if isinstance(beta_raw, bool) or not isinstance(beta_raw, (int, float)) or not math.isfinite(float(beta_raw)) or not (0.0 <= float(beta_raw) <= 1.0):
            raise ValueError(f"Experiment spec {spec_path} value_relabel.beta must be in [0, 1], got {beta_raw!r}")
        pbeta_raw = vr.get("policy_beta", 0.0)
        if isinstance(pbeta_raw, bool) or not isinstance(pbeta_raw, (int, float)) or not math.isfinite(float(pbeta_raw)) or not (0.0 <= float(pbeta_raw) <= 1.0):
            raise ValueError(f"Experiment spec {spec_path} value_relabel.policy_beta must be in [0, 1], got {pbeta_raw!r}")
        if float(beta_raw) <= 0.0 and float(pbeta_raw) <= 0.0:
            raise ValueError(f"Experiment spec {spec_path} value_relabel requires beta > 0 or policy_beta > 0")
        save_lse_raw = vr.get("save_policy_lse", False)
        if not isinstance(save_lse_raw, bool):
            raise ValueError(f"Experiment spec {spec_path} value_relabel.save_policy_lse must be bool, got {save_lse_raw!r}")
        if save_lse_raw and float(pbeta_raw) <= 0.0:
            raise ValueError(f"Experiment spec {spec_path} value_relabel.save_policy_lse=true requires policy_beta > 0")
    elif raw.get("value_relabel") is not None:
        raise ValueError(f"Experiment spec {spec_path} sets value_relabel without dataset_mode='value_relabel'")
    return raw


def _run_cmd(cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None, log_path: Path | None = None) -> None:
    print(f"[RUN] cwd={cwd} cmd={' '.join(cmd)}", flush=True)
    if log_path is not None:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as lf:
            lf.write(f"\n=== [{datetime.datetime.now(datetime.timezone.utc).isoformat()}] {' '.join(cmd)} ===\n")
            lf.flush()
            proc = subprocess.run(cmd, cwd=str(cwd), env=env, stdout=lf, stderr=subprocess.STDOUT, check=False)
    else:
        proc = subprocess.run(cmd, cwd=str(cwd), env=env, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {' '.join(cmd)}")


def _values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isfinite(float(a)) and math.isfinite(float(b)) and math.isclose(
            float(a), float(b), rel_tol=0.0, abs_tol=1e-9
        )
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a.keys()) == set(b.keys()) and all(_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_values_equal(x, y) for x, y in zip(a, b))
    return a == b


def _portable_basenames(paths: Any) -> list[str]:
    return sorted(Path(str(p)).name for p in (paths or []) if str(p).strip())


def _verify_reusable_dataset(
    dataset_dir: Path,
    expected_cfg: Mapping[str, Any] | None = None,
    *,
    verify_hashes: bool = True,
    expected_value_relabel: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fail-closed verification of an audited dataset directory, shard SHA-256s, parity invariants, and recipe."""
    dataset_dir = Path(dataset_dir).resolve()
    audit_errors = validate_dataset_audit(dataset_dir, verify_hashes=verify_hashes)
    if audit_errors:
        raise RuntimeError(
            f"Dataset audit verification failed for {dataset_dir}:\n  - " + "\n  - ".join(audit_errors)
        )
    audit_p = dataset_dir / "audit.json"
    manifest_p = dataset_dir / "manifest.json"
    if not manifest_p.is_file():
        raise RuntimeError(f"Missing manifest.json in audited dataset directory: {dataset_dir}")

    aud = json.loads(audit_p.read_text(encoding="utf-8"))
    mf = json.loads(manifest_p.read_text(encoding="utf-8"))
    if not isinstance(aud, dict) or not isinstance(mf, dict):
        raise RuntimeError(f"Corrupt audit.json or manifest.json in {dataset_dir}")
    if mf.get("audit_pass") is not True:
        raise RuntimeError(f"Dataset {dataset_dir} manifest.json has audit_pass={mf.get('audit_pass')!r} != True")

    a_bid = aud.get("build_id")
    m_bid = mf.get("build_id")
    if not isinstance(a_bid, str) or not a_bid or a_bid != m_bid:
        raise RuntimeError(
            f"Dataset {dataset_dir} build_id mismatch between audit.json ({a_bid!r}) and manifest.json ({m_bid!r})"
        )

    a_rows = aud.get("total_rows")
    m_rows = mf.get("total_written")
    if type(a_rows) is not int or type(m_rows) is not int or a_rows <= 0 or a_rows != m_rows:
        raise RuntimeError(
            f"Dataset {dataset_dir} row count mismatch: audit.total_rows={a_rows!r}, manifest.total_written={m_rows!r}"
        )

    require_parity = True
    if expected_cfg is not None and expected_cfg.get("mcts_parity_policy") == "allow_legacy":
        require_parity = False
    inv = aud.get("invariants")
    if require_parity:
        if not isinstance(inv, dict) or "non_standard_parity_rows" not in inv:
            raise RuntimeError(
                f"Dataset {dataset_dir} audit.json is missing required invariants.non_standard_parity_rows"
            )
        nsp = inv["non_standard_parity_rows"]
        if type(nsp) is not int or nsp != 0:
            raise RuntimeError(
                f"Dataset {dataset_dir} failed stone parity check: non_standard_parity_rows={nsp!r} (must be 0)"
            )

    if expected_cfg is not None:
        mf_cfg = mf.get("config")
        if not isinstance(mf_cfg, dict):
            raise RuntimeError(f"Dataset {dataset_dir} manifest.json is missing 'config' mapping")
        # Additive zero-default fields introduced after legacy audited datasets (e.g. ds_exp14b)
        # remain reuse-compatible when absent from an older manifest and disabled in expected_cfg.
        legacy_zero_defaults: dict[str, Any] = {
            "mcts_td0_weight": 0.0,
            "ab_td0_weight": 0.0,
            "ab_aux_val_weight": 0.0,
            "ab_aux_pol_weight": 0.0,
        }
        mismatches: list[str] = []
        # Compare every semantic DatasetBuildConfig field (auto-covers ab_cp_temp, ab_bd_policy, ply bounds, etc.)
        for key, exp_v in expected_cfg.items():
            if key in _RECIPE_RUNTIME_ONLY_KEYS or key in _RECIPE_STRUCTURED_KEYS:
                continue
            got_v = mf_cfg[key] if key in mf_cfg else legacy_zero_defaults.get(key)
            if not _values_equal(got_v, exp_v):
                mismatches.append(f"{key}: manifest={got_v!r} != expected={exp_v!r}")
        # Portable structured comparisons for sources, holdout exclusions, and distribution contract
        exp_tea = [
            (
                str(s.get("name")),
                str(s.get("mode", "")),
                str(s.get("target_scope", "both")),
                s.get("symmetries"),
                s.get("vcf"),
                s.get("shortcircuit"),
            )
            for s in (expected_cfg.get("teacher_sources") or [])
        ]
        got_tea = [
            (
                str(s.get("name")),
                str(s.get("mode", "")),
                str(s.get("target_scope", "both")),
                s.get("symmetries"),
                s.get("vcf"),
                s.get("shortcircuit"),
            )
            for s in (mf_cfg.get("teacher_sources") or [])
        ]
        if got_tea != exp_tea:
            mismatches.append(f"teacher_sources: manifest={got_tea!r} != expected={exp_tea!r}")
        exp_mcts = [str(s.get("name")) for s in (expected_cfg.get("raw_mcts_sources") or [])]
        got_mcts = [str(s.get("name")) for s in (mf_cfg.get("raw_mcts_sources") or [])]
        if got_mcts != exp_mcts:
            mismatches.append(f"raw_mcts_sources: manifest={got_mcts!r} != expected={exp_mcts!r}")
        exp_ab = [
            (str(s.get("name")), s.get("default_version"), s.get("shard_start", 0), s.get("shard_end"))
            for s in (expected_cfg.get("raw_ab_sources") or [])
        ]
        got_ab = [
            (str(s.get("name")), s.get("default_version"), s.get("shard_start", 0), s.get("shard_end"))
            for s in (mf_cfg.get("raw_ab_sources") or [])
        ]
        if got_ab != exp_ab:
            mismatches.append(f"raw_ab_sources: manifest={got_ab!r} != expected={exp_ab!r}")
        for excl_key in ("exclude_json_books", "exclude_jsonl_bench"):
            exp_ex = _portable_basenames(expected_cfg.get(excl_key))
            got_ex = _portable_basenames(mf_cfg.get(excl_key))
            if got_ex != exp_ex:
                mismatches.append(f"{excl_key}: manifest={got_ex!r} != expected={exp_ex!r}")
        exp_contract = Path(str(expected_cfg.get("contract_path") or "")).name if str(expected_cfg.get("contract_path") or "").strip() else ""
        got_contract = Path(str(mf_cfg.get("contract_path") or "")).name if str(mf_cfg.get("contract_path") or "").strip() else ""
        if got_contract != exp_contract:
            mismatches.append(f"contract_path: manifest={got_contract!r} != expected={exp_contract!r}")
        if mismatches:
            raise RuntimeError(
                f"Dataset {dataset_dir} recipe mismatch vs experiment dataset.yaml:\n  - "
                + "\n  - ".join(mismatches)
            )

    got_vr = mf.get("value_relabel")
    if expected_value_relabel is None:
        if got_vr is not None:
            raise RuntimeError(
                f"Dataset {dataset_dir} is a diagnostic value_relabel dataset and cannot be reused by a non-relabel experiment"
            )
    else:
        if not isinstance(got_vr, dict) or got_vr.get("diagnostic_only") is not True:
            raise RuntimeError(f"Dataset {dataset_dir} is missing required diagnostic value_relabel provenance")
        exp_beta = float(expected_value_relabel["beta"])
        if not _values_equal(got_vr.get("beta"), exp_beta):
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel.beta={got_vr.get('beta')!r} != expected={exp_beta!r}"
            )
        exp_pbeta = float(expected_value_relabel.get("policy_beta", 0.0))
        got_pbeta = float(got_vr.get("policy_beta", 0.0))
        if not _values_equal(got_pbeta, exp_pbeta):
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel.policy_beta={got_pbeta!r} != expected={exp_pbeta!r}"
            )
        exp_save_lse = bool(expected_value_relabel.get("save_policy_lse", False))
        got_save_lse = bool(got_vr.get("save_policy_lse", False))
        if got_save_lse != exp_save_lse:
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel.save_policy_lse={got_save_lse!r} != expected={exp_save_lse!r}"
            )
        exp_w = Path(str(expected_value_relabel["weight"]))
        if str(got_vr.get("weight_name") or "") != exp_w.name:
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel.weight_name={got_vr.get('weight_name')!r} != expected={exp_w.name!r}"
            )
        if exp_w.is_file():
            exp_w_sha = _sha256_file(exp_w)
            if str(got_vr.get("weight_sha256") or "") != exp_w_sha:
                raise RuntimeError(
                    f"Dataset {dataset_dir} value_relabel.weight_sha256={got_vr.get('weight_sha256')!r} != expected={exp_w_sha!r}"
                )
        cc = got_vr.get("crosscheck")
        if not isinstance(cc, dict) or cc.get("pass") is not True or int(cc.get("checked") or 0) < 1:
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel is missing passing Momoku UCI crosscheck record: {cc!r}"
            )
        if exp_pbeta > 0.0 and (cc.get("policy_pass") is not True or int(cc.get("policy_checked") or 0) < 1):
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel (policy_beta={exp_pbeta}) is missing passing Momoku UCI policy crosscheck record: {cc!r}"
            )
        pinned_src_bid = str(expected_value_relabel.get("source_dataset_build_id") or "").strip()
        if pinned_src_bid and str(got_vr.get("source_dataset_build_id") or "") != pinned_src_bid:
            raise RuntimeError(
                f"Dataset {dataset_dir} value_relabel.source_dataset_build_id={got_vr.get('source_dataset_build_id')!r} "
                f"!= pinned {pinned_src_bid!r}"
            )
        src_ds_raw = str(expected_value_relabel.get("source_dataset") or "").strip()
        if src_ds_raw:
            src_ds_p = Path(src_ds_raw).resolve()
            src_mf_p = src_ds_p / "manifest.json"
            src_aud_p = src_ds_p / "audit.json"
            if src_mf_p.is_file() and src_aud_p.is_file():
                src_mf_cur = json.loads(src_mf_p.read_text(encoding="utf-8"))
                cur_src_bid = str(src_mf_cur.get("build_id") or "")
                cur_src_mf_sha = _sha256_file(src_mf_p)
                cur_src_aud_sha = _sha256_file(src_aud_p)
                if (
                    str(got_vr.get("source_dataset_build_id") or "") != cur_src_bid
                    or str(got_vr.get("source_manifest_sha256") or "") != cur_src_mf_sha
                    or str(got_vr.get("source_audit_sha256") or "") != cur_src_aud_sha
                ):
                    raise RuntimeError(
                        f"Dataset {dataset_dir} value_relabel source provenance mismatch vs current source dataset {src_ds_p}: "
                        f"recorded build_id={got_vr.get('source_dataset_build_id')!r} vs current={cur_src_bid!r}"
                    )
            elif not pinned_src_bid:
                raise RuntimeError(
                    f"Cannot verify value_relabel source identity for {dataset_dir}: "
                    f"source_dataset {src_ds_p} is absent and source_dataset_build_id is not pinned"
                )

    return {
        "build_id": m_bid,
        "total_rows": m_rows,
        "manifest_sha256": _sha256_file(manifest_p),
        "audit_sha256": _sha256_file(audit_p),
    }


def _find_resumable_state(rundir: Path, model_type: str) -> list[Path]:
    """Return any existing checkpoint/state files that Trainer._load_checkpoint() would auto-resume."""
    hits: list[Path] = []
    ckpt_dir = rundir / "ckpts"
    if ckpt_dir.is_dir():
        for p in sorted(ckpt_dir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix in _CKPT_EXTS and (p.name.startswith("state_") or p.name.startswith("ckpt_")):
                hits.append(p)
    if rundir.is_dir():
        for p in sorted(rundir.iterdir()):
            if not p.is_file():
                continue
            if p.suffix in _CKPT_EXTS and (
                p.name.startswith("state_") or p.name.startswith(f"ckpt_{model_type}")
            ):
                hits.append(p)
    return hits


def _extract_resume_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return {k: cfg.get(k) for k in _RESUME_IDENTITY_KEYS}


def _verify_resume_stamp(
    rundir: Path,
    expected_cfg: Mapping[str, Any],
    dataset_build_ids: Mapping[str, str],
    stage_label: str,
    *,
    expected_stage1_ckpt_sha256: str | None = None,
) -> None:
    """When --resume is explicitly requested, verify config, dataset build_id, and (for Stage 2) Stage 1 ckpt SHA-256."""
    stamp_path = rundir / "resume_stamp.json"
    if not stamp_path.is_file():
        raise RuntimeError(
            f"Cannot safely --resume {stage_label} in {rundir}: checkpoints exist but {stamp_path} is missing."
        )
    stamp = json.loads(stamp_path.read_text(encoding="utf-8"))
    if not isinstance(stamp, dict):
        raise RuntimeError(f"Corrupt {stamp_path} in {rundir}")
    mismatches: list[str] = []
    if stamp.get("stage") != stage_label:
        mismatches.append(f"stage: stamp={stamp.get('stage')!r} != {stage_label!r}")
    if stamp.get("dataset_build_ids") != dict(dataset_build_ids):
        mismatches.append(
            f"dataset_build_ids: stamp={stamp.get('dataset_build_ids')!r} != current={dict(dataset_build_ids)!r}"
        )
    prev_id = stamp.get("config_identity") or {}
    cur_id = _extract_resume_identity(expected_cfg)
    for k in _RESUME_IDENTITY_KEYS:
        if prev_id.get(k) != cur_id.get(k):
            mismatches.append(f"{k}: existing={prev_id.get(k)!r} != current={cur_id.get(k)!r}")
    if expected_stage1_ckpt_sha256 is not None:
        if stamp.get("stage1_ckpt_sha256") != expected_stage1_ckpt_sha256:
            mismatches.append(
                f"stage1_ckpt_sha256: stamp={stamp.get('stage1_ckpt_sha256')!r} != "
                f"current={expected_stage1_ckpt_sha256!r}"
            )
    if mismatches:
        raise RuntimeError(
            f"Refusing to --resume {stage_label} in {rundir} due to identity mismatch:\n  - "
            + "\n  - ".join(mismatches)
        )


def _find_latest_ema_ckpt(ckpt_dir: Path, iters: int, *, model_type: str, ema_decay: float) -> Path:
    """Locate the unique final EMA checkpoint scoped strictly to (ema_decay, model_type, iters)."""
    rx = re.compile(
        rf"^ckpt_ema{re.escape(str(ema_decay))}_{re.escape(model_type)}_[A-Za-z0-9_]+_{iters:07d}\.pt$"
    )
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    matches = sorted(p for p in ckpt_dir.iterdir() if p.is_file() and rx.match(p.name))
    if not matches:
        raise FileNotFoundError(
            f"Expected EMA checkpoint matching ckpt_ema{ema_decay}_{model_type}_*_{iters:07d}.pt in {ckpt_dir}"
        )
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous EMA checkpoints matching ckpt_ema{ema_decay}_{model_type}_*_{iters:07d}.pt in {ckpt_dir}: "
            f"{[p.name for p in matches]}"
        )
    return matches[0]


def run_experiment(
    spec_path: Path,
    *,
    pools_root: Path,
    datasets_root: Path,
    runs_root: Path,
    assets_root: Path,
    engine_path: Path | None,
    python_bin: str,
    accelerate_bin: str | None,
    use_canhazgpu: bool,
    stages: list[str],
    allow_dirty: bool,
    reuse_dataset: bool,
    momoku_samples: int,
    dry_run: bool,
    resume: bool = False,
    allow_inefficient: bool = False,
) -> dict[str, Any]:
    t0 = time.time()
    git_info = check_git_clean(_REPO_ROOT, allow_dirty=allow_dirty)
    spec_path = Path(spec_path).resolve()
    spec_dir = spec_path.parent
    spec = load_experiment_spec(spec_path)
    exp_id = str(spec["experiment_id"])
    dataset_mode = str(spec.get("dataset_mode", "build"))
    # Explicit --resume MUST reuse the existing audited dataset (never rebuild/overwrite its build_id).
    effective_reuse = reuse_dataset or resume or (dataset_mode == "reuse_only")
    run_dir = Path(runs_root).resolve() / exp_id
    run_dir.mkdir(parents=True, exist_ok=True)

    placeholder_map = {
        "REPO_ROOT": str(_REPO_ROOT),
        "POOLS_ROOT": str(Path(pools_root).resolve()),
        "DATASETS_ROOT": str(Path(datasets_root).resolve()),
        "RUNS_ROOT": str(Path(runs_root).resolve()),
        "RUN_DIR": str(run_dir),
        "ASSETS_ROOT": str(Path(assets_root).resolve()),
        "EXPERIMENT_ID": exp_id,
    }

    ds_cfg_src = (spec_dir / spec["dataset_config"]).resolve()
    s1_cfg_src = (spec_dir / spec["stage1_config"]).resolve()
    s2_cfg_src = (spec_dir / spec["stage2_config"]).resolve()
    for p in (ds_cfg_src, s1_cfg_src, s2_cfg_src):
        if not p.is_file():
            raise FileNotFoundError(f"Referenced config file not found: {p}")

    ds_cfg_resolved = _resolve_placeholders(load_yaml_strict(ds_cfg_src.read_text(encoding="utf-8")), placeholder_map)
    s1_cfg_resolved = _resolve_placeholders(load_yaml_strict(s1_cfg_src.read_text(encoding="utf-8")), placeholder_map)
    s2_cfg_resolved = _resolve_placeholders(load_yaml_strict(s2_cfg_src.read_text(encoding="utf-8")), placeholder_map)
    value_relabel_resolved: dict[str, Any] | None = (
        _resolve_placeholders(spec["value_relabel"], placeholder_map) if dataset_mode == "value_relabel" else None
    )

    s1_dynamo_mode = str(spec.get("stage1_dynamo_mode", "reduce-overhead"))
    s2_dynamo_mode = str(spec.get("stage2_dynamo_mode", "reduce-overhead"))
    plan_env = {
        "NUM_PROCESSES": "1",
        "DYNAMO_BACKEND": "inductor",
        "STAGE1_DYNAMO_MODE": s1_dynamo_mode,
        "STAGE2_DYNAMO_MODE": s2_dynamo_mode,
        "MOMOKU_FUSE_LINES": "1",
        "MOMOKU_GRAPH_LINES": "1",
        "MOMOKU_FULLSTEP_GRAPH": "1",
        "MOMOKU_FLASH_VQ": "1",
    }

    # Isolate dry-run artifacts under run_dir/dry_run so dry-run can NEVER overwrite a formal COMPLETED record.
    out_root = (run_dir / "dry_run") if dry_run else run_dir
    resolved_dir = out_root / "resolved_configs"
    resolved_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg_out = resolved_dir / "dataset.yaml"
    s1_cfg_out = resolved_dir / "stage1.yaml"
    s2_cfg_out = resolved_dir / "stage2.yaml"
    _atomic_write_text(ds_cfg_out, yaml.safe_dump(ds_cfg_resolved, sort_keys=False))
    _atomic_write_text(s1_cfg_out, yaml.safe_dump(s1_cfg_resolved, sort_keys=False))
    _atomic_write_text(s2_cfg_out, yaml.safe_dump(s2_cfg_resolved, sort_keys=False))

    expected_build_cfg = load_build_config(ds_cfg_out)
    expected_build_cfg_dict = asdict(expected_build_cfg)
    # Only require raw source pool directories on disk when actually building from raw pools (R2-03).
    if "build" in stages and not effective_reuse and dataset_mode == "build":
        validate_build_config(expected_build_cfg)

    # Validate Mix9 Stage 1 / Stage 2 training plan whenever training is requested.
    if "train" in stages:
        validate_training_plan(
            s1_cfg_resolved,
            s2_cfg_resolved,
            plan_env,
            stage1_only=False,
            check_shards_exist=False,
            gpu_info=None,
            meminfo_gib=None,
            allow_inefficient=allow_inefficient,
        )

    dataset_dir = Path(str(ds_cfg_resolved["output_dir"])).resolve()
    official_weight = Path(assets_root).resolve() / "mix9svqfreestyle_bsmix.bin.lz4"
    oracle_jsonl = Path(assets_root).resolve() / "oracle_bench_1600.jsonl"
    raw_probe = Path(assets_root).resolve() / "probe_raw_logits"
    model_out = run_dir / "model.bin.lz4"

    record: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "hypothesis": spec["hypothesis"],
        "dataset_mode": dataset_mode,
        "started_at_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git": git_info,
        "spec_path": str(spec_path.relative_to(_REPO_ROOT).as_posix()) if spec_path.is_relative_to(_REPO_ROOT) else str(spec_path),
        "spec_sha256": _sha256_file(spec_path),
        "config_sha256s": {
            "dataset": _sha256_file(ds_cfg_src),
            "stage1": _sha256_file(s1_cfg_src),
            "stage2": _sha256_file(s2_cfg_src),
        },
        "stages_requested": stages,
        "dry_run": dry_run,
        "dataset_dir": str(dataset_dir),
        "run_dir": str(run_dir),
        "stages": {},
    }

    if dry_run:
        record["status"] = "DRY_RUN_OK"
        _atomic_write_json(out_root / "experiment_record.json", record)
        return record

    # Pre-flight existing checkpoint guard BEFORE validate/build so a mismatched or accidental re-run
    # fails closed before touching or overwriting any dataset (R2-01).
    if "train" in stages:
        s1_rundir_pre = Path(str(s1_cfg_resolved["rundir"])).resolve()
        s2_rundir_pre = Path(str(s2_cfg_resolved["rundir"])).resolve()
        s1_existing_pre = _find_resumable_state(s1_rundir_pre, str(s1_cfg_resolved["model_type"]))
        s2_existing_pre = _find_resumable_state(s2_rundir_pre, str(s2_cfg_resolved["model_type"]))
        if not resume and (s1_existing_pre or s2_existing_pre):
            raise RuntimeError(
                "Refusing to silently auto-resume existing checkpoint state "
                f"(stage1={len(s1_existing_pre)} file(s) in {s1_rundir_pre}, "
                f"stage2={len(s2_existing_pre)} file(s) in {s2_rundir_pre}). "
                "Use a fresh experiment_id / clean rundir, or pass --resume explicitly."
            )

    # ── Stage 1: validate ───────────────────────────────────────────
    if "validate" in stages:
        val_reports: dict[str, str] = {}
        val_dir = run_dir / "pool_validation"
        val_dir.mkdir(parents=True, exist_ok=True)
        pool_checks = spec.get("pool_validations") or []
        for entry in pool_checks:
            v_name = str(entry["name"])
            v_dir = _resolve_placeholders(str(entry["pool_dir"]), placeholder_map)
            v_kind = str(entry["kind"])
            out_json = val_dir / f"{v_name}.json"
            cmd = [
                python_bin,
                str(_REPO_ROOT / "datagen" / "validate_pool.py"),
                "--pool-dir", v_dir,
                "--kind", v_kind,
                "--max-invalid-parity-frac", str(entry.get("max_invalid_parity_frac", 0.0)),
                "--max-early-near-mate", str(entry.get("max_early_near_mate", 0.25)),
                "--output", str(out_json),
            ]
            if entry.get("max_shards"):
                cmd.extend(["--max-shards", str(entry["max_shards"])])
            if engine_path is not None and official_weight.is_file() and entry.get("momoku_crosscheck", True):
                cmd.extend([
                    "--engine", str(engine_path),
                    "--weight", str(official_weight),
                    "--momoku-samples", str(momoku_samples),
                ])
            _run_cmd(cmd, cwd=_REPO_ROOT, log_path=run_dir / "stage_validate.log")
            val_reports[v_name] = str(out_json)
        record["stages"]["validate"] = {"status": "PASS", "reports": val_reports}

    # ── Stage 2: build ──────────────────────────────────────────────
    if "build" in stages:
        if effective_reuse:
            # Fail closed: NEVER silently rebuild or overwrite an audited dataset in reuse mode.
            ver = _verify_reusable_dataset(
                dataset_dir,
                expected_build_cfg_dict,
                verify_hashes=True,
                expected_value_relabel=value_relabel_resolved,
            )
            record["stages"]["build"] = {
                "status": "REUSED_VERIFIED",
                "dataset_dir": str(dataset_dir),
                **ver,
            }
        elif dataset_mode == "value_relabel":
            assert value_relabel_resolved is not None
            env = dict(os.environ)
            env["PYTHONPATH"] = str(_REPO_ROOT)
            src_ds_dir = Path(str(value_relabel_resolved["source_dataset"])).resolve()
            # Fail closed BEFORE launching relabeler --overwrite: source dataset MUST be audited & match any pinned build_id (R2-02).
            src_ver = _verify_reusable_dataset(
                src_ds_dir, expected_build_cfg_dict, verify_hashes=True, expected_value_relabel=None
            )
            pinned_src_bid = str(value_relabel_resolved.get("source_dataset_build_id") or "").strip()
            if pinned_src_bid and str(src_ver.get("build_id") or "") != pinned_src_bid:
                raise RuntimeError(
                    f"Source dataset {src_ds_dir} build_id={src_ver.get('build_id')!r} != pinned "
                    f"value_relabel.source_dataset_build_id={pinned_src_bid!r} (refusing to overwrite {dataset_dir})"
                )
            rcmd = [
                python_bin,
                str(_REPO_ROOT / "datagen" / "nnue_value_relabel.py"),
                "--src-dataset", str(src_ds_dir),
                "--dst-dataset", str(dataset_dir),
                "--weight", str(value_relabel_resolved["weight"]),
                "--beta", str(value_relabel_resolved["beta"]),
                "--policy-beta", str(value_relabel_resolved.get("policy_beta", 0.0)),
                "--shard-prefix", str(value_relabel_resolved["shard_prefix"]),
                "--threads", str(value_relabel_resolved.get("eval_threads", 16)),
                "--crosscheck-samples", str(value_relabel_resolved.get("crosscheck_samples", 200)),
                "--overwrite",
            ]
            if value_relabel_resolved.get("save_policy_lse"):
                rcmd.append("--save-policy-lse")
            if value_relabel_resolved.get("eval_bin"):
                rcmd.extend(["--eval-bin", str(value_relabel_resolved["eval_bin"])])
            if engine_path is not None:
                rcmd.extend(["--engine", str(engine_path)])
            _run_cmd(rcmd, cwd=_REPO_ROOT, env=env, log_path=run_dir / "stage_build.log")
            ds_val_out = run_dir / "pool_validation" / "built_dataset.json"
            vcmd = [
                python_bin,
                str(_REPO_ROOT / "datagen" / "validate_pool.py"),
                "--pool-dir", str(dataset_dir),
                "--kind", "dataset",
                "--max-shards", "8",
                "--max-invalid-parity-frac", "0.0",
                "--output", str(ds_val_out),
            ]
            if engine_path is not None and official_weight.is_file():
                vcmd.extend([
                    "--engine", str(engine_path),
                    "--weight", str(official_weight),
                    "--momoku-samples", str(momoku_samples),
                ])
            _run_cmd(vcmd, cwd=_REPO_ROOT, env=env, log_path=run_dir / "stage_build.log")
            ver = _verify_reusable_dataset(
                dataset_dir,
                expected_build_cfg_dict,
                verify_hashes=True,
                expected_value_relabel=value_relabel_resolved,
            )
            record["stages"]["build"] = {
                "status": "RELABELED_AND_AUDITED",
                "dataset_dir": str(dataset_dir),
                **ver,
                "built_dataset_validation": str(ds_val_out),
            }
        else:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(_REPO_ROOT)
            cmd = [
                python_bin,
                str(_REPO_ROOT / "datagen" / "build_dataset.py"),
                "build",
                "--config", str(ds_cfg_out),
            ]
            _run_cmd(cmd, cwd=_REPO_ROOT, env=env, log_path=run_dir / "stage_build.log")
            # Post-build Momoku cross-check on the built dataset itself!
            ds_val_out = run_dir / "pool_validation" / "built_dataset.json"
            vcmd = [
                python_bin,
                str(_REPO_ROOT / "datagen" / "validate_pool.py"),
                "--pool-dir", str(dataset_dir),
                "--kind", "dataset",
                "--max-shards", "8",
                "--max-invalid-parity-frac", "0.0",
                "--output", str(ds_val_out),
            ]
            if engine_path is not None and official_weight.is_file():
                vcmd.extend([
                    "--engine", str(engine_path),
                    "--weight", str(official_weight),
                    "--momoku-samples", str(momoku_samples),
                ])
            _run_cmd(vcmd, cwd=_REPO_ROOT, env=env, log_path=run_dir / "stage_build.log")
            ver = _verify_reusable_dataset(dataset_dir, expected_build_cfg_dict, verify_hashes=True)
            record["stages"]["build"] = {
                "status": "BUILT_AND_AUDITED",
                "dataset_dir": str(dataset_dir),
                **ver,
                "built_dataset_validation": str(ds_val_out),
            }

    # ── Stage 3: train ──────────────────────────────────────────────
    if "train" in stages:
        # Always verify every training dataset directory on disk (including standalone --stages train).
        verified_train_dirs: dict[str, dict[str, Any]] = {}
        for td_str in list(s1_cfg_resolved.get("train_datas") or []) + list(s2_cfg_resolved.get("train_datas") or []):
            td_path = Path(str(td_str)).resolve()
            td_key = str(td_path)
            if td_key in verified_train_dirs:
                continue
            exp_cfg = expected_build_cfg_dict if td_path == dataset_dir else None
            exp_vr = value_relabel_resolved if td_path == dataset_dir else None
            verified_train_dirs[td_key] = _verify_reusable_dataset(
                td_path, exp_cfg, verify_hashes=True, expected_value_relabel=exp_vr
            )

        dataset_build_ids = {k: str(v["build_id"]) for k, v in verified_train_dirs.items()}

        # Pre-flight clean-rundir / explicit-resume guard for BOTH Stage 1 & Stage 2 BEFORE spending GPU time.
        s1_rundir = Path(str(s1_cfg_resolved["rundir"])).resolve()
        s2_rundir = Path(str(s2_cfg_resolved["rundir"])).resolve()
        s1_model_type = str(s1_cfg_resolved["model_type"])
        s2_model_type = str(s2_cfg_resolved["model_type"])
        s1_existing = _find_resumable_state(s1_rundir, s1_model_type)
        s2_existing = _find_resumable_state(s2_rundir, s2_model_type)
        if not resume:
            if s1_existing or s2_existing:
                raise RuntimeError(
                    "Refusing to silently auto-resume existing checkpoint state "
                    f"(stage1={len(s1_existing)} file(s) in {s1_rundir}, "
                    f"stage2={len(s2_existing)} file(s) in {s2_rundir}). "
                    "Use a fresh experiment_id / clean rundir, or pass --resume explicitly."
                )
        else:
            if s1_existing:
                _verify_resume_stamp(s1_rundir, s1_cfg_resolved, dataset_build_ids, "stage1")
            if s2_existing:
                _verify_resume_stamp(s2_rundir, s2_cfg_resolved, dataset_build_ids, "stage2")

        trainer_dir = _REPO_ROOT / "training" / "trainer"
        acc = accelerate_bin or str(Path(python_bin).parent / "accelerate")
        env = dict(os.environ)
        env["PYTHONPATH"] = f"{_REPO_ROOT}{os.pathsep}{trainer_dir}"
        env["TRAINER_DIR"] = str(trainer_dir)
        env["PYTHONUNBUFFERED"] = "1"
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("OPENBLAS_NUM_THREADS", "1")
        env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "6")
        env["MOMOKU_FUSE_LINES"] = "1"
        env["MOMOKU_GRAPH_LINES"] = "1"
        env["MOMOKU_FULLSTEP_GRAPH"] = "1"
        env["MOMOKU_VQ_BACKEND"] = "flash"
        env["MOMOKU_FLASH_VQ"] = "1"

        def _wrap_gpu(inner: list[str], note: str) -> list[str]:
            if use_canhazgpu:
                return ["gpu", "run", "--gpus", "1", "--memory-threshold", "512", "--timeout", "4h", "--note", note, "--", *inner]
            return inner

        if not s1_existing:
            _atomic_write_json(
                s1_rundir / "resume_stamp.json",
                {
                    "stage": "stage1",
                    "dataset_build_ids": dataset_build_ids,
                    "config_identity": _extract_resume_identity(s1_cfg_resolved),
                    "stage_cfg_sha256": _sha256_file(s1_cfg_out),
                },
            )
        s1_cmd = _wrap_gpu(
            [
                acc, "launch", "--mixed_precision", "bf16", "--num_processes", "1", "--num_machines", "1",
                "--dynamo_backend", "inductor", "--dynamo_mode", s1_dynamo_mode,
                "train.py", "-c", str(s1_cfg_out),
            ],
            f"{exp_id}_s1",
        )
        _run_cmd(s1_cmd, cwd=trainer_dir, env=env, log_path=run_dir / "stage_train.log")

        s1_iters = int(s1_cfg_resolved["iterations"])
        s1_ema = float(s1_cfg_resolved["ema_decay"])
        ckpt1 = _find_latest_ema_ckpt(
            s1_rundir / "ckpts", s1_iters, model_type=s1_model_type, ema_decay=s1_ema
        )
        ckpt1_sha = _sha256_file(ckpt1)

        # Re-check Stage 2 rundir right before Stage 2 launch (matching train_mix9svq.sh + Stage 1 provenance check).
        s2_existing_now = _find_resumable_state(s2_rundir, s2_model_type)
        if not resume:
            if s2_existing_now:
                raise RuntimeError(
                    f"Stage 2 rundir {s2_rundir} unexpectedly contains resumable state {s2_existing_now} "
                    "which would take precedence over --load_from."
                )
        elif s2_existing_now:
            _verify_resume_stamp(
                s2_rundir,
                s2_cfg_resolved,
                dataset_build_ids,
                "stage2",
                expected_stage1_ckpt_sha256=ckpt1_sha,
            )

        if not s2_existing_now:
            _atomic_write_json(
                s2_rundir / "resume_stamp.json",
                {
                    "stage": "stage2",
                    "dataset_build_ids": dataset_build_ids,
                    "config_identity": _extract_resume_identity(s2_cfg_resolved),
                    "stage_cfg_sha256": _sha256_file(s2_cfg_out),
                    "stage1_ckpt": str(ckpt1),
                    "stage1_ckpt_sha256": ckpt1_sha,
                },
            )

        s2_cmd = _wrap_gpu(
            [
                acc, "launch", "--mixed_precision", "bf16", "--num_processes", "1", "--num_machines", "1",
                "--dynamo_backend", "inductor", "--dynamo_mode", s2_dynamo_mode,
                "train.py", "-c", str(s2_cfg_out), "--load_from", str(ckpt1),
            ],
            f"{exp_id}_s2",
        )
        _run_cmd(s2_cmd, cwd=trainer_dir, env=env, log_path=run_dir / "stage_train.log")

        s2_iters = int(s2_cfg_resolved["iterations"])
        s2_ema = float(s2_cfg_resolved["ema_decay"])
        ckpt2 = _find_latest_ema_ckpt(
            s2_rundir / "ckpts", s2_iters, model_type=s2_model_type, ema_decay=s2_ema
        )

        export_cmd = [
            python_bin, "export.py",
            "-c", str(s2_rundir / "run_config.yaml"),
            "-p", str(ckpt2),
            "-o", str(model_out),
            "--export_type", "bin-lz4",
            "--export_args", "{rules: [freestyle], boardsizes: [15]}",
        ]
        _run_cmd(export_cmd, cwd=trainer_dir, env=env, log_path=run_dir / "stage_train.log")

        lineage_path = run_dir / "model_lineage.json"
        lineage_card = build_model_lineage(
            model_path=model_out,
            dataset_dir=dataset_dir,
            model_label=exp_id,
            s1_config_path=s1_cfg_out,
            s2_config_path=s2_cfg_out,
            training_git_rev=git_info["git_sha"][:12],
            extra_transforms={"hypothesis": str(spec["hypothesis"]), "spec_sha256": record["spec_sha256"]},
            repo_dir=_REPO_ROOT,
        )
        _atomic_write_json(lineage_path, lineage_card)
        record["stages"]["train"] = {
            "status": "DONE",
            "resumed": bool(resume and (s1_existing or s2_existing)),
            "verified_train_datasets": verified_train_dirs,
            "model_path": str(model_out),
            "model_sha256": _sha256_file(model_out),
            "stage1_ckpt": str(ckpt1),
            "stage2_ckpt": str(ckpt2),
            "model_lineage_path": str(lineage_path),
        }

    # ── Stage 4: checkup (Track 1 Oracle + Raw Logit Probe) ─────────
    if "checkup" in stages:
        if engine_path is None:
            raise ValueError("Stage 'checkup' requires --engine")
        chk_dir = run_dir / "checkup_track1"
        cmd = [
            python_bin,
            str(_REPO_ROOT / "eval" / "model_checkup.py"),
            "compare",
            "--ref", f"OFFICIAL={official_weight}",
            "--candidates", f"{exp_id}={model_out}",
            "--engine", str(engine_path),
            "--oracle", str(oracle_jsonl),
            "--title", f"{exp_id} vs OFFICIAL (Track 1)",
            "--output", str(chk_dir),
            "--overwrite",
        ]
        if raw_probe.is_file():
            cmd.extend(["--raw-logit-probe", str(raw_probe)])
        _run_cmd(cmd, cwd=_REPO_ROOT, log_path=run_dir / "stage_checkup.log")
        comp_path = chk_dir / "comparison.json"
        comp = json.loads(comp_path.read_text(encoding="utf-8"))
        if not isinstance(comp, list):
            raise RuntimeError(f"Expected JSON list in {comp_path}, got {type(comp).__name__}")
        record["stages"]["checkup"] = {
            "status": "PASS",
            "comparison_json": str(comp_path),
            "report_html": str(chk_dir / "model_checkup_report.html"),
            "models": comp,
        }

    # ── Stage 5: archive ────────────────────────────────────────────
    if "archive" in stages:
        record["finished_at_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        record["elapsed_s"] = round(time.time() - t0, 2)
        record["status"] = "COMPLETED"
        rec_path = run_dir / "experiment_record.json"
        _atomic_write_json(rec_path, record)

        md_lines = [
            f"# Experiment Record: `{exp_id}`",
            "",
            f"- **Hypothesis**: {spec['hypothesis']}",
            f"- **Git SHA**: `{git_info['git_sha']}` (`{git_info['git_branch']}`, dirty=`{git_info['git_dirty']}`)",
            f"- **Spec SHA-256**: `{record['spec_sha256'][:16]}`",
            f"- **Dataset**: `{dataset_dir}` (mode=`{dataset_mode}`)",
        ]
        if "train" in record["stages"]:
            md_lines.append(f"- **Model SHA-256**: `{record['stages']['train']['model_sha256'][:16]}`")
        md_lines.append("")
        md_lines.append("## Stage Results")
        for st_name, st_val in record["stages"].items():
            md_lines.append(f"- `{st_name}`: `{st_val.get('status')}`")
        _atomic_write_text(run_dir / "SUMMARY.md", "\n".join(md_lines) + "\n")

    return record


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Canonical versioned 5-stage experiment runner")
    ap.add_argument("--spec", required=True, help="Path to versioned experiments/<id>/experiment.yaml")
    ap.add_argument("--pools-root", default="/root/projects/pools")
    ap.add_argument("--datasets-root", default="/root/projects/datasets")
    ap.add_argument("--runs-root", default="/root/runs")
    ap.add_argument("--assets-root", default="/root/projects/pools/assets")
    ap.add_argument("--engine", default=None, help="Path to pinned Momoku engine binary (for validate & checkup)")
    ap.add_argument("--python", default=sys.executable, help="Python executable (default: current interpreter)")
    ap.add_argument("--accelerate", default=None, help="Path to accelerate CLI (default: sibling of --python)")
    ap.add_argument("--use-canhazgpu", action="store_true", default=False)
    ap.add_argument("--stages", default=",".join(ALL_STAGES), help="Comma-separated stages to run")
    ap.add_argument("--allow-dirty", action="store_true", default=False, help="Allow running on dirty git worktree (debug only)")
    ap.add_argument("--reuse-dataset", action="store_true", default=False, help="Reuse already audited dataset dir (fail closed if invalid)")
    ap.add_argument("--resume", action="store_true", default=False, help="Explicitly allow resuming matching checkpoints in existing rundir")
    ap.add_argument("--allow-inefficient", action="store_true", default=False, help="Allow non-optimal Mix9 preflight settings")
    ap.add_argument("--momoku-samples", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true", default=False, help="Resolve & validate configs into dry_run/ without executing")
    args = ap.parse_args(argv)

    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = [s for s in stages if s not in ALL_STAGES]
    if unknown:
        raise ValueError(f"Unknown stage(s): {unknown}; valid stages are {ALL_STAGES}")

    rec = run_experiment(
        Path(args.spec),
        pools_root=Path(args.pools_root),
        datasets_root=Path(args.datasets_root),
        runs_root=Path(args.runs_root),
        assets_root=Path(args.assets_root),
        engine_path=Path(args.engine) if args.engine else None,
        python_bin=args.python,
        accelerate_bin=args.accelerate,
        use_canhazgpu=args.use_canhazgpu,
        stages=stages,
        allow_dirty=args.allow_dirty,
        reuse_dataset=args.reuse_dataset,
        momoku_samples=args.momoku_samples,
        dry_run=args.dry_run,
        resume=args.resume,
        allow_inefficient=args.allow_inefficient,
    )
    print(json.dumps({"experiment_id": rec["experiment_id"], "status": rec.get("status", "OK"), "run_dir": rec["run_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
