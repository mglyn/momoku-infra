#!/usr/bin/env python3
"""Canonical versioned 5-stage experiment runner for mglyn/momoku-infra.

Enforces strict reproducibility and zero ad-hoc scripts/configs:
  0. Clean Git Gate: refuses to run if the repository has uncommitted changes (unless --allow-dirty).
  1. validate: runs `datagen/validate_pool.py` on input pools / built dataset (with optional Momoku cross-check).
  2. build: resolves placeholders in the versioned `dataset.yaml` and runs `datagen/build_dataset.py build`
            (or verifies an existing audited dataset when `reuse_dataset` is enabled).
  3. train: runs Stage 1 (`mix9s`) -> Stage 2 (`mix9svq`) -> `export.py` using versioned `stage1.yaml` / `stage2.yaml`
            and writes `model_lineage.json` via `datagen/lineage.py`.
  4. checkup: runs Track 1 `eval/model_checkup.py compare` against OFFICIAL + Oracle 1600v + raw logit probe.
  5. archive: writes a self-contained `experiment_record.json` and `SUMMARY.md` ready for git archival.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from datagen.dataset_profile import load_yaml_strict  # noqa: E402
from datagen.lineage import build_model_lineage  # noqa: E402

ALL_STAGES: tuple[str, ...] = ("validate", "build", "train", "checkup", "archive")
_PLACEHOLDER_RE = re.compile(r"\$\{([A-Z0-9_]+)\}")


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
    """Recursively expand `${VAR}` placeholders in YAML structures; fail closed on unknown variables."""
    if isinstance(obj, str):
        def _sub(m: re.Match[str]) -> str:
            key = m.group(1)
            if key not in mapping:
                raise ValueError(f"Unknown template variable ${{{key}}} (available: {sorted(mapping)})")
            return mapping[key]
        return _PLACEHOLDER_RE.sub(_sub, obj)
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


def _find_latest_ema_ckpt(ckpt_dir: Path, iters: int) -> Path:
    pattern = f"ckpt_ema*_{iters:07d}.pt"
    matches = sorted(ckpt_dir.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"Expected EMA checkpoint matching {pattern} in {ckpt_dir}")
    return matches[-1]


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
) -> dict[str, Any]:
    t0 = time.time()
    git_info = check_git_clean(_REPO_ROOT, allow_dirty=allow_dirty)
    spec_path = Path(spec_path).resolve()
    spec_dir = spec_path.parent
    spec = load_experiment_spec(spec_path)
    exp_id = str(spec["experiment_id"])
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

    resolved_dir = run_dir / "resolved_configs"
    resolved_dir.mkdir(parents=True, exist_ok=True)
    ds_cfg_out = resolved_dir / "dataset.yaml"
    s1_cfg_out = resolved_dir / "stage1.yaml"
    s2_cfg_out = resolved_dir / "stage2.yaml"
    _atomic_write_text(ds_cfg_out, yaml.safe_dump(ds_cfg_resolved, sort_keys=False))
    _atomic_write_text(s1_cfg_out, yaml.safe_dump(s1_cfg_resolved, sort_keys=False))
    _atomic_write_text(s2_cfg_out, yaml.safe_dump(s2_cfg_resolved, sort_keys=False))

    dataset_dir = Path(str(ds_cfg_resolved["output_dir"])).resolve()
    official_weight = Path(assets_root).resolve() / "mix9svqfreestyle_bsmix.bin.lz4"
    oracle_jsonl = Path(assets_root).resolve() / "oracle_bench_1600.jsonl"
    raw_probe = Path(assets_root).resolve() / "probe_raw_logits"
    model_out = run_dir / "model.bin.lz4"

    record: dict[str, Any] = {
        "schema_version": 1,
        "experiment_id": exp_id,
        "hypothesis": spec["hypothesis"],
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
        _atomic_write_json(run_dir / "experiment_record.json", record)
        return record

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
        audit_p = dataset_dir / "audit.json"
        manifest_p = dataset_dir / "manifest.json"
        if reuse_dataset and audit_p.is_file() and manifest_p.is_file():
            aud = json.loads(audit_p.read_text(encoding="utf-8"))
            if aud.get("pass") is not True:
                raise RuntimeError(f"Cannot reuse dataset {dataset_dir}: audit.json pass != true")
            if aud.get("invariants", {}).get("non_standard_parity_rows", 0) != 0:
                raise RuntimeError(f"Cannot reuse dataset {dataset_dir}: non_standard_parity_rows != 0")
            record["stages"]["build"] = {
                "status": "REUSED_VERIFIED",
                "dataset_dir": str(dataset_dir),
                "manifest_sha256": _sha256_file(manifest_p),
                "audit_sha256": _sha256_file(audit_p),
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
            record["stages"]["build"] = {
                "status": "BUILT_AND_AUDITED",
                "dataset_dir": str(dataset_dir),
                "manifest_sha256": _sha256_file(manifest_p),
                "audit_sha256": _sha256_file(audit_p),
                "built_dataset_validation": str(ds_val_out),
            }

    # ── Stage 3: train ──────────────────────────────────────────────
    if "train" in stages:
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

        s1_cmd = _wrap_gpu(
            [
                acc, "launch", "--mixed_precision", "bf16", "--num_processes", "1", "--num_machines", "1",
                "--dynamo_backend", "inductor", "--dynamo_mode", "reduce-overhead",
                "train.py", "-c", str(s1_cfg_out),
            ],
            f"{exp_id}_s1",
        )
        _run_cmd(s1_cmd, cwd=trainer_dir, env=env, log_path=run_dir / "stage_train.log")

        s1_rundir = Path(str(s1_cfg_resolved["rundir"]))
        s1_iters = int(s1_cfg_resolved["iterations"])
        ckpt1 = _find_latest_ema_ckpt(s1_rundir / "ckpts", s1_iters)

        s2_cmd = _wrap_gpu(
            [
                acc, "launch", "--mixed_precision", "bf16", "--num_processes", "1", "--num_machines", "1",
                "--dynamo_backend", "inductor", "--dynamo_mode", "default",
                "train.py", "-c", str(s2_cfg_out), "--load_from", str(ckpt1),
            ],
            f"{exp_id}_s2",
        )
        _run_cmd(s2_cmd, cwd=trainer_dir, env=env, log_path=run_dir / "stage_train.log")

        s2_rundir = Path(str(s2_cfg_resolved["rundir"]))
        s2_iters = int(s2_cfg_resolved["iterations"])
        ckpt2 = _find_latest_ema_ckpt(s2_rundir / "ckpts", s2_iters)

        export_cmd = [
            python_bin, "export.py",
            "-c", str(s2_rundir / "run_config.yaml"),
            "-p", str(ckpt2),
            "-o", str(model_out),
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
        comp = json.loads((chk_dir / "comparison.json").read_text(encoding="utf-8"))
        record["stages"]["checkup"] = {
            "status": "PASS",
            "comparison_json": str(chk_dir / "comparison.json"),
            "report_html": str(chk_dir / "report.html"),
            "models": comp.get("models", []),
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
            f"- **Dataset**: `{dataset_dir}`",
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
    ap.add_argument("--reuse-dataset", action="store_true", default=False, help="Reuse already audited dataset dir")
    ap.add_argument("--momoku-samples", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true", default=False, help="Resolve & validate configs without executing")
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
    )
    print(json.dumps({"experiment_id": rec["experiment_id"], "status": rec.get("status", "OK"), "run_dir": rec["run_dir"]}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
