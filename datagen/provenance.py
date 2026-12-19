#!/usr/bin/env python3
"""Fail-closed preset validation, git cleanliness checks, and run provenance manifests.

Shared across KataGomo MCTS selfplay, Momoku AB datagen, dataset unification,
and Mix9 training to eliminate silent config drift and mixed-standard outputs.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PRESETS_DIR = REPO_ROOT / "presets"
MANIFEST_FILENAME = "run_manifest.json"
MANIFEST_SCHEMA_VERSION = 1

_IMMUTABLE_MANIFEST_FIELDS = (
    "kind",
    "preset_name",
    "preset_sha256",
    "config_sha256",
    "engine_sha256",
    "model_sha256s",
    "params",
)


class ProvenanceError(RuntimeError):
    """Raised when a fail-closed preset, git, or manifest guard fails."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return sha256_bytes(payload)


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise ProvenanceError(f"Required file for SHA-256 does not exist: {p}")
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def resolve_preset_path(preset: str | Path, *, repo_root: Path | None = None) -> Path:
    root = repo_root or REPO_ROOT
    p = Path(preset)
    if p.is_file():
        return p.resolve()
    candidates = [
        root / "presets" / preset,
        root / "presets" / f"{preset}.yaml",
        root / "presets" / f"{preset}.yml",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve()
    raise ProvenanceError(
        f"Unknown preset {preset!r}. Looked in {root / 'presets'} and literal path {p}."
    )


def load_preset(preset: str | Path, *, repo_root: Path | None = None) -> tuple[dict[str, Any], Path, str]:
    path = resolve_preset_path(preset, repo_root=repo_root)
    raw = path.read_bytes()
    data = yaml.safe_load(raw.decode("utf-8"))
    if not isinstance(data, dict) or not data.get("preset_name"):
        raise ProvenanceError(f"Invalid preset YAML (missing preset_name): {path}")
    return data, path, sha256_bytes(raw)


def git_provenance(repo_root: str | Path | None = None, *, require_clean: bool = True) -> dict[str, Any]:
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    try:
        sha = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.PIPE,
            text=True,
        ).strip()
        status_out = subprocess.check_output(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            stderr=subprocess.PIPE,
            text=True,
        )
    except Exception as exc:
        raise ProvenanceError(f"Failed to query git provenance for {root}: {exc}") from exc

    dirty_files = [ln.strip() for ln in status_out.splitlines() if ln.strip()]
    is_dirty = bool(dirty_files)
    if require_clean and is_dirty:
        preview = ", ".join(dirty_files[:8])
        suffix = f" (+{len(dirty_files) - 8} more)" if len(dirty_files) > 8 else ""
        raise ProvenanceError(
            f"Refusing to launch from dirty git working tree ({root}): {preview}{suffix}. "
            "Commit your changes or explicitly pass --allow-dirty / ALLOW_DIRTY=1 for local debugging."
        )
    return {
        "git_sha": sha,
        "git_branch": branch,
        "git_dirty": is_dirty,
        "dirty_files": dirty_files[:32],
    }


def _parse_cfg_scalar(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        pass
    return val


def parse_katago_cfg(cfg_path: str | Path) -> dict[str, str]:
    p = Path(cfg_path)
    if not p.is_file():
        raise ProvenanceError(f"KataGo config file does not exist: {p}")
    parsed: dict[str, str] = {}
    for lineno, raw_line in enumerate(p.read_text(encoding="utf-8").splitlines(), start=1):
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "=" not in line:
            raise ProvenanceError(f"Malformed KataGo config line {p}:{lineno}: {raw_line!r}")
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            raise ProvenanceError(f"Empty key in KataGo config {p}:{lineno}")
        parsed[key] = val
    return parsed


def _values_equal(actual_raw: str, expected: Any) -> bool:
    actual = _parse_cfg_scalar(actual_raw)
    if isinstance(expected, bool):
        return isinstance(actual, bool) and actual is expected
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        if isinstance(actual, bool) or not isinstance(actual, (int, float)):
            return False
        return math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9)
    return str(actual_raw).strip() == str(expected).strip()


def validate_katago_cfg_against_preset(
    cfg_path: str | Path,
    preset: dict[str, Any],
    *,
    allow_placeholder_paths: bool = False,
) -> dict[str, str]:
    parsed = parse_katago_cfg(cfg_path)
    mcts_spec = preset.get("mcts") or {}
    req = mcts_spec.get("required_keys") or {}
    if not req:
        raise ProvenanceError(f"Preset {preset.get('preset_name')!r} defines no mcts.required_keys")

    mismatches: list[str] = []
    for key, expected in req.items():
        if key not in parsed:
            mismatches.append(f"{key}: MISSING (expected {expected!r})")
        elif not _values_equal(parsed[key], expected):
            mismatches.append(f"{key}: got {parsed[key]!r}, expected {expected!r}")

    if not allow_placeholder_paths:
        start_dir = parsed.get("startPosesFromSgfDir", "")
        if start_dir and ("/path/to/" in start_dir or not os.path.isdir(start_dir)):
            mismatches.append(
                f"startPosesFromSgfDir: invalid or placeholder path {start_dir!r} "
                "(must point to an existing directory)"
            )

    if mismatches:
        raise ProvenanceError(
            f"KataGo config {cfg_path} drifted from preset {preset.get('preset_name')!r}:\n  - "
            + "\n  - ".join(mismatches)
        )
    return parsed


def validate_ab_args_against_preset(
    args_dict: dict[str, Any],
    preset: dict[str, Any],
    *,
    allow_override: bool = False,
) -> dict[str, Any]:
    ab_spec = preset.get("ab") or {}
    if not ab_spec:
        raise ProvenanceError(f"Preset {preset.get('preset_name')!r} defines no ab section")

    mismatches: list[str] = []
    overrides: dict[str, dict[str, Any]] = {}
    for key, expected in ab_spec.items():
        if key not in args_dict:
            continue
        actual = args_dict[key]
        same = (
            math.isclose(float(actual), float(expected), rel_tol=0.0, abs_tol=1e-9)
            if isinstance(expected, (int, float)) and not isinstance(expected, bool)
            and isinstance(actual, (int, float)) and not isinstance(actual, bool)
            else actual == expected
        )
        if not same:
            mismatches.append(f"--{key.replace('_', '-')}: got {actual!r}, preset requires {expected!r}")
            overrides[key] = {"expected": expected, "actual": actual}

    if mismatches and not allow_override:
        raise ProvenanceError(
            f"AB datagen arguments drifted from preset {preset.get('preset_name')!r}:\n  - "
            + "\n  - ".join(mismatches)
            + "\nPass --allow-preset-override explicitly if running an intentional single-variable ablation."
        )
    return overrides


def collect_model_hashes(paths: list[str | Path]) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in paths:
        p = Path(raw)
        if p.is_dir():
            files = sorted(
                f for f in p.iterdir()
                if f.is_file() and (f.name.endswith(".bin.gz") or f.name.endswith(".bin.lz4") or f.name.endswith(".txt.gz"))
            )
            if not files:
                raise ProvenanceError(f"No model weight files found in models directory: {p}")
            for f in files:
                out[f.name] = sha256_file(f)
        elif p.is_file():
            out[p.name] = sha256_file(p)
        else:
            raise ProvenanceError(f"Model path does not exist: {p}")
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def write_run_manifest(
    output_dir: str | Path,
    *,
    kind: str,
    preset_name: str,
    preset_sha256: str,
    config_sha256: str,
    engine_path: str | Path,
    model_paths: list[str | Path],
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
    require_clean_git: bool = True,
    repo_root: str | Path | None = None,
    allow_overwrite: bool = False,
) -> Path:
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_FILENAME

    git_info = git_provenance(repo_root=repo_root, require_clean=require_clean_git)
    engine_sha = sha256_file(engine_path)
    model_shas = collect_model_hashes(model_paths)

    new_manifest: dict[str, Any] = {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "kind": kind,
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "preset_name": preset_name,
        "preset_sha256": preset_sha256,
        "config_sha256": config_sha256,
        "engine_path": str(Path(engine_path).resolve()),
        "engine_sha256": engine_sha,
        "model_sha256s": model_shas,
        "params": params,
        "git": git_info,
    }
    if extra:
        new_manifest["extra"] = extra

    if manifest_path.is_file() and not allow_overwrite:
        try:
            existing = json.loads(manifest_path.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ProvenanceError(f"Existing manifest {manifest_path} is unreadable JSON: {exc}") from exc
        diffs: list[str] = []
        for field in _IMMUTABLE_MANIFEST_FIELDS:
            if existing.get(field) != new_manifest.get(field):
                diffs.append(f"{field}: existing={existing.get(field)!r} vs new={new_manifest.get(field)!r}")
        if diffs:
            raise ProvenanceError(
                f"Refusing to mix incompatible runs into {out_dir}; existing {MANIFEST_FILENAME} differs:\n  - "
                + "\n  - ".join(diffs)
            )
        # Preserve original creation timestamp and append resume history
        new_manifest["created_at_utc"] = existing.get("created_at_utc", new_manifest["created_at_utc"])
        resumes = list(existing.get("resumed_at_utc", []))
        resumes.append(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        new_manifest["resumed_at_utc"] = resumes

    _atomic_write_json(manifest_path, new_manifest)
    return manifest_path


def _cmd_verify_selfplay(args: argparse.Namespace) -> int:
    repo_root = Path(args.repo_root).resolve() if args.repo_root else REPO_ROOT
    preset, preset_path, preset_sha = load_preset(args.preset, repo_root=repo_root)
    parsed_cfg = validate_katago_cfg_against_preset(
        args.config,
        preset,
        allow_placeholder_paths=args.allow_placeholder_paths,
    )
    cfg_sha = sha256_file(args.config)
    tracked_params = {k: _parse_cfg_scalar(parsed_cfg[k]) for k in sorted((preset.get("mcts") or {}).get("required_keys", {}))}
    manifest_path = write_run_manifest(
        args.output_dir,
        kind="mcts_selfplay",
        preset_name=str(preset["preset_name"]),
        preset_sha256=preset_sha,
        config_sha256=cfg_sha,
        engine_path=args.katago_bin,
        model_paths=[args.models_dir],
        params=tracked_params,
        extra={
            "preset_path": str(preset_path),
            "config_path": str(Path(args.config).resolve()),
            "max_games_total": args.max_games_total,
            "duration_seconds": args.duration_seconds,
        },
        require_clean_git=not args.allow_dirty,
        repo_root=repo_root,
        allow_overwrite=args.overwrite_manifest,
    )
    print(f"[PROVENANCE] Verified MCTS selfplay preset={preset['preset_name']} -> {manifest_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Fail-closed preset and provenance verifier for momoku-infra")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("verify-selfplay", help="Validate KataGo selfplay config against preset and stamp run_manifest.json")
    sp.add_argument("--preset", required=True, help="Preset name (under presets/) or path to preset YAML")
    sp.add_argument("--config", required=True, help="Path to KataGo selfplay .cfg file")
    sp.add_argument("--katago-bin", required=True, help="Path to compiled katago binary")
    sp.add_argument("--models-dir", required=True, help="Path to KataGo models directory")
    sp.add_argument("--output-dir", required=True, help="Selfplay output directory")
    sp.add_argument("--max-games-total", type=int, default=0)
    sp.add_argument("--duration-seconds", type=int, default=0)
    sp.add_argument("--repo-root", default="")
    sp.add_argument("--allow-dirty", action="store_true", default=False)
    sp.add_argument("--allow-placeholder-paths", action="store_true", default=False)
    sp.add_argument("--overwrite-manifest", action="store_true", default=False)
    sp.set_defaults(func=_cmd_verify_selfplay)

    args = ap.parse_args(argv)
    try:
        return args.func(args)
    except ProvenanceError as exc:
        print(f"ERROR [PROVENANCE]: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
