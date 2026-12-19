#!/usr/bin/env python3
"""Fail-closed preset validation, git cleanliness checks, and run provenance manifests.

Shared across KataGomo MCTS selfplay, Momoku AB datagen, dataset unification,
and Mix9 training to eliminate silent config drift and mixed-standard outputs.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PRESETS_DIR = REPO_ROOT / "presets"
MANIFEST_FILENAME = "run_manifest.json"
MANIFEST_LOCK_FILENAME = ".run_manifest.lock"
MANIFEST_SCHEMA_VERSION = 1

_CLASSICAL_WEIGHT_TOKENS = frozenset({"", "default", "<internal>"})
_DATA_SHARD_SUFFIXES = (".npz", ".jsonl.gz")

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


def _dir_has_sgf_files(directory: str | Path) -> bool:
    for _root, _dirs, files in os.walk(directory):
        for fn in files:
            if fn.lower().endswith(".sgf"):
                return True
    return False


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

    forbid_start_poses = bool(mcts_spec.get("forbid_start_poses", False))
    req_start_prob = req.get("startPosesProb", 0.0)
    parsed_start_prob = _parse_cfg_scalar(parsed.get("startPosesProb", "0.0"))
    parsed_start_dir = parsed.get("startPosesFromSgfDir", "").strip()
    if forbid_start_poses:
        if isinstance(parsed_start_prob, (int, float)) and not isinstance(parsed_start_prob, bool) and float(parsed_start_prob) > 0.0:
            mismatches.append(
                f"startPosesProb: got {parsed.get('startPosesProb')!r}, but preset {preset.get('preset_name')!r} forbids external SGF startposes (must be omitted or 0.0)"
            )
        if parsed_start_dir:
            mismatches.append(
                f"startPosesFromSgfDir: got {parsed_start_dir!r}, but preset {preset.get('preset_name')!r} forbids external SGF startposes"
            )

    needs_start_poses = (
        (isinstance(req_start_prob, (int, float)) and not isinstance(req_start_prob, bool) and float(req_start_prob) > 0.0)
        or (isinstance(parsed_start_prob, (int, float)) and not isinstance(parsed_start_prob, bool) and float(parsed_start_prob) > 0.0)
    )

    if not allow_placeholder_paths and not forbid_start_poses:
        start_dir = parsed_start_dir
        if needs_start_poses:
            if not start_dir:
                mismatches.append(
                    "startPosesFromSgfDir: MISSING or empty while startPosesProb > 0 "
                    "(KataGo silently falls back to 0% SGF openings)"
                )
            elif "/path/to/" in start_dir or not os.path.isdir(start_dir):
                mismatches.append(
                    f"startPosesFromSgfDir: invalid or placeholder path {start_dir!r} "
                    "(must point to an existing directory)"
                )
            elif not _dir_has_sgf_files(start_dir):
                mismatches.append(
                    f"startPosesFromSgfDir: directory {start_dir!r} contains 0 .sgf files "
                    "(KataGo silently falls back to 0% SGF openings)"
                )
        elif start_dir and ("/path/to/" in start_dir or not os.path.isdir(start_dir)):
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

    unknown_keys = sorted(k for k in ab_spec if k not in args_dict)
    if unknown_keys:
        raise ProvenanceError(
            f"Preset {preset.get('preset_name')!r} contains unrecognized AB parameter(s): {', '.join(unknown_keys)}"
        )

    mismatches: list[str] = []
    overrides: dict[str, dict[str, Any]] = {}
    for key, expected in ab_spec.items():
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
    if allow_override and len(overrides) > 1:
        raise ProvenanceError(
            f"--allow-preset-override permits at most 1 single-variable override at a time, "
            f"but {len(overrides)} parameters differed from preset {preset.get('preset_name')!r}:\n  - "
            + "\n  - ".join(mismatches)
        )
    return overrides


def collect_model_hashes(
    paths: Mapping[str, str | Path] | Sequence[str | Path],
    *,
    allow_classical: bool = False,
) -> dict[str, str]:
    out: dict[str, str] = {}

    def _hash_one(raw: str | Path, explicit_key: str | None) -> None:
        raw_str = str(raw).strip()
        if allow_classical and raw_str in _CLASSICAL_WEIGHT_TOKENS:
            token = raw_str or "<empty>"
            key = explicit_key or f"classical:{token}"
            out[key] = f"classical:{token}"
            return
        if not raw_str:
            raise ProvenanceError(
                "Empty model weight path is forbidden unless allow_classical=True."
            )
        p = Path(raw_str)
        if p.is_dir():
            files = sorted(
                f for f in p.iterdir()
                if f.is_file() and (f.name.endswith(".bin.gz") or f.name.endswith(".bin.lz4") or f.name.endswith(".txt.gz"))
            )
            if not files:
                raise ProvenanceError(f"No model weight files found in models directory: {p}")
            for f in files:
                key = f"{explicit_key}/{f.name}" if explicit_key else f.name
                out[key] = sha256_file(f)
        elif p.is_file():
            key = explicit_key or p.name
            if key in out:
                raise ProvenanceError(
                    f"Duplicate model hash key {key!r}; pass role-keyed mapping (e.g. {{'official': ..., 'cand': ...}})."
                )
            out[key] = sha256_file(p)
        else:
            raise ProvenanceError(f"Model path does not exist: {p}")

    if isinstance(paths, Mapping):
        for role, raw in sorted(paths.items()):
            _hash_one(raw, str(role))
    else:
        for raw in paths:
            _hash_one(raw, None)
    return out


def find_existing_data_shards(
    output_dir: str | Path,
    *,
    limit: int = 8,
    ignore_paths: Sequence[str | Path] | None = None,
) -> list[str]:
    root = Path(output_dir)
    if not root.is_dir():
        return []
    ignored_norm: set[str] = set()
    if ignore_paths:
        for ip in ignore_paths:
            ignored_norm.add(os.path.normcase(os.path.abspath(str(ip))))
    found: list[str] = []
    for cur_root, _dirs, files in os.walk(root):
        for fn in sorted(files):
            low = fn.lower()
            if low.endswith(_DATA_SHARD_SUFFIXES):
                full_p = os.path.join(cur_root, fn)
                if os.path.normcase(os.path.abspath(full_p)) in ignored_norm:
                    continue
                rel = os.path.relpath(full_p, root)
                found.append(rel)
                if len(found) >= limit:
                    return found
    return found


@contextmanager
def _manifest_lock(out_dir: Path, timeout_s: float = 30.0):
    out_dir.mkdir(parents=True, exist_ok=True)
    lock_path = out_dir / MANIFEST_LOCK_FILENAME
    deadline = time.monotonic() + timeout_s
    fd: int | None = None
    while True:
        try:
            fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                os.write(fd, f"pid={os.getpid()} utc={datetime.now(timezone.utc).isoformat()}\n".encode("utf-8"))
            finally:
                os.close(fd)
            break
        except OSError as exc:
            if exc.errno != errno.EEXIST:
                raise ProvenanceError(f"Cannot create manifest lock {lock_path}: {exc}") from exc
            if time.monotonic() >= deadline:
                raise ProvenanceError(
                    f"Timed out waiting for manifest lock {lock_path}; another run may be active or crashed."
                ) from exc
            time.sleep(0.05)
    try:
        yield
    finally:
        try:
            os.unlink(lock_path)
        except OSError:
            pass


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


def _build_manifest_payload(
    *,
    kind: str,
    preset_name: str,
    preset_sha256: str,
    config_sha256: str,
    engine_path: str | Path,
    model_paths: Mapping[str, str | Path] | Sequence[str | Path],
    params: dict[str, Any],
    extra: dict[str, Any] | None,
    require_clean_git: bool,
    repo_root: str | Path | None,
    allow_classical: bool,
) -> dict[str, Any]:
    git_info = git_provenance(repo_root=repo_root, require_clean=require_clean_git)
    engine_sha = sha256_file(engine_path)
    model_shas = collect_model_hashes(model_paths, allow_classical=allow_classical)
    payload: dict[str, Any] = {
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
        payload["extra"] = extra
    return payload


def _validate_existing_dir_state(
    out_dir: Path,
    new_manifest: dict[str, Any],
    *,
    allow_overwrite: bool,
    expected_removed_shards: Sequence[str | Path] | None = None,
) -> dict[str, Any] | None:
    manifest_path = out_dir / MANIFEST_FILENAME
    ignore = expected_removed_shards if allow_overwrite else None
    existing_shards = find_existing_data_shards(out_dir, ignore_paths=ignore)

    if allow_overwrite:
        if existing_shards:
            raise ProvenanceError(
                f"Refusing to overwrite {MANIFEST_FILENAME} in {out_dir} while pre-existing data shards remain "
                f"({', '.join(existing_shards[:4])}). Clear old shards first or use a fresh output directory."
            )
        return None

    if manifest_path.is_file():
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
        return existing

    if existing_shards:
        raise ProvenanceError(
            f"Refusing to adopt pre-existing unmanifested data shards in {out_dir} "
            f"(found {', '.join(existing_shards[:4])}). Use a fresh output directory so legacy/drifted "
            "shards are never stamped as compliant."
        )
    return None


def check_run_manifest_compatibility(
    output_dir: str | Path,
    *,
    kind: str,
    preset_name: str,
    preset_sha256: str,
    config_sha256: str,
    engine_path: str | Path,
    model_paths: Mapping[str, str | Path] | Sequence[str | Path],
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
    require_clean_git: bool = True,
    repo_root: str | Path | None = None,
    allow_overwrite: bool = False,
    expected_removed_shards: Sequence[str | Path] | None = None,
    allow_classical: bool = False,
) -> dict[str, Any]:
    """Validate git, inputs, existing manifest compatibility, and directory writability without mutating shards."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    new_manifest = _build_manifest_payload(
        kind=kind,
        preset_name=preset_name,
        preset_sha256=preset_sha256,
        config_sha256=config_sha256,
        engine_path=engine_path,
        model_paths=model_paths,
        params=params,
        extra=extra,
        require_clean_git=require_clean_git,
        repo_root=repo_root,
        allow_classical=allow_classical,
    )
    _validate_existing_dir_state(
        out_dir,
        new_manifest,
        allow_overwrite=allow_overwrite,
        expected_removed_shards=expected_removed_shards,
    )
    # Probe directory writability before any destructive cleanup or long engine probe
    try:
        fd, probe_name = tempfile.mkstemp(prefix=".prov_write_probe.", dir=str(out_dir))
        os.close(fd)
        os.unlink(probe_name)
    except OSError as exc:
        raise ProvenanceError(f"Output directory {out_dir} is not writable: {exc}") from exc
    return new_manifest


def write_run_manifest(
    output_dir: str | Path,
    *,
    kind: str,
    preset_name: str,
    preset_sha256: str,
    config_sha256: str,
    engine_path: str | Path,
    model_paths: Mapping[str, str | Path] | Sequence[str | Path],
    params: dict[str, Any],
    extra: dict[str, Any] | None = None,
    require_clean_git: bool = True,
    repo_root: str | Path | None = None,
    allow_overwrite: bool = False,
    allow_classical: bool = False,
) -> Path:
    out_dir = Path(output_dir)
    manifest_path = out_dir / MANIFEST_FILENAME

    new_manifest = _build_manifest_payload(
        kind=kind,
        preset_name=preset_name,
        preset_sha256=preset_sha256,
        config_sha256=config_sha256,
        engine_path=engine_path,
        model_paths=model_paths,
        params=params,
        extra=extra,
        require_clean_git=require_clean_git,
        repo_root=repo_root,
        allow_classical=allow_classical,
    )

    with _manifest_lock(out_dir):
        existing = _validate_existing_dir_state(
            out_dir,
            new_manifest,
            allow_overwrite=allow_overwrite,
            expected_removed_shards=None,
        )
        if existing is not None:
            # Preserve initial creation provenance (including any original git_dirty flag)
            new_manifest["created_at_utc"] = existing.get("created_at_utc", new_manifest["created_at_utc"])
            new_manifest["git"] = existing.get("git", new_manifest["git"])
            resume_history = list(existing.get("resume_history", []))
            resume_history.append(
                {
                    "resumed_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "git": git_provenance(repo_root=repo_root, require_clean=require_clean_git),
                }
            )
            new_manifest["resume_history"] = resume_history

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
