#!/usr/bin/env python3
"""Data pool registry validation and model-to-pool lineage tracing.

Enforces two invariants across Momoku NNUE data pipelines:
  1. Every raw MCTS/AB/teacher source used by a dataset build is registered in
     `datagen/data_registry.yaml` with an immutable `pool_id` and lifecycle status
     (`active`, `quarantined`, `deprecated`, `deleted`, or `planned`).
     Deprecated/deleted/planned pools are rejected fail-closed by default.
  2. Every trained `.bin.lz4` weight can emit a self-contained `model_lineage.json`
     card linking the model SHA-256 -> S1/S2 training configs & recipe code SHA ->
     dataset manifest/audit -> exact pool_id breakdown & shaping transforms.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from datagen.dataset_profile import load_yaml_strict
except ImportError:  # pragma: no cover
    from dataset_profile import load_yaml_strict  # type: ignore[no-redef]


DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "data_registry.yaml"
VALID_POOL_KINDS = ("mcts", "ab", "teacher")
VALID_POOL_STATUSES = ("active", "quarantined", "deprecated", "deleted", "planned")
BLOCKED_DEFAULT_STATUSES = ("deprecated", "deleted", "planned")
REQUIRED_POOL_FIELDS = (
    "kind",
    "status",
    "created_date",
    "generator",
    "nodes_or_visits",
    "opening_book",
    "draw_policy",
    "format_version",
)
REQUIRED_TEXT_FIELDS = (
    "generator",
    "nodes_or_visits",
    "opening_book",
    "draw_policy",
)
_MEASURED_STATS_UNIT_FIELDS = frozenset(
    {
        "legal_frac",
        "legal_mean_d",
        "legal_td0_mean_d",
        "legal_mean_abs_v",
        "legal_soft_draw_frac",
        "game_draw_frac",
        "row_draw_game_frac",
        "game_five_frac",
        "game_draw_score_frac",
        "game_draw_cap_frac",
    }
)
_MEASURED_STATS_NONNEG_FIELDS = frozenset({"legal_mean_ply"})
_MEASURED_STATS_STR_FIELDS = frozenset({"wld_source", "audit_scope"})
_MEASURED_STATS_ALLOWED_KEYS = (
    _MEASURED_STATS_UNIT_FIELDS
    | _MEASURED_STATS_NONNEG_FIELDS
    | _MEASURED_STATS_STR_FIELDS
    | frozenset({"ply_bands_mean_d"})
)


def _validate_measured_stats(pool_id: str, raw_ms: Any) -> dict[str, Any]:
    if not isinstance(raw_ms, Mapping):
        raise ValueError(f"Registry entry {pool_id!r} field 'measured_stats' must be a mapping, got {raw_ms!r}")
    extra = set(raw_ms.keys()) - _MEASURED_STATS_ALLOWED_KEYS
    if extra:
        raise ValueError(f"Registry entry {pool_id!r} measured_stats has unknown key(s): {sorted(extra)}")
    out: dict[str, Any] = {}
    for k, v in raw_ms.items():
        if k in _MEASURED_STATS_UNIT_FIELDS:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise ValueError(f"Registry entry {pool_id!r} measured_stats.{k} must be a finite float in [0, 1], got {v!r}")
            fv = float(v)
            if not (0.0 <= fv <= 1.0):
                raise ValueError(f"Registry entry {pool_id!r} measured_stats.{k} must be in [0, 1], got {v!r}")
            out[k] = round(fv, 5)
        elif k in _MEASURED_STATS_NONNEG_FIELDS:
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
                raise ValueError(f"Registry entry {pool_id!r} measured_stats.{k} must be a finite number >= 0, got {v!r}")
            out[k] = round(float(v), 2)
        elif k in _MEASURED_STATS_STR_FIELDS:
            if not isinstance(v, str) or not v.strip():
                raise ValueError(f"Registry entry {pool_id!r} measured_stats.{k} must be a non-empty string, got {v!r}")
            out[k] = v.strip()
        elif k == "ply_bands_mean_d":
            if not isinstance(v, Mapping) or not v:
                raise ValueError(f"Registry entry {pool_id!r} measured_stats.ply_bands_mean_d must be a non-empty mapping")
            bands_out: dict[str, float] = {}
            for bk, bv in v.items():
                if not isinstance(bk, str) or not bk.strip():
                    raise ValueError(f"Registry entry {pool_id!r} measured_stats.ply_bands_mean_d has invalid band key {bk!r}")
                if isinstance(bv, bool) or not isinstance(bv, (int, float)) or not math.isfinite(float(bv)):
                    raise ValueError(
                        f"Registry entry {pool_id!r} measured_stats.ply_bands_mean_d[{bk!r}] must be finite in [0, 1], got {bv!r}"
                    )
                fbv = float(bv)
                if not (0.0 <= fbv <= 1.0):
                    raise ValueError(
                        f"Registry entry {pool_id!r} measured_stats.ply_bands_mean_d[{bk!r}] must be in [0, 1], got {bv!r}"
                    )
                norm_bk = bk.strip()
                if norm_bk in bands_out:
                    raise ValueError(
                        f"Registry entry {pool_id!r} measured_stats.ply_bands_mean_d has duplicate normalized band key {norm_bk!r}"
                    )
                bands_out[norm_bk] = round(fbv, 5)
            out[k] = bands_out
    return out


def _format_pool_draw_summary(entry: Mapping[str, Any]) -> str:
    ms = entry.get("measured_stats")
    if not isinstance(ms, Mapping) or not ms:
        return "n/a"
    parts: list[str] = []
    if "legal_mean_d" in ms:
        parts.append(f"D={float(ms['legal_mean_d']) * 100:.1f}%")
    if "legal_td0_mean_d" in ms:
        parts.append(f"td0D={float(ms['legal_td0_mean_d']) * 100:.1f}%")
    if "row_draw_game_frac" in ms:
        parts.append(f"rD={float(ms['row_draw_game_frac']) * 100:.1f}%")
    if "game_draw_frac" in ms:
        parts.append(f"gD={float(ms['game_draw_frac']) * 100:.1f}%")
    return " ".join(parts) if parts else "n/a"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _normalize_iso_date(pool_id: str, val: Any) -> str:
    if isinstance(val, datetime):
        return val.date().isoformat()
    if isinstance(val, date):
        return val.isoformat()
    if isinstance(val, str) and val.strip():
        return val.strip()
    raise ValueError(f"Registry entry {pool_id!r} field 'created_date' must be a non-empty string or ISO date, got {val!r}")


def _strict_bool_field(pool_id: str, field: str, val: Any, *, default: bool = False) -> bool:
    if val is None:
        return default
    if type(val) is bool:
        return val
    raise ValueError(f"Registry entry {pool_id!r} field {field!r} must be a YAML boolean (true/false), got {val!r}")


def _strict_nonempty_str(pool_id: str, field: str, val: Any) -> str:
    if not isinstance(val, str) or not val.strip():
        raise ValueError(f"Registry entry {pool_id!r} field {field!r} must be a non-empty string, got {val!r}")
    return val.strip()


def _strict_optional_str(pool_id: str, field: str, val: Any) -> str:
    if not isinstance(val, str):
        raise ValueError(f"Registry entry {pool_id!r} field {field!r} must be a string (not null/non-string), got {val!r}")
    return val


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Load and strictly validate `data_registry.yaml` (JSON-serializable, strict types)."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Data registry not found: {p}")
    raw = load_yaml_strict(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Data registry {p} must be a YAML mapping")
    if raw.get("schema_version") != 1:
        raise ValueError(f"Unsupported data registry schema_version: {raw.get('schema_version')!r}")
    pools = raw.get("pools")
    if not isinstance(pools, dict) or not pools:
        raise ValueError(f"Data registry {p} must define a non-empty 'pools' mapping")

    validated_pools: dict[str, dict[str, Any]] = {}
    for pool_id, entry in pools.items():
        if not isinstance(pool_id, str) or not pool_id.strip():
            raise ValueError(f"Invalid pool_id in registry: {pool_id!r}")
        if not isinstance(entry, dict):
            raise ValueError(f"Registry entry {pool_id!r} must be a mapping")
        missing = [k for k in REQUIRED_POOL_FIELDS if k not in entry]
        if missing:
            raise ValueError(f"Registry entry {pool_id!r} missing required fields: {missing}")
        kind = entry["kind"]
        if kind not in VALID_POOL_KINDS:
            raise ValueError(f"Registry entry {pool_id!r} has invalid kind {kind!r} (valid: {VALID_POOL_KINDS})")
        status = entry["status"]
        if status not in VALID_POOL_STATUSES:
            raise ValueError(
                f"Registry entry {pool_id!r} has invalid status {status!r} (valid: {VALID_POOL_STATUSES})"
            )
        fmt_ver = entry["format_version"]
        if type(fmt_ver) is not int or fmt_ver < 1:
            raise ValueError(f"Registry entry {pool_id!r} format_version must be integer >= 1, got {fmt_ver!r}")

        norm = dict(entry)
        norm["created_date"] = _normalize_iso_date(pool_id, entry["created_date"])
        for tf in REQUIRED_TEXT_FIELDS:
            norm[tf] = _strict_nonempty_str(pool_id, tf, entry[tf])
        if "mainline" in entry:
            norm["mainline"] = _strict_bool_field(pool_id, "mainline", entry["mainline"])
        else:
            norm["mainline"] = False
        if "defect_reason" in entry:
            norm["defect_reason"] = _strict_optional_str(pool_id, "defect_reason", entry["defect_reason"])
        else:
            norm["defect_reason"] = ""
        if status in ("deprecated", "quarantined") and not norm["defect_reason"].strip():
            raise ValueError(
                f"Registry entry {pool_id!r} with status={status!r} must provide a non-empty string 'defect_reason'"
            )
        if "rows_raw" in entry and entry["rows_raw"] is not None:
            if type(entry["rows_raw"]) is not int or entry["rows_raw"] < 0:
                raise ValueError(f"Registry entry {pool_id!r} rows_raw must be a non-negative integer, got {entry['rows_raw']!r}")
        if "measured_stats" in entry and entry["measured_stats"] is not None:
            norm["measured_stats"] = _validate_measured_stats(pool_id, entry["measured_stats"])
        # Fail fast if any extra field contains a non-JSON-serializable YAML object (e.g., raw date/datetime/bytes)
        try:
            json.dumps(norm)
        except TypeError as exc:
            raise ValueError(f"Registry entry {pool_id!r} contains non-JSON-serializable value: {exc}") from exc
        validated_pools[pool_id] = norm

    return {
        "schema_version": 1,
        "registry_path": str(p.resolve()),
        "registry_sha256": sha256_file(p),
        "pools": validated_pools,
    }


def validate_sources_against_registry(
    *,
    mcts_sources: Sequence[Mapping[str, Any]],
    ab_sources: Sequence[Mapping[str, Any]],
    registry: Mapping[str, Any],
    teacher_sources: Sequence[Mapping[str, Any]] = (),
    allow_deprecated: bool = False,
    allow_quarantined: bool = True,
    min_ab_record_version: int = 1,
) -> dict[str, Any]:
    """Validate raw MCTS/AB/teacher sources against the loaded registry (fail-closed).

    Returns a resolved `pool_lineage` payload suitable for embedding in `manifest.json`.
    """
    pools: Mapping[str, Mapping[str, Any]] = registry["pools"]
    resolved_mcts: dict[str, dict[str, Any]] = {}
    resolved_ab: dict[str, dict[str, Any]] = {}
    resolved_teacher: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    def _check_group(
        sources: Sequence[Mapping[str, Any]],
        expected_kind: str,
        target: dict[str, dict[str, Any]],
    ) -> None:
        for src in sources:
            raw_name = src.get("name", "")
            name = raw_name.strip() if isinstance(raw_name, str) else ""
            if not name:
                errors.append(f"{expected_kind.upper()} source has blank/non-string 'name' ({raw_name!r}).")
                continue
            if name in target:
                errors.append(
                    f"Duplicate {expected_kind.upper()} source name {name!r} would overwrite lineage provenance."
                )
                continue
            raw_pid = src.get("pool_id", "")
            pool_id = raw_pid.strip() if isinstance(raw_pid, str) else ""
            if not pool_id:
                errors.append(
                    f"{expected_kind.upper()} source {name!r} is missing required 'pool_id' "
                    f"(registry enforcement is enabled)."
                )
                continue
            if pool_id not in pools:
                errors.append(
                    f"{expected_kind.upper()} source {name!r} references unregistered pool_id {pool_id!r}."
                )
                continue
            entry = pools[pool_id]
            if entry["kind"] != expected_kind:
                errors.append(
                    f"{expected_kind.upper()} source {name!r} references pool_id {pool_id!r} "
                    f"of mismatched kind {entry['kind']!r}."
                )
                continue
            status = entry["status"]
            if status in BLOCKED_DEFAULT_STATUSES:
                if status == "deprecated" and allow_deprecated:
                    pass
                else:
                    reason = entry.get("defect_reason") or entry.get("notes") or ""
                    errors.append(
                        f"Refusing {expected_kind.upper()} source {name!r} (pool_id={pool_id!r}, "
                        f"status={status!r}): {reason}"
                    )
                    continue
            if status == "quarantined" and not allow_quarantined:
                reason = entry.get("defect_reason") or entry.get("notes") or ""
                errors.append(
                    f"Refusing quarantined {expected_kind.upper()} source {name!r} (pool_id={pool_id!r}, "
                    f"allow_quarantined_pools=false): {reason}"
                )
                continue
            if expected_kind == "ab" and int(entry["format_version"]) < int(min_ab_record_version):
                errors.append(
                    f"Refusing AB source {name!r} (pool_id={pool_id!r}) with format_version="
                    f"{entry['format_version']} < min_ab_record_version={min_ab_record_version}."
                )
                continue
            target[name] = {
                "pool_id": pool_id,
                "kind": entry["kind"],
                "status": status,
                "mainline": bool(entry.get("mainline", False)),
                "created_date": entry["created_date"],
                "generator": entry["generator"],
                "weights": entry.get("weights", entry.get("model_sha256", "")),
                "nodes_or_visits": entry["nodes_or_visits"],
                "opening_book": entry["opening_book"],
                "draw_policy": entry["draw_policy"],
                "format_version": int(entry["format_version"]),
                "defect_reason": entry.get("defect_reason", ""),
                "measured_stats": entry.get("measured_stats"),
            }

    _check_group(mcts_sources, "mcts", resolved_mcts)
    _check_group(ab_sources, "ab", resolved_ab)
    _check_group(teacher_sources, "teacher", resolved_teacher)
    if errors:
        raise ValueError("Data registry validation FAILED:\n  - " + "\n  - ".join(errors))

    return {
        "schema_version": 1,
        "registry_sha256": registry["registry_sha256"],
        "allow_deprecated_pools": bool(allow_deprecated),
        "allow_quarantined_pools": bool(allow_quarantined),
        "min_ab_record_version": int(min_ab_record_version),
        "mcts_pools": resolved_mcts,
        "ab_pools": resolved_ab,
        "teacher_pools": resolved_teacher,
    }


def _git_rev(repo_dir: Path) -> str:
    try:
        out = subprocess.check_output(
            ["git", "-C", str(repo_dir), "rev-parse", "--short=12", "HEAD"],
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _load_recipe_provenance(
    model_path: Path,
    s1_config_path: str | Path | None,
    recipe_path: str | Path | None,
) -> dict[str, Any]:
    candidates: list[Path] = []
    if recipe_path:
        rp = Path(recipe_path)
        if not rp.is_file():
            raise FileNotFoundError(f"Training recipe.json not found: {rp}")
        candidates.append(rp)
    else:
        for base in (model_path.parent, Path(s1_config_path).parent if s1_config_path else None):
            if base is not None:
                p = base / "recipe.json"
                if p.is_file():
                    candidates.append(p)
    for cand in candidates:
        rec = json.loads(cand.read_text(encoding="utf-8"))
        if isinstance(rec, dict):
            return {
                "recipe_path": str(cand.name),
                "recipe_sha256": sha256_file(cand),
                "training_git_rev": str(rec.get("git_rev") or "unknown"),
                "training_code_sha256": rec.get("code_sha256"),
            }
    return {
        "recipe_path": None,
        "recipe_sha256": None,
        "training_git_rev": "unknown",
        "training_code_sha256": None,
    }


def build_model_lineage(
    *,
    model_path: str | Path,
    dataset_dir: str | Path,
    model_label: str = "",
    s1_config_path: str | Path | None = None,
    s2_config_path: str | Path | None = None,
    recipe_path: str | Path | None = None,
    training_git_rev: str | None = None,
    extra_transforms: Mapping[str, Any] | None = None,
    repo_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Assemble a self-contained `model_lineage.json` card for a trained `.bin.lz4` weight."""
    mp = Path(model_path)
    ds = Path(dataset_dir)
    manifest_p = ds / "manifest.json"
    audit_p = ds / "audit.json"
    if not mp.is_file():
        raise FileNotFoundError(f"Model file not found: {mp}")
    if not manifest_p.is_file():
        raise FileNotFoundError(f"Dataset manifest.json not found: {manifest_p}")

    manifest = json.loads(manifest_p.read_text(encoding="utf-8"))
    audit = json.loads(audit_p.read_text(encoding="utf-8")) if audit_p.is_file() else None

    m_bid = str(manifest.get("build_id") or "")
    m_rows = int(manifest.get("total_written") or 0)
    audit_verified = False
    audit_pass: bool | None = None
    if audit is not None:
        a_bid = str(audit.get("build_id") or "")
        a_rows = int(audit.get("total_rows") or 0)
        if m_bid and a_bid and m_bid != a_bid:
            raise ValueError(
                f"Dataset manifest.json build_id ({m_bid!r}) does not match audit.json build_id ({a_bid!r}) in {ds}"
            )
        if m_rows > 0 and a_rows > 0 and m_rows != a_rows:
            raise ValueError(
                f"Dataset manifest.json total_written ({m_rows}) does not match audit.json total_rows ({a_rows}) in {ds}"
            )
        if m_bid and a_bid and m_bid == a_bid and (m_rows == 0 or a_rows == 0 or m_rows == a_rows):
            audit_verified = True
            audit_pass = bool(audit.get("pass", False))
        else:
            # Legacy manifest/audit lacking shared build_id cannot be cryptographically paired.
            audit_verified = False
            audit_pass = None
    else:
        audit_verified = False
        audit_pass = None

    s1_cfg = load_yaml_strict(Path(s1_config_path).read_text(encoding="utf-8")) if s1_config_path else None
    s2_cfg = load_yaml_strict(Path(s2_config_path).read_text(encoding="utf-8")) if s2_config_path else None

    cfg = manifest.get("config", {})
    mcts_kept = manifest.get("mcts", {}).get("per_source_kept", {})
    ab_kept = manifest.get("ab", {}).get("per_source_kept", {})
    total_written = m_rows or int((audit or {}).get("total_rows") or 0)

    def _summarize_stage(sc: Any) -> dict[str, Any] | None:
        if not isinstance(sc, dict):
            return None
        la = sc.get("loss_args") or {}
        ma = sc.get("model_args") or {}
        return {
            "model_type": sc.get("model_type"),
            "iterations": sc.get("iterations"),
            "batch_size": sc.get("batch_size"),
            "learning_rate": sc.get("learning_rate"),
            "lr_scheduler_type": sc.get("lr_scheduler_type"),
            "ema_decay": sc.get("ema_decay"),
            "loss_type": sc.get("loss_type"),
            "value_policy_ratio": la.get("value_policy_ratio"),
            "policy_reg_lambda": la.get("policy_reg_lambda"),
            "policy_reg_mode": la.get("policy_reg_mode", "batch"),
            "value_direction_lambda": la.get("value_direction_lambda", 0.0),
            "value_direction_min_decisive": la.get("value_direction_min_decisive", 0.25),
            "rotation_trick": ma.get("rotation_trick"),
            "vq_ema_decay": ma.get("ema_decay"),
            "random_seed": sc.get("random_seed"),
        }

    def _source_shares(kept: Mapping[str, Any], pool_meta: Mapping[str, Any]) -> list[dict[str, Any]]:
        denom = max(sum(int(v) for v in kept.values()), 1)
        rows_out = []
        for src_name, cnt in sorted(kept.items(), key=lambda kv: -int(kv[1])):
            pm = pool_meta.get(src_name, {})
            rows_out.append(
                {
                    "source_name": src_name,
                    "pool_id": pm.get("pool_id", "UNREGISTERED"),
                    "status": pm.get("status", "unregistered"),
                    "rows": int(cnt),
                    "half_pct": round(100.0 * int(cnt) / denom, 2),
                    "total_pct": round(100.0 * int(cnt) / max(total_written, 1), 2),
                    "generator": pm.get("generator", ""),
                    "nodes_or_visits": pm.get("nodes_or_visits", ""),
                    "opening_book": pm.get("opening_book", ""),
                    "draw_policy": pm.get("draw_policy", ""),
                    "format_version": pm.get("format_version"),
                    "measured_stats": pm.get("measured_stats"),
                }
            )
        return rows_out

    pool_lineage = manifest.get("pool_lineage") or {}
    recipe_prov = _load_recipe_provenance(mp, s1_config_path, recipe_path)
    resolved_train_rev = (
        training_git_rev.strip()
        if isinstance(training_git_rev, str) and training_git_rev.strip()
        else recipe_prov["training_git_rev"]
    )
    tool_git_rev = _git_rev(Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[1])

    teacher_pools_out = [
        {
            "source_name": src_name,
            "pool_id": pm.get("pool_id", "UNREGISTERED"),
            "status": pm.get("status", "unregistered"),
            "generator": pm.get("generator", ""),
            "nodes_or_visits": pm.get("nodes_or_visits", ""),
        }
        for src_name, pm in sorted((pool_lineage.get("teacher_pools") or {}).items())
    ]

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "lineage_tool_git_rev": tool_git_rev,
        "training_git_rev": resolved_train_rev,
        "training_code_sha256": recipe_prov["training_code_sha256"],
        "training_recipe_sha256": recipe_prov["recipe_sha256"],
        "model": {
            "label": model_label or mp.parent.name,
            "filename": mp.name,
            "size_bytes": mp.stat().st_size,
            "sha256": sha256_file(mp),
        },
        "training": {
            "stage1": _summarize_stage(s1_cfg),
            "stage2": _summarize_stage(s2_cfg),
        },
        "dataset": {
            "name": ds.name,
            "build_id": m_bid,
            "manifest_sha256": sha256_file(manifest_p),
            "audit_sha256": sha256_file(audit_p) if audit_p.is_file() else None,
            "audit_verified": audit_verified,
            "audit_pass": audit_pass,
            "total_rows": total_written,
            "mcts_unique": manifest.get("mcts", {}).get("unique_boards"),
            "ab_unique": manifest.get("ab", {}).get("unique_boards"),
            "mean_wld": manifest.get("mean_wld") or (audit or {}).get("mean_wld"),
            "mcts_raw_mean_wld": manifest.get("mcts", {}).get("raw_mean_wld"),
            "mcts_blended_mean_wld": manifest.get("mcts", {}).get("blended_mean_wld"),
            "ab_raw_mean_wld": manifest.get("ab", {}).get("raw_mean_wld"),
            "ab_blended_mean_wld": manifest.get("ab", {}).get("blended_mean_wld"),
            "transforms": {
                "kd_alpha": cfg.get("kd_alpha"),
                "mcts_val_kd_alpha": cfg.get("mcts_val_kd_alpha"),
                "mcts_pol_kd_alpha": cfg.get("mcts_pol_kd_alpha"),
                "mcts_pol_late_temp": cfg.get("mcts_pol_late_temp"),
                "mcts_td0_weight": cfg.get("mcts_td0_weight", 0.0),
                "ab_val_kd_alpha": cfg.get("ab_val_kd_alpha"),
                "ab_wm_kd_alpha": cfg.get("ab_wm_kd_alpha"),
                "ab_aux_val_weight": cfg.get("ab_aux_val_weight", 0.0),
                "ab_aux_pol_weight": cfg.get("ab_aux_pol_weight", 0.0),
                "ab_td0_weight": cfg.get("ab_td0_weight", 0.0),
                "ab_bestmove_policy_weight": cfg.get("ab_bestmove_policy_weight", 0.0),
                "ab_policy_temp": cfg.get("ab_policy_temp"),
                "ab_bd_policy": cfg.get("ab_bd_policy"),
                "ab_draw_cap_policy": cfg.get("ab_draw_cap_policy"),
                "mcts_draw_keep_prob": cfg.get("mcts_draw_keep_prob"),
                "ab_draw_keep_prob": cfg.get("ab_draw_keep_prob"),
                "mcts_parity_policy": cfg.get("mcts_parity_policy"),
                "ply_ge55_frac": cfg.get("ply_ge55_frac"),
                "extra": dict(extra_transforms or {}),
            },
            "registry_sha256": pool_lineage.get("registry_sha256"),
            "mcts_sources": _source_shares(mcts_kept, pool_lineage.get("mcts_pools") or {}),
            "ab_sources": _source_shares(ab_kept, pool_lineage.get("ab_pools") or {}),
            "teacher_sources": teacher_pools_out,
        },
    }


def check_build_yaml_config(
    config_path: str | Path,
    *,
    registry_override: str | None = None,
    allow_deprecated_override: bool | None = None,
    allow_quarantined_override: bool | None = None,
    min_ab_version_override: int | None = None,
) -> dict[str, Any]:
    """Validate a `build_dataset.py` YAML config using the exact same policy rules as `build_dataset.py`."""
    raw = load_yaml_strict(Path(config_path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Build config {config_path} must be a YAML mapping")

    reg_path_str = registry_override if registry_override is not None else str(raw.get("registry_path") or "").strip()
    if not reg_path_str:
        reg_path_str = str(DEFAULT_REGISTRY_PATH)
    reg = load_registry(reg_path_str)

    if allow_deprecated_override is not None:
        allow_deprecated = allow_deprecated_override
    else:
        val = raw.get("allow_deprecated_pools", False)
        if type(val) is not bool:
            raise ValueError(f"allow_deprecated_pools must be a boolean, got {val!r}")
        allow_deprecated = val

    if allow_quarantined_override is not None:
        allow_quarantined = allow_quarantined_override
    else:
        val = raw.get("allow_quarantined_pools", True)
        if type(val) is not bool:
            raise ValueError(f"allow_quarantined_pools must be a boolean, got {val!r}")
        allow_quarantined = val

    if min_ab_version_override is not None:
        min_ab_ver = min_ab_version_override
    else:
        val = raw.get("min_ab_record_version", 1)
        if type(val) is not int or val < 1:
            raise ValueError(f"min_ab_record_version must be integer >= 1, got {val!r}")
        min_ab_ver = val

    total_rows = raw.get("total_rows", 15_000_000)
    if type(total_rows) is not int or total_rows < 0:
        raise ValueError(f"total_rows must be non-negative int, got {total_rows!r}")
    if "mcts_rows" in raw and "ab_rows" in raw:
        mcts_rows = raw["mcts_rows"]
        ab_rows = raw["ab_rows"]
    elif "mcts_rows" in raw:
        mcts_rows = raw["mcts_rows"]
        ab_rows = max(0, total_rows - int(mcts_rows)) if type(mcts_rows) is int else -1
    elif "ab_rows" in raw:
        ab_rows = raw["ab_rows"]
        mcts_rows = max(0, total_rows - int(ab_rows)) if type(ab_rows) is int else -1
    else:
        mcts_rows = total_rows // 2
        ab_rows = total_rows - mcts_rows
    if type(mcts_rows) is not int or mcts_rows < 0:
        raise ValueError(f"mcts_rows must be non-negative int, got {mcts_rows!r}")
    if type(ab_rows) is not int or ab_rows < 0:
        raise ValueError(f"ab_rows must be non-negative int, got {ab_rows!r}")

    mcts_sources = (raw.get("raw_mcts_sources") or []) if mcts_rows > 0 else []
    ab_sources = (raw.get("raw_ab_sources") or []) if ab_rows > 0 else []
    teacher_sources = raw.get("teacher_sources") or []

    return validate_sources_against_registry(
        mcts_sources=mcts_sources,
        ab_sources=ab_sources,
        teacher_sources=teacher_sources,
        registry=reg,
        allow_deprecated=allow_deprecated,
        allow_quarantined=allow_quarantined,
        min_ab_record_version=min_ab_ver,
    )


def format_lineage_trace(payload: Mapping[str, Any]) -> str:
    """Format a `model_lineage.json` or `manifest.json` into a concise readable trace."""
    lines: list[str] = []
    if "model" in payload and "dataset" in payload:
        m = payload["model"]
        ds = payload["dataset"]
        tr = payload.get("training", {})
        lines.append(f"Model:   {m.get('label')} ({m.get('filename')}, sha256={str(m.get('sha256',''))[:16]})")
        lines.append(
            f"Code:    training_git_rev={payload.get('training_git_rev', 'unknown')} "
            f"| code_sha256={payload.get('training_code_sha256') or 'none'} "
            f"| tool_git_rev={payload.get('lineage_tool_git_rev', payload.get('infra_git_rev', 'unknown'))} "
            f"| generated={payload.get('generated_at_utc')}"
        )
        for st_name in ("stage1", "stage2"):
            st = tr.get(st_name)
            if isinstance(st, dict):
                lines.append(
                    f"  {st_name}: {st.get('model_type')} iters={st.get('iterations')} bs={st.get('batch_size')} "
                    f"lr={st.get('learning_rate')} sched={st.get('lr_scheduler_type')} ema={st.get('ema_decay')} "
                    f"vpr={st.get('value_policy_ratio')} reg={st.get('policy_reg_lambda')}({st.get('policy_reg_mode')})"
                )
        lines.append(
            f"Dataset: {ds.get('name')} (build_id={ds.get('build_id')}, rows={ds.get('total_rows'):,}, "
            f"audit_verified={ds.get('audit_verified')}, audit_pass={ds.get('audit_pass')}, "
            f"mcts_uniq={ds.get('mcts_unique')}, ab_uniq={ds.get('ab_unique')})"
        )
        if ds.get("mcts_blended_mean_wld") or ds.get("ab_blended_mean_wld"):
            lines.append(
                f"  half_wld: global={ds.get('mean_wld')} | "
                f"mcts_raw={ds.get('mcts_raw_mean_wld')} mcts_blend={ds.get('mcts_blended_mean_wld')} | "
                f"ab_raw={ds.get('ab_raw_mean_wld')} ab_blend={ds.get('ab_blended_mean_wld')}"
            )
        tf = ds.get("transforms", {})
        lines.append(
            f"  transforms: kd={tf.get('kd_alpha')} mcts_T={tf.get('mcts_pol_late_temp')} "
            f"ab_T={tf.get('ab_policy_temp')} bd={tf.get('ab_bd_policy')} draw_cap={tf.get('ab_draw_cap_policy')} "
            f"ge55={tf.get('ply_ge55_frac')} extra={tf.get('extra') or {}}"
        )
        for grp, key in (("MCTS Sources", "mcts_sources"), ("AB Sources", "ab_sources")):
            lines.append(f"  {grp}:")
            for s in ds.get(key) or []:
                lines.append(
                    f"    - {s['source_name']} [{s['pool_id']} | {s['status']}]: "
                    f"{s['rows']:,} ({s['half_pct']:.1f}% half / {s['total_pct']:.1f}% total) "
                    f"| {s.get('nodes_or_visits','')} | {s.get('opening_book','')}"
                )
        if ds.get("teacher_sources"):
            lines.append("  Teacher Sources:")
            for t in ds["teacher_sources"]:
                lines.append(
                    f"    - {t['source_name']} [{t['pool_id']} | {t['status']}]: "
                    f"{t.get('nodes_or_visits','')} | {t.get('generator','')}"
                )
    else:
        lines.append(
            f"Dataset Manifest: build_id={payload.get('build_id')} | total_written={payload.get('total_written')} "
            f"| audit_pass={payload.get('audit_pass')}"
        )
        pl = payload.get("pool_lineage") or {}
        for grp, m_key, p_key in (("MCTS", "mcts", "mcts_pools"), ("AB", "ab", "ab_pools")):
            kept = (payload.get(m_key) or {}).get("per_source_kept") or {}
            pmeta = pl.get(p_key) or {}
            lines.append(f"  {grp} Sources:")
            for src_name, cnt in sorted(kept.items(), key=lambda kv: -int(kv[1])):
                pm = pmeta.get(src_name, {})
                lines.append(
                    f"    - {src_name} [{pm.get('pool_id', 'UNREGISTERED')} | {pm.get('status', 'unregistered')}]: "
                    f"{int(cnt):,} rows | {pm.get('opening_book', '')}"
                )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Momoku Data Registry & Model Lineage CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list-pools", help="List all registered data pools and their status")
    p_list.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))

    p_chk = sub.add_parser("check-config", help="Validate a build_dataset YAML config against the registry")
    p_chk.add_argument("--config", required=True)
    p_chk.add_argument("--registry", default=None, help="Override registry_path from YAML")
    p_chk.add_argument("--allow-deprecated", action="store_true", default=None)
    grp_q = p_chk.add_mutually_exclusive_group()
    grp_q.add_argument("--allow-quarantined", dest="allow_quarantined", action="store_true", default=None)
    grp_q.add_argument("--no-quarantined", dest="allow_quarantined", action="store_false")
    p_chk.add_argument("--min-ab-version", type=int, default=None)

    p_rec = sub.add_parser("record-model", help="Generate model_lineage.json linking model -> training -> dataset -> pools")
    p_rec.add_argument("--model", required=True)
    p_rec.add_argument("--dataset-dir", required=True)
    p_rec.add_argument("--label", default="")
    p_rec.add_argument("--s1-config", default="")
    p_rec.add_argument("--s2-config", default="")
    p_rec.add_argument("--recipe", default="", help="Optional path to training recipe.json for code_sha256 / git_rev")
    p_rec.add_argument("--training-git-rev", default="", help="Explicit training git revision (overrides recipe.json)")
    p_rec.add_argument("--extra-json", default="{}")
    p_rec.add_argument("--output", required=True)

    p_tr = sub.add_parser("trace", help="Print full lineage trace from model_lineage.json or manifest.json")
    p_tr.add_argument("path")

    args = ap.parse_args(argv)
    if args.cmd == "list-pools":
        reg = load_registry(args.registry)
        for pid, e in reg["pools"].items():
            ml = " [MAINLINE]" if e.get("mainline") else ""
            draw_s = _format_pool_draw_summary(e)
            print(
                f"{pid:24s} | {e['kind']:7s} | {e['status']:11s}{ml:11s} | v{e['format_version']} | "
                f"{e['created_date']} | {e.get('rows_raw', 0):>10,} | {draw_s:21s} | {e['opening_book']}"
            )
        return 0

    if args.cmd == "check-config":
        res = check_build_yaml_config(
            args.config,
            registry_override=args.registry,
            allow_deprecated_override=args.allow_deprecated,
            allow_quarantined_override=args.allow_quarantined,
            min_ab_version_override=args.min_ab_version,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return 0

    if args.cmd == "record-model":
        extra = json.loads(args.extra_json) if args.extra_json else {}
        payload = build_model_lineage(
            model_path=args.model,
            dataset_dir=args.dataset_dir,
            model_label=args.label,
            s1_config_path=args.s1_config or None,
            s2_config_path=args.s2_config or None,
            recipe_path=args.recipe or None,
            training_git_rev=args.training_git_rev or None,
            extra_transforms=extra,
        )
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(format_lineage_trace(payload))
        return 0

    if args.cmd == "trace":
        payload = json.loads(Path(args.path).read_text(encoding="utf-8"))
        print(format_lineage_trace(payload))
        return 0

    return 2


if __name__ == "__main__":
    sys.exit(main())
