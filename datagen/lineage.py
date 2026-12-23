#!/usr/bin/env python3
"""Immutable Data Pool Registry validation and end-to-end Model Lineage tracing.

Provides:
  1. Strict loading & schema validation of `datagen/data_registry.yaml`.
  2. Fail-closed validation of dataset build configs against the registry (blocking
     `deprecated`, `deleted`, and `planned` pools by default, and optionally `quarantined`).
  3. End-to-end `model_lineage.json` generation linking:
       model.bin.lz4 (sha256) -> training configs & git rev -> dataset audit/manifest &
       transforms -> exact raw pool_ids, row shares, generator/opening/draw specs.
  4. Human-readable `trace` CLI to inspect any `model_lineage.json` or `manifest.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

try:
    from datagen.dataset_profile import load_yaml_strict
except ImportError:  # pragma: no cover
    from dataset_profile import load_yaml_strict  # type: ignore[no-redef]


VALID_POOL_KINDS: tuple[str, ...] = ("mcts", "ab", "teacher")
VALID_POOL_STATUSES: tuple[str, ...] = ("active", "quarantined", "deprecated", "deleted", "planned")
BLOCKED_DEFAULT_STATUSES: tuple[str, ...] = ("deprecated", "deleted", "planned")
REQUIRED_POOL_FIELDS: tuple[str, ...] = (
    "kind",
    "status",
    "created_date",
    "logical_dir",
    "generator",
    "nodes_or_visits",
    "opening_book",
    "draw_policy",
    "format_version",
)

DEFAULT_REGISTRY_PATH = Path(__file__).resolve().parent / "data_registry.yaml"


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"File not found for sha256: {p}")
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_registry(path: str | Path = DEFAULT_REGISTRY_PATH) -> dict[str, Any]:
    """Load and strictly validate `data_registry.yaml`."""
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
        if status in ("deprecated", "quarantined") and not str(entry.get("defect_reason", "")).strip():
            raise ValueError(
                f"Registry entry {pool_id!r} with status={status!r} must provide a non-empty 'defect_reason'"
            )
        validated_pools[pool_id] = dict(entry)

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
    allow_deprecated: bool = False,
    allow_quarantined: bool = True,
    min_ab_record_version: int = 1,
) -> dict[str, Any]:
    """Validate raw MCTS/AB sources against the loaded registry (fail-closed).

    Returns a resolved `pool_lineage` payload suitable for embedding in `manifest.json`.
    """
    pools: Mapping[str, Mapping[str, Any]] = registry["pools"]
    resolved_mcts: dict[str, dict[str, Any]] = {}
    resolved_ab: dict[str, dict[str, Any]] = {}
    errors: list[str] = []

    def _check_group(
        sources: Sequence[Mapping[str, Any]],
        expected_kind: str,
        target: dict[str, dict[str, Any]],
    ) -> None:
        for src in sources:
            name = str(src.get("name", ""))
            pool_id = str(src.get("pool_id", "")).strip()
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
            }

    _check_group(mcts_sources, "mcts", resolved_mcts)
    _check_group(ab_sources, "ab", resolved_ab)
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


def build_model_lineage(
    *,
    model_path: str | Path,
    dataset_dir: str | Path,
    model_label: str = "",
    s1_config_path: str | Path | None = None,
    s2_config_path: str | Path | None = None,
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

    s1_cfg = load_yaml_strict(Path(s1_config_path).read_text(encoding="utf-8")) if s1_config_path else None
    s2_cfg = load_yaml_strict(Path(s2_config_path).read_text(encoding="utf-8")) if s2_config_path else None

    cfg = manifest.get("config", {})
    mcts_kept = manifest.get("mcts", {}).get("per_source_kept", {})
    ab_kept = manifest.get("ab", {}).get("per_source_kept", {})
    total_written = int(manifest.get("total_written") or (audit or {}).get("total_rows") or 0)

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
                }
            )
        return rows_out

    pool_lineage = manifest.get("pool_lineage") or {}
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "infra_git_rev": _git_rev(Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[1]),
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
            "build_id": manifest.get("build_id", ""),
            "manifest_sha256": sha256_file(manifest_p),
            "audit_sha256": sha256_file(audit_p) if audit_p.is_file() else None,
            "audit_pass": bool((audit or {}).get("pass", manifest.get("audit_pass", False))),
            "total_rows": total_written,
            "mcts_unique": manifest.get("mcts", {}).get("unique_boards"),
            "ab_unique": manifest.get("ab", {}).get("unique_boards"),
            "mean_wld": manifest.get("mean_wld") or (audit or {}).get("mean_wld"),
            "transforms": {
                "kd_alpha": cfg.get("kd_alpha"),
                "mcts_val_kd_alpha": cfg.get("mcts_val_kd_alpha"),
                "mcts_pol_kd_alpha": cfg.get("mcts_pol_kd_alpha"),
                "mcts_pol_late_temp": cfg.get("mcts_pol_late_temp"),
                "ab_val_kd_alpha": cfg.get("ab_val_kd_alpha"),
                "ab_wm_kd_alpha": cfg.get("ab_wm_kd_alpha"),
                "ab_policy_temp": cfg.get("ab_policy_temp"),
                "ab_bd_policy": cfg.get("ab_bd_policy"),
                "ab_draw_cap_policy": cfg.get("ab_draw_cap_policy"),
                "ply_ge55_frac": cfg.get("ply_ge55_frac"),
                "extra": dict(extra_transforms or {}),
            },
            "registry_sha256": pool_lineage.get("registry_sha256"),
            "mcts_sources": _source_shares(mcts_kept, pool_lineage.get("mcts_pools") or {}),
            "ab_sources": _source_shares(ab_kept, pool_lineage.get("ab_pools") or {}),
        },
    }


def format_lineage_trace(payload: Mapping[str, Any]) -> str:
    """Format a `model_lineage.json` or `manifest.json` into a concise readable trace."""
    lines: list[str] = []
    if "model" in payload and "dataset" in payload:
        m = payload["model"]
        ds = payload["dataset"]
        tr = payload.get("training", {})
        lines.append(f"Model:   {m.get('label')} ({m.get('filename')}, sha256={str(m.get('sha256',''))[:16]})")
        lines.append(f"Infra:   git_rev={payload.get('infra_git_rev')} | generated={payload.get('generated_at_utc')}")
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
            f"audit_pass={ds.get('audit_pass')}, mcts_uniq={ds.get('mcts_unique')}, ab_uniq={ds.get('ab_unique')})"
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
    else:
        # Dataset manifest.json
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
    p_chk.add_argument("--registry", default=str(DEFAULT_REGISTRY_PATH))
    p_chk.add_argument("--allow-deprecated", action="store_true")
    p_chk.add_argument("--no-quarantined", action="store_true")
    p_chk.add_argument("--min-ab-version", type=int, default=2)

    p_rec = sub.add_parser("record-model", help="Generate model_lineage.json linking model -> training -> dataset -> pools")
    p_rec.add_argument("--model", required=True)
    p_rec.add_argument("--dataset-dir", required=True)
    p_rec.add_argument("--label", default="")
    p_rec.add_argument("--s1-config", default="")
    p_rec.add_argument("--s2-config", default="")
    p_rec.add_argument("--extra-json", default="{}")
    p_rec.add_argument("--output", required=True)

    p_tr = sub.add_parser("trace", help="Print full lineage trace from model_lineage.json or manifest.json")
    p_tr.add_argument("path")

    args = ap.parse_args(argv)
    if args.cmd == "list-pools":
        reg = load_registry(args.registry)
        for pid, e in reg["pools"].items():
            ml = " [MAINLINE]" if e.get("mainline") else ""
            print(
                f"{pid:22s} | {e['kind']:7s} | {e['status']:11s}{ml:11s} | v{e['format_version']} | "
                f"{e['created_date']} | {e.get('rows_raw', 0):>10,} | {e['opening_book']}"
            )
        return 0

    if args.cmd == "check-config":
        reg = load_registry(args.registry)
        raw = load_yaml_strict(Path(args.config).read_text(encoding="utf-8"))
        res = validate_sources_against_registry(
            mcts_sources=raw.get("raw_mcts_sources") or [],
            ab_sources=raw.get("raw_ab_sources") or [],
            registry=reg,
            allow_deprecated=args.allow_deprecated,
            allow_quarantined=not args.no_quarantined,
            min_ab_record_version=args.min_ab_version,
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
