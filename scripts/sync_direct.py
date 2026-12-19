#!/usr/bin/env python3
"""Fail-closed direct SSH dataset sync with full SHA-256 verification and anti-relay guards.

Transfers an audited dataset directory (`audit.json` + flat `.npz` shards + optional `manifest.json`)
directly between two compute hosts (e.g., datagen host -> training GPU host) over a single
multiplexed SSH connection (`ControlMaster=auto`).

Hard safety invariants:
1. Pre-transfer local audit: refuses to send any directory without a passing `audit.json`,
   complete `shard_sha256s`, zero nested/extra/missing `.npz` shards, and matching local SHA-256s.
2. Anti-relay / anti-traffic-burn guard: inspects `ssh -G` BEFORE opening any connection and fails
   closed if `ProxyJump` or `ProxyCommand` is configured, if resolved `hostname` is loopback
   (`localhost`/`127.x`/`::1`), or if either the raw host or resolved `hostname` matches
   `--forbid-host` / `MOMOKU_SYNC_FORBID_HOSTS` (preventing accidental traffic through metered
   coordinator/bastion relays). Every SSH call also forces `-o ProxyJump=none -o ProxyCommand=none
   -o ClearAllForwardings=yes -o BatchMode=yes`.
3. Content-addressed incremental sync & atomic publish: queries remote `.npz` SHA-256 digests first,
   streams only missing/mismatched shards into `<dest_dir>/.sync_stage_<id>`, verifies remote
   SHA-256 BEFORE atomically replacing into `<dest_dir>`, publishes `audit.json`/`manifest.json`
   LAST, and runs a final independent remote SHA-256 audit confirming zero missing/extra/nested
   shards.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from typing import Any, Mapping, Sequence
import uuid


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class DirectSyncError(RuntimeError):
    """Raised when any pre-transfer audit, anti-relay guard, or remote SHA-256 check fails."""


_SAFE_SHARD_RE = re.compile(r"^[A-Za-z0-9._-]+\.npz$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _parse_forbid_hosts(cli_hosts: Sequence[str] | None, env_val: str | None = None) -> set[str]:
    out: set[str] = set()
    raw_items: list[str] = list(cli_hosts or [])
    if env_val:
        raw_items.extend(part.strip() for part in env_val.split(","))
    for item in raw_items:
        norm = item.strip().lower()
        if norm:
            out.add(norm)
    return out


def _is_loopback_host(host: str) -> bool:
    h = host.strip().lower().strip("[]")
    if not h or h in ("localhost", "localhost.localdomain"):
        return True
    try:
        ip = ipaddress.ip_address(h)
        return ip.is_loopback or ip.is_unspecified
    except ValueError:
        return False


def validate_destination_spec(
    dest_host: str,
    dest_port: int,
    dest_dir: str,
    *,
    identity: str | None = None,
    forbid_hosts: set[str] | None = None,
) -> tuple[str, str]:
    """Validate destination host/port/dir and return (user_at_host, bare_host)."""
    if not dest_host or any(ch.isspace() or ord(ch) < 32 for ch in dest_host):
        raise DirectSyncError(f"Invalid --dest-host {dest_host!r}: empty or contains whitespace/control chars.")
    if dest_host.startswith("-"):
        raise DirectSyncError(f"Invalid --dest-host {dest_host!r}: must not start with '-'.")
    if "@" in dest_host:
        user, bare_host = dest_host.split("@", 1)
        if not user or not bare_host or "@" in bare_host:
            raise DirectSyncError(f"Malformed user@host in --dest-host {dest_host!r}.")
    else:
        bare_host = dest_host

    if not isinstance(dest_port, int) or dest_port < 1 or dest_port > 65535:
        raise DirectSyncError(f"Invalid --dest-port {dest_port!r}: must be 1..65535.")
    if not dest_dir or not dest_dir.startswith("/") or any(ch in dest_dir for ch in ("\n", "\r", "\x00")):
        raise DirectSyncError(f"Invalid --dest-dir {dest_dir!r}: must be a clean absolute POSIX path.")
    if dest_dir.rstrip("/") in ("", "/"):
        raise DirectSyncError("Refusing to sync directly into filesystem root '/'.")

    if identity is not None and identity != "":
        id_path = Path(identity)
        if not id_path.is_file():
            raise DirectSyncError(f"SSH identity key file not found: {id_path}")

    forbid = forbid_hosts or set()
    bare_l = bare_host.lower()
    if _is_loopback_host(bare_l):
        raise DirectSyncError(
            f"Refusing loopback destination {dest_host!r}: local tunnels/relays are forbidden in direct sync."
        )
    if bare_l in forbid or dest_host.lower() in forbid:
        raise DirectSyncError(
            f"Refusing forbidden destination host {dest_host!r} (matched forbid list {sorted(forbid)})."
        )
    return dest_host, bare_host


def parse_ssh_effective_config(stdout: str) -> dict[str, list[str]]:
    cfg: dict[str, list[str]] = {}
    for raw_line in stdout.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        cfg.setdefault(key, []).append(val)
    return cfg


def verify_ssh_direct_route(
    dest_host: str,
    dest_port: int,
    *,
    identity: str | None = None,
    forbid_hosts: set[str] | None = None,
    ssh_bin: str = "ssh",
    runner=subprocess.run,
) -> dict[str, str]:
    """Run `ssh -G` to fail closed if SSH config introduces ProxyJump, ProxyCommand, or a forbidden relay."""
    cmd = [ssh_bin, "-G", "-p", str(dest_port)]
    if identity:
        cmd.extend(["-i", identity])
    cmd.extend(["--", dest_host])
    proc = runner(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise DirectSyncError(f"`ssh -G` failed for {dest_host!r} (rc={proc.returncode}): {proc.stderr.strip()}")
    eff = parse_ssh_effective_config(proc.stdout)

    for key in ("proxyjump", "proxycommand"):
        vals = [v for v in eff.get(key, []) if v.lower() not in ("", "none")]
        if vals:
            raise DirectSyncError(
                f"Refusing indirect SSH route for {dest_host!r}: effective {key}={vals!r}. "
                "Direct sync forbids ProxyJump/ProxyCommand relays to prevent metered traffic burn."
            )

    resolved_hosts = eff.get("hostname", [])
    resolved_host = resolved_hosts[0] if resolved_hosts else ""
    if not resolved_host:
        raise DirectSyncError(
            f"`ssh -G` for {dest_host!r} did not report an effective 'hostname'; refusing unverified route."
        )
    forbid = forbid_hosts or set()
    if _is_loopback_host(resolved_host):
        raise DirectSyncError(
            f"Refusing SSH alias {dest_host!r} resolving to loopback hostname {resolved_host!r}."
        )
    if resolved_host.lower() in forbid:
        raise DirectSyncError(
            f"Refusing SSH alias {dest_host!r} resolving to forbidden host {resolved_host!r}."
        )
    return {
        "hostname": resolved_host,
        "port": (eff.get("port") or [str(dest_port)])[0],
        "user": (eff.get("user") or [""])[0],
    }


def validate_local_audited_dataset(
    src_dir: Path,
    *,
    verify_hashes: bool = True,
) -> tuple[dict[str, Any], dict[str, str], list[str]]:
    """Verify local dataset carries passing audit.json & matching on-disk SHA-256s.

    Returns (audit_data, expected_shard_shas, metadata_files_to_publish).
    """
    if not src_dir.is_dir():
        raise DirectSyncError(f"Source dataset directory does not exist: {src_dir}")
    audit_path = src_dir / "audit.json"
    if not audit_path.is_file():
        raise DirectSyncError(
            f"Missing {audit_path}: refusing to sync unaudited dataset directory."
        )
    try:
        audit_data = json.loads(audit_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DirectSyncError(f"Unreadable {audit_path}: {exc}") from exc

    if not isinstance(audit_data, dict) or audit_data.get("pass") is not True:
        raise DirectSyncError(
            f"Refusing to sync dataset whose audit.json did not pass "
            f"(pass={audit_data.get('pass') if isinstance(audit_data, dict) else None!r})."
        )
    shard_shas = audit_data.get("shard_sha256s")
    if not isinstance(shard_shas, Mapping) or not shard_shas:
        raise DirectSyncError(f"{audit_path} is missing non-empty 'shard_sha256s'.")

    expected: dict[str, str] = {}
    for name, digest in shard_shas.items():
        if not isinstance(name, str) or not _SAFE_SHARD_RE.match(name):
            raise DirectSyncError(f"Unsafe or non-flat shard name in {audit_path}: {name!r}")
        if not isinstance(digest, str) or not _HEX64_RE.match(digest):
            raise DirectSyncError(f"Invalid SHA-256 digest for {name!r} in {audit_path}: {digest!r}")
        expected[name] = digest.lower()

    actual_files = sorted(p for p in src_dir.rglob("*.npz") if p.is_file())
    actual_rel = [p.relative_to(src_dir).as_posix() for p in actual_files]
    nested = [rn for rn in actual_rel if "/" in rn]
    if nested:
        raise DirectSyncError(f"Unexpected nested .npz shards under {src_dir}: {nested[:4]}")
    if set(actual_rel) != set(expected.keys()):
        extra = sorted(set(actual_rel) - set(expected.keys()))
        missing = sorted(set(expected.keys()) - set(actual_rel))
        raise DirectSyncError(
            f"Local shard set in {src_dir} differs from {audit_path}: extra={extra[:4]}, missing={missing[:4]}"
        )

    if verify_hashes:
        for sp, rel in zip(actual_files, actual_rel):
            got = sha256_file(sp)
            if got != expected[rel]:
                raise DirectSyncError(
                    f"Local SHA-256 mismatch on {sp}: got {got}, expected {expected[rel]}"
                )

    meta_files = ["audit.json"]
    if (src_dir / "manifest.json").is_file():
        meta_files.append("manifest.json")
    return audit_data, expected, meta_files


def build_base_ssh_cmd(
    dest_host: str,
    dest_port: int,
    control_path: Path,
    *,
    identity: str | None = None,
    ssh_bin: str = "ssh",
) -> list[str]:
    cmd = [
        ssh_bin,
        "-p", str(dest_port),
        "-o", "ProxyJump=none",
        "-o", "ProxyCommand=none",
        "-o", "ClearAllForwardings=yes",
        "-o", "BatchMode=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=6",
        "-o", "ControlMaster=auto",
        "-o", "ControlPersist=120",
        "-o", f"ControlPath={control_path}",
    ]
    if identity:
        cmd.extend(["-i", identity])
    cmd.extend(["--", dest_host])
    return cmd


_REMOTE_SCAN_PY = r"""
import hashlib, json, os, sys
from pathlib import Path

dest = Path(sys.argv[1])
dest.mkdir(parents=True, exist_ok=True)
nested = []
shas = {}
for p in sorted(dest.rglob("*.npz")):
    if not p.is_file():
        continue
    rel = p.relative_to(dest).as_posix()
    if "/" in rel:
        nested.append(rel)
        continue
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    shas[rel] = h.hexdigest()
print(json.dumps({"shas": shas, "nested": nested}))
"""

_REMOTE_COMMIT_PY = r"""
import hashlib, json, os, shutil, sys
from pathlib import Path

dest = Path(sys.argv[1])
stage = Path(sys.argv[2])
expected_meta_shas = json.loads(sys.argv[3])
clean_extra = sys.argv[4] == "1"

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            c = f.read(1 << 20)
            if not c:
                break
            h.update(c)
    return h.hexdigest()

try:
    # 0. Authenticate staged metadata files (audit.json + optional manifest.json) via SHA-256 first
    for mf, exp_msha in expected_meta_shas.items():
        mp = stage / mf
        if not mp.is_file():
            raise SystemExit(f"ERROR: Missing staged metadata file {mf!r}")
        got_msha = sha256_file(mp)
        if got_msha != exp_msha:
            raise SystemExit(f"ERROR: Remote SHA-256 mismatch on staged {mf}: got {got_msha}, expected {exp_msha}")

    audit_data = json.loads((stage / "audit.json").read_text(encoding="utf-8"))
    if audit_data.get("pass") is not True:
        raise SystemExit("ERROR: Staged audit.json does not have pass=true")
    expected = {k: str(v).lower() for k, v in (audit_data.get("shard_sha256s") or {}).items()}
    if not expected:
        raise SystemExit("ERROR: Staged audit.json has empty shard_sha256s")

    # 1. Verify ALL newly staged .npz shards FIRST before mutating a single file in dest
    staged_shards = sorted(stage.glob("*.npz"))
    for sp in staged_shards:
        name = sp.name
        if name not in expected:
            raise SystemExit(f"ERROR: Unexpected staged shard {name!r}")
        got = sha256_file(sp)
        if got != expected[name]:
            raise SystemExit(f"ERROR: Remote SHA-256 mismatch on staged {name}: got {got}, expected {expected[name]}")

    # 1b. Atomically replace verified staged shards into dest
    for sp in staged_shards:
        os.replace(sp, dest / sp.name)

    # 2. Optionally remove unexpected top-level extra .npz shards
    removed = []
    if clean_extra:
        for p in sorted(dest.glob("*.npz")):
            if p.is_file() and p.name not in expected:
                p.unlink()
                removed.append(p.name)

    # 3. Publish audit.json / manifest.json LAST after all shards are in place
    for mf in expected_meta_shas:
        os.replace(stage / mf, dest / mf)

    # 4. Independent final remote verification of full destination directory
    actual_files = [p for p in sorted(dest.rglob("*.npz")) if p.is_file()]
    actual_rel = [p.relative_to(dest).as_posix() for p in actual_files]
    nested = [rn for rn in actual_rel if "/" in rn]
    if nested:
        raise SystemExit(f"ERROR: Nested .npz shards present on destination: {nested[:4]}")
    if set(actual_rel) != set(expected.keys()):
        extra = sorted(set(actual_rel) - set(expected.keys()))
        missing = sorted(set(expected.keys()) - set(actual_rel))
        raise SystemExit(f"ERROR: Remote shard set mismatch: extra={extra[:4]}, missing={missing[:4]}")
    for p, rel in zip(actual_files, actual_rel):
        got = sha256_file(p)
        if got != expected[rel]:
            raise SystemExit(f"ERROR: Final remote SHA-256 mismatch on {rel}: got {got}, expected {expected[rel]}")
    print(json.dumps({"verified_shards": len(actual_files), "removed_extra": removed}))
finally:
    shutil.rmtree(stage, ignore_errors=True)
"""


def _run_remote_python(
    base_ssh: list[str],
    code: str,
    remote_args: Sequence[str],
    *,
    remote_python: str = "python3",
    runner=subprocess.run,
) -> subprocess.CompletedProcess[str]:
    quoted_args = " ".join(shlex.quote(str(a)) for a in remote_args)
    remote_cmd = f"{shlex.quote(remote_python)} - {quoted_args}"
    return runner(
        base_ssh + [remote_cmd],
        input=code,
        capture_output=True,
        text=True,
        check=False,
    )


def _stream_tar_to_remote(
    base_ssh: list[str],
    src_dir: Path,
    rel_files: Sequence[str],
    remote_stage_dir: str,
    *,
    popen_factory=subprocess.Popen,
) -> int:
    """Stream selected top-level files from src_dir into remote_stage_dir via tar over SSH."""
    import threading

    total_bytes = sum((src_dir / name).stat().st_size for name in rel_files)
    remote_cmd = f"mkdir -p -- {shlex.quote(remote_stage_dir)} && tar -xf - -C {shlex.quote(remote_stage_dir)}"
    proc = popen_factory(
        base_ssh + [remote_cmd],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None
    # Drain stdout/stderr concurrently so verbose remote errors can never deadlock the pipe while writing tar.
    out_chunks: list[bytes] = []
    err_chunks: list[bytes] = []

    def _drain(pipe, sink: list[bytes]) -> None:
        if pipe is None:
            return
        try:
            sink.append(pipe.read())
        finally:
            try:
                pipe.close()
            except OSError:
                pass

    t_out = threading.Thread(target=_drain, args=(proc.stdout, out_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, err_chunks), daemon=True)
    t_out.start()
    t_err.start()
    try:
        with tarfile.open(fileobj=proc.stdin, mode="w|") as tf:
            for name in rel_files:
                tf.add(str(src_dir / name), arcname=name, recursive=False)
    except BrokenPipeError:
        pass
    finally:
        try:
            proc.stdin.close()
        except OSError:
            pass
        # Clear proc.stdin before wait/communicate so CPython POSIX Popen never attempts to flush a closed pipe.
        proc.stdin = None
    t_out.join()
    t_err.join()
    rc = proc.wait()
    err = b"".join(err_chunks)
    if rc != 0:
        raise DirectSyncError(
            f"Streaming tar transfer to {remote_stage_dir} failed (rc={rc}): "
            f"{err.decode('utf-8', errors='replace').strip()}"
        )
    return total_bytes


def run_direct_sync(
    src_dir: Path,
    dest_host: str,
    dest_port: int,
    dest_dir: str,
    *,
    identity: str | None = None,
    forbid_hosts: set[str] | None = None,
    clean_extra: bool = False,
    verify_local_hashes: bool = True,
    dry_run: bool = False,
    ssh_bin: str = "ssh",
    remote_python: str = "python3",
    runner=subprocess.run,
    stream_fn=_stream_tar_to_remote,
) -> dict[str, Any]:
    """Execute fail-closed direct dataset sync and return JSON summary."""
    dest_host, _ = validate_destination_spec(
        dest_host,
        dest_port,
        dest_dir,
        identity=identity,
        forbid_hosts=forbid_hosts,
    )
    route_info = verify_ssh_direct_route(
        dest_host,
        dest_port,
        identity=identity,
        forbid_hosts=forbid_hosts,
        ssh_bin=ssh_bin,
        runner=runner,
    )
    _, expected_shas, meta_files = validate_local_audited_dataset(
        src_dir, verify_hashes=verify_local_hashes
    )

    if dry_run:
        return {
            "dry_run": True,
            "src_dir": str(src_dir),
            "dest_host": dest_host,
            "dest_port": dest_port,
            "dest_dir": dest_dir,
            "resolved_route": route_info,
            "expected_shards": len(expected_shas),
            "meta_files": meta_files,
        }

    sock_base = "/tmp" if Path("/tmp").is_dir() else None
    sock_dir = Path(tempfile.mkdtemp(prefix="msync_", dir=sock_base))
    try:
        os.chmod(sock_dir, 0o700)
    except OSError:
        pass
    control_path = sock_dir / "c.sock"
    base_ssh = build_base_ssh_cmd(
        dest_host,
        dest_port,
        control_path,
        identity=identity,
        ssh_bin=ssh_bin,
    )
    sync_id = uuid.uuid4().hex[:12]
    # Place staging in a same-FS sibling directory OUTSIDE dest_dir so interrupted transfers
    # never leave nested .npz shards inside dest_dir while preserving atomic same-FS os.replace.
    clean_dest = dest_dir.rstrip("/")
    dest_parent = clean_dest.rsplit("/", 1)[0] or "/"
    dest_base = clean_dest.rsplit("/", 1)[-1]
    remote_stage = (
        f"/.momoku_sync_stage_{dest_base}_{sync_id}"
        if dest_parent == "/"
        else f"{dest_parent}/.momoku_sync_stage_{dest_base}_{sync_id}"
    )

    stage_active = False
    commit_ok = False
    try:
        scan_proc = _run_remote_python(
            base_ssh,
            _REMOTE_SCAN_PY,
            [dest_dir],
            remote_python=remote_python,
            runner=runner,
        )
        if scan_proc.returncode != 0:
            raise DirectSyncError(
                f"Remote pre-scan failed on {dest_host}:{dest_dir} (rc={scan_proc.returncode}): "
                f"{scan_proc.stderr.strip()}"
            )
        try:
            scan_data = json.loads(scan_proc.stdout.strip())
        except json.JSONDecodeError as exc:
            raise DirectSyncError(f"Malformed remote pre-scan output: {scan_proc.stdout!r}") from exc

        remote_nested = scan_data.get("nested") or []
        if remote_nested:
            raise DirectSyncError(
                f"Destination {dest_dir} contains unexpected nested .npz shards: {remote_nested[:4]}"
            )
        remote_shas: dict[str, str] = dict(scan_data.get("shas") or {})
        extra_remote = sorted(set(remote_shas.keys()) - set(expected_shas.keys()))
        if extra_remote and not clean_extra:
            raise DirectSyncError(
                f"Destination {dest_dir} already contains unexpected extra .npz shard(s): {extra_remote[:4]}. "
                "Use a clean destination directory or pass --clean-extra explicitly."
            )

        to_transfer = sorted(
            name for name, exp_sha in expected_shas.items() if remote_shas.get(name) != exp_sha
        )
        skipped = len(expected_shas) - len(to_transfer)
        files_to_stream = list(to_transfer) + list(meta_files)
        meta_shas = {mf: sha256_file(src_dir / mf) for mf in meta_files}
        stage_active = True
        transferred_bytes = stream_fn(base_ssh, src_dir, files_to_stream, remote_stage)

        commit_proc = _run_remote_python(
            base_ssh,
            _REMOTE_COMMIT_PY,
            [
                dest_dir,
                remote_stage,
                json.dumps(meta_shas, sort_keys=True),
                "1" if clean_extra else "0",
            ],
            remote_python=remote_python,
            runner=runner,
        )
        if commit_proc.returncode != 0:
            raise DirectSyncError(
                f"Remote commit/verification failed on {dest_host}:{dest_dir} (rc={commit_proc.returncode}): "
                f"{commit_proc.stderr.strip()}"
            )
        try:
            commit_data = json.loads(commit_proc.stdout.strip())
        except json.JSONDecodeError as exc:
            raise DirectSyncError(f"Malformed remote commit output: {commit_proc.stdout!r}") from exc
        commit_ok = True

        return {
            "dry_run": False,
            "src_dir": str(src_dir),
            "dest_host": dest_host,
            "dest_port": dest_port,
            "dest_dir": dest_dir,
            "resolved_route": route_info,
            "transferred_shards": len(to_transfer),
            "skipped_shards": skipped,
            "transferred_bytes": int(transferred_bytes),
            "verified_shards": int(commit_data["verified_shards"]),
            "removed_extra": list(commit_data.get("removed_extra") or []),
            "meta_files": meta_files,
        }
    finally:
        # Best-effort remote staging cleanup across BOTH stream and commit failures
        if stage_active and not commit_ok:
            try:
                runner(
                    base_ssh + [f"rm -rf -- {shlex.quote(remote_stage)}"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
            except OSError:
                pass
        # Cleanly close multiplexed ControlMaster socket if opened
        try:
            close_cmd = [
                ssh_bin,
                "-p", str(dest_port),
                "-o", f"ControlPath={control_path}",
                "-O", "exit",
                "--", dest_host,
            ]
            runner(close_cmd, capture_output=True, text=True, check=False)
        except OSError:
            pass
        shutil.rmtree(sock_dir, ignore_errors=True)


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fail-closed direct SSH dataset sync with SHA-256 verification.")
    p.add_argument("--src", type=Path, required=True, help="Local audited dataset directory containing audit.json")
    p.add_argument(
        "--dest-host",
        default=os.environ.get("MOMOKU_SYNC_HOST", ""),
        help="Direct destination [user@]host (or MOMOKU_SYNC_HOST env)",
    )
    p.add_argument(
        "--dest-port",
        type=int,
        default=int(os.environ.get("MOMOKU_SYNC_PORT", "22")),
        help="Direct destination SSH port (or MOMOKU_SYNC_PORT env)",
    )
    p.add_argument("--dest-dir", required=True, help="Absolute POSIX destination directory on remote host")
    p.add_argument(
        "--identity",
        default=os.environ.get("MOMOKU_SYNC_IDENTITY", ""),
        help="Optional SSH private key path (or MOMOKU_SYNC_IDENTITY env)",
    )
    p.add_argument(
        "--forbid-host",
        action="append",
        default=[],
        help="Host/alias/IP forbidden as destination or resolved SSH hostname (repeatable; also reads MOMOKU_SYNC_FORBID_HOSTS)",
    )
    p.add_argument(
        "--clean-extra",
        action="store_true",
        help="Remove unexpected top-level extra .npz shards at destination after verifying incoming shards",
    )
    p.add_argument("--remote-python", default="python3", help="Remote Python interpreter (default: python3)")
    p.add_argument("--dry-run", action="store_true", help="Validate local audit & direct SSH route without transferring")
    args = p.parse_args(argv)

    forbid = _parse_forbid_hosts(args.forbid_host, os.environ.get("MOMOKU_SYNC_FORBID_HOSTS"))
    try:
        summary = run_direct_sync(
            src_dir=args.src.resolve(),
            dest_host=args.dest_host,
            dest_port=args.dest_port,
            dest_dir=args.dest_dir,
            identity=args.identity or None,
            forbid_hosts=forbid,
            clean_extra=args.clean_extra,
            dry_run=args.dry_run,
            remote_python=args.remote_python,
        )
    except DirectSyncError as exc:
        print(f"ERROR [SYNC-DIRECT]: {exc}", file=sys.stderr)
        return 2

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
