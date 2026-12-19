"""Unit tests for scripts/sync_direct.py and scripts/pipeline.sh."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import sync_direct as sd  # noqa: E402


def _make_audited_dir(base: Path, shards: dict[str, bytes], *, include_manifest: bool = True) -> Path:
    base.mkdir(parents=True, exist_ok=True)
    shas: dict[str, str] = {}
    for name, payload in shards.items():
        p = base / name
        p.write_bytes(payload)
        shas[name] = sd.sha256_file(p)
    (base / "audit.json").write_text(
        json.dumps({"schema_version": 1, "pass": True, "shard_sha256s": shas}, indent=2),
        encoding="utf-8",
    )
    if include_manifest:
        (base / "manifest.json").write_text(json.dumps({"preset": "official_15m_baseline"}), encoding="utf-8")
    return base


class TestDirectSyncAndPipeline(unittest.TestCase):
    def test_rejects_bad_dest_spec_loopback_forbid_and_proxy_routes(self):
        # Option injection, loopback, bad port, relative dest_dir, forbidden host
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("-oProxyCommand=evil", 22, "/data/out")
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("root@127.0.0.1", 51902, "/data/out")
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("root@localhost", 51902, "/data/out")
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("root@10.0.0.5", 70000, "/data/out")
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("root@10.0.0.5", 22, "relative/dir")
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("root@10.0.0.5", 22, "/")
        with self.assertRaises(sd.DirectSyncError):
            sd.validate_destination_spec("root@8.145.37.219", 22, "/data/out", forbid_hosts={"8.145.37.219"})

        # ssh -G detecting ProxyJump, ProxyCommand, loopback alias, or forbidden resolved hostname
        def _fake_runner(stdout: str, rc: int = 0):
            def _run(cmd, **kw):
                return subprocess.CompletedProcess(cmd, rc, stdout=stdout, stderr="" if rc == 0 else "ssh err")
            return _run

        with self.assertRaisesRegex(sd.DirectSyncError, "proxyjump"):
            sd.verify_ssh_direct_route(
                "gpu-box", 51902,
                runner=_fake_runner("hostname 106.38.204.136\nport 51902\nproxyjump bastion\nproxycommand none\n"),
            )
        with self.assertRaisesRegex(sd.DirectSyncError, "proxycommand"):
            sd.verify_ssh_direct_route(
                "gpu-box", 51902,
                runner=_fake_runner("hostname 106.38.204.136\nport 51902\nproxyjump none\nproxycommand ssh -W %h:%p relay\n"),
            )
        with self.assertRaisesRegex(sd.DirectSyncError, "loopback"):
            sd.verify_ssh_direct_route(
                "tunnel-alias", 51902,
                runner=_fake_runner("hostname 127.0.0.1\nport 51902\nproxyjump none\nproxycommand none\n"),
            )
        with self.assertRaisesRegex(sd.DirectSyncError, "forbidden"):
            sd.verify_ssh_direct_route(
                "relay-alias", 22,
                forbid_hosts={"8.145.37.219"},
                runner=_fake_runner("hostname 8.145.37.219\nport 22\nproxyjump none\nproxycommand none\n"),
            )
        with self.assertRaisesRegex(sd.DirectSyncError, "hostname"):
            sd.verify_ssh_direct_route(
                "missing-host-alias", 22,
                runner=_fake_runner("port 22\nproxyjump none\nproxycommand none\n"),
            )
        # Clean direct route passes
        info = sd.verify_ssh_direct_route(
            "root@106.38.204.136", 51902,
            forbid_hosts={"8.145.37.219"},
            runner=_fake_runner("hostname 106.38.204.136\nport 51902\nuser root\nproxyjump none\nproxycommand none\n"),
        )
        self.assertEqual(info["hostname"], "106.38.204.136")

    def test_local_audit_preflight_catches_missing_failed_nested_extra_and_tampered(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = _make_audited_dir(tdp / "ds", {"official_b_0000.npz": b"shard0", "official_b_0001.npz": b"shard1"})
            _, expected, meta = sd.validate_local_audited_dataset(src)
            self.assertEqual(set(expected.keys()), {"official_b_0000.npz", "official_b_0001.npz"})
            self.assertEqual(meta, ["audit.json", "manifest.json"])

            # Tampered shard fails SHA-256 check
            (src / "official_b_0000.npz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(sd.DirectSyncError, "Local SHA-256 mismatch"):
                sd.validate_local_audited_dataset(src)
            (src / "official_b_0000.npz").write_bytes(b"shard0")

            # Nested shard fails
            sub = src / "sub"
            sub.mkdir()
            (sub / "extra.npz").write_bytes(b"x")
            with self.assertRaisesRegex(sd.DirectSyncError, "nested"):
                sd.validate_local_audited_dataset(src)
            shutil.rmtree(sub)

            # Extra top-level shard fails
            (src / "official_b_9999.npz").write_bytes(b"x")
            with self.assertRaisesRegex(sd.DirectSyncError, "differs from"):
                sd.validate_local_audited_dataset(src)
            (src / "official_b_9999.npz").unlink()

            # Failed audit.json fails
            (src / "audit.json").write_text(json.dumps({"pass": False, "shard_sha256s": expected}), encoding="utf-8")
            with self.assertRaisesRegex(sd.DirectSyncError, "did not pass"):
                sd.validate_local_audited_dataset(src)

            # Missing audit.json fails
            (src / "audit.json").unlink()
            with self.assertRaisesRegex(sd.DirectSyncError, "Missing"):
                sd.validate_local_audited_dataset(src)

    def test_end_to_end_incremental_sync_remote_scripts_extra_guard_and_control_exit(self):
        """Exercise real _REMOTE_SCAN_PY and _REMOTE_COMMIT_PY locally via mocked SSH transport."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = _make_audited_dir(
                tdp / "src_ds",
                {"official_b_0000.npz": b"alpha-0000", "official_b_0001.npz": b"beta-0001"},
            )
            fake_remote_root = tdp / "remote_root"
            fake_remote_root.mkdir()
            dest_posix = "/remote/ds_out"
            dest_local = fake_remote_root / "ds_out"

            def _map_remote_path(p: str) -> Path:
                assert p.startswith("/remote/")
                return fake_remote_root / p[len("/remote/"):]

            seen_ssh_cmds: list[list[str]] = []

            def _mock_runner(cmd, **kw):
                seen_ssh_cmds.append(list(cmd))
                if "-G" in cmd:
                    return subprocess.CompletedProcess(
                        cmd, 0,
                        stdout="hostname 106.38.204.136\nport 51902\nuser root\nproxyjump none\nproxycommand none\n",
                        stderr="",
                    )
                if "-O" in cmd and "exit" in cmd:
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if isinstance(cmd[-1], str) and cmd[-1].startswith("rm -rf -- "):
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                # Verify every operational SSH invocation forces direct anti-relay options!
                self.assertIn("ProxyJump=none", cmd)
                self.assertIn("ProxyCommand=none", cmd)
                self.assertIn("ClearAllForwardings=yes", cmd)
                self.assertIn("ControlMaster=auto", cmd)
                # Execute the actual remote python payload against mapped local dir
                remote_str = cmd[-1]
                import shlex
                tokens = shlex.split(remote_str)
                # tokens = ["python3", "-", arg1, arg2, ...]
                mapped_args = [_map_remote_path(a) if a.startswith("/remote/") else a for a in tokens[2:]]
                return subprocess.run(
                    [sys.executable, "-", *[str(a) for a in mapped_args]],
                    input=kw.get("input"),
                    capture_output=True,
                    text=True,
                    check=False,
                )

            def _mock_stream(base_ssh, src_dir, rel_files, remote_stage_dir):
                # P2-01: staging directory must be a sibling OUTSIDE dest_dir (not nested inside dest_dir!)
                self.assertFalse(remote_stage_dir.startswith(dest_posix + "/"))
                stage_local = _map_remote_path(remote_stage_dir)
                stage_local.mkdir(parents=True, exist_ok=True)
                buf_path = tdp / "stream.tar"
                with tarfile.open(buf_path, "w") as tf:
                    for name in rel_files:
                        tf.add(str(src_dir / name), arcname=name, recursive=False)
                with tarfile.open(buf_path, "r") as tf:
                    tf.extractall(stage_local, filter="data")
                return sum((src_dir / name).stat().st_size for name in rel_files)

            # 1. Cold sync transfers both shards + audit/manifest and verifies on remote
            res1 = sd.run_direct_sync(
                src, "root@106.38.204.136", 51902, dest_posix,
                forbid_hosts={"8.145.37.219"},
                runner=_mock_runner,
                stream_fn=_mock_stream,
            )
            self.assertEqual(res1["transferred_shards"], 2)
            self.assertEqual(res1["skipped_shards"], 0)
            self.assertEqual(res1["verified_shards"], 2)
            self.assertTrue((dest_local / "audit.json").is_file())
            self.assertTrue((dest_local / "manifest.json").is_file())
            self.assertTrue(any("-O" in c and "exit" in c for c in seen_ssh_cmds))

            # 2. Re-sync skips both matching shards (incremental!)
            res2 = sd.run_direct_sync(
                src, "root@106.38.204.136", 51902, dest_posix,
                runner=_mock_runner,
                stream_fn=_mock_stream,
            )
            self.assertEqual(res2["transferred_shards"], 0)
            self.assertEqual(res2["skipped_shards"], 2)
            self.assertEqual(res2["verified_shards"], 2)

            # 3. Unexpected extra shard on destination fails closed unless --clean-extra
            (dest_local / "stale_9999.npz").write_bytes(b"stale")
            with self.assertRaisesRegex(sd.DirectSyncError, "unexpected extra"):
                sd.run_direct_sync(
                    src, "root@106.38.204.136", 51902, dest_posix,
                    runner=_mock_runner,
                    stream_fn=_mock_stream,
                )
            res3 = sd.run_direct_sync(
                src, "root@106.38.204.136", 51902, dest_posix,
                clean_extra=True,
                runner=_mock_runner,
                stream_fn=_mock_stream,
            )
            self.assertEqual(res3["removed_extra"], ["stale_9999.npz"])
            self.assertFalse((dest_local / "stale_9999.npz").exists())

            # 4. In-transit corruption caught by remote SHA-256 check BEFORE publishing!
            (dest_local / "official_b_0001.npz").unlink()

            def _corrupt_stream(base_ssh, src_dir, rel_files, remote_stage_dir):
                n = _mock_stream(base_ssh, src_dir, rel_files, remote_stage_dir)
                stage_local = _map_remote_path(remote_stage_dir)
                (stage_local / "official_b_0001.npz").write_bytes(b"flipped-bit")
                return n

            with self.assertRaisesRegex(sd.DirectSyncError, "Remote SHA-256 mismatch"):
                sd.run_direct_sync(
                    src, "root@106.38.204.136", 51902, dest_posix,
                    runner=_mock_runner,
                    stream_fn=_corrupt_stream,
                )
            self.assertFalse((dest_local / "official_b_0001.npz").exists())

            # 5. P2-01: Commit-stage SSH disconnect (rc=255) triggers best-effort remote rm -rf cleanup of sibling stage!
            cleanup_cmds: list[list[str]] = []

            def _commit_drop_runner(cmd, **kw):
                if isinstance(cmd[-1], str) and cmd[-1].startswith("rm -rf -- "):
                    cleanup_cmds.append(list(cmd))
                    return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
                if "-G" not in cmd and "-O" not in cmd and kw.get("input") == sd._REMOTE_COMMIT_PY:
                    return subprocess.CompletedProcess(cmd, 255, stdout="", stderr="Connection reset by peer")
                return _mock_runner(cmd, **kw)

            with self.assertRaisesRegex(sd.DirectSyncError, "Remote commit/verification failed"):
                sd.run_direct_sync(
                    src, "root@106.38.204.136", 51902, dest_posix,
                    runner=_commit_drop_runner,
                    stream_fn=_mock_stream,
                )
            self.assertEqual(len(cleanup_cmds), 1)
            self.assertIn(".momoku_sync_stage_ds_out_", cleanup_cmds[0][-1])

    def test_real_stream_tar_to_remote_subprocess_lifecycle_no_closed_stdin_error(self):
        """Regression test for P1-01: exercise real _stream_tar_to_remote() Popen/stdin/stderr/wait path."""
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            src = _make_audited_dir(tdp / "src", {"s0.npz": b"hello-tar-payload" * 2048})
            rx_dir = tdp / "rx_stage"
            rx_dir.mkdir()

            receiver_code = (
                "import io, sys, tarfile\n"
                "raw = sys.stdin.buffer.read()\n"
                "sys.stderr.write('verbose receiver log\\n' * 50)\n"
                "with tarfile.open(fileobj=io.BytesIO(raw), mode='r:') as tf:\n"
                "    tf.extractall(sys.argv[1], filter='data')\n"
            )

            def _local_popen(cmd, **kw):
                return subprocess.Popen([sys.executable, "-c", receiver_code, str(rx_dir)], **kw)

            nbytes = sd._stream_tar_to_remote(
                ["ssh", "dummy"], src, ["s0.npz", "audit.json"], "/remote/.stage", popen_factory=_local_popen
            )
            self.assertEqual(nbytes, (src / "s0.npz").stat().st_size + (src / "audit.json").stat().st_size)
            self.assertEqual((rx_dir / "s0.npz").read_bytes(), (src / "s0.npz").read_bytes())
            self.assertTrue((rx_dir / "audit.json").is_file())

    def test_pipeline_sh_exposes_all_hardened_subcommands(self):
        txt = (REPO_ROOT / "scripts" / "pipeline.sh").read_text(encoding="utf-8")
        for cmd in (
            "selfplay)",
            'export PRESET="${SELFPLAY_PRESET:-${PRESET:-official_15m_baseline}}"',
            "ab-datagen)",
            "PRESET_ARGS=(--preset official_15m_baseline)",
            "label-stream)",
            "build-dataset)",
            "audit-dataset)",
            "sync-direct)",
            "train-preset)",
            "--require-dataset-audit",
        ):
            self.assertIn(cmd, txt)


if __name__ == "__main__":
    unittest.main()
