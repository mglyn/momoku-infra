"""Unit tests for pure 400v MCTS relabeling, game-grouped ordering, checkpoint resume,
AB shard slicing in build_dataset/run_experiment, and lab5m_05_ab400v experiment specs."""
from __future__ import annotations

import gzip
import json
import os
import queue
import random
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen import build_dataset as bd  # noqa: E402
from datagen import lineage  # noqa: E402
from datagen import relabel_ab_to_npz as relabel  # noqa: E402
from scripts import run_experiment as runner  # noqa: E402


def _make_v2_ab_game(moves: list[str], op: int = 3, winner: str = "B", end: str = "five", sc_val: int = 120) -> dict:
    n = len(moves) - op
    return {
        "v": 2,
        "mv": moves,
        "op": op,
        "sc": [sc_val] * n,
        "dp": [14] * n,
        "bd": [""] * n,
        "pt": [0] * n,
        "w": winner,
        "end": end,
    }


def _write_ab_shard(path: Path, games: list[dict]) -> None:
    with gzip.open(path, "wt", encoding="utf-8") as gz:
        for g in games:
            gz.write(json.dumps(g) + "\n")


class _FakeKataGoProc:
    """In-memory mock for `katago analysis` subprocess returning deterministic pure MCTS responses."""

    def __init__(self, *, zero_visits: bool = False, returncode: int = 0):
        self.zero_visits = zero_visits
        self.returncode = returncode
        self._responses: list[str] = []
        self._closed = False
        self.requests_seen: list[dict] = []

        class _Stdin:
            def __init__(self, parent):
                self.parent = parent

            def write(self, data: str):
                for ln in data.splitlines():
                    if not ln.strip():
                        continue
                    req = json.loads(ln)
                    self.parent.requests_seen.append(req)
                    moves = req["moves"]
                    stm = "B" if (len(moves) % 2 == 0) else "W"
                    occ = {relabel.gtp_to_xy_idx(m[1]) for m in moves}
                    legal = [c for c in range(225) if c not in occ]
                    m1, m2 = legal[0], legal[1]
                    y1, x1 = divmod(m1, 15)
                    y2, x2 = divmod(m2, 15)
                    if self.parent.zero_visits:
                        move_infos = []
                    else:
                        move_infos = [
                            {"move": relabel.xy_to_gtp(x1, y1), "visits": 300, "drawrate": 0.20},
                            {"move": relabel.xy_to_gtp(x2, y2), "visits": 100, "drawrate": 0.20},
                        ]
                    resp = {
                        "id": req["id"],
                        "rootInfo": {
                            "currentPlayer": stm,
                            "winrate": 0.70,
                            "drawrate": 0.20,
                        },
                        "moveInfos": move_infos,
                        "policy": [1.0 / 225.0] * 225,
                    }
                    self.parent._responses.append(json.dumps(resp) + "\n")

            def flush(self):
                pass

            def close(self):
                self.parent._closed = True

        self.stdin = _Stdin(self)

    @property
    def stdout(self):
        # Iterate lazily until stdin closes and all queued responses are consumed
        import time

        idx = 0
        while True:
            if idx < len(self._responses):
                yield self._responses[idx]
                idx += 1
            elif self._closed:
                break
            else:
                time.sleep(0.002)

    def poll(self):
        return 0 if self._closed else None

    def wait(self, timeout=None):
        return self.returncode

    def terminate(self):
        self._closed = True

    def kill(self):
        self._closed = True


class TestRelabel400vUpgrades(unittest.TestCase):
    def test_select_input_shards_slice_and_bounds(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            for i in range(5):
                (d / f"ab_{i:04d}.jsonl.gz").write_bytes(b"")
            sliced = relabel.select_input_shards([str(d)], shard_start=1, shard_end=4)
            self.assertEqual([Path(p).name for p in sliced], ["ab_0001.jsonl.gz", "ab_0002.jsonl.gz", "ab_0003.jsonl.gz"])
            with self.assertRaisesRegex(ValueError, "shard-end.*> total"):
                relabel.select_input_shards([str(d)], shard_start=0, shard_end=6)
            with self.assertRaisesRegex(ValueError, "shard-start.*>= total"):
                relabel.select_input_shards([str(d)], shard_start=5, shard_end=0)
            with self.assertRaisesRegex(ValueError, "must be >"):
                relabel.select_input_shards([str(d)], shard_start=3, shard_end=3)

    def test_extract_drop_draw_cap_min_v2_and_exclude_jsonl(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Legal 9-ply Black five-in-a-row (row 7: x=7..11) and legal non-five draw_cap game
            g_ok = _make_v2_ab_game(["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"], op=3, winner="B", end="five")
            g_dc = _make_v2_ab_game(["5,5", "5,6", "6,5", "6,6", "7,5", "7,6", "8,5"], op=3, winner="D", end="draw_cap")
            shard_ok = root / "s0.jsonl.gz"
            _write_ab_shard(shard_ok, [g_ok, g_dc])

            # Exclude the 4-stone prefix of g_ok via JSONL (GTP coordinates)
            excl_jsonl = root / "oracle.jsonl"
            excl_jsonl.write_text(
                json.dumps({"moves": ["H8", "H7", "J8", "J7"]}) + "\n",
                encoding="utf-8",
            )
            excl = relabel.load_excluded_jsonl_keys([str(excl_jsonl)])
            self.assertEqual(len(excl), 1)

            items, groups, st = relabel.extract_ab_items(
                [str(shard_ok)],
                excluded=excl,
                min_ply=3,
                max_ply=95,
                late_ply=55,
                late_keep_prob=1.0,
                drop_draw_cap=True,
                min_ab_record_version=2,
                skip_corrupt_shards=False,
                rng=random.Random(7),
            )
            self.assertEqual(st["dropped_draw_cap_games"], 1)
            self.assertEqual(len(groups), 1)
            # g_ok has 6 searched plies (ply 3..8); ply 4 matches excluded 4-stone board -> 5 items left
            self.assertEqual(len(items), 5)
            self.assertEqual([len(it[0]) for it in groups[0]], [3, 5, 6, 7, 8])

            # v1 record must fail closed under min_ab_record_version=2
            g_v1 = dict(g_ok)
            del g_v1["v"]
            shard_v1 = root / "s_v1.jsonl.gz"
            _write_ab_shard(shard_v1, [g_v1])
            with self.assertRaisesRegex(ValueError, "min_ab_record_version=2"):
                relabel.extract_ab_items(
                    [str(shard_v1)],
                    excluded=set(),
                    min_ply=3,
                    max_ply=95,
                    late_ply=55,
                    late_keep_prob=1.0,
                    drop_draw_cap=True,
                    min_ab_record_version=2,
                    skip_corrupt_shards=False,
                    rng=random.Random(7),
                )

    def test_group_by_game_preserves_intra_game_ply_order(self):
        groups = []
        items = []
        for g_idx in range(6):
            grp = []
            for ply in (5, 6, 7, 8):
                rec = (bytes([g_idx * 10 + k for k in range(ply)]), ply % 2 == 0, 0, 12, "", 2, 0, (1.0, 0.0, 0.0), 1)
                grp.append(rec)
                items.append(rec)
            groups.append(grp)
        slices = relabel.order_and_slice_items(
            items, groups, [0, 1], max_positions=0, group_by_game=True, rng=random.Random(42)
        )
        self.assertEqual(len(slices), 2)
        for _gid, sub in slices:
            self.assertEqual(len(sub) % 4, 0)
            for k in range(0, len(sub), 4):
                self.assertEqual([len(x[0]) for x in sub[k : k + 4]], [5, 6, 7, 8])

    def test_pure_mcts_teacher_writes_exact_mcts_wld_and_policy_no_ab_fusion(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir()
            # Extreme AB mate score (+25000) & exact bound; under pure_mcts_teacher it MUST NOT fuse AB!
            item = (bytes([7 * 15 + 7, 7 * 15 + 8, 8 * 15 + 7]), False, 25000, 16, "", 2, 0, (1.0, 0.0, 0.0), 1)
            fake_proc = _FakeKataGoProc(zero_visits=False)
            ret_q: queue.Queue = queue.Queue()
            args_dict = {
                "katago": "fake_katago",
                "model": "fake_model",
                "output_dir": str(out_dir),
                "shard_prefix": "pure400",
                "visits": 400,
                "pure_mcts_teacher": True,
                "nn_cache_power": 22,
                "shard_size": 10,
                "batch_size": 16,
                "analysis_threads": 4,
                "nn_threads": 1,
                "ab_cp_temp": 200.0,
                "raw_policy_weight": 0.0,
                "raw_policy_max_top1": 0.85,
                "policy_min_prob": 0.0,
                "policy_temp": 1.0,
                "policy_sum": 30000,
                "response_timeout": 30.0,
            }
            with mock.patch.object(relabel.subprocess, "Popen", return_value=fake_proc):
                relabel.gpu_worker(0, [item], args_dict, ret_q)
            gid, written, n_sh, diag = ret_q.get_nowait()
            self.assertEqual((gid, written, n_sh), (0, 1, 1))
            self.assertEqual(diag["pure_mcts_teacher_rows"], 1)
            self.assertEqual(diag["exact_ab_fused_rows"], 0)
            self.assertFalse(fake_proc.requests_seen[0]["includePolicy"])

            npz_p = out_dir / "pure400_g0_0000.npz"
            with np.load(npz_p) as z:
                # wr=0.70, d=0.20 => w=0.60, l=0.20, d=0.20 (pure MCTS, NOT fused with +25000 mate!)
                np.testing.assert_allclose(z["globalTargetsNC"][0, 16:19], [0.60, 0.20, 0.20], atol=1e-5)
                pol = z["policyTargetsNCMove"][0, 0, :225]
                self.assertEqual(int(pol.sum()), 30000)
                # 300/400 = 22500, 100/400 = 7500 on first two legal cells (0 and 1)
                self.assertEqual(int(pol[0]), 22500)
                self.assertEqual(int(pol[1]), 7500)

    def test_pure_mcts_teacher_refuses_zero_visit_raw_policy_fallback_and_bad_cli_flags(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "out"
            out_dir.mkdir()
            item = (bytes([7 * 15 + 7, 7 * 15 + 8, 8 * 15 + 7]), False, 0, 14, "", 2, 0, (0.0, 0.0, 1.0), 1)
            fake_proc = _FakeKataGoProc(zero_visits=True)
            ret_q: queue.Queue = queue.Queue()
            args_dict = {
                "katago": "fake_katago",
                "model": "fake_model",
                "output_dir": str(out_dir),
                "shard_prefix": "pure400",
                "visits": 400,
                "pure_mcts_teacher": True,
                "shard_size": 10,
                "batch_size": 16,
                "analysis_threads": 4,
                "nn_threads": 1,
                "ab_cp_temp": 200.0,
                "raw_policy_weight": 0.0,
                "raw_policy_max_top1": 0.85,
                "policy_min_prob": 0.0,
                "policy_temp": 1.0,
                "policy_sum": 30000,
                "response_timeout": 30.0,
            }
            with mock.patch.object(relabel.subprocess, "Popen", return_value=fake_proc):
                with self.assertRaisesRegex(RuntimeError, "produced 0 valid rows"):
                    relabel.gpu_worker(0, [item], args_dict, ret_q)

            # Reject non-unit policy_temp with --pure-mcts-teacher
            with self.assertRaisesRegex(ValueError, "pure-mcts-teacher requires"):
                relabel.main(
                    [
                        "--input-dirs", str(out_dir),
                        "--output-dir", str(out_dir),
                        "--katago", str(out_dir),
                        "--model", str(out_dir),
                        "--pure-mcts-teacher",
                        "--policy-temp", "0.65",
                    ]
                )

    def test_checkpoint_resume_and_manifest_publish_and_plan_mismatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            in_dir = root / "ab_in"
            out_dir = root / "tea_out"
            ckpt_dir = root / "ckpt"
            in_dir.mkdir()
            g1 = _make_v2_ab_game(["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"], op=4, winner="B", end="five")
            g2 = _make_v2_ab_game(["3,3", "3,4", "4,3", "4,4", "5,3", "5,4", "6,3", "6,4", "7,3"], op=4, winner="B", end="five")
            _write_ab_shard(in_dir / "ab_0000.jsonl.gz", [g1, g2])

            fake_katago = root / "fake_katago.bin"
            fake_model = root / "fake_model.bin.gz"
            fake_katago.write_bytes(b"katago-bin-v1")
            fake_model.write_bytes(b"b24-model-v1")

            # Overlap with output_dir or input_dir fails closed (R1-01)
            for bad_ckpt in (out_dir / "sub", in_dir):
                with self.assertRaisesRegex(ValueError, "MUST NOT overlap"):
                    relabel.main(
                        [
                            "--input-dirs", str(in_dir),
                            "--output-dir", str(out_dir),
                            "--checkpoint-dir", str(bad_ckpt),
                            "--katago", str(fake_katago),
                            "--model", str(fake_model),
                            "--pure-mcts-teacher",
                            "--visits", "400",
                        ]
                    )

            # Unrelated assets inside user-supplied checkpoint_dir MUST survive startup & publish (R1-01)
            ckpt_dir.mkdir()
            unrelated_pt = ckpt_dir / "model.pt"
            unrelated_tmp = ckpt_dir / "other.tmp"
            unrelated_pt.write_bytes(b"keep-me")
            unrelated_tmp.write_bytes(b"keep-tmp")

            # Run 1 in-process (mock mp.Process with a synchronous runner so FakeKataGoProc runs in-process)
            calls = []
            proc_rc = [0]

            class _SyncProc:
                def __init__(self, target, args):
                    self._target = target
                    self._args = args
                    self.exitcode = None
                    self.pid = 12345

                def start(self):
                    fp = _FakeKataGoProc(zero_visits=False, returncode=proc_rc[0])
                    calls.append(fp)
                    with mock.patch.object(relabel.subprocess, "Popen", return_value=fp):
                        self._target(*self._args)
                    self.exitcode = 0

                def is_alive(self):
                    return False

                def join(self, timeout=None):
                    pass

                def terminate(self):
                    pass

                def kill(self):
                    pass

            base_argv = [
                "--input-dirs", str(in_dir),
                "--output-dir", str(out_dir),
                "--checkpoint-dir", str(ckpt_dir),
                "--katago", str(fake_katago),
                "--model", str(fake_model),
                "--shard-prefix", "ab400",
                "--visits", "400",
                "--pure-mcts-teacher",
                "--group-by-game",
                "--drop-draw-cap",
                "--min-ab-record-version", "2",
                "--min-ply", "3",
                "--max-ply", "95",
                "--late-keep-prob", "1.0",
                "--shard-size", "5",
                "--seed", "42",
            ]
            # First run succeeds completely across 2 shards (10 items -> 5 + 5)
            with mock.patch.object(relabel.mp, "Process", _SyncProc), mock.patch.object(relabel.mp, "Queue", queue.Queue):
                relabel.main(base_argv)

            self.assertTrue(unrelated_pt.is_file(), "R1-01: user asset in checkpoint_dir must not be deleted")
            self.assertTrue(unrelated_tmp.is_file(), "R1-01: unrelated .tmp in checkpoint_dir must not be deleted")
            self.assertFalse((ckpt_dir / "plan.json").exists())

            self.assertEqual(len(calls[0].requests_seen), 10)
            manifest = json.loads((out_dir / "relabel_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["status"], "complete")
            self.assertEqual(manifest["rows"], 10)
            self.assertEqual(manifest["num_shards"], 2)
            self.assertTrue(manifest["pure_mcts_teacher"])
            self.assertEqual(manifest["katago_sha256"], relabel.sha256_file(str(fake_katago)))
            self.assertEqual(manifest["model_sha256"], relabel.sha256_file(str(fake_model)))
            self.assertEqual(len(manifest["shard_sha256s"]), 2)
            np.testing.assert_allclose(manifest["mean_wld"], [0.6, 0.2, 0.2], atol=1e-5)

            # Resume: copy shard 0 back into ckpt2 with real matching plan_sha256 -> only shard 1 (5 reqs) runs!
            ckpt2 = root / "ckpt2"
            out_dir2 = root / "tea_out2"
            ckpt2.mkdir()
            (ckpt2 / "plan.json").write_text(json.dumps({"plan_sha256": manifest["plan_sha256"]}), encoding="utf-8")
            (ckpt2 / "ab400_g0_0000.npz.staged").write_bytes((out_dir / "ab400_g0_0000.npz").read_bytes())

            calls.clear()
            argv2 = [a if a != str(out_dir) else str(out_dir2) for a in base_argv]
            argv2 = [a if a != str(ckpt_dir) else str(ckpt2) for a in argv2]
            with mock.patch.object(relabel.mp, "Process", _SyncProc), mock.patch.object(relabel.mp, "Queue", queue.Queue):
                relabel.main(argv2)
            self.assertEqual(len(calls[0].requests_seen), 5)
            m2 = json.loads((out_dir2 / "relabel_manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m2["rows"], 10)
            self.assertEqual(m2["diag"]["resumed_shards"], 1)
            self.assertEqual(m2["diag"]["resumed_rows"], 5)

            # Real parameter drift (--visits 400 -> 401 against REAL saved plan_sha256) fails closed (R1-06)
            ckpt3 = root / "ckpt3"
            ckpt3.mkdir()
            (ckpt3 / "plan.json").write_text(json.dumps({"plan_sha256": manifest["plan_sha256"]}), encoding="utf-8")
            argv3 = [a if a != str(ckpt_dir) else str(ckpt3) for a in base_argv]
            v_idx = argv3.index("--visits") + 1
            argv3[v_idx] = "401"
            argv3.append("--overwrite")
            with self.assertRaisesRegex(RuntimeError, "plan_sha256 mismatch"):
                relabel.main(argv3)

            # Non-zero KataGomo exit invalidates newly staged shards so retry cannot bypass rc != 0 (R1-03)
            ckpt_rc = root / "ckpt_rc"
            out_rc = root / "tea_rc"
            argv_rc = [a if a != str(out_dir) else str(out_rc) for a in base_argv]
            argv_rc = [a if a != str(ckpt_dir) else str(ckpt_rc) for a in argv_rc]
            proc_rc[0] = 7
            with mock.patch.object(relabel.mp, "Process", _SyncProc), mock.patch.object(relabel.mp, "Queue", queue.Queue):
                with self.assertRaisesRegex(RuntimeError, "non-zero code 7"):
                    relabel.main(argv_rc)
            self.assertEqual(list(ckpt_rc.glob("*.npz.staged")), [])

            # Publish rollback restores moved staged files back into staging_dir (R1-05)
            rb_stage = root / "rb_stage"
            rb_out = root / "rb_out"
            rb_stage.mkdir()
            rb_out.mkdir()
            s1, s2 = rb_stage / "a.npz.staged", rb_stage / "b.npz.staged"
            d1, d2 = rb_out / "a.npz", rb_out / "b.npz"
            s1.write_bytes(b"new-a")
            s2.write_bytes(b"new-b")
            d1.write_bytes(b"old-a")
            real_replace = os.replace

            def _fail_on_second(src, dst):
                if os.path.abspath(dst) == os.path.abspath(d2):
                    raise OSError("injected publish error")
                return real_replace(src, dst)

            with mock.patch.object(relabel.os, "replace", side_effect=_fail_on_second):
                with self.assertRaisesRegex(OSError, "injected publish error"):
                    relabel._publish_staged_batch_with_rollback([(str(s1), str(d1)), (str(s2), str(d2))])
            self.assertEqual(d1.read_bytes(), b"old-a")
            self.assertEqual(s1.read_bytes(), b"new-a", "R1-05: rollback must restore staged shard a")
            self.assertEqual(s2.read_bytes(), b"new-b", "R1-05: staged shard b must remain intact")


class TestAbShardSliceAndLab5m05Specs(unittest.TestCase):
    def test_raw_ab_source_spec_shard_slice_validation_and_build_integration(self):
        with self.assertRaisesRegex(ValueError, "shard_start"):
            bd.RawAbSourceSpec(name="ab", src_dir="/tmp", shard_start=-1)
        with self.assertRaisesRegex(ValueError, "shard_end"):
            bd.RawAbSourceSpec(name="ab", src_dir="/tmp", shard_start=5, shard_end=5)
        with self.assertRaisesRegex(ValueError, "shard_end"):
            bd.RawAbSourceSpec(name="ab", src_dir="/tmp", shard_start=0, shard_end=True)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ab_dir = root / "ab"
            tea_dir = root / "tea400"
            out_dir = root / "ds_out"
            ab_dir.mkdir()
            tea_dir.mkdir()

            # Write 2 AB shards; slice [0, 1) should ingest ONLY shard 0
            g0 = _make_v2_ab_game(["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"], op=3)
            g1 = _make_v2_ab_game(["2,2", "2,3", "3,2", "3,3", "4,2", "4,3", "5,2", "5,3", "6,2"], op=3)
            _write_ab_shard(ab_dir / "ab_0000.jsonl.gz", [g0])
            _write_ab_shard(ab_dir / "ab_0001.jsonl.gz", [g1])

            spec_oob = bd.RawAbSourceSpec(name="ab", src_dir=str(ab_dir), default_version=2, shard_start=0, shard_end=3)
            with self.assertRaisesRegex(bd.DatasetAuditError, "shard_end=3 > available shard count 2"):
                bd._select_ab_source_files(spec_oob)

            # Produce pure 400v teacher for shard 0 only
            items, _grps, _st = relabel.extract_ab_items(
                [str(ab_dir / "ab_0000.jsonl.gz")],
                excluded=set(),
                min_ply=3,
                max_ply=95,
                late_ply=55,
                late_keep_prob=1.0,
                drop_draw_cap=True,
                min_ab_record_version=2,
                skip_corrupt_shards=False,
                rng=random.Random(1),
            )
            fake_proc = _FakeKataGoProc(zero_visits=False)
            ret_q: queue.Queue = queue.Queue()
            with mock.patch.object(relabel.subprocess, "Popen", return_value=fake_proc):
                relabel.gpu_worker(
                    0,
                    items,
                    {
                        "katago": "fake",
                        "model": "fake",
                        "output_dir": str(tea_dir),
                        "shard_prefix": "ab400",
                        "visits": 400,
                        "pure_mcts_teacher": True,
                        "shard_size": 100,
                        "batch_size": 16,
                        "analysis_threads": 2,
                        "nn_threads": 1,
                        "ab_cp_temp": 200.0,
                        "raw_policy_weight": 0.0,
                        "raw_policy_max_top1": 0.85,
                        "policy_min_prob": 0.0,
                        "policy_temp": 1.0,
                        "policy_sum": 30000,
                        "response_timeout": 30.0,
                    },
                    ret_q,
                )

            cfg = bd.DatasetBuildConfig(
                output_dir=str(out_dir),
                teacher_sources=[bd.TeacherSourceSpec(name="ab400", src_dir=str(tea_dir), mode="pure_b24_npz")],
                raw_mcts_sources=[],
                raw_ab_sources=[
                    bd.RawAbSourceSpec(
                        name="ab_v4", src_dir=str(ab_dir), default_version=2, shard_start=0, shard_end=1
                    )
                ],
                total_rows=len(items),
                mcts_rows=0,
                ab_rows=len(items),
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                ab_val_kd_alpha=0.75,
                ab_bestmove_policy_weight=0.10,
                ab_policy_temp=0.65,
                min_ab_record_version=2,
                ab_draw_cap_policy="drop_all",
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            mf = bd.run_build(cfg)
            self.assertTrue(mf["audit_pass"])
            self.assertEqual(mf["ab"]["raw_in"], len(items))
            self.assertEqual(mf["ab"]["teacher_hit"], len(items))
            self.assertAlmostEqual(mf["ab"]["hit_rate"], 1.0, places=6)
            np.testing.assert_allclose(mf["ab"]["teacher_mean_wld"], [0.60, 0.20, 0.20], atol=1e-4)

            # _verify_reusable_dataset must catch shard_end mismatch AND accept legacy manifests lacking shard_start/shard_end
            exp_cfg = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))["config"]
            runner._verify_reusable_dataset(out_dir, expected_cfg=exp_cfg, verify_hashes=True)

            bad_cfg = json.loads(json.dumps(exp_cfg))
            bad_cfg["raw_ab_sources"][0]["shard_end"] = 2
            with self.assertRaisesRegex(RuntimeError, "raw_ab_sources"):
                runner._verify_reusable_dataset(out_dir, expected_cfg=bad_cfg, verify_hashes=False)

            # Legacy compatibility: manifest without shard_start/shard_end matches expected_cfg with default (0, None)
            mf_path = out_dir / "manifest.json"
            mf_data = json.loads(mf_path.read_text(encoding="utf-8"))
            mf_data["config"]["raw_ab_sources"][0].pop("shard_start", None)
            mf_data["config"]["raw_ab_sources"][0].pop("shard_end", None)
            mf_path.write_text(json.dumps(mf_data), encoding="utf-8")
            legacy_exp = json.loads(json.dumps(exp_cfg))
            legacy_exp["raw_ab_sources"][0]["shard_start"] = 0
            legacy_exp["raw_ab_sources"][0]["shard_end"] = None
            runner._verify_reusable_dataset(out_dir, expected_cfg=legacy_exp, verify_hashes=False)

    def test_lab5m_05_ab400v_spec_and_registry(self):
        reg = lineage.load_registry(lineage.DEFAULT_REGISTRY_PATH)
        self.assertIn("TEACHER-ab-v4-400v-s350", reg["pools"])
        t400 = reg["pools"]["TEACHER-ab-v4-400v-s350"]
        self.assertEqual(t400["kind"], "teacher")
        self.assertEqual(t400["status"], "active")
        self.assertTrue(t400["mainline"])

        base_spec_dir = ROOT / "experiments" / "lab5m_00_base"
        cand_spec_dir = ROOT / "experiments" / "lab5m_05_ab400v"
        cand_spec = runner.load_experiment_spec(cand_spec_dir / "experiment.yaml")
        self.assertEqual(cand_spec["experiment_id"], "lab5m_05_ab400v")

        base_ds = bd.load_yaml_strict((base_spec_dir / "dataset.yaml").read_text(encoding="utf-8"))
        cand_ds = bd.load_yaml_strict((cand_spec_dir / "dataset.yaml").read_text(encoding="utf-8"))
        # Every scalar dataset hyperparam matches lab5m_00_base identically
        for k in (
            "total_rows", "mcts_rows", "ab_rows", "ply_lt55_frac", "ply_ge55_frac", "kd_alpha",
            "mcts_val_kd_alpha", "mcts_pol_kd_alpha", "mcts_pol_late_temp", "mcts_td0_weight",
            "mcts_max_ply", "mcts_parity_policy", "mcts_draw_keep_prob", "ab_wm_kd_alpha",
            "ab_val_kd_alpha", "ab_td0_weight", "ab_bestmove_policy_weight", "ab_policy_temp",
            "ab_cp_temp", "ab_mate_thresh", "ab_bd_policy", "ab_max_ply", "ab_draw_cap_policy",
            "ab_draw_keep_prob", "min_ab_record_version", "seed",
        ):
            self.assertEqual(cand_ds[k], base_ds[k], f"Mismatch on control key {k}")

        # Only AB teacher (pure_b24_npz, 400v, target_scope=ab) and MCTS teachers (target_scope=mcts) + AB shard slice [0, 350) differ
        for m_ts in cand_ds["teacher_sources"][:-1]:
            self.assertEqual(m_ts["target_scope"], "mcts")
        self.assertEqual(cand_ds["teacher_sources"][-1]["name"], "teacher_ab_v4_400v_s350")
        self.assertEqual(cand_ds["teacher_sources"][-1]["mode"], "pure_b24_npz")
        self.assertEqual(cand_ds["teacher_sources"][-1]["target_scope"], "ab")
        self.assertEqual(cand_ds["teacher_sources"][-1]["pool_id"], "TEACHER-ab-v4-400v-s350")
        self.assertEqual(cand_ds["raw_ab_sources"][0]["shard_start"], 0)
        self.assertEqual(cand_ds["raw_ab_sources"][0]["shard_end"], 350)

        # Registry validation passes cleanly
        lineage.validate_sources_against_registry(
            mcts_sources=cand_ds["raw_mcts_sources"],
            ab_sources=cand_ds["raw_ab_sources"],
            teacher_sources=cand_ds["teacher_sources"],
            registry=reg,
            allow_deprecated=False,
            allow_quarantined=False,
            min_ab_record_version=2,
        )

    def test_teacher_target_scope_isolates_shared_board_between_mcts_0v_and_ab_400v(self):
        """R1-02 regression: identical board in both MCTS and AB MUST receive its own scoped teacher WLD & policy."""
        with self.assertRaisesRegex(ValueError, "target_scope"):
            bd.TeacherSourceSpec(name="bad", src_dir="/tmp", mode="pure_b24_npz", target_scope="invalid")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mcts_dir = root / "mcts"
            ab_dir = root / "ab"
            tea_mcts_dir = root / "tea_mcts"
            tea_ab_dir = root / "tea_ab"
            tea_cache_dir = root / "tea_cache"
            out_dir = root / "ds_scoped"
            for d in (mcts_dir, ab_dir, tea_mcts_dir, tea_ab_dir):
                d.mkdir()

            # Shared 4-stone legal board (own=Black: (7,7),(8,7); opp=White: (7,8),(8,8))
            g_shared = _make_v2_ab_game(
                ["7,7", "7,8", "8,7", "8,8", "9,7", "9,8", "10,7", "10,8", "11,7"],
                op=4,
                winner="B",
                end="five",
            )
            _write_ab_shard(ab_dir / "ab_0000.jsonl.gz", [g_shared])

            # Construct exact ply 4..8 boards of g_shared for BOTH teachers (0v MCTS teacher vs 400v AB teacher)
            idxs = [int(s.split(",")[1]) * 15 + int(s.split(",")[0]) for s in g_shared["mv"]]
            bns = []
            for ply in range(4, 9):
                b_pts = idxs[0:ply:2]
                w_pts = idxs[1:ply:2]
                own = b_pts if (ply % 2 == 0) else w_pts
                opp = w_pts if (ply % 2 == 0) else b_pts
                bns.append(relabel.pack_board_row(own, opp))
            bn_arr = np.stack(bns, axis=0)
            n = len(bn_arr)

            # Raw MCTS shard with those exact 5 boards
            gi_m = np.zeros((n, 19), dtype=np.float32)
            gi_m[:, 5] = np.array([-1.0 if (ply % 2 == 0) else 1.0 for ply in range(4, 9)], dtype=np.float32)
            gt_m = np.zeros((n, 64), dtype=np.float32)
            gt_m[:, 0:3] = [0.5, 0.3, 0.2]
            gt_m[:, 16:19] = [0.5, 0.3, 0.2]
            gt_m[:, 25] = 1.0
            gt_m[:, 26] = 1.0
            pt_m = np.zeros((n, 2, 226), dtype=np.int16)
            pt_m[:, 0, 0] = 30000
            np.savez_compressed(
                mcts_dir / "m0.npz",
                binaryInputNCHWPacked=bn_arr,
                globalInputNC=gi_m,
                globalTargetsNC=gt_m,
                policyTargetsNCMove=pt_m,
            )

            # MCTS 0v evalraw teacher: WLD = [0.10, 0.80, 0.10], policy concentrates on cell 1
            pol_m_tea = np.zeros((n, 225), dtype=np.float32)
            pol_m_tea[:, 1] = 1.0
            np.savez_compressed(
                tea_mcts_dir / "tm0.npz",
                binaryInputNCHWPacked=bn_arr,
                teacher_val=np.tile(np.array([0.10, 0.80, 0.10], dtype=np.float32), (n, 1)),
                teacher_pol=pol_m_tea,
            )

            # AB 400v pure_b24_npz teacher: WLD = [0.60, 0.20, 0.20], policy concentrates on cell 2
            gt_a = np.zeros((n, 64), dtype=np.float32)
            gt_a[:, 16:19] = [0.60, 0.20, 0.20]
            pt_a = np.zeros((n, 2, 226), dtype=np.int16)
            pt_a[:, 0, 2] = 30000
            np.savez_compressed(
                tea_ab_dir / "ta0.npz",
                binaryInputNCHWPacked=bn_arr,
                globalInputNC=np.zeros((n, 19), dtype=np.float32),
                globalTargetsNC=gt_a,
                policyTargetsNCMove=pt_a,
            )

            cfg = bd.DatasetBuildConfig(
                output_dir=str(out_dir),
                teacher_cache_dir=str(tea_cache_dir),
                teacher_sources=[
                    bd.TeacherSourceSpec(
                        name="tea_mcts_0v", src_dir=str(tea_mcts_dir), mode="evalraw_npz", target_scope="mcts"
                    ),
                    bd.TeacherSourceSpec(
                        name="tea_ab_400v", src_dir=str(tea_ab_dir), mode="pure_b24_npz", target_scope="ab"
                    ),
                ],
                raw_mcts_sources=[bd.RawMctsSourceSpec(name="mcts", src_dir=str(mcts_dir))],
                raw_ab_sources=[bd.RawAbSourceSpec(name="ab", src_dir=str(ab_dir), default_version=2)],
                total_rows=2 * n,
                mcts_rows=n,
                ab_rows=n,
                ply_lt55_frac=1.0,
                ply_ge55_frac=0.0,
                mcts_parity_policy="drop_invalid",
                min_ab_record_version=2,
                workers=1,
                overwrite=True,
                auto_profile=False,
            )
            mf = bd.run_build(cfg)
            self.assertTrue(mf["audit_pass"])
            np.testing.assert_allclose(mf["mcts"]["teacher_mean_wld"], [0.10, 0.80, 0.10], atol=1e-4)
            np.testing.assert_allclose(mf["ab"]["teacher_mean_wld"], [0.60, 0.20, 0.20], atol=1e-4)

            # Verify emitted policies ALSO received disjoint scoped teachers on exact D4-canonical cells (R2-01):
            # Compute expected canonical cell of cell 1 (MCTS 0v teacher) vs cell 2 (AB 400v teacher) for every board.
            perms, inv_perms = bd._build_d4_tables()
            _, _, _, syms = bd.canonicalize_boards_and_policies(bn_arr, np.zeros((n, 225), dtype=np.float32), inv_perms)
            expected_mcts_cells = {int(perms[int(s)][1]) for s in syms}
            expected_ab_cells = {int(perms[int(s)][2]) for s in syms}
            self.assertTrue(expected_mcts_cells.isdisjoint(expected_ab_cells))

            mcts_pol_hits = 0
            ab_pol_hits = 0
            for sp in sorted(out_dir.glob("*.npz")):
                with np.load(sp) as z:
                    p = z["policyTargetsNCMove"][:, 0, :225].astype(np.float32) / 30000.0
                    for row in p:
                        am = int(np.argmax(row))
                        mv = float(row[am])
                        if abs(mv - 0.75) < 0.02 and am in expected_mcts_cells:
                            mcts_pol_hits += 1
                        elif abs(mv - 1.00) < 0.02 and am in expected_ab_cells:
                            ab_pol_hits += 1
            self.assertEqual((mcts_pol_hits, ab_pol_hits), (n, n))

            # Second run hitting persistent teacher_cache_dir MUST hit cache AND preserve exact scoped separation!
            mf2 = bd.run_build(cfg)
            self.assertTrue(mf2["audit_pass"])
            self.assertTrue(mf2["phase1_teachers"].get("cache_hit"))
            np.testing.assert_allclose(mf2["mcts"]["teacher_mean_wld"], [0.10, 0.80, 0.10], atol=1e-4)
            np.testing.assert_allclose(mf2["ab"]["teacher_mean_wld"], [0.60, 0.20, 0.20], atol=1e-4)


if __name__ == "__main__":
    unittest.main()
