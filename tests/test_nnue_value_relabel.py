#!/usr/bin/env python3
"""Unit tests for diagnostic offline NNUE Value relabeling, Momoku UCI WDL->WLD cross-check,
compile command completeness, rollback-safe publish, source/output audit verification,
run_experiment value_relabel guards, and lab5m_09_offval100 spec parity."""
from __future__ import annotations

import json
import os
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
from datagen import nnue_value_relabel as vr  # noqa: E402
from scripts import run_experiment as runner  # noqa: E402


def _pack_board(own_cells: list[int], opp_cells: list[int]) -> np.ndarray:
    planes = np.zeros((3, bd.HW), dtype=np.uint8)
    planes[0, :] = 1
    if own_cells:
        planes[1, own_cells] = 1
    if opp_cells:
        planes[2, opp_cells] = 1
    return np.packbits(planes, axis=1, bitorder="big")


def _make_audited_source_dataset(
    ds_dir: Path,
    *,
    prefix: str = "src",
    build_id: str = "20261225T000000Z_deadbeef",
    two_shards: bool = False,
    pol_cell_row0: int = 8 * 15 + 7,
) -> dict:
    ds_dir.mkdir(parents=True, exist_ok=True)
    # Asymmetric legal Freestyle boards covering cross-byte bits and cell 224 (14,14):
    # Row 0 (ply 2, even -> stm=-1): B(own)=[(0,0)=0], W(opp)=[(14,14)=224]
    # Row 1 (ply 3, odd -> stm=+1): W(own)=[(2,1)=17], B(opp)=[(7,0)=7, (14,14)=224]
    b0 = _pack_board([0], [224])
    b1 = _pack_board([17], [7, 224])
    old_wld_0 = np.array([[0.50, 0.30, 0.20]], dtype=np.float32)
    old_wld_1 = np.array([[0.20, 0.60, 0.20]], dtype=np.float32)

    def _write_shard(name: str, boards: list[np.ndarray], stms: list[int], wlds: np.ndarray, pols: list[dict[int, int]]) -> str:
        n = len(boards)
        bn = np.stack(boards, axis=0)
        gi = np.array([[s] for s in stms], dtype=np.int8)
        gt = np.zeros((n, 27), dtype=np.float32)
        for slot in vr.TD_VALUE_SLOTS:
            gt[:, slot : slot + 3] = wlds
        gt[:, 25:27] = 1.0
        pt = np.zeros((n, 1, bd.HW + 1), dtype=np.int16)
        for i, mp in enumerate(pols):
            for c, val in mp.items():
                pt[i, 0, c] = val
        sp = ds_dir / name
        np.savez(
            sp,
            binaryInputNCHWPacked=bn,
            globalInputNC=gi,
            globalTargetsNC=gt,
            policyTargetsNCMove=pt,
        )
        return bd.sha256_file(sp)

    shard_shas: dict[str, str] = {}
    if two_shards:
        # Shard 0 has only even ply; shard 1 has only odd ply (tests cross-shard balanced UCI sampling, R1-05)
        shard_shas[f"{prefix}_0000.npz"] = _write_shard(
            f"{prefix}_0000.npz", [b0], [-1], old_wld_0, [{pol_cell_row0: 20000, 6 * 15 + 7: 10000}]
        )
        shard_shas[f"{prefix}_0001.npz"] = _write_shard(
            f"{prefix}_0001.npz", [b1], [1], old_wld_1, [{8 * 15 + 8: 30000}]
        )
    else:
        shard_shas[f"{prefix}_0000.npz"] = _write_shard(
            f"{prefix}_0000.npz",
            [b0, b1],
            [-1, 1],
            np.concatenate([old_wld_0, old_wld_1], axis=0),
            [{pol_cell_row0: 20000, 6 * 15 + 7: 10000}, {8 * 15 + 8: 30000}],
        )

    audit = {
        "schema_version": 1,
        "build_id": build_id,
        "pass": True,
        "violations": [],
        "total_rows": 2,
        "num_shards": len(shard_shas),
        "shard_sha256s": shard_shas,
        "mean_wld": [0.35, 0.45, 0.20],
        "invariants": {"non_standard_parity_rows": 0},
    }
    manifest = {
        "schema_version": 1,
        "build_id": build_id,
        "config": {
            "output_dir": str(ds_dir),
            "shard_prefix": prefix,
            "total_rows": 2,
            "mcts_rows": 1,
            "ab_rows": 1,
            "policy_sum": 30000,
            "mcts_parity_policy": "drop_invalid",
        },
        "audit_pass": True,
        "total_written": 2,
        "num_shards": len(shard_shas),
        "mean_wld": [0.35, 0.45, 0.20],
    }
    (ds_dir / "audit.json").write_text(json.dumps(audit), encoding="utf-8")
    (ds_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


class _ExactCoordFakeMomokuUci:
    """Mock Momoku UCI `eval` subprocess keyed by EXACT reconstructed move sequence (R1-09)."""

    def __init__(self, wdl_by_moves: dict[tuple[str, ...], tuple[int, int, int]]):
        self.wdl_by_moves = wdl_by_moves
        self._out: list[str] = []
        self._moves: tuple[str, ...] = ()
        self.seen_moves: list[tuple[str, ...]] = []

        class _Stdin:
            def __init__(self, parent):
                self.parent = parent

            def write(self, data: str):
                for ln in data.splitlines():
                    ln = ln.strip()
                    if ln == "isready":
                        self.parent._out.append("readyok\n")
                    elif ln.startswith("position startpos moves "):
                        self.parent._moves = tuple(ln.split("moves ", 1)[1].split())
                        self.parent.seen_moves.append(self.parent._moves)
                    elif ln == "eval":
                        if self.parent._moves not in self.parent.wdl_by_moves:
                            self.parent._out.append(f"info eval cp 0 wdl 0 0 0 nnue 0\n")
                        else:
                            w, d, l = self.parent.wdl_by_moves[self.parent._moves]
                            self.parent._out.append(f"info eval cp 0 wdl {w} {d} {l} nnue 1\n")

            def flush(self):
                pass

        self.stdin = _Stdin(self)

    @property
    def stdout(self):
        while self._out:
            yield self._out.pop(0)

    def wait(self, timeout=None):
        return 0

    def poll(self):
        return 0

    def kill(self):
        pass


class TestNnueValueRelabel(unittest.TestCase):
    def test_compile_cmd_includes_backend_avx2_and_lz4(self):
        """R1-01 regression: ensure_batch_eval_binary MUST compile backends/backend_avx2.cpp."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            momoku_root = root / "momoku"
            nnue_dir = momoku_root / "src" / "nnue"
            (nnue_dir / "backends").mkdir(parents=True)
            for fn in ("network.cpp", "nnue_accumulator.cpp", "weights.cpp", "weight_stream.cpp", "backends/backend_avx2.cpp"):
                (nnue_dir / fn).write_text("// stub\n", encoding="utf-8")
            lz4_a = momoku_root / "build" / "third_party" / "lz4" / "liblz4.a"
            lz4_a.parent.mkdir(parents=True)
            lz4_a.write_bytes(b"stub-lz4")
            eng = momoku_root / "build" / "bin" / "momoku"
            eng.parent.mkdir(parents=True)
            eng.write_bytes(b"stub-eng")

            captured_cmds: list[list[str]] = []

            def _fake_run(cmd, **kwargs):
                captured_cmds.append(list(cmd))
                out_idx = cmd.index("-o") + 1
                Path(cmd[out_idx]).write_bytes(b"fake-bin")
                return mock.Mock(returncode=0, stderr="")

            with mock.patch.object(vr.subprocess, "run", side_effect=_fake_run):
                bin_path = vr.ensure_batch_eval_binary(eng, root / "cache")
            self.assertTrue(bin_path.is_file())
            self.assertEqual(len(captured_cmds), 1)
            self.assertTrue(any(str(p).endswith("backend_avx2.cpp") for p in captured_cmds[0]))
            self.assertIn(str(lz4_a), captured_cmds[0])

    def test_relabel_bit_exact_cross_shard_uci_coords_old_mean_wld_and_profile_provenance(self):
        """Covers R1-05 (cross-shard even+odd), R1-06 (old_mean_wld + profile provenance), R1-09 (exact B/W coords)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "ds_src"
            dst_dir = root / "ds_dst"
            w_path = root / "official.bin.lz4"
            w_path.write_bytes(b"fake-official-weight")
            _make_audited_source_dataset(src_dir, two_shards=True)

            # Exact reconstructed move orders:
            # Row 0 (even ply 2): B=(0,0) -> W=(14,14)
            # Row 1 (odd ply 3): B=(7,0) -> W=(2,1) -> B=(14,14)
            mv_even = ("0,0", "14,14")
            mv_odd = ("7,0", "2,1", "14,14")
            wld_even = np.array([[0.80, 0.10, 0.10]], dtype=np.float32)  # KataGo [W,L,D]
            wld_odd = np.array([[0.10, 0.20, 0.70]], dtype=np.float32)   # KataGo [W,L,D]

            def _eval(own_opp: np.ndarray) -> np.ndarray:
                unp = np.unpackbits(own_opp, axis=2, bitorder="big")[:, :, : bd.HW]
                plys = unp.sum(axis=(1, 2))
                return np.concatenate([wld_even if p == 2 else wld_odd for p in plys], axis=0)

            # Momoku UCI prints [W, D, L] in permille
            fake_uci = _ExactCoordFakeMomokuUci({mv_even: (800, 100, 100), mv_odd: (100, 700, 200)})
            with mock.patch.object(vr.subprocess, "Popen", return_value=fake_uci):
                mf = vr.relabel_dataset_values(
                    src_dataset=src_dir,
                    dst_dataset=dst_dir,
                    weight_path=w_path,
                    beta=0.5,
                    shard_prefix="rel",
                    evaluator=_eval,
                    engine_path=root / "fake_momoku",
                    crosscheck_samples=10,
                    overwrite=True,
                )

            self.assertTrue(mf["audit_pass"])
            self.assertEqual(fake_uci.seen_moves, [mv_even, mv_odd])
            self.assertEqual(mf["value_relabel"]["crosscheck"]["even_ply_checked"], 1)
            self.assertEqual(mf["value_relabel"]["crosscheck"]["odd_ply_checked"], 1)

            # R1-06: old_mean_wld MUST equal original [0.35, 0.45, 0.20], NOT overwritten new_mean_wld!
            np.testing.assert_allclose(mf["value_relabel"]["old_mean_wld"], [0.35, 0.45, 0.20], atol=1e-4)
            np.testing.assert_allclose(mf["value_relabel"]["nnue_mean_wld"], [0.45, 0.15, 0.40], atol=1e-4)
            np.testing.assert_allclose(mf["value_relabel"]["new_mean_wld"], [0.40, 0.30, 0.30], atol=1e-4)

            prof = json.loads((dst_dir / "profile.json").read_text(encoding="utf-8"))
            self.assertTrue(prof["provenance"]["value_relabel"]["diagnostic_only"])
            self.assertEqual(prof["provenance"]["value_relabel"]["beta"], 0.5)

            for idx, exp_nnue in ((0, wld_even), (1, wld_odd)):
                with np.load(src_dir / f"src_000{idx}.npz") as zs, np.load(dst_dir / f"rel_000{idx}.npz") as zd:
                    np.testing.assert_array_equal(zd["binaryInputNCHWPacked"], zs["binaryInputNCHWPacked"])
                    np.testing.assert_array_equal(zd["globalInputNC"], zs["globalInputNC"])
                    np.testing.assert_array_equal(zd["policyTargetsNCMove"], zs["policyTargetsNCMove"])
                    exp_wld = 0.5 * zs["globalTargetsNC"][:, 0:3] + 0.5 * exp_nnue
                    for slot in vr.TD_VALUE_SLOTS:
                        np.testing.assert_allclose(zd["globalTargetsNC"][:, slot : slot + 3], exp_wld, atol=1e-6)

            # Swapped WDL/WLD in UCI cross-check MUST fail closed!
            bad_uci = _ExactCoordFakeMomokuUci({mv_even: (800, 100, 100), mv_odd: (100, 200, 700)})
            with mock.patch.object(vr.subprocess, "Popen", return_value=bad_uci):
                with self.assertRaisesRegex(RuntimeError, "cross-check FAILED"):
                    vr.relabel_dataset_values(
                        src_dataset=src_dir,
                        dst_dataset=root / "ds_bad",
                        weight_path=w_path,
                        beta=1.0,
                        shard_prefix="bad",
                        evaluator=_eval,
                        engine_path=root / "fake_momoku",
                        crosscheck_samples=10,
                        overwrite=True,
                    )

    def test_corrupted_source_and_publish_rollback_and_reuse_source_binding(self):
        """Covers R1-02 (rollback + foreign prefix), R1-03 (source SHA + staged audit), R1-04 (source identity binding), R1-09 (weight SHA)."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "ds_src"
            dst_dir = root / "ds_dst"
            w_path = root / "official.bin.lz4"
            w_path.write_bytes(b"fake-official-weight-v1")
            _make_audited_source_dataset(src_dir, two_shards=True)

            mv_even = ("0,0", "14,14")
            mv_odd = ("7,0", "2,1", "14,14")
            wld_even = np.array([[0.70, 0.20, 0.10]], dtype=np.float32)
            wld_odd = np.array([[0.30, 0.40, 0.30]], dtype=np.float32)

            def _eval(own_opp: np.ndarray) -> np.ndarray:
                unp = np.unpackbits(own_opp, axis=2, bitorder="big")[:, :, : bd.HW]
                plys = unp.sum(axis=(1, 2))
                return np.concatenate([wld_even if p == 2 else wld_odd for p in plys], axis=0)

            def _run_ok(out_d: Path, prefix: str = "rel", beta: float = 1.0, overwrite: bool = True):
                fake_uci = _ExactCoordFakeMomokuUci({mv_even: (700, 100, 200), mv_odd: (300, 300, 400)})
                with mock.patch.object(vr.subprocess, "Popen", return_value=fake_uci):
                    return vr.relabel_dataset_values(
                        src_dataset=src_dir,
                        dst_dataset=out_d,
                        weight_path=w_path,
                        beta=beta,
                        shard_prefix=prefix,
                        evaluator=_eval,
                        engine_path=root / "fake_momoku",
                        crosscheck_samples=10,
                        overwrite=overwrite,
                    )

            # 0. R2-01 + R2-03: fresh directory MUST succeed with overwrite=False (ignoring .build.lock),
            #    re-running without overwrite MUST fail; overlap & invalid beta MUST fail closed.
            mf1 = _run_ok(dst_dir, prefix="rel", beta=1.0, overwrite=False)
            orig_bid = mf1["build_id"]
            with self.assertRaisesRegex(FileExistsError, "already non-empty"):
                _run_ok(dst_dir, prefix="rel", beta=1.0, overwrite=False)
            with self.assertRaisesRegex(ValueError, "overlaps"):
                _run_ok(src_dir, prefix="rel", beta=1.0, overwrite=True)
            for bad_b in (0.0, -0.1, 1.1, float("nan"), True):
                with self.assertRaises(ValueError):
                    _run_ok(root / "ds_bad_beta", prefix="rel", beta=bad_b, overwrite=True)

            # 2. R1-02: unmanaged/foreign .npz MUST fail closed without modifying dst_dir;
            #    while changing shard_prefix on a clean managed dir cleanly removes old-prefix shards.
            foreign = dst_dir / "stranger.npz"
            foreign.write_bytes(b"foreign")
            with self.assertRaisesRegex(bd.DatasetAuditError, "unmanaged or foreign-prefix"):
                _run_ok(dst_dir, prefix="rel", beta=1.0)
            foreign.unlink()

            mf_reprefix = _run_ok(dst_dir, prefix="other_prefix", beta=1.0)
            self.assertEqual(sorted(p.name for p in dst_dir.glob("*.npz")), ["other_prefix_0000.npz", "other_prefix_0001.npz"])
            orig_bid = mf_reprefix["build_id"]

            # 3. R1-02: injected os.replace failure mid-publish MUST roll back and restore original 2-shard dataset!
            real_replace = os.replace
            replace_calls = {"n": 0}

            def _fail_on_second_shard(src, dst):
                if str(dst).endswith("rel_0001.npz") and ".stage_pub_" in str(src):
                    replace_calls["n"] += 1
                    raise OSError("injected disk error on second shard")
                return real_replace(src, dst)

            with mock.patch.object(bd.os, "replace", side_effect=_fail_on_second_shard):
                with self.assertRaisesRegex(OSError, "injected disk error"):
                    _run_ok(dst_dir, prefix="rel", beta=0.5)
            self.assertEqual(replace_calls["n"], 1)
            # Original dataset MUST still be intact & verified!
            self.assertEqual(sorted(p.name for p in dst_dir.glob("*.npz")), ["other_prefix_0000.npz", "other_prefix_0001.npz"])
            restored_mf = json.loads((dst_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(restored_mf["build_id"], orig_bid)
            exp_vr = {"diagnostic_only": True, "beta": 1.0, "weight": str(w_path), "source_dataset": str(src_dir)}
            runner._verify_reusable_dataset(dst_dir, expected_cfg=None, verify_hashes=True, expected_value_relabel=exp_vr)

            # 4. Non-relabel experiment MUST refuse diagnostic dataset
            with self.assertRaisesRegex(RuntimeError, "cannot be reused by a non-relabel experiment"):
                runner._verify_reusable_dataset(dst_dir, expected_cfg=None, verify_hashes=True, expected_value_relabel=None)

            # 5. R1-09 + R2-03: Weight SHA-256 mismatch & beta mismatch MUST fail reuse!
            with self.assertRaisesRegex(RuntimeError, "value_relabel.beta"):
                runner._verify_reusable_dataset(
                    dst_dir,
                    expected_cfg=None,
                    verify_hashes=False,
                    expected_value_relabel={**exp_vr, "beta": 0.5},
                )
            w_path.write_bytes(b"different-official-weight-v2")
            with self.assertRaisesRegex(RuntimeError, "weight_sha256"):
                runner._verify_reusable_dataset(dst_dir, expected_cfg=None, verify_hashes=False, expected_value_relabel=exp_vr)
            w_path.write_bytes(b"fake-official-weight-v1")

            # 6. R1-04: Rebuilding source dataset in place MUST invalidate stale relabeled dataset reuse!
            _make_audited_source_dataset(
                src_dir, two_shards=True, build_id="20261225T010101Z_newsrc00", pol_cell_row0=10
            )
            with self.assertRaisesRegex(RuntimeError, "source provenance mismatch"):
                runner._verify_reusable_dataset(dst_dir, expected_cfg=None, verify_hashes=False, expected_value_relabel=exp_vr)

            # 7. R1-03: Corrupting a source shard (SHA-256 mismatch) MUST fail closed before relabeling!
            bad_src = root / "ds_corrupt_src"
            _make_audited_source_dataset(bad_src, two_shards=False)
            (bad_src / "src_0000.npz").write_bytes(b"corrupted-npz-bytes")
            with self.assertRaisesRegex(bd.DatasetAuditError, "Source dataset audit verification failed"):
                vr.relabel_dataset_values(
                    src_dataset=bad_src,
                    dst_dataset=root / "ds_from_corrupt",
                    weight_path=w_path,
                    beta=1.0,
                    shard_prefix="bad",
                    evaluator=_eval,
                    engine_path=root / "fake_momoku",
                    crosscheck_samples=10,
                    overwrite=True,
                )

    def test_lab5m_09_offval100_spec_parity(self):
        base_dir = ROOT / "experiments" / "lab5m_00_base"
        cand_dir = ROOT / "experiments" / "lab5m_09_offval100"
        spec = runner.load_experiment_spec(cand_dir / "experiment.yaml")
        self.assertEqual(spec["experiment_id"], "lab5m_09_offval100")
        self.assertEqual(spec["dataset_mode"], "value_relabel")
        self.assertTrue(spec["value_relabel"]["diagnostic_only"])
        self.assertEqual(spec["value_relabel"]["beta"], 1.0)
        self.assertEqual(spec["value_relabel"]["source_dataset"], "${DATASETS_ROOT}/ds_lab5m_00_base")

        base_ds = bd.load_yaml_strict((base_dir / "dataset.yaml").read_text(encoding="utf-8"))
        cand_ds = bd.load_yaml_strict((cand_dir / "dataset.yaml").read_text(encoding="utf-8"))
        ignore = {"output_dir", "shard_prefix"}
        self.assertEqual(
            {k: v for k, v in cand_ds.items() if k not in ignore},
            {k: v for k, v in base_ds.items() if k not in ignore},
        )
        for stage_file in ("stage1.yaml", "stage2.yaml"):
            s_base = bd.load_yaml_strict((base_dir / stage_file).read_text(encoding="utf-8"))
            s_cand = bd.load_yaml_strict((cand_dir / stage_file).read_text(encoding="utf-8"))
            self.assertEqual(s_cand["train_datas"], ["${DATASETS_ROOT}/ds_lab5m_09_offval100"])
            self.assertEqual(
                {k: v for k, v in s_cand.items() if k != "train_datas"},
                {k: v for k, v in s_base.items() if k != "train_datas"},
            )

    def test_runner_value_relabel_checks_pinned_source_build_id_before_overwrite(self):
        """R2-02: Stage 2 value_relabel must fail on pinned source_dataset_build_id mismatch BEFORE calling relabeler."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_root = root / "datasets"
            src_dir = ds_root / "ds_lab5m_00_base"
            _make_audited_source_dataset(src_dir, two_shards=True, build_id="20261224T103811Z_actual00")
            # Minimal valid experiment spec dir pointing to a mismatched source_dataset_build_id.
            exp_dir = root / "exp_r202"
            exp_dir.mkdir(parents=True)
            base_dir = ROOT / "experiments" / "lab5m_09_offval100"
            for fn in ("dataset.yaml", "stage1.yaml", "stage2.yaml"):
                (exp_dir / fn).write_text((base_dir / fn).read_text(encoding="utf-8"), encoding="utf-8")
            spec_obj = bd.load_yaml_strict((base_dir / "experiment.yaml").read_text(encoding="utf-8"))
            spec_obj["value_relabel"]["source_dataset_build_id"] = "20261224T103811Z_expected"
            spec_p = exp_dir / "experiment.yaml"
            import yaml
            spec_p.write_text(yaml.safe_dump(spec_obj, sort_keys=False), encoding="utf-8")

            with mock.patch.object(runner, "check_git_clean", return_value={"commit": "deadbeef", "dirty": False, "branch": "test"}), \
                 mock.patch.object(runner, "_verify_reusable_dataset", return_value={"build_id": "20261224T103811Z_actual00"}) as m_ver, \
                 mock.patch.object(runner, "_run_cmd") as m_cmd:
                with self.assertRaisesRegex(RuntimeError, "pinned value_relabel.source_dataset_build_id"):
                    runner.run_experiment(
                        spec_path=spec_p,
                        pools_root=root / "pools",
                        datasets_root=ds_root,
                        runs_root=root / "runs",
                        assets_root=root / "assets",
                        engine_path=None,
                        python_bin=sys.executable,
                        accelerate_bin=None,
                        use_canhazgpu=False,
                        stages=["build"],
                        allow_dirty=True,
                        reuse_dataset=False,
                        momoku_samples=0,
                        dry_run=False,
                    )
                m_ver.assert_called_once()
                m_cmd.assert_not_called()


if __name__ == "__main__":
    unittest.main()
