import argparse
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml

from training.models.mix9.__main__ import build_launch_env, launch, recipe
from training.models.mix9.preflight import (
    PROFILES,
    PreflightError,
    code_fingerprint,
    main as preflight_main,
    parse_size_gib,
    validate_parity_stamp,
    validate_training_plan,
)


def _valid_pair(profile="5090", mode="full", dataset_type="gpu_katago_tensor"):
    settings, (s1, s2) = recipe(
        profile, mode, None, None, Path("data"), Path("output"), dataset_type=dataset_type
    )
    env = build_launch_env(
        {},
        Path("trainer"),
        Path("output"),
        Path("output/model.bin.lz4"),
        settings,
    )
    return settings, s1, s2, env


class Mix9PackageTests(unittest.TestCase):
    def test_default_verified_recipe_on_5090_and_5090dv2(self):
        self.assertEqual(set(PROFILES), {"5090", "5090dv2"})
        expected = [
            ("5090", "graph-fused", "flash", True, "36GiB", 8),
            ("5090dv2", "graph-fused", "flash", True, "9GiB", 6),
        ]
        for profile, backend, vq, triton, cache, workers in expected:
            settings, (s1, s2) = recipe(profile, "full", None, None, Path("data"), Path("output"))
            self.assertEqual(settings["backend"], backend)
            self.assertEqual(settings["vq"], vq)
            self.assertEqual(settings["s1_batch_size"], 2048)
            self.assertEqual(settings["s2_batch_size"], 8192)
            self.assertEqual(settings["dynamo_mode"], "reduce-overhead")
            self.assertEqual(settings["dataset_type"], "gpu_katago_tensor")
            self.assertEqual(s1["dataset_type"], "gpu_katago_tensor")
            self.assertEqual(s2["dataset_type"], "gpu_katago_tensor")
            self.assertEqual(s1["val_dataset_type"], "batched_katago_numpy")
            self.assertEqual(s1["data_pipelines"], {})
            self.assertEqual(s2["data_pipelines"], {})
            self.assertNotIn("data_pipeline", s1)
            self.assertEqual(s1["cuda_prefetch_batches"], 0)
            self.assertEqual(s2["model_args"]["accelerated_search"], triton)
            self.assertNotIn("accelerated_search", s1["model_args"])
            self.assertEqual([s1["iterations"], s2["iterations"]], [400000, 40000])
            self.assertEqual(s1["batch_size"], 2048)
            self.assertEqual(s2["batch_size"], 8192)
            self.assertAlmostEqual(s1["learning_rate"], 0.001)
            self.assertAlmostEqual(s2["learning_rate"], 0.001)
            self.assertAlmostEqual(s1["ema_decay"], 0.9999)
            self.assertAlmostEqual(s2["ema_decay"], 0.9999)
            self.assertAlmostEqual(s2["model_args"]["ema_decay"], 0.995)
            self.assertIs(s2["model_args"]["rotation_trick"], False)
            self.assertEqual(s1["lr_scheduler_type"], "step")
            self.assertEqual(s1["lr_scheduler_args"], {"step_size": 10000, "step_gamma": 0.9})
            self.assertEqual(s2["lr_scheduler_type"], "step")
            self.assertEqual(s2["lr_scheduler_args"], {"step_size": 2000, "step_gamma": 0.9})
            self.assertEqual(s1["val_interval"], 20000)
            self.assertEqual(s1["save_interval"], 40000)
            self.assertEqual(s2["val_interval"], 4000)
            self.assertEqual(s2["save_interval"], 8000)
            self.assertEqual(s1["train_datas"], s2["train_datas"])

            # Legacy batched_katago_numpy override preserves explicit manual data_pipeline settings
            _, (lb1, _) = recipe(
                profile, "full", None, None, Path("data"), Path("output"),
                dataset_type="batched_katago_numpy",
            )
            self.assertEqual(lb1["data_pipeline"]["adaptation"], "manual")
            self.assertEqual(lb1["data_pipeline"]["advanced"]["decoded_cache_bytes"], cache)
            self.assertEqual(lb1["data_pipeline"]["advanced"]["decode_workers"], workers)

    def test_pilot_schedule_and_rejects_short_screen_mode(self):
        _, (p1, p2) = recipe("5090dv2", "pilot", None, None, Path("a"), Path("b"))
        self.assertEqual([p1["iterations"], p2["iterations"]], [128, 64])
        # Pilot exercises mid-run validation & checkpointing under FullStepGraph
        self.assertEqual(p1["val_interval"], 64)
        self.assertEqual(p1["save_interval"], 64)
        self.assertEqual(p2["val_interval"], 32)
        self.assertEqual(p2["save_interval"], 32)
        with self.assertRaisesRegex(ValueError, "Unknown mode"):
            recipe("5090", "screen", None, None, Path("a"), Path("b"))

    def test_single_variable_ablation_overrides(self):
        settings, configs = recipe(
            "5090dv2", "full", "table", "keops", Path("a"), Path("b"),
            ema_decay=0.999, rotation_trick=True, lr_scheduler="cosine", s1_batch_size=4096,
        )
        self.assertEqual(settings["backend"], "table")
        self.assertFalse(configs[1]["model_args"]["accelerated_search"])
        self.assertEqual(configs[0]["batch_size"], 4096)
        self.assertEqual(configs[1]["batch_size"], 8192)
        self.assertAlmostEqual(configs[0]["ema_decay"], 0.999)
        self.assertIs(configs[1]["model_args"]["rotation_trick"], True)
        self.assertEqual(configs[0]["lr_scheduler_type"], "cosine")
        self.assertEqual([c["iterations"] for c in configs], [400000, 40000])

    def test_train_val_layout_autodetect(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "train").mkdir()
            (p / "val").mkdir()
            _, (s1, _) = recipe("5090", "pilot", None, None, p, p / "out")
            self.assertEqual(s1["train_datas"], [str(p / "train")])
            self.assertEqual(s1["val_datas"], [str(p / "val")])

    @patch("training.models.mix9.__main__.verify_trainer")
    @patch("training.models.mix9.__main__.subprocess.run")
    def test_launcher_isolates_enforces_preflight_and_validates_resume(self, run, verify):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            acc = p / ".venv/bin/accelerate"
            acc.parent.mkdir(parents=True)
            acc.touch()
            args = argparse.Namespace(
                trainer=p, action="train", data=p, profile="5090dv2",
                mode="pilot", backend=None, vq=None, resume=False,
                output=p / "run", batch_size=4096, dynamo_mode="reduce-overhead",
                seed=42, train_dirs=None, val_dirs=None, allow_inefficient=False,
            )
            with self.assertRaisesRegex(PreflightError, "No .npz shards"):
                launch(args)
            for group in ("mcts_v5", "mcts_inc", "ab_w1", "ab_w2", "vdata_mcts", "vdata_ab"):
                (p / group).mkdir()
                (p / group / "sample.npz").touch()

            # Reject inefficient BS=1024 BEFORE creating output dir or calling subprocess
            bad_args = copy.copy(args)
            bad_args.batch_size = 1024
            with self.assertRaisesRegex(PreflightError, "batch_size=1024 < 4096"):
                launch(bad_args)
            self.assertFalse(args.output.exists())
            self.assertEqual(run.call_count, 0)

            # Reject dynamo_mode=default
            bad_dynamo = copy.copy(args)
            bad_dynamo.dynamo_mode = "default"
            with self.assertRaisesRegex(PreflightError, "reduce-overhead"):
                launch(bad_dynamo)
            self.assertFalse(args.output.exists())

            # Valid BS=4096 + fused + reduce-overhead succeeds
            weight = args.output / "model.bin.lz4"
            run.side_effect = lambda *a, **kw: weight.write_bytes(b"model")
            launch(args)
            env = run.call_args.kwargs["env"]
            self.assertEqual((env["MOMOKU_FUSE_LINES"], env["MOMOKU_GRAPH_LINES"], env["MOMOKU_FLASH_VQ"]), ("1", "1", "1"))
            self.assertEqual((env["STAGE1_DYNAMO_MODE"], env["STAGE2_DYNAMO_MODE"]), ("reduce-overhead", "reduce-overhead"))
            self.assertEqual(env["MOMOKU_GPU_PROFILE"], "5090dv2")
            self.assertEqual(env["RESUME_STAGE2"], "0")
            self.assertEqual(json.loads((args.output / "recipe.json").read_text())["s1_batch_size"], 4096)
            self.assertEqual(json.loads((args.output / "recipe.json").read_text())["s2_batch_size"], 4096)
            self.assertEqual(yaml.safe_load((args.output / "stage2.yaml").read_text())["iterations"], 64)

            with self.assertRaises(FileExistsError):
                launch(args)
            args.resume = True
            with self.assertRaises(ValueError):
                launch(args)
            weight.unlink()
            args.profile = "5090"
            with self.assertRaises(ValueError):
                launch(args)
            args.profile = "5090dv2"
            launch(args)
            self.assertEqual(run.call_args.kwargs["env"]["RESUME_STAGE2"], "1")
            self.assertEqual(run.call_count, 2)


class Mix9PreflightGuardrailTests(unittest.TestCase):
    def test_valid_5090_and_5090dv2_pass_with_hardware_and_memfree(self):
        for profile, gpu, mem in [
            (
                "5090",
                {"cuda_available": True, "name": "NVIDIA GeForce RTX 5090", "vram_gib": 31.8,
                 "compute_capability": (12, 0), "torch_version": "2.14.0+cu132"},
                {"MemTotal": 654.0, "MemFree": 400.0, "MemAvailable": 580.0},
            ),
            (
                "5090dv2",
                {"cuda_available": True, "name": "NVIDIA GeForce RTX 5090 D v2", "vram_gib": 23.9,
                 "compute_capability": (12, 0), "torch_version": "2.14.0+cu132"},
                {"MemTotal": 47.0, "MemFree": 42.0, "MemAvailable": 44.0},
            ),
        ]:
            _, s1, s2, env = _valid_pair(profile)
            warnings = validate_training_plan(
                s1, s2, env, profile=profile, gpu_info=gpu, meminfo_gib=mem
            )
            self.assertEqual(warnings, [])

    def test_rejects_inefficient_configs(self):
        cases = [
            ("bs1024", lambda s1, s2, env: (s1.update(batch_size=1024), s2.update(batch_size=1024)), "batch_size=1024 < 4096"),
            ("dynamo_no", lambda s1, s2, env: env.update(DYNAMO_BACKEND="no"), "DYNAMO_BACKEND='no'"),
            ("s1_default", lambda s1, s2, env: env.update(STAGE1_DYNAMO_MODE="default"), "STAGE1_DYNAMO_MODE='default'"),
            ("s2_default", lambda s1, s2, env: env.update(STAGE2_DYNAMO_MODE="default"), "STAGE2_DYNAMO_MODE='default'"),
            ("unfused", lambda s1, s2, env: env.update(MOMOKU_FUSE_LINES="0", MOMOKU_GRAPH_LINES="0"), "MOMOKU_FUSE_LINES='0'"),
            ("ungraphed", lambda s1, s2, env: env.update(MOMOKU_GRAPH_LINES="0"), "MOMOKU_GRAPH_LINES='0'"),
            ("ddp_4gpu", lambda s1, s2, env: env.update(NUM_PROCESSES="4"), "NUM_PROCESSES='4'"),
            ("auto_pipeline", lambda s1, s2, env: s1.update(data_pipeline={}), "adaptation must be 'manual'"),
            ("tiny_cache", lambda s1, s2, env: s1["data_pipeline"]["advanced"].update(decoded_cache_bytes="4GiB"), "< 8 GiB"),
            ("no_pin", lambda s1, s2, env: s1["data_pipeline"]["advanced"].update(pin_memory=False), "pin_memory"),
            ("few_workers", lambda s1, s2, env: s1["data_pipeline"]["advanced"].update(decode_workers=2), "decode_workers"),
            ("no_prefetch", lambda s1, s2, env: s1.update(cuda_prefetch_batches=0), "cuda_prefetch_batches"),
            ("no_sym", lambda s1, s2, env: s1["dataset_args"].update(apply_symmetry=False), "apply_symmetry"),
            ("cpu_line_enc", lambda s1, s2, env: s1.update(data_pipelines={"line_encoding": {"line_length": 11}}), "data_pipelines.line_encoding"),
            ("slow_keops", lambda s1, s2, env: (env.update(MOMOKU_FLASH_VQ="0"), s2["model_args"].update(accelerated_search=False)), "MOMOKU_FLASH_VQ='0'"),
        ]
        for name, mutate, pattern in cases:
            with self.subTest(case=name):
                ds_type = (
                    "batched_katago_numpy"
                    if name in ("auto_pipeline", "tiny_cache", "no_pin", "few_workers", "no_prefetch")
                    else "gpu_katago_tensor"
                )
                _, s1, s2, env = _valid_pair("5090", dataset_type=ds_type)
                mutate(s1, s2, env)
                with self.assertRaisesRegex(PreflightError, pattern):
                    validate_training_plan(s1, s2, env, profile="5090")
                # With allow_inefficient=True, efficiency-only issues become warnings
                warnings = validate_training_plan(s1, s2, env, profile="5090", allow_inefficient=True)
                self.assertTrue(any(warnings))

    def test_rejects_hardware_and_memfree_and_safety_violations_unconditionally(self):
        # Unsupported GPU (4090) rejected by default
        _, s1, s2, env = _valid_pair("5090")
        rtx4090 = {"cuda_available": True, "name": "NVIDIA GeForce RTX 4090", "vram_gib": 24.0,
                   "compute_capability": (8, 9), "torch_version": "2.7.0+cu128"}
        with self.assertRaisesRegex(PreflightError, "only maintains RTX 5090"):
            validate_training_plan(s1, s2, env, gpu_info=rtx4090)

        # Profile/VRAM mismatch (5090 profile on 24 GiB 5090 D v2) is FATAL even with allow_inefficient
        dv2_gpu = {"cuda_available": True, "name": "NVIDIA GeForce RTX 5090 D v2", "vram_gib": 23.9,
                   "compute_capability": (12, 0), "torch_version": "2.14.0+cu130"}
        with self.assertRaisesRegex(PreflightError, "Profile '5090' expects"):
            validate_training_plan(s1, s2, env, profile="5090", gpu_info=dv2_gpu, allow_inefficient=True)

        # SM120 + torch 2.7 + Triton VQ is FATAL
        _, s1_t, s2_t, env_t = _valid_pair("5090")
        s2_t["model_args"]["accelerated_search"] = True
        gpu_5090_old = {"cuda_available": True, "name": "NVIDIA GeForce RTX 5090", "vram_gib": 31.8,
                        "compute_capability": (12, 0), "torch_version": "2.7.0+cu128"}
        with self.assertRaisesRegex(PreflightError, "Triton VQ"):
            validate_training_plan(s1_t, s2_t, env_t, profile="5090", gpu_info=gpu_5090_old, allow_inefficient=True)

        # Legacy unfused make_graphed_callables + reduce-overhead on unified torch>=2.10 is FATAL
        for prof_name in ("5090", "5090dv2"):
            _, s1_n, s2_n, env_n = _valid_pair(prof_name)
            env_n["MOMOKU_FUSE_LINES"] = "0"
            env_n["MOMOKU_GRAPH_LINES"] = "1"
            with self.assertRaisesRegex(PreflightError, "CUDA_ERROR_ILLEGAL_ADDRESS"):
                validate_training_plan(s1_n, s2_n, env_n, profile=prof_name, allow_inefficient=True)

        # Low Linux MemFree (page-cache trap) is FATAL with drop_caches hint for batched_katago_numpy
        _, s1_d, s2_d, env_d = _valid_pair("5090dv2", dataset_type="batched_katago_numpy")
        low_free = {"MemTotal": 47.0, "MemFree": 1.6, "MemAvailable": 44.0}
        with self.assertRaisesRegex(PreflightError, "drop_caches"):
            validate_training_plan(s1_d, s2_d, env_d, profile="5090dv2", meminfo_gib=low_free, allow_inefficient=True)

        # num_worker != 0 with batched_katago_numpy or gpu_katago_tensor is FATAL
        s1_d["num_worker"] = 4
        with self.assertRaisesRegex(PreflightError, "num_worker=4 is forbidden"):
            validate_training_plan(s1_d, s2_d, env_d, profile="5090dv2", allow_inefficient=True)
        _, s1_g, s2_g, env_g = _valid_pair("5090", dataset_type="gpu_katago_tensor")
        s1_g["num_worker"] = 2
        with self.assertRaisesRegex(PreflightError, "num_worker=2 is forbidden"):
            validate_training_plan(s1_g, s2_g, env_g, profile="5090", allow_inefficient=True)

        # Holdout leakage is FATAL
        _, s1_h, s2_h, env_h = _valid_pair("5090")
        s1_h["train_datas"] = ["/tmp/ltc_validate_256/shards"]
        with self.assertRaisesRegex(PreflightError, "Forbidden held-out"):
            validate_training_plan(s1_h, s2_h, env_h, profile="5090", allow_inefficient=True)

        # Train/val overlap is FATAL
        _, s1_o, s2_o, env_o = _valid_pair("5090")
        s1_o["val_datas"] = [s1_o["train_datas"][0]]
        with self.assertRaisesRegex(PreflightError, "overlap"):
            validate_training_plan(s1_o, s2_o, env_o, profile="5090", allow_inefficient=True)

    def test_preflight_cli_and_size_parser(self):
        self.assertAlmostEqual(parse_size_gib("36GiB"), 36.0)
        self.assertAlmostEqual(parse_size_gib("1024MiB"), 1.0)
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            for d in ("train", "val"):
                (p / d).mkdir()
                (p / d / "s0.npz").touch()
            settings, (s1, s2) = recipe("5090", "pilot", None, None, p, p / "out")
            c1, c2 = p / "s1.yaml", p / "s2.yaml"
            c1.write_text(yaml.safe_dump(s1), encoding="utf-8")
            c2.write_text(yaml.safe_dump(s2), encoding="utf-8")
            env = build_launch_env({}, p, p / "out", p / "out/m.bin.lz4", settings)
            with patch.dict("os.environ", env, clear=True):
                rc = preflight_main(["--stage1", str(c1), "--stage2", str(c2),
                                     "--profile", "5090", "--check-shards", "--skip-hardware"])
                self.assertEqual(rc, 0)
            bad_env = dict(env, STAGE1_DYNAMO_MODE="default")
            with patch.dict("os.environ", bad_env, clear=True):
                rc = preflight_main(["--stage1", str(c1), "--stage2", str(c2),
                                     "--profile", "5090", "--check-shards", "--skip-hardware"])
                self.assertEqual(rc, 2)

    def test_parity_stamp_gate_valid_missing_stale_and_failed(self):
        _, s1, s2, env = _valid_pair("5090")
        with tempfile.TemporaryDirectory() as tmp:
            stamp = Path(tmp) / ".mix9_parity_ok.json"
            # Missing stamp -> FATAL (even with allow_inefficient)
            with self.assertRaisesRegex(PreflightError, "Missing GPU parity gate stamp"):
                validate_training_plan(s1, s2, env, profile="5090", parity_stamp=stamp, allow_inefficient=True)
            # Stale hash -> FATAL
            stamp.write_text(json.dumps({"pass": True, "code_sha256": "deadbeef", "batch_size": 4096}), encoding="utf-8")
            with self.assertRaisesRegex(PreflightError, "Stale GPU parity stamp"):
                validate_training_plan(s1, s2, env, profile="5090", parity_stamp=stamp, allow_inefficient=True)
            # Failed stamp -> FATAL
            stamp.write_text(json.dumps({"pass": False, "code_sha256": code_fingerprint(), "batch_size": 4096}), encoding="utf-8")
            with self.assertRaisesRegex(PreflightError, "did not pass"):
                validate_training_plan(s1, s2, env, profile="5090", parity_stamp=stamp, allow_inefficient=True)
            # Valid matching per-stage stamp -> PASS
            stamp.write_text(
                json.dumps({
                    "pass": True,
                    "code_sha256": code_fingerprint(),
                    "batch_size": 2048,
                    "batch_sizes": [2048, 8192],
                    "stage_batch_sizes": {"stage1": 2048, "stage2": 8192},
                }),
                encoding="utf-8",
            )
            self.assertEqual(
                validate_parity_stamp(
                    stamp,
                    expected_batch_sizes=[2048, 8192],
                    expected_stage_batch_sizes={"stage1": 2048, "stage2": 8192},
                ),
                [],
            )
            self.assertEqual(validate_training_plan(s1, s2, env, profile="5090", parity_stamp=stamp), [])

            # Swapped or cross-stage BS reuse MUST fail
            for bad_map in (
                {"stage1": 2048, "stage2": 2048},
                {"stage1": 8192, "stage2": 8192},
                {"stage1": 8192, "stage2": 2048},
                {"stage1": 4096, "stage2": 4096},
            ):
                errs = validate_parity_stamp(
                    stamp,
                    expected_batch_sizes=list(bad_map.values()),
                    expected_stage_batch_sizes=bad_map,
                )
                self.assertTrue(errs, f"Expected mismatch for {bad_map}")
                self.assertIn("stage_batch_sizes mismatch", errs[0])

    def test_verify_parity_defaults_flat_dir_overlap_and_dataset_audit_gate(self):
        from training.models.mix9.__main__ import DEFAULT_TRAINER, resolve_data_dirs
        import hashlib

        # 1. verify-parity defaults to S1=2048, S2=8192, rotation_trick=False matching default train schedule
        captured_cmds = []
        with patch("training.models.mix9.__main__.resolve_trainer_tools", return_value=(Path("py"), Path("acc"))), \
             patch("training.models.mix9.__main__.subprocess.run", side_effect=lambda cmd, **kw: captured_cmds.append(cmd)):
            ns = argparse.Namespace(
                action="verify-parity", trainer=DEFAULT_TRAINER, profile="5090",
                data=None, batch_size=None, stage1_batch_size=None, stage2_batch_size=None,
                steps=5, vq=None, stamp=None,
            )
            launch(ns)
            ns_rot = argparse.Namespace(
                action="verify-parity", trainer=DEFAULT_TRAINER, profile="5090",
                data=None, batch_size=None, stage1_batch_size=None, stage2_batch_size=None,
                steps=5, vq=None, rotation_trick=True, stamp=None,
            )
            launch(ns_rot)
        self.assertEqual(len(captured_cmds), 2)
        cmd = captured_cmds[0]
        self.assertEqual(cmd[cmd.index("--stage1-batch-size") + 1], "2048")
        self.assertEqual(cmd[cmd.index("--stage2-batch-size") + 1], "8192")
        self.assertIn("--no-rotation-trick", cmd)
        self.assertIn("--rotation-trick", captured_cmds[1])

        # 2. Flat dir with nested val/ is rejected; existing train/val layout with top-level sample.npz works
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            flat_ds = p / "flat_ds"
            (flat_ds / "val").mkdir(parents=True)
            (flat_ds / "train_0000.npz").write_bytes(b"npz-payload")
            (flat_ds / "val" / "heldout.npz").write_bytes(b"val-payload")
            with self.assertRaisesRegex(ValueError, "pass explicit --val-dirs"):
                resolve_data_dirs(flat_ds)

            tv_ds = p / "tv_with_sample"
            (tv_ds / "train").mkdir(parents=True)
            (tv_ds / "val").mkdir(parents=True)
            (tv_ds / "sample.npz").touch()
            self.assertEqual(resolve_data_dirs(tv_ds), ([str(tv_ds / "train")], [str(tv_ds / "val")]))

            # Ancestor/descendant overlap rejected by preflight even without dataset audit
            _, s1_n, s2_n, env_n = _valid_pair("5090")
            s1_n["train_datas"] = [str(flat_ds)]
            s1_n["val_datas"] = [str(flat_ds / "val")]
            s2_n["train_datas"] = [str(flat_ds)]
            s2_n["val_datas"] = [str(flat_ds / "val")]
            with self.assertRaisesRegex(PreflightError, "nested directory tree"):
                validate_training_plan(s1_n, s2_n, env_n, profile="5090", require_dataset_audit=False)

            # 3. Dataset audit gate checks audit.json & SHA-256
            aud_ds = p / "aud_ds"
            ext_val = p / "ext_val"
            aud_ds.mkdir()
            ext_val.mkdir()
            sh0 = aud_ds / "mix9_ds_0000.npz"
            sh0.write_bytes(b"clean-shard")
            (ext_val / "v0.npz").write_bytes(b"val")
            st_a, (s1_a, s2_a) = recipe("5090", "pilot", None, None, aud_ds, p / "out_a", val_dirs=[str(ext_val)])
            env_a = build_launch_env({}, p, p / "out_a", p / "out_a/m.bin.lz4", st_a)
            with self.assertRaisesRegex(PreflightError, "Missing dataset audit stamp"):
                validate_training_plan(s1_a, s2_a, env_a, profile="5090", require_dataset_audit=True)
            digest = hashlib.sha256(sh0.read_bytes()).hexdigest()
            (aud_ds / "audit.json").write_text(
                json.dumps({"pass": True, "shard_sha256s": {"mix9_ds_0000.npz": digest}}),
                encoding="utf-8",
            )
            self.assertEqual(validate_training_plan(s1_a, s2_a, env_a, profile="5090", require_dataset_audit=True), [])
            sh0.write_bytes(b"tampered")
            with self.assertRaisesRegex(PreflightError, "SHA-256 mismatch"):
                validate_training_plan(s1_a, s2_a, env_a, profile="5090", require_dataset_audit=True)


if __name__ == "__main__":
    unittest.main()
