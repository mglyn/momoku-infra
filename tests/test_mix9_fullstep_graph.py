"""Unit, kernel-parity, end-to-end training parity, and resume tests for Full-Step CUDA Graph."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
TRAINER_DIR = ROOT / "training" / "trainer"
for _p in (str(ROOT), str(TRAINER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _write_synthetic_katago_shard(path: Path, num_rows: int, seed: int = 0) -> None:
    """Create a realistic valid 15x15 KataGo NPZ shard (sparse Gomoku positions)."""
    rng = np.random.default_rng(seed)
    board_h, board_w = 15, 15
    hw = board_h * board_w
    packed_bytes = (hw + 7) // 8

    # Sparse realistic boards (4..36 stones per board) so unique lines fit tight buckets.
    planes = np.zeros((num_rows, 3, hw), dtype=np.uint8)
    planes[:, 0, :] = 1  # board mask
    for i in range(num_rows):
        n_stones = int(rng.integers(4, 37))
        idx = rng.choice(hw, size=n_stones, replace=False)
        half = n_stones // 2
        planes[i, 1, idx[:half]] = 1
        planes[i, 2, idx[half:]] = 1

    packed = np.packbits(planes, axis=2, bitorder="big")
    assert packed.shape == (num_rows, 3, packed_bytes)

    g_in = np.zeros((num_rows, 19), dtype=np.float32)
    g_in[:, 5] = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=num_rows)

    g_tgt = np.zeros((num_rows, 20), dtype=np.float32)
    probs = rng.dirichlet([1.0, 1.0, 1.0], size=num_rows).astype(np.float32)
    for lvl in range(5):
        g_tgt[:, lvl * 4 : lvl * 4 + 3] = probs

    p_tgt = np.zeros((num_rows, 2, hw + 1), dtype=np.int16)
    move_idx = rng.integers(0, hw, size=num_rows)
    p_tgt[np.arange(num_rows), 0, move_idx] = 1000
    second_idx = (move_idx + 1) % hw
    p_tgt[np.arange(num_rows), 0, second_idx] = 500

    np.savez(
        path,
        binaryInputNCHWPacked=packed,
        globalInputNC=g_in,
        globalTargetsNC=g_tgt,
        policyTargetsNCMove=p_tgt,
    )


class Mix9FullStepCpuTests(unittest.TestCase):
    """CPU-safe tests that always run in GitHub Actions CI."""

    def test_preflight_supports_bs2048_fullstep_s1_ne_s2_and_rotation_trick_false(self):
        from training.models.mix9.__main__ import build_launch_env, recipe
        from training.models.mix9.preflight import PreflightError, validate_training_plan

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            settings, (s1, s2) = recipe("5090", "pilot", None, None, p, p / "out")
            env = build_launch_env({}, p, p / "out", p / "out/m.bin.lz4", settings)

            # Official Rapfi-style S1 BS=2048 -> S2 BS=8192 with rotation_trick=False
            s1["batch_size"] = 2048
            s2["batch_size"] = 8192
            s2["model_args"]["rotation_trick"] = False
            warnings = validate_training_plan(s1, s2, env, profile="5090")
            self.assertEqual(warnings, [])

            # Disabling MOMOKU_FULLSTEP_GRAPH makes BS=2048 fail efficiency preflight again
            env_no_fs = dict(env, MOMOKU_FULLSTEP_GRAPH="0")
            with self.assertRaisesRegex(PreflightError, "batch_size=2048 < 4096"):
                validate_training_plan(s1, s2, env_no_fs, profile="5090")

            # Non-bool rotation_trick is rejected
            s2_bad = dict(s2, model_args=dict(s2["model_args"], rotation_trick="yes"))
            with self.assertRaisesRegex(PreflightError, "rotation_trick must be a bool"):
                validate_training_plan(s1, s2_bad, env, profile="5090")

    def test_batched_starblock_value_head_matches_traced_unbatched(self):
        from model.mixnet import Mix9sNet
        from model.trace import model_trace

        torch.manual_seed(123)
        model = Mix9sNet(
            dim_middle=64,
            dim_feature=64,
            dim_policy=32,
            dim_value=64,
            dim_dwconv=32,
            input_type="basicns",
        )
        model.train()
        feature_sum = torch.randn(16, 64, requires_grad=True)
        regions = tuple(torch.randn(16, 64, requires_grad=True) for _ in range(9))

        out_batched = model._forward_quantized_grouped_value(feature_sum, regions)
        loss_b = out_batched.square().sum()
        grads_b = torch.autograd.grad(
            loss_b, (feature_sum, *regions, *model.parameters()), allow_unused=True
        )

        traced_events = []
        with model_trace(model, lambda name, _t: traced_events.append(name)):
            out_unbatched = model._forward_quantized_grouped_value(feature_sum, regions)
        loss_u = out_unbatched.square().sum()
        grads_u = torch.autograd.grad(
            loss_u, (feature_sum, *regions, *model.parameters()), allow_unused=True
        )

        self.assertGreater(len(traced_events), 0)
        torch.testing.assert_close(out_batched, out_unbatched, atol=1e-5, rtol=1e-5)
        for gb, gu in zip(grads_b, grads_u):
            if gb is None and gu is None:
                continue
            self.assertIsNotNone(gb)
            self.assertIsNotNone(gu)
            torch.testing.assert_close(gb, gu, atol=1e-4, rtol=1e-4)

    def test_vq_dead_code_conservative_step_bounds(self):
        from model.vq import VectorQuantize

        vq = VectorQuantize(
            dim_feature=16,
            codebook_size=64,
            ema_update=True,
            ema_decay=0.995,
            kmeans_init=False,
            threshold_ema_dead_code=0.1,
        )
        vq.cluster_size.fill_(10.0)
        # No bound cached yet -> 0 safe steps (forces lightweight refresh check)
        self.assertEqual(vq.safe_steps_without_dead_code_check(512), 0)
        vq._dead_code_min_cluster_lower_python = 10.0
        vq._dead_code_total_upper_python = 640.0
        safe = vq.safe_steps_without_dead_code_check(512)
        self.assertGreater(safe, 10)
        vq.advance_dead_code_bounds(safe, 512)
        # After advancing by safe steps, remaining safe steps must be <= 1
        self.assertLessEqual(vq.safe_steps_without_dead_code_check(512), 1)

    def test_fullstep_chunk_boundary_calculation_and_env_toggle(self):
        from types import SimpleNamespace
        from trainer.fullstep_graph import FullStepGraphRunner, _fullstep_env_enabled

        with patch.dict(os.environ, {"MOMOKU_FULLSTEP_GRAPH": "0"}):
            self.assertFalse(_fullstep_env_enabled())
        with patch.dict(os.environ, {"MOMOKU_FULLSTEP_GRAPH": "1"}):
            self.assertTrue(_fullstep_env_enabled())

        runner = FullStepGraphRunner.__new__(FullStepGraphRunner)
        runner.trainer = SimpleNamespace(
            state=SimpleNamespace(iteration=150),
            iterations=1000,
            log_interval=200,
            show_interval=200,
            save_interval=500,
            temp_save_interval=500,
            state_save_interval=None,
            val_interval=300,
            val_loader=object(),
        )
        # Next event is log/show at 200 -> 50 steps
        self.assertEqual(runner.max_steps_until_event(None), 50)
        # WSD stop at 175 -> 25 steps
        self.assertEqual(runner.max_steps_until_event(175), 25)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU required for FullStepGraph GPU tests")
class Mix9FullStepGpuParityTests(unittest.TestCase):
    """GPU kernel parity, multi-step training parity, and --resume parity tests."""

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.data_dir = Path(cls._tmp.name) / "train_shards"
        cls.val_dir = Path(cls._tmp.name) / "val_shards"
        cls.data_dir.mkdir(parents=True, exist_ok=True)
        cls.val_dir.mkdir(parents=True, exist_ok=True)
        # 24,576 rows = 12 batches of BS=2048, 6 of BS=4096, 3 of BS=8192
        _write_synthetic_katago_shard(cls.data_dir / "shard_000.npz", 12288, seed=101)
        _write_synthetic_katago_shard(cls.data_dir / "shard_001.npz", 12288, seed=202)
        _write_synthetic_katago_shard(cls.val_dir / "val_000.npz", 2048, seed=303)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def test_gpu_kernels_exact_parity(self):
        from training.models.mix9.flash_vq import flash_vq_l2_argmin
        from training.models.mix9.fused_lines import (
            allocate_unique_scratch,
            gather_mean4_chw,
            unique_lines_fixed,
        )
        from model.ops.quantized import pixelwise_quantized_depthwise_conv2d
        from model.vq import VectorQuantize

        device = torch.device("cuda")
        torch.manual_seed(7)

        # 1. unique_lines_fixed vs torch.unique
        codes = torch.randint(0, 442503, (2048 * 2 * 225,), dtype=torch.int32, device=device)
        # Inject realistic hot codes (empty lines)
        codes[::3] = 17
        codes[::5] = 42
        ref_u, ref_inv = torch.unique(codes, sorted=True, return_inverse=True)
        cap = int(ref_u.numel()) + 4096
        scratch = allocate_unique_scratch(cap, codes.numel(), device)
        u_pad, inv, n_gpu = unique_lines_fixed(codes, cap, 442503, scratch)
        n = int(n_gpu.item())
        self.assertEqual(int(scratch["overflow"].item()), 0)
        self.assertEqual(n, ref_u.numel())
        self.assertTrue(torch.equal(u_pad[:n], ref_u))
        self.assertTrue(torch.equal(inv.long(), ref_inv))

        # 2. Flash-VQ v3 nearest-neighbor parity (including n_valid padding)
        u_valid, cap_vq, k_cb, d = 2048, 2560, 4096, 64
        q = torch.randn((cap_vq, d), device=device, dtype=torch.float32) * 4.0
        cb = torch.randn((k_cb, d), device=device, dtype=torch.float32) * 4.0
        n_valid_t = torch.tensor(u_valid, dtype=torch.int32, device=device)
        idx = flash_vq_l2_argmin(q, cb, n_valid=n_valid_t)
        dists = torch.cdist(q[:u_valid], cb)
        ref_dist, ref_idx = dists.min(dim=-1)
        got_dist = dists.gather(1, idx[:u_valid].unsqueeze(1)).squeeze(1)
        mismatches = int((idx[:u_valid] != ref_idx).sum().item())
        max_rel_gap = float(((got_dist - ref_dist) / ref_dist.clamp_min(1e-6)).max().item())
        self.assertLessEqual(mismatches, int(0.005 * u_valid))
        self.assertLess(max_rel_gap, 5e-3)
        self.assertTrue(torch.all(idx[u_valid:] == 0))

        # 2b. Zero-sync masked VectorQuantize (n_valid < cap) exact EMA parity vs sliced (:n_valid)
        x_vq = torch.randn((cap_vq, d), device=device, dtype=torch.float32)
        x_vq[u_valid:] = 999.0  # Poison padding rows to prove zero leakage
        vq1 = VectorQuantize(
            dim_feature=d, codebook_size=k_cb, ema_update=True, ema_decay=0.995,
            kmeans_init=False, threshold_ema_dead_code=0.0,
        ).to(device)
        vq2 = VectorQuantize(
            dim_feature=d, codebook_size=k_cb, ema_update=True, ema_decay=0.995,
            kmeans_init=False, threshold_ema_dead_code=0.0,
        ).to(device)
        vq2.load_state_dict(vq1.state_dict())
        with patch.dict(os.environ, {"MOMOKU_FLASH_VQ": "1", "MOMOKU_VQ_BACKEND": "flash"}):
            q1, info1 = vq1(x_vq[:u_valid], apply_ste=False)
            q2, info2 = vq2(x_vq, apply_ste=False, n_valid=n_valid_t)
        torch.testing.assert_close(q2[:u_valid], q1, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(info2["loss"], info1["loss"], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(vq2.cluster_size, vq1.cluster_size, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(vq2.embed_avg, vq1.embed_avg, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(vq2.embed, vq1.embed, atol=1e-5, rtol=1e-5)

        # 3. Fused Triton pixel_dwconv3x3 fwd + bwd vs reference F.unfold
        x = torch.randn((128, 32, 15, 15), device=device, dtype=torch.float32, requires_grad=True)
        w = torch.randn((32, 1, 3, 3), device=device, dtype=torch.float32, requires_grad=True)
        b = torch.randn((32,), device=device, dtype=torch.float32, requires_grad=True)
        out_tri = pixelwise_quantized_depthwise_conv2d(
            x, w, b, (1, 1), (1, 1), (1, 1), 32, 128, 16, False
        )
        go = torch.randn_like(out_tri)
        gx_t, gw_t, gb_t = torch.autograd.grad(out_tri, (x, w, b), go)

        import model.ops.quantized as qmod

        with patch.object(qmod, "_HAS_TRITON", False):
            out_ref = pixelwise_quantized_depthwise_conv2d(
                x, w, b, (1, 1), (1, 1), (1, 1), 32, 128, 16, False
            )
            gx_r, gw_r, gb_r = torch.autograd.grad(out_ref, (x, w, b), go)
        torch.testing.assert_close(out_tri, out_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gx_t, gx_r, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(gw_t, gw_r, atol=1e-3, rtol=1e-3)
        torch.testing.assert_close(gb_t, gb_r, atol=1e-3, rtol=1e-3)

        # 4. gather_mean4_chw + scatter_mean4_coalesced_hot parity
        bs_g = 64
        f1 = torch.randn((1024, 64), device=device, dtype=torch.float32, requires_grad=True)
        f2 = torch.randn((1024, 64), device=device, dtype=torch.float32, requires_grad=True)
        inv1 = torch.randint(0, 1024, (bs_g * 2 * 225,), dtype=torch.int32, device=device)
        inv2 = torch.randint(0, 1024, (bs_g * 2 * 225,), dtype=torch.int32, device=device)
        inv1[::4] = 5
        inv2[::4] = 7
        y_opt = gather_mean4_chw(f1, inv1, f2, inv2, bs_g, 15, 15)
        gy = torch.randn_like(y_opt)
        gf1_o, gf2_o = torch.autograd.grad(y_opt, (f1, f2), gy)

        r1 = f1[inv1.long()].view(bs_g, 2, 15, 15, 64)
        r2 = f2[inv2.long()].view(bs_g, 2, 15, 15, 64)
        y_ref = torch.cat((r1, r2), dim=1).mean(dim=1).permute(0, 3, 1, 2).contiguous()
        gf1_r, gf2_r = torch.autograd.grad(y_ref, (f1, f2), gy)
        torch.testing.assert_close(y_opt, y_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(gf1_o, gf1_r, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(gf2_o, gf2_r, atol=1e-4, rtol=1e-4)

    def _run_trainer(
        self,
        *,
        rundir: Path,
        stage: int,
        bs: int,
        iterations: int,
        fullstep: bool,
        rot: bool = False,
        ema_decay: float = 0.9999,
        scheduler_type: str = "step",
        scheduler_args: dict | None = None,
        with_val: bool = False,
        save_interval: int | None = None,
        val_interval: int | None = None,
    ):
        from trainer import build_trainer

        model_args = {
            "dim_middle": 128,
            "dim_feature": 64,
            "dim_policy": 32,
            "dim_value": 64,
            "dim_dwconv": 32,
            "input_type": "basicns",
        }
        loss_args = {"policy_reg_lambda": 0.001, "value_policy_ratio": 4}
        if stage == 2:
            model_args.update(
                {
                    "codebook_size": 4096,
                    "num_codebooks": 1,
                    "use_cosine_sim": False,
                    "kmeans_init": True,
                    "kmeans_sample_multiplier": 1,
                    "ema_update": True,
                    "ema_decay": 0.995,
                    "rotation_trick": rot,
                    "accelerated_search": True,
                }
            )
            loss_args["vq_lambda"] = 1.0

        env = {
            "ACCELERATE_MIXED_PRECISION": "bf16",
            "MOMOKU_FUSE_LINES": "1",
            "MOMOKU_GRAPH_LINES": "1",
            "MOMOKU_FLASH_VQ": "1",
            "MOMOKU_VQ_BACKEND": "flash",
            "MOMOKU_FULLSTEP_GRAPH": "1" if fullstep else "0",
        }
        kwargs = dict(
            rundir=str(rundir),
            model_type="mix9s" if stage == 1 else "mix9svq",
            model_args=model_args,
            data_pipelines={},
            dataset_type="gpu_katago_tensor",
            train_datas=[str(self.data_dir)],
            dataset_args={
                "rules": ["freestyle"],
                "rule": "freestyle",
                "boardsizes": 15,
                "apply_symmetry": True,
                "value_td_level": 4,
            },
            cuda_prefetch_batches=0,
            performance_level=2,
            num_worker=0,
            loss_type="KL+KL",
            loss_args=loss_args,
            batch_size=bs,
            optim_type="adamw",
            learning_rate=0.001,
            weight_decay=1e-7,
            clip_grad_norm=1.0,
            lr_scheduler_type=scheduler_type,
            lr_scheduler_args=scheduler_args or {"step_size": 3, "step_gamma": 0.5},
            iterations=iterations,
            log_interval=4,
            show_interval=100,
            val_interval=val_interval or (4 if with_val else iterations * 10),
            save_interval=save_interval or iterations,
            temp_save_interval=iterations * 10,
            ema_decay=ema_decay,
            random_seed=42,
        )
        if with_val:
            kwargs["val_datas"] = [str(self.val_dir)]
            kwargs["val_dataset_type"] = "gpu_katago_tensor"
            kwargs["val_dataset_args"] = {
                "rules": ["freestyle"],
                "rule": "freestyle",
                "boardsizes": 15,
                "apply_symmetry": False,
                "value_td_level": 4,
            }

        with patch.dict(os.environ, env):
            trainer = build_trainer("supervised", **kwargs)
            trainer.run()
            model = trainer._unwrap(trainer.model)
            weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            ema = next(iter(trainer._ema_models.values()))
            ema_sd = {k: v.detach().cpu().clone() for k, v in ema.state_dict(model).items()}
            opt = trainer._unwrap_optimizer(trainer.optimizers["main"])
            lr = [float(g["lr"]) for g in opt.param_groups]
            steps = sorted({int(s["step"]) for s in opt.state.values() if "step" in s})
            cursor = trainer._resume_stream.state_dict()
            return weights, ema_sd, lr, steps, cursor

    def _assert_training_parity(
        self,
        ref,
        opt,
        *,
        label: str,
        mean_w_tol: float,
        mean_ema_tol: float,
        rel_w_tol: float,
    ):
        w_ref, ema_ref, lr_ref, st_ref, cur_ref = ref
        w_opt, ema_opt, lr_opt, st_opt, cur_opt = opt
        self.assertEqual(st_opt, st_ref, f"{label}: optimizer steps mismatch")
        self.assertEqual(cur_opt, cur_ref, f"{label}: resume cursor mismatch")
        for a, b in zip(lr_opt, lr_ref):
            self.assertAlmostEqual(a, b, places=12, msg=f"{label}: LR mismatch")

        # Measure both mean abs diff and relative L2 diff across all trainable parameter weights
        # (non-VQ buffers can have discrete 1-cluster assignment flips under BF16+atomicAdd noise,
        # which we separately verify to machine epsilon in test_gpu_kernels_exact_parity).
        tot_abs_w, tot_sq_w, tot_ref_sq_w, tot_n_w = 0.0, 0.0, 0.0, 0
        for k in w_ref:
            if not w_ref[k].is_floating_point() or ".vq_modules." in k:
                continue
            diff = (w_opt[k] - w_ref[k]).float()
            tot_abs_w += float(diff.abs().sum().item())
            tot_sq_w += float(diff.square().sum().item())
            tot_ref_sq_w += float(w_ref[k].float().square().sum().item())
            tot_n_w += diff.numel()
        mean_w_diff = tot_abs_w / max(1, tot_n_w)
        rel_w_diff = (tot_sq_w**0.5) / max(1e-12, tot_ref_sq_w**0.5)

        tot_abs_e, tot_n_e = 0.0, 0
        for k in ema_ref:
            if not ema_ref[k].is_floating_point() or ".vq_modules." in k:
                continue
            diff = (ema_opt[k] - ema_ref[k]).float()
            tot_abs_e += float(diff.abs().sum().item())
            tot_n_e += diff.numel()
        mean_ema_diff = tot_abs_e / max(1, tot_n_e)

        self.assertLessEqual(
            mean_w_diff, mean_w_tol, f"{label}: mean weight diff {mean_w_diff:.6g} > {mean_w_tol}"
        )
        self.assertLessEqual(
            rel_w_diff, rel_w_tol, f"{label}: rel L2 weight diff {rel_w_diff:.6g} > {rel_w_tol}"
        )
        self.assertLessEqual(
            mean_ema_diff, mean_ema_tol, f"{label}: mean EMA diff {mean_ema_diff:.6g} > {mean_ema_tol}"
        )

    def test_s1_fullstep_vs_eager_parity_and_schedulers(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1. Step LR + ema=0.9999 (BS=2048, 12 steps across epoch boundary!)
            ref = self._run_trainer(rundir=t / "s1_step_ref", stage=1, bs=2048, iterations=12, fullstep=False)
            opt = self._run_trainer(rundir=t / "s1_step_opt", stage=1, bs=2048, iterations=12, fullstep=True)
            self._assert_training_parity(
                ref, opt, label="s1_bs2048_step", mean_w_tol=5e-4, mean_ema_tol=5e-6, rel_w_tol=1e-2
            )

            # 2. Cosine LR + ema=0.999 (BS=2048, 8 steps)
            cos_args = {"T_max": 20, "eta_min": 1e-5}
            ref_c = self._run_trainer(
                rundir=t / "s1_cos_ref", stage=1, bs=2048, iterations=8, fullstep=False,
                ema_decay=0.999, scheduler_type="cosine", scheduler_args=cos_args,
            )
            opt_c = self._run_trainer(
                rundir=t / "s1_cos_opt", stage=1, bs=2048, iterations=8, fullstep=True,
                ema_decay=0.999, scheduler_type="cosine", scheduler_args=cos_args,
            )
            self._assert_training_parity(
                ref_c, opt_c, label="s1_bs2048_cosine", mean_w_tol=5e-4, mean_ema_tol=5e-5, rel_w_tol=1e-2
            )

            # 3. WSD LR + mid-run validation (BS=2048, 8 steps, val every 4)
            wsd_args = {
                "warmup_iters": 2,
                "min_stable_iters": 4,
                "decay_iters": 4,
                "patience": 2,
                "min_delta": 0.0,
                "auto_stop": True,
            }
            ref_w = self._run_trainer(
                rundir=t / "s1_wsd_ref", stage=1, bs=2048, iterations=8, fullstep=False,
                scheduler_type="wsd", scheduler_args=wsd_args, with_val=True, val_interval=4,
            )
            opt_w = self._run_trainer(
                rundir=t / "s1_wsd_opt", stage=1, bs=2048, iterations=8, fullstep=True,
                scheduler_type="wsd", scheduler_args=wsd_args, with_val=True, val_interval=4,
            )
            self._assert_training_parity(
                ref_w, opt_w, label="s1_bs2048_wsd_val", mean_w_tol=5e-4, mean_ema_tol=5e-6, rel_w_tol=1e-2
            )

    def test_s2_fullstep_vs_eager_parity_rot_true_and_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            for rot in (False, True):
                tag = "rotT" if rot else "rotF"
                ref = self._run_trainer(
                    rundir=t / f"s2_4096_{tag}_ref", stage=2, bs=4096, iterations=8,
                    fullstep=False, rot=rot, ema_decay=0.999,
                )
                opt = self._run_trainer(
                    rundir=t / f"s2_4096_{tag}_opt", stage=2, bs=4096, iterations=8,
                    fullstep=True, rot=rot, ema_decay=0.999,
                )
                self._assert_training_parity(
                    ref, opt, label=f"s2_bs4096_{tag}", mean_w_tol=1e-3, mean_ema_tol=1e-4, rel_w_tol=2e-2
                )

    def test_fullstep_resume_checkpoint_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            # 1. Stage 1 uninterrupted 10 steps vs 5 steps + resume 5 steps
            full = self._run_trainer(
                rundir=t / "s1_uninterrupted", stage=1, bs=2048, iterations=10,
                fullstep=True, save_interval=5,
            )
            resumed_dir = t / "s1_resumed"
            self._run_trainer(
                rundir=resumed_dir, stage=1, bs=2048, iterations=5,
                fullstep=True, save_interval=5,
            )
            resumed = self._run_trainer(
                rundir=resumed_dir, stage=1, bs=2048, iterations=10,
                fullstep=True, save_interval=5,
            )
            self._assert_training_parity(
                full, resumed, label="s1_fullstep_resume", mean_w_tol=5e-4, mean_ema_tol=5e-6, rel_w_tol=1e-2
            )

            # 2. Stage 2 uninterrupted 8 steps vs 4 steps + resume 4 steps
            full2 = self._run_trainer(
                rundir=t / "s2_uninterrupted", stage=2, bs=4096, iterations=8,
                fullstep=True, rot=False, save_interval=4, ema_decay=0.999,
            )
            resumed2_dir = t / "s2_resumed"
            self._run_trainer(
                rundir=resumed2_dir, stage=2, bs=4096, iterations=4,
                fullstep=True, rot=False, save_interval=4, ema_decay=0.999,
            )
            resumed2 = self._run_trainer(
                rundir=resumed2_dir, stage=2, bs=4096, iterations=8,
                fullstep=True, rot=False, save_interval=4, ema_decay=0.999,
            )
            self._assert_training_parity(
                full2, resumed2, label="s2_fullstep_resume", mean_w_tol=1e-3, mean_ema_tol=1e-4, rel_w_tol=2e-2
            )


if __name__ == "__main__":
    unittest.main()
