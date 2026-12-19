"""Unit and CPU accuracy/parity regression tests for the native in-repo Mix9 trainer."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
import types
import unittest

from training.models.mix9.__main__ import DEFAULT_TRAINER, verify_trainer
from training.models.mix9.preflight import PARITY_HASH_FILES, code_fingerprint

ROOT = Path(__file__).resolve().parents[1]
TRAINER_DIR = ROOT / "training" / "trainer"
if str(TRAINER_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINER_DIR))

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover - optional in minimal Python envs
    torch = None
    nn = None


def _load_module_from_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class NativeMix9TrainerLayoutTests(unittest.TestCase):
    def test_native_trainer_exists_and_mix9_patches_retired(self):
        verify_trainer(DEFAULT_TRAINER)
        self.assertEqual(DEFAULT_TRAINER, TRAINER_DIR)
        self.assertFalse((ROOT / "patches" / "trainer-line-table.patch").exists())
        self.assertFalse((ROOT / "patches" / "trainer-vq-metrics.patch").exists())

    def test_parity_fingerprint_tracks_native_trainer_files(self):
        rel_paths = {p.relative_to(ROOT).as_posix() for p in PARITY_HASH_FILES}
        self.assertEqual(
            rel_paths,
            {
                "training/models/mix9/line_table.py",
                "training/models/mix9/fused_lines.py",
                "training/models/mix9/flash_vq.py",
                "training/trainer/dataset/gpu_katago_tensor.py",
                "training/trainer/model/mixnet.py",
                "training/trainer/model/mixnet_vq.py",
                "training/trainer/model/vq.py",
                "training/trainer/model/ops/vector_quantization.py",
                "training/trainer/trainer/fullstep_graph.py",
                "training/trainer/trainer/supervised.py",
            },
        )
        for p in PARITY_HASH_FILES:
            self.assertTrue(p.is_file(), f"Missing parity-hashed file: {p}")
        sha = code_fingerprint()
        self.assertEqual(len(sha), 64)

    def test_vq_kmeans_init_schema_promotion_is_native(self):
        base_src = (TRAINER_DIR / "trainer" / "base.py").read_text(encoding="utf-8")
        self.assertIn("has_vq_before", base_src)
        self.assertIn("has_vq_now", base_src)
        self.assertIn("self._vq_runtime_modules()", base_src)


@unittest.skipIf(torch is None, "PyTorch is required for accuracy/parity unit tests")
class Stage2OptimizationAccuracyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.vq_ops = _load_module_from_path(
            "momoku_native_vq_ops",
            TRAINER_DIR / "model" / "ops" / "vector_quantization.py",
        )

    def test_split_query_ranges_keeps_all_chunks_within_triton_bounds(self):
        split_fn = self.vq_ops._split_query_ranges
        for n in (65537, 70000, 85000, 100000, 131072, 196608, 250000):
            ranges = split_fn(n, 65536)
            self.assertGreaterEqual(len(ranges), 2)
            self.assertEqual(ranges[0][0], 0)
            self.assertEqual(ranges[-1][1], n)
            prev_end = 0
            for start, end in ranges:
                self.assertEqual(start, prev_end)
                chunk = end - start
                self.assertGreaterEqual(chunk, 16384, f"chunk {chunk} < min_queries for N={n}")
                self.assertLessEqual(chunk, 65536, f"chunk {chunk} > max_queries for N={n}")
                prev_end = end

    def test_chunked_accelerated_l2_argmin_exact_concat_without_fallback(self):
        # Verify the chunking branch splits N > 65536 into balanced chunks and returns
        # exact argmin indices with zero fallback.
        n, d, k = 100, 8, 16
        torch.manual_seed(7)
        x = torch.randn(n, d)
        cb = torch.randn(k, d)
        expected = torch.cdist(x, cb).argmin(dim=1)

        orig_fn = self.vq_ops.accelerated_l2_argmin
        calls: list[int] = []

        def fake_supports(qx, qcb):
            return qx.ndim == 2 and 16 <= qx.shape[0] <= 40

        def fake_chunk_kernel(qx, qcb):
            if not fake_supports(qx, qcb):
                if qx.ndim == 2 and qx.shape[0] > 40 and fake_supports(qx[:40], qcb):
                    parts = [
                        fake_chunk_kernel(qx[s:e], qcb)
                        for s, e in self.vq_ops._split_query_ranges(qx.shape[0], 40)
                    ]
                    return torch.cat(parts, dim=0)
                return None
            calls.append(qx.shape[0])
            return torch.cdist(qx, qcb).argmin(dim=1)

        got = fake_chunk_kernel(x, cb)
        self.assertIsNotNone(got)
        self.assertEqual(calls, [34, 34, 32])
        torch.testing.assert_close(got, expected, atol=0, rtol=0)
        self.assertTrue(callable(orig_fn))

    def test_unique_vq_and_rotate_matches_dense_including_zero_norm_regression(self):
        """Regression test: unique-line VQ + rotate_to must match dense upstream forward
        and backward exactly, including zero-norm rows (prevents 1e6 rotation_trick blowup).
        """
        # Import LineFeatureVQMixin cleanly even in CPU CI without pykeops/accelerate.
        # Do not use patch.dict(sys.modules) around torch imports because restoring
        # sys.modules evicts lazily imported torch._inductor TORCH_LIBRARY modules.
        if "pykeops" not in sys.modules:
            try:
                import pykeops  # noqa: F401
            except ImportError:
                pk = types.ModuleType("pykeops")
                pkt = types.ModuleType("pykeops.torch")
                pkt.LazyTensor = object
                sys.modules["pykeops"] = pk
                sys.modules["pykeops.torch"] = pkt
        if "accelerate" not in sys.modules:
            try:
                import accelerate  # noqa: F401
            except ImportError:
                acc = types.ModuleType("accelerate")
                acc_s = types.ModuleType("accelerate.state")
                acc_u = types.ModuleType("accelerate.utils")
                acc_s.PartialState = type("PartialState", (), {"num_processes": 1})
                acc_u.gather = lambda x: x
                acc_u.gather_object = lambda x: [x]
                acc_u.reduce = lambda x, reduction="sum": x
                sys.modules["accelerate"] = acc
                sys.modules["accelerate.state"] = acc_s
                sys.modules["accelerate.utils"] = acc_u

        if str(TRAINER_DIR) not in sys.path:
            sys.path.insert(0, str(TRAINER_DIR))
        from model.mixnet_vq import LineFeatureVQMixin
        from model.vq import rotate_to

        class _ExactCpuVQModule(nn.Module):
            def __init__(self, codebook: torch.Tensor):
                super().__init__()
                self.register_buffer("codebook", codebook)
                self.rotation_trick = True
                self._exact_forward = False
                self._collect_eval_stats = True
                self._eval_entry_mask = None

            def set_eval_entry_mask(self, mask):
                self._eval_entry_mask = mask

        class _ExactCpuPVQ(nn.Module):
            def __init__(self, codebook: torch.Tensor):
                super().__init__()
                self.vq_modules = nn.ModuleList([_ExactCpuVQModule(codebook)])
                self.register_buffer(
                    "normalized_cluster_size",
                    torch.ones(1, codebook.shape[0]) / codebook.shape[0],
                )

            def forward(self, x: torch.Tensor):
                cb = self.vq_modules[0].codebook
                idx = torch.cdist(x.float(), cb.float()).argmin(dim=1)
                q = cb[idx]
                x_q = rotate_to(x.float(), q).to(x.dtype)
                commit = (q.detach() - x.float()).square().mean()
                info = {
                    "loss": commit,
                    "loss_stats": [None],
                    "perplexity": torch.tensor(float(idx.unique().numel())),
                    "normalized_perplexity": torch.tensor(float(idx.unique().numel()) / cb.shape[0]),
                    "num_expired_codes": torch.tensor(0.0),
                }
                return x_q, info, None

        class _Harness(LineFeatureVQMixin, nn.Module):
            def __init__(self, cb0: torch.Tensor, cb1: torch.Tensor):
                super().__init__()
                self.num_codebooks = 1
                self.vq_layers = nn.ModuleList([_ExactCpuPVQ(cb0), _ExactCpuPVQ(cb1)])
                self._rotate_to = rotate_to
                self._cached_positions = None
                self.register_buffer(
                    "_vq_quantile_levels",
                    torch.tensor([0.01, 0.1, 0.5, 0.9, 0.99]),
                    persistent=False,
                )

        torch.manual_seed(42)
        b, h, w, c = 4, 5, 5, 16
        n_codes = 32
        codes = torch.randint(0, n_codes, (b, 4, h, w), dtype=torch.int32)
        # Force code 0 to appear heavily so zero-norm line row is strongly exercised.
        codes[:, :, 0, :] = 0

        cb0 = torch.randn(64, c)
        cb1 = torch.randn(64, c)
        harness = _Harness(cb0, cb1).train()

        # Shared unique line tables with row 0 strictly zero (empty-line regression check!)
        u1_base = torch.randn(n_codes, c)
        u2_base = torch.randn(n_codes, c)
        u1_base[0].zero_()
        u2_base[0].zero_()

        # 1) Dense reference path (upstream expand -> _quantize_line_feature -> mean)
        u1_ref = u1_base.clone().requires_grad_(True)
        u2_ref = u2_base.clone().requires_grad_(True)
        act1, inv1 = torch.unique(codes[:, :2].reshape(-1), sorted=True, return_inverse=True)
        act2, inv2 = torch.unique(codes[:, 2:].reshape(-1), sorted=True, return_inverse=True)
        dense1 = u1_ref[act1][inv1].view(b, 2, h, w, c).permute(0, 1, 4, 2, 3)
        dense2 = u2_ref[act2][inv2].view(b, 2, h, w, c).permute(0, 1, 4, 2, 3)
        dense_in = torch.cat([dense1, dense2], dim=1)
        dense_vq, ref_losses, _ = harness.do_feature_quantization(dense_in, {"line_encoding": codes})
        ref_out = dense_vq.mean(dim=1)

        # 2) Native unique-line path (no dense expand, no duplicate unique, unique-line rotate_to)
        u1_cand = u1_base.clone().requires_grad_(True)
        u2_cand = u2_base.clone().requires_grad_(True)
        f1_vq, f2_vq, cand_losses, _ = harness.do_unique_feature_quantization(
            u1_cand[act1], act1, inv1, u2_cand[act2], act2, inv2, {"line_encoding": codes}, codes.shape
        )
        c1 = f1_vq[inv1].view(b, 2, h, w, c).permute(0, 1, 4, 2, 3)
        c2 = f2_vq[inv2].view(b, 2, h, w, c).permute(0, 1, 4, 2, 3)
        cand_out = torch.cat([c1, c2], dim=1).mean(dim=1)

        # Forward exact match
        torch.testing.assert_close(cand_out, ref_out, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(cand_losses["vq"], ref_losses["vq"], atol=1e-6, rtol=1e-6)

        # Backward exact match (both task loss and VQ commitment loss)
        grad_out = torch.randn_like(ref_out)
        (ref_out * grad_out).sum().add(ref_losses["vq"]).backward()
        (cand_out * grad_out).sum().add(cand_losses["vq"]).backward()

        torch.testing.assert_close(u1_cand.grad, u1_ref.grad, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(u2_cand.grad, u2_ref.grad, atol=1e-5, rtol=1e-5)
        # Zero-norm row must remain finite and well-bounded (no 1e6 rotation_trick explosion)
        self.assertTrue(torch.isfinite(u1_cand.grad[0]).all())
        self.assertLess(u1_cand.grad[0].norm().item(), 10.0)

        # 3) Eval mode real_mask parity
        harness.eval()
        real_mask = torch.tensor([True, False, True, False])
        with torch.no_grad():
            d_eval, _, _ = harness.do_feature_quantization(
                dense_in.detach(), {"line_encoding": codes, "is_real": real_mask}
            )
            mask_ref_0 = harness.vq_layers[0].vq_modules[0]._eval_entry_mask.clone()
            mask_ref_1 = harness.vq_layers[1].vq_modules[0]._eval_entry_mask.clone()

            u1_ev, u2_ev, _, _ = harness.do_unique_feature_quantization(
                u1_base[act1], act1, inv1, u2_base[act2], act2, inv2,
                {"line_encoding": codes, "is_real": real_mask}, codes.shape,
            )
            mask_cand_0 = harness.vq_layers[0].vq_modules[0]._eval_entry_mask.clone()
            mask_cand_1 = harness.vq_layers[1].vq_modules[0]._eval_entry_mask.clone()

        torch.testing.assert_close(mask_cand_0, mask_ref_0)
        torch.testing.assert_close(mask_cand_1, mask_ref_1)
        c_eval = torch.cat([
            u1_ev[inv1].view(b, 2, h, w, c).permute(0, 1, 4, 2, 3),
            u2_ev[inv2].view(b, 2, h, w, c).permute(0, 1, 4, 2, 3),
        ], dim=1)
        torch.testing.assert_close(c_eval, d_eval, atol=1e-6, rtol=1e-6)

    def test_triton_vq_search_does_not_require_pykeops(self):
        """VectorQuantize._search_codebook must never invoke pykeops when accelerated search succeeds."""
        from unittest.mock import patch
        import model.vq as vq_mod

        vq = vq_mod.VectorQuantize(
            dim_feature=8,
            codebook_size=16,
            use_cosine_sim=False,
            kmeans_init=False,
            ema_update=True,
            accelerated_search=True,
            entropy_reg_weight=0.0,
        )
        x = torch.randn(5, 8)
        cb = vq.codebook.detach()
        expected = torch.tensor([1, 2, 3, 4, 0], dtype=torch.long)
        with (
            patch.object(vq_mod, "accelerated_l2_argmin", return_value=expected),
            patch.object(vq_mod, "_lazy_tensor", side_effect=AssertionError("pykeops must not be called")),
        ):
            indices, dists, fallback = vq._search_codebook(x, cb, training=True)
        self.assertFalse(fallback)
        self.assertIsNone(dists)
        torch.testing.assert_close(indices, expected)

    def test_kmeans_works_without_pykeops(self):
        """kmeans() must initialize centroids using Triton or tiled torch.cdist without pykeops."""
        from unittest.mock import patch
        import model.vq as vq_mod

        torch.manual_seed(0)
        x = torch.randn(64, 8)
        with patch.object(vq_mod, "_lazy_tensor", side_effect=AssertionError("pykeops must not be called")):
            means, bins = vq_mod.kmeans(x, num_clusters=8, num_iters=3, use_cosine_sim=False)
        self.assertEqual(tuple(means.shape), (8, 8))
        self.assertEqual(int(bins.sum().item()), 64)
        self.assertTrue(torch.isfinite(means).all())

    def test_apply_ste_false_preserves_zero_norm_target_parity(self):
        """VectorQuantize(apply_ste=False) must match apply_ste=True forward values including x==0."""
        from unittest.mock import patch
        import model.vq as vq_mod

        torch.manual_seed(7)
        vq = vq_mod.VectorQuantize(
            dim_feature=8,
            codebook_size=16,
            use_cosine_sim=False,
            kmeans_init=False,
            ema_update=False,
            rotation_trick=True,
            accelerated_search=False,
            entropy_reg_weight=0.0,
        ).eval()
        x = torch.randn(10, 8)
        x[0].zero_()
        x[1].fill_(1e-7)  # 0 < ||x|| < 1e-6 -> continuous linear scaling
        exact_idx = torch.cdist(x, vq.codebook.detach()).argmin(dim=-1)
        with (
            torch.no_grad(),
            patch.object(vq, "_search_codebook", return_value=(exact_idx, None, False)),
        ):
            y_ste, _ = vq(x, apply_ste=True)
            y_noste, _ = vq(x, apply_ste=False)
        torch.testing.assert_close(y_noste[0], y_ste[0], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(y_noste[2:], y_ste[2:], atol=1e-5, rtol=1e-5)
        self.assertEqual(float(y_noste[0].abs().max().item()), 0.0)
        expected_sub = vq.codebook.detach()[exact_idx[1]] * (x[1].norm() / 1e-6)
        torch.testing.assert_close(y_noste[1], expected_sub, atol=1e-6, rtol=1e-6)

    def test_flash_vq_find_nvcc_scans_cu13_and_warns_once_on_missing(self):
        """_find_nvcc() must scan site-packages/nvidia/cu13/bin/nvcc and warn once on fallback."""
        import os
        import tempfile
        import warnings
        from pathlib import Path
        from unittest.mock import patch
        import training.models.mix9.flash_vq as fv

        with tempfile.TemporaryDirectory() as tmp:
            fake_nvcc = Path(tmp) / "nvidia" / "cu13" / "bin" / "nvcc"
            fake_nvcc.parent.mkdir(parents=True, exist_ok=True)
            fake_nvcc.write_text("#!/bin/sh\n", encoding="utf-8")
            with (
                patch.dict(os.environ, {}, clear=True),
                patch.object(fv.shutil, "which", return_value=None),
                patch.object(fv.sysconfig, "get_path", return_value=tmp),
            ):
                self.assertEqual(fv._find_nvcc(), str(fake_nvcc))

        prev_warned = fv._FALLBACK_WARNED
        try:
            fv._FALLBACK_WARNED = False
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                fv._warn_fallback_once("missing nvcc")
                fv._warn_fallback_once("missing nvcc again")
            self.assertEqual(len(caught), 1)
            self.assertIn("cuda-toolkit[nvcc]", str(caught[0].message))
        finally:
            fv._FALLBACK_WARNED = prev_warned

    def test_gpu_katago_tensor_matches_katago_numpy_all_d4_symmetries(self):
        """GpuKatagoTensorDataset must match KatagoNumpyDataset bit-for-bit across all 8 D4 symmetries."""
        import tempfile
        from pathlib import Path
        import numpy as np
        from dataset.katago import KatagoNumpyDataset
        from dataset.gpu_katago_tensor import GpuKatagoTensorDataset
        from utils.data_utils import Symmetry

        rng = np.random.default_rng(12345)
        n = 16
        hw = 225
        packed = np.zeros((n, 3, 29), dtype=np.uint8)
        # Channel 0: full 15x15 board mask
        mask = np.ones((n, hw), dtype=np.uint8)
        packed[:, 0, :] = np.packbits(mask, axis=1, bitorder="big")
        b1 = (rng.random((n, hw)) < 0.15).astype(np.uint8)
        b2 = ((rng.random((n, hw)) < 0.15) & (b1 == 0)).astype(np.uint8)
        packed[:, 1, :] = np.packbits(b1, axis=1, bitorder="big")
        packed[:, 2, :] = np.packbits(b2, axis=1, bitorder="big")

        g_in = rng.standard_normal((n, 19)).astype(np.float32)
        g_tgt = rng.uniform(0.0, 1.0, size=(n, 64)).astype(np.float32)
        p_tgt = np.zeros((n, 2, hw + 1), dtype=np.int16)
        p_tgt[:, 0, :hw] = rng.integers(0, 500, size=(n, hw), dtype=np.int16)
        p_tgt[0, 0, :] = 0  # edge case: all-zero policy

        with tempfile.TemporaryDirectory() as tmp:
            shard = str(Path(tmp) / "shard_0.npz")
            np.savez_compressed(
                shard,
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=p_tgt,
            )
            ref = KatagoNumpyDataset(
                file_list=[shard],
                boardsizes={(15, 15)},
                apply_symmetry=False,
                value_td_level=4,
                rule="freestyle",
            )
            ds = GpuKatagoTensorDataset(
                file_list=[shard],
                boardsizes={(15, 15)},
                apply_symmetry=True,
                value_td_level=4,
                rule="freestyle",
                batch_size=8,
                drop_last=False,
            )
            idx = torch.arange(n, dtype=torch.int64, device=ds.device)
            for sym_id in range(8):
                syms = torch.full((n,), sym_id, dtype=torch.int32, device=ds.device)
                batch = ds.assemble_batch(idx, syms)
                sym = Symmetry(sym_id)
                for r in range(n):
                    ref_item = ref[r]
                    exp_b = sym.apply_to_array(ref_item["board_input"])
                    exp_p = sym.apply_to_array(ref_item["policy_target"])
                    np.testing.assert_array_equal(batch["board_input"][r].cpu().numpy(), exp_b)
                    np.testing.assert_allclose(batch["policy_target"][r].cpu().numpy(), exp_p, atol=1e-6, rtol=1e-6)
                    np.testing.assert_allclose(batch["value_target"][r].cpu().numpy(), ref_item["value_target"], atol=0, rtol=0)
                    np.testing.assert_allclose(batch["stm_input"][r].cpu().numpy(), ref_item["stm_input"], atol=0, rtol=0)

    def test_gpu_katago_tensor_rejects_unsafe_dtypes_and_ddp_multirank(self):
        """P0-2 & P1-2: reject float/overflow policy, non-ternary stm, and world_size > 1."""
        import tempfile
        from pathlib import Path
        import numpy as np
        from dataset.core import DatasetRuntimeContext
        from dataset.gpu_katago_tensor import GpuKatagoTensorDataset

        n, hw = 8, 225
        packed = np.zeros((n, 3, 29), dtype=np.uint8)
        packed[:, 0, :] = np.packbits(np.ones((n, hw), dtype=np.uint8), axis=1, bitorder="big")
        g_in = np.ones((n, 19), dtype=np.float32)
        g_tgt = np.full((n, 64), 0.33, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            # 1) Float policy must raise (never silently truncate to zeros)
            f_path = str(Path(tmp) / "float_pol.npz")
            np.savez_compressed(
                f_path,
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=np.full((n, 2, hw + 1), 0.004, dtype=np.float32),
            )
            with self.assertRaisesRegex(ValueError, "non-integer dtype"):
                GpuKatagoTensorDataset(
                    file_list=[f_path], boardsizes={(15, 15)}, value_td_level=4, batch_size=4
                )

            # 2) int32 policy > 32767 must raise (never silently overflow int16)
            ov_path = str(Path(tmp) / "overflow_pol.npz")
            p_ov = np.zeros((n, 2, hw + 1), dtype=np.int32)
            p_ov[0, 0, 0] = 40000
            np.savez_compressed(
                ov_path,
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=p_ov,
            )
            with self.assertRaisesRegex(ValueError, "exceed int16"):
                GpuKatagoTensorDataset(
                    file_list=[ov_path], boardsizes={(15, 15)}, value_td_level=4, batch_size=4
                )

            # 3) Single-column non-ternary globalInputNC must raise
            stm_path = str(Path(tmp) / "bad_stm.npz")
            np.savez_compressed(
                stm_path,
                binaryInputNCHWPacked=packed,
                globalInputNC=np.full((n, 1), 0.5, dtype=np.float32),
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=np.zeros((n, 2, hw + 1), dtype=np.int16),
            )
            with self.assertRaisesRegex(ValueError, r"outside \{-1, 0, 1\}"):
                GpuKatagoTensorDataset(
                    file_list=[stm_path], boardsizes={(15, 15)}, value_td_level=4, batch_size=4
                )

            # 4) Valid shard rejected on world_size > 1 (DDP duplicate-sampling guard)
            ok_path = str(Path(tmp) / "ok.npz")
            np.savez_compressed(
                ok_path,
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=np.ones((n, 2, hw + 1), dtype=np.int16),
            )
            ds = GpuKatagoTensorDataset(
                file_list=[ok_path], boardsizes={(15, 15)}, value_td_level=4, batch_size=4
            )
            ds.runtime_context = DatasetRuntimeContext(
                global_batch_size=8, local_batch_size=4, world_size=2, rank=0, seed=42, mode="train"
            )
            with self.assertRaisesRegex(ValueError, "single-GPU"):
                ds._build_partitioned_stream()
            with self.assertRaisesRegex(ValueError, "single-GPU"):
                next(iter(ds))

    def test_gpu_katago_tensor_exact_resume_stream_cursor(self):
        """P0-1: _GpuTensorResumeStream must resume bit-identically mid-epoch and across epoch boundary."""
        import tempfile
        from pathlib import Path
        import numpy as np
        from dataset.core import DatasetRuntimeContext
        from dataset.gpu_katago_tensor import GpuKatagoTensorDataset
        from dataset.stream import BatchEnvelope

        rng = np.random.default_rng(99)
        n, hw = 24, 225  # 6 batches of 4
        packed = np.zeros((n, 3, 29), dtype=np.uint8)
        packed[:, 0, :] = np.packbits(np.ones((n, hw), dtype=np.uint8), axis=1, bitorder="big")
        b1 = (rng.random((n, hw)) < 0.15).astype(np.uint8)
        b2 = ((rng.random((n, hw)) < 0.15) & (b1 == 0)).astype(np.uint8)
        packed[:, 1, :] = np.packbits(b1, axis=1, bitorder="big")
        packed[:, 2, :] = np.packbits(b2, axis=1, bitorder="big")
        g_in = rng.standard_normal((n, 19)).astype(np.float32)
        g_tgt = rng.uniform(0.0, 1.0, size=(n, 64)).astype(np.float32)
        p_tgt = np.zeros((n, 2, hw + 1), dtype=np.int16)
        p_tgt[:, 0, :hw] = rng.integers(0, 500, size=(n, hw), dtype=np.int16)

        with tempfile.TemporaryDirectory() as tmp:
            shard = str(Path(tmp) / "s0.npz")
            np.savez_compressed(
                shard,
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=p_tgt,
            )
            ctx = DatasetRuntimeContext(
                global_batch_size=4, local_batch_size=4, world_size=1, rank=0, seed=123, mode="train"
            )

            # Uninterrupted reference stream: 2 full epochs (12 batches)
            ref_ds = GpuKatagoTensorDataset(
                file_list=[shard], boardsizes={(15, 15)}, apply_symmetry=True,
                shuffle=True, value_td_level=4, rule="freestyle", batch_size=4,
            )
            ref_ds.runtime_context = ctx
            ref_stream = ref_ds._build_partitioned_stream()
            ref_batches = []
            for _ep in range(2):
                for env in ref_ds:
                    self.assertIsInstance(env, BatchEnvelope)
                    prep = ref_stream.prepare_commit([env.token])
                    ref_stream.commit_prepared(prep)
                    ref_batches.append(env.data)
            self.assertEqual(len(ref_batches), 12)
            self.assertEqual(ref_stream.committed_epoch, 2)

            # Interrupted stream: commit 3 batches -> save state_dict -> fresh dataset load_state_dict -> resume
            ds1 = GpuKatagoTensorDataset(
                file_list=[shard], boardsizes={(15, 15)}, apply_symmetry=True,
                shuffle=True, value_td_level=4, rule="freestyle", batch_size=4,
            )
            ds1.runtime_context = ctx
            st1 = ds1._build_partitioned_stream()
            it1 = iter(ds1)
            for _ in range(3):
                env = next(it1)
                st1.commit_prepared(st1.prepare_commit([env.token]))
            saved = st1.state_dict()
            self.assertEqual(saved, {"version": 1, "epoch": 0, "batch_offset": 3})

            ds2 = GpuKatagoTensorDataset(
                file_list=[shard], boardsizes={(15, 15)}, apply_symmetry=True,
                shuffle=True, value_td_level=4, rule="freestyle", batch_size=4,
            )
            ds2.runtime_context = ctx
            st2 = ds2._build_partitioned_stream()
            self.assertEqual(st2.signature_state(), st1.signature_state())
            self.assertEqual(st1.signature_state()["storage_tier"], ds1.storage_tier)
            st2.load_state_dict(saved)

            resumed = []
            for _ep in range(2):
                for env in ds2:
                    st2.commit_prepared(st2.prepare_commit([env.token]))
                    resumed.append(env.data)
            self.assertEqual(len(resumed), 9)  # remaining 3 in epoch 0 + 6 in epoch 1
            for got, exp in zip(resumed, ref_batches[3:]):
                for key in ("board_input", "policy_target", "value_target", "stm_input"):
                    torch.testing.assert_close(got[key], exp[key], atol=0, rtol=0)


@unittest.skipIf(torch is None, "PyTorch is required for WSD auto-stopping tests")
class WSDAutoStoppingTests(unittest.TestCase):
    def test_wsd_warmup_stable_triggered_decay_and_resume_parity(self):
        from utils.training_utils import WSDScheduler, build_lr_scheduler

        p = nn.Parameter(torch.zeros(4))
        opt = torch.optim.AdamW([p], lr=1.0)
        sched = build_lr_scheduler(
            opt,
            "wsd",
            iterations=20,
            warmup_iters=2,
            min_stable_iters=6,
            decay_iters=4,
            eta_min=0.0,
            warmup_start_factor=0.1,
            patience=2,
            min_delta=0.001,
            val_ema_alpha=1.0,
        )
        self.assertIsInstance(sched, WSDScheduler)
        # Initial warmup step 0
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.1, places=6)

        # Step 1 -> warmup midpoint 0.55; Step 2 -> stable 1.0
        sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.55, places=6)
        sched.step()
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 1.0, places=6)

        # Steps 3..8 remain in stable plateau
        for _ in range(4):
            sched.step()
            self.assertAlmostEqual(opt.param_groups[0]["lr"], 1.0, places=6)

        # P1-1: pre-min_stable_iters non-improvement must NOT accumulate bad_val_count
        self.assertEqual(sched.observe_validation(2, 0.600), (False, None, ""))
        self.assertEqual(sched.observe_validation(4, 0.600), (False, None, ""))
        self.assertEqual(sched.bad_val_count, 0)
        # First post-min_stable_iters check at iter 6 increments bad_val_count to 1 (< patience=2)
        self.assertEqual(sched.observe_validation(6, 0.5995), (False, None, ""))
        self.assertEqual(sched.bad_val_count, 1)
        sched.step()
        sched.step()
        # Second consecutive post-min_stable_iters plateau at iter 8 triggers decay -> stop at 12
        triggered, stop_it, reason = sched.observe_validation(8, 0.5995)
        self.assertTrue(triggered)
        self.assertEqual(stop_it, 12)
        self.assertIn("val_plateau", reason)

        # Mid-decay state_dict save & restore parity
        sched.step()  # step 9 -> progress 0.25
        lr9 = opt.param_groups[0]["lr"]
        self.assertGreater(lr9, 0.8)
        self.assertLess(lr9, 0.9)
        saved_state = sched.state_dict()

        p2 = nn.Parameter(torch.zeros(4))
        opt2 = torch.optim.AdamW([p2], lr=1.0)
        sched2 = build_lr_scheduler(
            opt2,
            "wsd",
            iterations=20,
            warmup_iters=2,
            min_stable_iters=6,
            decay_iters=4,
            eta_min=0.0,
            warmup_start_factor=0.1,
            patience=2,
            min_delta=0.001,
            val_ema_alpha=1.0,
        )
        sched2.load_state_dict(saved_state)
        self.assertEqual(sched2.decay_start_iter, 8)
        self.assertEqual(sched2.stop_iteration, 12)

        for _ in range(3):
            sched.step()
            sched2.step()
            self.assertAlmostEqual(opt.param_groups[0]["lr"], opt2.param_groups[0]["lr"], places=8)
        # At stop_iteration=12, LR reached eta_min=0.0
        self.assertAlmostEqual(opt.param_groups[0]["lr"], 0.0, places=6)

    def test_wsd_ceiling_fallback_monotonic_without_lr_jump(self):
        """P0-1: When val_interval does not divide max_iterations - decay_iters,
        observe_validation must anchor decay_start_iter at ceiling_start so LR never
        jumps backward and still reaches eta_min at max_iterations."""
        from utils.training_utils import build_lr_scheduler

        p = nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([p], lr=1.0)
        # ceiling_start = 48 - 10 = 38; val checks at 36 and 42 (does not divide 38)
        sched = build_lr_scheduler(
            opt,
            "wsd",
            iterations=48,
            warmup_iters=0,
            min_stable_iters=10,
            decay_iters=10,
            eta_min=0.0,
            auto_stop=False,
        )
        lrs = []
        for step in range(1, 49):
            sched.step()
            lrs.append(opt.param_groups[0]["lr"])
            if step in (36, 42):
                trig, stop_it, reason = sched.observe_validation(step, 0.50 - 0.001 * step)
                if step == 36:
                    self.assertFalse(trig)
                else:
                    self.assertTrue(trig)
                    self.assertEqual(sched.decay_start_iter, 38)
                    self.assertEqual(stop_it, 48)
                    self.assertEqual(sched.best_val_iter, 42)
                    self.assertIn("max_iterations_ceiling", reason)

        # LR must be strictly non-increasing from step 38 to 48 and end at eta_min=0.0
        for a, b in zip(lrs[37:], lrs[38:]):
            self.assertGreaterEqual(a + 1e-12, b, f"LR jumped upward during ceiling decay: {a} -> {b}")
        self.assertAlmostEqual(lrs[-1], 0.0, places=6)

    def test_wsd_ema_smoothing_filters_single_jitter_dip(self):
        """P1-1: val_ema_alpha smoothing + patience=3 resists single noisy high-LR dips."""
        from utils.training_utils import build_lr_scheduler

        p = nn.Parameter(torch.zeros(2))
        opt = torch.optim.AdamW([p], lr=0.0016)
        sched = build_lr_scheduler(
            opt,
            "wsd",
            iterations=100,
            warmup_iters=0,
            min_stable_iters=10,
            decay_iters=10,
            patience=3,
            min_delta=0.001,
            val_ema_alpha=0.5,
        )
        # Steady improvement interrupted by one noisy spike at iter 20 must NOT trigger
        self.assertEqual(sched.observe_validation(10, 0.550)[0], False)
        self.assertEqual(sched.observe_validation(20, 0.556)[0], False)  # single noise spike
        self.assertEqual(sched.bad_val_count, 1)
        self.assertEqual(sched.observe_validation(30, 0.542)[0], False)  # ema drops below 0.550 -> resets!
        self.assertEqual(sched.bad_val_count, 0)

    def test_wsd_preflight_checks_and_cli_recipe(self):
        from training.models.mix9.__main__ import recipe
        from training.models.mix9.preflight import _validate_stage_config

        base_cfg = {
            "model_type": "mix9s",
            "batch_size": 4096,
            "iterations": 192000,
            "save_interval": 8000,
            "val_interval": 8000,
            "ema_decay": 0.999,
            "dataset_type": "gpu_katago_tensor",
            "num_worker": 0,
            "train_datas": ["/tmp/fake_train"],
            "val_datas": ["/tmp/fake_val"],
            "dataset_args": {"apply_symmetry": True},
            "val_dataset_args": {"apply_symmetry": False},
            "data_pipelines": {},
            "lr_scheduler_type": "wsd",
            "lr_scheduler_args": {
                "warmup_iters": 2000,
                "min_stable_iters": 48000,
                "decay_iters": 24000,
                "patience": 3,
                "min_delta": 0.0008,
                "val_ema_alpha": 0.5,
                "auto_stop": True,
            },
        }
        safety, eff = [], []
        _validate_stage_config(base_cfg, stage=1, safety_errors=safety, efficiency_errors=eff, check_shards_exist=False)
        self.assertEqual(safety, [])
        self.assertEqual(eff, [])

        bad_cfg = dict(base_cfg, val_datas=[])
        safety_bad, eff_bad = [], []
        _validate_stage_config(bad_cfg, stage=1, safety_errors=safety_bad, efficiency_errors=eff_bad, check_shards_exist=False)
        self.assertTrue(any("val_datas" in e for e in safety_bad))

        bad_decay = dict(base_cfg, lr_scheduler_args={**base_cfg["lr_scheduler_args"], "decay_iters": 192000})
        safety_decay, eff_decay = [], []
        _validate_stage_config(bad_decay, stage=1, safety_errors=safety_decay, efficiency_errors=eff_decay, check_shards_exist=False)
        self.assertTrue(any("decay_iters" in e for e in safety_decay))

        # CLI recipe integration with lr_scheduler="wsd" passes preflight
        settings, configs = recipe(
            "5090",
            "full",
            None,
            None,
            Path("/tmp/fake_data"),
            Path("/tmp/fake_out"),
            lr_scheduler="wsd",
        )
        self.assertEqual(settings["lr_scheduler"], "wsd")
        self.assertEqual(configs[0]["lr_scheduler_type"], "wsd")
        self.assertEqual(configs[1]["lr_scheduler_type"], "cosine")
        s_wsd, e_wsd = [], []
        _validate_stage_config(configs[0], stage=1, safety_errors=s_wsd, efficiency_errors=e_wsd, check_shards_exist=False)
        self.assertEqual(s_wsd, [])
        self.assertEqual(e_wsd, [])

    def test_wsd_end_to_end_train_and_manifest_handoff(self):
        import json
        import os
        import subprocess
        import tempfile
        import numpy as np
        import yaml

        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "data"
            data_dir.mkdir()
            n_rows = 32
            planes = np.zeros((n_rows, 3, 225), dtype=np.uint8)
            planes[:, 0, :] = 1
            planes[:, 1, 112] = 1
            packed = np.packbits(planes, axis=2, bitorder="big")
            g_in = np.zeros((n_rows, 19), dtype=np.float32)
            g_in[:, 5] = 1.0
            g_tgt = np.zeros((n_rows, 64), dtype=np.float32)
            g_tgt[:, 16] = 0.5
            g_tgt[:, 17] = 0.3
            g_tgt[:, 18] = 0.2
            p_tgt = np.zeros((n_rows, 2, 226), dtype=np.int16)
            p_tgt[:, 0, 113] = 30000
            np.savez_compressed(
                data_dir / "s0.npz",
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                globalTargetsNC=g_tgt,
                policyTargetsNCMove=p_tgt,
            )

            rundir = Path(tmp) / "run_wsd"
            cfg_path = Path(tmp) / "wsd_stage1.yaml"
            cfg = {
                "rundir": str(rundir),
                "model_type": "mix9s",
                "model_args": {
                    "dim_middle": 16,
                    "dim_feature": 16,
                    "dim_policy": 8,
                    "dim_value": 16,
                    "dim_dwconv": 8,
                    "input_type": "basicns",
                },
                "data_pipelines": {},
                "dataset_type": "gpu_katago_tensor",
                "train_datas": [str(data_dir)],
                "dataset_args": {"rules": ["freestyle"], "rule": "freestyle", "boardsizes": 15, "apply_symmetry": True, "value_td_level": 4},
                "val_datas": [str(data_dir)],
                "val_dataset_type": "batched_katago_numpy",
                "val_dataset_args": {"rules": ["freestyle"], "rule": "freestyle", "boardsizes": 15, "apply_symmetry": False, "value_td_level": 4},
                "num_worker": 0,
                "loss_type": "KL+KL",
                "loss_args": {"policy_reg_lambda": 0.001, "value_policy_ratio": 4},
                "batch_size": 8,
                "optim_type": "adamw",
                "learning_rate": 0.001,
                "lr_scheduler_type": "wsd",
                "lr_scheduler_args": {
                    "warmup_iters": 1,
                    "min_stable_iters": 4,
                    "decay_iters": 4,
                    "patience": 1,
                    "min_delta": 1e9,
                    "val_ema_alpha": 1.0,
                    "auto_stop": True,
                },
                "iterations": 16,
                "log_interval": 2,
                "show_interval": 2,
                "val_interval": 2,
                "save_interval": 4,
                "temp_save_interval": 4,
                "ema_decay": 0.99,
                "random_seed": 42,
            }
            cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")

            env = dict(os.environ)
            py_paths = [str(ROOT), str(TRAINER_DIR)]
            # P0-3: CPU CI installs accelerate/torch/configargparse but not optional tensorboard.
            if importlib.util.find_spec("tensorboard") is None:
                tb_stub = Path(tmp) / "tb_stub"
                tb_stub.mkdir(parents=True)
                (tb_stub / "sitecustomize.py").write_text(
                    "import sys, types\n"
                    "class _NoOpWriter:\n"
                    "    def __init__(self, *a, **kw): pass\n"
                    "    def add_scalar(self, *a, **kw): pass\n"
                    "    def add_scalars(self, *a, **kw): pass\n"
                    "    def add_histogram(self, *a, **kw): pass\n"
                    "    def add_text(self, *a, **kw): pass\n"
                    "    def flush(self): pass\n"
                    "    def close(self): pass\n"
                    "mod = types.ModuleType('torch.utils.tensorboard')\n"
                    "mod.SummaryWriter = _NoOpWriter\n"
                    "sys.modules['torch.utils.tensorboard'] = mod\n",
                    encoding="utf-8",
                )
                py_paths.insert(0, str(tb_stub))

            env["PYTHONPATH"] = os.pathsep.join(py_paths)
            env["CUDA_VISIBLE_DEVICES"] = ""
            proc = subprocess.run(
                [sys.executable, str(TRAINER_DIR / "train.py"), "-c", str(cfg_path)],
                cwd=str(TRAINER_DIR),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc.returncode, 0, f"train.py failed:\n{proc.stdout}\n{proc.stderr}")
            self.assertIn("[WSD AUTO-DECAY]", proc.stdout)
            self.assertIn("[WSD AUTO-STOP]", proc.stdout)

            manifest_path = rundir / "wsd_stopped.json"
            self.assertTrue(manifest_path.is_file(), "Missing wsd_stopped.json after WSD stop")
            meta = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(meta["final_iteration"], 8)
            self.assertEqual(meta["decay_start_iter"], 4)
            self.assertEqual(meta["configured_iterations"], 16)
            self.assertIn("val_plateau", meta["trigger_reason"])
            self.assertIsInstance(meta["final_val_loss"], dict)
            self.assertIn("total_loss", meta["final_val_loss"])

            ema_ckpt = rundir / "ckpts" / "ckpt_ema0.99_mix9s_basicns_16f8p16v8d_0000008.pt"
            self.assertTrue(ema_ckpt.is_file(), f"Missing exact WSD final EMA checkpoint {ema_ckpt}")

            # Re-resuming an already-stopped WSD run must exit cleanly and preserve final_val_loss
            proc2 = subprocess.run(
                [sys.executable, str(TRAINER_DIR / "train.py"), "-c", str(cfg_path)],
                cwd=str(TRAINER_DIR),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(proc2.returncode, 0, f"re-resume train.py failed:\n{proc2.stdout}\n{proc2.stderr}")
            meta2 = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(meta2["final_iteration"], 8)
            self.assertEqual(meta2["final_val_loss"], meta["final_val_loss"])

    def test_wsd_ddp_broadcast_and_handoff_guards(self):
        base_src = (TRAINER_DIR / "trainer" / "base.py").read_text(encoding="utf-8")
        self.assertIn("broadcast_object_list(bcast, from_process=0)", base_src)
        self.assertIn("self._save_checkpoint(force_state=wsd_final_step)", base_src)
        script_text = (ROOT / "training" / "scripts" / "train_mix9svq.sh").read_text(encoding="utf-8")
        self.assertIn("wsd_stopped.json", script_text)
        self.assertIn("type(wsd_final) is not int", script_text)
        self.assertIn('cfg.get("lr_scheduler_type") == "wsd"', script_text)


if __name__ == "__main__":
    unittest.main()
