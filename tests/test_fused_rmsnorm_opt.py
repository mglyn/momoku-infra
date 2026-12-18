"""CPU unit tests for KataGomo algebraic-cancellation RMSNorm & 2-barrier fused Residual+RMSNorm."""

from __future__ import annotations

import ast
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _reference_two_pass_rmsnorm_int8(x_f16: np.ndarray, gamma_f16: np.ndarray, eps: float = 1e-6):
    """Exact NumPy model of original 2-pass rmsnormInt8WarpKernel."""
    x = x_f16.astype(np.float32)
    g = gamma_f16.astype(np.float32)
    c_dim = x.shape[-1]
    ss = np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32)
    rstd = np.float32(1.0) / np.sqrt(ss * np.float32(1.0 / c_dim) + np.float32(eps), dtype=np.float32)
    y = x * (rstd * g)
    mx = np.max(np.abs(y), axis=-1, keepdims=True)
    mx_c = np.maximum(mx, np.float32(1e-12))
    sc = mx_c * np.float32(1.0 / 127.0)
    inv_s = np.float32(127.0) / mx_c
    q = np.clip(np.rint(y * inv_s), -128.0, 127.0).astype(np.int8)
    return q, sc.squeeze(-1)


def _algebraic_one_pass_rmsnorm_int8(x_f16: np.ndarray, gamma_f16: np.ndarray, eps: float = 1e-6):
    """Exact NumPy model of algebraic-cancellation 1-pass RMSNorm+INT8."""
    x = x_f16.astype(np.float32)
    g = gamma_f16.astype(np.float32)
    c_dim = x.shape[-1]
    ss = np.sum(x * x, axis=-1, keepdims=True, dtype=np.float32)
    yg = x * g
    mx_raw = np.max(np.abs(yg), axis=-1, keepdims=True)
    rstd = np.float32(1.0) / np.sqrt(ss * np.float32(1.0 / c_dim) + np.float32(eps), dtype=np.float32)
    mx = mx_raw * rstd
    mx_c = np.maximum(mx, np.float32(1e-12))
    sc = mx_c * np.float32(1.0 / 127.0)
    inv_raw = np.where(mx > np.float32(1e-12), np.float32(127.0) / np.maximum(mx_raw, np.float32(1e-30)), (np.float32(127.0) / np.float32(1e-12)) * rstd)
    q = np.clip(np.rint(yg * inv_raw), -128.0, 127.0).astype(np.int8)
    return q, sc.squeeze(-1)


class FusedRmsNormOptTests(unittest.TestCase):
    def test_algebraic_rstd_cancellation_matches_two_pass_across_normal_extreme_and_zero_rows(self):
        rng = np.random.default_rng(20261219)
        for c_dim in (256, 384):
            x_rows = []
            # Normal midgame activation rows
            x_rows.append(rng.normal(0.0, 2.5, size=(64, c_dim)).astype(np.float16))
            # Large-magnitude outlier rows (SwiGLU residual spikes)
            x_rows.append(rng.normal(0.0, 40.0, size=(16, c_dim)).astype(np.float16))
            # Tiny near-zero rows
            x_rows.append((rng.normal(0.0, 1e-4, size=(16, c_dim))).astype(np.float16))
            # Exact all-zero row + single-nonzero row
            zeros = np.zeros((4, c_dim), dtype=np.float16)
            zeros[1, 0] = np.float16(1e-6)
            zeros[2, c_dim - 1] = np.float16(-12.5)
            x_rows.append(zeros)
            x = np.concatenate(x_rows, axis=0)
            gamma = rng.uniform(0.2, 2.0, size=(1, c_dim)).astype(np.float16)

            q_ref, sc_ref = _reference_two_pass_rmsnorm_int8(x, gamma)
            q_opt, sc_opt = _algebraic_one_pass_rmsnorm_int8(x, gamma)

            self.assertTrue(np.isfinite(sc_opt).all())
            # Exact zero row produces zero int8 output and floor scale 1e-12 / 127
            self.assertTrue(np.all(q_opt[-4] == 0))
            self.assertAlmostEqual(float(sc_opt[-4]), 1e-12 / 127.0, places=18)

            # Scales match to < 1e-6 relative error; int8 codes differ by at most 1 LSB on 0.5 ties
            rel_sc = np.abs(sc_ref - sc_opt) / np.maximum(np.abs(sc_ref), 1e-12)
            self.assertLess(float(rel_sc.max()), 1e-6)
            max_q_diff = int(np.max(np.abs(q_ref.astype(np.int16) - q_opt.astype(np.int16))))
            self.assertLessEqual(max_q_diff, 1)
            exact_rate = float(np.mean(q_ref == q_opt))
            self.assertGreater(exact_rate, 0.9999)

            # Zero-gamma row also hits exact underflow branch without NaN/Inf
            gamma_zero = np.zeros((1, c_dim), dtype=np.float16)
            q_z, sc_z = _algebraic_one_pass_rmsnorm_int8(x[:4], gamma_zero)
            self.assertTrue(np.all(q_z == 0))
            self.assertTrue(np.allclose(sc_z, 1e-12 / 127.0, rtol=1e-6, atol=0.0))

    def test_patch_and_setup_script_register_fused_rmsnorm_opt(self):
        patch_path = ROOT / "patches" / "katagomo-fused-rmsnorm-opt.patch"
        setup_path = ROOT / "katagomo" / "setup_katagomo.sh"
        self.assertTrue(patch_path.is_file(), f"Missing {patch_path}")
        raw = patch_path.read_bytes()
        self.assertNotIn(b"\r\n", raw, "Patch must use pure LF line endings")
        patch_txt = raw.decode("utf-8")
        for token in (
            "cpp/neuralnet/fastcuda_kernels.cu",
            "mx_raw",
            "inv_raw",
            "hReg[2][2][G_PER_W]",
            "outRmsCredit",
            "dnRmsCredit",
        ):
            self.assertIn(token, patch_txt)
        added_code_lines = [
            ln[1:]
            for ln in patch_txt.splitlines()
            if ln.startswith("+") and not ln.startswith("+++") and not ln[1:].lstrip().startswith("//")
        ]
        self.assertGreater(len(added_code_lines), 50)
        self.assertFalse(
            any("smem.red.h" in ln for ln in added_code_lines),
            "New fused Residual+RMSNorm patch must not add smem.red.h staging",
        )

        setup_txt = setup_path.read_text(encoding="utf-8")
        self.assertIn("katagomo-fused-rmsnorm-opt.patch", setup_txt)
        # Order check: must appear after sm120-fastcuda.patch
        self.assertLess(
            setup_txt.index("katagomo-sm120-fastcuda.patch"),
            setup_txt.index("katagomo-fused-rmsnorm-opt.patch"),
        )

    def test_verify_fused_rmsnorm_accuracy_uses_no_bare_asserts_and_cli_runs_under_O(self):
        script = ROOT / "tests" / "verify_fused_rmsnorm_accuracy.py"
        tree = ast.parse(script.read_text(encoding="utf-8"))
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(asserts, [], f"Bare assert found at lines {asserts}; use _require() for python -O safety")

        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        with tempfile.TemporaryDirectory() as td:
            res = subprocess.run(
                [sys.executable, "-O", str(script), "--help"],
                cwd=td,
                env=env,
                capture_output=True,
                text=True,
                timeout=30.0,
            )
            self.assertEqual(res.returncode, 0, f"--help failed under -O without PYTHONPATH:\n{res.stderr}")
            self.assertIn("--katago", res.stdout)
            self.assertIn("--ref-katago", res.stdout)


if __name__ == "__main__":
    unittest.main()
