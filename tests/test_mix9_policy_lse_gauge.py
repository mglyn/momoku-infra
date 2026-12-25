"""Unit tests for per-position Policy LSE gauge pinning (PR #57)."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen import build_dataset as bd  # noqa: E402
from datagen import nnue_value_relabel as vr  # noqa: E402
from eval import model_checkup as mc  # noqa: E402
from scripts import run_experiment as runner  # noqa: E402
from tests.test_nnue_value_relabel import (  # noqa: E402
    _ExactCoordFakeMomokuUci,
    _make_audited_source_dataset,
)

try:
    import torch

    TRAINER_ROOT = ROOT / "training" / "trainer"
    if str(TRAINER_ROOT) not in sys.path:
        sys.path.insert(0, str(TRAINER_ROOT))
    from dataset.gpu_katago_tensor import GpuKatagoTensorDataset  # noqa: E402
    from trainer.loss.supervised import (  # noqa: E402
        _parse_policy_lse_args,
        compute_supervised_loss_statistics,
        compute_supervised_losses,
        policy_lse_loss,
    )
except ImportError:  # pragma: no cover - CPU-only / non-torch test environments
    torch = None  # type: ignore[assignment]
    GpuKatagoTensorDataset = None  # type: ignore[assignment]
    _parse_policy_lse_args = None  # type: ignore[assignment]
    compute_supervised_loss_statistics = None  # type: ignore[assignment]
    compute_supervised_losses = None  # type: ignore[assignment]
    policy_lse_loss = None  # type: ignore[assignment]


def _write_minimal_shard(path: Path, n: int = 8, *, include_lse: bool = False, lse_vals: np.ndarray | None = None):
    """Write a production-schema-valid 15x15 KataGo NPZ shard (even ply=2, stm=-1, 27-col globalTargetsNC)."""
    hw = bd.HW
    bn = np.zeros((n, 3, bd.PACKED_BYTES), dtype=np.uint8)
    mask_bits = np.ones((n, hw), dtype=np.uint8)
    bn[:, 0, :] = np.packbits(mask_bits, axis=1, bitorder="big")
    own_bits = np.zeros((n, hw), dtype=np.uint8)
    opp_bits = np.zeros((n, hw), dtype=np.uint8)
    for i in range(n):
        own_bits[i, i % 10] = 1
        opp_bits[i, 100 + (i % 10)] = 1
    bn[:, 1, :] = np.packbits(own_bits, axis=1, bitorder="big")
    bn[:, 2, :] = np.packbits(opp_bits, axis=1, bitorder="big")
    # Even ply (1 own, 1 opp): Black to move -> stm = -1 under Freestyle parity contract
    gi = np.full((n, 1), -1, dtype=np.int8)
    gt = np.zeros((n, 27), dtype=np.float32)
    for slot in vr.TD_VALUE_SLOTS:
        gt[:, slot : slot + 3] = np.array([0.4, 0.3, 0.3], dtype=np.float32)
    gt[:, 25:27] = 1.0
    pt = np.zeros((n, 1, hw + 1), dtype=np.int16)
    pt[:, 0, 50] = 30000
    payload = {
        "binaryInputNCHWPacked": bn,
        "globalInputNC": gi,
        "globalTargetsNC": gt,
        "policyTargetsNCMove": pt,
    }
    if include_lse:
        payload["policyLseN"] = (
            lse_vals.astype(np.float32)
            if lse_vals is not None
            else np.linspace(9.5, 13.0, n, dtype=np.float32)
        )
    np.savez(path, **payload)


@unittest.skipIf(torch is None, "torch not installed")
class TestPolicyLseLoss(unittest.TestCase):
    def test_empty_mask_ignores_occupied_and_empty_board_and_nan(self):
        torch.manual_seed(0)
        b, h, w = 4, 15, 15
        board = torch.zeros((b, 2, h, w), dtype=torch.int8)
        # Row 0: even ply=2 (1 own, 1 opp)
        board[0, 0, 7, 7] = 1
        board[0, 1, 7, 8] = 1
        # Row 1: odd ply=3 (1 own, 2 opp — valid STM parity)
        board[1, 0, 3, 3] = 1
        board[1, 1, 3, 4] = 1
        board[1, 1, 4, 4] = 1
        # Row 2: empty board (ply == 0) -> must be masked out!
        # Row 3: odd ply=1 (0 own, 1 opp), non-finite target -> must be masked out!
        board[3, 1, 5, 5] = 1

        logits = torch.randn((b, 1, h, w), dtype=torch.float32, requires_grad=True)
        # Put huge logits on occupied cells of row 0 to verify occupied cells are excluded
        with torch.no_grad():
            logits[0, 0, 7, 7] = 500.0
            logits[0, 0, 7, 8] = 400.0

        # Compute exact expected empty-cell LSE for row 0 and row 1
        occ0 = ((board[0, 0] != 0) | (board[0, 1] != 0)).reshape(-1)
        occ1 = ((board[1, 0] != 0) | (board[1, 1] != 0)).reshape(-1)
        lse0 = torch.logsumexp(logits.detach()[0, 0].reshape(-1)[~occ0], dim=0).item()
        lse1 = torch.logsumexp(logits.detach()[1, 0].reshape(-1)[~occ1], dim=0).item()

        target_lse = torch.tensor([lse0 + 1.5, lse1 - 0.5, 12.0, float("nan")], dtype=torch.float32)
        loss = policy_lse_loss(logits, target_lse, board, reduction="mean")
        expected = (1.5**2 + (-0.5) ** 2) / 2.0
        self.assertAlmostEqual(float(loss.item()), expected, places=5)

        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        # Occupied cells on row 0 and all cells on masked rows 2 & 3 must have strictly zero grad
        self.assertEqual(float(logits.grad[0, 0, 7, 7].item()), 0.0)
        self.assertEqual(float(logits.grad[0, 0, 7, 8].item()), 0.0)
        self.assertEqual(float(logits.grad[2].abs().max().item()), 0.0)
        self.assertEqual(float(logits.grad[3].abs().max().item()), 0.0)

    def test_compute_supervised_losses_fail_closed_and_eval_fallback(self):
        b, h, w = 3, 15, 15
        board = torch.zeros((b, 2, h, w), dtype=torch.int8)
        board[:, 0, 7, 7] = 1
        board[:, 1, 7, 8] = 1
        val_t = torch.tensor([[0.5, 0.3, 0.2]] * b, dtype=torch.float32)
        pol_t = torch.zeros((b, h, w), dtype=torch.float32)
        pol_t[:, 6, 6] = 1.0
        results = {
            "value": torch.zeros((b, 3), dtype=torch.float32, requires_grad=True),
            "policy": torch.zeros((b, 1, h, w), dtype=torch.float32, requires_grad=True),
        }
        data_no_lse = {
            "board_input": board,
            "value_target": val_t,
            "policy_target": pol_t,
        }
        # Training MUST fail closed if policy_lse_lambda > 0 and policy_lse missing
        with self.assertRaisesRegex(KeyError, "policy_lse"):
            compute_supervised_losses("KL+KL", data_no_lse, results, policy_lse_lambda=0.02)

        # Validation MUST gracefully skip policy_lse_loss on legacy val shards lacking policy_lse
        val_loss_dict, _ = compute_supervised_loss_statistics(
            "KL+KL", data_no_lse, results, policy_lse_lambda=0.02
        )
        self.assertNotIn("policy_lse_loss", val_loss_dict)

        # Training + validation WITH policy_lse both compute & log policy_lse_loss
        data_with_lse = {**data_no_lse, "policy_lse": torch.full((b,), 10.5, dtype=torch.float32)}
        total_loss, ldict, _ = compute_supervised_losses(
            "KL+KL", data_with_lse, results, policy_reg_lambda=0.0, policy_lse_lambda=0.02
        )
        self.assertIn("policy_lse_loss", ldict)
        # All 223 empty cells have logit 0 -> pred_lse = ln(223)
        expected_lse_mse = (math.log(223.0) - 10.5) ** 2
        self.assertAlmostEqual(float(ldict["policy_lse_loss"].item()), expected_lse_mse, places=4)
        self.assertTrue(torch.isfinite(total_loss))

        val_ld2, _ = compute_supervised_loss_statistics(
            "KL+KL", data_with_lse, results, policy_reg_lambda=0.0, policy_lse_lambda=0.02
        )
        self.assertIn("policy_lse_loss", val_ld2)

    def test_parse_policy_lse_args_validation(self):
        self.assertEqual(_parse_policy_lse_args({}), 0.0)
        self.assertAlmostEqual(_parse_policy_lse_args({"policy_lse_lambda": 0.02}), 0.02)
        for bad in (True, -0.01, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                _parse_policy_lse_args({"policy_lse_lambda": bad})


@unittest.skipIf(torch is None, "torch not installed")
class TestGpuKatagoTensorPolicyLse(unittest.TestCase):
    def test_loads_policy_lse_rejects_mixed_and_preserves_legacy_resume_signature(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            s0 = root / "s0.npz"
            s1 = root / "s1.npz"
            lse0 = np.array([10.1, 10.2, 10.3, 10.4], dtype=np.float32)
            lse1 = np.array([11.1, 11.2, 11.3, 11.4], dtype=np.float32)
            _write_minimal_shard(s0, n=4, include_lse=True, lse_vals=lse0)
            _write_minimal_shard(s1, n=4, include_lse=True, lse_vals=lse1)

            ds = GpuKatagoTensorDataset(
                [str(s0), str(s1)],
                boardsizes={(15, 15)},
                apply_symmetry=True,
                shuffle=False,
                batch_size=4,
            )
            self.assertIsNotNone(ds.policy_lse)
            idx_dev = ds.device if ds.storage_tier == "gpu_vram" else torch.device("cpu")
            idx = torch.tensor([0, 3, 5, 7], dtype=torch.int64, device=idx_dev)
            syms = torch.tensor([0, 3, 5, 7], dtype=torch.int32, device=idx_dev)
            batch = ds.assemble_batch(idx, syms)
            self.assertIn("policy_lse", batch)
            expected = np.array([10.1, 10.4, 11.2, 11.4], dtype=np.float32)
            np.testing.assert_allclose(batch["policy_lse"].cpu().numpy(), expected, rtol=0, atol=1e-6)

            # On CUDA+Triton gpu_vram tier, verify static fullstep gather matches assemble_batch row-for-row
            if ds.storage_tier == "gpu_vram":
                static_b, perm_b, sym_b, off_gpu = ds.allocate_static_fullstep_buffers()
                ds.fill_static_epoch_buffers(0, perm_b, sym_b)
                ds.gather_into_static_batch(static_b, perm_b, sym_b, off_gpu, advance_offset=False)
                ref_b = ds.assemble_batch(perm_b[:4], sym_b[:4] if sym_b is not None else None)
                np.testing.assert_allclose(
                    static_b["policy_lse"].cpu().numpy(),
                    ref_b["policy_lse"].cpu().numpy(),
                    rtol=0,
                    atol=1e-6,
                )

            # LSE stream MUST tag has_policy_lse=True in signature_state
            lse_sig = ds._build_partitioned_stream().signature_state()
            self.assertIs(lse_sig.get("has_policy_lse"), True)

            # Mixed shards (one with policyLseN, one without) MUST fail closed
            s_nolse = root / "s_nolse.npz"
            _write_minimal_shard(s_nolse, n=4, include_lse=False)
            with self.assertRaisesRegex(ValueError, "mixed shards"):
                GpuKatagoTensorDataset([str(s0), str(s_nolse)], boardsizes={(15, 15)}, batch_size=4)

            # Legacy shards without policyLseN MUST keep legacy signature_state (no has_policy_lse key)
            ds_legacy = GpuKatagoTensorDataset([str(s_nolse)], boardsizes={(15, 15)}, batch_size=4)
            self.assertIsNone(ds_legacy.policy_lse)
            legacy_sig = ds_legacy._build_partitioned_stream().signature_state()
            self.assertNotIn("has_policy_lse", legacy_sig)
            self.assertNotEqual(legacy_sig, lse_sig)
            leg_dev = ds_legacy.device if ds_legacy.storage_tier == "gpu_vram" else torch.device("cpu")
            b_leg = ds_legacy.assemble_batch(torch.tensor([0, 1], dtype=torch.int64, device=leg_dev))
            self.assertNotIn("policy_lse", b_leg)


class TestRelabelAndSpecPolicyLse(unittest.TestCase):
    def test_audit_rejects_mixed_policy_lse_shards_and_enforces_require_flag(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mixed_dir = root / "mixed_ds"
            mixed_dir.mkdir()
            _write_minimal_shard(mixed_dir / "sh_0000.npz", n=4, include_lse=True)
            _write_minimal_shard(mixed_dir / "sh_0001.npz", n=4, include_lse=False)
            aud_mix = bd.audit_dataset_from_disk(
                mixed_dir, expected_total_rows=8, policy_sum=30000, require_valid_stone_parity=True
            )
            self.assertFalse(aud_mix["pass"])
            self.assertTrue(any("Mixed policyLseN" in v for v in aud_mix["violations"]))

            # Homogeneous legacy dir passes default & require_policy_lse=False, fails require_policy_lse=True
            leg_dir = root / "leg_ds"
            leg_dir.mkdir()
            _write_minimal_shard(leg_dir / "sh_0000.npz", n=4, include_lse=False)
            aud_leg_ok = bd.audit_dataset_from_disk(
                leg_dir, expected_total_rows=4, policy_sum=30000, require_valid_stone_parity=True, require_policy_lse=False
            )
            self.assertTrue(aud_leg_ok["pass"], aud_leg_ok["violations"])
            aud_leg_req = bd.audit_dataset_from_disk(
                leg_dir, expected_total_rows=4, policy_sum=30000, require_valid_stone_parity=True, require_policy_lse=True
            )
            self.assertFalse(aud_leg_req["pass"])
            self.assertTrue(any("require_policy_lse=True" in v for v in aud_leg_req["violations"]))

    def test_relabel_saves_policy_lse_and_enforces_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src_dir = root / "ds_src"
            dst_dir = root / "ds_dst_lse"
            w_path = root / "official.bin.lz4"
            w_path.write_bytes(b"fake-official-weight")
            _make_audited_source_dataset(src_dir, two_shards=False)

            mv_even = ("0,0", "14,14")
            mv_odd = ("7,0", "2,1", "14,14")
            wld_even = np.array([[0.70, 0.20, 0.10]], dtype=np.float32)
            wld_odd = np.array([[0.30, 0.40, 0.30]], dtype=np.float32)
            pol_even = np.zeros((1, bd.HW), dtype=np.float32)
            pol_even[0, 50] = 0.60
            pol_even[0, 51] = 0.40
            pol_odd = np.zeros((1, bd.HW), dtype=np.float32)
            pol_odd[0, 60] = 0.75
            pol_odd[0, 61] = 0.25

            def _eval3(own_opp: np.ndarray):
                unp = np.unpackbits(own_opp, axis=2, bitorder="big")[:, :, : bd.HW]
                plys = unp.sum(axis=(1, 2))
                wlds = np.concatenate([wld_even if p == 2 else wld_odd for p in plys], axis=0)
                pols = np.concatenate([pol_even if p == 2 else pol_odd for p in plys], axis=0)
                lses = np.array([11.25 if p == 2 else 12.75 for p in plys], dtype=np.float32)
                return wlds, pols, lses

            fake_uci = _ExactCoordFakeMomokuUci(
                {mv_even: (700, 100, 200), mv_odd: (300, 300, 400)},
                policy_by_moves={
                    mv_even: [("5,3", 600), ("6,3", 400)],
                    mv_odd: [("0,4", 750), ("1,4", 250)],
                },
            )
            with mock.patch.object(vr.subprocess, "Popen", return_value=fake_uci):
                mf = vr.relabel_dataset_values(
                    src_dataset=src_dir,
                    dst_dataset=dst_dir,
                    weight_path=w_path,
                    beta=1.0,
                    policy_beta=1.0,
                    save_policy_lse=True,
                    shard_prefix="lse_test",
                    evaluator=_eval3,
                    engine_path=root / "fake_momoku",
                    crosscheck_samples=10,
                    overwrite=True,
                )

            vr_meta = mf["value_relabel"]
            self.assertTrue(vr_meta["save_policy_lse"])
            self.assertAlmostEqual(vr_meta["policy_lse_min"], 11.25, places=4)
            self.assertAlmostEqual(vr_meta["policy_lse_max"], 12.75, places=4)
            with np.load(dst_dir / "lse_test_0000.npz") as z:
                self.assertIn("policyLseN", z.files)
                self.assertEqual(z["policyLseN"].dtype, np.float32)
                self.assertEqual(z["policyLseN"].shape, (z["binaryInputNCHWPacked"].shape[0],))

            # Reuse check MUST pass for save_policy_lse=True and FAIL for save_policy_lse=False
            exp_vr = {
                "diagnostic_only": True,
                "beta": 1.0,
                "policy_beta": 1.0,
                "save_policy_lse": True,
                "weight": str(w_path),
                "source_dataset": str(src_dir),
            }
            runner._verify_reusable_dataset(dst_dir, expected_cfg=None, verify_hashes=True, expected_value_relabel=exp_vr)
            with self.assertRaisesRegex(RuntimeError, "save_policy_lse"):
                runner._verify_reusable_dataset(
                    dst_dir,
                    expected_cfg=None,
                    verify_hashes=False,
                    expected_value_relabel={**exp_vr, "save_policy_lse": False},
                )

            # save_policy_lse=True with policy_beta=0 MUST fail closed
            with self.assertRaisesRegex(ValueError, "requires policy_beta > 0"):
                vr.relabel_dataset_values(
                    src_dataset=src_dir,
                    dst_dataset=root / "ds_bad",
                    weight_path=w_path,
                    beta=1.0,
                    policy_beta=0.0,
                    save_policy_lse=True,
                    shard_prefix="bad",
                    evaluator=_eval3,
                    engine_path=root / "fake_momoku",
                    crosscheck_samples=10,
                    overwrite=True,
                )

    def test_distill_15m_off_vp_lse_single_variable_parity(self):
        base_dir = ROOT / "experiments" / "distill_15m_off_vp"
        cand_dir = ROOT / "experiments" / "distill_15m_off_vp_lse"
        spec = runner.load_experiment_spec(cand_dir / "experiment.yaml")
        self.assertEqual(spec["experiment_id"], "distill_15m_off_vp_lse")
        self.assertEqual(spec["dataset_mode"], "value_relabel")
        self.assertTrue(spec["value_relabel"]["save_policy_lse"])
        self.assertEqual(spec["value_relabel"]["beta"], 1.0)
        self.assertEqual(spec["value_relabel"]["policy_beta"], 1.0)

        for st in ("stage1.yaml", "stage2.yaml"):
            b_cfg = yaml.safe_load((base_dir / st).read_text(encoding="utf-8"))
            c_cfg = yaml.safe_load((cand_dir / st).read_text(encoding="utf-8"))
            self.assertEqual(c_cfg["loss_args"]["policy_reg_lambda"], 0.0)
            self.assertAlmostEqual(c_cfg["loss_args"]["policy_lse_lambda"], 0.02)
            # Compare every non-LSE loss_arg (e.g. value_policy_ratio, value_direction_lambda, vq_lambda)
            b_la = {k: v for k, v in b_cfg["loss_args"].items() if k not in ("policy_reg_lambda", "policy_lse_lambda")}
            c_la = {k: v for k, v in c_cfg["loss_args"].items() if k not in ("policy_reg_lambda", "policy_lse_lambda")}
            self.assertEqual(b_la, c_la, f"Unexpected loss_args drift in {st}")
            b_cmp = {k: v for k, v in b_cfg.items() if k not in ("train_datas", "loss_args")}
            c_cmp = {k: v for k, v in c_cfg.items() if k not in ("train_datas", "loss_args")}
            self.assertEqual(b_cmp, c_cmp, f"Non-LSE drift in {st}")


class TestModelCheckupPlyRawLogitDrift(unittest.TestCase):
    def test_calibration_distinguishes_ply_slope_drift_from_uniform_global_shift(self):
        def _prof(near_all, by_ply):
            return {
                "label": "M",
                "weight": {"name": "m.bin.lz4", "sha256": "0" * 64},
                "oracle": {
                    "value": {"cp_median_abs": 100.0, "cp_p90_abs": 650.0, "spearman_v": 0.68},
                    "policy": {"top1_acc": 0.51, "top3_acc": 0.76, "top5_acc": 0.85, "mcts_cross_entropy": 1.70},
                    "raw_logits": {"near_mean": near_all, "gap1_5": 3.60},
                    "raw_logits_by_ply": {k: {"near_mean": v} for k, v in by_ply.items()},
                },
            }

        ref = _prof(2.68, {"0-12": 2.54, "25-36": 2.62, "56+": 3.20})
        # Global near_mean matches (2.68), but opening is +1.40 and endgame is -1.54 (like B1_shift!)
        drifted = _prof(2.68, {"0-12": 3.94, "25-36": 2.10, "56+": 1.66})
        cal = mc.compute_calibration_vs_reference(drifted, ref)
        self.assertEqual(cal["raw_logit_near_mean_shift"], 0.0)
        self.assertAlmostEqual(cal["raw_logit_near_mean_shift_by_ply"]["0-12"], 1.40, places=4)
        self.assertAlmostEqual(cal["raw_logit_near_mean_shift_by_ply"]["56+"], -1.54, places=4)
        self.assertAlmostEqual(cal["raw_logit_ply_slope_drift"], -2.94, places=4)
        self.assertTrue(any("raw_logit_ply_gauge_drift" in w for w in cal["warnings"]))

        # Pure uniform +0.84 global shift across all ply bands MUST trigger global gauge warning ONLY, NOT ply_gauge_drift!
        uniform = _prof(2.68 + 0.84, {"0-12": 2.54 + 0.84, "25-36": 2.62 + 0.84, "56+": 3.20 + 0.84})
        cal_u = mc.compute_calibration_vs_reference(uniform, ref)
        self.assertAlmostEqual(cal_u["raw_logit_near_mean_shift"], 0.84, places=4)
        self.assertAlmostEqual(cal_u["raw_logit_ply_slope_drift"], 0.0, places=4)
        self.assertTrue(any("raw_logit_gauge_drift" in w for w in cal_u["warnings"]))
        self.assertFalse(any("raw_logit_ply_gauge_drift" in w for w in cal_u["warnings"]))

        # Aligned candidate triggers zero ply-gauge warnings
        aligned = _prof(2.68, {"0-12": 2.60, "25-36": 2.65, "56+": 3.15})
        cal_ok = mc.compute_calibration_vs_reference(aligned, ref)
        self.assertFalse(any("raw_logit_ply_gauge_drift" in w for w in cal_ok["warnings"]))


if __name__ == "__main__":
    unittest.main()
