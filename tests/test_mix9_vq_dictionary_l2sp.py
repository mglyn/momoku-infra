"""Unit and parity tests for P1: Mix9sVQDictionaryNet, bit-exact .bin.lz4 loader, and L2-SP anchoring."""

from __future__ import annotations

import hashlib
import io
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import lz4.frame
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_ROOT = REPO_ROOT / "training" / "trainer"
for _p in (str(REPO_ROOT), str(TRAINER_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from model import build_model  # noqa: E402
from model.mixnet_vq import Mix9sVQDictionaryNet, NUM_LINE_ENCODINGS  # noqa: E402
from model.serialization import build_serializer  # noqa: E402
from model.serialization.mixnet_vq import Mix9sVQDictionaryNetSerializer  # noqa: E402
from model.serialization.mixnet_vq_loader import (  # noqa: E402
    BOARDSIZE_15_BIT,
    CODEBOOK_ENTRIES,
    EXPECTED_BODY_BYTES,
    FEATURE_DIM,
    FREESTYLE_RULE_BIT,
    MIX9SVQ_F64_ARCH_HASH,
    MIX9SVQ_MAGIC,
    convert_mix9svq_binary_to_ckpt,
    load_mix9svq_binary_to_state_dict,
    read_mix9svq_binary,
)


def _find_local_official_weight() -> Path | None:
    candidates = [
        os.environ.get("MOMOKU_NNUE_WEIGHT", ""),
        r"C:\Users\12037\Desktop\rapfi\Networks\mix9svq\mix9svqfreestyle_bsmix.bin.lz4",
        "/opt/momoku/weights/mix9svqfreestyle_bsmix.bin.lz4",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _find_local_momoku_binary() -> Path | None:
    candidates = [
        os.environ.get("MOMOKU_ENGINE", ""),
        r"C:\Users\12037\Desktop\momoku\build\cmake\nnue-avx2\bin\release\momok_0.0.9_nnue_release.exe",
        "/opt/momoku/repo/build/cmake/linux-nnue-avx512vnni/bin/release/momok_0.0.9_nnue_release",
        "/opt/momoku/repo/build/cmake/linux-nnue-avx2/bin/release/momok_0.0.9_nnue_release",
    ]
    for c in candidates:
        if c and Path(c).is_file():
            return Path(c)
    return None


def _build_synthetic_quantized_dict_model(seed: int = 1234) -> Mix9sVQDictionaryNet:
    rng = np.random.default_rng(seed)
    model = build_model(
        "mix9svq_dictionary",
        dim_middle=128,
        dim_feature=FEATURE_DIM,
        dim_policy=32,
        dim_value=64,
        dim_dwconv=32,
        input_type="basicns",
        codebook_size=CODEBOOK_ENTRIES,
    )
    with torch.no_grad():
        # Populated with exact quantized values so step-0 export is byte-exact
        assign = rng.integers(0, CODEBOOK_ENTRIES, size=(2, NUM_LINE_ENCODINGS), dtype=np.int32)
        cb_i16 = rng.integers(-512, 512, size=(2, CODEBOOK_ENTRIES, FEATURE_DIM), dtype=np.int16)
        for m in range(2):
            bc = np.bincount(assign[m], minlength=CODEBOOK_ENTRIES)
            cb_i16[m, bc == 0] = 0
        model.set_dictionary(torch.from_numpy(cb_i16.astype(np.float32) / 32.0), torch.from_numpy(assign))

        dw_w_i16 = rng.integers(-2000, 2001, size=(32, 1, 3, 3), dtype=np.int16)
        dw_b_i16 = rng.integers(-200, 201, size=(32,), dtype=np.int16)
        model.feature_dwconv.conv.weight.copy_(torch.from_numpy(dw_w_i16.astype(np.float32) / 65536.0))
        model.feature_dwconv.conv.bias.copy_(torch.from_numpy(dw_b_i16.astype(np.float32) / 128.0))

        for name, p in model.named_parameters():
            if name in ("centroids", "feature_dwconv.conv.weight", "feature_dwconv.conv.bias"):
                continue
            if name == "policy_output.weight":
                raw_f = rng.normal(0.0, 1e-6, size=p.shape).astype(np.float32)
                p.copy_(torch.from_numpy(raw_f * float(128**3)))
            elif name == "policy_output.bias":
                p.copy_(torch.from_numpy(rng.normal(0.0, 0.5, size=p.shape).astype(np.float32)))
            elif name.endswith(".weight"):
                w_i8 = rng.integers(-64, 65, size=p.shape, dtype=np.int8)
                p.copy_(torch.from_numpy(w_i8.astype(np.float32) / 128.0))
            elif name.endswith(".bias"):
                b_i32 = rng.integers(-2000, 2001, size=p.shape, dtype=np.int32)
                p.copy_(torch.from_numpy(b_i32.astype(np.float32) / 16384.0))
    model.eval()
    return model


def _write_mix9svq_file(model: Mix9sVQDictionaryNet, out_path: Path, compress_lz4: bool = True) -> bytes:
    serializer = build_serializer("mix9svq_dictionary", rules=["freestyle"], boardsizes=[15])
    buf = io.BytesIO()
    with torch.no_grad():
        serializer.serialize(buf, model, torch.device("cpu"))
    body = buf.getvalue()
    assert len(body) == EXPECTED_BODY_BYTES

    desc = b"synthetic-mix9svq-test"
    header = struct.pack(
        "<5I",
        MIX9SVQ_MAGIC,
        MIX9SVQ_F64_ARCH_HASH,
        FREESTYLE_RULE_BIT,
        BOARDSIZE_15_BIT,
        len(desc),
    )
    raw = header + desc + body
    if compress_lz4:
        out_path.write_bytes(lz4.frame.compress(raw))
    else:
        out_path.write_bytes(raw)
    return body


class TestMix9sVQDictionaryAndL2SP(unittest.TestCase):
    def test_fast_10bit_packer_matches_legacy_bit_loop(self):
        rng = np.random.default_rng(7)
        arr = rng.integers(-512, 512, size=(1, 128, 64), dtype=np.int16)

        # Legacy bit-by-bit loop from Mix9svqNetSerializer
        flat = arr.reshape(-1).astype("<i2")
        bitmask = np.uint64(1023)
        u64 = np.uint64(0)
        bits_used = 0
        legacy_out = io.BytesIO()
        for i in range(flat.shape[0]):
            v = flat[i].astype(np.uint64) & bitmask
            u64 |= v << np.uint64(bits_used)
            if 64 - bits_used >= 10:
                bits_used += 10
            else:
                legacy_out.write(u64.tobytes())
                u64 = v >> np.uint64(64 - bits_used)
                bits_used = 10 - (64 - bits_used)
        if bits_used > 0:
            legacy_out.write(u64.tobytes())

        fast_out = io.BytesIO()
        Mix9sVQDictionaryNetSerializer._write_codebook_fast(fast_out, arr)
        self.assertEqual(fast_out.getvalue(), legacy_out.getvalue())

    def test_synthetic_bit_exact_roundtrip_and_ckpt_conversion(self):
        model = _build_synthetic_quantized_dict_model(seed=42)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            for ext, comp in (("model.bin.lz4", True), ("model.bin", False)):
                bin_path = td_path / ext
                orig_body = _write_mix9svq_file(model, bin_path, compress_lz4=comp)
                orig_sha = hashlib.sha256(orig_body).hexdigest()

                pt_path = td_path / f"{ext}.pt"
                meta = convert_mix9svq_binary_to_ckpt(bin_path, pt_path, verify_roundtrip=True)
                self.assertEqual(meta["source_body_sha256"], orig_sha)
                self.assertEqual(meta["roundtrip_body_sha256"], orig_sha)

                # Verify trailing garbage after LZ4 frame is rejected (P2-02)
                if comp:
                    bad_lz4 = td_path / "trailing_garbage.bin.lz4"
                    bad_lz4.write_bytes(bin_path.read_bytes() + b"\x00\x01\x02\x03")
                    with self.assertRaises(ValueError):
                        read_mix9svq_binary(bad_lz4)

                # Verify forward pass produces exact same outputs before/after roundtrip
                ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
                reloaded = build_model("mix9svq_dictionary")
                reloaded.load_state_dict(ckpt["model"], strict=True)
                reloaded.eval()

                board = torch.zeros((2, 2, 15, 15), dtype=torch.float32)
                board[0, 0, 7, 7] = 1.0
                board[0, 1, 7, 8] = 1.0
                board[1, 0, 0, 0] = 1.0
                board[1, 1, 14, 14] = 1.0
                with torch.no_grad():
                    out1 = model({"board_input": board})
                    out2 = reloaded({"board_input": board})
                self.assertTrue(torch.equal(out1["value"], out2["value"]))
                self.assertTrue(torch.equal(out1["policy"], out2["policy"]))

    def test_freeze_modes_and_value_only_policy_bit_exactness(self):
        with self.assertRaises(ValueError):
            build_model("mix9svq_dictionary", freeze_mode="bogus_mode")

        base_model = _build_synthetic_quantized_dict_model(seed=99)
        base_sd = {k: v.clone() for k, v in base_model.state_dict().items()}

        # Check all 4 modes
        for mode, expect_trainable_prefixes in (
            ("none", {"centroids", "feature_dwconv", "policy_pwconv_weight_linear", "policy_output", "value_"}),
            ("policy", {"centroids", "feature_dwconv", "value_"}),
            ("value_only", {"value_"}),
            ("trunk_freeze", {"policy_pwconv_weight_linear", "policy_output", "value_"}),
        ):
            m = build_model("mix9svq_dictionary", freeze_mode=mode)
            for name, p in m.named_parameters():
                expected = any(name.startswith(pref) for pref in expect_trainable_prefixes)
                self.assertEqual(p.requires_grad, expected, f"mode={mode} param={name}")

        # Verify 3 optimizer steps in value_only leave policy & trunk 100% bit-identical
        m_val = build_model("mix9svq_dictionary", freeze_mode="value_only")
        m_val.load_state_dict(base_sd, strict=True)
        m_val.train()
        opt = torch.optim.AdamW([p for p in m_val.parameters() if p.requires_grad], lr=1e-2, weight_decay=0.0)

        board = torch.zeros((4, 2, 15, 15), dtype=torch.float32)
        board[0, 0, 7, 7] = 1.0
        board[1, 1, 6, 8] = 1.0
        board[2, 0, 3, 4] = 1.0
        board[3, 1, 12, 11] = 1.0
        with torch.no_grad():
            m_val.eval()
            pol_before = m_val({"board_input": board})["policy"].clone()
            val_before = m_val({"board_input": board})["value"].clone()
            m_val.train()

        target = torch.tensor([[0.8, 0.1, 0.1]] * 4, dtype=torch.float32)
        for _ in range(3):
            opt.zero_grad()
            res = m_val({"board_input": board})
            loss = torch.nn.functional.kl_div(
                torch.log_softmax(res["value"], dim=1), target, reduction="batchmean"
            )
            loss.backward()
            opt.step()

        m_val.eval()
        with torch.no_grad():
            pol_after = m_val({"board_input": board})["policy"]
            val_after = m_val({"board_input": board})["value"]
        self.assertTrue(torch.equal(pol_before, pol_after))
        self.assertFalse(torch.equal(val_before, val_after))
        for name, p in m_val.named_parameters():
            if not p.requires_grad:
                self.assertTrue(torch.equal(p.detach(), base_sd[name]), f"Frozen param mutated: {name}")

    def test_l2sp_analytical_step_and_trainer_resume_guardrails(self):
        from trainer.base import BaseTrainer
        from trainer.supervised import SupervisedTrainer
        from utils.file_utils import save_torch_ckpt

        model = _build_synthetic_quantized_dict_model(seed=77)
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            anchor_pt = td_path / "anchor.pt"
            save_torch_ckpt(str(anchor_pt), model.state_dict())

            # Check invalid l2sp_lambda values
            with self.assertRaises(ValueError):
                BaseTrainer.__init__(
                    object.__new__(BaseTrainer),
                    rundir=str(td_path / "r1"),
                    iterations=2,
                    batch_size=2,
                    dataset_type="katago_numpy",
                    train_datas=[],
                    model_type="mix9svq_dictionary",
                    l2sp_lambda=-0.1,
                )
            with self.assertRaises(ValueError):
                BaseTrainer.__init__(
                    object.__new__(BaseTrainer),
                    rundir=str(td_path / "r2"),
                    iterations=2,
                    batch_size=2,
                    dataset_type="katago_numpy",
                    train_datas=[],
                    model_type="mix9svq_dictionary",
                    l2sp_lambda=0.1,
                    load_from=None,
                    l2sp_anchor_path=None,
                )
            with self.assertRaises(ValueError):
                BaseTrainer.__init__(
                    object.__new__(BaseTrainer),
                    rundir=str(td_path / "r3"),
                    iterations=2,
                    batch_size=2,
                    dataset_type="katago_numpy",
                    train_datas=[],
                    model_type="mix9svq_dictionary",
                    learning_rate=0.5,
                    l2sp_lambda=2.0,
                    load_from=str(anchor_pt),
                )

            # Verify exact decoupled L2-SP shrinkage AND exact FP32 fixed-point at p == anchor (P2-01)
            p_anchor = torch.tensor([15.96875, -2.0, 3.0], dtype=torch.float32)
            p_fixed = p_anchor.clone()
            p_cur = torch.tensor([15.0, -1.0, 1.0], dtype=torch.float32)
            dummy = object.__new__(BaseTrainer)
            dummy.l2sp_lambda = 0.25
            dummy._l2sp_anchors = [(p_cur, p_anchor.clone(), 0)]
            expected = torch.lerp(p_cur, p_anchor, 0.1 * 0.25)
            dummy._apply_l2sp_after_optimizer([0.1])
            self.assertTrue(torch.allclose(p_cur, expected, atol=1e-7))
            metrics = dummy._l2sp_distance_metrics()
            self.assertAlmostEqual(float(metrics["l2sp_l2_dist"]), float((expected - p_anchor).norm()), places=6)
            self.assertAlmostEqual(float(metrics["l2sp_max_abs"]), float((expected - p_anchor).abs().max()), places=6)

            # 1,000 repeated L2-SP steps at p == anchor must have ZERO FP32 drift
            dummy_fp = object.__new__(BaseTrainer)
            dummy_fp.l2sp_lambda = 0.1
            dummy_fp._l2sp_anchors = [(p_fixed, p_anchor.clone(), 0)]
            for _ in range(1000):
                dummy_fp._apply_l2sp_after_optimizer([1e-4])
            self.assertTrue(torch.equal(p_fixed, p_anchor), f"FP32 drift at anchor: {p_fixed} vs {p_anchor}")

            # Verify resume config check rejects changed lambda or anchor digest
            dummy._l2sp_anchor_sha256 = "a" * 64
            dummy._validate_l2sp_resume_config({"lambda": 0.25, "anchor_sha256": "a" * 64}, "state.pt")
            with self.assertRaises(RuntimeError):
                dummy._validate_l2sp_resume_config({"lambda": 0.50, "anchor_sha256": "a" * 64}, "state.pt")
            with self.assertRaises(RuntimeError):
                dummy._validate_l2sp_resume_config({"lambda": 0.25, "anchor_sha256": "b" * 64}, "state.pt")
            with self.assertRaises(RuntimeError):
                dummy._validate_l2sp_resume_config(None, "state.pt")

            # Real end-to-end SupervisedTrainer CPU run + save + resume with L2-SP & value_only (P2-03)
            data_dir = td_path / "shards"
            data_dir.mkdir()
            n_rows = 8
            # Valid non-overlapping 15x15 boards (packed uint8 3-ch format expected by gpu_katago_tensor)
            boards_u8 = np.zeros((n_rows, 225, 3), dtype=np.uint8)
            boards_u8[:, :, 0] = 1  # mask = 1 on all 15x15 cells
            for i in range(n_rows):
                boards_u8[i, 7 * 15 + 7, 1] = 1  # own stone at (7,7)
                boards_u8[i, 7 * 15 + 8, 2] = 1  # opp stone at (8,7)
                boards_u8[i, (5 + (i % 2)) * 15 + (5 + (i // 2)), 1] = 1  # unique non-overlapping own stone
            packed = np.packbits(boards_u8.transpose(0, 2, 1), axis=2, bitorder="big")
            pol_t = np.zeros((n_rows, 2, 226), dtype=np.int16)
            pol_t[:, 0, 100] = 30000
            val_t = np.zeros((n_rows, 64), dtype=np.float32)
            # value_td_level=4 -> W, L, D in globalTargetsNC indices [0,1,2] / [3,4,5] / ...
            val_t[:, 0] = 0.7
            val_t[:, 1] = 0.2
            val_t[:, 2] = 0.1
            val_t[:, 3] = 0.7
            val_t[:, 4] = 0.2
            val_t[:, 5] = 0.1
            val_t[:, 24] = 0.7
            val_t[:, 25] = 0.2
            val_t[:, 26] = 0.1
            g_in = np.zeros((n_rows, 19), dtype=np.float32)
            g_in[:, 5] = -1.0
            np.savez(
                data_dir / "shard_000.npz",
                binaryInputNCHWPacked=packed,
                globalInputNC=g_in,
                policyTargetsNCMove=pol_t,
                globalTargetsNC=val_t,
            )

            rundir = td_path / "l2sp_run"
            common_kwargs = dict(
                rundir=str(rundir),
                batch_size=4,
                gradient_accumulation_steps=1,
                use_cpu=True,
                performance_level=0,
                dataset_type="gpu_katago_tensor",
                train_datas=[str(data_dir)],
                dataset_args={"rules": ["freestyle"], "rule": "freestyle", "boardsizes": 15, "apply_symmetry": False, "value_td_level": 0},
                num_worker=0,
                model_type="mix9svq_dictionary",
                model_args={"freeze_mode": "value_only"},
                load_from=str(anchor_pt),
                optim_type="adamw",
                learning_rate=1e-3,
                weight_decay=0.0,
                l2sp_lambda=10.0,
                lr_scheduler_type="step",
                log_interval=1,
                show_interval=10,
                save_interval=2,
                temp_save_interval=2,
                val_interval=100,
                ema_decay=0.9,
            )
            tr1 = SupervisedTrainer(iterations=2, **common_kwargs)
            tr1.run()
            self.assertEqual(tr1.state.iteration, 2)
            # Verify frozen policy/trunk stayed bitwise identical to anchor, value moved
            orig_sd = model.state_dict()
            for k, p in tr1._unwrap(tr1.model).named_parameters():
                if not p.requires_grad:
                    self.assertTrue(torch.equal(p.detach().cpu(), orig_sd[k]), f"Frozen {k} mutated")
            # Resume to iteration 4 with identical L2-SP config -> must succeed and stay anchored to step-0 anchor_pt
            tr2 = SupervisedTrainer(iterations=4, **common_kwargs)
            self.assertEqual(tr2.state.iteration, 2)
            tr2.run()
            self.assertEqual(tr2.state.iteration, 4)
            self.assertEqual(tr2._l2sp_anchor_sha256, tr1._l2sp_anchor_sha256)
            # Resuming with changed l2sp_lambda MUST fail loudly on L2-SP config mismatch
            bad_kwargs = dict(common_kwargs, iterations=6, l2sp_lambda=5.0)
            with self.assertRaisesRegex(RuntimeError, "L2-SP configuration"):
                SupervisedTrainer(**bad_kwargs)

    def test_real_official_bit_exact_roundtrip_and_momoku_uci_parity(self):
        official = _find_local_official_weight()
        if official is None:
            self.skipTest("Local OFFICIAL mix9svqfreestyle_bsmix.bin.lz4 not available")

        parsed = read_mix9svq_binary(official, require_freestyle_15=True)
        with tempfile.TemporaryDirectory() as td:
            pt_path = Path(td) / "official_dict.pt"
            meta = convert_mix9svq_binary_to_ckpt(official, pt_path, verify_roundtrip=True)
            self.assertEqual(meta["source_body_sha256"], parsed["body_sha256"])
            self.assertEqual(meta["roundtrip_body_sha256"], parsed["body_sha256"])

            momoku_exe = _find_local_momoku_binary()
            if momoku_exe is None:
                return

            # Verify PyTorch Mix9sVQDictionaryNet forward matches real Momoku C++ UCI eval + policy
            ckpt = torch.load(pt_path, map_location="cpu", weights_only=True)
            model = build_model("mix9svq_dictionary")
            model.load_state_dict(ckpt["model"], strict=True)
            model.eval()

            positions = [
                ["7,7"],
                ["7,7", "7,8", "8,8", "6,6", "8,6"],
                ["7,7", "6,6", "8,8", "7,6", "6,7", "5,8", "5,6", "9,9"],
                ["0,0", "14,14", "0,14", "14,0", "7,7", "7,8"],
            ]
            boards = torch.zeros((len(positions), 2, 15, 15), dtype=torch.float32)
            for bi, mvs in enumerate(positions):
                stm = len(mvs) % 2
                for ply, mv in enumerate(mvs):
                    x, y = (int(v) for v in mv.split(","))
                    ch = 0 if (ply % 2) == stm else 1
                    boards[bi, ch, y, x] = 1.0

            with torch.no_grad():
                out = model({"board_input": boards})
                wdl_torch = torch.softmax(out["value"], dim=1).numpy()  # [B, 3] (W, L, D)
                pol_logits_torch = out["policy"].squeeze(1).numpy()  # [B, 15, 15]

            cmds = ["uci", f"setoption name NNUEFile value {official}", "isready"]
            for mvs in positions:
                if mvs:
                    cmds.append("position startpos moves " + " ".join(mvs))
                else:
                    cmds.append("position startpos")
                cmds.append("eval")
                cmds.append("policy")
            cmds.append("quit")
            proc = subprocess.run(
                [str(momoku_exe)],
                input="\n".join(cmds) + "\n",
                text=True,
                capture_output=True,
                timeout=30,
                check=True,
            )
            eval_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info eval ")]
            pol_lines = [l.strip() for l in proc.stdout.splitlines() if l.startswith("info policy ")]
            self.assertEqual(len(eval_lines), len(positions))
            self.assertEqual(len(pol_lines), len(positions))

            max_wdl_diff = 0.0
            max_pol_diff = 0.0
            for bi, (el, pl) in enumerate(zip(eval_lines, pol_lines)):
                toks = el.split()
                # info eval <cp> wdl <w> <d> <l> nnue 1
                w_idx = toks.index("wdl")
                w_uci = float(toks[w_idx + 1]) / 1000.0
                d_uci = float(toks[w_idx + 2]) / 1000.0
                l_uci = float(toks[w_idx + 3]) / 1000.0
                w_pt, l_pt, d_pt = float(wdl_torch[bi, 0]), float(wdl_torch[bi, 1]), float(wdl_torch[bi, 2])
                max_wdl_diff = max(max_wdl_diff, abs(w_pt - w_uci), abs(l_pt - l_uci), abs(d_pt - d_uci))

                # Compare empty-cell softmax policy probabilities against UCI permille policy
                occ = (boards[bi, 0] + boards[bi, 1]).numpy() > 0
                logits_empty = np.where(occ, -1e9, pol_logits_torch[bi])
                logits_empty = logits_empty - np.max(logits_empty)
                probs_pt = np.exp(logits_empty)
                probs_pt = np.where(occ, 0.0, probs_pt)
                probs_pt /= probs_pt.sum()

                ptoks = pl.split()
                # info policy nnue 1 x,y:permille ...
                for t in ptoks[4:]:
                    if ":" not in t:
                        continue
                    coord, pm = t.split(":", 1)
                    x, y = (int(v) for v in coord.split(","))
                    max_pol_diff = max(max_pol_diff, abs(float(probs_pt[y, x]) - float(pm) / 1000.0))

            # UCI outputs rounded permille (resolution 0.001 -> max rounding diff 0.0005)
            self.assertLessEqual(max_wdl_diff, 0.002, f"WDL parity diff too high: {max_wdl_diff}")
            self.assertLessEqual(max_pol_diff, 0.002, f"Policy parity diff too high: {max_pol_diff}")

            # Verify full OFFICIAL model forward parity across CPU and CUDA when GPU is available (P2-05)
            if torch.cuda.is_available():
                model_gpu = model.cuda()
                with torch.no_grad():
                    out_gpu = model_gpu({"board_input": boards.cuda()})
                self.assertTrue(torch.allclose(out["value"], out_gpu["value"].cpu(), atol=1e-4))
                self.assertTrue(torch.allclose(out["policy"], out_gpu["policy"].cpu(), atol=1e-4))

    def test_gpu_triton_line_encoder_bit_exact_parity(self):
        """Directly test Triton `encode_boards_to_lines` vs CPU `_encode_boards_11_torch` (P2-04)."""
        if not torch.cuda.is_available():
            self.skipTest("CUDA GPU required for direct Triton line-encoder parity test")
        from model.mixnet_vq import _encode_boards_11_torch
        from training.models.mix9.fused_lines import encode_boards_to_lines

        boards = torch.zeros((4, 2, 15, 15), dtype=torch.float32)
        for bi, mvs in enumerate(
            [
                ["7,7"],
                ["7,7", "7,8", "8,8", "6,6", "8,6"],
                ["0,0", "14,14", "0,14", "14,0", "7,7", "7,8"],
                ["2,3", "12,11", "4,5", "10,9", "6,7", "8,7", "5,4"],
            ]
        ):
            stm = len(mvs) % 2
            for ply, mv in enumerate(mvs):
                x, y = (int(v) for v in mv.split(","))
                boards[bi, 0 if (ply % 2) == stm else 1, y, x] = 1.0

        codes_cpu = _encode_boards_11_torch(boards)
        codes_triton = encode_boards_to_lines(boards.cuda()).cpu()
        self.assertTrue(torch.equal(codes_cpu, codes_triton))


if __name__ == "__main__":
    unittest.main()
