"""CPU unit tests for KataGomo streaming evalraw patch, labeler, and accuracy guard."""

from __future__ import annotations

from pathlib import Path
import stat
import sys
import tempfile
import textwrap
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datagen.label_teacher_stream import (  # noqa: E402
    BOARD_SIZE,
    HW,
    PACKED_BYTES,
    build_teacher_meta,
    discover_shards,
    run_streaming_label,
    validate_teacher_shard,
)
from tests.verify_evalraw_accuracy import (  # noqa: E402
    _has_five_in_row,
    _run_evalraw_stdio,
    compute_accuracy_metrics,
    make_synthetic_test_boards,
    rotate_packed_boards,
    rotate_policy,
)


def _independent_d4_coord(r: int, c: int, sym: int) -> tuple[int, int]:
    """Independent forward coordinate map matching _d4_perm gather semantics."""
    # Gather does: out = grid; if fy: out=out[::-1,:]; if fx: out=out[:,::-1]; if tr: out=out.T
    # Therefore original (r, c) lands at (r', c') via:
    nr = (BOARD_SIZE - 1 - r) if (sym & 1) else r
    nc = (BOARD_SIZE - 1 - c) if (sym & 2) else c
    if sym & 4:
        nr, nc = nc, nr
    return nr, nc


def _make_mock_katago(tdp: Path) -> Path:
    mock_src = textwrap.dedent(
        f"""\
        #!{sys.executable}
        import struct, sys
        import numpy as np
        assert sys.argv[1] == "evalraw"
        assert "-stdio" in sys.argv
        stdin = sys.stdin.buffer
        stdout = sys.stdout.buffer
        while True:
            hdr = stdin.read(8)
            if not hdr or len(hdr) < 8:
                break
            n = struct.unpack("<Q", hdr)[0]
            if n == 0:
                break
            raw = stdin.read(n * 58)
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(n, 2, 29)
            occ = np.unpackbits(arr[:, 0, :] | arr[:, 1, :], axis=1, count=225, bitorder="big").astype(bool)
            out = np.zeros((n, 228), dtype=np.float32)
            out[:, 0] = 0.6
            out[:, 1] = 0.25
            out[:, 2] = 0.15
            pol = (~occ).astype(np.float32)
            pol /= np.maximum(pol.sum(axis=1, keepdims=True), 1.0)
            out[:, 3:] = pol
            stdout.write(struct.pack("<Q", n))
            stdout.write(out.tobytes())
            stdout.flush()
        sys.stderr.write("EVALRAW_DONE: mock ok\\n")
        """
    )
    mock_bin = tdp / "mock_katago.py"
    mock_bin.write_text(mock_src, encoding="utf-8")
    mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)
    if sys.platform == "win32":
        shim = tdp / "mock_katago.cmd"
        shim.write_text(f'@"{sys.executable}" "{mock_bin}" %*\r\n', encoding="utf-8")
        return shim
    return mock_bin


def _write_input_shard(path: Path, n_random: int, seed: int) -> np.ndarray:
    mask_plane = np.packbits(np.ones((1, HW), dtype=np.uint8), axis=1, bitorder="big")[0]
    b, _ = make_synthetic_test_boards(n_random=n_random, seed=seed)
    full = np.empty((len(b), 3, PACKED_BYTES), dtype=np.uint8)
    full[:, 0, :] = mask_plane
    full[:, 1:3, :] = b
    np.savez_compressed(path, binaryInputNCHWPacked=full)
    return full


class EvalrawStreamingTests(unittest.TestCase):
    def test_patch_and_setup_script_register_streaming_evalraw(self):
        patch_path = ROOT / "patches" / "katagomo-evalraw-streaming.patch"
        self.assertTrue(patch_path.is_file(), "Missing patches/katagomo-evalraw-streaming.patch")
        patch_text = patch_path.read_text(encoding="utf-8")
        for needle in (
            "cpp/command/evalraw.cpp",
            "command/evalraw.cpp",
            "MainCmds::evalraw",
            "NeuralNet::getOutput",
            '"stdio"',
            '"manifest"',
            "no-shortcircuit",
            "BorrowedRowGuard",
            "pendingCpuRows",
            "std::isfinite",
        ):
            self.assertIn(needle, patch_text)

        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("katagomo-evalraw-streaming.patch", setup_text)
        self.assertIn("git apply --reverse --check", setup_text)

    def test_synthetic_boards_have_legal_turn_parity_and_no_terminal_five(self):
        boards, win_cell = make_synthetic_test_boards(n_random=64, seed=20261218)
        self.assertEqual(win_cell, 7 * BOARD_SIZE + 9)
        own = np.unpackbits(boards[:, 0, :], axis=1, count=HW, bitorder="big")
        opp = np.unpackbits(boards[:, 1, :], axis=1, count=HW, bitorder="big")
        # No overlapping stones on any board
        self.assertEqual(int((own & opp).sum()), 0)
        # Random boards (rows 1..N) obey valid alternating-turn stone counts (n_opp - n_own in {0, 1})
        # and contain no pre-existing 5-in-a-row.
        for i in range(1, len(boards)):
            diff = int(opp[i].sum()) - int(own[i].sum())
            self.assertIn(diff, (0, 1), f"row {i}: invalid side-to-move stone diff opp-own={diff}")
            self.assertFalse(_has_five_in_row(own[i].reshape(BOARD_SIZE, BOARD_SIZE)))
            self.assertFalse(_has_five_in_row(opp[i].reshape(BOARD_SIZE, BOARD_SIZE)))

    def test_validate_teacher_shard_catches_illegal_occupied_mass_and_bad_sums(self):
        boards, _ = make_synthetic_test_boards(n_random=8, seed=7)
        n = boards.shape[0]
        wld = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (n, 1))
        occ_packed = boards[:, 0, :] | boards[:, 1, :]
        occ = np.unpackbits(occ_packed, axis=1, count=HW, bitorder="big").astype(bool)
        pol = (~occ).astype(np.float32)
        pol /= pol.sum(axis=1, keepdims=True)
        pol_f16 = pol.astype(np.float16)

        # Valid shard passes
        validate_teacher_shard(boards, wld, pol_f16, label="valid")

        # Occupied-cell leakage must fail closed
        bad_pol = pol_f16.copy()
        occ_idx = int(np.where(occ[0])[0][0])
        bad_pol[0, occ_idx] = np.float16(0.05)
        with self.assertRaisesRegex(ValueError, "occupied"):
            validate_teacher_shard(boards, wld, bad_pol, label="occ_leak")

        # Bad WLD sum must fail closed
        bad_wld = wld.copy()
        bad_wld[0, 0] = 0.9
        with self.assertRaisesRegex(ValueError, "sum drift"):
            validate_teacher_shard(boards, bad_wld, pol_f16, label="bad_wld")

        # Non-finite must fail closed
        nan_wld = wld.copy()
        nan_wld[0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            validate_teacher_shard(boards, nan_wld, pol_f16, label="nan_wld")

    def test_d4_rotation_helpers_are_exact_and_distinct(self):
        # Asymmetric stone at (r=2, c=5) must produce 8 distinct coordinates matching independent D4 map
        r0, c0 = 2, 5
        cell0 = r0 * BOARD_SIZE + c0
        own = np.zeros((1, HW), dtype=np.uint8)
        opp = np.zeros((1, HW), dtype=np.uint8)
        own[0, cell0] = 1
        opp[0, 3 * BOARD_SIZE + 11] = 1
        packed = np.stack(
            [np.packbits(own, axis=1, bitorder="big"), np.packbits(opp, axis=1, bitorder="big")],
            axis=1,
        )
        pol = np.zeros((1, HW), dtype=np.float32)
        pol[0, cell0] = 1.0

        seen_coords: set[tuple[int, int]] = set()
        for sym in range(8):
            rb = rotate_packed_boards(packed, sym)
            rp = rotate_policy(pol, sym)
            exp_r, exp_c = _independent_d4_coord(r0, c0, sym)
            exp_idx = exp_r * BOARD_SIZE + exp_c
            seen_coords.add((exp_r, exp_c))

            rot_own = np.unpackbits(rb[0, 0], count=HW, bitorder="big")
            self.assertEqual(int(rot_own.argmax()), exp_idx)
            self.assertEqual(int(rp[0].argmax()), exp_idx)
            self.assertAlmostEqual(float(rp[0, exp_idx]), 1.0, places=6)

            # Verify exact inverse exists in D4 group (sym_inv = sym except 5<->6)
            inv_sym = 6 if sym == 5 else (5 if sym == 6 else sym)
            unrot_b = rotate_packed_boards(rb, inv_sym)
            unrot_p = rotate_policy(rp, inv_sym)
            self.assertTrue(np.array_equal(unrot_b, packed))
            self.assertTrue(np.array_equal(unrot_p, pol))

        self.assertEqual(len(seen_coords), 8, "Asymmetric coordinate must have 8 distinct D4 images")

        metrics = compute_accuracy_metrics(
            np.concatenate([np.ones((2, 3), dtype=np.float32) / 3.0, np.ones((2, HW), dtype=np.float32) / HW], axis=1),
            np.concatenate([np.ones((2, 3), dtype=np.float32) / 3.0, np.ones((2, HW), dtype=np.float32) / HW], axis=1),
        )
        self.assertEqual(metrics["top1_agreement"], 1.0)
        self.assertAlmostEqual(metrics["policy_kl"], 0.0, places=9)

    def test_discover_shards_rejects_overlap_collisions_and_handles_brackets(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            dir_a = tdp / "runA" / "train"
            dir_b = tdp / "runB" / "train"
            dir_br = tdp / "shards_[1]"
            out_dir = tdp / "out_cache"
            dir_a.mkdir(parents=True)
            dir_b.mkdir(parents=True)
            dir_br.mkdir(parents=True)

            _write_input_shard(dir_a / "clean_0000.npz", n_random=6, seed=1)
            _write_input_shard(dir_b / "clean_0000.npz", n_random=6, seed=2)
            _write_input_shard(dir_br / "clean_0000.npz", n_random=6, seed=3)

            # Same input and output directory must fail before writing anything
            with self.assertRaisesRegex(ValueError, "overlap"):
                discover_shards([dir_a], dir_a)

            # Parent/child overlap must fail in both directions
            with self.assertRaisesRegex(ValueError, "overlap"):
                discover_shards([dir_a], dir_a / "nested_out")
            with self.assertRaisesRegex(ValueError, "overlap"):
                discover_shards([dir_a], dir_a.parent)

            # Two input directories sharing basename `train` must fail instead of colliding
            with self.assertRaisesRegex(ValueError, "same basename"):
                discover_shards([dir_a, dir_b], out_dir)
            self.assertFalse(out_dir.exists(), "Must fail before creating output dirs")

            # Glob metacharacters like `[1]` in directory name must still discover shards
            tasks = discover_shards([dir_br], out_dir)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0][0], dir_br / "clean_0000.npz")
            self.assertEqual(tasks[0][1], out_dir / "clean_0000.npz")

    def test_streaming_labeler_stdio_protocol_and_provenance_resume_guards(self):
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            katago_exe = _make_mock_katago(tdp)
            model_a = tdp / "model_a.bin.gz"
            model_b = tdp / "model_b.bin.gz"
            model_a.write_bytes(b"fake-katagomo-b24-weights-v1")
            model_b.write_bytes(b"fake-katagomo-b24-weights-v2")

            in_dir = tdp / "shards_in"
            out_dir = tdp / "shards_out"
            in_dir.mkdir()
            for s in range(3):
                _write_input_shard(in_dir / f"s{s}.npz", n_random=10 + s, seed=100 + s)

            meta_a = build_teacher_meta(model_path=model_a, symmetries=8, use_vcf=1, shortcircuit=True)
            tasks = discover_shards([in_dir], out_dir, expected_meta=meta_a)
            self.assertEqual(len(tasks), 3)
            stats = run_streaming_label(
                katago_bin=katago_exe,
                model_path=model_a,
                tasks=tasks,
                symmetries=8,
                batch_size=170,
                streams=2,
                writer_workers=2,
                teacher_meta=meta_a,
            )
            self.assertEqual(stats["shards"], 3)
            self.assertEqual(stats["rows"], 11 + 12 + 13)
            self.assertEqual(stats["evals"], (11 + 12 + 13) * 8)

            # Matching provenance + boards must skip all 3 completed shards cleanly
            self.assertEqual(discover_shards([in_dir], out_dir, expected_meta=meta_a), [])

            # Verify embedded binaryInputNCHWPacked + valid teacher_wld/teacher_pol + provenance metadata
            with np.load(out_dir / "s0.npz", allow_pickle=False) as d:
                self.assertEqual(d["binaryInputNCHWPacked"].shape, (11, 3, PACKED_BYTES))
                self.assertEqual(d["teacher_wld"].dtype, np.float32)
                self.assertEqual(d["teacher_pol"].dtype, np.float16)
                self.assertIn("teacher_meta_json", d)
                validate_teacher_shard(d["binaryInputNCHWPacked"][:, 1:3, :], d["teacher_wld"], d["teacher_pol"])

            # Different model SHA must fail closed on resume without --overwrite
            meta_b = build_teacher_meta(model_path=model_b, symmetries=8, use_vcf=1, shortcircuit=True)
            with self.assertRaisesRegex(ValueError, "model_sha256"):
                discover_shards([in_dir], out_dir, expected_meta=meta_b)

            # Different symmetries must fail closed on resume without --overwrite
            meta_sym1 = build_teacher_meta(model_path=model_a, symmetries=1, use_vcf=1, shortcircuit=True)
            with self.assertRaisesRegex(ValueError, "symmetries"):
                discover_shards([in_dir], out_dir, expected_meta=meta_sym1)

            # Different VCF setting must fail closed on resume without --overwrite
            meta_vcf0 = build_teacher_meta(model_path=model_a, symmetries=8, use_vcf=0, shortcircuit=True)
            with self.assertRaisesRegex(ValueError, "vcf"):
                discover_shards([in_dir], out_dir, expected_meta=meta_vcf0)

            # Different KATAGO_FASTCUDA_MODE must fail closed on resume without --overwrite
            meta_mx8 = build_teacher_meta(
                model_path=model_a, symmetries=8, use_vcf=1, shortcircuit=True, fastcuda_mode="perf_int8_mx8"
            )
            with self.assertRaisesRegex(ValueError, "fastcuda_mode"):
                discover_shards([in_dir], out_dir, expected_meta=meta_mx8)

            # Mutated input shard content must fail closed on resume without --overwrite
            _write_input_shard(in_dir / "s0.npz", n_random=10, seed=999)
            with self.assertRaisesRegex(ValueError, "cached boards do not match"):
                discover_shards([in_dir], out_dir, expected_meta=meta_a)

            # Corrupt/NaN cached shard must fail closed on resume without --overwrite
            _write_input_shard(in_dir / "s0.npz", n_random=10, seed=100)  # restore original s0
            with np.load(out_dir / "s1.npz", allow_pickle=False) as d:
                bad_wld = d["teacher_wld"].copy()
                bad_wld[0, 0] = np.nan
                np.savez_compressed(
                    out_dir / "s1.npz",
                    binaryInputNCHWPacked=d["binaryInputNCHWPacked"],
                    teacher_wld=bad_wld,
                    teacher_pol=d["teacher_pol"],
                    teacher_meta_json=d["teacher_meta_json"],
                )
            with self.assertRaisesRegex(ValueError, "non-finite"):
                discover_shards([in_dir], out_dir, expected_meta=meta_a)

            # Explicit overwrite=True schedules all 3 shards cleanly
            self.assertEqual(len(discover_shards([in_dir], out_dir, overwrite=True, expected_meta=meta_a)), 3)

    def test_setup_katagomo_sm80_inline_edits_roundtrip_for_idempotent_rebuilds(self):
        # Extract the two inline Python blocks from katagomo/setup_katagomo.sh (pre-patch normalize & sm_80 apply)
        # and verify applying sm_80 edits then normalizing restores byte-exact post-SM120 source so
        # `git apply --reverse --check katagomo-sm120-fastcuda.patch` succeeds on repeat sm_80 builds.
        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        blocks: list[str] = []
        pos = 0
        while True:
            start = setup_text.find("python3 - <<'PY'\n", pos)
            if start == -1:
                break
            body_start = start + len("python3 - <<'PY'\n")
            end = setup_text.find("\nPY\n", body_start)
            self.assertNotEqual(end, -1)
            blocks.append(setup_text[body_start:end])
            pos = end + 4
        self.assertGreaterEqual(len(blocks), 2, "Expected normalize and sm_80 inline python blocks in setup_katagomo.sh")
        normalize_code, apply_sm80_code = blocks[0], blocks[1]

        sample_cu = (
            "__device__ __forceinline__ void mma_fp8_f16_16832(uint32_t d[2], const uint32_t a[4], const uint32_t b[2]) {\n"
            "  asm volatile(\n"
            '    "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\\n"\n'
            '    : "+r"(d[0]), "+r"(d[1])\n'
            '    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])\n'
            "  );\n"
            "}\n"
            "void chooseMicroB() {\n"
            "    } else if (isSm120 && smCount == 170 && boardLen == 15 && totalB > 85 && (totalB % 85) == 0) {\n"
            "      microB = 85;\n"
            "      nChunks = totalB / 85;\n"
            "    }\n"
            "}\n"
        )
        with tempfile.TemporaryDirectory() as td:
            cu_path = Path(td) / "cpp" / "neuralnet" / "fastcuda_kernels.cu"
            cu_path.parent.mkdir(parents=True)
            cu_path.write_text(sample_cu, encoding="utf-8", newline="\n")

            import os
            old_cwd = os.getcwd()
            try:
                os.chdir(td)
                # 1st sm_80 apply mutates both sites
                exec(compile(apply_sm80_code, "<sm80_apply>", "exec"), {})
                mutated = cu_path.read_text(encoding="utf-8")
                self.assertIn("__CUDA_ARCH__ >= 890", mutated)
                self.assertIn("smCount == 108", mutated)

                # Pre-patch normalize on 2nd run must restore byte-exact post-SM120 text
                exec(compile(normalize_code, "<sm80_normalize>", "exec"), {})
                restored = cu_path.read_text(encoding="utf-8")
                self.assertEqual(restored, sample_cu)

                # 2nd sm_80 apply succeeds cleanly and matches 1st sm_80 output identically
                exec(compile(apply_sm80_code, "<sm80_apply_2>", "exec"), {})
                self.assertEqual(cu_path.read_text(encoding="utf-8"), mutated)
            finally:
                os.chdir(old_cwd)

    def test_verify_evalraw_stdio_timeout_bounds_blocking_read(self):
        # Verify _run_evalraw_stdio kills a hung subprocess and raises TimeoutError promptly
        hang_src = textwrap.dedent(
            f"""\
            #!{sys.executable}
            import time
            time.sleep(30)
            """
        )
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            hang_bin = tdp / "hang_katago.py"
            hang_bin.write_text(hang_src, encoding="utf-8")
            hang_bin.chmod(hang_bin.stat().st_mode | stat.S_IEXEC)
            if sys.platform == "win32":
                shim = tdp / "hang_katago.cmd"
                shim.write_text(f'@"{sys.executable}" "{hang_bin}" %*\r\n', encoding="utf-8")
                exe = shim
            else:
                exe = hang_bin
            cfg = tdp / "c.cfg"
            cfg.write_text("", encoding="utf-8")
            b, _ = make_synthetic_test_boards(n_random=2, seed=1)
            with self.assertRaises(TimeoutError):
                _run_evalraw_stdio(
                    exe, tdp / "m.bin.gz", cfg, [b], [], {}, request_response=True, timeout_s=0.4
                )


if __name__ == "__main__":
    unittest.main()
