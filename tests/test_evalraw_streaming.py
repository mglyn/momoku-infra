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
        self.assertIn("matched_prefix", setup_text)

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

    def test_setup_katagomo_targets_sm120_only_and_gencode_is_idempotent(self):
        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("sm_120a", setup_text)
        self.assertNotIn("sm_80", setup_text)
        self.assertNotIn("smCount == 108", setup_text)
        self.assertIn("matched_prefix", setup_text)

        # Verify gencode regex replacement is idempotent on repeat sm_120a builds
        import re
        pat = r'-gencode=arch=compute_[0-9a-zA-Z_]+,code=sm_[0-9a-zA-Z_]+(?:;-gencode=arch=compute_[0-9a-zA-Z_]+,code=sm_[0-9a-zA-Z_]+)*'
        sample = 'set(CUDA_FLAGS "-gencode=arch=compute_89,code=sm_89;-gencode=arch=compute_120a,code=sm_120a")'
        once = re.sub(pat, "-gencode=arch=compute_120a,code=sm_120a", sample)
        twice = re.sub(pat, "-gencode=arch=compute_120a,code=sm_120a", once)
        self.assertEqual(once, 'set(CUDA_FLAGS "-gencode=arch=compute_120a,code=sm_120a")')
        self.assertEqual(twice, once)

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


    def test_direct_ab_jsonl_gz_streaming_label_dedup_resume_and_empty_dir_fail_closed(self):
        import gzip
        import json

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            katago_exe = _make_mock_katago(tdp)
            model_a = tdp / "b24.bin.gz"
            model_a.write_bytes(b"fake-katagomo-b24-ab")
            meta_a = build_teacher_meta(model_path=model_a, symmetries=8, use_vcf=1, shortcircuit=True)

            # 1. Empty input directory must fail closed (never silent exit 0)
            empty_dir = tdp / "empty_in"
            empty_dir.mkdir()
            with self.assertRaisesRegex(ValueError, "No .npz or .jsonl.gz"):
                discover_shards([empty_dir], tdp / "out_empty", expected_meta=meta_a)

            # 2. Stem collision (foo.npz and foo.jsonl.gz in same dir) must fail closed
            col_dir = tdp / "col_in"
            col_dir.mkdir()
            _write_input_shard(col_dir / "foo.npz", n_random=4, seed=1)
            with gzip.open(col_dir / "foo.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write("{}\n")
            with self.assertRaisesRegex(ValueError, "Output path collision"):
                discover_shards([col_dir], tdp / "out_col", expected_meta=meta_a)

            # 3. Direct AB .jsonl.gz streaming label: duplicate openings deduped within shard,
            #    out-of-bounds (15,0) & (-1,1) rejected cleanly, resume skips valid cache and catches mutation.
            ab_dir = tdp / "ab_raw"
            ab_dir.mkdir()
            g1 = {
                "v": 2, "op": 3, "w": "B", "end": "five",
                "mv": ["7,7", "7,8", "8,8", "6,6", "8,7", "6,8"],
                "sc": [20, -15, 40], "dp": [10, 10, 10], "pt": [0, 0, 0], "bd": ["", "", ""],
            }
            # Shares opening ply=3 ("7,7","7,8","8,8") with g1, diverges at ply=4
            g2 = {
                "v": 2, "op": 3, "w": "W", "end": "draw_score",
                "mv": ["7,7", "7,8", "8,8", "9,9", "5,5"],
                "sc": [10, -5], "dp": [10, 10], "pt": [0, 0], "bd": ["", ""],
            }
            # Out-of-bounds wraparound coordinates (15,0) and (-1,1) must be skipped
            g_oob = {
                "v": 2, "op": 3, "w": "B", "end": "five",
                "mv": ["7,7", "15,0", "8,8", "-1,1"],
                "sc": [10], "dp": [10], "pt": [0], "bd": [""],
            }
            shard_gz = ab_dir / "w00_s0000.jsonl.gz"
            with gzip.open(shard_gz, "wt", encoding="utf-8") as fh:
                for rec in (g1, g2, g_oob):
                    fh.write(json.dumps(rec) + "\n")

            out_dir = tdp / "teacher_ab"
            tasks = discover_shards([ab_dir], out_dir, expected_meta=meta_a)
            self.assertEqual(len(tasks), 1)
            self.assertEqual(tasks[0][0], shard_gz)
            self.assertEqual(tasks[0][1], out_dir / "w00_s0000.npz")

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
            # g1 has 3 plies (3,4,5), g2 has 2 plies (3,4) where ply=3 duplicates g1 -> 4 unique boards
            self.assertEqual(stats["shards"], 1)
            self.assertEqual(stats["rows"], 4)
            self.assertEqual(stats["evals"], 32)
            with np.load(out_dir / "w00_s0000.npz", allow_pickle=False) as d:
                self.assertEqual(d["binaryInputNCHWPacked"].shape, (4, 3, PACKED_BYTES))
                validate_teacher_shard(d["binaryInputNCHWPacked"][:, 1:3, :], d["teacher_wld"], d["teacher_pol"])

            # Resume skips verified cache cleanly
            self.assertEqual(discover_shards([ab_dir], out_dir, expected_meta=meta_a), [])

            # Mutating source .jsonl.gz fails closed on resume
            g2_mut = dict(g2, mv=["7,7", "7,8", "8,8", "10,10", "5,5"])
            with gzip.open(shard_gz, "wt", encoding="utf-8") as fh:
                for rec in (g1, g2_mut):
                    fh.write(json.dumps(rec) + "\n")
            with self.assertRaisesRegex(ValueError, "cached boards do not match"):
                discover_shards([ab_dir], out_dir, expected_meta=meta_a)

            # 4. A .jsonl.gz shard yielding 0 valid positions fails closed instead of silent skip
            bad_ab_dir = tdp / "bad_ab"
            bad_ab_dir.mkdir()
            with gzip.open(bad_ab_dir / "empty_valid.jsonl.gz", "wt", encoding="utf-8") as fh:
                fh.write(json.dumps(g_oob) + "\n")
            bad_tasks = discover_shards([bad_ab_dir], tdp / "out_bad_ab", expected_meta=meta_a)
            with self.assertRaisesRegex(ValueError, "0 valid board positions"):
                run_streaming_label(
                    katago_bin=katago_exe,
                    model_path=model_a,
                    tasks=bad_tasks,
                    symmetries=8,
                    teacher_meta=meta_a,
                )

    def test_write_shard_atomic_uses_non_npz_temp_and_cleans_up_on_error(self):
        import os
        from unittest import mock
        from datagen.label_teacher_stream import _write_shard_atomic

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            boards, _ = make_synthetic_test_boards(n_random=6, seed=99)
            n = len(boards)
            full = np.empty((n, 3, PACKED_BYTES), dtype=np.uint8)
            full[:, 0, :] = np.packbits(np.ones((1, HW), dtype=np.uint8), axis=1, bitorder="big")[0]
            full[:, 1:3, :] = boards
            wld = np.tile(np.array([[0.5, 0.3, 0.2]], dtype=np.float32), (n, 1))
            occ = np.unpackbits(boards[:, 0, :] | boards[:, 1, :], axis=1, count=HW, bitorder="big").astype(bool)
            pol = (~occ).astype(np.float32)
            pol /= pol.sum(axis=1, keepdims=True)
            pol_f16 = pol.astype(np.float16)

            dst = tdp / "shard_0000.npz"
            seen_temp_names: list[str] = []
            real_replace = os.replace

            def _spy_replace(src, target):
                seen_temp_names.append(Path(src).name)
                return real_replace(src, target)

            with mock.patch("datagen.label_teacher_stream.os.replace", side_effect=_spy_replace):
                n_written = _write_shard_atomic(dst, full, wld, pol_f16, teacher_meta={"model_sha256": "abc"})
            self.assertEqual(n_written, n)
            self.assertEqual(seen_temp_names, ["shard_0000.npz.tmp"])
            self.assertFalse(seen_temp_names[0].endswith(".npz"))
            self.assertEqual(sorted(p.name for p in tdp.iterdir()), ["shard_0000.npz"])

            # On failure mid-write, temp file must be cleaned up with zero leftover .tmp or .tmp.npz files
            dst_fail = tdp / "shard_fail.npz"
            with mock.patch("datagen.label_teacher_stream.os.replace", side_effect=OSError("simulated crash")):
                with self.assertRaises(OSError):
                    _write_shard_atomic(dst_fail, full, wld, pol_f16, teacher_meta={"model_sha256": "abc"})
            self.assertEqual(sorted(p.name for p in tdp.iterdir()), ["shard_0000.npz"])

    def test_katago_binary_sha256_provenance_written_and_enforced_on_resume(self):
        """PR #27: katago_sha256 is recorded in teacher_meta_json and fails closed on binary mismatch."""
        import json
        from datagen.label_teacher_stream import compute_file_sha256

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            in_dir = tdp / "in_npz"
            out_dir = tdp / "out_cache"
            in_dir.mkdir()
            _write_input_shard(in_dir / "s0.npz", n_random=6, seed=101)

            model_a = tdp / "b24.bin.gz"
            model_a.write_bytes(b"fake-model-bytes-v1")
            katago_a = _make_mock_katago(tdp)
            exp_ksha = compute_file_sha256(katago_a)

            meta_a = build_teacher_meta(
                model_path=model_a, symmetries=8, use_vcf=1, katago_bin=katago_a
            )
            self.assertEqual(meta_a["katago_sha256"], exp_ksha)

            tasks = discover_shards([in_dir], out_dir, expected_meta=meta_a)
            self.assertEqual(len(tasks), 1)
            run_streaming_label(
                katago_bin=katago_a,
                model_path=model_a,
                tasks=tasks,
                symmetries=8,
                use_vcf=1,
            )
            with np.load(out_dir / "s0.npz", allow_pickle=False) as z:
                saved_meta = json.loads(str(z["teacher_meta_json"].item()))
            self.assertEqual(saved_meta["katago_sha256"], exp_ksha)

            # Same katago binary -> verified resume skips shard cleanly
            self.assertEqual(discover_shards([in_dir], out_dir, expected_meta=meta_a), [])

            # Different katago binary -> fail closed on katago_sha256 mismatch
            katago_b = tdp / "other_katago.bin"
            katago_b.write_bytes(b"different-katago-binary-v2")
            meta_b = build_teacher_meta(
                model_path=model_a, symmetries=8, use_vcf=1, katago_bin=katago_b
            )
            with self.assertRaisesRegex(ValueError, "katago_sha256"):
                discover_shards([in_dir], out_dir, expected_meta=meta_b)

            # PR27-05: caller-supplied teacher_meta without katago_sha256 auto-populates from resolved binary,
            # and conflicting katago_sha256 fails closed before Popen.
            out_dir2 = tdp / "out_cache_caller_meta"
            meta_no_ksha = build_teacher_meta(model_path=model_a, symmetries=8, use_vcf=1)
            self.assertNotIn("katago_sha256", meta_no_ksha)
            tasks2 = discover_shards([in_dir], out_dir2, expected_meta=meta_no_ksha)
            run_streaming_label(
                katago_bin=katago_a,
                model_path=model_a,
                tasks=tasks2,
                symmetries=8,
                use_vcf=1,
                teacher_meta=meta_no_ksha,
            )
            with np.load(out_dir2 / "s0.npz", allow_pickle=False) as z:
                saved_meta2 = json.loads(str(z["teacher_meta_json"].item()))
            self.assertEqual(saved_meta2["katago_sha256"], exp_ksha)

            out_dir3 = tdp / "out_cache_conflict"
            tasks3 = discover_shards([in_dir], out_dir3)
            with self.assertRaisesRegex(ValueError, "katago_sha256"):
                run_streaming_label(
                    katago_bin=katago_a,
                    model_path=model_a,
                    tasks=tasks3,
                    symmetries=8,
                    use_vcf=1,
                    teacher_meta={**meta_no_ksha, "katago_sha256": "0" * 64},
                )


if __name__ == "__main__":
    unittest.main()
