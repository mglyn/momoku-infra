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
    HW,
    PACKED_BYTES,
    discover_shards,
    run_streaming_label,
    validate_teacher_shard,
)
from tests.verify_evalraw_accuracy import (  # noqa: E402
    compute_accuracy_metrics,
    make_synthetic_test_boards,
    rotate_packed_boards,
    rotate_policy,
)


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
        ):
            self.assertIn(needle, patch_text)

        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("katagomo-evalraw-streaming.patch", setup_text)

    def test_validate_teacher_shard_catches_illegal_occupied_mass_and_bad_sums(self):
        boards, win_cell = make_synthetic_test_boards(n_random=8, seed=7)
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

    def test_d4_rotation_helpers_are_group_consistent(self):
        boards, win_cell = make_synthetic_test_boards(n_random=4, seed=11)
        pol = np.zeros((len(boards), HW), dtype=np.float32)
        pol[0, win_cell] = 1.0
        for sym in range(8):
            rb = rotate_packed_boards(boards, sym)
            rp = rotate_policy(pol, sym)
            # Row 0 win_cell must remain empty after rotation and policy stays 1.0 at rotated cell
            occ = np.unpackbits(rb[0, 0] | rb[0, 1], count=HW, bitorder="big")
            rot_win = int(rp[0].argmax())
            self.assertEqual(occ[rot_win], 0)
            self.assertAlmostEqual(float(rp[0, rot_win]), 1.0, places=6)

        metrics = compute_accuracy_metrics(
            np.concatenate([np.ones((2, 3), dtype=np.float32) / 3.0, np.ones((2, HW), dtype=np.float32) / HW], axis=1),
            np.concatenate([np.ones((2, 3), dtype=np.float32) / 3.0, np.ones((2, HW), dtype=np.float32) / HW], axis=1),
        )
        self.assertEqual(metrics["top1_agreement"], 1.0)
        self.assertAlmostEqual(metrics["policy_kl"], 0.0, places=9)

    def test_streaming_labeler_stdio_protocol_and_resume(self):
        # Create a mock `katago` executable implementing the exact `evalraw -stdio` binary protocol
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

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            mock_bin = tdp / "mock_katago.py"
            mock_bin.write_text(mock_src, encoding="utf-8")
            mock_bin.chmod(mock_bin.stat().st_mode | stat.S_IEXEC)

            # On Windows, invoke python script via a thin .cmd shim if needed; on Linux direct shebang works
            if sys.platform == "win32":
                shim = tdp / "mock_katago.cmd"
                shim.write_text(f'@"{sys.executable}" "{mock_bin}" %*\r\n', encoding="utf-8")
                katago_exe = shim
            else:
                katago_exe = mock_bin

            in_dir = tdp / "shards_in"
            out_dir = tdp / "shards_out"
            in_dir.mkdir()
            mask_plane = np.packbits(np.ones((1, HW), dtype=np.uint8), axis=1, bitorder="big")[0]
            for s in range(3):
                b, _ = make_synthetic_test_boards(n_random=10 + s, seed=100 + s)
                full = np.empty((len(b), 3, PACKED_BYTES), dtype=np.uint8)
                full[:, 0, :] = mask_plane
                full[:, 1:3, :] = b
                np.savez_compressed(in_dir / f"s{s}.npz", binaryInputNCHWPacked=full)

            tasks = discover_shards([in_dir], out_dir)
            self.assertEqual(len(tasks), 3)
            stats = run_streaming_label(
                katago_bin=katago_exe,
                model_path=tdp / "dummy.bin.gz",
                tasks=tasks,
                symmetries=8,
                batch_size=170,
                streams=2,
                writer_workers=2,
            )
            self.assertEqual(stats["shards"], 3)
            self.assertEqual(stats["rows"], 11 + 12 + 13)
            self.assertEqual(stats["evals"], (11 + 12 + 13) * 8)

            # Resume discovery must skip all 3 completed shards
            self.assertEqual(discover_shards([in_dir], out_dir), [])
            # Verify embedded binaryInputNCHWPacked + valid teacher_wld/teacher_pol
            with np.load(out_dir / "s0.npz", allow_pickle=False) as d:
                self.assertEqual(d["binaryInputNCHWPacked"].shape, (11, 3, PACKED_BYTES))
                self.assertEqual(d["teacher_wld"].dtype, np.float32)
                self.assertEqual(d["teacher_pol"].dtype, np.float16)
                validate_teacher_shard(d["binaryInputNCHWPacked"][:, 1:3, :], d["teacher_wld"], d["teacher_pol"])


if __name__ == "__main__":
    unittest.main()
