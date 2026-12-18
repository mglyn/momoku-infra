"""CPU unit tests for KataGomo U8 bitpacked spatial H2D + GPU-side D4 symmetry."""

from __future__ import annotations

from pathlib import Path
import struct
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.verify_u8_spatial_parity import BOARD_SIZE, _build_analysis_queries  # noqa: E402


def _cpu_copy_spatial_nhwc22_ref(src: np.ndarray, sym: int) -> np.ndarray:
    """Exact Python port of fastcudabackend.cpp::copySpatialNHWC22Avx2."""
    n = src.shape[0]
    dst = np.zeros_like(src)
    tr = (sym & 0x4) != 0
    fx = (sym & 0x2) != 0
    fy = (sym & 0x1) != 0
    if tr:
        fx, fy = fy, fx
    if not tr:
        for dh in range(n):
            sh = (n - 1 - dh) if fy else dh
            for dw in range(n):
                sw = (n - 1 - dw) if fx else dw
                dst[dh, dw] = src[sh, sw]
    else:
        for dh in range(n):
            sw = (n - 1 - dh) if fy else dh
            for dw in range(n):
                sh = (n - 1 - dw) if fx else dw
                dst[dh, dw] = src[sh, sw]
    return dst


def _gpu_stem_u8_sym_gather_ref(src: np.ndarray, sym: int) -> np.ndarray:
    """Exact Python port of fastcuda_kernels.cu::stemPackSmemU8SymKernel."""
    n = src.shape[0]
    dst = np.zeros_like(src)
    for dh in range(n):
        for dw in range(n):
            sh = dw if (sym & 4) else dh
            sw = dh if (sym & 4) else dw
            if sym & 1:
                sh = (n - 1) - sh
            if sym & 2:
                sw = (n - 1) - sw
            dst[dh, dw] = src[sh, sw]
    return dst


class U8SpatialH2DTests(unittest.TestCase):
    def test_gpu_d4_symmetry_gather_matches_cpu_avx2_exactly_for_all_8_symmetries(self):
        board = np.arange(BOARD_SIZE * BOARD_SIZE, dtype=np.int32).reshape(BOARD_SIZE, BOARD_SIZE)
        for sym in range(8):
            cpu = _cpu_copy_spatial_nhwc22_ref(board, sym)
            gpu = _gpu_stem_u8_sym_gather_ref(board, sym)
            np.testing.assert_array_equal(gpu, cpu, err_msg=f"D4 symmetry {sym} diverged")

    def test_fp16_bit_constants_and_board_input_u8_layout(self):
        one_bits = struct.unpack("<H", np.float16(1.0).tobytes())[0]
        zero_bits = struct.unpack("<H", np.float16(0.0).tobytes())[0]
        self.assertEqual(one_bits, 0x3C00)
        self.assertEqual(zero_bits, 0x0000)

        # BoardInputU8: 225B spatial + 1B symmetry + 2B pad + 39*4B global = 384B (16B & 128B aligned)
        global_offset = 225 + 1 + 2
        total_size = global_offset + 39 * 4
        self.assertEqual(global_offset % 4, 0)
        self.assertEqual(total_size, 384)
        self.assertEqual(total_size % 16, 0)
        self.assertEqual(total_size % 128, 0)

    def test_analysis_queries_cover_all_rules_and_valid_gtp(self):
        cols = set("ABCDEFGHJKLMNOP")
        qs = _build_analysis_queries()
        rules = {q["rules"]["basicRule"] for q in qs}
        self.assertEqual(rules, {"FREESTYLE", "RENJU", "STANDARD"})
        for q in qs:
            self.assertGreater(len(q["moves"]), 0, f"{q['id']} should test non-empty move history (bit 6)")
            for _, coord in q["initialStones"] + q["moves"]:
                self.assertIn(coord[0], cols, f"Invalid GTP column in {q['id']}: {coord}")
                row = int(coord[1:])
                self.assertTrue(1 <= row <= BOARD_SIZE, f"Invalid GTP row in {q['id']}: {coord}")

    def test_patch_and_setup_script_register_u8_spatial_h2d(self):
        patch_path = ROOT / "patches" / "katagomo-u8-spatial-h2d.patch"
        self.assertTrue(patch_path.is_file(), "Missing patches/katagomo-u8-spatial-h2d.patch")
        patch_text = patch_path.read_text(encoding="utf-8")
        for needle in (
            "fillRowV101U8",
            "BoardInputU8",
            "stemPackSmemU8SymKernel",
            "uploadInputsU8Async",
            "uploadChunkU8Async",
            "launchGraphU8Async",
            "launchChunkGraphU8Async",
            "KATAGO_FASTCUDA_NO_U8_SPATIAL",
        ):
            self.assertIn(needle, patch_text)

        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("katagomo-u8-spatial-h2d.patch", setup_text)


if __name__ == "__main__":
    unittest.main()
