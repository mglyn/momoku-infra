"""CPU unit tests for KataGomo U8 bitpacked spatial H2D + GPU-side D4 symmetry."""

from __future__ import annotations

from pathlib import Path
import struct
import subprocess
import sys
import tempfile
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
        self.assertIn("matched_prefix", setup_text)
        self.assertIn("prefix_snaps", setup_text)

    def test_an_free_vcf_query_has_active_forced_defense_at_h10(self):
        qs = {q["id"]: q for q in _build_analysis_queries()}
        q = qs["an_free_vcf"]
        stones = {(c, coord) for c, coord in q["initialStones"] + q["moves"]}
        for coord in ("D10", "E10", "F10", "G10"):
            self.assertIn(("B", coord), stones)
        self.assertIn(("W", "C10"), stones)
        self.assertNotIn(("B", "H10"), stones)
        self.assertNotIn(("W", "H10"), stones)
        self.assertEqual(q["moves"][-1][0], "B", "Black must play the 4th stone so White faces the forced defense")

    def test_verify_u8_spatial_parity_direct_cli_import_without_pythonpath(self):
        env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
        res = subprocess.run(
            [sys.executable, str(ROOT / "tests" / "verify_u8_spatial_parity.py"), "--help"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 0, f"Direct script invocation failed:\n{res.stderr}")

    def test_setup_patch_stack_helper_is_idempotent_across_newfile_plus_modify_and_gencode(self):
        """Regression test for P1-01: runs the exact Python patch-stack block from setup_katagomo.sh twice
        (plus incremental upgrade & conflict fail-closed) on a real git repo where Patch 2 modifies a new file
        created by Patch 1 and CMakeLists.txt has gencode rewritten between runs."""
        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        py_block = setup_text.split("<<'PY'\n", 1)[1].split("\nPY\n", 1)[0]

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            repo = tdp / "repo"
            (repo / "cpp").mkdir(parents=True)
            subprocess.run(["git", "-C", str(repo), "init", "-q"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.email", "ci@example.com"], check=True)
            subprocess.run(["git", "-C", str(repo), "config", "user.name", "CI"], check=True)
            (repo / "cpp" / "CMakeLists.txt").write_bytes(
                b"set(FLAGS -gencode=arch=compute_89,code=sm_89;-gencode=arch=compute_120a,code=sm_120a)\n"
                b"set(SRCS main.cpp)\n"
            )
            subprocess.run(["git", "-C", str(repo), "add", "cpp/CMakeLists.txt"], check=True)
            subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "base"], check=True)
            commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()

            p1 = tdp / "p1_newfile.patch"
            p1.write_bytes(
                b"diff --git a/cpp/CMakeLists.txt b/cpp/CMakeLists.txt\n"
                b"--- a/cpp/CMakeLists.txt\n"
                b"+++ b/cpp/CMakeLists.txt\n"
                b"@@ -1,2 +1,3 @@\n"
                b" set(FLAGS -gencode=arch=compute_89,code=sm_89;-gencode=arch=compute_120a,code=sm_120a)\n"
                b" set(SRCS main.cpp)\n"
                b"+# evalraw\n"
                b"diff --git a/cpp/newf.cpp b/cpp/newf.cpp\n"
                b"new file mode 100644\n"
                b"--- /dev/null\n"
                b"+++ b/cpp/newf.cpp\n"
                b"@@ -0,0 +1,2 @@\n"
                b"+hello\n"
                b"+world\n"
            )
            p2 = tdp / "p2_modify.patch"
            p2.write_bytes(
                b"diff --git a/cpp/newf.cpp b/cpp/newf.cpp\n"
                b"--- a/cpp/newf.cpp\n"
                b"+++ b/cpp/newf.cpp\n"
                b"@@ -1,2 +1,3 @@\n"
                b" hello\n"
                b"+u8_opt\n"
                b" world\n"
            )
            helper = tdp / "apply_stack.py"
            helper.write_text(py_block, encoding="utf-8")

            # 1. Incremental upgrade test: start with only p1 applied, then run helper with [p1, p2]
            subprocess.run(["git", "-C", str(repo), "apply", str(p1)], check=True)
            r_upg = subprocess.run(
                [sys.executable, str(helper), commit, "sm_120a", "compute_120a", str(p1), str(p2)],
                cwd=repo, capture_output=True, text=True,
            )
            self.assertEqual(r_upg.returncode, 0, f"Incremental upgrade failed: {r_upg.stderr}")
            self.assertIn("Applied p2_modify.patch", r_upg.stdout)

            # Simulate setup_katagomo.sh rewriting gencode in CMakeLists.txt after first run
            cm = (repo / "cpp" / "CMakeLists.txt").read_text(encoding="utf-8")
            (repo / "cpp" / "CMakeLists.txt").write_text(
                cm.replace("-gencode=arch=compute_89,code=sm_89;-gencode=arch=compute_120a,code=sm_120a",
                           "-gencode=arch=compute_120a,code=sm_120a"),
                encoding="utf-8",
            )

            # 2. Repeat run on already-patched tree with rewritten gencode must succeed idempotently
            r_rep = subprocess.run(
                [sys.executable, str(helper), commit, "sm_120a", "compute_120a", str(p1), str(p2)],
                cwd=repo, capture_output=True, text=True,
            )
            self.assertEqual(r_rep.returncode, 0, f"Repeat idempotent run failed: {r_rep.stderr}")
            self.assertIn("already applied", r_rep.stdout)

            # 3. Corrupted local edit must fail closed
            (repo / "cpp" / "newf.cpp").write_text("dirty\n", encoding="utf-8")
            r_bad = subprocess.run(
                [sys.executable, str(helper), commit, "sm_120a", "compute_120a", str(p1), str(p2)],
                cwd=repo, capture_output=True, text=True,
            )
            self.assertNotEqual(r_bad.returncode, 0, "Corrupted tree must fail closed")


if __name__ == "__main__":
    unittest.main()
