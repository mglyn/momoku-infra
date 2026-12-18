"""CPU unit tests for KataGomo MCTS NNEvaluator acceleration patch & parity guard."""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.verify_evalraw_accuracy import _has_five_in_row, make_synthetic_test_boards  # noqa: E402
from tests.verify_mcts_nneval_parity import (  # noqa: E402
    BOARD_SIZE,
    COLS,
    build_default_queries,
    packed_board_to_initial_stones,
    rc_to_gtp,
)


def _gtp_to_rc(gtp: str) -> tuple[int, int]:
    col = COLS.index(gtp[0])
    row = BOARD_SIZE - int(gtp[1:])
    return row, col


class MctsNNEvalOptTests(unittest.TestCase):
    def test_patch_and_setup_script_register_mcts_nneval_opt(self):
        patch_path = ROOT / "patches" / "katagomo-mcts-nneval-opt.patch"
        self.assertTrue(patch_path.is_file(), "Missing patches/katagomo-mcts-nneval-opt.patch")
        patch_text = patch_path.read_text(encoding="utf-8")
        for needle in (
            "cpp/neuralnet/nneval.cpp",
            "KATAGO_NNEVAL_NO_SHORTCIRCUIT",
            "KATAGO_NNEVAL_NO_COALESCE",
            "KATAGO_NNEVAL_NO_FASTSERVE",
            "numOngoingEvals > 0",
            "numOngoingEvals == 0",
            "std::make_shared<NNOutput>()",
            "notify_one()",
            "extraPass",
        ):
            self.assertIn(needle, patch_text)

        setup_text = (ROOT / "katagomo" / "setup_katagomo.sh").read_text(encoding="utf-8")
        self.assertIn("katagomo-mcts-nneval-opt.patch", setup_text)

    def test_default_parity_queries_are_valid_non_terminal_freestyle_boards(self):
        queries = build_default_queries()
        self.assertGreaterEqual(len(queries), 5)
        ids = [q["id"] for q in queries]
        self.assertEqual(len(ids), len(set(ids)), "Duplicate query IDs")

        for q in queries:
            b_grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
            w_grid = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
            seen: set[tuple[int, int]] = set()
            for color, coord in q["initialStones"]:
                r, c = _gtp_to_rc(coord)
                self.assertNotIn((r, c), seen, f"{q['id']}: duplicate stone at {coord}")
                seen.add((r, c))
                if color == "B":
                    b_grid[r, c] = 1
                else:
                    w_grid[r, c] = 1
            self.assertFalse(_has_five_in_row(b_grid), f"{q['id']}: pre-existing Black 5-in-a-row")
            self.assertFalse(_has_five_in_row(w_grid), f"{q['id']}: pre-existing White 5-in-a-row")

    def test_packed_board_to_gtp_roundtrip(self):
        self.assertEqual(rc_to_gtp(7, 7), "H8")
        self.assertEqual(rc_to_gtp(0, 0), "A15")
        self.assertEqual(rc_to_gtp(14, 14), "P1")

        boards, _ = make_synthetic_test_boards(n_random=8, seed=123)
        for i in range(len(boards)):
            stones, stm = packed_board_to_initial_stones(boards[i])
            self.assertIn(stm, ("B", "W"))
            own_cnt = int(np.unpackbits(boards[i, 0], count=BOARD_SIZE * BOARD_SIZE, bitorder="big").sum())
            opp_cnt = int(np.unpackbits(boards[i, 1], count=BOARD_SIZE * BOARD_SIZE, bitorder="big").sum())
            self.assertEqual(len(stones), own_cnt + opp_cnt)


if __name__ == "__main__":
    unittest.main()
