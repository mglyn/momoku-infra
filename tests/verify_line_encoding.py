"""Use the pinned trainer's line_encoding_cpp extension as an independent reference."""

import sys
from pathlib import Path

import line_encoding_cpp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from mapping_probe import encode, midgames


def check(boards):
    planes = np.stack([boards == 1, boards == 2], axis=1).astype(np.int8)
    ref = np.empty((len(boards), 4, 15, 15), dtype=np.int32)
    line_encoding_cpp.transform_boards_to_line_encoding(planes, ref, 11, raw_code=False)
    np.testing.assert_array_equal(encode(boards), ref)
    print(f"PASS: {ref.size} board line codes")


if __name__ == "__main__":
    check(np.random.default_rng(20261216).integers(3, size=(128, 15, 15), dtype=np.int8))
    check(midgames(Path(sys.argv[1])))
