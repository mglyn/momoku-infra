import unittest

import numpy as np

from eval.mapping_probe import N_SHAPES, decode_books, encode


class TestMappingProbe(unittest.TestCase):
    def test_signed_10bit(self):
        packed = sum((v & 1023) << (10*i) for i, v in enumerate([-512, 511, 1, -1]))
        np.testing.assert_array_equal(decode_books(packed.to_bytes(5, "little")), [[-512, 511, 1, -1]])

    def test_distance_and_boundaries(self):
        boards = np.zeros((2, 15, 15), dtype=np.int8)
        boards[0, 7, 6] = 1
        boards[1] = 2
        codes = encode(boards)
        self.assertEqual(codes[0, 0, 7, 7], 3**6)
        self.assertEqual(codes[0, 0, 7, 5], 3**4)
        self.assertTrue((codes >= 0).all() and (codes < N_SHAPES).all())
        self.assertEqual(codes[1, 0, 7, 0], N_SHAPES - 1)
