import struct
import tempfile
import unittest
from pathlib import Path

import lz4.frame
import numpy as np

from training.models.mix9.headcodec import ARCH, DW_BYTES, PREFIX, PAYLOAD, Export


class FixedCodecTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "in.bin.lz4"
        self.header = struct.pack("<5I", 0xACD8CC6A, ARCH, 1, 1 << 14, 4) + b"test"
        self.body = bytearray(PAYLOAD)
        struct.pack_into("<h", self.body, PREFIX+2*32, -123)
        struct.pack_into("<b", self.body, PREFIX+DW_BYTES, 17)
        struct.pack_into("<f", self.body, PAYLOAD-112, 2.0**-21)
        self.path.write_bytes(lz4.frame.compress(self.header+self.body))

    def test_identity(self):
        x = Export(self.path)
        self.assertEqual(x.params["feature_dwconv.conv.weight"][0, 0, 0, 1], -123/65536)
        self.assertEqual(x.params["policy_output.weight"].ravel()[0], 1.)
        self.assertEqual(x.params["policy_pwconv_weight_linear.0.fc.weight"][0, 0], 17/128)
        self.assertEqual(x.pack(x.params), self.body)
        with self.assertRaises(FileExistsError):
            x.save(x.params, self.path)

    def test_change(self):
        x = Export(self.path)
        val = {k: a.copy() for k, a in x.params.items()}
        val["value_linear.2.fc.bias"][0] = .25
        dst = self.root / "value.bin.lz4"
        x.save(val, dst)
        y = Export(dst)
        self.assertEqual(y.params["value_linear.2.fc.bias"][0], .25)
        self.assertEqual(y.body[:PREFIX+DW_BYTES], x.body[:PREFIX+DW_BYTES])
        for name in val:
            np.testing.assert_array_equal(y.params[name], val[name])
        val["feature_dwconv.conv.bias"][0] = .5
        with self.assertRaises(ValueError):
            x.pack(val)

    def test_reject(self):
        self.path.write_bytes(lz4.frame.compress(self.header+self.body[:-1]))
        with self.assertRaises(ValueError):
            Export(self.path)
