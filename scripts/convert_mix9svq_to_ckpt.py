#!/usr/bin/env python3
"""Convert a Mix9sVQ `.bin`/`.bin.lz4` weight file into a bit-exact Mix9sVQDictionaryNet `.pt` checkpoint."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINER_ROOT = REPO_ROOT / "training" / "trainer"
for p in (str(REPO_ROOT), str(TRAINER_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from model.serialization.mixnet_vq_loader import convert_mix9svq_binary_to_ckpt  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", "-i", required=True, help="Source Mix9sVQ .bin or .bin.lz4 path")
    parser.add_argument("--output", "-o", required=True, help="Destination .pt checkpoint path")
    parser.add_argument(
        "--allow-non-freestyle",
        action="store_true",
        help="Relax the 15x15 freestyle rule/boardsize header assertion",
    )
    parser.add_argument(
        "--skip-roundtrip-check",
        action="store_true",
        help="Skip the mandatory step-0 byte-for-byte payload SHA-256 verification",
    )
    args = parser.parse_args(argv)

    meta = convert_mix9svq_binary_to_ckpt(
        args.input,
        args.output,
        require_freestyle_15=not args.allow_non_freestyle,
        verify_roundtrip=not args.skip_roundtrip_check,
    )
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
