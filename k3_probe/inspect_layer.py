#!/usr/bin/env python3
"""Inspect the first real K3 routed expert without loading the full shard."""

from __future__ import annotations

import argparse
from pathlib import Path

from mxfp4 import decode_mxfp4
from safetensor_reader import SafeTensorShard


PREFIX = "language_model.model.layers.1.block_sparse_moe.experts.0"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "shard",
        nargs="?",
        type=Path,
        default=Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "model-00002-of-000096.safetensors",
    )
    args = parser.parse_args()
    shard = SafeTensorShard(args.shard)

    for projection in ("w1", "w2", "w3"):
        packed = shard.numpy(f"{PREFIX}.{projection}.weight_packed")
        scales = shard.numpy(f"{PREFIX}.{projection}.weight_scale")
        decoded = decode_mxfp4(packed, scales)
        print(
            projection,
            f"packed={packed.shape}",
            f"scales={scales.shape}",
            f"decoded={decoded.shape}",
            f"range=[{decoded.min():.5g}, {decoded.max():.5g}]",
        )


if __name__ == "__main__":
    main()
