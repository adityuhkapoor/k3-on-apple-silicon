#!/usr/bin/env python3
"""Produce a reproducible byte budget from K3 safetensors headers."""

from __future__ import annotations

import argparse
import json
import re
import struct
from collections import defaultdict
from pathlib import Path


def category(name: str) -> str:
    if ".block_sparse_moe.experts." in name:
        return "routed_experts"
    if ".block_sparse_moe.shared_experts." in name:
        return "shared_experts"
    if ".block_sparse_moe." in name:
        return "moe_router_and_latent"
    if ".self_attn." in name:
        return "attention"
    if name.startswith("vision_tower.") or ".vision_tower." in name:
        return "vision"
    if "embed_tokens" in name or "lm_head" in name:
        return "embedding_and_lm_head"
    if "mm_projector" in name:
        return "vision_projector"
    if ".mlp." in name:
        return "dense_mlp"
    if "layernorm" in name or ".norm." in name:
        return "normalization"
    return "other"


def read_header(path: Path) -> dict:
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        return json.loads(stream.read(size))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "headers",
        nargs="?",
        type=Path,
        default=Path("/tmp/k3-headers"),
        help="Directory containing full shards or two-megabyte shard prefixes",
    )
    args = parser.parse_args()

    paths = sorted(args.headers.glob("*.safetensors*"))
    if not paths:
        raise SystemExit(f"No safetensors headers found under {args.headers}")

    categories: dict[str, int] = defaultdict(int)
    dtypes: dict[str, int] = defaultdict(int)
    layers: dict[int, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for path in paths:
        header = read_header(path)
        header.pop("__metadata__", None)
        for name, value in header.items():
            size = value["data_offsets"][1] - value["data_offsets"][0]
            kind = category(name)
            categories[kind] += size
            dtypes[value["dtype"]] += size
            match = re.search(r"language_model\.model\.layers\.(\d+)\.", name)
            if match:
                layers[int(match.group(1))][kind] += size

    total = sum(categories.values())
    routed = categories["routed_experts"]
    moe_layers = 92
    experts_per_layer = 896
    selected_per_layer = 16
    bytes_per_expert = routed / (moe_layers * experts_per_layer)
    selected_route = bytes_per_expert * selected_per_layer * moe_layers
    non_expert = total - routed
    non_expert_q4 = non_expert / 4

    print(f"checkpoint={total / 1e9:.3f} GB ({total / 2**40:.3f} TiB)")
    for name, size in sorted(categories.items(), key=lambda item: -item[1]):
        print(f"{name:24s} {size / 1e9:10.3f} GB {100 * size / total:7.3f}%")
    print()
    print(f"average_packed_expert={bytes_per_expert / 2**20:.3f} MiB")
    print(f"one_full_selected_route={selected_route / 2**30:.3f} GiB")
    print(f"non_expert_original={non_expert / 2**30:.3f} GiB")
    print(f"non_expert_if_4bit={non_expert_q4 / 2**30:.3f} GiB")
    print(
        "q4_non_expert_plus_one_route="
        f"{(non_expert_q4 + selected_route) / 2**30:.3f} GiB"
    )
    print()
    print("dtype_bytes:")
    for name, size in sorted(dtypes.items(), key=lambda item: -item[1]):
        print(f"  {name:5s} {size / 1e9:10.3f} GB")


if __name__ == "__main__":
    main()
