#!/usr/bin/env python3
"""Exact recurrent-attention state budget for K3 generation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


LAYERS = 93
KDA_LAYERS = 69
MLA_LAYERS = 24
KDA_RECURRENT_BYTES = 96 * 128 * 128 * 4
KDA_CONV_BYTES = 3 * 3 * 12288 * 4
MLA_BYTES_PER_TOKEN = 96 * (192 + 128) * 2


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--contexts", type=int, nargs="+", default=[1, 1024, 4096, 32768]
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    fixed = KDA_LAYERS * (KDA_RECURRENT_BYTES + KDA_CONV_BYTES)
    per_token = MLA_LAYERS * MLA_BYTES_PER_TOKEN
    rows = []
    for context in args.contexts:
        total = fixed + context * per_token
        row = {
            "context_tokens": context,
            "kda_fixed_bytes": fixed,
            "mla_cache_bytes": context * per_token,
            "total_bytes": total,
            "total_gib": total / 2**30,
        }
        rows.append(row)
        print(
            f"context={context:6d} KDA_fixed={fixed / 2**20:8.2f}MiB "
            f"MLA_cache={context * per_token / 2**30:7.3f}GiB "
            f"total={total / 2**30:7.3f}GiB"
        )
    result = {
        "layers": LAYERS,
        "kda_layers": KDA_LAYERS,
        "mla_layers": MLA_LAYERS,
        "kda_recurrent_bytes_per_layer": KDA_RECURRENT_BYTES,
        "kda_conv_bytes_per_layer": KDA_CONV_BYTES,
        "mla_kv_bytes_per_token_per_layer": MLA_BYTES_PER_TOKEN,
        "kda_fixed_bytes_all_layers": fixed,
        "mla_kv_bytes_per_token_all_layers": per_token,
        "contexts": rows,
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
