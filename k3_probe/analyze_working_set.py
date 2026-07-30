#!/usr/bin/env python3
"""Reproducible K3 generation memory and SSD-capacity scenarios."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


GIB = 2**30
CHECKPOINT_BYTES = 1_560_860_324_864
DOWNLOADED_BYTES = 2_341_216_112 + 16_990_911_504
FREE_SSD_BYTES = 1_853_068_423_168
RECOMMENDED_WORKING_SET_BYTES = 115_448_725_504

KDA_LAYERS = 69
MLA_LAYERS = 24
KDA_HEADS = 96
KDA_DIM = 128
KDA_CONV_WIDTH = 12_288
KDA_CONV_HISTORY = 3
MLA_CACHE_VALUES = 512 + 64
HIDDEN = 7_168
ATTN_RES_ENTRIES = 8

QUANTIZED_NONEXPERT_GIB = 26.637
BF16_NONEXPERT_GIB = 106.547
AVERAGE_EXPERT_MIB = 16.734
MOE_LAYERS = 92
WORKSPACE_GIB = 4.0


def gib(value: int) -> float:
    return value / GIB


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    kda_per_layer = (
        KDA_HEADS * KDA_DIM * KDA_DIM * 4
        + 3 * KDA_CONV_HISTORY * KDA_CONV_WIDTH * 4
    )
    kda_total = kda_per_layer * KDA_LAYERS
    attn_res_generation = ATTN_RES_ENTRIES * HIDDEN * 2
    contexts = [4_096, 32_768, 131_072, 1_048_576]
    cache_slots = [16, 24, 32, 48, 64]
    scenarios = []
    for context in contexts:
        mla_cache = MLA_LAYERS * MLA_CACHE_VALUES * 2 * context
        for slots in cache_slots:
            expert_cache_gib = slots * MOE_LAYERS * AVERAGE_EXPERT_MIB / 1024
            total = (
                QUANTIZED_NONEXPERT_GIB
                + gib(kda_total)
                + gib(mla_cache)
                + gib(attn_res_generation)
                + expert_cache_gib
                + WORKSPACE_GIB
            )
            scenarios.append(
                {
                    "context_tokens": context,
                    "expert_slots_per_moe_layer": slots,
                    "expert_cache_gib": expert_cache_gib,
                    "uniform_random_hit_rate_upper_baseline": slots / 896,
                    "total_gib": total,
                    "headroom_vs_mlx_recommended_gib": gib(
                        RECOMMENDED_WORKING_SET_BYTES
                    )
                    - total,
                    "fits_mlx_recommended_working_set": total
                    <= gib(RECOMMENDED_WORKING_SET_BYTES),
                }
            )

    remaining_checkpoint = CHECKPOINT_BYTES - DOWNLOADED_BYTES
    capacity = {
        "checkpoint_bytes": CHECKPOINT_BYTES,
        "downloaded_probe_bytes_estimate": DOWNLOADED_BYTES,
        "remaining_checkpoint_bytes_estimate": remaining_checkpoint,
        "current_free_ssd_bytes": FREE_SSD_BYTES,
        "shortfall_bytes": max(0, remaining_checkpoint - FREE_SSD_BYTES),
        "free_after_download_bytes": FREE_SSD_BYTES - remaining_checkpoint,
    }
    fixed = {
        "quantized_nonexpert_gib": QUANTIZED_NONEXPERT_GIB,
        "bf16_nonexpert_gib": BF16_NONEXPERT_GIB,
        "kda_state_all_69_layers_gib": gib(kda_total),
        "kda_state_per_layer_mib": kda_per_layer / 2**20,
        "attention_residual_generation_temporary_kib": attn_res_generation / 2**10,
        "mla_cache_bytes_per_token_all_24_layers": MLA_LAYERS
        * MLA_CACHE_VALUES
        * 2,
        "workspace_allowance_gib": WORKSPACE_GIB,
        "mlx_recommended_working_set_gib": gib(RECOMMENDED_WORKING_SET_BYTES),
    }
    document = {
        "assumptions": {
            "nonexpert_quantization": "4-bit estimate from parsed checkpoint budget",
            "mla_cache": "BF16 compressed KV (512 latent + 64 RoPE values) per full-attention layer per token",
            "expert_cache": "same number of average-sized resident experts in each of 92 MoE layers",
            "uniform_random_hit_rate_upper_baseline": "capacity / 896; not a prediction of real K3 routing",
        },
        "ssd_capacity": capacity,
        "fixed_memory": fixed,
        "scenarios": scenarios,
    }
    print(
        f"ssd_shortfall_GB={capacity['shortfall_bytes'] / 1e9:.2f} "
        f"kda_all_layers_GiB={fixed['kda_state_all_69_layers_gib']:.3f} "
        f"mlx_recommended_GiB={fixed['mlx_recommended_working_set_gib']:.3f}"
    )
    print(
        "context  experts/layer  expert_cache  total_working  headroom  "
        "random_hit_baseline"
    )
    for row in scenarios:
        if row["context_tokens"] in (131_072, 1_048_576):
            print(
                f"{row['context_tokens']:7d} {row['expert_slots_per_moe_layer']:14d} "
                f"{row['expert_cache_gib']:12.2f} {row['total_gib']:14.2f} "
                f"{row['headroom_vs_mlx_recommended_gib']:9.2f} "
                f"{100 * row['uniform_random_hit_rate_upper_baseline']:18.2f}%"
            )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
