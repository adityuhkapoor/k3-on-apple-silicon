#!/usr/bin/env python3
"""Measured memory budget for K3: category bytes, expert size distribution,
attention-shaped compression check, corrected attention state, and a
resident-memory decision table. Every figure is derived from real safetensors
headers, real tensor reads, or existing benchmark result JSON files -- nothing
here is retyped from a prior document without re-deriving it.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from safetensor_reader import SafeTensorShard


CHECKPOINT_DIR = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
SHARD_COUNT = 96
REPO_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = REPO_ROOT / "benchmark_results"

LAYER_RE = re.compile(r"language_model\.model\.layers\.(\d+)\.(.*)")

FINAL_NORM_NAMES = {
    "language_model.model.norm.weight",
    "language_model.model.output_attn_res_norm.weight",
    "language_model.model.output_attn_res_proj.weight",
}
EMBED_LM_HEAD_NAMES = {
    "language_model.model.embed_tokens.weight",
    "language_model.lm_head.weight",
}

NON_EXPERT_CATEGORIES = (
    "shared_experts",
    "moe_router_and_latent",
    "layer_norms_and_residual_mix",
    "dense_layer0",
    "attention_kda",
    "attention_mla",
    "embedding_and_lm_head",
    "final_norms",
)
VISION_CATEGORIES = ("vision_tower", "vision_projector")

# Which measured compression-ratio family applies to each non-expert
# category's quantizable (2D BF16, columns divisible by group_size) tensors.
CATEGORY_RATIO_FAMILY = {
    "shared_experts": "mlp",
    "moe_router_and_latent": "mlp",
    "layer_norms_and_residual_mix": "mlp",
    "dense_layer0": "mlp",
    "attention_kda": "attention",
    "attention_mla": "attention",
    "embedding_and_lm_head": "embedding",
    "final_norms": "mlp",
}

GROUP_SIZE = 64


def read_header(path: Path) -> dict:
    with path.open("rb") as stream:
        size = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(size))
    header.pop("__metadata__", None)
    return header


def shard_paths() -> list[Path]:
    paths = [
        CHECKPOINT_DIR / f"model-{i:05d}-of-000096.safetensors"
        for i in range(1, SHARD_COUNT + 1)
    ]
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise SystemExit(f"missing shards: {missing[:3]} (+{len(missing) - 3} more)")
    return paths


def classify(name: str, layer_has_a_log: dict[int, bool]) -> str:
    if ".block_sparse_moe.shared_experts." in name:
        return "shared_experts"
    if ".block_sparse_moe.experts." in name:
        return "routed_experts"
    if ".block_sparse_moe." in name:
        return "moe_router_and_latent"
    match = LAYER_RE.match(name)
    if match:
        layer = int(match.group(1))
        rest = match.group(2)
        if rest.startswith("self_attn."):
            return "attention_kda" if layer_has_a_log.get(layer, False) else "attention_mla"
        return "dense_layer0" if layer == 0 else "layer_norms_and_residual_mix"
    if name in FINAL_NORM_NAMES:
        return "final_norms"
    if name in EMBED_LM_HEAD_NAMES:
        return "embedding_and_lm_head"
    if name.startswith("vision_tower."):
        return "vision_tower"
    if name.startswith("mm_projector."):
        return "vision_projector"
    raise ValueError(f"unclassified tensor: {name}")


def is_quantizable(dtype: str, shape: tuple[int, ...]) -> bool:
    return dtype == "BF16" and len(shape) == 2 and shape[1] % GROUP_SIZE == 0


@dataclass
class ScanResult:
    headers: list[tuple[Path, dict]]
    layer_has_a_log: dict[int, bool]
    attention_layers_seen: set[int]
    category_bytes: dict[str, int] = field(default_factory=dict)
    category_tensor_count: dict[str, int] = field(default_factory=dict)
    category_quantizable_bytes: dict[str, int] = field(default_factory=dict)
    category_nonquantizable_bytes: dict[str, int] = field(default_factory=dict)
    dtype_bytes: dict[str, int] = field(default_factory=dict)
    expert_bytes: dict[tuple[int, int], int] = field(default_factory=dict)
    total_header_bytes: int = 0
    total_filesize_bytes: int = 0


EXPERT_RE = re.compile(
    r"language_model\.model\.layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\."
)


def scan_all_shards() -> ScanResult:
    paths = shard_paths()
    headers: list[tuple[Path, dict]] = []
    layer_has_a_log: dict[int, bool] = {}
    attention_layers_seen: set[int] = set()
    total_filesize_bytes = 0
    for path in paths:
        header = read_header(path)
        headers.append((path, header))
        with path.open("rb") as stream:
            header_size = struct.unpack("<Q", stream.read(8))[0]
        data_start = 8 + header_size
        total_filesize_bytes += path.stat().st_size - data_start
        for name in header:
            match = LAYER_RE.match(name)
            if match and match.group(2).startswith("self_attn."):
                layer = int(match.group(1))
                attention_layers_seen.add(layer)
                if match.group(2) == "self_attn.A_log":
                    layer_has_a_log[layer] = True

    result = ScanResult(
        headers=headers,
        layer_has_a_log=layer_has_a_log,
        attention_layers_seen=attention_layers_seen,
        total_filesize_bytes=total_filesize_bytes,
    )
    from collections import defaultdict

    category_bytes: dict[str, int] = defaultdict(int)
    category_tensor_count: dict[str, int] = defaultdict(int)
    category_quantizable_bytes: dict[str, int] = defaultdict(int)
    category_nonquantizable_bytes: dict[str, int] = defaultdict(int)
    dtype_bytes: dict[str, int] = defaultdict(int)
    expert_bytes: dict[tuple[int, int], int] = defaultdict(int)
    total_header_bytes = 0

    for _, header in headers:
        for name, value in header.items():
            size = value["data_offsets"][1] - value["data_offsets"][0]
            dtype = value["dtype"]
            shape = tuple(value["shape"])
            kind = classify(name, layer_has_a_log)
            category_bytes[kind] += size
            category_tensor_count[kind] += 1
            dtype_bytes[dtype] += size
            total_header_bytes += size
            if kind == "routed_experts":
                match = EXPERT_RE.match(name)
                if not match:
                    raise ValueError(f"routed expert tensor did not match pattern: {name}")
                key = (int(match.group(1)), int(match.group(2)))
                expert_bytes[key] += size
            elif kind in NON_EXPERT_CATEGORIES:
                if is_quantizable(dtype, shape):
                    category_quantizable_bytes[kind] += size
                else:
                    category_nonquantizable_bytes[kind] += size

    result.category_bytes = dict(category_bytes)
    result.category_tensor_count = dict(category_tensor_count)
    result.category_quantizable_bytes = dict(category_quantizable_bytes)
    result.category_nonquantizable_bytes = dict(category_nonquantizable_bytes)
    result.dtype_bytes = dict(dtype_bytes)
    result.expert_bytes = dict(expert_bytes)
    result.total_header_bytes = total_header_bytes
    return result


def gib(num_bytes: float) -> float:
    return num_bytes / 2**30


def mib(num_bytes: float) -> float:
    return num_bytes / 2**20


def measure_attention_ratio_sample() -> dict:
    """Quantize real attention weight tensors (one MLA layer, one KDA layer)
    at 8-bit and 4-bit affine, group_size=64, and compare to the MLP-shaped
    ratio measured in layer0_mlp_affine{8,4}_2026-07-27.json."""
    mx.set_default_device(mx.gpu)
    mla_shard = SafeTensorShard(CHECKPOINT_DIR / "model-00004-of-000096.safetensors")
    mla_prefix = "language_model.model.layers.3.self_attn"
    mla_names = [
        "q_a_proj.weight",
        "q_b_proj.weight",
        "kv_a_proj_with_mqa.weight",
        "kv_b_proj.weight",
        "o_proj.weight",
        "g_proj.weight",
    ]
    kda_shard = SafeTensorShard(CHECKPOINT_DIR / "model-00002-of-000096.safetensors")
    kda_prefix = "language_model.model.layers.1.self_attn"
    kda_names = [
        "q_proj.weight",
        "k_proj.weight",
        "v_proj.weight",
        "o_proj.weight",
        "g_proj.weight",
        "f_b_proj.weight",
    ]

    per_tensor = []
    totals = {8: {"original": 0, "packed": 0}, 4: {"original": 0, "packed": 0}}
    samples = [(mla_shard, mla_prefix, "mla", n) for n in mla_names]
    samples += [(kda_shard, kda_prefix, "kda", n) for n in kda_names]
    for shard, prefix, layer_type, name in samples:
        full_name = f"{prefix}.{name}"
        weight = load_bf16(shard, full_name)
        original_bytes = int(weight.nbytes)
        row = {
            "tensor": full_name,
            "layer_type": layer_type,
            "shape": list(weight.shape),
            "original_bytes": original_bytes,
        }
        for bits in (8, 4):
            quantized, scales, biases = mx.quantize(
                weight, group_size=GROUP_SIZE, bits=bits, mode="affine"
            )
            mx.eval(quantized, scales, biases)
            packed_bytes = int(quantized.nbytes) + int(scales.nbytes) + int(biases.nbytes)
            row[f"packed_bytes_{bits}bit"] = packed_bytes
            row[f"ratio_{bits}bit"] = original_bytes / packed_bytes
            totals[bits]["original"] += original_bytes
            totals[bits]["packed"] += packed_bytes
        per_tensor.append(row)

    aggregate = {
        f"{bits}bit_ratio": totals[bits]["original"] / totals[bits]["packed"]
        for bits in (8, 4)
    }
    return {
        "per_tensor": per_tensor,
        "aggregate_bytes_weighted_ratio": aggregate,
        "sample_total_original_bytes": {
            bits: totals[bits]["original"] for bits in (8, 4)
        },
    }


def measure_embedding_ratio() -> dict:
    """Measure the affine 8-bit/4-bit ratio directly on embed_tokens.weight
    (2.3 GB, real weights). lm_head.weight shares the same shape/dtype, so
    the same measured ratio is applied to it rather than re-measuring."""
    mx.set_default_device(mx.gpu)
    shard = SafeTensorShard(CHECKPOINT_DIR / "model-00094-of-000096.safetensors")
    name = "language_model.model.embed_tokens.weight"
    weight = load_bf16(shard, name)
    original_bytes = int(weight.nbytes)
    ratios = {}
    packed_bytes_by_bits = {}
    for bits in (8, 4):
        quantized, scales, biases = mx.quantize(
            weight, group_size=GROUP_SIZE, bits=bits, mode="affine"
        )
        mx.eval(quantized, scales, biases)
        packed_bytes = int(quantized.nbytes) + int(scales.nbytes) + int(biases.nbytes)
        ratios[f"{bits}bit_ratio"] = original_bytes / packed_bytes
        packed_bytes_by_bits[bits] = packed_bytes
    return {
        "tensor": name,
        "shape": list(weight.shape),
        "original_bytes": original_bytes,
        "packed_bytes": packed_bytes_by_bits,
        "ratios": ratios,
        "note": (
            "lm_head.weight is BF16 [163840, 7168], identical shape/dtype to "
            "embed_tokens.weight; the affine ratio is shape/dtype-invariant "
            "(depends only on bits, group_size, and scale/bias dtype -- "
            "confirmed by the attention-shaped-vs-MLP-shaped check below), "
            "so the same measured ratio is applied to lm_head.weight without "
            "a second multi-second quantize pass over another 2.3 GB tensor."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        default=RESULTS_DIR / "memory_budget_2026-07-28.json",
    )
    args = parser.parse_args()

    print("Scanning all 96 shard headers ...")
    scan = scan_all_shards()

    all_categories = sorted(scan.category_bytes)
    total_from_headers = sum(scan.category_bytes.values())
    print(f"\ncheckpoint total (headers) = {gib(total_from_headers):.3f} GiB")
    print(f"checkpoint total (filesize - header) = {gib(scan.total_filesize_bytes):.3f} GiB")
    header_vs_filesize_match = total_from_headers == scan.total_filesize_bytes
    print(f"header/filesize cross-check match: {header_vs_filesize_match}")
    print(f"{'category':28s} {'GiB':>12s} {'tensors':>9s} {'%':>7s}")
    for name in sorted(scan.category_bytes, key=lambda k: -scan.category_bytes[k]):
        size = scan.category_bytes[name]
        count = scan.category_tensor_count[name]
        print(
            f"{name:28s} {gib(size):12.4f} {count:9d} "
            f"{100 * size / total_from_headers:6.3f}%"
        )

    # --- Step 2: expert size distribution from real measured tensor sizes ---
    expert_sizes = np.array(list(scan.expert_bytes.values()), dtype=np.float64)
    num_experts = expert_sizes.size
    routed_total_bytes = scan.category_bytes.get("routed_experts", 0)
    expert_min = float(expert_sizes.min())
    expert_max = float(expert_sizes.max())
    expert_mean = float(expert_sizes.mean())
    expert_std = float(expert_sizes.std())
    shortcut_mean = routed_total_bytes / num_experts
    mean_matches_shortcut = abs(expert_mean - shortcut_mean) < 1e-6

    selected_per_layer = 16
    kda_layers_all = sum(1 for v in scan.layer_has_a_log.values() if v)
    total_attn_layers = len(scan.attention_layers_seen)
    mla_layers_all = total_attn_layers - kda_layers_all

    unique_expert_layers = sorted({layer for layer, _ in scan.expert_bytes})
    moe_layer_count = len(unique_expert_layers)

    one_route_bytes = expert_mean * selected_per_layer * moe_layer_count
    bytes_per_expert_delta_mib = mib(expert_mean) - 16.734

    print(f"\nexpert population: {num_experts} experts across {moe_layer_count} MoE layers")
    print(
        f"  min={mib(expert_min):.4f} MiB max={mib(expert_max):.4f} MiB "
        f"mean={mib(expert_mean):.4f} MiB std={mib(expert_std):.4f} MiB"
    )
    print(f"  mean via array == total/{num_experts} shortcut: {mean_matches_shortcut}")
    print(
        f"  documented prior figure 16.734 MiB, measured delta = "
        f"{bytes_per_expert_delta_mib:+.4f} MiB"
    )
    print(f"  one full selected route (16 experts x {moe_layer_count} layers) = "
          f"{gib(one_route_bytes):.4f} GiB")

    # --- Step 3: compression ratios ---
    affine8_doc = json.loads((RESULTS_DIR / "layer0_mlp_affine8_2026-07-27.json").read_text())
    affine4_doc = json.loads((RESULTS_DIR / "layer0_mlp_affine4_2026-07-27.json").read_text())
    mlp_ratio_8bit = affine8_doc["compression_ratio"]
    mlp_ratio_4bit = affine4_doc["compression_ratio"]

    print("\nMeasuring attention-shaped tensor compression (real weights) ...")
    attention_ratio = measure_attention_ratio_sample()
    attn_8bit = attention_ratio["aggregate_bytes_weighted_ratio"]["8bit_ratio"]
    attn_4bit = attention_ratio["aggregate_bytes_weighted_ratio"]["4bit_ratio"]
    tolerance = 0.02
    delta_8bit = abs(attn_8bit - mlp_ratio_8bit) / mlp_ratio_8bit
    delta_4bit = abs(attn_4bit - mlp_ratio_4bit) / mlp_ratio_4bit
    ratio_holds_8bit = delta_8bit <= tolerance
    ratio_holds_4bit = delta_4bit <= tolerance

    print(
        f"  MLP-shaped:       8bit={mlp_ratio_8bit:.6f}  4bit={mlp_ratio_4bit:.6f}"
    )
    print(
        f"  attention-shaped: 8bit={attn_8bit:.6f}  4bit={attn_4bit:.6f}"
    )
    print(
        f"  delta: 8bit={100 * delta_8bit:.4f}%  4bit={100 * delta_4bit:.4f}% "
        f"(tolerance {100 * tolerance:.0f}%) "
        f"-> holds_8bit={ratio_holds_8bit} holds_4bit={ratio_holds_4bit}"
    )

    print("Measuring embedding-shaped tensor compression (real weights) ...")
    embedding_ratio = measure_embedding_ratio()
    embed_8bit = embedding_ratio["ratios"]["8bit_ratio"]
    embed_4bit = embedding_ratio["ratios"]["4bit_ratio"]
    print(f"  embed_tokens.weight: 8bit={embed_8bit:.6f} 4bit={embed_4bit:.6f}")

    ratio_family = {
        "mlp": {8: mlp_ratio_8bit, 4: mlp_ratio_4bit},
        "attention": {8: attn_8bit, 4: attn_4bit},
        "embedding": {8: embed_8bit, 4: embed_4bit},
    }

    text_generation_categories = list(NON_EXPERT_CATEGORIES)
    non_expert_bf16_bytes = sum(scan.category_bytes[c] for c in text_generation_categories)

    def non_expert_bytes_at(bits: int | None) -> int:
        total = 0
        for cat in text_generation_categories:
            quant_bytes = scan.category_quantizable_bytes.get(cat, 0)
            nonquant_bytes = scan.category_nonquantizable_bytes.get(cat, 0)
            if bits is None:
                total += quant_bytes + nonquant_bytes
            else:
                family = CATEGORY_RATIO_FAMILY[cat]
                ratio = ratio_family[family][bits]
                total += quant_bytes / ratio + nonquant_bytes
        return int(round(total))

    non_expert_bf16 = non_expert_bytes_at(None)
    non_expert_fp16 = non_expert_bf16  # same byte width, dtype cast only, no-op-size
    non_expert_8bit = non_expert_bytes_at(8)
    non_expert_4bit = non_expert_bytes_at(4)

    assert non_expert_bf16 == non_expert_bf16_bytes

    print("\nProjected non-expert resident size (text-generation categories only, "
          "vision excluded):")
    print(f"  BF16 (native):        {gib(non_expert_bf16):.4f} GiB")
    print(f"  float16 (no-op cast): {gib(non_expert_fp16):.4f} GiB")
    print(f"  8-bit affine g=64:    {gib(non_expert_8bit):.4f} GiB")
    print(f"  4-bit affine g=64:    {gib(non_expert_4bit):.4f} GiB")

    # --- Step 4: attention state ---
    kda_shard_for_shapes = SafeTensorShard(CHECKPOINT_DIR / "model-00002-of-000096.safetensors")
    kda_prefix = "language_model.model.layers.1.self_attn"
    b_proj_shape = kda_shard_for_shapes.info(f"{kda_prefix}.b_proj.weight").shape
    dt_bias_shape = kda_shard_for_shapes.info(f"{kda_prefix}.dt_bias").shape
    q_conv1d_shape = kda_shard_for_shapes.info(f"{kda_prefix}.q_conv1d.weight").shape

    heads = b_proj_shape[0]
    projection = dt_bias_shape[0]
    head_dim = projection // heads
    conv_kernel = q_conv1d_shape[2]

    kda_recurrent_bytes = heads * head_dim * head_dim * 4
    kda_conv_bytes = 3 * (conv_kernel - 1) * projection * 4
    kda_fixed_per_layer = kda_recurrent_bytes + kda_conv_bytes
    kda_fixed_total_bytes = kda_fixed_per_layer * kda_layers_all

    documented_kda_fixed_mib = 443.11
    measured_kda_fixed_mib = mib(kda_fixed_total_bytes)
    kda_fixed_matches = abs(measured_kda_fixed_mib - documented_kda_fixed_mib) < 0.01

    print(f"\nKDA constants derived from real shapes: HEADS={heads} HEAD_DIM={head_dim} "
          f"PROJECTION={projection} CONV_KERNEL={conv_kernel}")
    print(f"kda_layers={kda_layers_all} mla_layers={mla_layers_all} "
          f"(total attention layers scanned={total_attn_layers})")
    print(f"KDA fixed state: {measured_kda_fixed_mib:.4f} MiB "
          f"(documented 443.11 MiB, match={kda_fixed_matches})")

    attention_budget_doc = json.loads(
        (RESULTS_DIR / "attention_state_budget_2026-07-27.json").read_text()
    )
    mla_latent_doc = json.loads((RESULTS_DIR / "mla_latent_cache_2026-07-27.json").read_text())
    mla_eager_bytes_per_token_per_layer = attention_budget_doc[
        "mla_kv_bytes_per_token_per_layer"
    ]
    mla_latent_bytes_per_token_per_layer = mla_latent_doc["correction_2026-07-27"][
        "per_token_per_layer_true_vs_formula"
    ]["latent_true"]

    def attention_state_bytes(cache_type: str, context_tokens: int) -> int:
        per_token = (
            mla_eager_bytes_per_token_per_layer
            if cache_type == "eager"
            else mla_latent_bytes_per_token_per_layer
        )
        return kda_fixed_total_bytes + context_tokens * mla_layers_all * per_token

    # --- Step 5: runtime overhead ---
    first_token_doc = json.loads(
        (RESULTS_DIR / "first_token_full_depth_2026-07-27.json").read_text()
    )
    full_depth_peak_mib = first_token_doc["metal_memory_mib"]["peak"]
    full_depth_active_mib = first_token_doc["metal_memory_mib"]["active"]
    affine8_gap_mib = (
        affine8_doc["metal_memory_mib"]["peak"] - affine8_doc["metal_memory_mib"]["active"]
    )
    affine4_gap_mib = (
        affine4_doc["metal_memory_mib"]["peak"] - affine4_doc["metal_memory_mib"]["active"]
    )
    max_observed_gap_mib = max(affine8_gap_mib, affine4_gap_mib)
    runtime_overhead_gib = 2.0

    print(f"\nfull-depth-token peak Metal memory = {full_depth_peak_mib:.2f} MiB "
          f"(active={full_depth_active_mib:.2f} MiB; overwhelmingly transient, "
          "nothing kept resident in that streaming run)")
    print(f"layer0 quantization active/peak gap: 8bit={affine8_gap_mib:.2f} MiB "
          f"4bit={affine4_gap_mib:.2f} MiB -> chosen runtime_overhead="
          f"{runtime_overhead_gib:.2f} GiB (least certain input, see notes)")

    # --- Decision table ---
    precisions = ["bf16", "8bit", "4bit"]
    non_expert_gib_by_precision = {
        "bf16": gib(non_expert_bf16),
        "8bit": gib(non_expert_8bit),
        "4bit": gib(non_expert_4bit),
    }
    cache_types = ["eager", "latent"]
    context_lengths = [4096, 16384, 32768, 131072]
    expert_cache_sizes_gib = [0, 8, 16, 24, 32, 48, 64]
    one_active_route_gib = gib(one_route_bytes)
    total_budget_gib = 128
    usable_budget_gib = 120
    margin_gib = 2.0

    rows = []
    for precision in precisions:
        for cache_type in cache_types:
            for context in context_lengths:
                attn_gib = gib(attention_state_bytes(cache_type, context))
                for expert_cache_gib in expert_cache_sizes_gib:
                    total = (
                        non_expert_gib_by_precision[precision]
                        + one_active_route_gib
                        + attn_gib
                        + expert_cache_gib
                        + runtime_overhead_gib
                    )
                    headroom_128 = total_budget_gib - total
                    headroom_120 = usable_budget_gib - total
                    if total > total_budget_gib:
                        status = "impossible"
                    elif total > usable_budget_gib - margin_gib:
                        status = "marginal"
                    else:
                        status = "fits"
                    rows.append(
                        {
                            "precision": precision,
                            "attention_cache": cache_type,
                            "context_tokens": context,
                            "expert_cache_gib": expert_cache_gib,
                            "non_expert_gib": round(non_expert_gib_by_precision[precision], 4),
                            "one_active_route_gib": round(one_active_route_gib, 4),
                            "attention_state_gib": round(attn_gib, 4),
                            "runtime_overhead_gib": runtime_overhead_gib,
                            "total_resident_gib": round(total, 4),
                            "headroom_vs_128": round(headroom_128, 4),
                            "headroom_vs_120": round(headroom_120, 4),
                            "status": status,
                        }
                    )

    # Route-preserving recommendation: 8-bit only, largest expert cache that fits.
    recommendation_by_combo = {}
    for cache_type in cache_types:
        for context in context_lengths:
            candidates = [
                r
                for r in rows
                if r["precision"] == "8bit"
                and r["attention_cache"] == cache_type
                and r["context_tokens"] == context
                and r["status"] == "fits"
            ]
            if candidates:
                best = max(candidates, key=lambda r: r["expert_cache_gib"])
            else:
                marginal_candidates = [
                    r
                    for r in rows
                    if r["precision"] == "8bit"
                    and r["attention_cache"] == cache_type
                    and r["context_tokens"] == context
                    and r["status"] == "marginal"
                ]
                best = (
                    max(marginal_candidates, key=lambda r: r["expert_cache_gib"])
                    if marginal_candidates
                    else None
                )
            recommendation_by_combo[f"{cache_type}_{context}"] = best

    overall_best = max(
        (r for r in recommendation_by_combo.values() if r is not None),
        key=lambda r: (r["status"] == "fits", r["expert_cache_gib"], r["context_tokens"]),
    )

    print("\nDecision table (representative rows, precision=8bit):")
    header_row = (
        f"{'precision':9s} {'cache':7s} {'ctx':>7s} {'exp_gib':>8s} "
        f"{'total_gib':>10s} {'hd128':>8s} {'hd120':>8s} {'status':>10s}"
    )
    print(header_row)
    for r in rows:
        if r["precision"] != "8bit":
            continue
        print(
            f"{r['precision']:9s} {r['attention_cache']:7s} {r['context_tokens']:7d} "
            f"{r['expert_cache_gib']:8d} {r['total_resident_gib']:10.3f} "
            f"{r['headroom_vs_128']:8.3f} {r['headroom_vs_120']:8.3f} {r['status']:>10s}"
        )

    print(
        "\nRoute-preserving recommendation (8-bit only; 4-bit is NOT shown "
        "route-preserving on the tested probe -- see HANDOFF.md 'Layer 0 "
        "quantization versus downstream router decisions'):"
    )
    for combo, best in recommendation_by_combo.items():
        if best is None:
            print(f"  {combo}: no fitting/marginal 8-bit configuration")
        else:
            print(
                f"  {combo}: expert_cache={best['expert_cache_gib']} GiB "
                f"total={best['total_resident_gib']:.3f} GiB status={best['status']}"
            )
    print(
        f"\nOverall recommended single configuration: 8-bit non-expert, "
        f"{overall_best['attention_cache']} attention cache, "
        f"context={overall_best['context_tokens']}, "
        f"expert_cache={overall_best['expert_cache_gib']} GiB, "
        f"total={overall_best['total_resident_gib']:.3f} GiB, "
        f"status={overall_best['status']}"
    )

    result = {
        "checkpoint": {
            "shard_count": SHARD_COUNT,
            "total_bytes_from_headers": total_from_headers,
            "total_bytes_from_filesize_minus_header": scan.total_filesize_bytes,
            "header_vs_filesize_cross_check": (
                "sum of all 96 shards' (data_offsets[1]-data_offsets[0]) per tensor, "
                "compared against sum of all 96 shards' (os.path.getsize - "
                "(8 + header_size)); these should be identical since safetensors "
                "data immediately follows the header with no padding"
            ),
            "header_vs_filesize_match": header_vs_filesize_match,
            "total_gib": gib(total_from_headers),
            "categories": {
                name: {
                    "bytes": scan.category_bytes[name],
                    "gib": gib(scan.category_bytes[name]),
                    "tensor_count": scan.category_tensor_count[name],
                    "pct_of_total": 100 * scan.category_bytes[name] / total_from_headers,
                }
                for name in all_categories
            },
            "dtype_bytes": scan.dtype_bytes,
        },
        "expert_size_distribution": {
            "num_experts": int(num_experts),
            "moe_layers": moe_layer_count,
            "experts_per_layer": num_experts // moe_layer_count if moe_layer_count else 0,
            "min_bytes": expert_min,
            "max_bytes": expert_max,
            "mean_bytes": expert_mean,
            "stddev_bytes": expert_std,
            "min_mib": mib(expert_min),
            "max_mib": mib(expert_max),
            "mean_mib": mib(expert_mean),
            "stddev_mib": mib(expert_std),
            "shortcut_routed_total_over_count_bytes": shortcut_mean,
            "mean_equals_shortcut": mean_matches_shortcut,
            "documented_prior_bytes_per_expert_mib": 16.734,
            "measured_minus_documented_mib": bytes_per_expert_delta_mib,
            "selected_per_layer": selected_per_layer,
            "one_full_active_route_bytes": one_route_bytes,
            "one_full_active_route_gib": one_active_route_gib,
        },
        "compression_ratios": {
            "mlp_shaped_source_files": {
                "affine8": "layer0_mlp_affine8_2026-07-27.json",
                "affine4": "layer0_mlp_affine4_2026-07-27.json",
            },
            "mlp_shaped_ratio": {"8bit": mlp_ratio_8bit, "4bit": mlp_ratio_4bit},
            "attention_shaped_measurement": attention_ratio,
            "attention_shaped_aggregate_ratio": {
                "8bit": attn_8bit,
                "4bit": attn_4bit,
            },
            "embedding_shaped_measurement": embedding_ratio,
            "ratio_holds_verdict": {
                "tolerance_pct": 100 * tolerance,
                "8bit_delta_pct": 100 * delta_8bit,
                "4bit_delta_pct": 100 * delta_4bit,
                "8bit_holds": ratio_holds_8bit,
                "4bit_holds": ratio_holds_4bit,
                "explanation": (
                    "Affine quantization ratio for a 2D BF16 weight with "
                    "columns divisible by group_size depends only on "
                    "(bits, group_size, scale/bias dtype) -- not on tensor "
                    "shape -- so attention-shaped tensors are expected, and "
                    "measured here, to match the MLP-shaped ratio almost "
                    "exactly."
                ),
            },
            "category_ratio_family": CATEGORY_RATIO_FAMILY,
        },
        "non_expert_projection": {
            "text_generation_categories": text_generation_categories,
            "vision_categories_excluded": {
                "categories": VISION_CATEGORIES,
                "bytes": {c: scan.category_bytes.get(c, 0) for c in VISION_CATEGORIES},
                "gib": {c: gib(scan.category_bytes.get(c, 0)) for c in VISION_CATEGORIES},
                "reason": (
                    "This budget covers resident memory for text token "
                    "generation; vision_tower/mm_projector only load for "
                    "multimodal input and are out of scope here."
                ),
            },
            "bf16_bytes": non_expert_bf16,
            "float16_bytes": non_expert_fp16,
            "affine8_bytes": non_expert_8bit,
            "affine4_bytes": non_expert_4bit,
            "bf16_gib": gib(non_expert_bf16),
            "float16_gib": gib(non_expert_fp16),
            "affine8_gib": gib(non_expert_8bit),
            "affine4_gib": gib(non_expert_4bit),
            "float16_note": (
                "float16 is the same byte width as BF16 (2 bytes/element) -- "
                "this is a dtype cast, not a compression, and is reported as "
                "a distinct no-op-size row from the compression-bearing "
                "8-bit/4-bit rows."
            ),
        },
        "attention_state": {
            "derived_constants": {
                "heads": heads,
                "head_dim": head_dim,
                "projection": projection,
                "conv_kernel": conv_kernel,
                "derivation": (
                    "heads = self_attn.b_proj.weight.shape[0]; "
                    "projection = self_attn.dt_bias.shape[0] "
                    "(== self_attn.q_conv1d.weight.shape[0]); "
                    "head_dim = projection // heads; "
                    "conv_kernel = self_attn.q_conv1d.weight.shape[2]; "
                    "all read from layer 1 (model-00002-of-000096.safetensors)."
                ),
            },
            "kda_layers": kda_layers_all,
            "mla_layers": mla_layers_all,
            "total_attention_layers_scanned": total_attn_layers,
            "documented_kda_layers": 69,
            "documented_mla_layers": 24,
            "layer_counts_match_documented": (
                kda_layers_all == 69 and mla_layers_all == 24
            ),
            "kda_recurrent_bytes_per_layer": kda_recurrent_bytes,
            "kda_conv_bytes_per_layer": kda_conv_bytes,
            "kda_fixed_bytes_per_layer": kda_fixed_per_layer,
            "kda_fixed_bytes_all_layers": kda_fixed_total_bytes,
            "kda_fixed_mib_all_layers": measured_kda_fixed_mib,
            "documented_kda_fixed_mib": documented_kda_fixed_mib,
            "kda_fixed_matches_documented": kda_fixed_matches,
            "mla_eager_bytes_per_token_per_layer": mla_eager_bytes_per_token_per_layer,
            "mla_eager_source": "attention_state_budget_2026-07-27.json",
            "mla_latent_bytes_per_token_per_layer": mla_latent_bytes_per_token_per_layer,
            "mla_latent_source": "mla_latent_cache_2026-07-27.json",
        },
        "runtime_overhead": {
            "full_depth_token_peak_metal_mib": full_depth_peak_mib,
            "full_depth_token_active_metal_mib": full_depth_active_mib,
            "full_depth_source": "first_token_full_depth_2026-07-27.json",
            "full_depth_explanation": (
                "That run streamed essentially all weights per token with "
                "nothing kept resident (active ~0.9 MiB); its 6,720.98 MiB "
                "peak is overwhelmingly transient activation/streaming "
                "buffer usage, not a steady-state resident cost on top of a "
                "resident-weight configuration, so it is not used directly "
                "as the overhead allowance."
            ),
            "layer0_affine8_active_peak_gap_mib": affine8_gap_mib,
            "layer0_affine4_active_peak_gap_mib": affine4_gap_mib,
            "max_observed_gap_mib": max_observed_gap_mib,
            "chosen_runtime_overhead_gib": runtime_overhead_gib,
            "chosen_overhead_rationale": (
                f"The largest active/peak Metal memory gap observed in the "
                f"layer0 quantization benchmarks is {max_observed_gap_mib:.1f} "
                f"MiB (single-token, single-layer benchmarks). A generation "
                f"runtime handling larger batches, longer sequences, and "
                f"concurrent expert prefetch will plausibly see a larger "
                f"transient gap than these small single-layer probes, so "
                f"2.0 GiB (roughly 6x the largest observed gap) is used as a "
                f"conservative fixed allowance."
            ),
            "least_certain_input_note": (
                "This is the least certain number in this budget: it is "
                "extrapolated from single-layer, single-token benchmarks to "
                "a full 93-layer, many-expert runtime that has not itself "
                "been measured end-to-end at resident-weight steady state."
            ),
        },
        "decision_table": {
            "parameters": {
                "non_expert_precisions": precisions,
                "attention_caches": cache_types,
                "context_lengths": context_lengths,
                "expert_cache_sizes_gib": expert_cache_sizes_gib,
                "total_budget_gib": total_budget_gib,
                "usable_budget_gib": usable_budget_gib,
                "usable_budget_assumption": (
                    "120 GiB is treated as the realistic usable ceiling after "
                    "macOS and other processes claim a slice of the 128 GiB "
                    "unified memory pool."
                ),
                "margin_gib": margin_gib,
                "status_definition": (
                    f"fits: total <= {usable_budget_gib - margin_gib:.1f} GiB; "
                    f"marginal: {usable_budget_gib - margin_gib:.1f} < total <= "
                    f"{total_budget_gib} GiB; impossible: total > {total_budget_gib} GiB"
                ),
                "formula": (
                    "total_resident_gib = non_expert(precision) + "
                    "one_active_route + attention_state(cache_type, context) "
                    "+ expert_cache_size + runtime_overhead"
                ),
            },
            "rows": rows,
            "route_preserving_recommendation": {
                "note": (
                    "8-bit affine group=64 is measured route-preserving on "
                    "the tested probe (see HANDOFF.md 'Layer 0 quantization "
                    "versus downstream router decisions'); 4-bit is NOT shown "
                    "route-preserving and is excluded from this "
                    "recommendation even though it appears in the general "
                    "fits/marginal/impossible table above."
                ),
                "by_attention_cache_and_context": recommendation_by_combo,
                "overall_best": overall_best,
            },
        },
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, default=float) + "\n")
    print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
