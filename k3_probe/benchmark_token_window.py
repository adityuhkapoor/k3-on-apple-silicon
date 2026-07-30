#!/usr/bin/env python3
"""Run a real K3 token embedding through dense Layer 0 and a MoE-layer window."""

from __future__ import annotations

import argparse
import json
import time
from functools import lru_cache
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from benchmark_multilayer import CACHE, load_attention, run_layer
from benchmark_packed_expert import situ
from expert_cache import ExpertCache
from expert_prefetch import ExpertPrefetcher
from quantized_linear import linear
from kda import (
    HEAD_DIM,
    HEADS,
    PROJECTION,
    KDAState,
    apply_attention_residual,
    causal_conv_step,
    kda_step,
    recurrent_kda_step,
    rms_norm,
)
from safetensor_reader import get_shard


BOS_TOKEN_ID = 163584
EMBEDDING_SHARD = "model-00094-of-000096.safetensors"
LAYER0_SHARD = "model-00001-of-000096.safetensors"

# Layer 0 self-attention weights that are ordinary matmul projections (safe to
# quantize with mx.quantize/mx.quantized_matmul). Depthwise conv1d kernels and
# the A_log/dt_bias/o_norm vectors are excluded: their last dimension (4, or a
# scalar per head) is not divisible by any useful group_size.
QUANT_ATTENTION_KEYS = (
    "q_proj",
    "k_proj",
    "v_proj",
    "g_proj",
    "f_a_proj",
    "f_b_proj",
    "b_proj",
    "o_proj",
)


def quantize_weight(
    weight: mx.array, mode: str, bits: int, group_size: int
) -> mx.array | tuple:
    """Quantize a dense Layer 0 weight, or pass it through for mode="off".

    Reuses the same mx.quantize entry points validated in
    benchmark_layer0_quantized.py. Returns either the original bf16 array
    (mode="off") or a (quantized, scales, biases, bits, group_size, mode)
    tuple consumed by `linear`.
    """
    if mode == "off":
        return weight
    if mode == "affine":
        quantized, scales, biases = mx.quantize(
            weight, group_size=group_size, bits=bits, mode=mode
        )
        mx.eval(quantized, scales, biases)
    elif mode == "mxfp4":
        quantized, scales = mx.quantize(
            weight, group_size=group_size, bits=bits, mode=mode
        )
        biases = None
        mx.eval(quantized, scales)
    else:
        raise ValueError(f"unknown quantize mode: {mode}")
    return (quantized, scales, biases, bits, group_size, mode)


# `linear` (the x @ weight.T dispatcher that transparently accepts a
# quantized (quantized, scales, biases, bits, group_size, mode) tuple or a
# plain mx.array) now lives in quantized_linear.py -- imported above -- so
# resident_weights.py's consumers (kda.py, mla.py, benchmark_moe_packed.py,
# generate_token.py) can share the exact same dispatch logic without a
# circular import through this module. Layer 0's activations here are
# already float32 by the time they reach every linear projection (rms_norm
# always promotes to float32), so this is safe for both "affine" and
# "mxfp4" modes without extra casting -- the known mxfp4-with-float16-
# activations bug does not apply.


def kda_step_quantized(
    hidden: mx.array, weights: dict[str, mx.array | tuple], state: KDAState
) -> tuple[mx.array, KDAState]:
    """kda.kda_step, but routed through `linear` so Layer 0's q/k/v/g/f_a/f_b/
    b/o projections may be quantized. Layers 1-9 keep calling the untouched
    kda.kda_step directly.
    """
    q_projected = linear(hidden, weights["q_proj"])
    k_projected = linear(hidden, weights["k_proj"])
    v_projected = linear(hidden, weights["v_proj"])
    q, q_state = causal_conv_step(q_projected, state.q_conv, weights["q_conv1d"])
    k, k_state = causal_conv_step(k_projected, state.k_conv, weights["k_conv1d"])
    v, v_state = causal_conv_step(v_projected, state.v_conv, weights["v_conv1d"])
    raw_decay = linear(linear(hidden, weights["f_a_proj"]), weights["f_b_proj"])
    raw_beta = linear(hidden, weights["b_proj"])
    output, recurrent = recurrent_kda_step(
        q,
        k,
        v,
        raw_decay,
        raw_beta,
        weights["A_log"],
        weights["dt_bias"],
        state.recurrent,
    )
    output_gate = linear(hidden, weights["g_proj"])
    output = rms_norm(output, weights["o_norm"]) * mx.sigmoid(
        output_gate.reshape(HEADS, HEAD_DIM)
    )
    output = linear(output.reshape(PROJECTION), weights["o_proj"])
    return output, KDAState(recurrent, q_state, k_state, v_state)


def load_embedding(cache: Path, token_id: int) -> mx.array:
    # get_shard(): see safetensor_reader.py -- memoizes the shard by path so
    # its header (static for the process lifetime) is parsed once, not once
    # per token.
    shard = get_shard(cache / EMBEDDING_SHARD)
    row = shard.bf16_row("language_model.model.embed_tokens.weight", token_id)
    value = mx.array(row, dtype=mx.float16)
    mx.eval(value)
    return value


@lru_cache(maxsize=None)
def load_layer0_bundle(
    shard: SafeTensorShard, prefix: str
) -> tuple[str, dict[str, mx.array], dict[str, mx.array | tuple]]:
    """Assemble immutable resident Layer-0 references once."""
    kind, attention = load_attention(shard, prefix)
    names = {
        "input_norm": f"{prefix}.input_layernorm.weight",
        "post_norm": f"{prefix}.post_attention_layernorm.weight",
        "mlp_res_norm": f"{prefix}.mlp_res_norm.weight",
        "mlp_res_proj": f"{prefix}.mlp_res_proj.weight",
        "gate": f"{prefix}.mlp.gate_proj.weight",
        "up": f"{prefix}.mlp.up_proj.weight",
        "down": f"{prefix}.mlp.down_proj.weight",
    }
    weights = {key: load_bf16(shard, name) for key, name in names.items()}
    return kind, attention, weights


def run_layer0(
    hidden: mx.array,
    cache: Path,
    state: KDAState | None = None,
    quantize_mode: str = "off",
    quantize_bits: int = 4,
    quantize_group_size: int = 64,
    quantize_scope: str = "mlp",
    prefetcher: "ExpertPrefetcher | None" = None,
    synchronize_attention: bool = True,
    cache_layer_bundle: bool = False,
) -> tuple[mx.array, mx.array, KDAState, dict]:
    # get_shard(): see safetensor_reader.py -- memoizes the shard by path so
    # its header (static for the process lifetime) is parsed once, not once
    # per token.
    shard = get_shard(cache / LAYER0_SHARD)
    prefix = "language_model.model.layers.0"
    load_started = time.perf_counter()
    if cache_layer_bundle and quantize_mode == "off":
        kind, attention, weights = load_layer0_bundle(shard, prefix)
    else:
        kind, attention = load_attention(shard, prefix)
        names = {
            "input_norm": f"{prefix}.input_layernorm.weight",
            "post_norm": f"{prefix}.post_attention_layernorm.weight",
            "mlp_res_norm": f"{prefix}.mlp_res_norm.weight",
            "mlp_res_proj": f"{prefix}.mlp_res_proj.weight",
            "gate": f"{prefix}.mlp.gate_proj.weight",
            "up": f"{prefix}.mlp.up_proj.weight",
            "down": f"{prefix}.mlp.down_proj.weight",
        }
        weights = {key: load_bf16(shard, name) for key, name in names.items()}
    if kind != "kda":
        raise ValueError(f"expected Layer 0 KDA, found {kind}")
    load_ms = (time.perf_counter() - load_started) * 1000

    # Only Layer 0's dense weights are ever quantized here; Layers 1-9 (run
    # via benchmark_multilayer.run_layer, below) are untouched real MoE.
    quantize_attention = quantize_mode != "off" and quantize_scope == "all"
    quantize_mlp = quantize_mode != "off"
    quantize_started = time.perf_counter()
    if quantize_mlp:
        for key in ("gate", "up", "down"):
            weights[key] = quantize_weight(
                weights[key], quantize_mode, quantize_bits, quantize_group_size
            )
    if quantize_attention:
        for key in QUANT_ATTENTION_KEYS:
            attention[key] = quantize_weight(
                attention[key], quantize_mode, quantize_bits, quantize_group_size
            )
    quantize_ms = (time.perf_counter() - quantize_started) * 1000

    # The official model begins with an empty history. Because Layer 0 starts a
    # 12-layer Attention Residual block, its input embedding becomes entry 0.
    block_residual = hidden[None, :]
    attention_input = rms_norm(hidden, weights["input_norm"])
    attention_started = time.perf_counter()
    if state is None:
        state = KDAState.zeros()
    if quantize_attention:
        attention_output, next_state = kda_step_quantized(
            attention_input, attention, state
        )
    else:
        attention_output, next_state = kda_step(attention_input, attention, state)
    if synchronize_attention:
        mx.eval(attention_output, next_state.recurrent)
    attention_ms = (time.perf_counter() - attention_started) * 1000
    prefix_sum = attention_output

    # Same cross-layer prefetch hook as benchmark_multilayer.run_layer: Layer
    # 0 is dense (no routing of its own) but its post-attention hidden state
    # is still a valid residual-stream approximation of Layer 1's input, so
    # it can prime Layer 1's expert prefetch too. Default off (prefetcher is
    # None) leaves this branch unexecuted.
    if prefetcher is not None:
        prefetcher.predict_and_prefetch(1, prefix_sum)

    mlp_input = apply_attention_residual(
        prefix_sum,
        block_residual,
        weights["mlp_res_proj"],
        weights["mlp_res_norm"],
    )
    mlp_input = rms_norm(mlp_input, weights["post_norm"])
    mlp_started = time.perf_counter()
    gate = linear(mlp_input, weights["gate"])
    up = linear(mlp_input, weights["up"])
    mlp_output = linear(situ(gate, up), weights["down"])
    output = prefix_sum + mlp_output
    mx.eval(output, block_residual)
    mlp_ms = (time.perf_counter() - mlp_started) * 1000
    output_np = np.asarray(output)
    return output, block_residual, next_state, {
        "layer": 0,
        "attention": "kda",
        "weight_load_ms": load_ms,
        "quantize_ms": quantize_ms,
        "quantization": {
            "mode": quantize_mode,
            "bits": quantize_bits if quantize_mode != "off" else None,
            "group_size": quantize_group_size if quantize_mode != "off" else None,
            "scope": quantize_scope if quantize_mode != "off" else None,
        },
        "attention_ms": attention_ms,
        "dense_mlp_ms": mlp_ms,
        "output_l2": float(np.linalg.norm(output_np)),
        "output_finite": bool(np.isfinite(output_np).all()),
        "block_residual_count": block_residual.shape[0],
    }


def run_window(
    token_id: int,
    cache: Path,
    last_layer: int,
    quantize_mode: str = "off",
    quantize_bits: int = 4,
    quantize_group_size: int = 64,
    quantize_scope: str = "mlp",
    top_k: int = 16,
    use_mla_latent: bool = False,
    prefetcher: ExpertPrefetcher | None = None,
    expert_cache: ExpertCache | None = None,
    clear_cache_interval: int = 0,
) -> dict:
    """Run the real token embedding through dense Layer 0 and MoE Layers 1..last_layer.

    Prints the same per-layer status lines main() has always printed. Returns
    the final hidden state and block_residual -- for callers that continue
    past this window, e.g. generate_token.py's LM-head exit path -- plus the
    per-layer records and Layer 0's timing/quantization info main()'s result
    JSON also needs. `prefetcher`, if given, is threaded into run_layer0 and
    every run_layer call so cross-layer expert prefetch (expert_prefetch.py)
    covers the whole window; default None reproduces the original behaviour
    unchanged. `expert_cache` (expert_cache.py), if given, is threaded into
    every run_layer call the same way (Layer 0 is dense and has no routed
    experts, so it never sees expert_cache); default None reproduces the
    original per-layer cold-read behaviour unchanged.
    """
    embedding_started = time.perf_counter()
    hidden = load_embedding(cache, token_id)
    embedding_load_ms = (time.perf_counter() - embedding_started) * 1000
    hidden, block_residual, _, layer0 = run_layer0(
        hidden,
        cache,
        quantize_mode=quantize_mode,
        quantize_bits=quantize_bits,
        quantize_group_size=quantize_group_size,
        quantize_scope=quantize_scope,
        prefetcher=prefetcher,
    )
    records = [layer0]
    print(
        f"token_id={token_id} embedding_load_ms={embedding_load_ms:.3f} "
        f"layer=0 attention_ms={layer0['attention_ms']:.2f} "
        f"dense_mlp_ms={layer0['dense_mlp_ms']:.2f} "
        f"finite={layer0['output_finite']}"
    )
    if clear_cache_interval == 1:
        mx.clear_cache()
    for layer in range(1, last_layer + 1):
        hidden, block_residual, _, record = run_layer(
            layer,
            hidden,
            block_residual,
            cache,
            top_k=top_k,
            use_mla_latent=use_mla_latent,
            prefetcher=prefetcher,
            total_layers=last_layer + 1,
            expert_cache=expert_cache,
        )
        records.append(record)
        print(
            f"layer={layer} attention={record['attention']} "
            f"experts={record['chosen_experts']} "
            f"attention_ms={record['attention_ms']:.2f} "
            f"moe_ms={record['moe_compute_ms']:.2f} "
            f"finite={record['output_finite']}"
        )
        if clear_cache_interval > 0 and layer % clear_cache_interval == 0:
            mx.clear_cache()
    return {
        "hidden": hidden,
        "block_residual": block_residual,
        "records": records,
        "embedding_load_ms": embedding_load_ms,
        "layer0": layer0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--last", type=int, default=9)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--quantize-mode",
        choices=("off", "affine", "mxfp4"),
        default="off",
        help="quantize Layer 0's dense weights before running the window "
        "(default: off, reproduces the original bf16 baseline)",
    )
    parser.add_argument(
        "--quantize-bits", type=int, choices=(2, 4, 8), default=4
    )
    parser.add_argument("--quantize-group-size", type=int, default=64)
    parser.add_argument(
        "--quantize-scope",
        choices=("mlp", "all"),
        default="mlp",
        help="mlp: quantize only Layer 0's gate/up/down_proj. "
        "all: also quantize Layer 0's self-attention projection weights "
        "(q/k/v/g/f_a/f_b/b/o_proj); conv1d and norm/bias vectors stay bf16.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=16,
        help="number of highest-weighted router experts to actually keep and "
        "compute per MoE layer (1-16, default 16 = every real-token, "
        "top-16 argpartition -- a true no-op). Below 16, the kept experts' "
        "router weights are renormalized to sum to what the full 16 summed "
        "to before the layer is computed with only those experts.",
    )
    parser.add_argument(
        "--mla-latent",
        action="store_true",
        help="use mla_latent.py's compressed-latent, matrix-absorbed MLA "
        "cache instead of the eager reconstructed KV cache. Default: off.",
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    started = time.perf_counter()
    window = run_window(
        args.token_id,
        args.cache,
        args.last,
        quantize_mode=args.quantize_mode,
        quantize_bits=args.quantize_bits,
        quantize_group_size=args.quantize_group_size,
        quantize_scope=args.quantize_scope,
        top_k=args.top_k,
        use_mla_latent=args.mla_latent,
    )
    records = window["records"]
    layer0 = window["layer0"]
    embedding_load_ms = window["embedding_load_ms"]
    result = {
        "scope": (
            "Official BOS embedding, dense Layer 0, and consecutive official "
            f"MoE Layers 1-{args.last}; single token with zero attention states"
        ),
        "token_id": args.token_id,
        "embedding_selective_read_bytes": 7168 * 2,
        "embedding_load_ms": embedding_load_ms,
        "quantization": layer0["quantization"],
        "top_k": args.top_k,
        "layers": records,
        "output_l2_by_layer": {
            str(record["layer"]): record["output_l2"] for record in records
        },
        "chosen_experts_by_layer": {
            str(record["layer"]): record["chosen_experts"]
            for record in records
            if "chosen_experts" in record
        },
        "wall_time_ms": (time.perf_counter() - started) * 1000,
        "all_finite": all(record["output_finite"] for record in records),
        "final_output_l2": records[-1]["output_l2"],
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
