#!/usr/bin/env python3
"""Run the K3 model exit path: final norm, LM-head projection, token selection.

Reuses benchmark_token_window.run_window() for the embedding -> dense Layer 0
-> MoE Layers 1..N path, then applies the exit path found in shard 94's real
header: a final Attention-Residual fold-in (`output_attn_res_norm`/
`output_attn_res_proj`), the final RMSNorm (`language_model.model.norm`), and
the `language_model.lm_head` projection to vocabulary logits.

`output_attn_res_norm`/`output_attn_res_proj` are not covered by any
reference modeling code available locally (no modeling_kimi_k3.py ships in
the cache). Their tensor names and shapes -- (hidden_size,) and
(1, hidden_size) -- exactly mirror every per-layer `self_attention_res_norm`/
`self_attention_res_proj` and `mlp_res_norm`/`mlp_res_proj` pair consumed by
kda.apply_attention_residual in benchmark_multilayer.run_layer, so this
applies the identical weighted mixture one final time, combining the last
executed layer's output with the saved Attention-Residual block prefix,
before the final norm. This is the best-evidenced hypothesis available from
tensor-name/shape analogy, not a confirmed reference match.

Running fewer than all 93 layers and then applying the LM head is a plumbing
test only. It does NOT produce a valid model prediction; the resulting
"token" is meaningless as language. Only a full 0-92 run sets
`valid_prediction: true`.
"""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from benchmark_multilayer import CACHE
from benchmark_token_window import BOS_TOKEN_ID, EMBEDDING_SHARD, run_window
from expert_cache import create_expert_cache
from expert_prefetch import ExpertPrefetcher
from k3_tokenizer import load_tokenizer
from kda import apply_attention_residual, rms_norm
from quantized_linear import linear as _quantized_linear
from safetensor_reader import get_shard


TOTAL_LAYERS = 93
VOCAB_SIZE = 163840
FINAL_NORM_NAME = "language_model.model.norm.weight"
OUTPUT_RES_NORM_NAME = "language_model.model.output_attn_res_norm.weight"
OUTPUT_RES_PROJ_NAME = "language_model.model.output_attn_res_proj.weight"
LM_HEAD_NAME = "language_model.lm_head.weight"
TOP_N = 10


def max_available_layer(cache: Path, total_layers: int = TOTAL_LAYERS) -> int:
    """Highest layer index whose shard (layer N lives in shard N+1) is fully
    present on disk. -1 if even shard 1 (layer 0) is missing.

    A shard counts as present only if the final, non-".part" file exists --
    the live downloader renames ".part" to the real filename on completion,
    so a ".part" file is never read as if it were finished data.
    """
    if not (cache / "model-00001-of-000096.safetensors").exists():
        return -1
    layer = 0
    while layer + 1 < total_layers:
        candidate = cache / f"model-{layer + 2:05d}-of-000096.safetensors"
        if not candidate.exists():
            break
        layer += 1
    return layer


@lru_cache(maxsize=None)
def load_exit_bundle(shard: SafeTensorShard) -> tuple:
    return (
        load_bf16(shard, FINAL_NORM_NAME),
        load_bf16(shard, OUTPUT_RES_NORM_NAME),
        load_bf16(shard, OUTPUT_RES_PROJ_NAME),
        load_bf16(shard, LM_HEAD_NAME),
    )


def apply_exit_path(
    hidden: mx.array,
    block_residual: mx.array,
    cache: Path,
    *,
    synchronize_norm: bool = True,
    cache_weight_bundle: bool = False,
) -> tuple[mx.array, dict]:
    """Final Attention-Residual fold-in, final RMSNorm, and LM-head projection."""
    # get_shard(): see safetensor_reader.py -- memoizes the shard by path so
    # its header (static for the process lifetime) is parsed once, not once
    # per token. Also collapses this with load_embedding's separate open of
    # the same EMBEDDING_SHARD file into a single shared shard object.
    shard = get_shard(cache / EMBEDDING_SHARD)
    load_started = time.perf_counter()
    if cache_weight_bundle:
        final_norm, output_res_norm, output_res_proj, lm_head = load_exit_bundle(shard)
    else:
        final_norm = load_bf16(shard, FINAL_NORM_NAME)
        output_res_norm = load_bf16(shard, OUTPUT_RES_NORM_NAME)
        output_res_proj = load_bf16(shard, OUTPUT_RES_PROJ_NAME)
        lm_head = load_bf16(shard, LM_HEAD_NAME)
    weight_load_ms = (time.perf_counter() - load_started) * 1000

    mix_started = time.perf_counter()
    mixed = hidden
    if block_residual.shape[0]:
        mixed = apply_attention_residual(
            hidden, block_residual, output_res_proj, output_res_norm
        )
    normed = rms_norm(mixed, final_norm)
    if synchronize_norm:
        mx.eval(normed)
    mix_ms = (time.perf_counter() - mix_started) * 1000

    project_started = time.perf_counter()
    if isinstance(lm_head, tuple):
        # Resident quantized weight: (quantized, scales, biases, bits,
        # group_size, mode) -- see resident_weights.py/quantized_linear.py.
        # normed @ lm_head.T (quantized_linear.linear's convention) computes
        # the exact same dot products as lm_head @ normed below, just with
        # the operand order flipped, so this is mathematically equivalent.
        # Empirically verified (not assumed): mx.quantized_matmul in affine
        # mode DOES accept a float32 activation here (relative_l2 ~0.0016
        # against a dequantized reference on a synthetic weight of this
        # shape/mode) -- see task validation notes.
        logits = _quantized_linear(normed.astype(mx.float32), lm_head)
    else:
        logits = mx.matmul(lm_head.astype(mx.float32), normed.astype(mx.float32))
    mx.eval(logits)
    project_ms = (time.perf_counter() - project_started) * 1000

    logits_np = np.asarray(logits)
    # lm_head may be a resident quantized (quantized, scales, biases, bits,
    # group_size, mode) tuple rather than a plain mx.array -- report the
    # packed quantized array's shape (NOT the same as the original dense
    # weight's shape: mx.quantize packs multiple elements per int32) in
    # that case, tagged as such.
    if isinstance(lm_head, tuple):
        lm_head_shape = list(lm_head[0].shape)
        lm_head_dtype = f"quantized_packed({lm_head[3]}-bit {lm_head[5]}, group_size={lm_head[4]})"
    else:
        lm_head_shape = list(lm_head.shape)
        lm_head_dtype = "BF16"
    return logits, {
        "final_norm_name": FINAL_NORM_NAME,
        "final_norm_shape": list(final_norm.shape),
        "output_attn_res_norm_name": OUTPUT_RES_NORM_NAME,
        "output_attn_res_norm_shape": list(output_res_norm.shape),
        "output_attn_res_proj_name": OUTPUT_RES_PROJ_NAME,
        "output_attn_res_proj_shape": list(output_res_proj.shape),
        "lm_head_name": LM_HEAD_NAME,
        "lm_head_shape": lm_head_shape,
        "lm_head_dtype": lm_head_dtype,
        "lm_head_tied_to_embedding": False,
        "block_residual_entries_folded_in": int(block_residual.shape[0]),
        "weight_load_ms": weight_load_ms,
        "attention_residual_fold_and_norm_ms": mix_ms,
        "lm_head_project_ms": project_ms,
        "final_hidden_l2": float(np.linalg.norm(np.asarray(normed))),
        "logits_length": int(logits_np.shape[0]),
        "logits_finite": bool(np.isfinite(logits_np).all()),
    }


def top_n_order_exact(values: np.ndarray, n: int) -> np.ndarray:
    """Match full descending argsort, using a partial selection when tie-free."""
    if n <= 0:
        return np.empty((0,), dtype=np.intp)
    if n >= values.size:
        return np.argsort(-values)
    selected = np.argpartition(values, -n)[-n:]
    selected_values = values[selected]
    threshold = selected_values.min()
    # np.argsort's ordering among equal values is intentionally unspecified.
    # Fall back to the exact historical operation whenever a tie could affect
    # membership or ordering, preserving behavior for every input.
    if (
        np.unique(selected_values).size != selected_values.size
        or np.count_nonzero(values == threshold) != 1
    ):
        return np.argsort(-values)[:n]
    return selected[np.argsort(-selected_values)]


def top_candidates(logits: mx.array, tokenizer, n: int = TOP_N) -> list[dict]:
    logits_np = np.asarray(logits).astype(np.float64)
    order = top_n_order_exact(logits_np, n)
    exponentials = logits_np - logits_np.max()
    np.exp(exponentials, out=exponentials)
    denominator = exponentials.sum()
    candidate_probabilities = exponentials[order] / denominator
    candidates = []
    for candidate_index, token_id in enumerate(order):
        token_id = int(token_id)
        try:
            text = tokenizer.decode([token_id])
        except Exception as exc:
            text = f"<decode_error: {exc}>"
        candidates.append(
            {
                "token_id": token_id,
                "logit": float(logits_np[token_id]),
                "probability": float(candidate_probabilities[candidate_index]),
                "text": text,
            }
        )
    return candidates


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument(
        "--last-layer",
        type=int,
        default=None,
        help="highest transformer layer index to execute (0-92); default: "
        "auto-detect the deepest layer whose shard is fully downloaded",
    )
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--quantize-mode", choices=("off", "affine", "mxfp4"), default="off"
    )
    parser.add_argument("--quantize-bits", type=int, choices=(2, 4, 8), default=4)
    parser.add_argument("--quantize-group-size", type=int, default=64)
    parser.add_argument("--quantize-scope", choices=("mlp", "all"), default="mlp")
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument(
        "--resident-weights",
        action="store_true",
        help="keep non-expert weights resident (quantized to affine 8-bit "
        "group_size=64 on first use) for the life of the process instead of "
        "re-reading them from disk on every layer/token. Default: off, "
        "reproduces the original per-token-cold-read behaviour unchanged. "
        "See resident_weights.py.",
    )
    parser.add_argument(
        "--max-resident-gib",
        type=float,
        default=70.0,
        help="abort cleanly if resident weight memory would exceed this "
        "many GiB (only used with --resident-weights)",
    )
    parser.add_argument(
        "--mla-latent",
        action="store_true",
        help="use mla_latent.py's compressed-latent, matrix-absorbed MLA "
        "cache (mla_latent_absorbed_step) for every MLA attention layer "
        "instead of the eager reconstructed KV cache (mla.mla_step). "
        "Validated ~56x smaller cache and ~40% faster per token with "
        "~3.3e-4 relative L2 error vs the eager path (see mla_latent.py). "
        "Default: off, so existing results stay bit-for-bit reproducible.",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="cross-layer expert prefetch (expert_prefetch.py): predict "
        "each layer's top --prefetch-topk experts from the PREVIOUS layer's "
        "post-attention hidden state and this layer's real router gate, and "
        "background-read their packed bytes while the previous layer's own "
        "routing/expert-load/compute runs, so the read has that whole "
        "window to hide behind. Bit-identical to prefetch off: this changes "
        "only WHEN expert bytes are read from disk, never what is computed. "
        "Default: off, so existing results stay bit-for-bit reproducible.",
    )
    parser.add_argument(
        "--prefetch-topk",
        type=int,
        default=16,
        help="number of experts to over-fetch per predicted layer (16=no "
        "over-fetch beyond the real top-16 selection size; higher trades "
        "wasted prefetched bytes for prediction recall)",
    )
    parser.add_argument(
        "--expert-cache",
        action="store_true",
        help="cache LIVE mx.array routed-expert arrays across layers (and, "
        "if this process runs more than one token, across tokens too) -- "
        "see expert_cache.py. A hit skips the disk read, NumPy copy, AND "
        "mx.array construction entirely. Bit-identical to expert-cache off: "
        "this changes only WHERE an expert's arrays come from, never what "
        "is computed. Default: off, so existing results stay bit-for-bit "
        "reproducible.",
    )
    parser.add_argument(
        "--expert-cache-gib",
        type=float,
        default=8.0,
        help="expert cache capacity in GiB (interchangeable with "
        "--expert-cache-experts-per-layer at exactly 16.734375 MiB/expert; "
        "only used with --expert-cache; ignored if "
        "--expert-cache-experts-per-layer is also given)",
    )
    parser.add_argument(
        "--expert-cache-experts-per-layer",
        type=float,
        default=None,
        help="expert cache capacity in experts held per MoE layer on "
        "average, instead of --expert-cache-gib (mutually exclusive)",
    )
    parser.add_argument(
        "--expert-cache-policy",
        choices=("lru", "heuristic", "layer_heuristic"),
        default="lru",
        help="eviction policy: lru (plain least-recently-used) or heuristic "
        "(recency+frequency+depth-bias, biased to protect later-layer and "
        "high-route-weight experts -- see expert_cache.py). Only used with "
        "--expert-cache.",
    )
    args = parser.parse_args()

    if args.resident_weights:
        from resident_weights import DEFAULT_BITS, DEFAULT_GROUP_SIZE, ResidentWeightCache, install_residency_patches

        resident_cache = ResidentWeightCache(
            group_size=DEFAULT_GROUP_SIZE,
            bits=DEFAULT_BITS,
            max_resident_bytes=int(args.max_resident_gib * 2**30),
        )
        install_residency_patches(resident_cache)

    available = max_available_layer(args.cache)
    if available < 0:
        raise SystemExit(f"layer 0 shard missing under {args.cache}; cannot run")
    if args.last_layer is None:
        last_layer = available
    elif args.last_layer > available:
        print(
            f"WARNING: --last-layer {args.last_layer} exceeds {available} "
            "(highest layer with a complete local shard); clamping to "
            f"{available}"
        )
        last_layer = available
    else:
        last_layer = args.last_layer
    full_depth = last_layer == TOTAL_LAYERS - 1

    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    started = time.perf_counter()

    prefetcher = (
        ExpertPrefetcher(args.cache, topk=args.prefetch_topk) if args.prefetch else None
    )
    expert_cache = create_expert_cache(
        args.expert_cache,
        capacity_gib=(
            args.expert_cache_gib
            if args.expert_cache_experts_per_layer is None
            else None
        ),
        capacity_experts_per_layer=args.expert_cache_experts_per_layer,
        policy=args.expert_cache_policy,
        total_layers=last_layer + 1,
    )
    window = run_window(
        args.token_id,
        args.cache,
        last_layer,
        quantize_mode=args.quantize_mode,
        quantize_bits=args.quantize_bits,
        quantize_group_size=args.quantize_group_size,
        quantize_scope=args.quantize_scope,
        top_k=args.top_k,
        use_mla_latent=args.mla_latent,
        prefetcher=prefetcher,
        expert_cache=expert_cache,
    )
    logits, exit_info = apply_exit_path(
        window["hidden"], window["block_residual"], args.cache
    )
    if prefetcher is not None:
        prefetcher.shutdown()

    tokenizer = load_tokenizer(args.cache)
    candidates = top_candidates(logits, tokenizer, TOP_N)

    wall_time_ms = (time.perf_counter() - started) * 1000
    mx.clear_cache()

    if full_depth:
        note = "Full 93-layer forward pass executed; this is a valid model prediction."
    else:
        note = (
            f"TRUNCATED RUN: only layers 0-{last_layer} of {TOTAL_LAYERS - 1} were "
            "executed. Applying the LM head after a truncated forward pass is a "
            "PLUMBING TEST ONLY -- the resulting top tokens are NOT a valid model "
            "prediction and are meaningless as language. valid_prediction=false."
        )
    print(note)
    for rank, candidate in enumerate(candidates):
        print(
            f"  #{rank + 1} token_id={candidate['token_id']:6d} "
            f"logit={candidate['logit']:.4f} "
            f"p={candidate['probability']:.6f} "
            f"text={candidate['text']!r}"
        )

    result = {
        "note": note,
        "valid_prediction": full_depth,
        "full_depth": full_depth,
        "token_id_in": args.token_id,
        "layers_executed": last_layer + 1,
        "last_layer_executed": last_layer,
        "total_layers": TOTAL_LAYERS,
        "quantization": window["layer0"]["quantization"],
        "top_k": args.top_k,
        "mla_latent_enabled": args.mla_latent,
        "exit_path": exit_info,
        "vocab_size": VOCAB_SIZE,
        "top_candidates": candidates,
        "final_hidden_l2": window["records"][-1]["output_l2"],
        "wall_time_ms": wall_time_ms,
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
        "resident_weights": (
            {"enabled": True, "max_resident_gib": args.max_resident_gib, **resident_cache.stats}
            if args.resident_weights
            else {"enabled": False}
        ),
        "prefetch": (
            {"enabled": True, **prefetcher.summary()}
            if prefetcher is not None
            else {"enabled": False}
        ),
        "expert_cache": (
            {"enabled": True, **expert_cache.summary()}
            if expert_cache is not None
            else {"enabled": False}
        ),
    }
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
