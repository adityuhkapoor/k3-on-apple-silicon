#!/usr/bin/env python3
"""Measure the CURRENT steady-state K3 token's per-operation time breakdown.

WHY THIS SCRIPT EXISTS (superseding profile_token_path.py's "profile" mode):
profile_token_path.py's `--mode profile` always calls
`benchmark_token_window.run_window(..., quantize_mode="off", ...)` with NO
resident-weight patching installed, so it measures the OLD cold-read path
where every non-expert weight is re-read from disk on every layer of every
token (the 72-80s / 15.3s regime). It also has its own module-local
`load_bf16` override that forces a fresh disk read for the LM head
specifically, so even if residency were installed elsewhere, the exit path
would still bypass it. Neither reflects the current path:
  1. Non-expert weights are quantized to affine 8-bit group-64 and kept
     resident (resident_weights.py) -- read from disk once, then served from
     a GPU-resident dict for the rest of the process.
  2. Matmuls against those resident weights call mx.quantized_matmul directly
     (quantized_linear.py) -- no dequantize round-trip.
This script installs the real residency patches (resident_weights.py) and
instruments the REAL call path (benchmark_multilayer.run_layer /
benchmark_token_window.run_layer0 / generate_token.apply_exit_path), so
every timer reflects what actually executes today.

METHOD:
  Token 1 (any seed token, e.g. BOS): run uninstrumented. This is the COLD
  pass -- every resident weight is read from disk and quantized for the
  first time (~100s). Its own timing is reported separately and EXCLUDED
  from the steady-state breakdown, per the task's requirement.

  Token S ("steady state token") = the top-1 token predicted by token 1 --
  i.e. the token a real greedy-decode would actually produce next, so the
  router's expert selection reflects genuine autoregressive continuation
  rather than an artificially repeated input. Run three times:
    Pass A: UNINSTRUMENTED (resident_weights.run_full_pass), first touch
            of token S's specific weights/experts this process.
    Pass B: INSTRUMENTED (this file's instrumented_run_layer /
            instrumented_run_layer0 / instrumented_exit_path) -- the
            reported categorized breakdown. Same token S, so its resident
            weights are cache-hits and most of its routed experts are
            already OS-page-cache-warm from Pass A.
    Pass C: UNINSTRUMENTED again, same token S. By now everything Pass B
            touched is warm on equal footing with Pass B (both ran after
            Pass A). Comparing B vs C isolates the cost of this script's
            extra mx.eval() boundaries (instrumentation perturbation)
            without conflating it with cache-warmth differences. Comparing
            A vs C (both uninstrumented, same timer) bounds the cold-vs-warm
            swing on the SSD read timer specifically.

  A dedicated micro-probe (cold_vs_warm_expert_probe) additionally times a
  genuinely-never-touched expert's first read against an immediate re-read
  of the identical bytes, at a handful of layers spread across the depth --
  this isolates disk-vs-page-cache latency directly, independent of any
  cross-token routing overlap noise in A/B/C.

Every instrumented timer wraps the exact same function calls already used
by the unmodified benchmark_multilayer.run_layer / benchmark_token_window.
run_layer0 / generate_token.apply_exit_path (choose_experts,
sort_and_truncate_route, load_packed_expert, routed_experts,
quantized_linear.linear, kda_step, mla_step, apply_attention_residual,
rms_norm) in the identical order -- this file only adds perf_counter/mx.eval
boundaries to split existing combined timers into finer categories. No
model numerics change.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import benchmark_multilayer
import benchmark_token_window
import generate_token
import resident_weights
from benchmark_layer1_packed import choose_experts
from benchmark_moe_packed import load_packed_expert, routed_experts
from benchmark_multilayer import CACHE, sort_and_truncate_route
from benchmark_packed_expert import situ
from benchmark_token_window import BOS_TOKEN_ID, EMBEDDING_SHARD, load_embedding
from generate_token import (
    FINAL_NORM_NAME,
    LM_HEAD_NAME,
    OUTPUT_RES_NORM_NAME,
    OUTPUT_RES_PROJ_NAME,
    TOP_N,
    TOTAL_LAYERS,
    max_available_layer,
    top_candidates,
)
from k3_tokenizer import load_tokenizer
from kda import KDAState, apply_attention_residual, kda_step, rms_norm
from mla import MLAState, mla_step
from quantized_linear import linear as _quantized_linear
from resident_weights import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    DEFAULT_MAX_RESIDENT_GIB,
    ResidentWeightCache,
    ResidentMemoryError,
    install_residency_patches,
)
from safetensor_reader import get_shard


GIB = 2**30
ATTN_RES_BLOCK_SIZE = 12  # mirrors benchmark_multilayer.ATTN_RES_BLOCK_SIZE
TOTAL_EXPERTS_PER_LAYER = 896  # analyze_expert_working_set.TOTAL_EXPERTS_PER_LAYER
NUM_PROBE_LAYERS = 6


# ---------------------------------------------------------------------------
# Instrumented layer 0 (dense) -- mirrors benchmark_token_window.run_layer0
# but with extra mx.eval() boundaries splitting pre/post-attention norm+
# residual mixing out from the attention timer, so that time buckets into
# "residual/norm/other" instead of silently hiding inside attention_ms.
# ---------------------------------------------------------------------------


def instrumented_run_layer0(hidden: mx.array, cache_dir: Path) -> tuple:
    # get_shard(): see safetensor_reader.py -- was `SafeTensorShard(...)`,
    # re-parsing this shard's header every call; memoized so it is parsed
    # once per process. Mirrors the same fix applied to the real hot path
    # (benchmark_token_window.run_layer0) so this script's own measurements
    # do not still contain the fixed cost.
    shard = get_shard(cache_dir / benchmark_token_window.LAYER0_SHARD)
    prefix = "language_model.model.layers.0"

    load_started = time.perf_counter()
    kind, attention = benchmark_multilayer.load_attention(shard, prefix)
    if kind != "kda":
        raise ValueError(f"expected Layer 0 KDA, found {kind}")
    names = {
        "input_norm": f"{prefix}.input_layernorm.weight",
        "post_norm": f"{prefix}.post_attention_layernorm.weight",
        "mlp_res_norm": f"{prefix}.mlp_res_norm.weight",
        "mlp_res_proj": f"{prefix}.mlp_res_proj.weight",
        "gate": f"{prefix}.mlp.gate_proj.weight",
        "up": f"{prefix}.mlp.up_proj.weight",
        "down": f"{prefix}.mlp.down_proj.weight",
    }
    weights = {key: benchmark_multilayer.load_bf16(shard, name) for key, name in names.items()}
    nonexpert_load_ms = (time.perf_counter() - load_started) * 1000

    block_residual = hidden[None, :]
    pre_started = time.perf_counter()
    attention_input = rms_norm(hidden, weights["input_norm"])
    mx.eval(attention_input)
    pre_attn_norm_ms = (time.perf_counter() - pre_started) * 1000

    attention_started = time.perf_counter()
    state = KDAState.zeros()
    attention_output, next_state = kda_step(attention_input, attention, state)
    mx.eval(attention_output, next_state.recurrent)
    attention_ms = (time.perf_counter() - attention_started) * 1000
    prefix_sum = attention_output

    post_started = time.perf_counter()
    mlp_input = apply_attention_residual(
        prefix_sum, block_residual, weights["mlp_res_proj"], weights["mlp_res_norm"]
    )
    mlp_input = rms_norm(mlp_input, weights["post_norm"])
    mx.eval(mlp_input)
    post_attn_norm_ms = (time.perf_counter() - post_started) * 1000

    mlp_started = time.perf_counter()
    gate = _quantized_linear(mlp_input, weights["gate"])
    up = _quantized_linear(mlp_input, weights["up"])
    mlp_output = _quantized_linear(situ(gate, up), weights["down"])
    output = prefix_sum + mlp_output
    mx.eval(output, block_residual)
    dense_mlp_ms = (time.perf_counter() - mlp_started) * 1000

    output_np = np.asarray(output)
    return output, block_residual, next_state, {
        "layer": 0,
        "attention": "kda",
        "nonexpert_load_ms": nonexpert_load_ms,
        "pre_attn_norm_ms": pre_attn_norm_ms,
        "attention_ms": attention_ms,
        "post_attn_norm_ms": post_attn_norm_ms,
        "dense_mlp_ms": dense_mlp_ms,
        "output_l2": float(np.linalg.norm(output_np)),
        "output_finite": bool(np.isfinite(output_np).all()),
        "block_residual_count": block_residual.shape[0],
    }


# ---------------------------------------------------------------------------
# Instrumented MoE layer -- mirrors benchmark_multilayer.run_layer exactly
# (same functions, same order) but splits the single moe_compute_ms timer
# into down-project / packed-MXFP4-expert-kernel / norm+up-project /
# shared-expert-compute, and splits out pre/post-attention norm+residual
# mixing, so every actionable category in the task has its own real timer
# instead of being folded into a coarser one.
# ---------------------------------------------------------------------------


def instrumented_run_layer(
    layer: int,
    hidden: mx.array,
    block_residual: mx.array,
    cache_dir: Path,
    top_k: int = 16,
) -> tuple:
    path = cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"
    # get_shard(): see safetensor_reader.py -- was `SafeTensorShard(path)`,
    # re-parsing this shard's ~5,400-tensor header (~5.3ms measured warm) on
    # every layer of every token even though it never changes. This call sat
    # BEFORE load_started below, so its cost was entirely invisible to this
    # script's own categorized breakdown -- it was exactly the kind of "time
    # inside functions the current instrumentation does not wrap" the task
    # asked to find, and across 92 MoE layers it accounted for the large
    # majority of the measured z_unattributed_ms bucket.
    shard = get_shard(path)
    prefix_name = f"language_model.model.layers.{layer}"
    block = f"{prefix_name}.block_sparse_moe"

    load_started = time.perf_counter()
    attention_kind, attention = benchmark_multilayer.load_attention(shard, prefix_name)
    static_names = {
        "input_norm": f"{prefix_name}.input_layernorm.weight",
        "post_norm": f"{prefix_name}.post_attention_layernorm.weight",
        "attn_res_norm": f"{prefix_name}.self_attention_res_norm.weight",
        "attn_res_proj": f"{prefix_name}.self_attention_res_proj.weight",
        "mlp_res_norm": f"{prefix_name}.mlp_res_norm.weight",
        "mlp_res_proj": f"{prefix_name}.mlp_res_proj.weight",
        "gate": f"{block}.gate.weight",
        "routed_down": f"{block}.routed_expert_down_proj.weight",
        "routed_up": f"{block}.routed_expert_up_proj.weight",
        "routed_norm": f"{block}.routed_expert_norm.weight",
        "shared_gate": f"{block}.shared_experts.gate_proj.weight",
        "shared_up": f"{block}.shared_experts.up_proj.weight",
        "shared_down": f"{block}.shared_experts.down_proj.weight",
    }
    static = {
        key: benchmark_multilayer.load_bf16(shard, name) for key, name in static_names.items()
    }
    correction = mx.array(
        shard.numpy(f"{block}.gate.e_score_correction_bias"), dtype=mx.float32
    )
    mx.eval(correction)
    nonexpert_load_ms = (time.perf_counter() - load_started) * 1000

    prefix_sum: mx.array | None = hidden
    attention_input = hidden
    pre_started = time.perf_counter()
    if block_residual.shape[0]:
        attention_input = apply_attention_residual(
            hidden, block_residual, static["attn_res_proj"], static["attn_res_norm"]
        )
    if layer % ATTN_RES_BLOCK_SIZE == 0:
        block_residual = mx.concatenate((block_residual, hidden[None, :]), axis=0)
        prefix_sum = None
    attention_input = rms_norm(attention_input, static["input_norm"])
    mx.eval(attention_input)
    pre_attn_norm_ms = (time.perf_counter() - pre_started) * 1000

    attention_started = time.perf_counter()
    if attention_kind == "kda":
        state = KDAState.zeros()
        attention_output, _next_state = kda_step(attention_input, attention, state)
    else:
        state = MLAState.empty()
        attention_output, _next_state = mla_step(attention_input, attention, state)
    mx.eval(attention_output)
    attention_ms = (time.perf_counter() - attention_started) * 1000
    prefix_sum = attention_output if prefix_sum is None else prefix_sum + attention_output

    post_started = time.perf_counter()
    moe_input = apply_attention_residual(
        prefix_sum, block_residual, static["mlp_res_proj"], static["mlp_res_norm"]
    )
    moe_input = rms_norm(moe_input, static["post_norm"])
    mx.eval(moe_input)
    post_attn_norm_ms = (time.perf_counter() - post_started) * 1000

    route_started = time.perf_counter()
    chosen, route_weights = choose_experts(moe_input, static["gate"], correction)
    (
        chosen_sorted,
        route_weights_sorted,
        effective_top_k,
        compute_ids,
        compute_weights,
    ) = sort_and_truncate_route(chosen, route_weights, top_k)
    router_ms = (time.perf_counter() - route_started) * 1000

    expert_read_started = time.perf_counter()
    expert_prefix = f"{block}.experts"
    experts = [
        load_packed_expert(shard, int(expert), expert_prefix) for expert in compute_ids
    ]
    expert_read_ms = (time.perf_counter() - expert_read_started) * 1000

    moe_input_2d = moe_input[None, :]

    down_started = time.perf_counter()
    latent = _quantized_linear(moe_input_2d, static["routed_down"])[0]
    mx.eval(latent)
    down_project_ms = (time.perf_counter() - down_started) * 1000

    expert_compute_started = time.perf_counter()
    routed_sum = routed_experts(latent, experts, compute_weights)
    mx.eval(routed_sum)
    expert_compute_ms = (time.perf_counter() - expert_compute_started) * 1000

    norm_up_started = time.perf_counter()
    variance = mx.mean(routed_sum**2, keepdims=True)
    routed = routed_sum * mx.rsqrt(variance + 1e-5) * static["routed_norm"]
    routed = _quantized_linear(routed, static["routed_up"])
    mx.eval(routed)
    norm_up_ms = (time.perf_counter() - norm_up_started) * 1000

    shared_started = time.perf_counter()
    shared = _quantized_linear(
        situ(
            _quantized_linear(moe_input_2d, static["shared_gate"]),
            _quantized_linear(moe_input_2d, static["shared_up"]),
        ),
        static["shared_down"],
    )
    mx.eval(shared)
    shared_compute_ms = (time.perf_counter() - shared_started) * 1000

    combine_started = time.perf_counter()
    moe_output = routed + shared[0]
    output = prefix_sum + moe_output
    mx.eval(output, block_residual)
    combine_ms = (time.perf_counter() - combine_started) * 1000

    output_np = np.asarray(output)
    return output, block_residual, {
        "layer": layer,
        "attention": attention_kind,
        "chosen_experts": chosen_sorted.tolist(),
        "route_weights": route_weights_sorted.tolist(),
        "top_k": effective_top_k,
        "nonexpert_load_ms": nonexpert_load_ms,
        "pre_attn_norm_ms": pre_attn_norm_ms,
        "attention_ms": attention_ms,
        "post_attn_norm_ms": post_attn_norm_ms,
        "router_ms": router_ms,
        "expert_read_ms": expert_read_ms,
        "down_project_ms": down_project_ms,
        "expert_compute_ms": expert_compute_ms,
        "norm_up_ms": norm_up_ms,
        "shared_compute_ms": shared_compute_ms,
        "combine_ms": combine_ms,
        "output_l2": float(np.linalg.norm(output_np)),
        "output_finite": bool(np.isfinite(output_np).all()),
        "block_residual_count": block_residual.shape[0],
    }


def instrumented_exit_path(hidden: mx.array, block_residual: mx.array, cache_dir: Path) -> tuple:
    """Same computation as generate_token.apply_exit_path, but with the LM
    head's weight-cache-lookup timed separately from its projection matmul,
    and using generate_token.load_bf16 BY MODULE ATTRIBUTE (not a shadowing
    local def, unlike profile_token_path.py's version) so it actually goes
    through whatever install_residency_patches bound at call time.
    """
    # get_shard(): see safetensor_reader.py -- memoized shard cache.
    shard = get_shard(cache_dir / EMBEDDING_SHARD)

    nonexpert_started = time.perf_counter()
    final_norm = generate_token.load_bf16(shard, FINAL_NORM_NAME)
    output_res_norm = generate_token.load_bf16(shard, OUTPUT_RES_NORM_NAME)
    output_res_proj = generate_token.load_bf16(shard, OUTPUT_RES_PROJ_NAME)
    nonexpert_weight_load_ms = (time.perf_counter() - nonexpert_started) * 1000

    lm_head_load_started = time.perf_counter()
    lm_head = generate_token.load_bf16(shard, LM_HEAD_NAME)
    lm_head_load_ms = (time.perf_counter() - lm_head_load_started) * 1000

    mix_started = time.perf_counter()
    mixed = hidden
    if block_residual.shape[0]:
        mixed = apply_attention_residual(
            hidden, block_residual, output_res_proj, output_res_norm
        )
    normed = rms_norm(mixed, final_norm)
    mx.eval(normed)
    mix_ms = (time.perf_counter() - mix_started) * 1000

    project_started = time.perf_counter()
    if isinstance(lm_head, tuple):
        logits = _quantized_linear(normed.astype(mx.float32), lm_head)
    else:
        logits = mx.matmul(lm_head.astype(mx.float32), normed.astype(mx.float32))
    mx.eval(logits)
    project_ms = (time.perf_counter() - project_started) * 1000

    return logits, {
        "nonexpert_weight_load_ms": nonexpert_weight_load_ms,
        "lm_head_load_ms": lm_head_load_ms,
        "attention_residual_fold_and_norm_ms": mix_ms,
        "lm_head_project_ms": project_ms,
    }


def run_full_pass_instrumented(token_id: int, cache_dir: Path, top_k: int) -> dict:
    started = time.perf_counter()
    embedding_started = time.perf_counter()
    hidden = load_embedding(cache_dir, token_id)
    embedding_load_ms = (time.perf_counter() - embedding_started) * 1000

    hidden, block_residual, _next_state, layer0_record = instrumented_run_layer0(
        hidden, cache_dir
    )
    records = [layer0_record]
    for layer in range(1, TOTAL_LAYERS):
        hidden, block_residual, record = instrumented_run_layer(
            layer, hidden, block_residual, cache_dir, top_k=top_k
        )
        records.append(record)
        mx.clear_cache()

    logits, exit_info = instrumented_exit_path(hidden, block_residual, cache_dir)
    wall_ms = (time.perf_counter() - started) * 1000
    return {
        "wall_time_ms": wall_ms,
        "embedding_load_ms": embedding_load_ms,
        "records": records,
        "logits": logits,
        "exit_info": exit_info,
        "active_memory_gib": mx.get_active_memory() / GIB,
        "peak_memory_gib": mx.get_peak_memory() / GIB,
    }


# ---------------------------------------------------------------------------
# Cold-vs-warm expert-read micro probe: pick experts genuinely never touched
# by this process (not selected by token 1's or token S's routing at that
# layer), time their first read, then immediately re-read the identical
# bytes. First read: real SSD I/O (this process's first touch of those
# bytes). Second read: guaranteed OS page-cache hit. This isolates disk-vs-
# cache latency independent of any cross-token expert-selection overlap.
# ---------------------------------------------------------------------------


def cold_vs_warm_expert_probe(
    cache_dir: Path,
    excluded_experts_by_layer: dict[int, set[int]],
    num_probe_layers: int = NUM_PROBE_LAYERS,
) -> dict:
    probe_layers = sorted(
        set(int(x) for x in np.linspace(1, TOTAL_LAYERS - 1, num_probe_layers))
    )
    details = []
    for layer in probe_layers:
        path = cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"
        # get_shard(): reuses the same cached shard object the main
        # instrumented pass already opened for this layer (if any) -- only
        # affects WHEN the header is parsed, not the pread-based cold/warm
        # byte-read timings this probe measures.
        shard = get_shard(path)
        prefix_name = f"language_model.model.layers.{layer}"
        expert_prefix = f"{prefix_name}.block_sparse_moe.experts"
        excluded = excluded_experts_by_layer.get(layer, set())
        candidate = next(
            e for e in range(TOTAL_EXPERTS_PER_LAYER) if e not in excluded
        )
        cold_started = time.perf_counter()
        load_packed_expert(shard, candidate, expert_prefix)
        cold_ms = (time.perf_counter() - cold_started) * 1000
        warm_started = time.perf_counter()
        load_packed_expert(shard, candidate, expert_prefix)
        warm_ms = (time.perf_counter() - warm_started) * 1000
        details.append(
            {"layer": layer, "expert": candidate, "cold_first_read_ms": cold_ms, "warm_reread_ms": warm_ms}
        )
    cold_values = [d["cold_first_read_ms"] for d in details]
    warm_values = [d["warm_reread_ms"] for d in details]
    return {
        "note": (
            "Each row: FIRST read this whole process has ever done of that "
            "specific (layer, expert) -- genuinely cold w.r.t. this process's "
            "OS page-cache footprint -- versus an IMMEDIATE re-read of the "
            "identical bytes (guaranteed page-cache warm). Experts were "
            "chosen to exclude anything token 1 or token S's real router "
            "selected at that layer, so this is not reachable by routing "
            "overlap in the A/B/C passes above."
        ),
        "probe_layers": probe_layers,
        "details": details,
        "median_cold_first_read_ms": float(np.median(cold_values)),
        "median_warm_reread_ms": float(np.median(warm_values)),
        "cold_over_warm_ratio": (
            float(np.median(cold_values) / np.median(warm_values))
            if np.median(warm_values) > 0
            else None
        ),
    }


def chosen_experts_by_layer(records: list[dict]) -> dict[int, set[int]]:
    return {
        r["layer"]: set(r["chosen_experts"])
        for r in records
        if "chosen_experts" in r
    }


# ---------------------------------------------------------------------------
# Category aggregation over an instrumented pass's per-layer records.
# ---------------------------------------------------------------------------


def summarize_categories(passB: dict) -> dict:
    records = passB["records"]
    layer0 = records[0]
    moe_layers = records[1:]
    wall_time_ms = passB["wall_time_ms"]
    exit_info = passB["exit_info"]

    embedding_ms = passB["embedding_load_ms"]

    weight_cache_lookup_ms = (
        layer0["nonexpert_load_ms"]
        + sum(r["nonexpert_load_ms"] for r in moe_layers)
        + exit_info["nonexpert_weight_load_ms"]
        + exit_info["lm_head_load_ms"]
    )

    residual_norm_other_ms = (
        layer0["pre_attn_norm_ms"]
        + layer0["post_attn_norm_ms"]
        + sum(r["pre_attn_norm_ms"] for r in moe_layers)
        + sum(r["post_attn_norm_ms"] for r in moe_layers)
        + sum(r["combine_ms"] for r in moe_layers)
        + exit_info["attention_residual_fold_and_norm_ms"]
    )

    attention_kda_ms = sum(r["attention_ms"] for r in records if r["attention"] == "kda")
    attention_mla_ms = sum(r["attention_ms"] for r in records if r["attention"] == "mla")
    kda_layer_count = sum(1 for r in records if r["attention"] == "kda")
    mla_layer_count = sum(1 for r in records if r["attention"] == "mla")

    router_ms = sum(r["router_ms"] for r in moe_layers)
    expert_read_ms = sum(r["expert_read_ms"] for r in moe_layers)

    down_project_ms = sum(r["down_project_ms"] for r in moe_layers)
    expert_kernel_ms = sum(r["expert_compute_ms"] for r in moe_layers)
    norm_up_ms = sum(r["norm_up_ms"] for r in moe_layers)
    expert_compute_ms = down_project_ms + expert_kernel_ms + norm_up_ms

    shared_compute_ms = sum(r["shared_compute_ms"] for r in moe_layers)
    layer0_dense_ffn_ms = layer0["dense_mlp_ms"]
    lm_head_ms = exit_info["lm_head_project_ms"]

    categories_ms = {
        "a_routed_expert_read_ssd_ms": expert_read_ms,
        "b_expert_compute_ms": expert_compute_ms,
        "c_shared_expert_compute_ms": shared_compute_ms,
        "d_attention_kda_compute_ms": attention_kda_ms,
        "e_attention_mla_compute_ms": attention_mla_ms,
        "f_router_scoring_topk_ms": router_ms,
        "g_lm_head_projection_ms": lm_head_ms,
        "h_layer0_dense_ffn_compute_ms": layer0_dense_ffn_ms,
        "i_residual_norm_other_ms": residual_norm_other_ms,
        "j_weight_cache_lookup_ms": weight_cache_lookup_ms,
        "k_embedding_read_ms": embedding_ms,
    }
    accounted_ms = sum(categories_ms.values())
    unattributed_ms = wall_time_ms - accounted_ms
    categories_ms["z_unattributed_ms"] = unattributed_ms

    categories_pct = {
        key.rsplit("_ms", 1)[0] + "_pct": value / wall_time_ms * 100.0
        for key, value in categories_ms.items()
    }

    num_moe_layers = len(moe_layers)
    per_layer_expert_read_ms = expert_read_ms / num_moe_layers
    per_layer_expert_compute_ms = expert_compute_ms / num_moe_layers
    per_layer_expert_kernel_only_ms = expert_kernel_ms / num_moe_layers
    per_layer_total_compute_ms = (
        sum(r["pre_attn_norm_ms"] for r in moe_layers)
        + sum(r["attention_ms"] for r in moe_layers)
        + sum(r["post_attn_norm_ms"] for r in moe_layers)
        + router_ms
        + expert_compute_ms
        + shared_compute_ms
        + sum(r["combine_ms"] for r in moe_layers)
    ) / num_moe_layers

    return {
        "wall_time_ms": wall_time_ms,
        "categories_ms": categories_ms,
        "categories_pct": categories_pct,
        "accounted_ms": accounted_ms,
        "expert_compute_breakdown_ms": {
            "down_project_total_ms": down_project_ms,
            "mxfp4_expert_kernel_total_ms": expert_kernel_ms,
            "norm_and_up_project_total_ms": norm_up_ms,
        },
        "attention_layer_counts": {"kda": kda_layer_count, "mla": mla_layer_count},
        "num_moe_layers": num_moe_layers,
        "per_layer_averages_ms": {
            "expert_read_ssd_per_moe_layer": per_layer_expert_read_ms,
            "expert_compute_per_moe_layer": per_layer_expert_compute_ms,
            "expert_compute_mxfp4_kernel_only_per_moe_layer": per_layer_expert_kernel_only_ms,
            "total_gpu_compute_per_moe_layer_all_categories": per_layer_total_compute_ms,
        },
        "prefetch_feasibility_ratio": {
            "definition": (
                "per-layer expert-read-from-SSD ms divided by per-layer total "
                "GPU compute ms (attention + router + expert compute + shared "
                "expert compute + norm/residual/combine for that layer). If "
                "this ratio is <= 1.0, layer N's compute alone is long enough "
                "to fully hide layer N+1's expert prefetch; if > 1.0, "
                "prefetch can hide at most 1/ratio of the read behind one "
                "layer's compute and I/O would still bottleneck."
            ),
            "ratio_vs_total_layer_compute": (
                per_layer_expert_read_ms / per_layer_total_compute_ms
                if per_layer_total_compute_ms
                else None
            ),
            "ratio_vs_expert_compute_only": (
                per_layer_expert_read_ms / per_layer_expert_compute_ms
                if per_layer_expert_compute_ms
                else None
            ),
            "ratio_vs_mxfp4_kernel_only": (
                per_layer_expert_read_ms / per_layer_expert_kernel_only_ms
                if per_layer_expert_kernel_only_ms
                else None
            ),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--first-token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-resident-gib", type=float, default=DEFAULT_MAX_RESIDENT_GIB)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    args.json.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"status": "started"}

    try:
        available = max_available_layer(args.cache)
        if available < TOTAL_LAYERS - 1:
            raise SystemExit(
                f"only layers 0-{available} are locally complete; full-depth "
                f"steady-state profiling needs all {TOTAL_LAYERS} layers"
            )

        mx.set_default_device(mx.gpu)
        mx.clear_cache()
        mx.reset_peak_memory()

        resident_cache = ResidentWeightCache(
            group_size=DEFAULT_GROUP_SIZE,
            bits=DEFAULT_BITS,
            max_resident_bytes=int(args.max_resident_gib * GIB),
        )
        install_residency_patches(resident_cache)
        tokenizer = load_tokenizer(args.cache)

        result["note"] = __doc__
        result["max_resident_gib_ceiling"] = args.max_resident_gib

        # === Token 1: cold. Populates the resident-weight cache. Excluded
        # from the steady-state breakdown; reported separately. ===
        print("=== token 1 (cold: first read + quantize of every non-expert weight) ===")
        window1 = resident_weights.run_full_pass(args.first_token_id, args.cache, args.top_k)
        candidates1 = top_candidates(window1["logits"], tokenizer, TOP_N)
        token_s = candidates1[0]["token_id"]
        result["token1_cold"] = {
            "token_id": args.first_token_id,
            "wall_time_ms": window1["wall_time_ms"],
            "active_memory_gib_after": window1["active_memory_gib"],
            "peak_memory_gib_after": window1["peak_memory_gib"],
            "resident_cache_stats": dict(resident_cache.stats),
            "resident_bytes_gib": resident_cache.stats["bytes_resident"] / GIB,
            "predicted_next_token_id": token_s,
            "predicted_next_token_text": candidates1[0]["text"],
            "top5_token_ids": [c["token_id"] for c in candidates1[:5]],
        }
        token1_chosen = chosen_experts_by_layer(window1["records"])
        print(
            f"token1 wall_time_ms={window1['wall_time_ms']:.1f} "
            f"resident_gib={resident_cache.stats['bytes_resident']/GIB:.2f} "
            f"predicted_next_token={token_s!r}"
        )
        mx.clear_cache()

        # === Pass A: token_s, uninstrumented, first touch ===
        print(f"=== pass A: token_s={token_s} UNINSTRUMENTED (first touch) ===")
        passA = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        candidatesA = top_candidates(passA["logits"], tokenizer, TOP_N)
        token_s_chosen = chosen_experts_by_layer(passA["records"])
        print(f"passA wall_time_ms={passA['wall_time_ms']:.1f}")
        mx.clear_cache()

        # === Pass B: token_s, INSTRUMENTED -- the reported breakdown ===
        print(f"=== pass B: token_s={token_s} INSTRUMENTED (categorized breakdown) ===")
        passB = run_full_pass_instrumented(token_s, args.cache, args.top_k)
        candidatesB = top_candidates(passB["logits"], tokenizer, TOP_N)
        print(f"passB wall_time_ms={passB['wall_time_ms']:.1f}")
        mx.clear_cache()

        # === Pass C: token_s, uninstrumented again -- perturbation control ===
        print(f"=== pass C: token_s={token_s} UNINSTRUMENTED (fully warm, perturbation control) ===")
        passC = resident_weights.run_full_pass(token_s, args.cache, args.top_k)
        candidatesC = top_candidates(passC["logits"], tokenizer, TOP_N)
        print(f"passC wall_time_ms={passC['wall_time_ms']:.1f}")
        mx.clear_cache()

        # Numerical sanity: A/B/C are the same token through the same
        # (deterministic) weights, so their outputs must match.
        def top5(cands):
            return [c["token_id"] for c in cands[:5]]

        result["numerical_consistency"] = {
            "top5_A": top5(candidatesA),
            "top5_B": top5(candidatesB),
            "top5_C": top5(candidatesC),
            "A_B_C_top5_all_match": top5(candidatesA) == top5(candidatesB) == top5(candidatesC),
            "final_hidden_l2_A": passA["records"][-1]["output_l2"],
            "final_hidden_l2_B": passB["records"][-1]["output_l2"],
            "final_hidden_l2_C": passC["records"][-1]["output_l2"],
        }

        # === Steady-state categorized breakdown (Pass B) ===
        breakdown = summarize_categories(passB)
        result["steady_state_token"] = {
            "token_id": token_s,
            **breakdown,
        }

        # === Perturbation check: instrumented (B) vs uninstrumented (C),
        # both warm on equal footing (both ran after A's first touch). ===
        perturbation_ms = passB["wall_time_ms"] - passC["wall_time_ms"]
        result["instrumentation_perturbation"] = {
            "pass_B_instrumented_wall_ms": passB["wall_time_ms"],
            "pass_C_uninstrumented_wall_ms": passC["wall_time_ms"],
            "pass_A_uninstrumented_first_touch_wall_ms": passA["wall_time_ms"],
            "B_minus_C_ms": perturbation_ms,
            "B_minus_C_pct_of_C": perturbation_ms / passC["wall_time_ms"] * 100.0,
        }

        # === Cold vs warm expert-read bound from A vs C (same uninstrumented
        # timer, both same token; A is first touch, C is third touch). ===
        expertA_ms = sum(r["expert_load_ms"] for r in passA["records"][1:])
        expertC_ms = sum(r["expert_load_ms"] for r in passC["records"][1:])
        overlap_fractions = []
        for layer, s_experts in token_s_chosen.items():
            t1_experts = token1_chosen.get(layer, set())
            if s_experts:
                overlap_fractions.append(len(s_experts & t1_experts) / len(s_experts))
        result["expert_read_cold_vs_warm_from_A_C"] = {
            "note": (
                "Pass A is token S's FIRST touch of its routed experts in "
                "this process (may already be partially warm if token 1's "
                "routing overlapped token S's at some layers -- see "
                "mean_expert_overlap_fraction_token_S_vs_token1 below). Pass "
                "C is the same token's THIRD touch (after A and B both read "
                "it), guaranteed page-cache warm. The A-vs-C delta is a "
                "lower bound on cold-disk cost, not a clean upper bound, "
                "because of that possible overlap -- see the dedicated "
                "cold_vs_warm_expert_probe for an overlap-free measurement."
            ),
            "total_expert_read_ms_pass_A_first_touch": expertA_ms,
            "total_expert_read_ms_pass_C_third_touch_warm": expertC_ms,
            "delta_ms": expertA_ms - expertC_ms,
            "delta_pct_of_A": (expertA_ms - expertC_ms) / expertA_ms * 100.0 if expertA_ms else None,
            "mean_expert_overlap_fraction_token_S_vs_token1": (
                float(np.mean(overlap_fractions)) if overlap_fractions else None
            ),
        }

        # === Dedicated cold-vs-warm micro probe, overlap-free ===
        excluded_by_layer = {
            layer: token1_chosen.get(layer, set()) | token_s_chosen.get(layer, set())
            for layer in set(token1_chosen) | set(token_s_chosen)
        }
        print("=== cold-vs-warm expert-read micro probe (overlap-free) ===")
        probe = cold_vs_warm_expert_probe(args.cache, excluded_by_layer)
        result["expert_read_cold_vs_warm_probe"] = probe
        print(
            f"probe median_cold_ms={probe['median_cold_first_read_ms']:.2f} "
            f"median_warm_ms={probe['median_warm_reread_ms']:.2f} "
            f"ratio={probe['cold_over_warm_ratio']}"
        )

        result["metal_memory_mib_final"] = {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        }
        result["status"] = "complete"

    except ResidentMemoryError as exc:
        result["status"] = "aborted_memory_ceiling"
        result["error"] = str(exc)
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(f"ABORTED (memory ceiling): {exc}")
        return
    except Exception as exc:  # noqa: BLE001 -- always persist partial results
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        raise
    finally:
        if result.get("status") not in ("failed", "aborted_memory_ceiling"):
            args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")

    print(f"wrote {args.json} (status={result.get('status')})")


if __name__ == "__main__":
    main()
