#!/usr/bin/env python3
"""Execute a consecutive, single-token K3 MoE-layer window on official weights."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import mlx.core as mx
import numpy as np

from benchmark_layer1_packed import choose_experts
from benchmark_moe import load_bf16
from benchmark_moe_packed import (
    load_packed_expert,
    load_packed_experts,
    packed_expert_arrays,
    finish_routed_sum,
    finish_selected_moe,
    prepare_selected_moe,
    read_packed_expert,
    routed_experts_grouped,
    routed_experts_profiled,
    selected_moe,
)
from expert_cache import ExpertCache, create_expert_cache
from external_expert_ingestion import (
    _plan_for,
    external_expert_arrays,
    mmap_external_expert,
    read_external_expert,
)
try:
    from external_expert_reader import IndexedExpertBank
except ImportError:
    IndexedExpertBank = None
from expert_prefetch import ExpertPrefetcher
from quantized_linear import concatenate_rows
from kda import (
    KDAState,
    apply_attention_residual,
    kda_step,
    kda_step_profiled,
    rms_norm,
)
from mla import MLAState, mla_step, mla_step_profiled
from mla_latent import MLALatentState, mla_latent_absorbed_step
from safetensor_reader import SafeTensorShard, get_shard


CACHE = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
ATTN_RES_BLOCK_SIZE = 12


@lru_cache(maxsize=None)
def load_router_correction(shard: SafeTensorShard, name: str) -> mx.array:
    """Materialize an immutable, tiny router correction vector once."""
    correction = mx.array(shard.numpy(name), dtype=mx.float32)
    mx.eval(correction)
    return correction


@lru_cache(maxsize=None)
def expert_read_pool(workers: int) -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=workers, thread_name_prefix="k3-expert-read")


def load_named(shard: SafeTensorShard, names: dict[str, str]) -> dict[str, mx.array]:
    arrays = {}
    for key, name in names.items():
        info = shard.info(name)
        if info.dtype == "F32":
            arrays[key] = mx.array(shard.numpy(name), dtype=mx.float32)
        else:
            packed = mx.array(
                shard.numpy_mmap(name), dtype=mx.uint16
            )
            arrays[key] = packed.view(mx.bfloat16).astype(mx.float16)
    mx.eval(*arrays.values())
    return arrays


def load_attention(
    shard: SafeTensorShard, layer_prefix: str, *, fuse_kda_qkv: bool = False
) -> tuple[str, dict[str, mx.array]]:
    attention = f"{layer_prefix}.self_attn"
    if f"{attention}.A_log" in shard.tensors:
        suffixes = (
            "q_proj.weight",
            "k_proj.weight",
            "v_proj.weight",
            "g_proj.weight",
            "f_a_proj.weight",
            "f_b_proj.weight",
            "b_proj.weight",
            "o_proj.weight",
            "q_conv1d.weight",
            "k_conv1d.weight",
            "v_conv1d.weight",
            "A_log",
            "dt_bias",
            "o_norm.weight",
        )
        names = {suffix.removesuffix(".weight"): f"{attention}.{suffix}" for suffix in suffixes}
        loaded = load_named(shard, names)
        if fuse_kda_qkv:
            loaded["qkv_proj"] = concatenate_rows(
                loaded["q_proj"], loaded["k_proj"], loaded["v_proj"]
            )
        return "kda", loaded
    names = {
        key: f"{attention}.{key}.weight"
        for key in (
            "q_a_proj",
            "q_a_layernorm",
            "q_b_proj",
            "kv_a_proj_with_mqa",
            "kv_a_layernorm",
            "kv_b_proj",
            "g_proj",
            "o_proj",
        )
    }
    return "mla", load_named(shard, names)


@lru_cache(maxsize=None)
def load_layer_bundle(
    shard: SafeTensorShard, prefix_name: str, *, fuse_kda_qkv: bool = False
) -> tuple[str, dict[str, mx.array], dict[str, mx.array | tuple], mx.array]:
    """Assemble immutable resident references for one MoE layer once."""
    block = f"{prefix_name}.block_sparse_moe"
    attention_kind, attention = load_attention(
        shard, prefix_name, fuse_kda_qkv=fuse_kda_qkv
    )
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
    static = {key: load_bf16(shard, name) for key, name in static_names.items()}
    correction = load_router_correction(
        shard, f"{block}.gate.e_score_correction_bias"
    )
    return attention_kind, attention, static, correction


def sort_and_truncate_route(
    chosen: np.ndarray, route_weights: np.ndarray, top_k: int
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray]:
    """Sort choose_experts()'s unordered top-16 by descending weight, then
    optionally truncate to top_k with weight renormalization so the kept
    subset's weights sum to what the full selection summed to. Pulled out of
    run_layer so it is directly unit-testable without a shard on disk.

    Returns (chosen_sorted, route_weights_sorted, effective_top_k,
    compute_ids, compute_weights).
    """
    descending_order = np.argsort(-route_weights)
    chosen_sorted = chosen[descending_order]
    route_weights_sorted = route_weights[descending_order]
    num_selected = int(chosen.shape[0])
    effective_top_k = max(1, min(top_k, num_selected))
    if effective_top_k >= num_selected:
        # No truncation requested: use choose_experts()'s original order so
        # expert loading and the moe_output summation are untouched.
        compute_ids = chosen
        compute_weights = route_weights
    else:
        # Truncate to the effective_top_k highest-weighted experts (already
        # sorted descending) and renormalize so their weights sum to what
        # the full 16 route weights summed to.
        kept_raw_weights = route_weights_sorted[:effective_top_k]
        full_sum = float(route_weights_sorted.sum())
        kept_sum = float(kept_raw_weights.sum())
        scale = full_sum / kept_sum if kept_sum else 0.0
        compute_ids = chosen_sorted[:effective_top_k]
        compute_weights = kept_raw_weights * scale
    return chosen_sorted, route_weights_sorted, effective_top_k, compute_ids, compute_weights


def coalesced_router_scores(
    moe_inputs: list[mx.array] | tuple[mx.array, ...], gate: mx.array
) -> list[np.ndarray]:
    """Evaluate independent per-position router scores behind one barrier.

    This is deliberately *not* a batched router.  Each position constructs
    the same scalar-position MLX expression used by ``choose_experts()``;
    only the terminal evaluation and NumPy readback are coalesced.  It is a
    narrow preparation seam for layer-major callers.  ``run_layer`` does not
    call it, so the regular token path is unchanged unless a caller opts in.
    """
    if not isinstance(moe_inputs, (list, tuple)):
        raise ValueError("moe_inputs must be a list or tuple of position arrays")
    if not moe_inputs:
        raise ValueError("moe_inputs must contain at least one position")
    if len(gate.shape) != 2:
        raise ValueError("gate must have shape (experts, hidden_size)")
    hidden_size = gate.shape[1]
    for position, moe_input in enumerate(moe_inputs):
        if not hasattr(moe_input, "shape") or len(moe_input.shape) != 1:
            raise ValueError(f"moe_input at position {position} must be rank 1")
        if moe_input.shape[0] != hidden_size:
            raise ValueError(
                f"moe_input at position {position} has hidden size "
                f"{moe_input.shape[0]}, expected {hidden_size}"
            )

    # Do not stack moe_inputs: K3's exactness evidence covers these separate
    # expressions, not a batched matrix operation.
    scores = [
        mx.sigmoid(
            moe_input.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
        )
        for moe_input in moe_inputs
    ]
    mx.eval(*scores)
    return [np.asarray(score) for score in scores]


def choose_experts_from_router_scores(
    scores_np: np.ndarray, correction: mx.array
) -> tuple[np.ndarray, np.ndarray]:
    """Apply K3's exact per-position NumPy route-selection procedure.

    ``scores_np`` must be the one-dimensional readback of the unchanged
    sigmoid(gate matmul) expression.  Kept separate from evaluation so a
    layer-major caller can preserve the normal position/expert load and MoE
    reduction order after coalescing only the router barrier.
    """
    if scores_np.ndim != 1:
        raise ValueError("router scores must be rank 1")
    if scores_np.shape[0] < 16:
        raise ValueError("router scores must contain at least 16 experts")
    if len(correction.shape) != 1:
        raise ValueError("router correction must be rank 1")
    if correction.shape[0] != scores_np.shape[0]:
        raise ValueError(
            "router correction length must match the router score length"
        )

    # Keep this arithmetic/order in lockstep with benchmark_layer1_packed's
    # choose_experts(): argpartition's unordered result is intentional and
    # the in-place normalization preserves its established dtype behavior.
    correction_np = np.asarray(correction)
    chosen = np.argpartition(scores_np + correction_np, -16)[-16:]
    weights = scores_np[chosen]
    weights /= weights.sum() + 1e-20
    return chosen, weights


def choose_experts_coalesced(
    moe_inputs: list[mx.array] | tuple[mx.array, ...],
    gate: mx.array,
    correction: mx.array,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return exact per-position routes after one coalesced score barrier.

    The result list has the same position order as ``moe_inputs``.  Callers
    must still consume each pair in that order to retain KDA/MLA recurrence,
    expert-read, and routed-sum ordering.
    """
    score_rows = coalesced_router_scores(moe_inputs, gate)
    return [
        choose_experts_from_router_scores(score_row, correction)
        for score_row in score_rows
    ]


def profile_choose_experts(
    hidden: mx.array, gate: mx.array, correction: mx.array
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Exact production routing with diagnostic synchronization boundaries."""
    profile = {}
    started = time.perf_counter()
    mx.eval(hidden)
    profile["upstream_sync_ms"] = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    scores = mx.sigmoid(
        hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
    )
    profile["graph_construction_ms"] = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    mx.eval(scores)
    profile["gate_matmul_sigmoid_eval_ms"] = (
        time.perf_counter() - started
    ) * 1000

    started = time.perf_counter()
    scores_np = np.asarray(scores)
    correction_np = np.asarray(correction)
    profile["cpu_readback_ms"] = (time.perf_counter() - started) * 1000

    started = time.perf_counter()
    chosen = np.argpartition(scores_np + correction_np, -16)[-16:]
    profile["correction_argpartition_ms"] = (
        time.perf_counter() - started
    ) * 1000

    started = time.perf_counter()
    weights = scores_np[chosen]
    weights /= weights.sum() + 1e-20
    profile["gather_normalize_ms"] = (time.perf_counter() - started) * 1000
    return chosen, weights, profile


@dataclass
class LayerRouterPreparation:
    """One layer-position paused immediately before route selection.

    The continuation is deliberately private and single-use.  A caller may
    inspect only the prepared router inputs, coalesce their score barrier, and
    then resume positions in original order with ``finish_layer_from_route``.
    """

    moe_input: mx.array
    gate: mx.array
    correction: mx.array
    next_attention_state: KDAState | MLAState | MLALatentState
    profile_router: bool
    # Expert-independent MoE operands are exposed only through the staged
    # seam.  This lets a layer-major candidate compute several positions in a
    # single position-major projection without changing the production path.
    routed_down: mx.array | None = None
    routed_up: mx.array | None = None
    routed_norm: mx.array | None = None
    shared_gate: mx.array | None = None
    shared_up: mx.array | None = None
    shared_down: mx.array | None = None
    _continuation: object | None = None
    _finished: bool = False


@dataclass(frozen=True)
class PrecomputedRoute:
    """Exact route result for one prepared position, in argpartition order."""

    chosen: np.ndarray
    route_weights: np.ndarray
    router_profile: dict[str, float] | None = None
    route_ms: float = 0.0
    # Optional prefilled grouped arrays for a staged multi-position caller.
    # Each position receives a zero-copy slice of a shared native union bank;
    # the continuation still performs the unchanged position-local arithmetic.
    grouped_arrays: tuple[mx.array, ...] | None = None
    grouped_generation: int | None = None
    # A multi-position caller that filled one immutable union bank may defer
    # materializing each position until all positions in the layer have been
    # submitted. This is never enabled by the ordinary single-token path.
    defer_external_buffer_eval: bool = False
    # Optional complete MoE output supplied by a trusted layer-major
    # candidate.  The continuation still performs the unchanged residual and
    # subsequent attention bookkeeping; it only replaces routed-MoE work.
    position_major_moe_output: mx.array | None = None
    position_major_expert_load_ms: float | None = None
    position_major_compute_ms: float | None = None


def _run_layer_staged(
    layer: int,
    hidden: mx.array,
    block_residual: mx.array,
    cache_dir: Path,
    attention_state: KDAState | MLAState | MLALatentState | None = None,
    top_k: int = 16,
    use_mla_latent: bool = False,
    prefetcher: ExpertPrefetcher | None = None,
    total_layers: int = 93,
    expert_cache: ExpertCache | None = None,
    batch_expert_reads: bool = False,
    synchronize_stages: bool = False,
    mmap_expert_reads: bool = False,
    batch_expert_compute: bool = False,
    parallel_expert_read_workers: int = 16,
    cache_layer_bundle: bool = True,
    collect_diagnostics: bool = True,
    coalesce_parallel_expert_reads: bool = True,
    cache_expert_read_plans: bool = True,
    overlap_static_moe: bool = True,
    fuse_kda_qkv: bool = False,
    external_expert_ingestion: bool = False,
    direct_grouped_expert_ingestion: bool = False,
    indexed_expert_ingestion: bool = False,
    mmap_whole_shard_expert_ingestion: bool = False,
    grouped_expert_batch: object | None = None,
    double_buffered_grouped: bool = False,
    profile_router: bool = False,
    profile_upstream: bool = False,
    profile_attention: bool = False,
    profile_routed_experts: bool = False,
    routed_expert_observer: Callable[[dict], None] | None = None,
) -> tuple[mx.array, mx.array, KDAState | MLAState | MLALatentState, dict]:
    """`expert_cache` (expert_cache.py), if given, is consulted before
    load_packed_expert for every selected expert: a hit skips the disk read,
    NumPy copy, and mx.array construction entirely (the same live arrays are
    reused), a miss falls through to the existing prefetcher/disk-read path
    exactly as before, and the loaded arrays are then stored into the cache.
    Bit-identical either way -- this changes only WHERE an expert's already-
    computed arrays come from, never what is computed. Default None
    reproduces the original per-layer cold-read behaviour unchanged.
    """
    if direct_grouped_expert_ingestion:
        if not external_expert_ingestion:
            raise ValueError(
                "direct grouped expert ingestion requires external ingestion"
            )
        if top_k != 16:
            raise ValueError("direct grouped expert ingestion requires top_k=16")
        if grouped_expert_batch is None:
            raise ValueError("direct grouped expert ingestion requires a grouped batch")
        if expert_cache is not None or prefetcher is not None:
            raise ValueError(
                "direct grouped expert ingestion is incompatible with expert "
                "cache and prefetch"
            )
        if profile_routed_experts or routed_expert_observer is not None:
            raise ValueError(
                "direct grouped expert ingestion is incompatible with routed "
                "expert profiling and capture"
            )
    if indexed_expert_ingestion:
        if IndexedExpertBank is None:
            raise RuntimeError("indexed expert ingestion native extension is unavailable")
        if direct_grouped_expert_ingestion or expert_cache is not None or prefetcher is not None:
            raise ValueError(
                "indexed expert ingestion is incompatible with grouped, cache, or prefetch paths"
            )
    if mmap_whole_shard_expert_ingestion:
        if not external_expert_ingestion:
            raise ValueError("whole-shard mmap ingestion requires external ingestion")
        if direct_grouped_expert_ingestion or indexed_expert_ingestion:
            raise ValueError("whole-shard mmap ingestion is incompatible with grouped/indexed ingestion")
    path = cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"
    # get_shard() memoizes by path (safetensor_reader.py): a fresh
    # SafeTensorShard(path) re-parses this shard's ~5,400-tensor JSON header
    # (~5.3ms, measured page-cache-warm) on every call even though the
    # header never changes across layers/tokens for this path. Since this
    # function runs once per layer per token, that cost was previously paid
    # every single time. No behavior change: same bytes, same offsets, same
    # TensorInfo values -- only WHEN the header is parsed changes.
    shard = get_shard(path)
    prefix_name = f"language_model.model.layers.{layer}"
    block = f"{prefix_name}.block_sparse_moe"
    started = time.perf_counter()
    if cache_layer_bundle:
        attention_kind, attention, static, correction = load_layer_bundle(
            shard, prefix_name, fuse_kda_qkv=fuse_kda_qkv
        )
    else:
        attention_kind, attention = load_attention(
            shard, prefix_name, fuse_kda_qkv=fuse_kda_qkv
        )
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
        static = {key: load_bf16(shard, name) for key, name in static_names.items()}
        correction = load_router_correction(
            shard, f"{block}.gate.e_score_correction_bias"
        )
    nonexpert_load_ms = (time.perf_counter() - started) * 1000

    prefix_sum: mx.array | None = hidden
    attention_input = hidden
    upstream_profile = None
    if profile_upstream:
        upstream_profile = {
            "input_attention_residual_ms": 0.0,
            "input_norm_ms": 0.0,
            "attention_eval_ms": 0.0,
            "prefix_accumulation_ms": 0.0,
            "moe_attention_residual_ms": 0.0,
            "post_attention_norm_ms": 0.0,
        }
    if block_residual.shape[0]:
        attention_input = apply_attention_residual(
            hidden,
            block_residual,
            static["attn_res_proj"],
            static["attn_res_norm"],
        )
        if upstream_profile is not None:
            stage_started = time.perf_counter()
            mx.eval(attention_input)
            upstream_profile["input_attention_residual_ms"] = (
                time.perf_counter() - stage_started
            ) * 1000
    if layer % ATTN_RES_BLOCK_SIZE == 0:
        block_residual = mx.concatenate((block_residual, hidden[None, :]), axis=0)
        prefix_sum = None
    attention_input = rms_norm(attention_input, static["input_norm"])
    if upstream_profile is not None:
        stage_started = time.perf_counter()
        mx.eval(attention_input)
        upstream_profile["input_norm_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000

    attention_started = time.perf_counter()
    attention_profile = None
    if attention_kind == "kda":
        if attention_state is None:
            attention_state = KDAState.zeros()
        if profile_attention:
            (
                attention_output,
                next_attention_state,
                attention_profile,
            ) = kda_step_profiled(
                attention_input,
                attention,
                attention_state,
                fuse_qkv=fuse_kda_qkv,
            )
        else:
            attention_output, next_attention_state = kda_step(
                attention_input,
                attention,
                attention_state,
                fuse_qkv=fuse_kda_qkv,
            )
    elif use_mla_latent:
        # Compressed-latent MLA cache with matrix absorption (mla_latent.py):
        # caches only kv_low (512) + k_rot (64) per token instead of the
        # eager path's reconstructed per-head keys/values (96 heads x
        # (192+128)), and never reconstructs K/V for any cached token.
        # Output-equivalent to mla_step up to ~3.3e-4 relative L2 (validated
        # in mla_latent.py's main() and tests/test_mla_latent.py). Gated
        # behind use_mla_latent (default False) so the existing eager path
        # stays bit-for-bit reproducible.
        if attention_state is None or not isinstance(attention_state, MLALatentState):
            attention_state = MLALatentState.empty()
        attention_output, next_attention_state = mla_latent_absorbed_step(
            attention_input, attention, attention_state
        )
    else:
        if attention_state is None:
            attention_state = MLAState.empty()
        if profile_attention:
            (
                attention_output,
                next_attention_state,
                attention_profile,
            ) = mla_step_profiled(attention_input, attention, attention_state)
        else:
            attention_output, next_attention_state = mla_step(
                attention_input, attention, attention_state
            )
    if upstream_profile is not None:
        stage_started = time.perf_counter()
        mx.eval(attention_output)
        upstream_profile["attention_eval_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
    elif synchronize_stages:
        mx.eval(attention_output)
    attention_ms = (time.perf_counter() - attention_started) * 1000
    prefix_sum = attention_output if prefix_sum is None else prefix_sum + attention_output
    if upstream_profile is not None:
        stage_started = time.perf_counter()
        mx.eval(prefix_sum)
        upstream_profile["prefix_accumulation_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000

    # Cross-layer expert prefetch (see expert_prefetch.py): as early as
    # possible in THIS layer's execution -- right after attention, before
    # this layer's own routing/expert-load/compute -- predict layer+1's
    # top-k experts from this layer's post-attention hidden state
    # (prefix_sum) and layer+1's REAL router gate, and kick off a background
    # read for their packed bytes. That background read then has this
    # layer's entire remaining routing + expert load + MoE compute window to
    # overlap with. Default off (prefetcher=None) leaves this whole branch
    # unexecuted, so the default path is untouched.
    if prefetcher is not None and layer + 1 < total_layers:
        prefetcher.predict_and_prefetch(layer + 1, prefix_sum)

    moe_residual = apply_attention_residual(
        prefix_sum,
        block_residual,
        static["mlp_res_proj"],
        static["mlp_res_norm"],
    )
    if upstream_profile is not None:
        stage_started = time.perf_counter()
        mx.eval(moe_residual)
        upstream_profile["moe_attention_residual_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
    moe_input = rms_norm(moe_residual, static["post_norm"])
    if upstream_profile is not None:
        stage_started = time.perf_counter()
        mx.eval(moe_input)
        upstream_profile["post_attention_norm_ms"] = (
            time.perf_counter() - stage_started
        ) * 1000
        upstream_profile["total_ms"] = sum(upstream_profile.values())
    # choose_experts() returns an *unordered* top-16 (numpy argpartition only
    # guarantees the -16th element's sorted position). sort_and_truncate_route
    # sorts a copy by descending weight purely for reporting/route-
    # concentration analysis; the arrays actually fed to expert loading and
    # selected_moe below stay in choose_experts()'s original order whenever
    # top_k covers all of them, so the default top_k=16 path is bit-for-bit
    # identical to before this function gained the top_k / route-weight-
    # reporting feature.
    route = yield LayerRouterPreparation(
        moe_input=moe_input,
        gate=static["gate"],
        correction=correction,
        next_attention_state=next_attention_state,
        profile_router=profile_router,
        routed_down=static["routed_down"],
        routed_up=static["routed_up"],
        routed_norm=static["routed_norm"],
        shared_gate=static["shared_gate"],
        shared_up=static["shared_up"],
        shared_down=static["shared_down"],
    )
    if not isinstance(route, PrecomputedRoute):
        raise ValueError("staged layer must resume with a PrecomputedRoute")
    chosen = route.chosen
    route_weights = route.route_weights
    router_profile = route.router_profile
    sort_started = time.perf_counter()
    (
        chosen_sorted,
        route_weights_sorted,
        effective_top_k,
        compute_ids,
        compute_weights,
    ) = sort_and_truncate_route(chosen, route_weights, top_k)
    if router_profile is not None:
        router_profile["report_sort_ms"] = (
            time.perf_counter() - sort_started
        ) * 1000
        router_profile["core_total_ms"] = sum(
            value
            for key, value in router_profile.items()
            if key != "upstream_sync_ms"
        )
    route_ms = route.route_ms + (time.perf_counter() - sort_started) * 1000

    expert_started = time.perf_counter()
    expert_prefix = f"{block}.experts"
    position_major_output = route.position_major_moe_output
    if position_major_output is not None:
        if tuple(position_major_output.shape) not in {(1, 7168), (7168,)}:
            raise ValueError("position-major MoE output must have hidden shape")
        # The candidate has already loaded the expert bank and computed the
        # complete MoE output.  This branch is deliberately explicit so a
        # malformed candidate cannot silently fall back to production work.
        resolved_experts = []
    elif direct_grouped_expert_ingestion:
        # The prior layer's grouped consumers must finish before this shared
        # batch is refilled. Do this before launching the current layer's
        # independent static-MoE work so that work can still overlap the read.
        if not double_buffered_grouped:
            mx.synchronize()
    prepared_moe = None
    if overlap_static_moe and position_major_output is None:
        prepared_moe = prepare_selected_moe(
            moe_input[None, :],
            static["routed_down"],
            static["shared_gate"],
            static["shared_up"],
            static["shared_down"],
        )
        mx.async_eval(*prepared_moe)
    grouped_generation = None
    grouped_arrays = None
    indexed_bank = None
    if indexed_expert_ingestion:
        indexed_bank = IndexedExpertBank()
        offsets = [
            _plan_for(shard, int(expert), expert_prefix).absolute_start
            for expert in compute_ids
        ]
        indexed_bank.fill([shard.fileno()] * len(offsets), offsets)
        flat_arrays = indexed_bank.arrays()
        slot_indices = indexed_bank.indices()
        resolved_experts = []
        for slot in slot_indices:
            base = int(slot) * 6
            resolved_experts.append({
                "w1_packed": flat_arrays[base],
                "w1_scale": flat_arrays[base + 1],
                "w2_packed": flat_arrays[base + 2],
                "w2_scale": flat_arrays[base + 3],
                "w3_packed": flat_arrays[base + 4],
                "w3_scale": flat_arrays[base + 5],
            })
    elif direct_grouped_expert_ingestion:
        if route.grouped_arrays is not None:
            if len(route.grouped_arrays) != 6:
                raise ValueError("prefilled grouped route must provide six arrays")
            grouped_arrays = route.grouped_arrays
            grouped_generation = route.grouped_generation
        else:
            offsets = [
                _plan_for(shard, int(expert), expert_prefix).absolute_start
                for expert in compute_ids
            ]
            grouped_generation = grouped_expert_batch.fill(
                [shard.fileno()] * 16,
                offsets,
            )
            grouped_arrays = grouped_expert_batch.arrays()
        resolved_experts = []
    else:
        # Probe the complete selection before admitting any misses.
        experts: list[dict[str, mx.array] | None] = [None] * len(compute_ids)
        misses: list[tuple[int, int, float]] = []
        for position, (expert, weight) in enumerate(
            zip(compute_ids, compute_weights)
        ):
            expert_id = int(expert)
            route_weight = float(weight)
            cached_entry = (
                expert_cache.get(layer, expert_id, route_weight=route_weight)
                if expert_cache is not None
                else None
            )
            if cached_entry is None:
                misses.append((position, expert_id, route_weight))
            else:
                experts[position] = cached_entry

        disk_misses: list[tuple[int, int, float]] = []
        for position, expert_id, route_weight in misses:
            prefetched = (
                prefetcher.take(layer, expert_id)
                if prefetcher is not None
                else None
            )
            if prefetched is not None:
                arrays = prefetched
                experts[position] = arrays
                if expert_cache is not None:
                    expert_cache.put(
                        layer, expert_id, arrays, route_weight=route_weight
                    )
            else:
                disk_misses.append((position, expert_id, route_weight))

        if external_expert_ingestion and mmap_whole_shard_expert_ingestion:
            disk_arrays = {
                expert_id: mmap_external_expert(shard, expert_id, expert_prefix)
                for _position, expert_id, _route_weight in disk_misses
            }
        elif external_expert_ingestion:
            futures = {
                expert_read_pool(parallel_expert_read_workers).submit(
                    read_external_expert,
                    shard,
                    expert_id,
                    expert_prefix,
                ): (position, expert_id, route_weight)
                for position, expert_id, route_weight in disk_misses
            }
            disk_arrays = {}
            for future in as_completed(futures):
                _position, expert_id, _route_weight = futures[future]
                disk_arrays[expert_id] = external_expert_arrays(future.result())
        elif batch_expert_reads:
            disk_arrays = load_packed_experts(
                shard,
                [expert_id for _, expert_id, _ in disk_misses],
                expert_prefix,
                evaluate=False,
            )
        elif parallel_expert_read_workers > 1:
            futures = {
                expert_read_pool(parallel_expert_read_workers).submit(
                    read_packed_expert,
                    shard,
                    expert_id,
                    expert_prefix,
                    coalesce=coalesce_parallel_expert_reads,
                    cache_plan=cache_expert_read_plans,
                ): (position, expert_id, route_weight)
                for position, expert_id, route_weight in disk_misses
            }
            disk_arrays = {}
            for future in as_completed(futures):
                _position, expert_id, _route_weight = futures[future]
                disk_arrays[expert_id] = packed_expert_arrays(
                    future.result(), evaluate=False
                )
        else:
            disk_arrays = {
                expert_id: load_packed_expert(
                    shard,
                    expert_id,
                    expert_prefix,
                    evaluate=False,
                    use_mmap=mmap_expert_reads,
                )
                for _, expert_id, _ in disk_misses
            }
        for position, expert_id, route_weight in disk_misses:
            arrays = disk_arrays[expert_id]
            experts[position] = arrays
            if expert_cache is not None:
                expert_cache.put(
                    layer, expert_id, arrays, route_weight=route_weight
                )
        resolved_experts = [arrays for arrays in experts if arrays is not None]
        if len(resolved_experts) != len(experts):
            raise RuntimeError(
                "expert cache resolution left an unfilled selection slot"
            )
    # New disk-loaded mx.arrays are lazy. Synchronizing inside
    # load_packed_expert serialized all 16 experts and forced 1,472 eval
    # barriers per full token. Materialize the complete layer selection in
    # one barrier instead; cached/prefetched arrays are already resident and
    # are harmless to include.
    if synchronize_stages and not direct_grouped_expert_ingestion and position_major_output is None:
        mx.eval(
            *(
                array
                for expert_arrays in resolved_experts
                for array in expert_arrays.values()
            )
        )
    expert_load_ms = (
        float(route.position_major_expert_load_ms)
        if position_major_output is not None and route.position_major_expert_load_ms is not None
        else (time.perf_counter() - expert_started) * 1000
    )
    prefetch_record = (
        prefetcher.finalize_layer(layer, compute_ids.tolist())
        if prefetcher is not None
        else None
    )
    compute_started = time.perf_counter()
    routed_expert_profile = None
    routed_sum_for_observer = None
    if position_major_output is not None:
        moe_output = position_major_output
        compute_ms = (
            float(route.position_major_compute_ms)
            if route.position_major_compute_ms is not None
            else 0.0
        )
    elif direct_grouped_expert_ingestion:
        if prepared_moe is None:
            latent, shared = prepare_selected_moe(
                moe_input[None, :],
                static["routed_down"],
                static["shared_gate"],
                static["shared_up"],
                static["shared_down"],
            )
        else:
            latent, shared = prepared_moe
        routed_sum = routed_experts_grouped(
            latent,
            grouped_arrays,
            compute_weights,
        )
        moe_output = finish_routed_sum(
            routed_sum,
            static["routed_up"],
            static["routed_norm"],
            shared,
        )
    elif profile_routed_experts or routed_expert_observer is not None:
        if prepared_moe is None:
            latent, shared = prepare_selected_moe(
                moe_input[None, :],
                static["routed_down"],
                static["shared_gate"],
                static["shared_up"],
                static["shared_down"],
            )
        else:
            latent, shared = prepared_moe
        routed_sum_for_observer, routed_expert_profile = routed_experts_profiled(
            latent,
            resolved_experts,
            compute_weights,
        )
        moe_output = finish_routed_sum(
            routed_sum_for_observer,
            static["routed_up"],
            static["routed_norm"],
            shared,
        )
    elif prepared_moe is None:
        moe_output = selected_moe(
            moe_input[None, :],
            static["routed_down"],
            static["routed_up"],
            static["routed_norm"],
            resolved_experts,
            compute_weights,
            static["shared_gate"],
            static["shared_up"],
            static["shared_down"],
            batch_expert_compute=batch_expert_compute,
        )
    else:
        latent, shared = prepared_moe
        moe_output = finish_selected_moe(
            latent,
            static["routed_up"],
            static["routed_norm"],
            resolved_experts,
            compute_weights,
            shared,
            batch_expert_compute=batch_expert_compute,
        )
    output = prefix_sum + moe_output
    # External buffers are intentionally bounded to one layer. Even when a
    # caller disables intermediate diagnostics, materialize the layer output
    # before dropping its expert arrays; otherwise MLX's lazy graph can retain
    # 17.5 MiB * top_k for every layer until the final eval.
    if (
        collect_diagnostics
        or external_expert_ingestion
        or direct_grouped_expert_ingestion
        or position_major_output is not None
    ) and not route.defer_external_buffer_eval:
        mx.eval(output, block_residual)
    compute_ms = (time.perf_counter() - compute_started) * 1000
    if routed_expert_observer is not None:
        if routed_sum_for_observer is None:
            raise RuntimeError("routed-expert observer has no reference output")
        mx.eval(latent, routed_sum_for_observer)
        routed_expert_observer(
            {
                "layer": layer,
                "shard_path": path,
                "expert_prefix": expert_prefix,
                "hidden_state": np.asarray(latent),
                "expert_ids": np.asarray(compute_ids),
                "routing_scores": np.asarray(compute_weights),
                "reference_output": np.asarray(routed_sum_for_observer),
                "profile": routed_expert_profile,
            }
        )
    output_np = np.asarray(output) if collect_diagnostics else None
    record = {
        "layer": layer,
        "attention": attention_kind,
        # Full top-16 selection, sorted descending by router weight (fixes
        # the previous unordered-argpartition limitation). This reflects
        # what the router picked at this layer regardless of top_k
        # truncation, so downstream-divergence comparisons stay meaningful.
        "chosen_experts": chosen_sorted.tolist(),
        "route_weights": route_weights_sorted.tolist(),
        # Protected compute-order route observables. The sorted fields above
        # remain useful for reporting, but the actual MXFP4 reduction consumes
        # these arrays in argpartition order.
        "compute_chosen_experts": compute_ids.tolist(),
        "compute_route_weights": compute_weights.tolist(),
        "top_k": effective_top_k,
        "stages_synchronized": synchronize_stages,
        "external_expert_ingestion": external_expert_ingestion,
        "direct_grouped_expert_ingestion": direct_grouped_expert_ingestion,
        "indexed_expert_ingestion": indexed_expert_ingestion,
        "nonexpert_load_ms": nonexpert_load_ms,
        "expert_load_ms": expert_load_ms,
        "attention_ms": attention_ms,
        "router_ms": route_ms,
        "moe_compute_ms": compute_ms,
        "output_l2": (
            float(np.linalg.norm(output_np)) if output_np is not None else None
        ),
        "output_finite": (
            bool(np.isfinite(output_np).all()) if output_np is not None else None
        ),
        "block_residual_count": block_residual.shape[0],
    }
    if router_profile is not None:
        record["router_profile"] = router_profile
    if upstream_profile is not None:
        record["upstream_profile"] = upstream_profile
    if attention_profile is not None:
        record["attention_profile"] = attention_profile
    if routed_expert_profile is not None:
        record["routed_expert_profile"] = routed_expert_profile
    if grouped_generation is not None:
        record["grouped_expert_batch_generation"] = grouped_generation
    # Only present when prefetcher is not None, so the default (prefetch
    # off) path's record dict has exactly the same keys as before this
    # feature existed.
    if prefetch_record is not None:
        record["prefetch"] = prefetch_record
    return output, block_residual, next_attention_state, record


def prepare_layer_router_input(*args, **kwargs) -> LayerRouterPreparation:
    """Run one layer through ``moe_input`` and pause before route selection.

    The caller must finish the returned preparation exactly once.  This is an
    experimental layer-major seam; ordinary callers should continue using
    ``run_layer``.
    """
    continuation = _run_layer_staged(*args, **kwargs)
    try:
        prepared = next(continuation)
    except StopIteration as stopped:
        raise RuntimeError("layer completed before producing router input") from stopped
    if not isinstance(prepared, LayerRouterPreparation):
        raise RuntimeError("staged layer yielded an invalid router preparation")
    prepared._continuation = continuation
    return prepared


def _validate_precomputed_route(
    prepared: LayerRouterPreparation, route: PrecomputedRoute
) -> None:
    if not isinstance(route, PrecomputedRoute):
        raise ValueError("route must be a PrecomputedRoute")
    if not isinstance(route.chosen, np.ndarray) or route.chosen.ndim != 1:
        raise ValueError("precomputed expert IDs must be a rank-1 NumPy array")
    if not isinstance(route.route_weights, np.ndarray) or route.route_weights.ndim != 1:
        raise ValueError("precomputed route weights must be a rank-1 NumPy array")
    if route.chosen.shape != route.route_weights.shape:
        raise ValueError("precomputed IDs and route weights must have the same shape")
    if route.chosen.shape[0] != 16:
        raise ValueError("precomputed route must contain exactly 16 experts")
    if route.chosen.dtype.kind not in "iu":
        raise ValueError("precomputed expert IDs must use an integer dtype")
    if np.any(route.chosen < 0) or np.any(route.chosen >= prepared.gate.shape[0]):
        raise ValueError("precomputed expert ID is outside the router range")
    if len(np.unique(route.chosen)) != route.chosen.shape[0]:
        raise ValueError("precomputed route contains duplicate expert IDs")
    if route.route_weights.dtype != np.float32:
        raise ValueError("precomputed route weights must use float32")
    if not np.isfinite(route.route_weights).all() or not (route.route_weights > 0).all():
        raise ValueError("precomputed route weights must be finite and positive")
    if not isinstance(route.route_ms, (int, float, np.number)) or not np.isfinite(route.route_ms) or route.route_ms < 0:
        raise ValueError("precomputed route_ms must be finite and non-negative")
    if not np.isclose(float(route.route_weights.sum()), 1.0, rtol=1e-5, atol=1e-7):
        raise ValueError("precomputed route weights must sum to one")
    if route.router_profile is not None and not isinstance(route.router_profile, dict):
        raise ValueError("precomputed router profile must be a dictionary")
    if prepared.profile_router != (route.router_profile is not None):
        raise ValueError("precomputed router profile does not match layer configuration")
    if route.grouped_arrays is not None:
        if len(route.grouped_arrays) != 6:
            raise ValueError("prefilled grouped route must provide six arrays")
        if any(not hasattr(array, "shape") for array in route.grouped_arrays):
            raise ValueError("prefilled grouped route contains an invalid array")
        if any(array.shape[0] != 16 for array in route.grouped_arrays):
            raise ValueError("prefilled grouped route arrays must contain 16 experts")
        if route.grouped_generation is not None and (
            isinstance(route.grouped_generation, bool)
            or not isinstance(route.grouped_generation, (int, np.integer))
            or route.grouped_generation < 1
        ):
            raise ValueError("prefilled grouped generation must be a positive integer")
    if not isinstance(route.defer_external_buffer_eval, bool):
        raise ValueError("defer_external_buffer_eval must be a boolean")
    if route.position_major_moe_output is not None:
        shape = tuple(getattr(route.position_major_moe_output, "shape", ()))
        if shape not in {(1, 7168), (7168,)}:
            raise ValueError("position-major MoE output must have hidden shape")
        for name, value in (
            ("position_major_expert_load_ms", route.position_major_expert_load_ms),
            ("position_major_compute_ms", route.position_major_compute_ms),
        ):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float, np.number))
                or not np.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be finite and non-negative")


def finish_layer_from_precomputed_route(
    prepared: LayerRouterPreparation, route: PrecomputedRoute
) -> tuple[mx.array, mx.array, KDAState | MLAState | MLALatentState, dict]:
    """Resume one prepared layer with an exact, validated route result."""
    if not isinstance(prepared, LayerRouterPreparation):
        raise ValueError("prepared layer must be a LayerRouterPreparation")
    if prepared._continuation is None or prepared._finished:
        raise ValueError("prepared layer is not available for a single finish")
    _validate_precomputed_route(prepared, route)
    prepared._finished = True
    try:
        prepared._continuation.send(route)
    except StopIteration as stopped:
        result = stopped.value
    else:
        raise RuntimeError("staged layer did not complete after route selection")
    if not isinstance(result, tuple) or len(result) != 4:
        raise RuntimeError("staged layer returned an invalid completion result")
    return result


def run_layer(
    layer: int,
    hidden: mx.array,
    block_residual: mx.array,
    cache_dir: Path,
    attention_state: KDAState | MLAState | MLALatentState | None = None,
    top_k: int = 16,
    use_mla_latent: bool = False,
    prefetcher: ExpertPrefetcher | None = None,
    total_layers: int = 93,
    expert_cache: ExpertCache | None = None,
    batch_expert_reads: bool = False,
    synchronize_stages: bool = False,
    mmap_expert_reads: bool = False,
    batch_expert_compute: bool = False,
    parallel_expert_read_workers: int = 16,
    cache_layer_bundle: bool = True,
    collect_diagnostics: bool = True,
    coalesce_parallel_expert_reads: bool = True,
    cache_expert_read_plans: bool = True,
    overlap_static_moe: bool = True,
    fuse_kda_qkv: bool = False,
    external_expert_ingestion: bool = False,
    direct_grouped_expert_ingestion: bool = False,
    indexed_expert_ingestion: bool = False,
    mmap_whole_shard_expert_ingestion: bool = False,
    grouped_expert_batch: object | None = None,
    double_buffered_grouped: bool = False,
    profile_router: bool = False,
    profile_upstream: bool = False,
    profile_attention: bool = False,
    profile_routed_experts: bool = False,
    routed_expert_observer: Callable[[dict], None] | None = None,
) -> tuple[mx.array, mx.array, KDAState | MLAState | MLALatentState, dict]:
    """Execute one complete layer with the unchanged monolithic schedule."""
    prepared = prepare_layer_router_input(
        layer,
        hidden,
        block_residual,
        cache_dir,
        attention_state=attention_state,
        top_k=top_k,
        use_mla_latent=use_mla_latent,
        prefetcher=prefetcher,
        total_layers=total_layers,
        expert_cache=expert_cache,
        batch_expert_reads=batch_expert_reads,
        synchronize_stages=synchronize_stages,
        mmap_expert_reads=mmap_expert_reads,
        batch_expert_compute=batch_expert_compute,
        parallel_expert_read_workers=parallel_expert_read_workers,
        cache_layer_bundle=cache_layer_bundle,
        collect_diagnostics=collect_diagnostics,
        coalesce_parallel_expert_reads=coalesce_parallel_expert_reads,
        cache_expert_read_plans=cache_expert_read_plans,
        overlap_static_moe=overlap_static_moe,
        fuse_kda_qkv=fuse_kda_qkv,
        external_expert_ingestion=external_expert_ingestion,
        direct_grouped_expert_ingestion=direct_grouped_expert_ingestion,
        indexed_expert_ingestion=indexed_expert_ingestion,
        mmap_whole_shard_expert_ingestion=mmap_whole_shard_expert_ingestion,
        grouped_expert_batch=grouped_expert_batch,
        double_buffered_grouped=double_buffered_grouped,
        profile_router=profile_router,
        profile_upstream=profile_upstream,
        profile_attention=profile_attention,
        profile_routed_experts=profile_routed_experts,
        routed_expert_observer=routed_expert_observer,
    )
    route_started = time.perf_counter()
    if prepared.profile_router:
        chosen, weights, router_profile = profile_choose_experts(
            prepared.moe_input, prepared.gate, prepared.correction
        )
    else:
        chosen, weights = choose_experts(
            prepared.moe_input, prepared.gate, prepared.correction
        )
        router_profile = None
    route = PrecomputedRoute(
        chosen=chosen,
        route_weights=weights,
        router_profile=router_profile,
        route_ms=(time.perf_counter() - route_started) * 1000,
    )
    return finish_layer_from_precomputed_route(prepared, route)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first", type=int, default=1)
    parser.add_argument("--last", type=int, default=5)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    parser.add_argument(
        "--mmap-whole-shard",
        action="store_true",
        help="default-off exact candidate: use whole-shard zero-copy expert views",
    )
    parser.add_argument(
        "--mla-latent",
        action="store_true",
        help="use mla_latent.py's compressed-latent, matrix-absorbed MLA "
        "cache (mla_latent_absorbed_step) instead of the eager reconstructed "
        "KV cache (mla.mla_step). Default: off, reproduces the original "
        "eager-cache behaviour unchanged.",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="cross-layer expert prefetch (expert_prefetch.py): predict "
        "layer+1's top --prefetch-topk experts from this layer's post-"
        "attention hidden state and layer+1's real router gate, and "
        "background-read their bytes while this layer's own routing/expert-"
        "load/compute runs. Default: off, reproduces the original per-layer "
        "cold-read behaviour unchanged.",
    )
    parser.add_argument(
        "--prefetch-topk",
        type=int,
        default=16,
        help="number of experts to over-fetch per predicted layer (16=no "
        "over-fetch, higher trades wasted bytes for hit-rate recall)",
    )
    parser.add_argument(
        "--expert-cache",
        action="store_true",
        help="cache LIVE mx.array routed-expert arrays across layers/tokens "
        "(expert_cache.py): a hit skips the disk read, NumPy copy, AND "
        "mx.array construction entirely. Default: off, reproduces the "
        "original per-layer cold-read behaviour unchanged.",
    )
    parser.add_argument(
        "--expert-cache-gib", type=float, default=8.0,
        help="expert cache capacity in GiB (interchangeable with "
        "--expert-cache-experts-per-layer at exactly 16.734375 MiB/expert; "
        "only used with --expert-cache)",
    )
    parser.add_argument(
        "--expert-cache-experts-per-layer", type=float, default=None,
        help="expert cache capacity in experts held per MoE layer on "
        "average, instead of --expert-cache-gib (mutually exclusive)",
    )
    parser.add_argument(
        "--expert-cache-policy",
        choices=("lru", "heuristic", "layer_heuristic"),
        default="lru",
        help="eviction policy: lru (plain least-recently-used) or heuristic "
        "(recency+frequency+depth-bias, see expert_cache.py)",
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    rng = np.random.default_rng(20260727)
    hidden = mx.array(rng.standard_normal(7168), dtype=mx.float16)
    # Synthetic saved prefix from the preceding Attention Residual block.
    block_residual = mx.array(
        rng.standard_normal((1, 7168)), dtype=mx.float16
    )
    prefetcher = (
        ExpertPrefetcher(args.cache, topk=args.prefetch_topk)
        if args.prefetch
        else None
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
        total_layers=args.last + 1,
    )
    records = []
    run_started = time.perf_counter()
    for layer in range(args.first, args.last + 1):
        hidden, block_residual, _, record = run_layer(
            layer,
            hidden,
            block_residual,
            args.cache,
            use_mla_latent=args.mla_latent,
            prefetcher=prefetcher,
            total_layers=args.last + 1,
            expert_cache=expert_cache,
            external_expert_ingestion=args.mmap_whole_shard,
            mmap_whole_shard_expert_ingestion=args.mmap_whole_shard,
        )
        records.append(record)
        print(
            f"layer={layer} attention={record['attention']} "
            f"experts={record['chosen_experts']} "
            f"attention_ms={record['attention_ms']:.2f} "
            f"moe_ms={record['moe_compute_ms']:.2f} "
            f"finite={record['output_finite']}"
        )
        mx.clear_cache()
    result = {
        "scope": (
            f"Consecutive official layers with deterministic synthetic Layer "
            f"{args.first} input and a synthetic saved earlier Attention Residual prefix"
        ),
        "first_layer": args.first,
        "last_layer": args.last,
        "layers": records,
        "final_output_l2": records[-1]["output_l2"],
        "all_finite": all(record["output_finite"] for record in records),
        "wall_time_ms": (time.perf_counter() - run_started) * 1000,
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
    }
    if prefetcher is not None:
        result["prefetch"] = prefetcher.summary()
        prefetcher.shutdown()
    if expert_cache is not None:
        result["expert_cache"] = expert_cache.summary()
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
