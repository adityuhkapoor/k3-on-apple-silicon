"""Exact, transactional layer-major verification of already-proposed tokens.

This is deliberately a correctness scaffold, not a speculative decoder: it
does not own a draft model.  Given token IDs proposed elsewhere, it evaluates
the real K3 target in layer-major order while preserving the single-position
arithmetic and recurrence order used by ``WarmContext._run_token_step``.

The caller gets a new attention-state mapping and may commit it only for the
accepted prefix.  The input mapping is never mutated.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from typing import Callable

import mlx.core as mx
import numpy as np

from benchmark_multilayer import (
    PrecomputedRoute,
    choose_experts_coalesced,
    finish_layer_from_precomputed_route,
    prepare_layer_router_input,
    run_layer,
    sort_and_truncate_route,
)
from benchmark_moe_packed import (
    finish_routed_sum,
    load_packed_experts,
    prepare_selected_moe,
    routed_experts_position_major,
)
from expert_cache import ExpertCache
from benchmark_token_window import load_embedding, run_layer0
from generate_token import apply_exit_path, top_candidates
from golden.runtime_capture import recurrent_state_root, routes_root
from safetensor_reader import get_shard
from cross_tokenizer_speculative import (
    SpeculativeResult,
    TextDraftModel,
    verify_and_commit_cross_tokenizer,
)


@dataclass(frozen=True)
class PerfectDraftTelemetry:
    window_length: int
    layers: int
    recurrent_steps_per_layer: int
    execution_order: str = "layer_major_position_sequential"
    grouped_positions: bool = False
    coalesced_router_scoring: bool = False
    unique_grouped_ingestion: bool = False
    position_major_moe: bool = False


def speculate_cross_tokenizer(
    ctx,
    context_token_ids: list[int],
    drafter: TextDraftModel,
    *,
    last_layer: int,
    width: int = 2,
    enabled: bool = False,
    coalesced_router_scoring: bool = False,
) -> SpeculativeResult:
    """Default-off Deltafin-inspired proposal seam around the exact verifier.

    The caller supplies a context whose K3 recurrent state is immediately
    before the final (pending) ``context_token_ids`` entry. The verifier
    remains the layer-major K3 implementation in this module; only a complete,
    target-produced state mapping is installed.
    """
    return verify_and_commit_cross_tokenizer(
        ctx,
        context_token_ids,
        drafter,
        width=width,
        last_layer=last_layer,
        enabled=enabled,
        verify=lambda verify_ctx, token_ids, **kwargs: verify_layer_major_exact(
            verify_ctx,
            token_ids,
            coalesced_router_scoring=coalesced_router_scoring,
            **kwargs,
        ),
    )


def verify_layer_major_exact(
    ctx,
    token_ids: list[int],
    *,
    last_layer: int,
    top_k: int = 16,
    external_expert_ingestion: bool = True,
    direct_grouped_expert_ingestion: bool = True,
    batch_expert_compute: bool = False,
    coalesced_router_scoring: bool = False,
    unique_grouped_ingestion: bool = False,
    position_major_moe: bool = False,
    expert_cache: ExpertCache | None = None,
    clear_expert_cache_per_layer: bool = False,
    include_routes: bool = True,
    include_observables: bool = True,
    on_layer_position: Callable[[int, int, dict], None] | None = None,
    capture_target_layer_ids: tuple[int, ...] = (),
) -> dict:
    """Evaluate a proposed token window without mutating ``ctx`` state.

    Positions remain sequential *inside every layer*, which is required by
    KDA/MLA recurrence.  Layers are outermost, allowing later candidates to
    replace a layer's per-position MoE loop with a proven position-major
    operator.  Until then telemetry states ``grouped_positions=False`` so
    this scaffold cannot be mistaken for the optimization itself.
    """
    if not token_ids:
        raise ValueError("token_ids must contain at least one proposed token")
    if direct_grouped_expert_ingestion and not external_expert_ingestion:
        raise ValueError("direct grouped ingestion requires external ingestion")
    if direct_grouped_expert_ingestion and batch_expert_compute:
        raise ValueError(
            "batch expert compute is incompatible with the single-slot direct "
            "grouped buffer; use the non-grouped candidate path"
        )
    if coalesced_router_scoring and top_k != 16:
        raise ValueError("coalesced router scoring requires top_k=16")
    if unique_grouped_ingestion:
        if not coalesced_router_scoring:
            raise ValueError("unique grouped ingestion requires coalesced router staging")
        if not direct_grouped_expert_ingestion or not external_expert_ingestion:
            raise ValueError("unique grouped ingestion requires direct external ingestion")
        if batch_expert_compute:
            raise ValueError("unique grouped ingestion is incompatible with batch expert compute")
        try:
            from external_expert_reader import UnionGroupedExpertBatch
        except ImportError as exc:
            raise RuntimeError("union grouped native API is unavailable") from exc
        if UnionGroupedExpertBatch is None:
            raise RuntimeError("union grouped native API is unavailable")
    if position_major_moe:
        if not coalesced_router_scoring:
            raise ValueError("position-major MoE requires coalesced router staging")
        if direct_grouped_expert_ingestion or external_expert_ingestion:
            raise ValueError(
                "position-major MoE candidate currently requires the ordinary "
                "packed expert loader; disable direct/external ingestion"
            )
        if batch_expert_compute or unique_grouped_ingestion:
            raise ValueError("position-major MoE cannot combine with another MoE candidate")

    started = time.perf_counter()
    states = dict(ctx.attention_state_by_layer)
    grouped_batch = (
        ctx._get_grouped_expert_batch() if direct_grouped_expert_ingestion else None
    )
    union_batch = None
    union_stats = None
    if unique_grouped_ingestion:
        union_batch = UnionGroupedExpertBatch(len(token_ids))
    hiddens = [load_embedding(ctx.cache_dir, int(token_id)) for token_id in token_ids]
    capture_ids = frozenset(int(layer) for layer in capture_target_layer_ids)
    if any(layer < 0 or layer >= last_layer + 1 for layer in capture_ids):
        raise ValueError("capture target layer id is outside executed depth")
    target_hidden_by_position: list[dict[int, mx.array]] = [
        {} for _ in token_ids
    ]
    residuals: list[mx.array] = []
    records_by_position: list[list[dict]] = [[] for _ in token_ids]
    states_by_position: list[dict] = [dict() for _ in token_ids]

    layer0_state = states.get(0)
    for position, hidden in enumerate(hiddens):
        hidden, residual, layer0_state, record = run_layer0(
            hidden,
            ctx.cache_dir,
            state=layer0_state,
            cache_layer_bundle=True,
        )
        hiddens[position] = hidden
        if 0 in capture_ids:
            target_hidden_by_position[position][0] = hidden
        residuals.append(residual)
        records_by_position[position].append(record)
        states_by_position[position][0] = layer0_state
        if on_layer_position is not None:
            on_layer_position(0, position, record)
    states[0] = layer0_state

    for layer in range(1, last_layer + 1):
        layer_state = states.get(layer)
        if coalesced_router_scoring:
            prepared_positions = []
            for position in range(len(token_ids)):
                prepared = prepare_layer_router_input(
                    layer,
                    hiddens[position],
                    residuals[position],
                    ctx.cache_dir,
                    attention_state=layer_state,
                    top_k=top_k,
                    total_layers=last_layer + 1,
                    cache_layer_bundle=True,
                    coalesce_parallel_expert_reads=True,
                    cache_expert_read_plans=True,
                    overlap_static_moe=True,
                    external_expert_ingestion=external_expert_ingestion,
                    direct_grouped_expert_ingestion=direct_grouped_expert_ingestion,
                    batch_expert_compute=batch_expert_compute,
                    expert_cache=expert_cache,
                    grouped_expert_batch=grouped_batch,
                    collect_diagnostics=not unique_grouped_ingestion,
                )
                prepared_positions.append(prepared)
                # KDA/MLA state is advanced while preparing every position;
                # only route evaluation is deferred.
                layer_state = prepared.next_attention_state
                states_by_position[position][layer] = layer_state

            first = prepared_positions[0]
            if any(
                prepared.gate is not first.gate
                or prepared.correction is not first.correction
                for prepared in prepared_positions[1:]
            ):
                raise RuntimeError(
                    "coalesced router scoring requires one shared layer gate and correction"
                )
            route_started = time.perf_counter()
            routes = choose_experts_coalesced(
                [prepared.moe_input for prepared in prepared_positions],
                first.gate,
                first.correction,
            )
            route_ms_each = (
                (time.perf_counter() - route_started) * 1000 / len(prepared_positions)
            )
            prefilled_arrays_by_position = [None] * len(prepared_positions)
            union_generation = None
            position_major_outputs = [None] * len(prepared_positions)
            position_major_load_ms = None
            position_major_compute_ms = None
            if position_major_moe:
                # Load each distinct expert once for this layer, then execute
                # the exact route order through the verified position-major
                # operator.  The ordinary per-position continuation remains
                # responsible for residual/state advancement.
                position_major_load_started = time.perf_counter()
                path = ctx.cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"
                shard = get_shard(path)
                block = f"language_model.model.layers.{layer}.block_sparse_moe"
                route_details = [
                    sort_and_truncate_route(chosen, weights, top_k)
                    for chosen, weights in routes
                ]
                unique_ids = list(dict.fromkeys(
                    int(expert)
                    for *_ignored, compute_ids, _compute_weights in route_details
                    for expert in compute_ids
                ))
                loaded = load_packed_experts(
                    shard, unique_ids, f"{block}.experts", evaluate=False
                )
                position_major_load_ms = (
                    time.perf_counter() - position_major_load_started
                ) * 1000
                stacked = {
                    name: mx.stack([
                        mx.stack([loaded[int(expert)][name] for expert in detail[3]])
                        for detail in route_details
                    ])
                    for name in (
                        "w1_packed", "w1_scale", "w2_packed",
                        "w2_scale", "w3_packed", "w3_scale",
                    )
                }
                latents_and_shared = [
                    prepare_selected_moe(
                        prepared.moe_input[None, :],
                        prepared.routed_down,
                        prepared.shared_gate,
                        prepared.shared_up,
                        prepared.shared_down,
                    )
                    for prepared in prepared_positions
                ]
                latents = mx.concatenate([item[0] for item in latents_and_shared], axis=0)
                # Quantized linear helpers may retain singleton batch axes;
                # normalize only the candidate's batched view, never the
                # position-local continuation operands.
                latents = mx.reshape(latents, (len(prepared_positions), -1))
                weights_matrix = np.stack([detail[4] for detail in route_details])
                position_major_started = time.perf_counter()
                routed_sums = routed_experts_position_major(
                    latents, stacked, weights_matrix
                )
                position_major_outputs = [
                    finish_routed_sum(
                        routed_sums[position],
                        prepared.routed_up,
                        prepared.routed_norm,
                        latents_and_shared[position][1],
                    )
                    for position, prepared in enumerate(prepared_positions)
                ]
                mx.eval(*position_major_outputs)
                position_major_compute_ms = (
                    time.perf_counter() - position_major_started
                ) * 1000
            if unique_grouped_ingestion:
                path = ctx.cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"
                shard = get_shard(path)
                block = f"language_model.model.layers.{layer}.block_sparse_moe"
                # The shard-relative record planner is the authoritative
                # source of offsets; use the same helper as run_layer rather
                # than reconstructing tensor layout from names.
                from benchmark_multilayer import _plan_for

                flat_offsets = []
                for chosen, _weights in routes:
                    _chosen_sorted, _weights_sorted, _effective, compute_ids, _compute_weights = sort_and_truncate_route(
                        chosen, _weights, top_k
                    )
                    flat_offsets.extend(
                        _plan_for(
                            shard,
                            int(expert),
                            f"{block}.experts",
                        ).absolute_start
                        for expert in compute_ids
                    )
                union_generation = union_batch.fill(
                    [shard.fileno()] * len(flat_offsets), flat_offsets
                )
                union_stats = dict(union_batch.stats())
                union_arrays = union_batch.arrays()
                for position in range(len(prepared_positions)):
                    prefilled_arrays_by_position[position] = tuple(
                        array[position] for array in union_arrays
                    )
            for position, (prepared, (chosen, route_weights)) in enumerate(
                zip(prepared_positions, routes)
            ):
                hidden, residual, _next_state, record = finish_layer_from_precomputed_route(
                    prepared,
                    PrecomputedRoute(
                        chosen=chosen,
                        route_weights=route_weights,
                        route_ms=route_ms_each,
                        grouped_arrays=prefilled_arrays_by_position[position],
                        grouped_generation=union_generation,
                        defer_external_buffer_eval=unique_grouped_ingestion,
                        position_major_moe_output=position_major_outputs[position],
                        position_major_expert_load_ms=position_major_load_ms,
                        position_major_compute_ms=position_major_compute_ms,
                    ),
                )
                hiddens[position] = hidden
                if layer in capture_ids:
                    target_hidden_by_position[position][layer] = hidden
                residuals[position] = residual
                records_by_position[position].append(record)
                if on_layer_position is not None:
                    on_layer_position(layer, position, record)
            if unique_grouped_ingestion:
                # The union bank is filled once for the whole layer and is
                # immutable until the next layer. Evaluate all position
                # outputs together, removing the prior per-position barrier
                # without changing any position-local arithmetic or order.
                mx.eval(*hiddens, *residuals)
            states[layer] = layer_state
            if clear_expert_cache_per_layer and expert_cache is not None:
                expert_cache.clear()
            continue
        for position in range(len(token_ids)):
            hidden, residual, layer_state, record = run_layer(
                layer,
                hiddens[position],
                residuals[position],
                ctx.cache_dir,
                attention_state=layer_state,
                top_k=top_k,
                total_layers=last_layer + 1,
                cache_layer_bundle=True,
                collect_diagnostics=True,
                coalesce_parallel_expert_reads=True,
                cache_expert_read_plans=True,
                overlap_static_moe=True,
                external_expert_ingestion=external_expert_ingestion,
                direct_grouped_expert_ingestion=direct_grouped_expert_ingestion,
                batch_expert_compute=batch_expert_compute,
                expert_cache=expert_cache,
                grouped_expert_batch=grouped_batch,
            )
            hiddens[position] = hidden
            if layer in capture_ids:
                target_hidden_by_position[position][layer] = hidden
            residuals[position] = residual
            records_by_position[position].append(record)
            states_by_position[position][layer] = layer_state
            if on_layer_position is not None:
                on_layer_position(layer, position, record)
        states[layer] = layer_state
        if clear_expert_cache_per_layer and expert_cache is not None:
            expert_cache.clear()

    steps = []
    for position, (token_id, hidden, residual, layer_records) in enumerate(
        zip(token_ids, hiddens, residuals, records_by_position)
    ):
        logits, _exit_info = apply_exit_path(
            hidden,
            residual,
            ctx.cache_dir,
            cache_weight_bundle=True,
        )
        mx.eval(logits, hidden)
        candidates = top_candidates(logits, ctx.tokenizer, 5)
        steps.append(
            {
                "step": position,
                "token_id_in": int(token_id),
                "predicted_next_token_id": int(candidates[0]["token_id"]),
                "top5": candidates if include_observables else None,
                "final_hidden_sha256": (
                    hashlib.sha256(np.asarray(hidden).tobytes()).hexdigest()
                    if include_observables
                    else None
                ),
                "logits_sha256": (
                    hashlib.sha256(np.asarray(logits).tobytes()).hexdigest()
                    if include_observables
                    else None
                ),
                "chosen_experts_by_layer": (
                    {
                        str(record["layer"]): record["chosen_experts"]
                        for record in layer_records
                        if "chosen_experts" in record
                    }
                    if include_observables and include_routes
                    else None
                ),
                "routes_sha256": (
                    routes_root(layer_records, step=position)
                    if include_observables
                    else None
                ),
            }
        )

    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "steps": steps,
        "target_hidden_by_position": target_hidden_by_position,
        "attention_state_by_layer": states,
        # Position i is the complete recurrent state after evaluating
        # token_ids[i]. Values are immutable/reference snapshots, not array
        # clones, so an accepted speculative prefix can commit without replay.
        "attention_state_by_position": states_by_position,
        # Bind every accepted-prefix position, not only the final state.  A
        # verifier that checks just the last root could otherwise miss a
        # candidate that diverges and later converges.  Keep the roots
        # position-indexed so speculative promotion can compare the exact
        # recurrent trajectory before committing a prefix.
        "kda_state_roots_by_position": [
            recurrent_state_root(position_states, state_kind="kda", step=position)
            if any(type(state).__name__ == "KDAState" for state in position_states.values())
            else None
            for position, position_states in enumerate(states_by_position)
        ] if include_observables else None,
        "mla_state_roots_by_position": [
            recurrent_state_root(position_states, state_kind="mla", step=position)
            if any(type(state).__name__ in {"MLAState", "MLALatentState"} for state in position_states.values())
            else None
            for position, position_states in enumerate(states_by_position)
        ] if include_observables else None,
        "kda_state_root_sha256": (
            recurrent_state_root(states, state_kind="kda", step=len(token_ids) - 1)
            if include_observables
            else None
        ),
        "mla_state_root_sha256": (
            recurrent_state_root(states, state_kind="mla", step=len(token_ids) - 1)
            if include_observables
            else None
        ),
        "wall_time_ms": elapsed_ms,
        "union_ingestion_stats": union_stats,
        "telemetry": PerfectDraftTelemetry(
            window_length=len(token_ids),
            layers=last_layer + 1,
            recurrent_steps_per_layer=len(token_ids),
            execution_order=(
                "layer_major_position_router_coalesced"
                if coalesced_router_scoring
                else "layer_major_position_sequential"
            ),
            # Only router score materialization is coalesced here. Expert
            # arithmetic and recurrent position advancement remain sequential.
            grouped_positions=False,
            coalesced_router_scoring=coalesced_router_scoring,
            unique_grouped_ingestion=unique_grouped_ingestion,
            position_major_moe=position_major_moe,
        ),
    }
