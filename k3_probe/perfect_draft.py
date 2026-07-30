"""Exact, non-mutating layer-major verification of already-proposed tokens.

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

from benchmark_multilayer import run_layer
from benchmark_token_window import load_embedding, run_layer0
from generate_token import apply_exit_path, top_candidates
from golden.runtime_capture import recurrent_state_root, routes_root


@dataclass(frozen=True)
class PerfectDraftTelemetry:
    window_length: int
    layers: int
    recurrent_steps_per_layer: int
    execution_order: str = "layer_major_position_sequential"
    grouped_positions: bool = False


def verify_layer_major_exact(
    ctx,
    token_ids: list[int],
    *,
    last_layer: int,
    top_k: int = 16,
    external_expert_ingestion: bool = True,
    direct_grouped_expert_ingestion: bool = True,
    include_routes: bool = True,
    on_layer_position: Callable[[int, int, dict], None] | None = None,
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

    started = time.perf_counter()
    states = dict(ctx.attention_state_by_layer)
    grouped_batch = (
        ctx._get_grouped_expert_batch() if direct_grouped_expert_ingestion else None
    )
    hiddens = [load_embedding(ctx.cache_dir, int(token_id)) for token_id in token_ids]
    residuals: list[mx.array] = []
    records_by_position: list[list[dict]] = [[] for _ in token_ids]

    layer0_state = states.get(0)
    for position, hidden in enumerate(hiddens):
        hidden, residual, layer0_state, record = run_layer0(
            hidden,
            ctx.cache_dir,
            state=layer0_state,
            cache_layer_bundle=True,
        )
        hiddens[position] = hidden
        residuals.append(residual)
        records_by_position[position].append(record)
        if on_layer_position is not None:
            on_layer_position(0, position, record)
    states[0] = layer0_state

    for layer in range(1, last_layer + 1):
        layer_state = states.get(layer)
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
                grouped_expert_batch=grouped_batch,
            )
            hiddens[position] = hidden
            residuals[position] = residual
            records_by_position[position].append(record)
            if on_layer_position is not None:
                on_layer_position(layer, position, record)
        states[layer] = layer_state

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
                "top5": candidates,
                "final_hidden_sha256": hashlib.sha256(
                    np.asarray(hidden).tobytes()
                ).hexdigest(),
                "logits_sha256": hashlib.sha256(
                    np.asarray(logits).tobytes()
                ).hexdigest(),
                "chosen_experts_by_layer": (
                    {
                        str(record["layer"]): record["chosen_experts"]
                        for record in layer_records
                        if "chosen_experts" in record
                    }
                    if include_routes
                    else None
                ),
                "routes_sha256": routes_root(layer_records, step=position),
            }
        )

    elapsed_ms = (time.perf_counter() - started) * 1000
    return {
        "steps": steps,
        "attention_state_by_layer": states,
        "kda_state_root_sha256": recurrent_state_root(
            states, state_kind="kda", step=len(token_ids) - 1
        ),
        "mla_state_root_sha256": recurrent_state_root(
            states, state_kind="mla", step=len(token_ids) - 1
        ),
        "wall_time_ms": elapsed_ms,
        "telemetry": PerfectDraftTelemetry(
            window_length=len(token_ids),
            layers=last_layer + 1,
            recurrent_steps_per_layer=len(token_ids),
        ),
    }
