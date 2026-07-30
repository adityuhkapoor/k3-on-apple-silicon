#!/usr/bin/env python3
"""Run two real token embeddings through a recurrent K3 decoder window."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, run_layer
from benchmark_token_window import BOS_TOKEN_ID, load_embedding, run_layer0
from kda import KDAState
from mla import MLAState


EOS_TOKEN_ID = 163586


def run_token(
    token_id: int,
    last: int,
    cache: Path,
    states: list[KDAState | MLAState] | None = None,
) -> tuple[mx.array, list[KDAState | MLAState], list[dict]]:
    hidden = load_embedding(cache, token_id)
    layer0_state = None if states is None else states[0]
    hidden, block_residual, next_state, record = run_layer0(
        hidden, cache, layer0_state
    )
    next_states: list[KDAState | MLAState] = [next_state]
    records = [record]
    mx.clear_cache()
    for layer in range(1, last + 1):
        attention_state = None if states is None else states[layer]
        hidden, block_residual, next_state, record = run_layer(
            layer, hidden, block_residual, cache, attention_state
        )
        next_states.append(next_state)
        records.append(record)
        mx.clear_cache()
    return hidden, next_states, records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--first-token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--second-token-id", type=int, default=EOS_TOKEN_ID)
    parser.add_argument("--last", type=int, default=9)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()
    started = time.perf_counter()

    first_output, first_states, first_records = run_token(
        args.first_token_id, args.last, args.cache
    )
    second_output, second_states, second_records = run_token(
        args.second_token_id, args.last, args.cache, first_states
    )
    stateless_output, _, _ = run_token(args.second_token_id, args.last, args.cache)
    mx.eval(first_output, second_output, stateless_output)
    first_np = np.asarray(first_output)
    second_np = np.asarray(second_output)
    stateless_np = np.asarray(stateless_output)
    state_shapes = []
    for state in second_states:
        if isinstance(state, KDAState):
            state_shapes.append(
                {
                    "kind": "kda",
                    "recurrent": list(state.recurrent.shape),
                    "conv_history": list(state.q_conv.shape),
                }
            )
        else:
            state_shapes.append(
                {
                    "kind": "mla",
                    "keys": list(state.keys.shape),
                    "values": list(state.values.shape),
                }
            )
    result = {
        "scope": (
            "Official BOS then EOS embedding through dense Layer 0 and "
            f"MoE Layers 1-{args.last}, preserving every attention state"
        ),
        "first_token_id": args.first_token_id,
        "second_token_id": args.second_token_id,
        "last_layer": args.last,
        "first_layers": first_records,
        "second_layers": second_records,
        "first_output_finite": bool(np.isfinite(first_np).all()),
        "second_output_finite": bool(np.isfinite(second_np).all()),
        "second_history_effect_l2": float(
            np.linalg.norm(second_np - stateless_np)
        ),
        "first_to_second_change_l2": float(np.linalg.norm(second_np - first_np)),
        "state_shapes_after_second_token": state_shapes,
        "wall_time_ms_including_stateless_oracle": (
            time.perf_counter() - started
        )
        * 1000,
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
    }
    print(
        f"tokens={args.first_token_id},{args.second_token_id} "
        f"layers=0-{args.last} first_finite={result['first_output_finite']} "
        f"second_finite={result['second_output_finite']}"
    )
    print(
        f"second_history_effect_l2={result['second_history_effect_l2']:.6g} "
        f"first_to_second_change_l2={result['first_to_second_change_l2']:.6g} "
        f"wall_ms={result['wall_time_ms_including_stateless_oracle']:.2f}"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
