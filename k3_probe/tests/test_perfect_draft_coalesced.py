"""Synthetic schedule checks for perfect_draft's experimental router seam."""

from types import SimpleNamespace

import numpy as np
import pytest

import perfect_draft


def _route_for(hidden):
    base = int(hidden[0]) % 32
    chosen = np.arange(base, base + 16, dtype=np.int64)
    weights = np.linspace(1.0, 16.0, 16, dtype=np.float32)
    weights /= weights.sum()
    return chosen, weights


def _install_synthetic_runtime(monkeypatch, *, distinct_gates=False):
    shared_gate = object()
    shared_correction = object()
    prepared_calls = []
    finish_calls = []

    def embedding(_cache_dir, token_id):
        return np.array([token_id], dtype=np.float32)

    def layer0(hidden, _cache_dir, *, state=None, **_kwargs):
        next_state = (0 if state is None else state) + 1
        return hidden + 1, np.zeros((0, 1), dtype=np.float32), next_state, {"layer": 0}

    def run_layer(layer, hidden, residual, _cache_dir, *, attention_state=None, **_kwargs):
        state = 0 if attention_state is None else attention_state
        chosen, weights = _route_for(hidden)
        return (
            hidden + layer + state,
            residual + 1,
            state + 1,
            {
                "layer": layer,
                "chosen_experts": chosen.tolist(),
                "route_weights": weights.tolist(),
            },
        )

    def prepare(layer, hidden, residual, _cache_dir, *, attention_state=None, **_kwargs):
        state = 0 if attention_state is None else attention_state
        prepared_calls.append((layer, int(hidden[0]), state))
        return SimpleNamespace(
            moe_input=hidden,
            gate=(object() if distinct_gates else shared_gate),
            correction=shared_correction,
            next_attention_state=state + 1,
            hidden=hidden,
            residual=residual,
            layer=layer,
            state=state,
        )

    def coalesced(moe_inputs, gate, correction):
        assert gate is shared_gate
        assert correction is shared_correction
        return [_route_for(hidden) for hidden in moe_inputs]

    def finish(prepared, route):
        expected_ids, expected_weights = _route_for(prepared.hidden)
        np.testing.assert_array_equal(route.chosen, expected_ids)
        np.testing.assert_array_equal(route.route_weights, expected_weights)
        finish_calls.append((prepared.layer, int(prepared.hidden[0]), prepared.state))
        return (
            prepared.hidden + prepared.layer + prepared.state,
            prepared.residual + 1,
            prepared.next_attention_state,
            {
                "layer": prepared.layer,
                "chosen_experts": route.chosen.tolist(),
                "route_weights": route.route_weights.tolist(),
            },
        )

    monkeypatch.setattr(perfect_draft, "load_embedding", embedding)
    monkeypatch.setattr(perfect_draft, "run_layer0", layer0)
    monkeypatch.setattr(perfect_draft, "run_layer", run_layer)
    monkeypatch.setattr(perfect_draft, "prepare_layer_router_input", prepare)
    monkeypatch.setattr(perfect_draft, "choose_experts_coalesced", coalesced)
    monkeypatch.setattr(perfect_draft, "finish_layer_from_precomputed_route", finish)
    monkeypatch.setattr(perfect_draft, "apply_exit_path", lambda hidden, residual, *_a, **_k: (hidden + residual.sum(), {}))
    monkeypatch.setattr(perfect_draft, "top_candidates", lambda logits, *_a, **_k: [{"token_id": int(logits[0])}])
    monkeypatch.setattr(perfect_draft, "recurrent_state_root", lambda states, **_k: repr(sorted(states.items())))
    monkeypatch.setattr(perfect_draft, "routes_root", lambda records, **_k: repr(records))
    monkeypatch.setattr(perfect_draft.mx, "eval", lambda *_values: None)
    return prepared_calls, finish_calls


@pytest.mark.parametrize("width", [1, 2, 8])
def test_coalesced_perfect_draft_matches_monolithic_and_preserves_position_order(
    monkeypatch, width
):
    prepared_calls, finish_calls = _install_synthetic_runtime(monkeypatch)
    ctx = SimpleNamespace(
        cache_dir="synthetic",
        attention_state_by_layer={},
        _get_grouped_expert_batch=lambda: object(),
        tokenizer=object(),
    )
    token_ids = list(range(10, 10 + width))

    baseline = perfect_draft.verify_layer_major_exact(
        ctx, token_ids, last_layer=2, direct_grouped_expert_ingestion=False
    )
    coalesced = perfect_draft.verify_layer_major_exact(
        ctx,
        token_ids,
        last_layer=2,
        direct_grouped_expert_ingestion=False,
        coalesced_router_scoring=True,
    )

    assert coalesced["steps"] == baseline["steps"]
    assert coalesced["attention_state_by_layer"] == baseline["attention_state_by_layer"]
    assert prepared_calls == [
        (1, token_id + 1, position)
        for position, token_id in enumerate(token_ids)
    ] + [
        (2, token_id + 2 + position, position)
        for position, token_id in enumerate(token_ids)
    ]
    assert finish_calls == prepared_calls
    assert coalesced["telemetry"].grouped_positions is False
    assert coalesced["telemetry"].coalesced_router_scoring is True
    assert baseline["telemetry"].grouped_positions is False
    assert baseline["telemetry"].coalesced_router_scoring is False


def test_coalesced_perfect_draft_fails_closed_for_unsupported_top_k(monkeypatch):
    _install_synthetic_runtime(monkeypatch)
    ctx = SimpleNamespace(
        cache_dir="synthetic",
        attention_state_by_layer={},
        _get_grouped_expert_batch=lambda: object(),
        tokenizer=object(),
    )

    with pytest.raises(ValueError, match="top_k=16"):
        perfect_draft.verify_layer_major_exact(
            ctx,
            [10],
            last_layer=1,
            top_k=8,
            direct_grouped_expert_ingestion=False,
            coalesced_router_scoring=True,
        )


def test_coalesced_perfect_draft_rejects_nonshared_layer_router(monkeypatch):
    _install_synthetic_runtime(monkeypatch, distinct_gates=True)
    ctx = SimpleNamespace(
        cache_dir="synthetic",
        attention_state_by_layer={},
        _get_grouped_expert_batch=lambda: object(),
        tokenizer=object(),
    )

    with pytest.raises(RuntimeError, match="shared layer gate"):
        perfect_draft.verify_layer_major_exact(
            ctx,
            [10, 11],
            last_layer=1,
            direct_grouped_expert_ingestion=False,
            coalesced_router_scoring=True,
        )
