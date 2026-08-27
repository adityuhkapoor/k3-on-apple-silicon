"""Fail-closed unit tests for the paused-layer router continuation."""

import mlx.core as mx
import numpy as np
import pytest

import benchmark_multilayer as multilayer


def _fake_staged_layer(*_args, **_kwargs):
    route = yield multilayer.LayerRouterPreparation(
        moe_input=mx.array([1.0, 2.0], dtype=mx.float32),
        gate=mx.ones((16, 2), dtype=mx.float32),
        correction=mx.zeros(16, dtype=mx.float32),
        next_attention_state="next-state",
        profile_router=False,
    )
    assert isinstance(route, multilayer.PrecomputedRoute)
    return ("output", "residual", "next-state", {"route": route.chosen.tolist()})


def _route(**overrides):
    values = {
        "chosen": np.arange(16, dtype=np.int64),
        "route_weights": np.full(16, 1.0 / 16, dtype=np.float32),
    }
    values.update(overrides)
    return multilayer.PrecomputedRoute(**values)


def test_staged_layer_finishes_once_with_exact_precomputed_route(monkeypatch):
    monkeypatch.setattr(multilayer, "_run_layer_staged", _fake_staged_layer)
    prepared = multilayer.prepare_layer_router_input(1, None, None, None)

    assert prepared.next_attention_state == "next-state"
    assert multilayer.finish_layer_from_precomputed_route(prepared, _route()) == (
        "output",
        "residual",
        "next-state",
        {"route": list(range(16))},
    )
    with pytest.raises(ValueError, match="single finish"):
        multilayer.finish_layer_from_precomputed_route(prepared, _route())


@pytest.mark.parametrize(
    ("route", "message"),
    [
        (_route(chosen=np.arange(15, dtype=np.int64), route_weights=np.ones(15)), "exactly 16"),
        (_route(chosen=np.arange(16, dtype=np.float32)), "integer dtype"),
        (_route(chosen=np.array([0] * 16, dtype=np.int64)), "duplicate"),
        (_route(route_weights=np.full(16, np.nan, dtype=np.float32)), "finite and positive"),
        (_route(route_ms=-1.0), "non-negative"),
    ],
)
def test_staged_layer_rejects_malformed_precomputed_route(monkeypatch, route, message):
    monkeypatch.setattr(multilayer, "_run_layer_staged", _fake_staged_layer)
    prepared = multilayer.prepare_layer_router_input(1, None, None, None)

    with pytest.raises(ValueError, match=message):
        multilayer.finish_layer_from_precomputed_route(prepared, route)


def test_deferred_external_eval_flag_is_fail_closed(monkeypatch):
    monkeypatch.setattr(multilayer, "_run_layer_staged", _fake_staged_layer)
    prepared = multilayer.prepare_layer_router_input(1, None, None, None)
    with pytest.raises(ValueError, match="defer_external_buffer_eval"):
        multilayer.finish_layer_from_precomputed_route(
            prepared, _route(defer_external_buffer_eval=1)
        )
