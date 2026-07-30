import mlx.core as mx
import numpy as np
import pytest

import mla
from mla import MLAState, mla_step


def test_mla_recurrent_cache_and_finite_output():
    rng = np.random.default_rng(17)
    hidden_size = 12
    heads = 2
    kv_rank = 3
    rope_dim = 2
    nope_dim = 3
    value_dim = 4
    q_dim = nope_dim + rope_dim

    def weight(rows, columns):
        return mx.array(
            rng.standard_normal((rows, columns), dtype=np.float32) * 0.05,
            dtype=mx.float16,
        )

    weights = {
        "q_a_proj": weight(4, hidden_size),
        "q_a_layernorm": mx.ones(4, dtype=mx.float16),
        "q_b_proj": weight(heads * q_dim, 4),
        "kv_a_proj_with_mqa": weight(kv_rank + rope_dim, hidden_size),
        "kv_a_layernorm": mx.ones(kv_rank, dtype=mx.float16),
        "kv_b_proj": weight(heads * (nope_dim + value_dim), kv_rank),
        "g_proj": weight(heads * value_dim, hidden_size),
        "o_proj": weight(hidden_size, heads * value_dim),
    }
    hidden = mx.array(rng.standard_normal(hidden_size), dtype=mx.float16)
    state = MLAState.empty(heads, q_dim, value_dim)

    first, state = mla_step(
        hidden,
        weights,
        state,
        num_heads=heads,
        kv_rank=kv_rank,
        rope_dim=rope_dim,
    )
    second, state = mla_step(
        hidden,
        weights,
        state,
        num_heads=heads,
        kv_rank=kv_rank,
        rope_dim=rope_dim,
    )
    mx.eval(first, second, state.keys, state.values)

    assert first.shape == (hidden_size,)
    assert state.keys.shape == (heads, 2, q_dim)
    assert state.values.shape == (heads, 2, value_dim)
    assert np.isfinite(np.asarray(second)).all()


# ---------------------------------------------------------------------------
# mla_window_exact: proves it is exactly T sequential mla_step calls, not a
# batched/fused kernel, and that the MLAState (KV cache) it threads is
# appended to in the same order mla_step itself would produce. A small
# monkeypatched stand-in for mla_step is used throughout so these tests need
# no real weights, no checkpoint, and no K3-sized KV cache.
# ---------------------------------------------------------------------------


def _install_recording_mla_step(monkeypatch):
    """Replace mla.mla_step with a tiny fake that records every call
    (hidden, state, kwargs) it was given, in order, and threads an
    incrementing integer state (new_state = state + 1) so call order and
    state threading are trivially observable without any real MLA
    arithmetic or KV cache."""
    calls = []

    def fake_step(hidden, weights, state, *, num_heads=96, kv_rank=512, rope_dim=64):
        calls.append(
            (np.array(hidden), weights, state, num_heads, kv_rank, rope_dim)
        )
        return hidden * 2, state + 1

    monkeypatch.setattr(mla, "mla_step", fake_step)
    return calls


def test_mla_window_exact_calls_step_in_order_with_threaded_state(monkeypatch):
    calls = _install_recording_mla_step(monkeypatch)
    hidden_states = mx.array(np.arange(6, dtype=np.float32).reshape(3, 2))
    weights = {"marker": "weights"}

    stacked, final_state, telemetry = mla.mla_window_exact(
        hidden_states, weights, 0, num_heads=4, kv_rank=8, rope_dim=2
    )
    mx.eval(stacked)

    assert len(calls) == 3
    for t, (hidden_arg, weights_arg, state_arg, num_heads, kv_rank, rope_dim) in enumerate(calls):
        np.testing.assert_array_equal(hidden_arg, np.asarray(hidden_states[t]))
        assert weights_arg is weights
        assert state_arg == t  # state (KV cache) threaded from one call into the next, in order
        assert (num_heads, kv_rank, rope_dim) == (4, 8, 2)

    assert final_state == 3
    np.testing.assert_array_equal(np.asarray(stacked), np.asarray(hidden_states) * 2)
    assert telemetry.window_length == 3
    assert telemetry.sequential_recurrence_steps == 3


def test_mla_window_exact_output_order_matches_input_order(monkeypatch):
    _install_recording_mla_step(monkeypatch)
    hidden_states = mx.array(
        [[1.0, -1.0], [2.0, -2.0], [3.0, -3.0], [4.0, -4.0]], dtype=mx.float32
    )

    stacked, _, telemetry = mla.mla_window_exact(hidden_states, {}, 0)

    np.testing.assert_array_equal(np.asarray(stacked), np.asarray(hidden_states) * 2)
    assert telemetry.window_length == 4
    assert telemetry.sequential_recurrence_steps == 4


def test_mla_window_exact_single_position_matches_direct_step(monkeypatch):
    calls = _install_recording_mla_step(monkeypatch)
    hidden_states = mx.array([[5.0, 6.0]], dtype=mx.float32)

    stacked, final_state, telemetry = mla.mla_window_exact(hidden_states, {}, 9)

    assert len(calls) == 1
    assert final_state == 10
    np.testing.assert_array_equal(np.asarray(stacked), [[10.0, 12.0]])
    assert telemetry.window_length == telemetry.sequential_recurrence_steps == 1


@pytest.mark.parametrize(
    "bad_input",
    [
        [[1.0, 2.0]],  # plain list, not an mx.array
        mx.array([1.0, 2.0, 3.0]),  # 1D, missing the leading T axis
        mx.zeros((2, 3, 4), dtype=mx.float32),  # 3D
        mx.zeros((0, 4), dtype=mx.float32),  # T == 0
    ],
)
def test_mla_window_exact_rejects_malformed_input(monkeypatch, bad_input):
    calls = _install_recording_mla_step(monkeypatch)
    with pytest.raises((TypeError, ValueError)):
        mla.mla_window_exact(bad_input, {}, 0)
    assert calls == []  # validation must happen before any step is invoked


def test_mla_latent_window_exact_is_explicitly_unsupported():
    with pytest.raises(NotImplementedError):
        mla.mla_latent_window_exact()
