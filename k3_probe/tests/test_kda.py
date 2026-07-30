import mlx.core as mx
import numpy as np
import pytest

import kda
from kda import causal_conv_step, recurrent_kda_step


def test_causal_conv_uses_latest_kernel_coefficient():
    x = mx.array([2.0, -1.0])
    state = mx.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
    weight = mx.array(
        [
            [[0.1, 0.2, 0.3, 0.4]],
            [[-0.2, 0.3, -0.4, 0.5]],
        ]
    )
    output, next_state = causal_conv_step(x, state, weight)
    linear = np.array([1 * .1 + 3 * .2 + 5 * .3 + 2 * .4,
                       2 * -.2 + 4 * .3 + 6 * -.4 + -1 * .5])
    expected = linear / (1 + np.exp(-linear))
    np.testing.assert_allclose(np.asarray(output), expected, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(next_state), [[3, 4], [5, 6], [2, -1]])


def test_recurrent_kda_matches_numpy_formula():
    rng = np.random.default_rng(7)
    shape = (96, 128)
    q = rng.normal(size=shape).astype(np.float32)
    k = rng.normal(size=shape).astype(np.float32)
    v = rng.normal(size=shape).astype(np.float32)
    gate = rng.normal(size=shape).astype(np.float32)
    beta = rng.normal(size=96).astype(np.float32)
    a_log = rng.normal(size=96).astype(np.float32)
    dt_bias = rng.normal(size=shape).astype(np.float32)
    state = rng.normal(size=(96, 128, 128)).astype(np.float32)

    output, final_state = recurrent_kda_step(
        *map(mx.array, (q, k, v, gate, beta, a_log, dt_bias, state))
    )
    q_ref = q / np.sqrt(np.sum(q * q, axis=-1, keepdims=True) + 1e-6) / np.sqrt(128)
    k_ref = k / np.sqrt(np.sum(k * k, axis=-1, keepdims=True) + 1e-6)
    decay = -5.0 / (1.0 + np.exp(-np.exp(a_log)[:, None] * (gate + dt_bias)))
    reference_state = state * np.exp(decay)[:, :, None]
    prediction = np.sum(k_ref[:, :, None] * reference_state, axis=1)
    delta = (1 / (1 + np.exp(-beta)))[:, None] * (v - prediction)
    reference_state += k_ref[:, :, None] * delta[:, None, :]
    reference_output = np.sum(q_ref[:, :, None] * reference_state, axis=1)

    np.testing.assert_allclose(np.asarray(final_state), reference_state, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(np.asarray(output), reference_output, rtol=2e-5, atol=2e-5)


# ---------------------------------------------------------------------------
# kda_window_exact: proves it is exactly T sequential kda_step calls, not a
# batched/fused kernel. A small monkeypatched stand-in for kda_step (a
# plain counter-based recurrence over python ints/small arrays) is used
# throughout so these tests need no real weights, no checkpoint, and no
# K3-sized (96, 128, 128) state.
# ---------------------------------------------------------------------------


def _install_recording_kda_step(monkeypatch):
    """Replace kda.kda_step with a tiny fake that records every call
    (hidden, state) it was given, in order, and threads an incrementing
    integer state (new_state = state + 1) so call order and state threading
    are trivially observable without any real KDA arithmetic."""
    calls = []

    def fake_step(hidden, weights, state):
        calls.append((np.array(hidden), weights, state))
        return hidden * 2, state + 1

    monkeypatch.setattr(kda, "kda_step", fake_step)
    return calls


def test_kda_window_exact_calls_step_in_order_with_threaded_state(monkeypatch):
    calls = _install_recording_kda_step(monkeypatch)
    hidden_states = mx.array(np.arange(6, dtype=np.float32).reshape(3, 2))
    weights = {"marker": "weights"}

    stacked, final_state, telemetry = kda.kda_window_exact(hidden_states, weights, 0)
    mx.eval(stacked)

    assert len(calls) == 3
    for t, (hidden_arg, weights_arg, state_arg) in enumerate(calls):
        np.testing.assert_array_equal(hidden_arg, np.asarray(hidden_states[t]))
        assert weights_arg is weights
        assert state_arg == t  # state threaded from one call into the next, in order

    assert final_state == 3
    np.testing.assert_array_equal(np.asarray(stacked), np.asarray(hidden_states) * 2)
    assert telemetry.window_length == 3
    assert telemetry.sequential_recurrence_steps == 3


def test_kda_window_exact_output_order_matches_input_order(monkeypatch):
    _install_recording_kda_step(monkeypatch)
    hidden_states = mx.array(
        [[1.0, -1.0], [2.0, -2.0], [3.0, -3.0], [4.0, -4.0]], dtype=mx.float32
    )

    stacked, _, telemetry = kda.kda_window_exact(hidden_states, {}, 0)

    np.testing.assert_array_equal(np.asarray(stacked), np.asarray(hidden_states) * 2)
    assert telemetry.window_length == 4
    assert telemetry.sequential_recurrence_steps == 4


def test_kda_window_exact_single_position_matches_direct_step(monkeypatch):
    calls = _install_recording_kda_step(monkeypatch)
    hidden_states = mx.array([[5.0, 6.0]], dtype=mx.float32)

    stacked, final_state, telemetry = kda.kda_window_exact(hidden_states, {}, 9)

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
def test_kda_window_exact_rejects_malformed_input(monkeypatch, bad_input):
    calls = _install_recording_kda_step(monkeypatch)
    with pytest.raises((TypeError, ValueError)):
        kda.kda_window_exact(bad_input, {}, 0)
    assert calls == []  # validation must happen before any step is invoked


def test_kda_window_exact_telemetry_reflects_window_length():
    telemetry = kda.WindowExactTelemetry(window_length=7, sequential_recurrence_steps=7)
    assert telemetry.window_length == 7
    assert telemetry.sequential_recurrence_steps == 7
    with pytest.raises(Exception):
        telemetry.window_length = 8  # frozen dataclass: mutation must fail
