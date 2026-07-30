import mlx.core as mx
import numpy as np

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
