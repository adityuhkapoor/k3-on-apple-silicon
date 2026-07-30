"""mla_latent.mla_latent_step should be output-equivalent to mla.mla_step --
same math, a compressed cache instead of reconstructed per-head K/V. Uses
small synthetic random weights of the right shapes, not real model weights.

Skips cleanly if mla_latent.py is absent.
"""

import mlx.core as mx
import numpy as np
import pytest

from mla import MLAState, mla_step

mla_latent = pytest.importorskip(
    "mla_latent", reason="mla_latent.py not present"
)
MLALatentState = mla_latent.MLALatentState
mla_latent_step = mla_latent.mla_latent_step
mla_latent_absorbed_step = mla_latent.mla_latent_absorbed_step


def _make_shapes():
    hidden_size = 16
    heads = 3
    kv_rank = 4
    rope_dim = 2
    nope_dim = 3
    value_dim = 5
    q_dim = nope_dim + rope_dim
    return hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim


def _make_weights(rng, hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim):
    def weight(rows, columns):
        return mx.array(
            rng.standard_normal((rows, columns), dtype=np.float32) * 0.05,
            dtype=mx.float16,
        )

    return {
        "q_a_proj": weight(6, hidden_size),
        "q_a_layernorm": mx.ones(6, dtype=mx.float16),
        "q_b_proj": weight(heads * q_dim, 6),
        "kv_a_proj_with_mqa": weight(kv_rank + rope_dim, hidden_size),
        "kv_a_layernorm": mx.ones(kv_rank, dtype=mx.float16),
        "kv_b_proj": weight(heads * (nope_dim + value_dim), kv_rank),
        "g_proj": weight(heads * value_dim, hidden_size),
        "o_proj": weight(hidden_size, heads * value_dim),
    }


def _run_sequence(step_fn, weights, state, heads, kv_rank, rope_dim, hidden_size, rng, steps=4):
    outputs = []
    for _ in range(steps):
        hidden = mx.array(rng.standard_normal(hidden_size), dtype=mx.float16)
        out, state = step_fn(
            hidden, weights, state, num_heads=heads, kv_rank=kv_rank, rope_dim=rope_dim
        )
        mx.eval(out)
        outputs.append(np.asarray(out.astype(mx.float32)))
    return outputs, state


def test_mla_latent_step_matches_eager_mla_step_over_a_short_sequence():
    rng = np.random.default_rng(20260727)
    hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim = _make_shapes()
    weights = _make_weights(
        rng, hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim
    )

    eager_state = MLAState.empty(heads, q_dim, value_dim)
    latent_state = MLALatentState.empty(kv_rank, rope_dim)

    for _ in range(4):
        hidden = mx.array(rng.standard_normal(hidden_size), dtype=mx.float16)
        eager_out, eager_state = mla_step(
            hidden,
            weights,
            eager_state,
            num_heads=heads,
            kv_rank=kv_rank,
            rope_dim=rope_dim,
        )
        latent_out, latent_state = mla_latent_step(
            hidden,
            weights,
            latent_state,
            num_heads=heads,
            kv_rank=kv_rank,
            rope_dim=rope_dim,
        )
        mx.eval(eager_out, latent_out)

        eager_np = np.asarray(eager_out.astype(mx.float32))
        latent_np = np.asarray(latent_out.astype(mx.float32))
        assert np.isfinite(eager_np).all()
        assert np.isfinite(latent_np).all()
        relative_l2 = float(
            np.linalg.norm(eager_np - latent_np) / (np.linalg.norm(eager_np) + 1e-20)
        )
        assert relative_l2 < 1e-3


def test_mla_latent_absorbed_step_matches_eager_mla_step_over_a_short_sequence():
    """The absorbed variant (mla_latent_absorbed_step) is the one wired into
    the live runtime behind --mla-latent (benchmark_multilayer.run_layer),
    so it needs its own direct comparison against the mla_step oracle --
    the original mla_latent.py test file only covered the unabsorbed
    mla_latent_step."""
    rng = np.random.default_rng(20260728)
    hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim = _make_shapes()
    weights = _make_weights(
        rng, hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim
    )

    eager_state = MLAState.empty(heads, q_dim, value_dim)
    absorbed_state = MLALatentState.empty(kv_rank, rope_dim)

    for _ in range(4):
        hidden = mx.array(rng.standard_normal(hidden_size), dtype=mx.float16)
        eager_out, eager_state = mla_step(
            hidden, weights, eager_state, num_heads=heads, kv_rank=kv_rank, rope_dim=rope_dim
        )
        absorbed_out, absorbed_state = mla_latent_absorbed_step(
            hidden, weights, absorbed_state, num_heads=heads, kv_rank=kv_rank, rope_dim=rope_dim
        )
        mx.eval(eager_out, absorbed_out)

        eager_np = np.asarray(eager_out.astype(mx.float32))
        absorbed_np = np.asarray(absorbed_out.astype(mx.float32))
        assert np.isfinite(eager_np).all()
        assert np.isfinite(absorbed_np).all()
        relative_l2 = float(
            np.linalg.norm(eager_np - absorbed_np) / (np.linalg.norm(eager_np) + 1e-20)
        )
        assert relative_l2 < 1e-3


def test_mla_latent_absorbed_step_accepts_quantized_kv_b_proj_tuple():
    """run_layer's --mla-latent path may receive kv_b_proj as a resident,
    quantized (quantized, scales, biases, bits, group_size, mode) tuple
    (resident_weights.py quantizes it, since it is 2D with last dim 512 %
    64 == 0). mla_latent_absorbed_step must dequantize it once (via
    _dense_weight) to slice per-head W_k/W_v -- this is the part of the
    integration that predates the quantized_linear refactor and needed
    updating. Dimensions here are multiples of 32 (mx.quantize's smallest
    supported group_size), unlike the other tests' tiny shapes."""
    rng = np.random.default_rng(20260729)
    hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim = (
        32, 4, 32, 4, 4, 8, 8
    )
    weights = _make_weights(
        rng, hidden_size, heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim
    )

    # Quantize every 2D projection that resident_weights.py would actually
    # quantize for an MLA layer (affine 8-bit, group_size=32 -- the smallest
    # size mx.quantize supports; the real deployment uses group_size=64).
    group_size = 32
    quantized_weights = dict(weights)
    for name in ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "g_proj", "o_proj"):
        dense = weights[name]
        if dense.shape[-1] % group_size != 0:
            continue
        q, s, b = mx.quantize(dense, group_size=group_size, bits=8, mode="affine")
        mx.eval(q, s, b)
        quantized_weights[name] = (q, s, b, 8, group_size, "affine")

    eager_state = MLAState.empty(heads, q_dim, value_dim)
    absorbed_state = MLALatentState.empty(kv_rank, rope_dim)

    for _ in range(3):
        hidden = mx.array(rng.standard_normal(hidden_size), dtype=mx.float16)
        eager_out, eager_state = mla_step(
            hidden, weights, eager_state, num_heads=heads, kv_rank=kv_rank, rope_dim=rope_dim
        )
        absorbed_out, absorbed_state = mla_latent_absorbed_step(
            hidden,
            quantized_weights,
            absorbed_state,
            num_heads=heads,
            kv_rank=kv_rank,
            rope_dim=rope_dim,
        )
        mx.eval(eager_out, absorbed_out)

        eager_np = np.asarray(eager_out.astype(mx.float32))
        absorbed_np = np.asarray(absorbed_out.astype(mx.float32))
        assert np.isfinite(eager_np).all()
        assert np.isfinite(absorbed_np).all()
        relative_l2 = float(
            np.linalg.norm(eager_np - absorbed_np) / (np.linalg.norm(eager_np) + 1e-20)
        )
        # Looser tolerance than the dense-weight test: this path additionally
        # carries 8-bit quantization error on every projection, not just the
        # latent-cache reformulation.
        assert relative_l2 < 0.1


def test_mla_state_and_mla_latent_state_nbytes_reflect_the_expected_compression():
    """Sanity-check the byte accounting benchmark_multilayer/trace_routes
    report: at the same token count, the eager MLAState should be much
    larger than the latent MLALatentState, matching the ~56x figure
    measured in mla_latent.py's own benchmark at real model dimensions
    (this test uses the tiny synthetic shapes above, so the exact ratio
    differs, but eager must still be strictly larger)."""
    heads, kv_rank, rope_dim, nope_dim, value_dim, q_dim = 96, 512, 64, 128, 128, 192
    tokens = 8
    eager_state = MLAState(
        keys=mx.zeros((heads, tokens, q_dim), dtype=mx.float16),
        values=mx.zeros((heads, tokens, value_dim), dtype=mx.float16),
    )
    latent_state = MLALatentState(
        kv_low=mx.zeros((tokens, kv_rank), dtype=mx.float16),
        k_rot=mx.zeros((tokens, rope_dim), dtype=mx.float16),
    )
    assert eager_state.nbytes() == heads * (q_dim + value_dim) * tokens * 2
    assert latent_state.nbytes() == (kv_rank + rope_dim) * tokens * 2
    ratio = eager_state.nbytes() / latent_state.nbytes()
    assert ratio > 50  # matches the measured ~56.47x at real model dimensions
