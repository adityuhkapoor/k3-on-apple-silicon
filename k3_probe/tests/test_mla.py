import mlx.core as mx
import numpy as np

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
