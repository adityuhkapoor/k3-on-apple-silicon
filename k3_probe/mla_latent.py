"""Single-token recurrent Multi-Latent Attention with a compressed latent KV cache.

`mla.py` caches the RECONSTRUCTED per-head keys/values (96, T, 192)+(96, T, 128)
even though MLA's whole point is that those are recoverable from a much smaller
per-token latent: `kv_low` (512 dims, after `kv_a_layernorm`) and `k_rot` (64
dims, shared across heads). This module caches only that latent.

Two step functions are provided, both validated against `mla.py`'s `mla_step`
(the reference oracle) in `main()`:

- `mla_latent_step`: reconstructs K/V for every cached token from the latent
  each step via `kv_b_proj`, then runs ordinary attention. Exact, but the
  reconstruction cost grows with sequence length every step (so total work
  across a sequence grows quadratically, not linearly).
- `mla_latent_absorbed_step`: matrix absorption. Folds `kv_b_proj`'s key half
  onto the query so scores are computed directly against the cached latent,
  and folds the value half into a latent-space weighted reduction before
  expanding to per-head values. K/V are never reconstructed for any cached
  token, at any step.

Latent caching note (exactness of caching post-norm `kv_low`): `kv_a_layernorm`
is an RMSNorm applied independently per token (it only reduces over that
token's own 512 features, never across tokens). Caching its output once and
reusing it forever is therefore bit-for-bit the same as recomputing the norm
from a cached pre-norm value at every future step -- there is no cross-token
state inside the norm to lose. We cache the post-norm form because it also
avoids redundant recomputation of the norm on every future attention step.

Absorption derivation (see mla.py for the reference equations):
  scores[h, t]     = q[h] . key[h, t]
                    = q_nope[h] . k_pass[h, t]  +  q_rot[h] . k_rot[t]
  k_pass[h, t]      = kv_low[t] @ W_k[h].T          (W_k[h] is kv_b_proj's
                                                      first qk_nope_dim rows
                                                      for head h)
  q_nope[h] . k_pass[h, t] = (q_nope[h] @ W_k[h]) . kv_low[t]
                           = absorbed_q[h] . kv_low[t]
so scores can be computed directly against the cached (T, 512) latent without
ever forming k_pass. Symmetrically for the value path:
  attended[h] = sum_t probabilities[h, t] * value[h, t]
  value[h, t] = kv_low[t] @ W_v[h].T
  attended[h] = (sum_t probabilities[h, t] * kv_low[t]) @ W_v[h].T
              = weighted_latent[h] @ W_v[h].T
so the T cached latents are reduced to one (512,) vector per head *before*
ever being expanded through W_v, and value[h, t] is likewise never formed for
any cached token.

`absorbed_q[h] = q_nope[h] @ W_k[h]` could alternatively be precomputed once,
offline, as a fixed (1536, 512) matrix per head by pre-multiplying
`q_b_proj`'s nope slice with `W_k[h]` (associativity of matrix multiplication
makes both orderings exact). That fused matrix costs ~151 MiB per layer of
extra *weight* memory (96 heads x 1536 x 512 x fp16) and roughly 3x more FLOPs
per token than the two-step order used below (apply q_b_proj first, then
absorb per head against the much smaller 128-dim q_nope), so this
implementation deliberately does NOT precompute that fused matrix -- it is
mathematically equivalent, just a worse trade.

The rotary slot (`k_rot`/`q_rot`) needs no absorption: `mla.py` never applies
an actual rotary rotation to it (no cos/sin anywhere in the reference), so it
is already a plain linear projection and the q_rot/k_rot split against the
q_nope/k_pass split is an exact index slice, not an approximation -- both are
fully absorbed here.

Wired into the live runtime behind benchmark_multilayer.run_layer's
`use_mla_latent` flag (default False), which dispatches to
`mla_latent_absorbed_step`. All ordinary x @ W.T projections here
(q_a_proj/q_b_proj/kv_a_proj_with_mqa/g_proj/o_proj, and kv_b_proj inside
the unabsorbed `mla_latent_step`) go through quantized_linear.linear, same
as mla.py's mla_step, so a resident weight arriving as a (quantized,
scales, biases, bits, group_size, mode) tuple (resident_weights.py) is
computed via mx.quantized_matmul with no dense intermediate. The one
exception is `kv_b_proj` inside `mla_latent_absorbed_step`: it must be
sliced per-head along its output rows to build W_k/W_v, which needs a
dense array, so `_dense_weight` dequantizes it once (mx.dequantize) if it
arrives as a quantized tuple -- a small, one-time-per-call cost, not a
per-cached-token one.
"""

from __future__ import annotations

from dataclasses import dataclass

import mlx.core as mx

from kda import rms_norm
from quantized_linear import linear as _quantized_linear


@dataclass(frozen=True)
class MLALatentState:
    kv_low: mx.array  # (T, kv_rank), post kv_a_layernorm
    k_rot: mx.array  # (T, rope_dim), shared across heads

    @classmethod
    def empty(cls, kv_rank: int = 512, rope_dim: int = 64) -> "MLALatentState":
        return cls(
            kv_low=mx.zeros((0, kv_rank), dtype=mx.float16),
            k_rot=mx.zeros((0, rope_dim), dtype=mx.float16),
        )

    def nbytes(self) -> int:
        return self.kv_low.size * 2 + self.k_rot.size * 2


def _dense_weight(weight: mx.array | tuple) -> mx.array:
    """Return a dense mx.array for `weight`, dequantizing it once if it
    arrives as the house (quantized, scales, biases, bits, group_size, mode)
    tuple (see quantized_linear.py/resident_weights.py). Used only where the
    weight's individual rows/columns must be sliced per attention head
    (kv_b_proj in the absorbed step) -- every other projection here is a
    plain x @ W.T handled by quantized_linear.linear without ever forming a
    dense intermediate.
    """
    if isinstance(weight, tuple):
        quantized, scales, biases, bits, group_size, mode = weight
        return mx.dequantize(
            quantized, scales, biases, group_size=group_size, bits=bits, mode=mode
        )
    return weight


def _query_and_new_latent(
    hidden: mx.array,
    weights: dict[str, mx.array],
    num_heads: int,
    kv_rank: int,
    rope_dim: int,
) -> tuple[mx.array, mx.array, mx.array, int, int, int]:
    """Shared prefix of both step functions: project this token's query and
    its new latent slice. Identical to the corresponding lines in mla_step,
    routed through quantized_linear.linear so a resident weight arriving as
    a quantized tuple (see resident_weights.py) is computed via
    mx.quantized_matmul with no dense dequantize intermediate; a plain
    mx.array still gets the exact original `x @ mx.transpose(weight)`."""
    q_low = _quantized_linear(hidden, weights["q_a_proj"])
    q_low = rms_norm(q_low, weights["q_a_layernorm"])
    q = _quantized_linear(q_low, weights["q_b_proj"])
    q_head_dim = q.shape[-1] // num_heads
    q = q.reshape(num_heads, q_head_dim)

    compressed_kv = _quantized_linear(hidden, weights["kv_a_proj_with_mqa"])
    kv_low_t = rms_norm(compressed_kv[:kv_rank], weights["kv_a_layernorm"])
    k_rot_t = compressed_kv[kv_rank : kv_rank + rope_dim]

    qk_nope_dim = q_head_dim - rope_dim
    kv_b_proj = weights["kv_b_proj"]
    kv_b_out_dim = kv_b_proj[0].shape[0] if isinstance(kv_b_proj, tuple) else kv_b_proj.shape[0]
    expanded_dim = kv_b_out_dim // num_heads
    v_head_dim = expanded_dim - qk_nope_dim
    return q, kv_low_t, k_rot_t, q_head_dim, qk_nope_dim, v_head_dim


def mla_latent_step(
    hidden: mx.array,
    weights: dict[str, mx.array],
    state: MLALatentState,
    *,
    num_heads: int = 96,
    kv_rank: int = 512,
    rope_dim: int = 64,
) -> tuple[mx.array, MLALatentState]:
    """MLA with a compressed latent cache, reconstructing K/V for every
    cached token from kv_low/k_rot each step. Output-equivalent to
    mla.py's mla_step; trades a ~53x smaller cache for O(T) reconstruction
    work on every step (so O(T^2) total work across a full sequence)."""
    q, kv_low_t, k_rot_t, q_head_dim, qk_nope_dim, v_head_dim = _query_and_new_latent(
        hidden, weights, num_heads, kv_rank, rope_dim
    )
    kv_low = mx.concatenate((state.kv_low, kv_low_t[None, :]), axis=0)
    k_rot = mx.concatenate((state.k_rot, k_rot_t[None, :]), axis=0)

    tokens = kv_low.shape[0]
    expanded = _quantized_linear(kv_low, weights["kv_b_proj"])
    expanded_dim = expanded.shape[-1] // num_heads
    expanded = mx.transpose(expanded.reshape(tokens, num_heads, expanded_dim), (1, 0, 2))
    k_pass = expanded[:, :, :qk_nope_dim]
    value = expanded[:, :, qk_nope_dim:]
    key = mx.concatenate(
        (k_pass, mx.broadcast_to(k_rot[None, :, :], (num_heads, tokens, rope_dim))),
        axis=-1,
    )

    scores = mx.sum(q[:, None, :].astype(mx.float32) * key.astype(mx.float32), axis=-1)
    probabilities = mx.softmax(scores * (q_head_dim**-0.5), axis=-1).astype(hidden.dtype)
    attended = mx.sum(probabilities[:, :, None] * value, axis=1).reshape(-1)
    if "g_proj" in weights:
        gate = mx.sigmoid(_quantized_linear(hidden, weights["g_proj"]))
        attended = attended * gate
    output = _quantized_linear(attended, weights["o_proj"])
    return output, MLALatentState(kv_low=kv_low, k_rot=k_rot)


def mla_latent_absorbed_step(
    hidden: mx.array,
    weights: dict[str, mx.array],
    state: MLALatentState,
    *,
    num_heads: int = 96,
    kv_rank: int = 512,
    rope_dim: int = 64,
) -> tuple[mx.array, MLALatentState]:
    """MLA with matrix-absorbed attention: scores and the value readout are
    computed directly against the cached latent; K/V are never reconstructed
    for any cached token. See module docstring for the derivation."""
    q, kv_low_t, k_rot_t, q_head_dim, qk_nope_dim, v_head_dim = _query_and_new_latent(
        hidden, weights, num_heads, kv_rank, rope_dim
    )
    kv_low = mx.concatenate((state.kv_low, kv_low_t[None, :]), axis=0)
    k_rot = mx.concatenate((state.k_rot, k_rot_t[None, :]), axis=0)

    expanded_dim = qk_nope_dim + v_head_dim
    # kv_b_proj must be sliced per-head along its output rows, which needs a
    # dense array -- dequantize once if this arrived as a resident quantized
    # tuple (see _dense_weight above). Every other projection in this
    # function stays fully absorbed with no dense intermediate.
    kv_b = _dense_weight(weights["kv_b_proj"]).reshape(num_heads, expanded_dim, kv_rank)
    w_k = kv_b[:, :qk_nope_dim, :]  # (heads, qk_nope_dim, kv_rank)
    w_v = kv_b[:, qk_nope_dim:, :]  # (heads, v_head_dim, kv_rank)

    q_nope = q[:, :qk_nope_dim].astype(mx.float32)
    q_rot = q[:, qk_nope_dim:].astype(mx.float32)

    # Query-side absorption: fold W_k onto q_nope so scores are taken
    # directly against the cached latent -- k_pass is never reconstructed.
    absorbed_q = mx.sum(q_nope[:, :, None] * w_k.astype(mx.float32), axis=1)  # (heads, kv_rank)
    score_nope = absorbed_q @ mx.transpose(kv_low.astype(mx.float32))  # (heads, T)
    score_rot = q_rot @ mx.transpose(k_rot.astype(mx.float32))  # (heads, T)
    scores = score_nope + score_rot
    probabilities = mx.softmax(scores * (q_head_dim**-0.5), axis=-1).astype(hidden.dtype)

    # Value-side absorption: reduce over cached tokens in latent space
    # first, then expand to per-head values once -- value is never
    # reconstructed for any cached token.
    weighted_latent = probabilities.astype(mx.float32) @ kv_low.astype(mx.float32)  # (heads, kv_rank)
    attended = mx.sum(weighted_latent[:, None, :] * w_v.astype(mx.float32), axis=-1)  # (heads, v_head_dim)
    attended = attended.astype(hidden.dtype).reshape(-1)
    if "g_proj" in weights:
        gate = mx.sigmoid(_quantized_linear(hidden, weights["g_proj"]))
        attended = attended * gate
    output = _quantized_linear(attended, weights["o_proj"])
    return output, MLALatentState(kv_low=kv_low, k_rot=k_rot)


def main() -> None:
    import argparse
    import json
    import time
    from pathlib import Path

    import numpy as np

    from benchmark_multilayer import load_attention
    from mla import MLAState, mla_step
    from safetensor_reader import SafeTensorShard

    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument(
        "--cache", type=Path, default=Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe"
    )
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("benchmark_results/mla_latent_cache_2026-07-27.json"),
    )
    parser.add_argument(
        "--extrapolate",
        type=int,
        nargs="+",
        default=[4096, 8192, 16384, 32768, 65536, 131072],
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()

    shard_path = args.cache / f"model-{args.layer + 1:05d}-of-000096.safetensors"
    shard = SafeTensorShard(shard_path)
    prefix = f"language_model.model.layers.{args.layer}"
    kind, weights = load_attention(shard, prefix)
    if kind != "mla":
        raise SystemExit(f"layer {args.layer} shard is '{kind}', not an MLA layer")

    rng = np.random.default_rng(args.seed)
    hiddens = [mx.array(rng.standard_normal(7168), dtype=mx.float16) for _ in range(args.tokens)]

    def run(step_fn, state, state_arrays):
        # One throwaway warmup call (fresh state) to absorb first-dispatch
        # overhead before the timed, growing-context sequence.
        warm_hidden = mx.array(rng.standard_normal(7168), dtype=mx.float16)
        warm_out, warm_state = step_fn(warm_hidden, weights, state)
        mx.eval(warm_out, *state_arrays(warm_state))

        s = state
        outputs, times = [], []
        for hidden in hiddens:
            started = time.perf_counter()
            output, s = step_fn(hidden, weights, s)
            mx.eval(output, *state_arrays(s))
            times.append((time.perf_counter() - started) * 1000)
            outputs.append(np.asarray(output))
        return outputs, times, s

    oracle_outputs, oracle_times, oracle_state = run(
        mla_step, MLAState.empty(), lambda st: [st.keys, st.values]
    )
    latent_outputs, latent_times, latent_state = run(
        mla_latent_step, MLALatentState.empty(), lambda st: [st.kv_low, st.k_rot]
    )
    absorbed_outputs, absorbed_times, absorbed_state = run(
        mla_latent_absorbed_step, MLALatentState.empty(), lambda st: [st.kv_low, st.k_rot]
    )

    def compare(outputs, oracle):
        per_token = []
        for i, (out, ref) in enumerate(zip(outputs, oracle)):
            diff = out.astype(np.float64) - ref.astype(np.float64)
            max_abs = float(np.max(np.abs(diff)))
            ref_norm = float(np.linalg.norm(ref.astype(np.float64)))
            rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm else float("nan")
            per_token.append({"token": i, "max_abs_error": max_abs, "relative_l2_error": rel_l2})
        return per_token

    latent_error = compare(latent_outputs, oracle_outputs)
    absorbed_error = compare(absorbed_outputs, oracle_outputs)

    def grows_with_position(per_token):
        first_half = [r["max_abs_error"] for r in per_token[: len(per_token) // 2]]
        second_half = [r["max_abs_error"] for r in per_token[len(per_token) // 2 :]]
        return float(np.mean(second_half)) > 3 * float(np.mean(first_half) + 1e-12)

    oracle_bytes = oracle_state.keys.size * 2 + oracle_state.values.size * 2
    latent_bytes = latent_state.nbytes()
    absorbed_bytes = absorbed_state.nbytes()

    kda_layers, mla_layers = 69, 24
    kda_recurrent_bytes = 96 * 128 * 128 * 4
    kda_conv_bytes = 3 * 3 * 12288 * 4
    kda_fixed_bytes = kda_layers * (kda_recurrent_bytes + kda_conv_bytes)
    oracle_bytes_per_token_per_layer = 96 * (192 + 128) * 2
    latent_bytes_per_token_per_layer = (512 + 64) * 2

    extrapolation = []
    for context in args.extrapolate:
        oracle_total = kda_fixed_bytes + mla_layers * oracle_bytes_per_token_per_layer * context
        latent_total = kda_fixed_bytes + mla_layers * latent_bytes_per_token_per_layer * context
        extrapolation.append(
            {
                "context_tokens": context,
                "eager_reconstructed_cache_gib": oracle_total / 2**30,
                "latent_cache_gib": latent_total / 2**30,
                "compression_ratio": oracle_total / latent_total,
                "kda_fixed_mib": kda_fixed_bytes / 2**20,
            }
        )

    result = {
        "layer": args.layer,
        "shard": shard_path.name,
        "tokens": args.tokens,
        "seed": args.seed,
        "correctness": {
            "latent_vs_oracle": latent_error,
            "absorbed_vs_oracle": absorbed_error,
            "latent_error_grows_with_position": grows_with_position(latent_error),
            "absorbed_error_grows_with_position": grows_with_position(absorbed_error),
        },
        "cache_bytes_at_tokens": {
            "tokens": args.tokens,
            "eager_reconstructed_bytes": oracle_bytes,
            "latent_bytes": latent_bytes,
            "absorbed_bytes": absorbed_bytes,
            "compression_ratio": oracle_bytes / latent_bytes,
        },
        "per_token_wall_time_ms": {
            "eager_reconstructed": oracle_times,
            "latent_unabsorbed": latent_times,
            "latent_absorbed": absorbed_times,
        },
        "per_token_wall_time_summary_ms": {
            "note": (
                "mean is skewed by one-time Metal/dispatch spikes at isolated "
                "steps (new-shape compilation); median is the more representative "
                "steady-state per-token cost"
            ),
            "eager_reconstructed_mean": float(np.mean(oracle_times)),
            "latent_unabsorbed_mean": float(np.mean(latent_times)),
            "latent_absorbed_mean": float(np.mean(absorbed_times)),
            "eager_reconstructed_median": float(np.median(oracle_times)),
            "latent_unabsorbed_median": float(np.median(latent_times)),
            "latent_absorbed_median": float(np.median(absorbed_times)),
        },
        "extrapolation": {
            "note": "PROJECTION using fixed per-layer/per-token byte constants, not measured at these lengths",
            "mla_layers": mla_layers,
            "kda_layers": kda_layers,
            "kda_fixed_bytes": kda_fixed_bytes,
            "eager_bytes_per_token_per_layer": oracle_bytes_per_token_per_layer,
            "latent_bytes_per_token_per_layer": latent_bytes_per_token_per_layer,
            "contexts": extrapolation,
        },
    }
    print(
        f"layer={args.layer} tokens={args.tokens} "
        f"cache_bytes eager={oracle_bytes} latent={latent_bytes} "
        f"ratio={oracle_bytes / latent_bytes:.2f}x"
    )
    for label, errors in (("latent", latent_error), ("absorbed", absorbed_error)):
        worst = max(errors, key=lambda r: r["max_abs_error"])
        print(
            f"{label}: worst_token={worst['token']} max_abs_error={worst['max_abs_error']:.3e} "
            f"relative_l2={worst['relative_l2_error']:.3e}"
        )
    print(
        f"mean_ms eager={np.mean(oracle_times):.3f} "
        f"latent={np.mean(latent_times):.3f} absorbed={np.mean(absorbed_times):.3f}"
    )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
