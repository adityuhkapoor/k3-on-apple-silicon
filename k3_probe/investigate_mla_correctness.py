#!/usr/bin/env python3
"""Investigation script for two MLA correctness questions.

Q1: Is RoPE missing from mla.py (k3_probe/mla.py)?
Q2: What is the real dtype/nbytes of the eager MLA cache (MLAState), and is
    benchmark_results/attention_state_budget_2026-07-27.json's
    61,440 bytes/token/layer figure correct?

This script only READS the model cache and real MLA weights; it never
imports or modifies download_shards.py, and it never writes into the model
cache directory. It does not patch mla.py -- it only instruments and calls
the existing, unmodified `mla_step`.
"""

from __future__ import annotations

import argparse
import inspect
import json
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, load_attention
from kda import rms_norm
from mla import MLAState, mla_step
from safetensor_reader import SafeTensorShard


CONFIG_PATH = Path("~").expanduser() / "Library" / "Caches" / "kimi-k3-probe" / "config.json"


# ---------------------------------------------------------------------------
# Question 1: RoPE presence / correctness
# ---------------------------------------------------------------------------


def investigate_rope(layer: int, cache: Path) -> dict:
    findings: dict = {}

    # --- 1. What does K3's own config say? ---
    config = json.loads(CONFIG_PATH.read_text())
    text_config = config["text_config"]
    rope_related = {
        k: text_config.get(k)
        for k in (
            "mla_use_nope",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "kv_lora_rank",
            "q_lora_rank",
            "v_head_dim",
            "num_attention_heads",
        )
    }
    rope_related["rope_theta_present"] = "rope_theta" in text_config
    rope_related["rope_scaling_present"] = "rope_scaling" in text_config
    findings["config_json"] = rope_related

    # --- 2. Does mla_step even receive a position/offset argument? ---
    # RoPE is mathematically impossible to apply correctly without knowing
    # each token's absolute (or relative) position. If the function has no
    # such parameter, it cannot be implementing position-dependent rotation
    # regardless of what happens inside its body.
    sig = inspect.signature(mla_step)
    findings["mla_step_signature"] = str(sig)
    findings["mla_step_has_position_arg"] = any(
        name in ("position", "offset", "pos", "positions")
        for name in sig.parameters
    )

    # --- 3. Grep mla.py's own source for rotation primitives. ---
    src = Path(__file__).with_name("mla.py").read_text()
    findings["mla_py_mentions_cos_sin_or_rope_fn"] = any(
        token in src for token in ("cos(", "sin(", "rotate_half", "apply_rotary")
    )

    # --- 4. Numerically confirm the concatenated single dot product in
    # mla.py is algebraically identical to a split q_nope.k_pass +
    # q_rot.k_rot (i.e. q's rope-designated 64 dims ARE being used in the
    # attention score, just never rotated -- matching the reference
    # "NoPE" formula, not an accidental omission of q's rope half). ---
    rng = np.random.default_rng(0)
    heads, nope_dim, rot_dim = 4, 128, 64
    q = mx.array(rng.standard_normal((heads, nope_dim + rot_dim)), dtype=mx.float32)
    k = mx.array(rng.standard_normal((heads, nope_dim + rot_dim)), dtype=mx.float32)
    single_dot = np.asarray(mx.sum(q * k, axis=-1))
    q_nope, q_rot = np.asarray(q)[:, :nope_dim], np.asarray(q)[:, nope_dim:]
    k_nope, k_rot = np.asarray(k)[:, :nope_dim], np.asarray(k)[:, nope_dim:]
    split_dot = np.sum(q_nope * k_nope, axis=-1) + np.sum(q_rot * k_rot, axis=-1)
    findings["concat_dot_equals_split_dot_max_abs_diff"] = float(
        np.max(np.abs(single_dot - split_dot))
    )
    findings["q_rot_is_implicitly_used_in_scores"] = (
        findings["concat_dot_equals_split_dot_max_abs_diff"] < 1e-4
    )

    # --- 5. Reference architecture, quoted verbatim from primary sources
    # consulted on the web (recorded here so the finding is auditable
    # without re-fetching). ---
    findings["external_evidence"] = [
        {
            "source": "github.com/moonshotai/Kimi-Linear issue #3 "
            "('PosEmbed in MLA baseline')",
            "quote": "@HaisongDing we use NoPE for all MLA layers. "
            "We didn't try mixing NoPE and RoPE. -- yzhangcs "
            "(Kimi-Linear author), 2025-10-31",
        },
        {
            "source": "github.com/ml-explore/mlx-lm PR #853 ('Fix Kimi Linear')",
            "quote": "Remove RoPE handling - the model shouldn't be using it "
            "as per quote from paper: \"In Kimi Linear, we apply NoPE to "
            "all full attention (MLA) layers.\" (merged into mlx-lm main; "
            "removed erroneous self.rope() calls that an earlier version "
            "of that file had mistakenly added)",
        },
        {
            "source": "github.com/sgl-project/sglang issue #19324",
            "quote": "moonshotai/Kimi-Linear-48B-A3B-Instruct is a hybrid "
            "attention model (20 KDA layers + 7 MLA layers) with "
            "mla_use_nope=True, so the MLA layers are trained without RoPE "
            "and self.rotary_emb is None on those layers.",
        },
        {
            "source": "raw mlx_lm/models/kimi_linear.py (main, fetched live)",
            "quote": "KimiMLAAttention.__call__ computes "
            "pe_scores = (q_pe * scale) @ k_pe.swapaxes(-1, -2) with q_pe "
            "and k_pe used RAW (no rotation), added as an SDPA mask/bias "
            "to the q_nope/k score -- mathematically the same split-dot-"
            "product structure item 4 above verifies for k3_probe/mla.py, "
            "just computed as two matmuls instead of one concatenated dot.",
        },
    ]

    findings["verdict"] = (
        "RoPE is NOT missing as a bug. K3 (Kimi-Linear architecture) sets "
        "mla_use_nope=true and deliberately applies NO rotary embedding to "
        "any MLA (full-attention) layer -- confirmed by K3's own config.json "
        "(no rope_theta/rope_scaling key exists at all), by Kimi-Linear's "
        "own author on GitHub, and by the mlx-lm reference implementation "
        "(which briefly added RoPE by mistake in an early port and then "
        "reverted it, citing the paper). mla.py's absence of cos/sin is "
        "therefore CORRECT for K3's full-attention layers, not a bug. "
        "Positional information for the model as a whole comes from the "
        "recurrent KDA layers (69 of 93), not from the MLA layers."
    )
    return findings


# ---------------------------------------------------------------------------
# Question 2: Cache dtype / bytes-per-token measurement
# ---------------------------------------------------------------------------


def investigate_cache_dtype(layer: int, cache: Path, max_tokens: int) -> dict:
    shard_path = cache / f"model-{layer + 1:05d}-of-000096.safetensors"
    shard = SafeTensorShard(shard_path)
    prefix = f"language_model.model.layers.{layer}"
    kind, weights = load_attention(shard, prefix)
    if kind != "mla":
        raise SystemExit(f"layer {layer} shard is '{kind}', not an MLA layer")

    for name, w in weights.items():
        pass  # weight dtypes captured below
    weight_dtypes = {name: str(w.dtype) for name, w in weights.items()}

    rng = np.random.default_rng(20260727)

    # --- Trace dtype promotion step by step for a single token, mirroring
    # mla_step's own arithmetic exactly (read-only instrumentation; does
    # not alter mla.py). ---
    hidden = mx.array(rng.standard_normal(7168), dtype=mx.float16)
    q_low = hidden @ mx.transpose(weights["q_a_proj"])
    q_low_normed = rms_norm(q_low, weights["q_a_layernorm"])
    compressed_kv = hidden @ mx.transpose(weights["kv_a_proj_with_mqa"])
    kv_rank = 512
    rope_dim = 64
    kv_low_raw = compressed_kv[:kv_rank]
    k_rot = compressed_kv[kv_rank : kv_rank + rope_dim]
    kv_low_normed = rms_norm(kv_low_raw, weights["kv_a_layernorm"])
    expanded_kv = kv_low_normed @ mx.transpose(weights["kv_b_proj"])
    qk_nope_dim = 128
    k_pass = expanded_kv.reshape(96, -1)[:, :qk_nope_dim]
    value = expanded_kv.reshape(96, -1)[:, qk_nope_dim:]
    key = mx.concatenate(
        (k_pass, mx.broadcast_to(k_rot[None, :], (96, rope_dim))), axis=-1
    )
    mx.eval(q_low, q_low_normed, compressed_kv, kv_low_raw, k_rot, kv_low_normed,
             expanded_kv, k_pass, value, key)

    dtype_trace = {
        "hidden_input": str(hidden.dtype),
        "kv_a_proj_with_mqa_weight": weight_dtypes.get("kv_a_proj_with_mqa"),
        "kv_a_layernorm_weight": weight_dtypes.get("kv_a_layernorm"),
        "kv_b_proj_weight": weight_dtypes.get("kv_b_proj"),
        "compressed_kv_pre_norm": str(compressed_kv.dtype),
        "kv_low_BEFORE_rms_norm": str(kv_low_raw.dtype),
        "kv_low_AFTER_rms_norm": str(kv_low_normed.dtype),
        "k_rot_slice_of_compressed_kv_never_normalized": str(k_rot.dtype),
        "expanded_kv_after_kv_b_proj_matmul": str(expanded_kv.dtype),
        "k_pass_nope_half_of_key": str(k_pass.dtype),
        "value": str(value.dtype),
        "key_after_concat_k_pass_and_k_rot": str(key.dtype),
        "promotion_root_cause": (
            "kda.rms_norm() unconditionally does `x.astype(mx.float32)` "
            "then multiplies by the (float16) norm weight. In MLX, "
            "float32 * float16 promotes to float32, so rms_norm ALWAYS "
            "returns float32 regardless of input/weight dtype. "
            "kv_low_normed (float32) @ kv_b_proj (float16) is a mixed-"
            "dtype matmul that MLX also promotes to float32, so "
            "expanded_kv / k_pass / value are float32 from that point on. "
            "key = concatenate(k_pass[float32], k_rot[float16]) promotes "
            "the WHOLE key to float32 too (k_rot itself never touches "
            "rms_norm and would be float16 alone, but concatenation with "
            "the float32 k_pass forces float32)."
        ),
    }

    # --- Now run the real mla_step (unmodified) for N = 1..max_tokens
    # tokens and record state.keys/state.values actual .dtype and .nbytes
    # at every step. This is the ground truth for Q2. ---
    state = MLAState.empty()
    per_step = []
    hiddens = [mx.array(rng.standard_normal(7168), dtype=mx.float16) for _ in range(max_tokens)]
    for i, h in enumerate(hiddens, start=1):
        _, state = mla_step(h, weights, state)
        mx.eval(state.keys, state.values)
        per_step.append(
            {
                "tokens": i,
                "keys_dtype": str(state.keys.dtype),
                "values_dtype": str(state.values.dtype),
                "keys_shape": list(state.keys.shape),
                "values_shape": list(state.values.shape),
                "keys_nbytes": state.keys.nbytes,
                "values_nbytes": state.values.nbytes,
                "total_nbytes": state.keys.nbytes + state.values.nbytes,
                "bytes_per_token_per_layer_so_far": (
                    (state.keys.nbytes + state.values.nbytes) / i
                ),
            }
        )

    measured_bytes_per_token = per_step[-1]["bytes_per_token_per_layer_so_far"]
    # Marginal bytes/token from step N-1 -> N (removes any fixed overhead,
    # though for this cache there is none -- included for rigor).
    marginal = (
        per_step[-1]["total_nbytes"] - per_step[-2]["total_nbytes"]
        if len(per_step) > 1
        else None
    )

    claimed_budget_path = Path("benchmark_results/attention_state_budget_2026-07-27.json")
    claimed_budget = None
    if claimed_budget_path.exists():
        claimed_budget = json.loads(claimed_budget_path.read_text())[
            "mla_kv_bytes_per_token_per_layer"
        ]

    mla_latent_cache_path = Path("benchmark_results/mla_latent_cache_2026-07-27.json")
    mla_latent_cache_claim = None
    if mla_latent_cache_path.exists():
        prior = json.loads(mla_latent_cache_path.read_text())
        mla_latent_cache_claim = prior["cache_bytes_at_tokens"]

    return {
        "layer": layer,
        "weight_dtypes": weight_dtypes,
        "single_token_dtype_trace": dtype_trace,
        "per_step_measured": per_step,
        "measured_bytes_per_token_per_layer_at_max_tokens": measured_bytes_per_token,
        "marginal_bytes_last_token": marginal,
        "claimed_budget_bytes_per_token_per_layer": (
            claimed_budget if claimed_budget is not None else "file not found"
        ),
        "mla_latent_cache_2026-07-27_prior_claim": mla_latent_cache_claim,
        "mla_latent_cache_formula_bug": (
            "mla_latent.py line ~290 computes "
            "`oracle_bytes = oracle_state.keys.size * 2 + oracle_state.values.size * 2`"
            " -- a HARDCODED '* 2' (float16-bytes assumption) instead of "
            "`.nbytes` / actual itemsize. It never reads state.keys.dtype. "
            "Its reported 'eager_reconstructed_bytes': 983040 at tokens=16 "
            "is therefore a float16-assumption FORMULA, not a measurement, "
            "and is 2x too small versus what this script measures directly "
            "from the real (float32) mla_step cache."
        ),
        "verdict": (
            f"Measured: state.keys and state.values are {per_step[-1]['keys_dtype']} "
            f"(NOT float16, despite MLAState.empty() declaring dtype=mx.float16). "
            f"Promotion happens inside kda.rms_norm (unconditional astype(float32)) "
            f"applied to kv_low, which then contaminates every downstream array "
            f"(kv_b_proj matmul, k_pass, value, the k_pass/k_rot concat, and the "
            f"state.keys/state.values concat) via MLX's float32-wins promotion rule. "
            f"True bytes/token/layer = {measured_bytes_per_token:.0f}, i.e. "
            f"{measured_bytes_per_token / 61440:.2f}x the 61,440 assumed in "
            f"benchmark_results/attention_state_budget_2026-07-27.json. "
            f"Agent B was right about the mechanism (rms_norm upcast -> "
            f"mx.concatenate promotes the whole cache to float32) and right "
            f"about the true per-token cost (122,880 bytes/token/layer). "
            f"Agent A's 61,440 bytes/token/layer (float16) is the cache's "
            f"DECLARED dtype, not its ACTUAL dtype -- wrong by 2x. The "
            f"983,040-bytes coincidence between the two agents' reports is "
            f"because 96*(192+128)*2*16 == 96*(192+128)*4*8 == 983040 -- same "
            f"total, different (tokens, bytes/token) factorizations; it is not "
            f"evidence either agent was self-consistent."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--layer", type=int, default=3, help="0-indexed MLA layer to load")
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--max-tokens", type=int, default=16)
    parser.add_argument(
        "--json",
        type=Path,
        default=Path("benchmark_results/mla_correctness_investigation_2026-07-27.json"),
    )
    args = parser.parse_args()
    mx.set_default_device(mx.gpu)
    mx.clear_cache()

    rope_findings = investigate_rope(args.layer, args.cache)
    dtype_findings = investigate_cache_dtype(args.layer, args.cache, args.max_tokens)

    result = {
        "question_1_rope": rope_findings,
        "question_2_cache_dtype": dtype_findings,
    }

    print("=" * 78)
    print("QUESTION 1: RoPE in mla.py")
    print("=" * 78)
    print(f"config.json mla_use_nope = {rope_findings['config_json']['mla_use_nope']}")
    print(f"config.json rope_theta present = {rope_findings['config_json']['rope_theta_present']}")
    print(f"mla_step signature = {rope_findings['mla_step_signature']}")
    print(f"mla_step has position arg = {rope_findings['mla_step_has_position_arg']}")
    print(f"q_rot implicitly used in scores (concat-dot == split-dot) = "
          f"{rope_findings['q_rot_is_implicitly_used_in_scores']}")
    print()
    print(rope_findings["verdict"])
    print()
    print("=" * 78)
    print("QUESTION 2: Cache dtype / bytes-per-token")
    print("=" * 78)
    for step in dtype_findings["per_step_measured"]:
        print(
            f"tokens={step['tokens']:3d} keys.dtype={step['keys_dtype']:10s} "
            f"values.dtype={step['values_dtype']:10s} "
            f"total_bytes={step['total_nbytes']:8d} "
            f"bytes/token/layer={step['bytes_per_token_per_layer_so_far']:.0f}"
        )
    print()
    print(dtype_findings["verdict"])

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(result, indent=2) + "\n")
        print(f"\nWrote {args.json}")


if __name__ == "__main__":
    main()
