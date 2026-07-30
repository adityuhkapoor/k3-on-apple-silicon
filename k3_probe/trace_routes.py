#!/usr/bin/env python3
"""Generate a genuine multi-token autoregressive sequence and record the
full expert-routing trace at every MoE layer, for every token.

THE POINT: every prior routing measurement in this project (generate_token.py
runs, benchmark_token_window.py windows) is a SINGLE, INDEPENDENT token with
zero attention history. Real deployed inference reuses attention state
(KDA recurrent state + causal-conv history, MLA's growing KV cache) across a
whole sequence, and expert-cache behaviour can only be judged honestly against
that same kind of sequential dependency. This script is the first one to:

  1. Run a real token through the full 93-layer stack (embedding, dense Layer
     0, MoE Layers 1-92, final norm, LM head) exactly like generate_token.py.
  2. Take its greedily predicted next token (argmax over logits, temperature
     0 -- deterministic and reproducible) and feed it back in as the next
     step's input embedding.
  3. Thread each layer's OWN attention_state (KDAState or MLAState, as
     returned by benchmark_multilayer.run_layer / benchmark_token_window.
     run_layer0) from one token step to the next, so KDA's recurrent state/
     conv history and MLA's KV cache genuinely accumulate sequence history --
     this is not restarted per token. (The separate "block_residual" Attention
     Residual prefix is intentionally NOT carried across tokens: it is a
     within-one-forward-pass mechanism that blends hidden states across a
     12-layer block for a single token, seeded fresh from that token's own
     embedding every time run_layer0 is called -- exactly as every existing
     script in this repo already treats it.)

No model numerics are reimplemented: every matmul/attention/MoE call is the
same, unmodified benchmark_multilayer.run_layer / benchmark_token_window.
run_layer0 / kda.py / mla.py / generate_token.apply_exit_path code already
validated elsewhere in this repo. This script only supplies new orchestration
(the autoregressive loop and state threading) around them.

WEIGHT RESIDENCY: this originally shipped with its own from-scratch
BudgetedCache (raw bf16, falls back to an uncached disk read once a byte
budget fills). That was written before resident_weights.py existed and was
never run to completion -- it was killed for being too slow (~72s/token,
i.e. every token cold). resident_weights.py's ResidentWeightCache is the
validated fix (quantizes non-expert weights to affine 8-bit group_size=64 on
first touch, keeps them GPU-resident for the process lifetime; measured
55.5 GiB resident, second-token wall time 15.3s vs 72-80s cold; keeps the
router gate weight in full precision because quantizing it was measured to
change routing). This script now reuses that exact cache and patch
mechanism -- via install_residency_patches, the same technique
generate_token.py's --resident-weights flag uses -- instead of re-deriving a
weaker one. Routed EXPERT bytes are never made resident here either way:
only ~16 of 896 experts are touched per token/layer and they must keep going
through the existing load_packed_expert path unchanged, matching real
per-token routing cost.

A hard safety check on mx.get_active_memory() aborts the whole run and
writes out whatever tokens completed so far if active memory approaches
--active-memory-abort-gib (default 100 GiB). Additionally, ResidentWeightCache
itself refuses (raises ResidentMemoryError) to store any weight that would
push active memory over --max-resident-gib (default 70 GiB) BEFORE
allocating; this script catches that and aborts the run cleanly with
whatever tokens completed so far, same as the wall-clock memory check.

FALLBACK: if the local checkpoint does not have all 93 layers complete (this
script checks generate_token.max_available_layer() at startup), genuine
full-depth autoregressive continuation is not meaningful -- a truncated
forward pass's predicted "next token" is linguistic noise (see
generate_token.py's own truncated-run warning), so feeding it back in would
not reflect real sequential dependency. In that case this script does NOT
fake continuation. It falls back to a set of distinct seeded, independent
single-token runs (no shared attention state) at whatever depth is locally
available, and marks `"autoregressive": false` plus a large, unmissable
warning string in the output JSON.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_multilayer import CACHE, run_layer
from benchmark_token_window import BOS_TOKEN_ID, load_embedding, run_layer0
from expert_prefetch import ExpertPrefetcher
from generate_token import TOTAL_LAYERS, apply_exit_path, max_available_layer, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import (
    DEFAULT_BITS,
    DEFAULT_GROUP_SIZE,
    ResidentMemoryError,
    ResidentWeightCache,
    install_residency_patches,
)


GIB = 2**30
DEFAULT_MAX_RESIDENT_GIB = 70.0
DEFAULT_ACTIVE_MEMORY_ABORT_GIB = 100.0
DEFAULT_NUM_TOKENS = 32
TOP_CANDIDATES_N = 5
FALLBACK_SEED_TOKEN_IDS = [163584, 1000, 5000, 20000, 42, 90210, 8675309, 271828]


def safe_decode(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([token_id])
    except Exception as exc:  # noqa: BLE001 -- readability field only
        return f"<decode_error: {exc}>"


# ---------------------------------------------------------------------------
# Autoregressive trace.
# ---------------------------------------------------------------------------


def run_autoregressive_trace(
    cache_dir: Path,
    last_layer: int,
    num_tokens: int,
    start_token_id: int,
    top_k: int,
    resident_cache: ResidentWeightCache,
    active_memory_abort_bytes: int,
    tokenizer,
    use_mla_latent: bool = False,
    prefetcher: ExpertPrefetcher | None = None,
) -> dict:
    attention_state_by_layer: dict[int, object] = {}
    token_id = start_token_id
    tokens_out = []
    aborted = False
    abort_reason = None

    for step in range(num_tokens):
        step_started = time.perf_counter()
        token_id_in = token_id

        try:
            embedding_started = time.perf_counter()
            hidden = load_embedding(cache_dir, token_id_in)
            embedding_load_ms = (time.perf_counter() - embedding_started) * 1000

            hidden, block_residual, next_state0, _layer0_record = run_layer0(
                hidden,
                cache_dir,
                state=attention_state_by_layer.get(0),
                prefetcher=prefetcher,
            )
            attention_state_by_layer[0] = next_state0

            layer_records = []
            mla_cache_bytes_total = 0
            mla_layers_seen = 0
            for layer in range(1, last_layer + 1):
                hidden, block_residual, next_state, record = run_layer(
                    layer,
                    hidden,
                    block_residual,
                    cache_dir,
                    attention_state=attention_state_by_layer.get(layer),
                    top_k=top_k,
                    use_mla_latent=use_mla_latent,
                    prefetcher=prefetcher,
                    total_layers=last_layer + 1,
                )
                attention_state_by_layer[layer] = next_state
                layer_record = {
                    "layer": layer,
                    "attention": record["attention"],
                    "chosen_experts": record["chosen_experts"],
                    "route_weights": record["route_weights"],
                }
                if record["attention"] == "mla":
                    # MLAState (eager) and MLALatentState (mla_latent.py)
                    # both expose .nbytes() -- see mla.py/mla_latent.py --
                    # so this reports the actual live attention-state size
                    # for whichever path use_mla_latent selected, growing
                    # token-by-token exactly as real generation would.
                    state_bytes = next_state.nbytes()
                    layer_record["attention_state_bytes"] = state_bytes
                    mla_cache_bytes_total += state_bytes
                    mla_layers_seen += 1
                layer_records.append(layer_record)

            logits, _exit_info = apply_exit_path(hidden, block_residual, cache_dir)
            candidates = top_candidates(logits, tokenizer, TOP_CANDIDATES_N)
            mx.clear_cache()
        except ResidentMemoryError as exc:
            aborted = True
            abort_reason = f"ResidentMemoryError at step {step}: {exc}"
            print(f"ABORT: {abort_reason}")
            break

        predicted_id = candidates[0]["token_id"]
        predicted_logit = candidates[0]["logit"]
        predicted_prob = candidates[0]["probability"]

        step_wall_ms = (time.perf_counter() - step_started) * 1000
        active_gib = mx.get_active_memory() / GIB

        tokens_out.append(
            {
                "step": step,
                "token_id_in": token_id_in,
                "token_text_in": safe_decode(tokenizer, token_id_in),
                "predicted_next_token_id": predicted_id,
                "predicted_next_token_text": candidates[0]["text"],
                "predicted_next_token_logit": predicted_logit,
                "predicted_next_token_prob": predicted_prob,
                "top5_candidates": candidates,
                "embedding_load_ms": embedding_load_ms,
                "wall_time_ms": step_wall_ms,
                "active_memory_gib_after": active_gib,
                "mla_cache_bytes_total": mla_cache_bytes_total,
                "mla_layers_with_state": mla_layers_seen,
                "mla_cache_bytes_per_layer": (
                    mla_cache_bytes_total / mla_layers_seen if mla_layers_seen else None
                ),
                "layers": layer_records,
            }
        )
        print(
            f"step={step:3d} token_in={token_id_in:6d} {tokens_out[-1]['token_text_in']!r:>12} "
            f"-> next={predicted_id:6d} {tokens_out[-1]['predicted_next_token_text']!r:>12} "
            f"p={predicted_prob:.4f} wall_ms={step_wall_ms:9.1f} active_gib={active_gib:.2f} "
            f"mla_cache_mib={mla_cache_bytes_total / 2**20:.3f} "
            f"resident_gib={resident_cache.stats['bytes_resident'] / GIB:.2f}"
        )

        if active_gib * GIB > active_memory_abort_bytes:
            aborted = True
            abort_reason = (
                f"active memory {active_gib:.2f} GiB exceeded the "
                f"{active_memory_abort_bytes / GIB:.0f} GiB abort threshold after step {step}"
            )
            print(f"ABORT: {abort_reason}")
            break

        token_id = predicted_id

    return {
        "autoregressive": True,
        "aborted": aborted,
        "abort_reason": abort_reason,
        "tokens": tokens_out,
    }


def run_independent_fallback_trace(
    cache_dir: Path,
    last_layer: int,
    num_tokens: int,
    top_k: int,
    tokenizer,
    use_mla_latent: bool = False,
    prefetcher: ExpertPrefetcher | None = None,
) -> dict:
    """NOT autoregressive: N distinct seeded tokens run fully independently
    (zero shared attention state, as every prior single-token script in this
    repo already does). Used only when the local checkpoint cannot support a
    genuine full-depth continuation.
    """
    seed_ids = list(FALLBACK_SEED_TOKEN_IDS)
    rng = np.random.default_rng(20260728)
    while len(seed_ids) < num_tokens:
        seed_ids.append(int(rng.integers(0, 163_840)))
    seed_ids = seed_ids[:num_tokens]

    tokens_out = []
    for step, token_id_in in enumerate(seed_ids):
        step_started = time.perf_counter()
        hidden = load_embedding(cache_dir, token_id_in)
        hidden, block_residual, _, _layer0_record = run_layer0(
            hidden, cache_dir, prefetcher=prefetcher
        )
        layer_records = []
        for layer in range(1, last_layer + 1):
            hidden, block_residual, _, record = run_layer(
                layer, hidden, block_residual, cache_dir, attention_state=None, top_k=top_k,
                use_mla_latent=use_mla_latent, prefetcher=prefetcher, total_layers=last_layer + 1,
            )
            layer_records.append(
                {
                    "layer": layer,
                    "attention": record["attention"],
                    "chosen_experts": record["chosen_experts"],
                    "route_weights": record["route_weights"],
                }
            )
        step_wall_ms = (time.perf_counter() - step_started) * 1000
        tokens_out.append(
            {
                "step": step,
                "token_id_in": token_id_in,
                "token_text_in": safe_decode(tokenizer, token_id_in),
                "wall_time_ms": step_wall_ms,
                "layers": layer_records,
            }
        )
        print(f"[FALLBACK, non-autoregressive] step={step} token_id={token_id_in} wall_ms={step_wall_ms:.1f}")

    return {"autoregressive": False, "aborted": False, "abort_reason": None, "tokens": tokens_out}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--num-tokens", type=int, default=DEFAULT_NUM_TOKENS)
    parser.add_argument("--start-token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--max-resident-gib", type=float, default=DEFAULT_MAX_RESIDENT_GIB)
    parser.add_argument(
        "--active-memory-abort-gib", type=float, default=DEFAULT_ACTIVE_MEMORY_ABORT_GIB
    )
    parser.add_argument(
        "--json", type=Path, default=Path("benchmark_results/route_trace_2026-07-28.json")
    )
    parser.add_argument(
        "--mla-latent",
        action="store_true",
        help="use mla_latent.py's compressed-latent, matrix-absorbed MLA "
        "cache instead of the eager reconstructed KV cache for every MLA "
        "layer. Default: off. Each step's JSON record includes "
        "mla_cache_bytes_total/mla_cache_bytes_per_layer either way, so "
        "runs with and without this flag can be compared directly.",
    )
    parser.add_argument(
        "--prefetch",
        action="store_true",
        help="cross-layer expert prefetch (expert_prefetch.py). Default: off.",
    )
    parser.add_argument(
        "--prefetch-topk",
        type=int,
        default=16,
        help="experts to over-fetch per predicted layer (see expert_prefetch.py)",
    )
    args = parser.parse_args()

    available = max_available_layer(args.cache)
    if available < 0:
        raise SystemExit(f"layer 0 shard missing under {args.cache}; cannot run")
    full_depth_available = available == TOTAL_LAYERS - 1
    last_layer = available

    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    resident_cache = ResidentWeightCache(
        group_size=DEFAULT_GROUP_SIZE,
        bits=DEFAULT_BITS,
        max_resident_bytes=int(args.max_resident_gib * GIB),
    )
    install_residency_patches(resident_cache)
    tokenizer = load_tokenizer(args.cache)
    prefetcher = (
        ExpertPrefetcher(args.cache, topk=args.prefetch_topk) if args.prefetch else None
    )

    started = time.perf_counter()
    if full_depth_available:
        print(
            f"Full {TOTAL_LAYERS}-layer checkpoint available locally -- running a "
            f"GENUINE AUTOREGRESSIVE trace of {args.num_tokens} tokens, greedy "
            "decoding, attention state threaded across steps per layer, "
            f"resident-weight cache ceiling {args.max_resident_gib:.0f} GiB."
        )
        trace = run_autoregressive_trace(
            args.cache,
            last_layer,
            args.num_tokens,
            args.start_token_id,
            args.top_k,
            resident_cache,
            int(args.active_memory_abort_gib * GIB),
            tokenizer,
            use_mla_latent=args.mla_latent,
            prefetcher=prefetcher,
        )
    else:
        print(
            "=" * 78
            + "\nWARNING: only layers 0-"
            + str(available)
            + f" of {TOTAL_LAYERS - 1} are locally complete. A truncated forward "
            "pass's predicted next token is linguistic noise (see generate_token.py), "
            "so genuine autoregressive continuation is NOT achievable right now. "
            "FALLING BACK to distinct, independent, non-autoregressive seeded tokens. "
            "Cache-locality conclusions from this fallback trace are WEAKER than a "
            "true sequential trace -- treat them as an upper bound at best, not a "
            "measurement of real generation behaviour.\n" + "=" * 78
        )
        trace = run_independent_fallback_trace(
            args.cache, last_layer, args.num_tokens, args.top_k, tokenizer,
            use_mla_latent=args.mla_latent, prefetcher=prefetcher,
        )
    wall_time_ms = (time.perf_counter() - started) * 1000
    if prefetcher is not None:
        prefetcher.shutdown()

    result = {
        "note": (
            "Genuine multi-token autoregressive routing trace: each token's "
            "greedily predicted output token (argmax, temperature 0) is fed "
            "back in as the next step's input, with per-layer KDA/MLA "
            "attention state threaded across steps (not reset per token). "
            "Non-expert weights are quantized to affine 8-bit group_size=64 "
            "and kept GPU-resident for the process lifetime (resident_weights."
            "ResidentWeightCache) except the router gate weight, which is "
            "deliberately kept in full precision (quantizing it was measured "
            "to change routing). Routed EXPERT bytes are never cached and "
            "are re-read from disk every single token/layer, matching real "
            "per-token routing cost."
            if trace["autoregressive"]
            else "NOT AUTOREGRESSIVE -- fallback trace of independent seeded "
            "tokens with zero shared attention state, used because the local "
            "checkpoint could not support a genuine full-depth continuation "
            "at run time. Cache-locality conclusions from this trace are "
            "weaker than a true sequential trace."
        ),
        "autoregressive": trace["autoregressive"],
        "aborted": trace["aborted"],
        "abort_reason": trace["abort_reason"],
        "decoding": "greedy argmax, temperature=0" if trace["autoregressive"] else "n/a (independent seeds)",
        "start_token_id": args.start_token_id,
        "requested_num_tokens": args.num_tokens,
        "completed_num_tokens": len(trace["tokens"]),
        "last_layer_executed": last_layer,
        "total_layers": TOTAL_LAYERS,
        "moe_layers_traced": last_layer,  # layers 1..last_layer all have routers
        "top_k": args.top_k,
        "mla_latent_enabled": args.mla_latent,
        "max_resident_gib": args.max_resident_gib,
        "active_memory_abort_gib": args.active_memory_abort_gib,
        "resident_cache_stats": {
            **resident_cache.stats,
            "bytes_resident_gib": resident_cache.stats["bytes_resident"] / GIB,
        },
        "prefetch": (
            {"enabled": True, **prefetcher.summary()}
            if prefetcher is not None
            else {"enabled": False}
        ),
        "wall_time_ms": wall_time_ms,
        "metal_memory_mib": {
            "active": mx.get_active_memory() / 2**20,
            "peak": mx.get_peak_memory() / 2**20,
        },
        "tokens": trace["tokens"],
    }

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(
        f"wrote {args.json} tokens={len(trace['tokens'])} "
        f"autoregressive={trace['autoregressive']} aborted={trace['aborted']} "
        f"wall_time_s={wall_time_ms / 1000:.1f} "
        f"resident_gib={resident_cache.stats['bytes_resident'] / GIB:.2f}"
    )


if __name__ == "__main__":
    main()
