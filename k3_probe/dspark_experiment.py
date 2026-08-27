"""Default-off DSpark speculative-decoding experiment for the warm K3 path.

This module is intentionally an experiment driver, not a production decoder.
It loads the public RadixArk DSpark checkpoint through the Apple MLX DFlash
implementation, asks it for proposals, and verifies every proposal with the
existing exact K3 layer-major verifier.  The target remains authoritative:
draft tokens are never emitted unless the target predicts the same token.

The target-side wrapper is deliberately small.  WarmContext is a procedural
K3 runner rather than an ``mlx.nn.Module``, so this driver captures the five
target hidden states required by DSpark from ``verify_layer_major_exact`` and
binds the draft to data-only K3 embedding/LM-head adapters.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Iterable

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from benchmark_moe import load_bf16
from benchmark_token_window import BOS_TOKEN_ID, EMBEDDING_SHARD
from generate_token import LM_HEAD_NAME, TOTAL_LAYERS
from perfect_draft import verify_layer_major_exact
from safetensor_reader import get_shard
from warm_handlers import WarmContext


DEFAULT_DRAFT_DIR = (
    Path("~").expanduser()
    / "Library"
    / "Caches"
    / "k3-draft-models"
    / "kimi-k3-dspark-radix"
)
TARGET_LAYER_IDS = (7, 23, 51, 67, 83)
BLOCK_SIZE = 7
VOCAB_SIZE = 163840


class K3Embedding:
    """Small row-reader adapter for the draft's target-vocabulary embedding."""

    embed_scale = 1.0

    def __init__(self, cache_dir: Path):
        self._shard = get_shard(Path(cache_dir) / EMBEDDING_SHARD)

    def __call__(self, token_ids: mx.array) -> mx.array:
        ids = np.asarray(token_ids).astype(np.int64).reshape(-1).tolist()
        rows = [self._shard.bf16_row("language_model.model.embed_tokens.weight", int(i))
                for i in ids]
        result = mx.array(np.asarray(rows), dtype=mx.float16)
        return mx.reshape(result, tuple(token_ids.shape) + (7168,))


class K3LMHead(nn.Module):
    """Data-only adapter matching MLX Linear's ``x @ weight.T`` convention."""

    def __init__(self, cache_dir: Path):
        super().__init__()
        shard = get_shard(Path(cache_dir) / EMBEDDING_SHARD)
        self.weight = load_bf16(shard, LM_HEAD_NAME)

    def __call__(self, hidden: mx.array) -> mx.array:
        return hidden.astype(mx.float32) @ mx.transpose(self.weight.astype(mx.float32))


def _make_config(cfg: dict):
    # The published config calls this field ``rope_parameters`` while the
    # DFlash MLX reference uses the older ``rope_scaling`` spelling.
    from dflash.model_mlx import DFlashConfig

    rope = dict(cfg.get("rope_parameters") or cfg.get("rope_scaling") or {})
    rope_theta = float(rope.pop("rope_theta", cfg.get("rope_theta", 10000.0)))
    rope.setdefault("rope_type", "yarn")
    return DFlashConfig(
        hidden_size=int(cfg["hidden_size"]),
        num_hidden_layers=int(cfg["num_hidden_layers"]),
        num_attention_heads=int(cfg["num_attention_heads"]),
        num_key_value_heads=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg["head_dim"]),
        intermediate_size=int(cfg["intermediate_size"]),
        vocab_size=int(cfg["vocab_size"]),
        rms_norm_eps=float(cfg["rms_norm_eps"]),
        rope_theta=rope_theta,
        max_position_embeddings=int(cfg["max_position_embeddings"]),
        block_size=int(cfg["block_size"]),
        target_layer_ids=tuple(int(i) for i in cfg["dflash_config"]["target_layer_ids"]),
        num_target_layers=int(cfg["num_target_layers"]),
        mask_token_id=int(cfg["dflash_config"]["mask_token_id"]),
        rope_scaling=rope,
        layer_types=tuple(cfg.get("layer_types") or ("full_attention",) * int(cfg["num_hidden_layers"])),
        sliding_window=cfg.get("sliding_window"),
        final_logit_softcapping=cfg.get("final_logit_softcapping"),
    )


def load_draft_local(draft_dir: Path, target_cache: Path):
    """Load DSpark from a verified local directory without remote code."""
    sys.path.insert(0, "/tmp/k3-dflash-src.kYpgXs")
    from dflash.model_mlx import DFlashDraftModel

    draft_dir = Path(draft_dir)
    config = _make_config(json.loads((draft_dir / "config.json").read_text()))
    model = DFlashDraftModel(config)
    weights = {
        name: value
        for name, value in mx.load(str(draft_dir / "model.safetensors")).items()
        if name in set(model.parameters().keys())
    }
    # MLX returns nested parameter dictionaries; flattening the complete
    # model is unnecessary.  The published confidence/Markov heads are not
    # part of the DFlash logits path and are intentionally ignored.
    all_weights = {name: value for name, value in mx.load(str(draft_dir / "model.safetensors")).items()}
    ignored = {"confidence_head.proj.bias", "confidence_head.proj.weight",
               "markov_head.markov_w1.weight", "markov_head.markov_w2.weight"}
    model.load_weights([(name, value) for name, value in all_weights.items() if name not in ignored])
    model.embed_tokens = K3Embedding(target_cache)
    model.embed_scale = 1.0
    model.lm_head = K3LMHead(target_cache)
    mx.eval(model.parameters())
    return model


def _concat_hidden(hidden_by_layer: dict[int, mx.array], layer_ids: Iterable[int]) -> mx.array:
    missing = [layer for layer in layer_ids if layer not in hidden_by_layer]
    if missing:
        raise RuntimeError(f"target hidden capture missing layers {missing}")
    # K3's dense layer returns either ``(hidden,)`` or ``(1, hidden)``
    # depending on which MLX kernel materialized the residual.  DSpark's
    # target feature is always a single flat feature row, so normalize that
    # representation before building the sequence axis.
    return mx.concatenate(
        [mx.reshape(hidden_by_layer[layer], (-1,)) for layer in layer_ids],
        axis=-1,
    )


def _greedy(logits: mx.array) -> list[int]:
    return np.argmax(np.asarray(logits), axis=-1).reshape(-1).astype(np.int64).tolist()


def _state_roots(result: dict) -> tuple[str | None, str | None]:
    return result.get("kda_state_root_sha256"), result.get("mla_state_root_sha256")


def _make_context(cache_dir: Path, *, resident_weights: bool) -> WarmContext:
    if not resident_weights:
        # The published DSpark draft was trained against the target's native
        # BF16 dense weights.  This opt-in diagnostic removes the existing
        # resident affine-8 patch so we can measure whether that quantization
        # is suppressing draft acceptance.  It never changes the production
        # warm path; the command-line default remains resident_weights=True.
        import warm_handlers
        warm_handlers.install_residency_patches = lambda _cache: None
    return WarmContext(cache_dir, warmup=True)


def run_speculative(
    cache_dir: Path,
    draft_dir: Path,
    output_tokens: int = 8,
    *,
    resident_weights: bool = True,
) -> dict:
    if output_tokens < 1:
        raise ValueError("output_tokens must be positive")
    mx.set_default_device(mx.gpu)
    ctx = _make_context(cache_dir, resident_weights=resident_weights)
    draft = load_draft_local(draft_dir, cache_dir)
    draft_cache = draft.make_cache()
    mask_id = int(json.loads((Path(draft_dir) / "config.json").read_text())["dflash_config"]["mask_token_id"])

    started = time.perf_counter()
    first = verify_layer_major_exact(
        ctx,
        [BOS_TOKEN_ID],
        last_layer=TOTAL_LAYERS - 1,
        capture_target_layer_ids=TARGET_LAYER_IDS,
        external_expert_ingestion=True,
        direct_grouped_expert_ingestion=True,
        include_observables=True,
    )
    ctx.attention_state_by_layer = dict(first["attention_state_by_layer"])
    hidden_history = [_concat_hidden(first["target_hidden_by_position"][0], TARGET_LAYER_IDS)]
    emitted = [int(first["steps"][0]["predicted_next_token_id"])]
    acceptance_lengths: list[int] = []
    windows: list[dict] = []
    consumed_target_logits = [first["steps"][0].get("logits_sha256")]
    consumed_target_hidden = [first["steps"][0].get("final_hidden_sha256")]
    current = emitted[-1]

    while len(emitted) < output_tokens:
        target_hidden = mx.stack(hidden_history, axis=0)[None, ...]
        block = mx.array([[current] + [mask_id] * BLOCK_SIZE], dtype=mx.int32)
        draft_started = time.perf_counter()
        draft_logits = draft(
            block,
            target_hidden,
            draft_cache,
            logits_start=1,
        )
        mx.eval(draft_logits)
        proposals = _greedy(draft_logits)
        draft_ms = (time.perf_counter() - draft_started) * 1000

        verify_started = time.perf_counter()
        verified = verify_layer_major_exact(
            ctx,
            [current, *proposals],
            last_layer=TOTAL_LAYERS - 1,
            capture_target_layer_ids=TARGET_LAYER_IDS,
            external_expert_ingestion=True,
            direct_grouped_expert_ingestion=True,
            include_observables=True,
        )
        steps = verified["steps"]
        accepted = 0
        while accepted < len(proposals):
            if int(steps[accepted]["predicted_next_token_id"]) != int(proposals[accepted]):
                break
            accepted += 1
        bonus = int(steps[accepted]["predicted_next_token_id"])
        new_tokens = [*proposals[:accepted], bonus]
        prefix_states = verified["attention_state_by_position"]
        ctx.attention_state_by_layer = dict(prefix_states[accepted])
        prefix_hiddens = verified["target_hidden_by_position"][: accepted + 1]
        for hidden_by_layer in prefix_hiddens:
            hidden_history.append(_concat_hidden(hidden_by_layer, TARGET_LAYER_IDS))
        # The next pending token is the unconsumed target bonus.  Keep only
        # the target hidden history through the accepted input prefix, exactly
        # as DFlash's cache rollback does.
        current = bonus
        emitted.extend(new_tokens)
        acceptance_lengths.append(accepted + 1)
        # Positions 0..accepted are actually consumed into the committed
        # target state.  A rejection's bonus at position ``accepted`` is
        # predicted but not consumed; the accepted-prefix state mapping above
        # makes this distinction explicit.
        consumed_target_logits.extend(
            s.get("logits_sha256") for s in steps[: accepted + 1]
        )
        consumed_target_hidden.extend(
            s.get("final_hidden_sha256") for s in steps[: accepted + 1]
        )
        windows.append({
            "proposed": proposals,
            "accepted": accepted,
            "emitted": new_tokens,
            "draft_ms": draft_ms,
            "verify_ms": (time.perf_counter() - verify_started) * 1000,
            "target_token_ids": [int(s["predicted_next_token_id"]) for s in steps],
            "target_logits_sha256": [s.get("logits_sha256") for s in steps],
            "target_hidden_sha256": [s.get("final_hidden_sha256") for s in steps],
            "committed_kda_state_root": verified.get("kda_state_roots_by_position", [None])[accepted],
            "committed_mla_state_root": verified.get("mla_state_roots_by_position", [None])[accepted],
            "kda_state_root": verified.get("kda_state_root_sha256"),
            "mla_state_root": verified.get("mla_state_root_sha256"),
        })

        if (trim := len(proposals) - accepted) > 0:
            # Match the published MLX DFlash cache rollback for the rejected
            # suffix.  This does not affect target state, which is committed
            # from the exact prefix mapping above.
            from dflash.model_mlx import _trim_recent_cache
            _trim_recent_cache(draft_cache, trim)

    return {
        "mode": "dspark_speculative",
        "output_tokens_requested": output_tokens,
        "token_ids": emitted[:output_tokens],
        "acceptance_lengths": acceptance_lengths,
        "mean_acceptance": float(np.mean(acceptance_lengths)) if acceptance_lengths else 0.0,
        "wall_time_s": time.perf_counter() - started,
        "tok_per_s": output_tokens / (time.perf_counter() - started),
        "windows": windows,
        "consumed_target_logits_sha256": consumed_target_logits[:output_tokens],
        "consumed_target_hidden_sha256": consumed_target_hidden[:output_tokens],
        "first_kda_state_root": _state_roots(first)[0],
        "first_mla_state_root": _state_roots(first)[1],
    }


def run_baseline(
    cache_dir: Path,
    output_tokens: int = 8,
    *,
    resident_weights: bool = True,
) -> dict:
    mx.set_default_device(mx.gpu)
    ctx = _make_context(cache_dir, resident_weights=resident_weights)
    started = time.perf_counter()
    token = BOS_TOKEN_ID
    emitted: list[int] = []
    steps: list[dict] = []
    for _ in range(output_tokens):
        result = ctx._run_token_step(
            token,
            TOTAL_LAYERS - 1,
            top_k=16,
            mla_latent=False,
            prefetch=False,
            prefetch_topk=16,
            include_routes=True,
            external_expert_ingestion=True,
            direct_grouped_expert_ingestion=True,
            include_output_digest=True,
        )
        token = int(result["predicted_next_token_id"])
        emitted.append(token)
        steps.append(result)
    elapsed = time.perf_counter() - started
    return {
        "mode": "baseline_sequential",
        "output_tokens_requested": output_tokens,
        "token_ids": emitted,
        "wall_time_s": elapsed,
        "tok_per_s": output_tokens / elapsed,
        "logits_sha256": [s["logits_sha256"] for s in steps],
        "hidden_sha256": [s["final_hidden_sha256"] for s in steps],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--draft", type=Path, default=DEFAULT_DRAFT_DIR)
    parser.add_argument("--tokens", type=int, default=8)
    parser.add_argument("--mode", choices=("baseline", "speculative"), default="speculative")
    parser.add_argument("--no-resident", action="store_true",
                        help="diagnostic only: keep native BF16 dense weights")
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    resident_weights = not args.no_resident
    result = (
        run_baseline(args.cache, args.tokens, resident_weights=resident_weights)
        if args.mode == "baseline"
        else run_speculative(args.cache, args.draft, args.tokens, resident_weights=resident_weights)
    )
    result["resident_weights"] = resident_weights
    result["checkpoint"] = str(args.cache)
    result["draft"] = str(args.draft)
    args.json.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
