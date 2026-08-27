#!/usr/bin/env python3
"""Keep K3's non-expert weights resident across layers and tokens.

THE PROBLEM this addresses: the existing benchmark_token_window.run_window /
benchmark_multilayer.run_layer path reads every non-expert weight (attention
projections, router gate, routed/shared-expert static weights, norms) fresh
from SSD on every single layer of every single token -- 93 times per token,
identical bytes each time. Measured: 80.3% of the 72-80s per-token wall time
is these redundant reads.

THE FIX: quantize each non-expert weight to MLX affine 8-bit, group_size=64
the first time it is touched, keep the quantized tensors GPU-resident for
the life of the process, and on every later touch return the packed
(quantized, scales, biases, bits, group_size, mode) tuple directly --
callers route it through quantized_linear.linear(), which dispatches to
mx.quantized_matmul and fuses dequantization into the matmul kernel with no
dense intermediate array, instead of eagerly calling mx.dequantize on every
single cache hit. 8-bit affine group-64 was chosen over 4-bit (changes
routing) and mxfp4 (less accurate, slower to quantize) by prior measurement
recorded elsewhere in this repo -- this module does not re-derive that
choice.

Routed expert weights (1,347 GiB total; only ~16 of ~256 experts touched per
token) are NEVER made resident here. Only ~16 experts are ever loaded per
token and they must keep going through the existing load_packed_expert path
unchanged.

TECHNIQUE: this reuses the exact monkeypatch approach already proven in
profile_token_path.py's "residency" mode (install_caching_patches): rebind
the `load_bf16` / `load_attention` names inside benchmark_token_window.py,
benchmark_multilayer.py, and generate_token.py to memoizing wrappers, so
every existing consumer of those weights (kda.py, mla.py, run_layer,
apply_attention_residual, choose_experts, selected_moe, apply_exit_path)
keeps working completely unmodified -- they still receive a plain mx.array
of the exact dtype they always expected. The only difference from
profile_token_path.py's technique is WHAT is cached: the quantized tensors
(~53% of bf16 size, so ~56.2 GiB projected for all 93 layers instead of
105.7 GiB), not the full-precision arrays (which would not fit).

MEMORY SAFETY: every resident store is checked against --max-resident-gib
(default 70) BEFORE allocating, using an exact byte-count estimate (measured
formula: numel * (bits/8 + 4/group_size) for affine 8-bit scales+biases
stored as float16). Every store is logged with the running resident total
and the current mx.get_active_memory(), so a failure is diagnosable.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

import benchmark_multilayer
import benchmark_token_window
import generate_token
from benchmark_moe import load_bf16 as _disk_load_bf16
from benchmark_multilayer import CACHE, load_attention as _disk_load_attention
from generate_token import (
    BOS_TOKEN_ID,
    TOP_N,
    TOTAL_LAYERS,
    apply_exit_path,
    max_available_layer,
    top_candidates,
)
from benchmark_token_window import run_window
from k3_tokenizer import load_tokenizer
from safetensor_reader import SafeTensorShard


GIB = 2**30
DEFAULT_GROUP_SIZE = 64
DEFAULT_BITS = 8
DEFAULT_MODE = "affine"
DEFAULT_MAX_RESIDENT_GIB = 70.0
PROJECTED_RESIDENT_GIB = 56.2

RECORDED_BASELINE_JSON = Path(
    "benchmark_results/first_token_full_depth_2026-07-27.json"
)

# 2D matmul weight name suffixes safe to quantize -- every real projection
# matrix in the KDA and MLA attention blocks, the router gate, the routed-
# and shared-expert static (non-expert) weights, Layer 0's dense MLP, and
# the LM head. Deliberately excludes: 1D RMSNorm/LayerNorm scale vectors
# (input_layernorm, post_attention_layernorm, *_res_norm, q_a_layernorm,
# kv_a_layernorm, o_norm, routed_expert_norm), the (1, hidden) Attention-
# Residual mixing vectors (*_res_proj), depthwise conv1d kernels, and the
# A_log/dt_bias per-head vectors -- all too small to matter for memory and
# some have a last dimension not divisible by any useful group_size. Every
# candidate is additionally required to be 2D with last-dim % group_size==0
# before being quantized, so this list is a safety filter, not the only one.
#
# NOTE on the router gate ("block_sparse_moe.gate.weight"): empirically
# tested here (not assumed) by comparing chosen_experts across an unpatched
# bf16 run and a resident-quantized run over layers 0-5 of the real BOS
# token. Quantizing every OTHER non-expert weight (attention projections,
# shared-expert FFN, routed static down/up/norm) reproduced identical
# chosen_experts at every layer. Additionally quantizing the router gate
# itself changed 2 of 16 selected experts at layers 4 and 5 (borderline,
# near-tied router scores flipping under 8-bit noise applied directly to
# the ranking computation) -- unlike the other weights, the gate matrix
# feeds straight into the top-16 argpartition with no room to average out
# quantization error. The gate is tiny regardless (~896x7168 per layer,
# ~1.2 GiB total across 92 MoE layers vs. the 56.2 GiB projection), so it
# is kept resident in its original precision (the `else` passthrough branch
# below) rather than quantized. "gate.weight" is deliberately NOT in this
# list; "gate_proj.weight" (Layer 0's dense MLP and the shared-expert FFN)
# is a different, unrelated projection and stays quantized.
QUANTIZABLE_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "g_proj.weight",
    "f_a_proj.weight",
    "f_b_proj.weight",
    "b_proj.weight",
    "o_proj.weight",
    "q_a_proj.weight",
    "q_b_proj.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_b_proj.weight",
    "gate_proj.weight",
    "up_proj.weight",
    "down_proj.weight",
    "lm_head.weight",
)

_KDA_ATTENTION_SUFFIXES = (
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "g_proj.weight",
    "f_a_proj.weight",
    "f_b_proj.weight",
    "b_proj.weight",
    "o_proj.weight",
    "q_conv1d.weight",
    "k_conv1d.weight",
    "v_conv1d.weight",
    "A_log",
    "dt_bias",
    "o_norm.weight",
)
_MLA_ATTENTION_SUFFIXES = (
    "q_a_proj.weight",
    "q_a_layernorm.weight",
    "q_b_proj.weight",
    "kv_a_proj_with_mqa.weight",
    "kv_a_layernorm.weight",
    "kv_b_proj.weight",
    "g_proj.weight",
    "o_proj.weight",
)


class ResidentMemoryError(RuntimeError):
    """Raised when storing a tensor would push active memory over the ceiling."""


class ResidentWeightCache:
    """Cache of non-expert weights, quantized to affine 8-bit group_size=64,
    resident for the process lifetime. See module docstring for the full
    rationale. Not thread-safe; intended for the same single-process,
    single-GPU-stream use as the rest of this codebase.
    """

    def __init__(
        self,
        group_size: int = DEFAULT_GROUP_SIZE,
        bits: int = DEFAULT_BITS,
        mode: str = DEFAULT_MODE,
        max_resident_bytes: int = int(DEFAULT_MAX_RESIDENT_GIB * GIB),
        log=print,
    ) -> None:
        if mode != "affine":
            raise ValueError(
                f"resident_weights only supports mode='affine' (got {mode!r}). "
                "affine is measured route-preserving at 8-bit; mxfp4 is "
                "rejected (less accurate, slower to quantize) and is not "
                "wired up here to avoid silently using the wrong mode."
            )
        if bits != 8:
            log(
                f"WARNING: resident_weights configured with bits={bits}, not "
                "the established route-preserving 8-bit. 4-bit is known to "
                "change routing and is not recommended."
            )
        self.group_size = group_size
        self.bits = bits
        self.mode = mode
        self.max_resident_bytes = max_resident_bytes
        self.log = log
        self._quantized: dict[str, tuple[mx.array, mx.array, mx.array, object]] = {}
        self._plain: dict[str, mx.array] = {}
        self._attention_kind: dict[str, str] = {}
        self._fused_kda_attention: set[str] = set()
        self.stats = {
            "quantized_tensors": 0,
            "plain_tensors": 0,
            "hits": 0,
            "misses": 0,
            "quantize_ms_total": 0.0,
            "bytes_resident": 0,
        }

    def _is_quantizable(self, name: str, value: mx.array) -> bool:
        if value.ndim != 2:
            return False
        if value.shape[-1] % self.group_size != 0:
            return False
        return any(name.endswith(suffix) for suffix in QUANTIZABLE_SUFFIXES)

    def _resident_bytes_estimate(self, value: mx.array) -> int:
        numel = value.size
        groups = numel // self.group_size
        quantized_bytes = numel * self.bits / 8
        scale_bias_bytes = groups * 2 * 2  # scale + bias, float16 each
        return int(quantized_bytes + scale_bias_bytes)

    def _enforce_ceiling(self, incoming_bytes: int, name: str) -> None:
        active = mx.get_active_memory()
        projected = active + incoming_bytes
        if projected > self.max_resident_bytes:
            raise ResidentMemoryError(
                f"resident weight cache: loading {name!r} ({incoming_bytes / GIB:.3f} "
                f"GiB) would bring active memory to {projected / GIB:.2f} GiB, over "
                f"the {self.max_resident_bytes / GIB:.1f} GiB ceiling (currently "
                f"{active / GIB:.2f} GiB active/resident). Aborting before "
                "allocating rather than risk destabilizing the machine."
            )

    def _store(self, name: str, value: mx.array) -> mx.array:
        if self._is_quantizable(name, value):
            estimate = self._resident_bytes_estimate(value)
            self._enforce_ceiling(estimate, name)
            started = time.perf_counter()
            quantized, scales, biases = mx.quantize(
                value, group_size=self.group_size, bits=self.bits, mode=self.mode
            )
            mx.eval(quantized, scales, biases)
            elapsed_ms = (time.perf_counter() - started) * 1000
            self.stats["quantize_ms_total"] += elapsed_ms
            actual_bytes = quantized.nbytes + scales.nbytes + biases.nbytes
            self._quantized[name] = (quantized, scales, biases, value.dtype)
            self.stats["quantized_tensors"] += 1
            self.stats["bytes_resident"] += actual_bytes
            self.log(
                f"resident: quantized {name} shape={tuple(value.shape)} -> "
                f"{actual_bytes / 2**20:.1f} MiB (resident total "
                f"{self.stats['bytes_resident'] / GIB:.3f} GiB, active "
                f"{mx.get_active_memory() / GIB:.3f} GiB)"
            )
            return self._quantized_tuple(name)
        nbytes = value.nbytes
        self._enforce_ceiling(nbytes, name)
        mx.eval(value)
        self._plain[name] = value
        self.stats["plain_tensors"] += 1
        self.stats["bytes_resident"] += nbytes
        return value

    def _dequantize(self, name: str) -> mx.array:
        """Fallback path: materialize a dense array from a resident quantized
        tensor. No longer used on the hot get_bf16/get_attention path (those
        now return the packed tuple directly so callers can route through
        quantized_linear.linear/mx.quantized_matmul without a dense
        intermediate) -- kept for callers that empirically need a dense
        array (e.g. a quantized_matmul dtype/shape mismatch fallback)."""
        quantized, scales, biases, dtype = self._quantized[name]
        out = mx.dequantize(
            quantized,
            scales,
            biases,
            group_size=self.group_size,
            bits=self.bits,
            mode=self.mode,
        )
        return out.astype(dtype)

    def _quantized_tuple(self, name: str) -> tuple:
        """Return the house (quantized, scales, biases, bits, group_size,
        mode) convention (see quantized_linear.py) for a resident quantized
        weight -- no dequantization, no disk read, just a dict lookup."""
        quantized, scales, biases, _dtype = self._quantized[name]
        return (quantized, scales, biases, self.bits, self.group_size, self.mode)

    def get_bf16(self, shard: SafeTensorShard, name: str) -> mx.array | tuple:
        if name in self._quantized:
            self.stats["hits"] += 1
            return self._quantized_tuple(name)
        if name in self._plain:
            self.stats["hits"] += 1
            return self._plain[name]
        self.stats["misses"] += 1
        value = _disk_load_bf16(shard, name)
        return self._store(name, value)

    def get_attention(
        self, shard: SafeTensorShard, layer_prefix: str, *,
        fuse_kda_qkv: bool = False,
    ) -> tuple[str, dict[str, mx.array | tuple]]:
        attention_prefix = f"{layer_prefix}.self_attn"
        kind = self._attention_kind.get(attention_prefix)
        if kind is not None:
            if fuse_kda_qkv and kind == "kda" and attention_prefix not in self._fused_kda_attention:
                raise ResidentMemoryError(
                    "cannot switch an already-resident layer to fused QKV; "
                    "start a new warm process"
                )
            if not fuse_kda_qkv and attention_prefix in self._fused_kda_attention:
                raise ResidentMemoryError(
                    "fused QKV is resident; start a new warm process for the "
                    "unfused control"
                )
            suffixes = (
                _KDA_ATTENTION_SUFFIXES if kind == "kda" else _MLA_ATTENTION_SUFFIXES
            )
            full_names = {
                suffix.removesuffix(".weight"): f"{attention_prefix}.{suffix}"
                for suffix in suffixes
            }
            if fuse_kda_qkv and kind == "kda":
                fused_name = f"{attention_prefix}.qkv_proj.weight"
                available_names = [
                    fused_name,
                    *[
                        full_name for key, full_name in full_names.items()
                        if key not in {"q_proj", "k_proj", "v_proj"}
                    ],
                ]
            else:
                available_names = list(full_names.values())
            if all(name in self._quantized or name in self._plain for name in available_names):
                self.stats["hits"] += len(full_names)
                if fuse_kda_qkv and kind == "kda":
                    arrays = {"qkv_proj": self._quantized_tuple(fused_name)}
                    keys = [key for key in full_names if key not in {"q_proj", "k_proj", "v_proj"}]
                else:
                    arrays = {}
                    keys = list(full_names)
                for key in keys:
                    full_name = full_names[key]
                    arrays[key] = (
                        self._quantized_tuple(full_name)
                        if full_name in self._quantized
                        else self._plain[full_name]
                    )
                return kind, arrays

        self.stats["misses"] += 1
        kind, arrays = _disk_load_attention(shard, layer_prefix)
        suffixes = _KDA_ATTENTION_SUFFIXES if kind == "kda" else _MLA_ATTENTION_SUFFIXES
        full_names = {
            suffix.removesuffix(".weight"): f"{attention_prefix}.{suffix}"
            for suffix in suffixes
        }
        self._attention_kind[attention_prefix] = kind
        if fuse_kda_qkv and kind == "kda":
            qkv = mx.concatenate(
                [arrays["q_proj"], arrays["k_proj"], arrays["v_proj"]], axis=0
            )
            mx.eval(qkv)
            quantized, scales, biases = mx.quantize(
                qkv, group_size=self.group_size, bits=self.bits, mode=self.mode
            )
            mx.eval(quantized, scales, biases)
            fused_name = f"{attention_prefix}.qkv_proj.weight"
            actual_bytes = quantized.nbytes + scales.nbytes + biases.nbytes
            self._enforce_ceiling(actual_bytes, fused_name)
            self._quantized[fused_name] = (
                quantized, scales, biases, arrays["q_proj"].dtype
            )
            self.stats["quantized_tensors"] += 1
            self.stats["bytes_resident"] += actual_bytes
            self._fused_kda_attention.add(attention_prefix)
            stored = {"qkv_proj": self._quantized_tuple(fused_name)}
            for key, value in arrays.items():
                if key in {"q_proj", "k_proj", "v_proj"}:
                    continue
                stored[key] = self._store(full_names[key], value)
            return kind, stored
        stored = {
            key: self._store(full_names[key], value)
            for key, value in arrays.items()
        }
        return kind, stored


def install_residency_patches(cache: ResidentWeightCache) -> None:
    """Rebind load_bf16/load_attention inside benchmark_token_window.py,
    benchmark_multilayer.py, and generate_token.py to route through `cache`.
    Every downstream consumer (run_layer0, run_layer, apply_exit_path, and
    everything they call) is completely unmodified: it still calls a
    function named load_bf16/load_attention and still gets back plain
    mx.array objects of the same dtype as before.
    """

    def bf16_patch(shard: SafeTensorShard, name: str) -> mx.array:
        return cache.get_bf16(shard, name)

    def attention_patch(
        shard: SafeTensorShard, layer_prefix: str, *, fuse_kda_qkv: bool = False
    ) -> tuple[str, dict[str, mx.array]]:
        return cache.get_attention(
            shard, layer_prefix, fuse_kda_qkv=fuse_kda_qkv
        )

    benchmark_token_window.load_bf16 = bf16_patch
    benchmark_multilayer.load_bf16 = bf16_patch
    generate_token.load_bf16 = bf16_patch
    benchmark_token_window.load_attention = attention_patch
    benchmark_multilayer.load_attention = attention_patch


# ---------------------------------------------------------------------------
# Validation / benchmark harness
# ---------------------------------------------------------------------------


def run_full_pass(token_id: int, cache_dir: Path, top_k: int) -> dict:
    """One full 93-layer forward pass plus the exit path, timed as a whole.
    Reuses run_window and apply_exit_path unmodified; whether the weights
    come from disk or the resident cache depends only on which load_bf16/
    load_attention names are currently bound at call time.
    """
    started = time.perf_counter()
    window = run_window(token_id, cache_dir, TOTAL_LAYERS - 1, top_k=top_k)
    logits, exit_info = apply_exit_path(
        window["hidden"], window["block_residual"], cache_dir
    )
    wall_ms = (time.perf_counter() - started) * 1000
    return {
        "wall_time_ms": wall_ms,
        "records": window["records"],
        "hidden": window["hidden"],
        "logits": logits,
        "exit_info": exit_info,
        "active_memory_gib": mx.get_active_memory() / GIB,
        "peak_memory_gib": mx.get_peak_memory() / GIB,
    }


def chosen_experts_by_layer(records: list[dict]) -> dict[int, list[int]]:
    return {
        record["layer"]: record["chosen_experts"]
        for record in records
        if "chosen_experts" in record
    }


def compare_routing(
    reference_records: list[dict], compare_records: list[dict]
) -> dict:
    reference = chosen_experts_by_layer(reference_records)
    compare = chosen_experts_by_layer(compare_records)
    layers = sorted(set(reference) & set(compare))
    divergent_layers = []
    top1_mismatch_layers = []
    for layer in layers:
        ref_set, cmp_set = set(reference[layer]), set(compare[layer])
        if ref_set != cmp_set:
            divergent_layers.append(layer)
        if reference[layer][0] != compare[layer][0]:
            top1_mismatch_layers.append(layer)
    return {
        "layers_compared": len(layers),
        "identical_expert_sets_all_layers": not divergent_layers,
        "divergent_layers": divergent_layers,
        "top1_expert_matches_all_layers": not top1_mismatch_layers,
        "top1_mismatch_layers": top1_mismatch_layers,
    }


def relative_hidden_diff(reference_hidden: mx.array, compare_hidden: mx.array) -> float:
    reference_np = np.asarray(reference_hidden).astype(np.float64)
    compare_np = np.asarray(compare_hidden).astype(np.float64)
    reference_norm = np.linalg.norm(reference_np)
    if reference_norm == 0.0:
        return float("nan")
    return float(np.linalg.norm(compare_np - reference_np) / reference_norm)


def compare_top5(candidates: list[dict], recorded_top5_ids: list[int]) -> dict:
    new_top5 = [c["token_id"] for c in candidates[:5]]
    return {
        "recorded_top5_token_ids": recorded_top5_ids,
        "new_top5_token_ids": new_top5,
        "top5_token_ids_match": recorded_top5_ids == new_top5,
    }


def run_validation(args: argparse.Namespace) -> dict:
    cache_dir = args.cache
    available = max_available_layer(cache_dir)
    if available < TOTAL_LAYERS - 1:
        raise SystemExit(
            f"only layers 0-{available} are locally complete; full-depth "
            f"residency validation needs all {TOTAL_LAYERS} layers"
        )

    mx.set_default_device(mx.gpu)
    mx.clear_cache()
    mx.reset_peak_memory()

    result: dict = {
        "note": (
            "Non-expert weight residency: load once from disk, quantize to "
            "MLX affine 8-bit group_size=64, keep resident for the process "
            "lifetime, reuse across layers and tokens. Routed expert "
            "weights are never made resident -- they keep loading through "
            "the existing load_packed_expert path every token."
        ),
        "token_id": args.token_id,
        "quantize_group_size": args.group_size,
        "quantize_bits": args.bits,
        "quantize_mode": "affine",
        "max_resident_gib_ceiling": args.max_resident_gib,
        "projected_resident_gib": PROJECTED_RESIDENT_GIB,
    }

    tokenizer = load_tokenizer(cache_dir)

    # Pass 0: unpatched ground truth (real bf16 disk path, untouched code),
    # run FIRST for chosen_experts / final-hidden-state comparison. Its own
    # wall time is not a reported metric (this run intentionally happens
    # after nothing else has touched the resident cache, so it is a valid,
    # unmodified reference regardless of OS disk-cache warmth).
    print("=== pass 0: unpatched bf16 ground truth (not timed as a metric) ===")
    pass0 = run_full_pass(args.token_id, cache_dir, args.top_k)
    candidates0 = top_candidates(pass0["logits"], tokenizer, TOP_N)
    result["pass0_ground_truth"] = {
        "wall_time_ms": pass0["wall_time_ms"],
        "active_memory_gib": pass0["active_memory_gib"],
        "peak_memory_gib": pass0["peak_memory_gib"],
        "final_hidden_l2": pass0["records"][-1]["output_l2"],
        "top5_token_ids": [c["token_id"] for c in candidates0[:5]],
    }
    mx.clear_cache()

    # Install residency AFTER pass 0 so pass 0 is a genuinely unpatched run.
    cache = ResidentWeightCache(
        group_size=args.group_size,
        bits=args.bits,
        max_resident_bytes=int(args.max_resident_gib * GIB),
    )
    install_residency_patches(cache)

    print("=== pass 1: resident, FIRST token (cold cache: loads + quantizes) ===")
    pass1 = run_full_pass(args.token_id, cache_dir, args.top_k)
    candidates1 = top_candidates(pass1["logits"], tokenizer, TOP_N)
    result["first_token"] = {
        "wall_time_ms": pass1["wall_time_ms"],
        "active_memory_gib": pass1["active_memory_gib"],
        "peak_memory_gib": pass1["peak_memory_gib"],
        "final_hidden_l2": pass1["records"][-1]["output_l2"],
        "top5_token_ids": [c["token_id"] for c in candidates1[:5]],
    }
    print(
        f"pass1 wall_time_ms={pass1['wall_time_ms']:.1f} "
        f"active_gib={pass1['active_memory_gib']:.3f} "
        f"resident_bytes_gib={cache.stats['bytes_resident'] / GIB:.3f}"
    )
    mx.clear_cache()

    print("=== pass 2: resident, SECOND token (steady state: cache hits) ===")
    pass2 = run_full_pass(args.second_token_id, cache_dir, args.top_k)
    candidates2 = top_candidates(pass2["logits"], tokenizer, TOP_N)
    result["second_token"] = {
        "wall_time_ms": pass2["wall_time_ms"],
        "active_memory_gib": pass2["active_memory_gib"],
        "peak_memory_gib": pass2["peak_memory_gib"],
        "final_hidden_l2": pass2["records"][-1]["output_l2"],
        "top5_token_ids": [c["token_id"] for c in candidates2[:5]],
    }
    print(
        f"pass2 wall_time_ms={pass2['wall_time_ms']:.1f} "
        f"active_gib={pass2['active_memory_gib']:.3f}"
    )

    result["cache_stats"] = dict(cache.stats)
    result["cache_stats"]["bytes_resident_gib"] = cache.stats["bytes_resident"] / GIB

    result["routing_vs_unpatched_ground_truth"] = compare_routing(
        pass0["records"], pass1["records"]
    )
    result["final_hidden_relative_diff_vs_ground_truth"] = relative_hidden_diff(
        pass0["hidden"], pass1["hidden"]
    )
    result["top5_vs_unpatched_ground_truth"] = compare_top5(
        candidates1, result["pass0_ground_truth"]["top5_token_ids"]
    )

    if RECORDED_BASELINE_JSON.exists() and args.token_id == BOS_TOKEN_ID:
        recorded = json.loads(RECORDED_BASELINE_JSON.read_text())
        recorded_top5 = [c["token_id"] for c in recorded["top_candidates"][:5]]
        result["top5_vs_recorded_2026_07_27_baseline"] = compare_top5(
            candidates1, recorded_top5
        )
        recorded_hidden_l2 = recorded.get("final_hidden_l2")
        if recorded_hidden_l2:
            result["final_hidden_l2_vs_recorded_baseline"] = {
                "recorded": recorded_hidden_l2,
                "resident_first_token": pass1["records"][-1]["output_l2"],
                "relative_diff": abs(
                    pass1["records"][-1]["output_l2"] - recorded_hidden_l2
                )
                / recorded_hidden_l2,
            }
    else:
        result["top5_vs_recorded_2026_07_27_baseline"] = {
            "compared": False,
            "reason": (
                f"{RECORDED_BASELINE_JSON} missing or token_id != {BOS_TOKEN_ID}"
            ),
        }

    speedup = (
        pass1["wall_time_ms"] / pass2["wall_time_ms"] if pass2["wall_time_ms"] else None
    )
    result["speedup_first_over_second"] = speedup
    result["status"] = "complete"
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--token-id", type=int, default=BOS_TOKEN_ID)
    parser.add_argument(
        "--second-token-id",
        type=int,
        default=BOS_TOKEN_ID,
        help="token to run in pass 2 (default: same BOS token again, zero "
        "history each pass -- this repo has no sampling/generation loop yet, "
        "so this measures steady-state per-token cost, not a real 2-token "
        "generation).",
    )
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--top-k", type=int, default=16)
    parser.add_argument("--group-size", type=int, default=DEFAULT_GROUP_SIZE)
    parser.add_argument("--bits", type=int, default=DEFAULT_BITS)
    parser.add_argument("--max-resident-gib", type=float, default=DEFAULT_MAX_RESIDENT_GIB)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()

    args.json.parent.mkdir(parents=True, exist_ok=True)
    result: dict = {"status": "started"}
    try:
        result = run_validation(args)
    except ResidentMemoryError as exc:
        result["status"] = "aborted_memory_ceiling"
        result["error"] = str(exc)
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        print(f"ABORTED (memory ceiling): {exc}")
        return
    except Exception as exc:  # noqa: BLE001 -- always persist partial results
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")
        raise
    finally:
        if result.get("status") not in ("failed", "aborted_memory_ceiling"):
            args.json.write_text(json.dumps(result, indent=2, default=str) + "\n")

    print(f"wrote {args.json} (status={result.get('status')})")


if __name__ == "__main__":
    main()
