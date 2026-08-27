#!/usr/bin/env python3
"""Command handlers for the warm inference server: WarmContext + handle().

This module owns none of the transport (that is warm_server.py/warm_client.py,
written against warm_protocol.py's fixed envelope) and none of the model
numerics. It only orchestrates already-validated pieces:

  * resident_weights.ResidentWeightCache / install_residency_patches --
    non-expert weights quantized to affine 8-bit group_size=64 and kept
    GPU-resident for the process lifetime. The router gate weight is
    deliberately left at full precision by that module (quantizing it was
    measured there to change routing) -- this file does not touch that
    decision.
  * benchmark_token_window.load_embedding/run_layer0 and
    benchmark_multilayer.run_layer -- the real embedding-through-MoE-layer
    forward path.
  * generate_token.apply_exit_path/top_candidates -- the final Attention-
    Residual fold-in, RMSNorm, LM-head projection, and top-k decode.
  * expert_prefetch.ExpertPrefetcher -- optional cross-layer expert prefetch.

`WarmContext._run_token_step` is the same per-step body as trace_routes.py's
run_autoregressive_trace: each layer's own attention_state (KDAState/MLAState/
MLALatentState) is threaded from `self.attention_state_by_layer` and written
back, so a sequence of "generate"/"sequence" requests behaves like genuine
incremental decoding, not independent zero-history tokens. "reset" clears
that per-layer attention state (and any live prefetcher) without touching
`resident_cache`, which is what lets independent experiments in the same
server process skip the ~100-146s weight load.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import mlx.core as mx
import numpy as np

import warm_protocol
from benchmark_multilayer import run_layer
from benchmark_token_window import BOS_TOKEN_ID, load_embedding, run_layer0
from expert_cache import ExpertCache, create_expert_cache
from expert_prefetch import ExpertPrefetcher, RouteReusePagePrefetcher
from external_expert_ingestion import (
    available as external_expert_reader_available,
    stats as external_expert_reader_stats,
)
from experiments.capture import (
    ExpertWeightReference,
    capture_routed_expert_case,
)
from generate_token import TOTAL_LAYERS, apply_exit_path, top_candidates
from k3_tokenizer import load_tokenizer
from resident_weights import (
    ResidentWeightCache,
    install_residency_patches,
)

GIB = 2**30
DEFAULT_MAX_RESIDENT_GIB = 62.0
DEFAULT_LAST_LAYER = TOTAL_LAYERS - 1
DEFAULT_TOKEN_ID = BOS_TOKEN_ID
TOP_CANDIDATES_N = 5
PARALLEL_EXPERT_READ_WORKERS = 16
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _checkpoint_fingerprint(cache_dir: Path) -> str:
    digest = hashlib.sha256()
    shards = sorted(cache_dir.glob("model-*-of-000096.safetensors"))
    if len(shards) != 96:
        raise RuntimeError(f"checkpoint fingerprint expected 96 shards, found {len(shards)}")
    for shard in shards:
        stat = shard.stat()
        digest.update(f"{shard.name}:{stat.st_size}\n".encode())
    return digest.hexdigest()


def _source_fingerprint() -> str:
    state = json.loads(
        (PROJECT_ROOT / "benchmark_results" / "CURRENT_STATE.json").read_text()
    )
    return str(state["production_source_fingerprint"]["sha256"])


def _safe_decode(tokenizer, token_id: int) -> str:
    try:
        return tokenizer.decode([token_id])
    except Exception as exc:  # noqa: BLE001 -- readability field only
        return f"<decode_error: {exc}>"


class WarmContext:
    """Holds the loaded model state for the process lifetime.

    Construction loads and quantizes every non-expert weight the resident
    cache will ever need (one full-depth warmup token), so by the time
    __init__ returns, weights are resident and `handle()` calls cost only
    the routed-expert reads and compute for whatever request comes in.
    """

    def __init__(
        self,
        cache_dir: Path,
        max_resident_gib: float = DEFAULT_MAX_RESIDENT_GIB,
        verbose_residency: bool = False,
        warmup: bool = True,
        warmup_fuse_kda_qkv: bool = False,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.warmup_fuse_kda_qkv = bool(warmup_fuse_kda_qkv)
        mx.set_default_device(mx.gpu)
        mx.clear_cache()
        mx.reset_peak_memory()

        self._last_resident_progress_gib = -1
        self.resident_cache = ResidentWeightCache(
            max_resident_bytes=int(max_resident_gib * GIB),
            log=print if verbose_residency else self._log_resident_progress,
        )
        install_residency_patches(self.resident_cache)
        self.tokenizer = load_tokenizer(self.cache_dir)
        self.checkpoint_fingerprint = _checkpoint_fingerprint(self.cache_dir)
        self.source_fingerprint = _source_fingerprint()

        self.attention_state_by_layer: dict[int, object] = {}
        self.prefetcher: ExpertPrefetcher | None = None
        self.prefetcher_topk: int | None = None
        self.route_reuse_prefetcher: RouteReusePagePrefetcher | None = None
        self.previous_routes_by_layer: dict[int, tuple[int, ...]] = {}
        # Unlike self.prefetcher (recreated fresh on every request that asks
        # for it -- see _get_prefetcher), self.expert_cache persists across
        # requests once created, exactly like self.resident_cache: its whole
        # value is accumulating hits across a "sequence" call's tokens, or
        # even across separate "generate" calls in the same server process.
        # reset() (below) deliberately does NOT touch it, same as it
        # deliberately does not touch resident_cache.
        self.expert_cache: ExpertCache | None = None
        self._expert_cache_config: tuple | None = None
        # Allocated lazily: the persistent grouped buffers are ~268 MiB and
        # must not alter the default path's memory footprint.
        self.grouped_expert_batch = None
        self.grouped_expert_batches = None
        self._grouped_expert_batch_workers: bool | None = None
        self._grouped_expert_batches_workers: bool | None = None

        self._started_at = time.perf_counter()
        self.run_index = 0
        self.config_runs: dict[str, int] = {}

        load_started = time.perf_counter()
        if warmup:
            self._warmup()
        self.load_time_s = time.perf_counter() - load_started
        self.resident_gib = self.resident_cache.stats["bytes_resident"] / GIB

    def _log_resident_progress(self, _message: str) -> None:
        """Collapse hundreds of per-tensor lines into useful GiB progress."""
        current = int(self.resident_cache.stats["bytes_resident"] / GIB)
        if current > self._last_resident_progress_gib:
            self._last_resident_progress_gib = current
            print(f"warm_server: resident load {current} GiB")

    def _warmup(self) -> None:
        """Populate the resident cache with one full-depth token, then reset
        per-run state so the first real client request still sees a genuine
        zero-history start -- this is what lets a "generate" request for the
        same warmup token reproduce a true first-token reference."""
        self._run_token_step(
            DEFAULT_TOKEN_ID,
            DEFAULT_LAST_LAYER,
            top_k=16,
            mla_latent=False,
            prefetch=False,
            prefetch_topk=16,
            expert_cache_enabled=False,
            expert_cache_gib=None,
            expert_cache_experts_per_layer=None,
            expert_cache_policy="lru",
            fuse_kda_qkv=self.warmup_fuse_kda_qkv,
        )
        self.reset()

    def uptime_s(self) -> float:
        return time.perf_counter() - self._started_at

    def _get_prefetcher(self, topk: int) -> ExpertPrefetcher:
        if self.prefetcher is None or self.prefetcher_topk != topk:
            if self.prefetcher is not None:
                self.prefetcher.shutdown()
            self.prefetcher = ExpertPrefetcher(self.cache_dir, topk=topk)
            self.prefetcher_topk = topk
        return self.prefetcher

    def _get_expert_cache(
        self,
        capacity_gib: float | None,
        capacity_experts_per_layer: float | None,
        policy: str,
        total_layers: int,
    ) -> ExpertCache:
        config = (capacity_gib, capacity_experts_per_layer, policy, total_layers)
        if self.expert_cache is None or self._expert_cache_config != config:
            # Config changed (or first use): start a fresh cache. This loses
            # any previously accumulated entries/hit-rate history, same
            # tradeoff _get_prefetcher already makes when --prefetch-topk
            # changes between requests.
            self.expert_cache = create_expert_cache(
                True,
                capacity_gib=capacity_gib,
                capacity_experts_per_layer=capacity_experts_per_layer,
                policy=policy,
                total_layers=total_layers,
            )
            self._expert_cache_config = config
        return self.expert_cache

    def _get_grouped_expert_batch(self, *, persistent_workers: bool = False):
        if (
            self.grouped_expert_batch is not None
            and self._grouped_expert_batch_workers != persistent_workers
        ):
            # A mode switch is an experiment boundary.  Drop the old native
            # buffer instead of silently measuring the wrong worker topology.
            self.grouped_expert_batch = None
            self._grouped_expert_batch_workers = None
        if self.grouped_expert_batch is None:
            try:
                from external_expert_reader import GroupedExpertBatch
            except ImportError as exc:
                raise RuntimeError(
                    "direct grouped expert ingestion native API is unavailable"
                ) from exc
            if GroupedExpertBatch is None:
                raise RuntimeError(
                    "direct grouped expert ingestion native API is unavailable"
                )
            self.grouped_expert_batch = GroupedExpertBatch(
                persistent_workers=persistent_workers
            )
            self._grouped_expert_batch_workers = persistent_workers
        return self.grouped_expert_batch

    def _get_grouped_expert_batches(
        self, count: int = 2, *, persistent_workers: bool = False
    ):
        """Return alternating grouped buffers for the lossless overlap probe.

        ``persistent_workers`` is threaded into every buffer.  This is
        deliberately default-off and keeps the old double-buffer path
        byte-for-byte unchanged while allowing the composition experiment to
        test persistent fill workers and alternating buffers together.
        """
        if count < 1:
            raise ValueError("grouped buffer count must be positive")
        if count == 1:
            return [self._get_grouped_expert_batch(persistent_workers=persistent_workers)]
        if (
            self.grouped_expert_batches is not None
            and self._grouped_expert_batches_workers != persistent_workers
        ):
            self.grouped_expert_batches = None
            self.grouped_expert_batch = None
            self._grouped_expert_batches_workers = None
        if self.grouped_expert_batches is None:
            try:
                from external_expert_reader import GroupedExpertBatch
            except ImportError as exc:
                raise RuntimeError(
                    "direct grouped expert ingestion native API is unavailable"
                ) from exc
            if GroupedExpertBatch is None:
                raise RuntimeError(
                    "direct grouped expert ingestion native API is unavailable"
                )
            self.grouped_expert_batches = [
                GroupedExpertBatch(persistent_workers=persistent_workers)
                for _ in range(count)
            ]
            self.grouped_expert_batch = self.grouped_expert_batches[0]
            self._grouped_expert_batches_workers = persistent_workers
        return self.grouped_expert_batches

    def reset(self) -> dict:
        """Clear per-run state (attention state, live expert prefetcher)
        WITHOUT dropping resident weights OR the expert cache -- both are
        meant to accumulate value across independent requests in this same
        process, exactly like resident_cache."""
        cleared_layers = len(self.attention_state_by_layer)
        had_prefetcher = self.prefetcher is not None
        self.attention_state_by_layer = {}
        if self.prefetcher is not None:
            self.prefetcher.shutdown()
            self.prefetcher = None
            self.prefetcher_topk = None
        if self.route_reuse_prefetcher is not None:
            self.route_reuse_prefetcher.shutdown()
            self.route_reuse_prefetcher = None
        self.previous_routes_by_layer = {}
        mx.clear_cache()
        return {
            "cleared_attention_state_layers": cleared_layers,
            "cleared_prefetcher": had_prefetcher,
            "cleared_route_reuse_prefetcher": True,
            "resident_weights_untouched": True,
            "expert_cache_untouched": True,
        }

    def _run_token_step(
        self,
        token_id: int,
        last_layer: int,
        top_k: int,
        mla_latent: bool,
        prefetch: bool,
        prefetch_topk: int,
        route_reuse_prefetch: bool = False,
        expert_cache_enabled: bool = False,
        expert_cache_gib: float | None = None,
        expert_cache_experts_per_layer: float | None = None,
        expert_cache_policy: str = "lru",
        include_routes: bool = True,
        external_expert_ingestion: bool = False,
        direct_grouped_expert_ingestion: bool = False,
        indexed_expert_ingestion: bool = False,
        persistent_grouped_workers: bool = False,
        double_buffered_grouped: bool = False,
        include_output_digest: bool = False,
        profile_router: bool = False,
        profile_upstream: bool = False,
        profile_attention: bool = False,
        batch_expert_compute: bool = False,
        allocator_cache_policy: str = "always",
        fuse_kda_qkv: bool = False,
        profile_routed_experts: bool = False,
        routed_expert_capture_dir: Path | None = None,
        routed_expert_capture_layers: tuple[int, ...] = (),
        capture_sequence_index: int | None = None,
        golden_trace_step: int | None = None,
    ) -> dict:
        """One full token step, embedding through LM head, threading each
        layer's own attention_state from self.attention_state_by_layer and
        writing the updated state back. Bit-for-bit the same computation as
        trace_routes.run_autoregressive_trace's per-step body / generate_
        token.py's run_window+apply_exit_path path -- this only adds
        request/response bookkeeping around them.

        expert_cache_enabled defaults False (bit-identical to before this
        feature existed). When True, self.expert_cache (see
        _get_expert_cache) is threaded into every run_layer call so hits
        accumulate across this whole request AND across later requests in
        this same server process -- unlike the prefetcher, it is NOT reset
        per step or per request.
        """
        if direct_grouped_expert_ingestion:
            incompatible = []
            if not external_expert_ingestion:
                incompatible.append("external_expert_ingestion must be enabled")
            if top_k != 16:
                incompatible.append("top_k must be 16")
            if expert_cache_enabled:
                incompatible.append("expert_cache must be disabled")
            if prefetch:
                incompatible.append("prefetch must be disabled")
            if routed_expert_capture_dir is not None:
                incompatible.append("routed-expert capture must be disabled")
            if profile_routed_experts:
                incompatible.append("profile_routed_experts must be disabled")
            if batch_expert_compute:
                incompatible.append("batch_expert_compute must be disabled")
            if incompatible:
                raise ValueError(
                    "direct_grouped_expert_ingestion: " + "; ".join(incompatible)
                )
        if indexed_expert_ingestion:
            if direct_grouped_expert_ingestion or expert_cache_enabled or prefetch:
                raise ValueError(
                    "indexed_expert_ingestion is incompatible with grouped, cache, or prefetch paths"
                )
        grouped_expert_batch = (
            self._get_grouped_expert_batches(
                2, persistent_workers=persistent_grouped_workers
            )
            if double_buffered_grouped
            else self._get_grouped_expert_batch(
                persistent_workers=persistent_grouped_workers
            )
            if direct_grouped_expert_ingestion
            else None
        )
        prefetcher = self._get_prefetcher(prefetch_topk) if prefetch else None
        if route_reuse_prefetch and self.route_reuse_prefetcher is None:
            self.route_reuse_prefetcher = RouteReusePagePrefetcher(self.cache_dir)
        route_reuse = self.route_reuse_prefetcher if route_reuse_prefetch else None
        expert_cache = (
            self._get_expert_cache(
                expert_cache_gib,
                expert_cache_experts_per_layer,
                expert_cache_policy,
                last_layer + 1,
            )
            if expert_cache_enabled
            else None
        )
        captured_cases: list[dict] = []
        capture_layers = set(routed_expert_capture_layers)

        def observe_routed_expert(event: dict) -> None:
            layer = int(event["layer"])
            if routed_expert_capture_dir is None or layer not in capture_layers:
                return
            expert_ids = [int(value) for value in event["expert_ids"]]
            tensor_names = lambda expert: {
                f"{projection}_{kind}": (
                    f"{event['expert_prefix']}.{expert}.{projection}.weight_{kind}"
                )
                for projection in ("w1", "w2", "w3")
                for kind in ("packed", "scale")
            }
            references = [
                ExpertWeightReference(
                    expert_id=expert,
                    shard_path=Path(event["shard_path"]).name,
                    tensor_names=tensor_names(expert),
                )
                for expert in expert_ids
            ]
            sequence_index = (
                0 if capture_sequence_index is None else capture_sequence_index
            )
            manifest = routed_expert_capture_dir / (
                f"token_{sequence_index:02d}_id_{token_id}_layer_{layer:02d}.json"
            )
            capture_hash = capture_routed_expert_case(
                manifest,
                layer=layer,
                    token_index=sequence_index,
                sequence_index=sequence_index,
                hidden_state=event["hidden_state"],
                expert_ids=expert_ids,
                routing_scores=event["routing_scores"],
                expert_references=references,
                reference_output=event["reference_output"],
                checkpoint_fingerprint=self.checkpoint_fingerprint,
                source_fingerprint=self.source_fingerprint,
            )
            captured_cases.append(
                {
                    "layer": layer,
                    "manifest": str(manifest),
                    "capture_hash": capture_hash,
                }
            )

        step_started = time.perf_counter()
        hidden = load_embedding(self.cache_dir, token_id)

        if route_reuse is not None:
            route_reuse.issue(0, self.previous_routes_by_layer.get(0, ()))
        hidden, block_residual, next_state0, layer0_record = run_layer0(
            hidden,
            self.cache_dir,
            state=self.attention_state_by_layer.get(0),
            prefetcher=prefetcher,
        )
        self.attention_state_by_layer[0] = next_state0

        layer_records = [layer0_record]
        for layer in range(1, last_layer + 1):
            if route_reuse is not None:
                route_reuse.issue(layer, self.previous_routes_by_layer.get(layer, ()))
            grouped_batch_for_layer = (
                grouped_expert_batch[(layer - 1) % 2]
                if double_buffered_grouped
                else grouped_expert_batch
            )
            hidden, block_residual, next_state, record = run_layer(
                layer,
                hidden,
                block_residual,
                self.cache_dir,
                attention_state=self.attention_state_by_layer.get(layer),
                top_k=top_k,
                use_mla_latent=mla_latent,
                prefetcher=prefetcher,
                total_layers=last_layer + 1,
                expert_cache=expert_cache,
                parallel_expert_read_workers=PARALLEL_EXPERT_READ_WORKERS,
                cache_layer_bundle=True,
                coalesce_parallel_expert_reads=True,
                cache_expert_read_plans=True,
                overlap_static_moe=True,
                fuse_kda_qkv=fuse_kda_qkv,
                external_expert_ingestion=external_expert_ingestion,
                direct_grouped_expert_ingestion=direct_grouped_expert_ingestion,
                indexed_expert_ingestion=indexed_expert_ingestion,
                grouped_expert_batch=grouped_batch_for_layer,
                double_buffered_grouped=double_buffered_grouped,
                batch_expert_compute=batch_expert_compute,
                profile_router=profile_router,
                profile_upstream=profile_upstream,
                profile_attention=profile_attention,
                profile_routed_experts=profile_routed_experts,
                routed_expert_observer=(
                    observe_routed_expert
                    if routed_expert_capture_dir is not None
                    else None
                ),
            )
            self.attention_state_by_layer[layer] = next_state
            layer_records.append(record)

        # These are the exact routes selected by this token.  They become
        # hints only for the next token; the next router remains authoritative.
        if route_reuse is not None:
            self.previous_routes_by_layer = {
                int(record["layer"]): tuple(int(value) for value in record["chosen_experts"])
                for record in layer_records
                if "chosen_experts" in record
            }

        logits, exit_info = apply_exit_path(hidden, block_residual, self.cache_dir)
        candidates = top_candidates(logits, self.tokenizer, TOP_CANDIDATES_N)
        golden_observables = None
        if golden_trace_step is not None:
            from golden.runtime_capture import (
                array_record,
                execution_sites,
                recurrent_state_root,
                routes_root,
            )

            golden_observables = {
                "logits": array_record(
                    "logits", (golden_trace_step,), logits
                ),
                "final_hidden": array_record(
                    "final_hidden", (golden_trace_step,), hidden
                ),
                "routes_sha256": routes_root(
                    layer_records, step=golden_trace_step
                ),
                "kda_state_root_sha256": recurrent_state_root(
                    self.attention_state_by_layer,
                    state_kind="kda",
                    step=golden_trace_step,
                ),
                "mla_state_root_sha256": recurrent_state_root(
                    self.attention_state_by_layer,
                    state_kind="mla",
                    step=golden_trace_step,
                ),
                "execution_sites": execution_sites(
                    layer_records,
                    direct_grouped=direct_grouped_expert_ingestion,
                ),
            }
        final_hidden_sha256 = (
            hashlib.sha256(np.asarray(hidden).tobytes()).hexdigest()
            if include_output_digest
            else None
        )
        logits_sha256 = (
            hashlib.sha256(np.asarray(logits).tobytes()).hexdigest()
            if include_output_digest
            else None
        )
        if allocator_cache_policy == "always":
            mx.clear_cache()

        wall_ms = (time.perf_counter() - step_started) * 1000
        expert_read_ms_total = float(
            sum(r.get("expert_load_ms", 0.0) for r in layer_records)
        )
        stage_ms_totals = {
            key: float(sum(r.get(key, 0.0) for r in layer_records))
            for key in (
                "nonexpert_load_ms",
                "attention_ms",
                "router_ms",
                "expert_load_ms",
                "moe_compute_ms",
            )
        }
        router_profile_totals = None
        if profile_router:
            profiled_records = [
                record
                for record in layer_records
                if record.get("router_profile") is not None
            ]
            keys = profiled_records[0]["router_profile"] if profiled_records else ()
            router_profile_totals = {
                key: float(
                    sum(
                        record["router_profile"][key]
                        for record in profiled_records
                    )
                )
                for key in keys
            }
        upstream_profile_totals = None
        if profile_upstream:
            profiled_records = [
                record
                for record in layer_records
                if record.get("upstream_profile") is not None
            ]
            keys = (
                profiled_records[0]["upstream_profile"]
                if profiled_records
                else ()
            )
            upstream_profile_totals = {
                key: float(
                    sum(
                        record["upstream_profile"][key]
                        for record in profiled_records
                    )
                )
                for key in keys
            }
        attention_profile_totals = None
        if profile_attention:
            attention_profile_totals = {}
            for attention_kind in ("kda", "mla"):
                profiled_records = [
                    record
                    for record in layer_records
                    if record.get("attention") == attention_kind
                    and record.get("attention_profile") is not None
                ]
                if not profiled_records:
                    continue
                keys = profiled_records[0]["attention_profile"]
                attention_profile_totals[attention_kind] = {
                    key: float(
                        sum(
                            record["attention_profile"][key]
                            for record in profiled_records
                        )
                    )
                    for key in keys
                }
                attention_profile_totals[attention_kind]["layer_count"] = len(
                    profiled_records
                )
        routed_expert_profiles = (
            {
                str(record["layer"]): record["routed_expert_profile"]
                for record in layer_records
                if record.get("routed_expert_profile") is not None
            }
            if profile_routed_experts or routed_expert_capture_dir is not None
            else None
        )
        chosen_experts_by_layer = (
            {
                str(r["layer"]): r["chosen_experts"]
                for r in layer_records
                if "chosen_experts" in r
            }
            if include_routes
            else None
        )
        top5 = [
            {
                "rank": rank,
                "token_id": candidate["token_id"],
                "probability": candidate["probability"],
                "text": candidate["text"],
            }
            for rank, candidate in enumerate(candidates)
        ]

        return {
            "token_id_in": token_id,
            "token_text_in": _safe_decode(self.tokenizer, token_id),
            "predicted_next_token_id": candidates[0]["token_id"],
            "wall_time_ms": wall_ms,
            # Matches generate_token.py's own top-level "final_hidden_l2"
            # convention: the last executed transformer layer's raw output
            # L2, BEFORE the exit path's final Attention-Residual fold-in and
            # RMSNorm. apply_exit_path's OWN "final_hidden_l2" (the L2 AFTER
            # that final norm, used only inside its own exit_info dict) is a
            # different number and is exposed separately below so both are
            # available without ambiguity.
            "final_hidden_l2": layer_records[-1]["output_l2"],
            "final_hidden_l2_post_final_norm": exit_info["final_hidden_l2"],
            "top5": top5,
            "chosen_experts_by_layer": chosen_experts_by_layer,
            "expert_read_ms_total": expert_read_ms_total,
            "stage_ms_totals": stage_ms_totals,
            "router_profile_totals": router_profile_totals,
            "upstream_profile_totals": upstream_profile_totals,
            "attention_profile_totals": attention_profile_totals,
            "routed_expert_profiles": routed_expert_profiles,
            "captured_routed_expert_cases": captured_cases,
            "external_expert_ingestion": external_expert_ingestion,
            "direct_grouped_expert_ingestion": direct_grouped_expert_ingestion,
            "indexed_expert_ingestion": indexed_expert_ingestion,
            "persistent_grouped_workers": persistent_grouped_workers,
            "double_buffered_grouped": double_buffered_grouped,
            "grouped_expert_batch_stats": (
                {
                    "buffers": [dict(batch.stats()) for batch in grouped_expert_batch]
                }
                if isinstance(grouped_expert_batch, list)
                else (
                    dict(grouped_expert_batch.stats())
                    if grouped_expert_batch is not None
                    else None
                )
            ),
            "batch_expert_compute": batch_expert_compute,
            "allocator_cache_policy": allocator_cache_policy,
            "allocator_cache_memory_gib": mx.get_cache_memory() / GIB,
            "external_expert_reader_stats": (
                external_expert_reader_stats()
                if external_expert_ingestion
                else None
            ),
            "logits_sha256": logits_sha256,
            "final_hidden_sha256": final_hidden_sha256,
            "golden_observables": golden_observables,
            "active_memory_gib": mx.get_active_memory() / GIB,
            "peak_memory_gib": mx.get_peak_memory() / GIB,
            "prefetch": prefetcher.summary() if prefetcher is not None else None,
            "route_reuse_prefetch": (
                route_reuse.summary() if route_reuse is not None else None
            ),
            "expert_cache": expert_cache.summary() if expert_cache is not None else None,
        }


# ---------------------------------------------------------------------------
# Command handlers -- each takes (ctx, request) and returns a plain result
# dict; handle() wraps it in warm_protocol.envelope().
# ---------------------------------------------------------------------------


def _cmd_ping(ctx: WarmContext, _request: dict) -> dict:
    result = {
        "ready": True,
        "resident_gib": ctx.resident_gib,
        "load_time_s": ctx.load_time_s,
        "uptime_s": ctx.uptime_s(),
        "run_index": ctx.run_index,
        "server_pid": os.getpid(),
        "source_root": str(Path(__file__).resolve().parents[1]),
        "source_fingerprint": ctx.source_fingerprint,
        "checkpoint_fingerprint": ctx.checkpoint_fingerprint,
    }
    if hasattr(ctx, "golden_handshake"):
        result["golden_handshake"] = dict(ctx.golden_handshake)
    return result


def _expert_cache_kwargs(request: dict) -> dict:
    return {
        "expert_cache_enabled": bool(request.get("expert_cache", False)),
        "expert_cache_gib": (
            float(request["expert_cache_gib"])
            if request.get("expert_cache_gib") is not None
            else None
        ),
        "expert_cache_experts_per_layer": (
            float(request["expert_cache_experts_per_layer"])
            if request.get("expert_cache_experts_per_layer") is not None
            else None
        ),
        "expert_cache_policy": request.get("expert_cache_policy", "lru"),
    }


def _external_ingestion_enabled(request: dict) -> bool:
    """Default on only when the validated native package is available.

    An explicit false remains the lossless legacy A/B/fallback control.
    """
    if "external_expert_ingestion" in request:
        return bool(request["external_expert_ingestion"])
    return external_expert_reader_available()


def _allocator_cache_policy(request: dict) -> str:
    policy = str(request.get("allocator_cache_policy", "always"))
    if policy not in ("always", "never"):
        raise ValueError(
            "allocator_cache_policy must be 'always' or 'never'"
        )
    return policy


def _routed_expert_diagnostic_kwargs(request: dict) -> dict:
    raw_dir = request.get("routed_expert_capture_dir")
    raw_layers = request.get("routed_expert_capture_layers", [])
    if raw_layers is None:
        raw_layers = []
    if not isinstance(raw_layers, list):
        raise ValueError("routed_expert_capture_layers must be a JSON list")
    return {
        "profile_routed_experts": bool(
            request.get("profile_routed_experts", False)
        ),
        "routed_expert_capture_dir": (
            Path(raw_dir).resolve() if raw_dir is not None else None
        ),
        "routed_expert_capture_layers": tuple(int(layer) for layer in raw_layers),
    }


def _cmd_generate(ctx: WarmContext, request: dict) -> dict:
    token_id = int(request.get("token_id", DEFAULT_TOKEN_ID))
    last_layer = int(request.get("last_layer", DEFAULT_LAST_LAYER))
    top_k = int(request.get("top_k", 16))
    mla_latent = bool(request.get("mla_latent", False))
    prefetch = bool(request.get("prefetch", False))
    prefetch_topk = int(request.get("prefetch_topk", 16))
    route_reuse_prefetch = bool(request.get("route_reuse_prefetch", False))
    return ctx._run_token_step(
        token_id,
        last_layer,
        top_k,
        mla_latent,
        prefetch,
        prefetch_topk,
        route_reuse_prefetch=route_reuse_prefetch,
        include_routes=bool(request.get("include_routes", True)),
        external_expert_ingestion=_external_ingestion_enabled(request),
        direct_grouped_expert_ingestion=bool(
            request.get("direct_grouped_expert_ingestion", False)
        ),
        indexed_expert_ingestion=bool(request.get("indexed_expert_ingestion", False)),
        persistent_grouped_workers=bool(
            request.get("persistent_grouped_workers", False)
        ),
        double_buffered_grouped=bool(request.get("double_buffered_grouped", False)),
        include_output_digest=bool(request.get("include_output_digest", False)),
        profile_router=bool(request.get("profile_router", False)),
        profile_upstream=bool(request.get("profile_upstream", False)),
        profile_attention=bool(request.get("profile_attention", False)),
        batch_expert_compute=bool(request.get("batch_expert_compute", False)),
        fuse_kda_qkv=bool(request.get("fuse_kda_qkv", False)),
        allocator_cache_policy=_allocator_cache_policy(request),
        **_routed_expert_diagnostic_kwargs(request),
        **_expert_cache_kwargs(request),
    )


def _cmd_sequence(ctx: WarmContext, request: dict) -> dict:
    start_token_id = int(request.get("start_token_id", DEFAULT_TOKEN_ID))
    num_tokens = int(request.get("num_tokens", 8))
    last_layer = int(request.get("last_layer", DEFAULT_LAST_LAYER))
    top_k = int(request.get("top_k", 16))
    mla_latent = bool(request.get("mla_latent", False))
    prefetch = bool(request.get("prefetch", False))
    prefetch_topk = int(request.get("prefetch_topk", 16))
    route_reuse_prefetch = bool(request.get("route_reuse_prefetch", False))
    expert_cache_kwargs = _expert_cache_kwargs(request)
    include_routes = bool(request.get("include_routes", True))
    external_expert_ingestion = _external_ingestion_enabled(request)
    direct_grouped_expert_ingestion = bool(
        request.get("direct_grouped_expert_ingestion", False)
    )
    indexed_expert_ingestion = bool(request.get("indexed_expert_ingestion", False))
    persistent_grouped_workers = bool(
        request.get("persistent_grouped_workers", False)
    )
    double_buffered_grouped = bool(request.get("double_buffered_grouped", False))
    include_output_digest = bool(request.get("include_output_digest", False))
    profile_router = bool(request.get("profile_router", False))
    profile_upstream = bool(request.get("profile_upstream", False))
    profile_attention = bool(request.get("profile_attention", False))
    batch_expert_compute = bool(request.get("batch_expert_compute", False))
    fuse_kda_qkv = bool(request.get("fuse_kda_qkv", False))
    allocator_cache_policy = _allocator_cache_policy(request)
    routed_expert_diagnostic_kwargs = _routed_expert_diagnostic_kwargs(request)

    token_id = start_token_id
    steps = []
    text_pieces = []
    for step in range(num_tokens):
        record = ctx._run_token_step(
            token_id,
            last_layer,
            top_k,
            mla_latent,
            prefetch,
            prefetch_topk,
            route_reuse_prefetch=route_reuse_prefetch,
            include_routes=include_routes,
            external_expert_ingestion=external_expert_ingestion,
            direct_grouped_expert_ingestion=direct_grouped_expert_ingestion,
            indexed_expert_ingestion=indexed_expert_ingestion,
            persistent_grouped_workers=persistent_grouped_workers,
            double_buffered_grouped=double_buffered_grouped,
            include_output_digest=include_output_digest,
            profile_router=profile_router,
            profile_upstream=profile_upstream,
            profile_attention=profile_attention,
            batch_expert_compute=batch_expert_compute,
            fuse_kda_qkv=fuse_kda_qkv,
            allocator_cache_policy=allocator_cache_policy,
            capture_sequence_index=step,
            **routed_expert_diagnostic_kwargs,
            **expert_cache_kwargs,
        )
        record["step"] = step
        steps.append(record)
        text_pieces.append(record["token_text_in"])
        token_id = record["predicted_next_token_id"]
    if steps:
        text_pieces.append(steps[-1]["top5"][0]["text"])

    return {
        "num_tokens": num_tokens,
        "steps": steps,
        "text": "".join(text_pieces),
        "wall_time_ms_total": float(sum(s["wall_time_ms"] for s in steps)),
        "expert_read_ms_total": float(sum(s["expert_read_ms_total"] for s in steps)),
    }


def _execute_golden_trace(ctx: WarmContext, request: dict) -> dict:
    """Transactional teacher-forced prefix followed by deterministic decode."""
    raw_prefix = request.get("input_token_ids")
    if (
        not isinstance(raw_prefix, list)
        or not raw_prefix
        or any(isinstance(value, bool) or not isinstance(value, int) or value < 0
               for value in raw_prefix)
    ):
        raise ValueError("input_token_ids must be a non-empty list of non-negative integers")
    generated_count = int(request.get("num_generated_tokens", 3))
    if generated_count <= 0:
        raise ValueError("num_generated_tokens must be positive")
    last_layer = int(request.get("last_layer", DEFAULT_LAST_LAYER))
    if last_layer != DEFAULT_LAST_LAYER:
        raise ValueError("golden_trace requires the complete model depth")

    reset_result = ctx.reset()
    reset_empty = not ctx.attention_state_by_layer
    common = {
        "last_layer": last_layer,
        "top_k": 16,
        "mla_latent": False,
        "prefetch": False,
        "prefetch_topk": 16,
        "include_routes": True,
        "external_expert_ingestion": _external_ingestion_enabled(request),
        "direct_grouped_expert_ingestion": bool(
            request.get("direct_grouped_expert_ingestion", False)
        ),
        "allocator_cache_policy": _allocator_cache_policy(request),
    }

    consumed = []
    for token_id in raw_prefix[:-1]:
        ctx._run_token_step(token_id, **common)
        consumed.append(token_id)

    token_id = raw_prefix[-1]
    consumed.append(token_id)
    steps = []
    execution_sites = None
    for step in range(generated_count):
        record = ctx._run_token_step(
            token_id, golden_trace_step=step, **common
        )
        observables = record["golden_observables"]
        current_sites = observables.pop("execution_sites")
        if execution_sites is None:
            execution_sites = current_sites
        elif execution_sites != current_sites:
            raise RuntimeError("execution-site telemetry changed within one trace")
        next_token = int(record["predicted_next_token_id"])
        steps.append(
            {
                "step": step,
                "token_id_in": token_id,
                "token_id_out": next_token,
                **observables,
            }
        )
        token_id = next_token

    return {
        "input_token_ids": list(raw_prefix),
        "consumed_prefix_token_ids": consumed,
        "reset_confirmed": reset_empty,
        "generated_steps": steps,
        "execution_sites": execution_sites or [],
        "fallback_used": any(
            site["fallback_count"] != 0 for site in (execution_sites or [])
        ),
    }


def _cmd_golden_trace(ctx: WarmContext, request: dict) -> dict:
    """Run a trace transactionally; never retain half-updated recurrent state."""
    try:
        return _execute_golden_trace(ctx, request)
    except BaseException:
        ctx.reset()
        raise


def _cmd_stats(ctx: WarmContext, _request: dict) -> dict:
    cache_stats = dict(ctx.resident_cache.stats)
    cache_stats["bytes_resident_gib"] = cache_stats["bytes_resident"] / GIB
    return {
        "resident_cache_stats": cache_stats,
        "active_memory_gib": mx.get_active_memory() / GIB,
        "peak_memory_gib": mx.get_peak_memory() / GIB,
        "run_index": ctx.run_index,
        "config_runs": dict(ctx.config_runs),
        "attention_state_layers_live": len(ctx.attention_state_by_layer),
        "prefetcher_active": ctx.prefetcher is not None,
        "expert_cache_active": ctx.expert_cache is not None,
        "expert_cache_stats": (
            ctx.expert_cache.summary() if ctx.expert_cache is not None else None
        ),
        "external_expert_reader_available": external_expert_reader_available(),
        "external_expert_reader_stats": (
            external_expert_reader_stats()
            if external_expert_reader_available()
            else None
        ),
        "grouped_expert_batch_stats": (
            dict(ctx.grouped_expert_batch.stats())
            if ctx.grouped_expert_batch is not None
            else None
        ),
    }


def _cmd_reset(ctx: WarmContext, _request: dict) -> dict:
    return ctx.reset()


def _cmd_shutdown(_ctx: WarmContext, _request: dict) -> dict:
    return {"shutting_down": True}


_HANDLERS = {
    "ping": _cmd_ping,
    "generate": _cmd_generate,
    "sequence": _cmd_sequence,
    "golden_trace": _cmd_golden_trace,
    "stats": _cmd_stats,
    "reset": _cmd_reset,
    "shutdown": _cmd_shutdown,
}


def handle(ctx: WarmContext, request: dict) -> dict:
    """Execute one request, return the protocol envelope. Never raises."""
    cmd = request.get("cmd")
    ctx.run_index += 1
    run_index = ctx.run_index
    started = time.perf_counter()

    handler = _HANDLERS.get(cmd)
    if handler is None:
        return warm_protocol.envelope(
            cmd or "",
            ok=False,
            run_index=run_index,
            config_run_count=0,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            error=f"unknown cmd {cmd!r}; must be one of {warm_protocol.COMMANDS}",
        )

    key = warm_protocol.config_key(request)
    config_run_count = ctx.config_runs.get(key, 0) + 1
    ctx.config_runs[key] = config_run_count

    try:
        result = handler(ctx, request)
        return warm_protocol.envelope(
            cmd,
            ok=True,
            run_index=run_index,
            config_run_count=config_run_count,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            result=result,
        )
    except Exception:  # noqa: BLE001 -- always answer the client
        return warm_protocol.envelope(
            cmd,
            ok=False,
            run_index=run_index,
            config_run_count=config_run_count,
            elapsed_ms=(time.perf_counter() - started) * 1000,
            error=traceback.format_exc(),
        )
