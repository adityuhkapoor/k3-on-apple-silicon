#!/usr/bin/env python3
"""Cross-layer expert prefetching for K3's MoE layers.

THE MEASUREMENT THAT MOTIVATES THIS (benchmark_results/token_breakdown_7s_
2026-07-28.json, not re-derived here): reading routed experts from SSD is
3,150 ms -- 50.3% of a steady-state token. Per MoE layer, expert read is
34.2 ms vs. 25.9 ms of GPU compute (ratio 1.32), so prefetching layer N+1's
experts while layer N computes can hide up to ~76% of the read time.

THE MECHANISM (training-free, established in the literature -- see Fate,
arXiv:2502.12224, originally Eliseev & Mazur, arXiv:2312.17238; this module
implements it, it does not invent a variant): because transformer layers are
residual, layer N's post-attention hidden state is a good approximation of
layer N+1's input. So: take layer N's post-attention hidden state
(`prefix_sum` in benchmark_multilayer.run_layer, i.e. the residual stream
right after attention is folded in, BEFORE layer N's own MoE routing/compute
even starts), apply layer N+1's REAL router gate weight to it, and take the
top-k of that sigmoid+correction score as a prediction of which experts
layer N+1 will actually select. Over-fetching (top-24, top-32 instead of
top-16) trades wasted bytes for higher recall.

DESIGN:
  - `predict_topk_experts` is a pure, synchronous, GPU-side top-k prediction
    (one small (7168,)x(896,7168) matvec) -- called on the main thread right
    after layer N's attention_output is available, so the background reads
    it triggers start as early as possible in layer N's execution, maximizing
    the compute window they can hide behind.
  - `ExpertPrefetcher._issue_reads` submits ONE `SafeTensorShard.numpy_many`
    call per predicted layer to a background thread pool. `numpy_many` reads
    raw bytes with `os.pread` (thread-safe: explicit offset, no shared file
    position) and reshapes to plain NumPy arrays -- no MLX calls happen off
    the main thread. This is the clustered-read case `read_many`/`numpy_many`
    were built for (16-32 experts x 6 tensors each = 96-192 tensors in one
    coalesced set of preads) and were, before this module, unused.
  - `ExpertPrefetcher.take` is called from the main thread only. It resolves
    the layer's future (blocking if the background read has not finished --
    this wait, if any, is measured and reported: a nonzero wait means the
    read did NOT fully hide behind compute) and constructs `mx.array`s from
    the already-read NumPy arrays. This keeps ALL MLX/Metal calls on the
    main thread, sidestepping any question of whether MLX array construction
    is safe to do concurrently from a worker thread.
  - Bit-identical by construction: prefetching changes only WHEN bytes are
    read (in a background thread, ahead of when the layer that needs them
    runs), never WHAT is computed. A prefetch hit and a prefetch miss both
    end up calling `mx.array(shard.numpy(name))`-equivalent code (`numpy_many`
    vs. `load_packed_expert`'s `shard.numpy`) on the exact same on-disk bytes,
    so the resulting arrays are identical either way.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, Future
from pathlib import Path

import mlx.core as mx
import numpy as np

from benchmark_moe import load_bf16
from safetensor_reader import SafeTensorShard


DEFAULT_PREFETCH_TOPK = 16
DEFAULT_MAX_WORKERS = 4
DEFAULT_CACHE_LAYERS = 2  # bound: at most this many pending/unconsumed layers
PROJECTIONS = ("w1", "w2", "w3")
TENSOR_SUFFIXES = ("weight_packed", "weight_scale")


def _shard_path(cache_dir: Path, layer: int) -> Path:
    # Layer L's weights live in shard L+1 (shard 1 is Layer 0), matching
    # benchmark_multilayer.run_layer's own path convention exactly.
    return cache_dir / f"model-{layer + 1:05d}-of-000096.safetensors"


def _block_prefix(layer: int) -> str:
    return f"language_model.model.layers.{layer}.block_sparse_moe"


def _expert_tensor_names(layer: int, expert_ids: list[int]) -> list[str]:
    experts_prefix = f"{_block_prefix(layer)}.experts"
    names = []
    for expert in expert_ids:
        for projection in PROJECTIONS:
            base = f"{experts_prefix}.{expert}.{projection}"
            for suffix in TENSOR_SUFFIXES:
                names.append(f"{base}.{suffix}")
    return names


def predict_topk_experts(
    hidden: mx.array, gate: mx.array, correction: mx.array, k: int
) -> tuple[np.ndarray, np.ndarray]:
    """Predict the top-k experts a layer's router will select, from another
    layer's hidden state and this layer's REAL gate weight.

    Deliberately the same scoring formula as benchmark_layer1_packed.
    choose_experts (sigmoid router score + e_score_correction_bias, then
    top-k), generalized from a hardcoded 16 to an arbitrary k so callers can
    over-fetch (topk=24, topk=32, ...) to trade wasted bytes for recall. Not
    used for anything's actual routing decision -- only to decide which
    expert bytes to start reading early. `k` is clamped to the number of
    experts so an over-large --prefetch-topk cannot crash.
    """
    scores = mx.sigmoid(
        hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
    )
    mx.eval(scores)
    scores_np = np.asarray(scores)
    biased = scores_np + np.asarray(correction)
    k = max(1, min(k, biased.shape[0]))
    chosen = np.argpartition(biased, -k)[-k:]
    weights = scores_np[chosen]
    weights = weights / (weights.sum() + 1e-20)
    return chosen, weights


class ExpertPrefetcher:
    """Predicts and background-reads next-layer expert bytes one layer ahead.

    Not thread-safe from multiple CALLING (main) threads -- intended for the
    same single-process, single-GPU-stream, single-main-thread use as the
    rest of this codebase. Internally owns a small background thread pool
    that only ever touches NumPy/os.pread, never MLX.
    """

    def __init__(
        self,
        cache_dir: Path,
        topk: int = DEFAULT_PREFETCH_TOPK,
        max_workers: int = DEFAULT_MAX_WORKERS,
        cache_layers: int = DEFAULT_CACHE_LAYERS,
        log=print,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.topk = topk
        self.cache_layers = cache_layers
        self.log = log
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="expert-prefetch"
        )
        self._gate_cache: dict[int, tuple[mx.array, mx.array]] = {}
        # layer -> {"future", "predicted_ids", "predicted_weights", "names",
        #           "issued_bytes", "raw" (once resolved), "hits", "misses",
        #           "wait_ms", "issued_at"}
        self._layers: dict[int, dict] = {}
        self.stats = {
            "prefetch_batches_issued": 0,
            "hits": 0,
            "misses": 0,
            "bytes_prefetched_total": 0,
            "bytes_used_total": 0,
            "bytes_wasted_total": 0,
            "wait_ms_total": 0.0,
            "gate_load_ms_total": 0.0,
            "per_layer": [],
        }

    # -- gate (full precision, small) -------------------------------------

    def _load_gate(self, layer: int) -> tuple[mx.array, mx.array]:
        cached = self._gate_cache.get(layer)
        if cached is not None:
            return cached
        started = time.perf_counter()
        path = _shard_path(self.cache_dir, layer)
        shard = SafeTensorShard(path)
        try:
            block = _block_prefix(layer)
            gate = load_bf16(shard, f"{block}.gate.weight")
            correction = mx.array(
                shard.numpy(f"{block}.gate.e_score_correction_bias"),
                dtype=mx.float32,
            )
            mx.eval(gate, correction)
        finally:
            shard.close()
        self.stats["gate_load_ms_total"] += (time.perf_counter() - started) * 1000
        self._gate_cache[layer] = (gate, correction)
        return gate, correction

    # -- issuing background reads -----------------------------------------

    @staticmethod
    def _read_worker(shard_path: Path, names: list[str]) -> dict[str, np.ndarray]:
        """Runs on a background thread. Only os.pread + NumPy reshape (via
        SafeTensorShard.numpy_many) -- no MLX call happens here.
        """
        shard = SafeTensorShard(shard_path)
        try:
            return shard.numpy_many(names)
        finally:
            shard.close()

    def _evict_stale(self, keep_around: int) -> None:
        if len(self._layers) <= self.cache_layers:
            return
        # Drop the oldest-issued entries beyond the configured bound. Under
        # normal one-layer-ahead use this should not trigger (finalize_layer
        # removes an entry as soon as its layer is consumed), but this keeps
        # the bound explicit and enforced even if a caller skips ahead.
        ordered = sorted(self._layers.items(), key=lambda kv: kv[1]["issued_at"])
        while len(ordered) > self.cache_layers:
            stale_layer, entry = ordered.pop(0)
            if stale_layer == keep_around:
                continue
            self._layers.pop(stale_layer, None)

    def predict_and_prefetch(
        self, next_layer: int, post_attention_hidden: mx.array
    ) -> np.ndarray | None:
        """Predict next_layer's top-`self.topk` experts from the CURRENT
        layer's post-attention hidden state and next_layer's real gate, and
        submit a background read for their packed bytes. Returns the
        predicted expert-id array, or None if next_layer's shard is not
        available (out of range / not downloaded) -- callers should treat
        None as "prefetching skipped for this step", never as an error.
        """
        if next_layer in self._layers:
            return np.asarray(self._layers[next_layer]["predicted_ids"])
        path = _shard_path(self.cache_dir, next_layer)
        if not path.exists():
            return None
        gate, correction = self._load_gate(next_layer)
        chosen, weights = predict_topk_experts(
            post_attention_hidden, gate, correction, self.topk
        )
        names = _expert_tensor_names(next_layer, chosen.tolist())
        future = self._executor.submit(self._read_worker, path, names)
        self._layers[next_layer] = {
            "future": future,
            "predicted_ids": chosen.tolist(),
            "predicted_weights": weights.tolist(),
            "names": names,
            "raw": None,
            "hits": 0,
            "misses": 0,
            "wait_ms": 0.0,
            "issued_at": time.perf_counter(),
            "bytes_used_ids": set(),
        }
        self.stats["prefetch_batches_issued"] += 1
        self._evict_stale(keep_around=next_layer)
        return chosen

    # -- consuming (main thread only: this is where mx.array() happens) ---

    def _resolve(self, layer: int) -> dict[str, np.ndarray] | None:
        entry = self._layers.get(layer)
        if entry is None:
            return None
        if entry["raw"] is None:
            wait_started = time.perf_counter()
            entry["raw"] = entry["future"].result()
            wait_ms = (time.perf_counter() - wait_started) * 1000
            entry["wait_ms"] = wait_ms
            self.stats["wait_ms_total"] += wait_ms
            entry["bytes_prefetched"] = sum(
                array.nbytes for array in entry["raw"].values()
            )
            self.stats["bytes_prefetched_total"] += entry["bytes_prefetched"]
        return entry["raw"]

    def take(self, layer: int, expert_id: int) -> dict[str, mx.array] | None:
        """Return {w1_packed, w1_scale, w2_packed, w2_scale, w3_packed,
        w3_scale} mx.arrays for (layer, expert_id) if it was prefetched
        (hit), else None (miss -- caller must fall back to
        load_packed_expert's normal disk read). Must be called from the main
        thread: this is where raw NumPy bytes become mx.array objects.
        """
        entry = self._layers.get(layer)
        raw = self._resolve(layer)
        if raw is None:
            self.stats["misses"] += 1
            return None
        experts_prefix = f"{_block_prefix(layer)}.experts"
        base = f"{experts_prefix}.{expert_id}"
        keys = {
            f"{projection}_{('packed' if suffix == 'weight_packed' else 'scale')}": (
                f"{base}.{projection}.{suffix}"
            )
            for projection in PROJECTIONS
            for suffix in TENSOR_SUFFIXES
        }
        if not all(name in raw for name in keys.values()):
            entry["misses"] += 1
            self.stats["misses"] += 1
            return None
        arrays = {key: mx.array(raw[name]) for key, name in keys.items()}
        mx.eval(*arrays.values())
        entry["hits"] += 1
        entry["bytes_used_ids"].add(expert_id)
        self.stats["hits"] += 1
        used_bytes = sum(arrays[key].nbytes for key in keys)
        self.stats["bytes_used_total"] += used_bytes
        return arrays

    def finalize_layer(self, layer: int, actual_chosen_ids: list[int]) -> dict | None:
        """Call once a layer's real expert selection + loading is complete.
        Records this layer's prediction-accuracy and waste stats (comparing
        the prediction issued during the PREVIOUS layer's execution against
        this layer's real router output), then drops the layer's cache entry
        to keep memory bounded.
        """
        entry = self._layers.pop(layer, None)
        if entry is None:
            return None
        raw = entry["raw"]
        bytes_prefetched = entry.get("bytes_prefetched", 0)
        used_ids = entry["bytes_used_ids"]
        bytes_used = 0
        bytes_wasted = 0
        if raw is not None:
            experts_prefix = f"{_block_prefix(layer)}.experts"
            for expert_id in entry["predicted_ids"]:
                base = f"{experts_prefix}.{expert_id}"
                expert_bytes = sum(
                    raw[f"{base}.{projection}.{suffix}"].nbytes
                    for projection in PROJECTIONS
                    for suffix in TENSOR_SUFFIXES
                    if f"{base}.{projection}.{suffix}" in raw
                )
                if expert_id in used_ids:
                    bytes_used += expert_bytes
                else:
                    bytes_wasted += expert_bytes
        self.stats["bytes_wasted_total"] += bytes_wasted
        predicted_set = set(entry["predicted_ids"])
        actual_set = set(actual_chosen_ids)
        overlap = predicted_set & actual_set
        hit_rate = len(overlap) / len(actual_set) if actual_set else None
        record = {
            "layer": layer,
            "topk": self.topk,
            "predicted_ids": entry["predicted_ids"],
            "actual_ids": list(actual_chosen_ids),
            "overlap_count": len(overlap),
            "hit_rate": hit_rate,
            "bytes_prefetched": bytes_prefetched,
            "bytes_used": bytes_used,
            "bytes_wasted": bytes_wasted,
            "wait_ms": entry["wait_ms"],
        }
        self.stats["per_layer"].append(record)
        return record

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)

    def summary(self) -> dict:
        per_layer = self.stats["per_layer"]
        hit_rates = [r["hit_rate"] for r in per_layer if r["hit_rate"] is not None]
        bytes_prefetched = self.stats["bytes_prefetched_total"]
        bytes_used = self.stats["bytes_used_total"]
        bytes_wasted = self.stats["bytes_wasted_total"]
        return {
            "topk": self.topk,
            "layers_recorded": len(per_layer),
            "hit_rate_mean": float(np.mean(hit_rates)) if hit_rates else None,
            "hit_rate_min": float(np.min(hit_rates)) if hit_rates else None,
            "hit_rate_max": float(np.max(hit_rates)) if hit_rates else None,
            "prefetch_batches_issued": self.stats["prefetch_batches_issued"],
            "expert_reads_hit": self.stats["hits"],
            "expert_reads_miss": self.stats["misses"],
            "bytes_prefetched_total": bytes_prefetched,
            "bytes_used_total": bytes_used,
            "bytes_wasted_total": bytes_wasted,
            "wasted_fraction": (
                bytes_wasted / bytes_prefetched if bytes_prefetched else None
            ),
            "wait_ms_total": self.stats["wait_ms_total"],
            "gate_load_ms_total": self.stats["gate_load_ms_total"],
            "per_layer": per_layer,
        }


class RouteReusePagePrefetcher:
    """Warm the OS page cache using exact routes from the previous token.

    This is deliberately a timing-only hint.  The current token's router
    remains authoritative and the production loader still reads the exact
    selected experts.  Workers discard the bytes after reading them, so no
    alternate arrays or arithmetic path can affect outputs.  A small pending
    bound prevents a sequence from retaining one layer's payloads per token.
    """

    def __init__(self, cache_dir: Path, max_workers: int = 2, max_pending: int = 3):
        self.cache_dir = Path(cache_dir)
        self.max_pending = max(1, int(max_pending))
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="route-reuse-prefetch"
        )
        self._pending: dict[int, Future] = {}
        self.stats = {
            "batches_issued": 0,
            "batches_completed": 0,
            "batches_skipped_pending": 0,
            "bytes_touched": 0,
            "errors": 0,
            "issue_ms": 0.0,
            "completed_ms": 0.0,
        }

    @staticmethod
    def _touch_worker(path: Path, names: list[str]) -> int:
        shard = SafeTensorShard(path)
        try:
            # read_many coalesces adjacent tensor spans and returns temporary
            # bytes; returning only the byte count ensures they are released
            # before the Future is retained by the caller.
            raw = shard.read_many(names)
            return sum(len(value) for value in raw.values())
        finally:
            shard.close()

    def _reap(self) -> None:
        for layer, future in list(self._pending.items()):
            if not future.done():
                continue
            self._pending.pop(layer, None)
            try:
                self.stats["bytes_touched"] += int(future.result())
                self.stats["batches_completed"] += 1
            except Exception:
                self.stats["errors"] += 1

    def issue(self, layer: int, expert_ids: list[int] | tuple[int, ...]) -> bool:
        """Issue one bounded, best-effort read for exact prior-token IDs."""
        started = time.perf_counter()
        self._reap()
        layer = int(layer)
        if layer in self._pending:
            self.stats["batches_skipped_pending"] += 1
            return False
        if len(self._pending) >= self.max_pending:
            return False
        ids = list(dict.fromkeys(int(value) for value in expert_ids))
        if not ids:
            return False
        path = _shard_path(self.cache_dir, layer)
        if not path.exists():
            return False
        names = _expert_tensor_names(layer, ids)
        self._pending[layer] = self._executor.submit(self._touch_worker, path, names)
        self.stats["batches_issued"] += 1
        self.stats["issue_ms"] += (time.perf_counter() - started) * 1000
        return True

    def summary(self) -> dict:
        self._reap()
        return {**self.stats, "pending": len(self._pending)}

    def shutdown(self) -> None:
        self._executor.shutdown(wait=True)
        self._reap()
