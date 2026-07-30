#!/usr/bin/env python3
"""In-memory cache of LIVE MLX routed-expert arrays, keyed by (layer, expert_id).

THE MEASUREMENT THAT MOTIVATES THIS (benchmark_results/token_breakdown_7s_
2026-07-28.json and expert_working_set_2026-07-28.json, not re-derived here):
routed expert reads are 3,477 ms of a 6,104 ms steady-state token (57%). 92
layers x 267 MiB moved in 3,477 ms works out to 7.1 GiB/s -- faster than this
machine's measured sequential SSD read speed (3.22 GiB/s) -- meaning the OS
page cache is already serving much of those bytes from RAM, and a large
share of the 3,477 ms is memory-copying raw bytes into a fresh NumPy buffer
and constructing a fresh mx.array from it (benchmark_moe_packed.
load_packed_expert), not disk I/O. A 64-token autoregressive trace found
76.4% of expert accesses hit something already used earlier in the trace
(with an unbounded cache), so there is real cross-token/cross-layer reuse to
exploit. This module is the fix: cache the already-constructed mx.array
objects themselves (not just bytes), so a hit skips the disk read, the
NumPy-to-Metal copy, AND the mx.array construction entirely -- it returns
the exact same live array objects load_packed_expert would have built.

SIZE FACTS (measured, expert_working_set_2026-07-28.json): every routed
expert's packed tensors (w1/w2/w3 weight_packed + weight_scale) total
17,547,264 bytes = 16.734375 MiB, uniform across every layer/expert sampled
(stddev 0). That exact constant is what makes "capacity in experts-per-layer"
and "capacity in GiB" interchangeable below.

EVICTION POLICIES:
  - "lru": textbook least-recently-used, O(1) amortized per access via an
    OrderedDict of keys.
  - "heuristic": a HOBBIT-style (arXiv:2411.05897) recency + frequency +
    depth-bias score, no learned model. Per HOBBIT and the working-set
    trace's OWN measured correlations (higher-route-weight experts are
    reused more -- 83.9% for the top-4-by-weight vs 72.4% for the bottom-4;
    reuse rises with depth -- 69% early layers vs 80% mid/late), the score
    additionally protects high-route-weight and later-layer experts from
    eviction, not just recently/frequently used ones. FlashMoE (a learned
    cache policy) beats plain LRU by ~21% in published results; this
    training-free heuristic is meant to capture most of that gap. Ship LRU
    first as the safe baseline; the heuristic is only worth keeping if it
    measurably beats LRU on OUR OWN trace (see benchmark_expert_cache.py) --
    do not assume it wins without measuring.
  - "layer_heuristic": partitions capacity evenly across MoE layers, then
    evicts the lowest recency+frequency+route-weight score within only the
    incoming expert's layer. This prevents a sequential 92-layer traversal
    from evicting Layer N's entries while processing later layers. The
    global policies cannot produce a next-token hit unless the whole
    previous traversal's working set fits; this policy gives every layer an
    independent reuse window.

SAFETY: `put()` NEVER lets occupancy exceed `capacity_bytes`, even
transiently -- eviction always runs to make room BEFORE the new entry is
added, never after. An entry larger than the entire configured capacity is
simply not cached (logged, not raised): the caller still gets its arrays
back and keeps working, just without caching that one oversized entry.

Not thread-safe -- intended for the same single-process, single-GPU-stream,
single-main-thread use as every other cache/prefetch module in this repo
(resident_weights.ResidentWeightCache, expert_prefetch.ExpertPrefetcher).
"""

from __future__ import annotations

import math
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import mlx.core as mx

GIB = 2**30
MIB = 2**20

# Measured exactly, expert_working_set_2026-07-28.json
# ("measured_average_expert_size": average_mib=16.734375, min==max, stddev 0
# across a 3,584-expert sample spanning layers 1/30/60/91).
EXPERT_BYTES = 17_547_264
EXPERT_MIB = EXPERT_BYTES / MIB  # 16.734375, kept for readability/assertions

# 92 real MoE layers (transformer layers 1-92; layer 0 is dense, no router).
DEFAULT_NUM_MOE_LAYERS = 92
# Real router top-k, used only to normalize the heuristic's weight term
# (route weights across the top-k selection sum to ~1, so a "typical"
# selected expert's weight is ~1/DEFAULT_TOP_K).
DEFAULT_TOP_K = 16
# Total transformer depth (matches generate_token.TOTAL_LAYERS), used only to
# normalize the heuristic's depth term to [0, 1].
DEFAULT_TOTAL_LAYERS = 93


# ---------------------------------------------------------------------------
# Capacity unit conversions -- experts-per-layer <-> GiB <-> bytes, all
# interchangeable at exactly EXPERT_BYTES per expert.
# ---------------------------------------------------------------------------


def experts_per_layer_to_bytes(
    experts_per_layer: float, num_moe_layers: int = DEFAULT_NUM_MOE_LAYERS
) -> int:
    """Total cache capacity, in bytes, to hold `experts_per_layer` experts'
    worth of bytes averaged over `num_moe_layers` MoE layers. E.g. 16
    experts/layer * 92 layers * 16.734375 MiB = 24.1 GiB, matching
    expert_working_set_2026-07-28.json's own "16 experts/layer (24.1 GiB)"
    sizing."""
    return int(round(experts_per_layer * num_moe_layers * EXPERT_BYTES))


def gib_to_bytes(gib: float) -> int:
    return int(round(gib * GIB))


def bytes_to_gib(num_bytes: int) -> float:
    return num_bytes / GIB


def bytes_to_experts_per_layer(
    num_bytes: int, num_moe_layers: int = DEFAULT_NUM_MOE_LAYERS
) -> float:
    return num_bytes / (num_moe_layers * EXPERT_BYTES)


def resolve_capacity_bytes(
    capacity_bytes: Optional[int] = None,
    capacity_gib: Optional[float] = None,
    capacity_experts_per_layer: Optional[float] = None,
    num_moe_layers: int = DEFAULT_NUM_MOE_LAYERS,
) -> int:
    """Exactly one of the three capacity kwargs must be given; returns the
    equivalent byte ceiling. Kept as a free function (not just constructor
    logic) so CLI wiring code (benchmark_multilayer.py, generate_token.py,
    warm_handlers.py) can share one place that turns --expert-cache-gib /
    --expert-cache-experts-per-layer into the same byte number.
    """
    given = [
        value is not None
        for value in (capacity_bytes, capacity_gib, capacity_experts_per_layer)
    ]
    if sum(given) != 1:
        raise ValueError(
            "resolve_capacity_bytes: exactly one of capacity_bytes/"
            "capacity_gib/capacity_experts_per_layer must be given "
            f"(got flags {given})"
        )
    if capacity_bytes is not None:
        return int(capacity_bytes)
    if capacity_gib is not None:
        return gib_to_bytes(capacity_gib)
    return experts_per_layer_to_bytes(capacity_experts_per_layer, num_moe_layers)


class EvictionPolicy(str, Enum):
    LRU = "lru"
    HEURISTIC = "heuristic"
    LAYER_HEURISTIC = "layer_heuristic"


# Default heuristic term weights; sum to 1.0 for readability (not required to
# by the scoring math -- only relative magnitude matters since we only ever
# compare scores to pick a MIN, never threshold against an absolute value).
DEFAULT_HEURISTIC_WEIGHTS = {
    "recency": 0.45,
    "frequency": 0.20,
    "depth": 0.20,
    "weight": 0.15,
}
DEFAULT_LAYER_HEURISTIC_WEIGHTS = {
    # Tuned only against the recorded 64-token trace, then subject to a real
    # interleaved end-to-end benchmark. Keep this policy opt-in until that
    # benchmark proves a wall-time win.
    "recency": 0.40,
    "frequency": 0.50,
    "depth": 0.00,
    "weight": 0.10,
}
# Half-life, in cache "ticks" (one tick per get() call, hit or miss), for the
# recency term's exponential decay. ~64 ticks is roughly one MoE layer's
# worth of top-16 expert accesses touched several times over.
DEFAULT_RECENCY_HALF_LIFE = 64.0


@dataclass
class _Entry:
    arrays: dict[str, mx.array]
    nbytes: int
    layer: int
    expert_id: int
    last_access_tick: int
    access_count: int
    route_weight: float


class ExpertCache:
    """LRU or recency+frequency+depth-bias cache of live expert mx.arrays.

    `get(layer, expert_id, route_weight=...)` is the only read path: a hit
    returns the SAME dict of mx.array objects handed to a prior `put()` (no
    disk read, no NumPy copy, no mx.array construction -- literally the same
    Python objects), a miss returns None and the caller must load the expert
    itself (e.g. benchmark_moe_packed.load_packed_expert) and then call
    `put()` with the result.
    """

    def __init__(
        self,
        capacity_bytes: Optional[int] = None,
        *,
        capacity_gib: Optional[float] = None,
        capacity_experts_per_layer: Optional[float] = None,
        num_moe_layers: int = DEFAULT_NUM_MOE_LAYERS,
        policy: str = "lru",
        total_layers: int = DEFAULT_TOTAL_LAYERS,
        top_k: int = DEFAULT_TOP_K,
        heuristic_weights: Optional[dict[str, float]] = None,
        recency_half_life: float = DEFAULT_RECENCY_HALF_LIFE,
        log=print,
    ) -> None:
        self.capacity_bytes = resolve_capacity_bytes(
            capacity_bytes=capacity_bytes,
            capacity_gib=capacity_gib,
            capacity_experts_per_layer=capacity_experts_per_layer,
            num_moe_layers=num_moe_layers,
        )
        if self.capacity_bytes < 0:
            raise ValueError(f"capacity_bytes must be >= 0, got {self.capacity_bytes}")
        self.policy = EvictionPolicy(policy)
        self.num_moe_layers = num_moe_layers
        self.total_layers = total_layers
        self.top_k = top_k
        default_weights = (
            DEFAULT_LAYER_HEURISTIC_WEIGHTS
            if self.policy is EvictionPolicy.LAYER_HEURISTIC
            else DEFAULT_HEURISTIC_WEIGHTS
        )
        self.heuristic_weights = dict(heuristic_weights or default_weights)
        self.recency_half_life = recency_half_life
        self.log = log
        self._layer_capacity_bytes = self.capacity_bytes // max(1, num_moe_layers)

        self._store: dict[tuple[int, int], _Entry] = {}
        # Only maintained/consulted under policy == LRU: OrderedDict of keys
        # in least-to-most-recently-used order (move_to_end on every touch).
        self._lru_order: "OrderedDict[tuple[int, int], None]" = OrderedDict()
        self._current_bytes = 0
        self._bytes_by_layer: dict[int, int] = {}
        self._tick = 0
        self._ticks_by_layer: dict[int, int] = {}

        self.stats = {
            "hits": 0,
            "misses": 0,
            "bytes_served_from_cache": 0,
            # See put(): bytes for every entry actually stored (i.e. every
            # cache miss the caller then fed back via put()). Accurate for
            # the intended default wiring (cache miss -> disk read -> put());
            # if a caller combines this cache with expert_prefetch.py and
            # some misses are actually served by the PREFETCHER rather than
            # a fresh disk read, this still counts those bytes as
            # "bytes_read_from_disk" -- documented here, not a silent gap.
            "bytes_read_from_disk": 0,
            "evictions": 0,
            "admission_rejections": 0,
            "requests_by_layer": {},
            "hits_by_layer": {},
        }

    # -- capacity / occupancy -------------------------------------------

    def occupancy(self) -> dict:
        return {
            "bytes": self._current_bytes,
            "gib": bytes_to_gib(self._current_bytes),
            "expert_count": len(self._store),
            "capacity_bytes": self.capacity_bytes,
            "capacity_gib": bytes_to_gib(self.capacity_bytes),
            "capacity_experts_per_layer": bytes_to_experts_per_layer(
                self.capacity_bytes, self.num_moe_layers
            ),
            "layer_capacity_bytes": (
                self._layer_capacity_bytes
                if self.policy is EvictionPolicy.LAYER_HEURISTIC
                else None
            ),
            "layer_capacity_experts": (
                self._layer_capacity_bytes / EXPERT_BYTES
                if self.policy is EvictionPolicy.LAYER_HEURISTIC
                else None
            ),
        }

    def __len__(self) -> int:
        return len(self._store)

    # -- eviction ----------------------------------------------------------

    def _heuristic_score(self, entry: _Entry) -> float:
        """Lower score = evict first. Combines recency (exponential decay
        since last touch), frequency (saturating access count), depth-bias
        (favors later transformer layers), and route-weight-bias (favors
        experts this token's router weighted more heavily) -- see module
        docstring for the measured correlations motivating depth/weight
        terms."""
        current_tick = (
            self._ticks_by_layer.get(entry.layer, 0)
            if self.policy is EvictionPolicy.LAYER_HEURISTIC
            else self._tick
        )
        age = current_tick - entry.last_access_tick
        recency_value = 0.5 ** (age / self.recency_half_life)
        frequency_value = entry.access_count / (entry.access_count + 1.0)
        depth_value = entry.layer / max(1, self.total_layers - 1)
        # A route weight of exactly 1/top_k is "typical" for a selected
        # expert (top_k weights summing to ~1); scale so that case scores
        # ~1.0, above/below-average experts score above/below that.
        weight_value = entry.route_weight * self.top_k
        weights = self.heuristic_weights
        return (
            weights["recency"] * recency_value
            + weights["frequency"] * frequency_value
            + weights["depth"] * depth_value
            + weights["weight"] * weight_value
        )

    def _select_victim(self, incoming_layer: Optional[int] = None) -> tuple[int, int]:
        if self.policy is EvictionPolicy.LRU:
            return next(iter(self._lru_order))
        candidates = self._store
        if self.policy is EvictionPolicy.LAYER_HEURISTIC:
            candidates = {
                key: entry
                for key, entry in self._store.items()
                if entry.layer == incoming_layer
            }
            if not candidates:
                raise RuntimeError(
                    f"layer-partitioned cache has no victim in layer {incoming_layer}"
                )
        # HEURISTIC: O(n) scan over resident entries. Cache sizes here are
        # bounded by capacity_bytes / EXPERT_BYTES (at most a few thousand
        # entries even at 32 GiB), so this is cheap relative to a single
        # expert's disk read/compute, and keeping it a plain scan (rather
        # than a heap that would need score updates on every access) avoids
        # a whole class of stale-priority bugs.
        return min(candidates, key=lambda key: self._heuristic_score(candidates[key]))

    def _evict_until_fits(self, incoming_bytes: int, incoming_layer: int) -> None:
        def over_limit() -> bool:
            if self._current_bytes + incoming_bytes > self.capacity_bytes:
                return True
            if self.policy is EvictionPolicy.LAYER_HEURISTIC:
                return (
                    self._bytes_by_layer.get(incoming_layer, 0) + incoming_bytes
                    > self._layer_capacity_bytes
                )
            return False

        while self._store and over_limit():
            victim_key = self._select_victim(incoming_layer)
            entry = self._store.pop(victim_key)
            self._current_bytes -= entry.nbytes
            self._bytes_by_layer[entry.layer] = (
                self._bytes_by_layer.get(entry.layer, 0) - entry.nbytes
            )
            self._lru_order.pop(victim_key, None)
            self.stats["evictions"] += 1

    # -- read/write ----------------------------------------------------------

    def get(
        self,
        layer: int,
        expert_id: int,
        route_weight: Optional[float] = None,
    ) -> Optional[dict[str, mx.array]]:
        """Look up (layer, expert_id). Returns the cached arrays dict (the
        SAME objects passed to `put()`, no reconstruction) on a hit, or None
        on a miss. `route_weight`, if given, refreshes the entry's tracked
        route weight (exponential moving average) on a hit -- callers
        naturally have it on hand (this token's real router output) whether
        the access is a hit or a miss.
        """
        self._tick += 1
        self._ticks_by_layer[layer] = self._ticks_by_layer.get(layer, 0) + 1
        access_tick = (
            self._ticks_by_layer[layer]
            if self.policy is EvictionPolicy.LAYER_HEURISTIC
            else self._tick
        )
        layer_key = str(layer)
        self.stats["requests_by_layer"][layer_key] = (
            self.stats["requests_by_layer"].get(layer_key, 0) + 1
        )
        key = (layer, expert_id)
        entry = self._store.get(key)
        if entry is None:
            self.stats["misses"] += 1
            return None
        entry.last_access_tick = access_tick
        entry.access_count += 1
        if route_weight is not None:
            entry.route_weight = 0.5 * entry.route_weight + 0.5 * route_weight
        if self.policy is EvictionPolicy.LRU:
            self._lru_order.move_to_end(key)
        self.stats["hits"] += 1
        self.stats["hits_by_layer"][layer_key] = (
            self.stats["hits_by_layer"].get(layer_key, 0) + 1
        )
        self.stats["bytes_served_from_cache"] += entry.nbytes
        return entry.arrays

    def put(
        self,
        layer: int,
        expert_id: int,
        arrays: dict[str, mx.array],
        route_weight: float = 1.0 / DEFAULT_TOP_K,
    ) -> None:
        """Store freshly loaded arrays for (layer, expert_id). Evicts
        existing entries (per the configured policy) BEFORE inserting if
        needed to stay within capacity_bytes -- occupancy never exceeds the
        ceiling, even transiently. If a single entry is larger than the
        entire configured capacity, it is not cached at all (logged once) --
        the caller keeps using the arrays it already has, just uncached.
        """
        key = (layer, expert_id)
        if key in self._store:
            # Already resident (e.g. a caller re-put the same expert without
            # checking get() first) -- just refresh bookkeeping, don't
            # double-count bytes or duplicate the entry.
            entry = self._store[key]
            entry.route_weight = 0.5 * entry.route_weight + 0.5 * route_weight
            return
        nbytes = sum(int(array.nbytes) for array in arrays.values())
        entry_capacity = (
            self._layer_capacity_bytes
            if self.policy is EvictionPolicy.LAYER_HEURISTIC
            else self.capacity_bytes
        )
        if nbytes > entry_capacity:
            self.log(
                f"expert_cache: entry (layer={layer}, expert={expert_id}) is "
                f"{nbytes / MIB:.2f} MiB, larger than the entire "
                f"{entry_capacity / MIB:.2f} MiB applicable capacity -- not caching it"
            )
            self.stats["bytes_read_from_disk"] += nbytes
            return
        self._tick += 1
        self._ticks_by_layer[layer] = self._ticks_by_layer.get(layer, 0) + 1
        access_tick = (
            self._ticks_by_layer[layer]
            if self.policy is EvictionPolicy.LAYER_HEURISTIC
            else self._tick
        )
        entry = _Entry(
            arrays=arrays,
            nbytes=nbytes,
            layer=layer,
            expert_id=expert_id,
            last_access_tick=access_tick,
            access_count=1,
            route_weight=route_weight,
        )
        if (
            self.policy is EvictionPolicy.LAYER_HEURISTIC
            and self._bytes_by_layer.get(layer, 0) + nbytes
            > self._layer_capacity_bytes
        ):
            victim_key = self._select_victim(layer)
            victim = self._store[victim_key]
            if self._heuristic_score(entry) <= self._heuristic_score(victim):
                # A miss still came from storage, but admitting it would
                # evict an entry with stronger observed reuse value. Bypass
                # the cache instead of allowing a sequential scan to flush
                # the layer's complete working set.
                self.stats["bytes_read_from_disk"] += nbytes
                self.stats["admission_rejections"] += 1
                return
        self._evict_until_fits(nbytes, layer)
        self._store[key] = entry
        self._current_bytes += nbytes
        self._bytes_by_layer[layer] = self._bytes_by_layer.get(layer, 0) + nbytes
        if self.policy is EvictionPolicy.LRU:
            self._lru_order[key] = None
        self.stats["bytes_read_from_disk"] += nbytes

    def clear(self) -> None:
        """Drop every entry (e.g. between independent benchmark configs so
        one config's warm cache cannot leak into the next's hit rate).
        Stats (hits/misses/evictions/...) are NOT reset -- call a fresh
        ExpertCache() for a clean stats slate."""
        self._store.clear()
        self._lru_order.clear()
        self._current_bytes = 0
        self._bytes_by_layer.clear()
        self._ticks_by_layer.clear()

    # -- reporting -----------------------------------------------------------

    def summary(self) -> dict:
        hits = self.stats["hits"]
        misses = self.stats["misses"]
        total = hits + misses
        per_layer = {}
        for layer_key, requests in self.stats["requests_by_layer"].items():
            layer_hits = self.stats["hits_by_layer"].get(layer_key, 0)
            per_layer[layer_key] = {
                "requests": requests,
                "hits": layer_hits,
                "hit_rate": layer_hits / requests if requests else None,
            }
        return {
            "policy": self.policy.value,
            "occupancy": self.occupancy(),
            "hits": hits,
            "misses": misses,
            "total_requests": total,
            "hit_rate": hits / total if total else None,
            "bytes_served_from_cache": self.stats["bytes_served_from_cache"],
            "bytes_read_from_disk": self.stats["bytes_read_from_disk"],
            "evictions": self.stats["evictions"],
            "admission_rejections": self.stats["admission_rejections"],
            "hit_rate_by_layer": per_layer,
        }


def create_expert_cache(
    enabled: bool,
    *,
    capacity_gib: Optional[float] = None,
    capacity_experts_per_layer: Optional[float] = None,
    policy: str = "lru",
    num_moe_layers: int = DEFAULT_NUM_MOE_LAYERS,
    total_layers: int = DEFAULT_TOTAL_LAYERS,
    top_k: int = DEFAULT_TOP_K,
    log=print,
) -> Optional[ExpertCache]:
    """Convenience factory matching expert_prefetch.py's
    `ExpertPrefetcher(...) if args.prefetch else None` convention: returns
    None (cache fully unwired, zero overhead) unless `enabled`, in which case
    exactly one of capacity_gib/capacity_experts_per_layer must be given.
    Default OFF everywhere this is called from."""
    if not enabled:
        return None
    if capacity_gib is None and capacity_experts_per_layer is None:
        raise ValueError(
            "create_expert_cache: enabled=True requires capacity_gib or "
            "capacity_experts_per_layer"
        )
    return ExpertCache(
        capacity_gib=capacity_gib,
        capacity_experts_per_layer=capacity_experts_per_layer,
        num_moe_layers=num_moe_layers,
        policy=policy,
        total_layers=total_layers,
        top_k=top_k,
        log=log,
    )
