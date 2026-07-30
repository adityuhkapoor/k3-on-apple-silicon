"""Pure unit tests for expert_cache.py's ExpertCache: capacity enforcement
and both eviction policies (LRU, recency+frequency+depth heuristic).

Deliberately requires no checkpoint and no real routed-expert bytes -- only
that the cache's bookkeeping (occupancy, hit/miss stats, eviction choice) is
correct against small synthetic mx.array entries whose byte sizes we control
directly, so this runs on any machine.
"""

from __future__ import annotations

import mlx.core as mx
import pytest

from expert_cache import (
    DEFAULT_TOP_K,
    EXPERT_BYTES,
    EXPERT_MIB,
    ExpertCache,
    bytes_to_experts_per_layer,
    bytes_to_gib,
    create_expert_cache,
    experts_per_layer_to_bytes,
    gib_to_bytes,
    resolve_capacity_bytes,
)


def _fake_expert_arrays(nbytes: int) -> dict[str, mx.array]:
    """A dict shaped like benchmark_moe_packed.load_packed_expert's return
    value (w1/w2/w3 packed+scale), but with a single tensor sized so the
    dict's total nbytes is exactly `nbytes` -- keeps every test's byte
    accounting exact and human-readable."""
    return {"w1_packed": mx.zeros((nbytes,), dtype=mx.uint8)}


# ---------------------------------------------------------------------------
# Capacity unit conversions
# ---------------------------------------------------------------------------


def test_expert_bytes_matches_measured_constant():
    # expert_working_set_2026-07-28.json: average_mib=16.734375, uniform,
    # stddev 0 across a 3,584-expert sample.
    assert EXPERT_MIB == pytest.approx(16.734375)
    assert EXPERT_BYTES == 17_547_264


def test_experts_per_layer_to_bytes_matches_working_set_doc():
    # expert_working_set_2026-07-28.json's own sizing: "16 experts/layer
    # (24.1 GiB)", 92 MoE layers.
    total_bytes = experts_per_layer_to_bytes(16, num_moe_layers=92)
    assert bytes_to_gib(total_bytes) == pytest.approx(24.1, abs=0.05)


def test_capacity_unit_round_trip():
    gib = 8.0
    as_bytes = gib_to_bytes(gib)
    assert bytes_to_gib(as_bytes) == pytest.approx(gib)
    experts_per_layer = bytes_to_experts_per_layer(as_bytes, num_moe_layers=92)
    back_to_bytes = experts_per_layer_to_bytes(experts_per_layer, num_moe_layers=92)
    assert back_to_bytes == pytest.approx(as_bytes, rel=1e-9)


def test_resolve_capacity_bytes_requires_exactly_one_kwarg():
    with pytest.raises(ValueError):
        resolve_capacity_bytes()
    with pytest.raises(ValueError):
        resolve_capacity_bytes(capacity_bytes=1, capacity_gib=1)
    assert resolve_capacity_bytes(capacity_bytes=123) == 123
    assert resolve_capacity_bytes(capacity_gib=1.0) == gib_to_bytes(1.0)
    assert resolve_capacity_bytes(capacity_experts_per_layer=1, num_moe_layers=2) == (
        experts_per_layer_to_bytes(1, num_moe_layers=2)
    )


def test_create_expert_cache_default_off():
    assert create_expert_cache(False) is None
    with pytest.raises(ValueError):
        create_expert_cache(True)
    cache = create_expert_cache(True, capacity_gib=1.0, policy="lru")
    assert isinstance(cache, ExpertCache)


# ---------------------------------------------------------------------------
# Basic get/put hit-miss bookkeeping
# ---------------------------------------------------------------------------


def test_miss_then_hit_returns_the_same_object_no_reconstruction():
    cache = ExpertCache(capacity_bytes=10_000, policy="lru")
    assert cache.get(layer=5, expert_id=3) is None
    arrays = _fake_expert_arrays(100)
    cache.put(5, 3, arrays, route_weight=0.1)
    fetched = cache.get(5, 3, route_weight=0.1)
    assert fetched is arrays  # identity, not equality: no reconstruction
    summary = cache.summary()
    assert summary["hits"] == 1
    assert summary["misses"] == 1
    assert summary["bytes_served_from_cache"] == 100
    assert summary["bytes_read_from_disk"] == 100
    assert summary["hit_rate"] == pytest.approx(0.5)
    assert summary["occupancy"]["expert_count"] == 1
    assert summary["occupancy"]["bytes"] == 100


def test_per_layer_hit_rate_tracked_separately():
    cache = ExpertCache(capacity_bytes=10_000, policy="lru")
    cache.put(1, 0, _fake_expert_arrays(50))
    cache.put(2, 0, _fake_expert_arrays(50))
    cache.get(1, 0)  # hit, layer 1
    cache.get(1, 0)  # hit, layer 1
    cache.get(2, 1)  # miss, layer 2
    summary = cache.summary()
    assert summary["hit_rate_by_layer"]["1"]["hits"] == 2
    assert summary["hit_rate_by_layer"]["1"]["requests"] == 2
    assert summary["hit_rate_by_layer"]["1"]["hit_rate"] == pytest.approx(1.0)
    assert summary["hit_rate_by_layer"]["2"]["hits"] == 0
    assert summary["hit_rate_by_layer"]["2"]["requests"] == 1
    assert summary["hit_rate_by_layer"]["2"]["hit_rate"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Capacity enforcement -- never overshoot, even transiently
# ---------------------------------------------------------------------------


def test_capacity_never_exceeded_across_many_inserts():
    capacity = 1_000
    cache = ExpertCache(capacity_bytes=capacity, policy="lru")
    for i in range(50):
        cache.put(0, i, _fake_expert_arrays(97))
        assert cache.occupancy()["bytes"] <= capacity
    assert cache.summary()["evictions"] > 0
    # Occupied bytes should be the largest multiple of 97 that fits.
    assert cache.occupancy()["bytes"] == (capacity // 97) * 97


def test_oversized_entry_is_not_cached_but_does_not_raise():
    cache = ExpertCache(capacity_bytes=100, policy="lru")
    cache.put(0, 0, _fake_expert_arrays(1000))  # larger than whole capacity
    assert cache.get(0, 0) is None  # never stored
    assert cache.occupancy()["bytes"] == 0
    assert cache.occupancy()["expert_count"] == 0


def test_zero_capacity_cache_never_stores_anything():
    cache = ExpertCache(capacity_bytes=0, policy="lru")
    cache.put(0, 0, _fake_expert_arrays(1))
    assert cache.occupancy()["bytes"] == 0
    assert cache.get(0, 0) is None


# ---------------------------------------------------------------------------
# LRU eviction order
# ---------------------------------------------------------------------------


def test_lru_evicts_least_recently_used_first():
    # Capacity for exactly 2 entries of 100 bytes each.
    cache = ExpertCache(capacity_bytes=200, policy="lru")
    cache.put(0, 0, _fake_expert_arrays(100))
    cache.put(0, 1, _fake_expert_arrays(100))
    # Touch (0, 0) so (0, 1) becomes the least-recently-used entry.
    assert cache.get(0, 0) is not None
    # Inserting a third entry must evict (0, 1), not (0, 0).
    cache.put(0, 2, _fake_expert_arrays(100))
    assert cache.get(0, 0) is not None  # still resident
    assert cache.get(0, 1) is None  # evicted
    assert cache.get(0, 2) is not None  # freshly inserted
    assert cache.summary()["evictions"] == 1


def test_layer_heuristic_prevents_other_layers_from_stealing_capacity():
    # Four 100-byte entries total, partitioned as two entries per layer.
    cache = ExpertCache(
        capacity_bytes=400,
        num_moe_layers=2,
        policy="layer_heuristic",
        total_layers=3,
    )
    layer1_a = _fake_expert_arrays(100)
    cache.put(1, 0, layer1_a, route_weight=0.2)
    cache.put(1, 1, _fake_expert_arrays(100), route_weight=0.1)

    # Churn in Layer 2 must not evict either Layer 1 entry.
    cache.put(2, 0, _fake_expert_arrays(100), route_weight=0.2)
    cache.put(2, 1, _fake_expert_arrays(100), route_weight=0.1)
    cache.put(2, 2, _fake_expert_arrays(100), route_weight=0.3)

    assert cache.get(1, 0) is layer1_a
    assert cache.get(1, 1) is not None
    assert cache.occupancy()["bytes"] <= 400


def test_layer_heuristic_retains_high_value_expert_within_layer():
    cache = ExpertCache(
        capacity_bytes=200,
        num_moe_layers=1,
        policy="layer_heuristic",
        total_layers=2,
    )
    valuable = _fake_expert_arrays(100)
    cache.put(1, 0, valuable, route_weight=0.4)
    cache.put(1, 1, _fake_expert_arrays(100), route_weight=0.01)
    for _ in range(3):
        assert cache.get(1, 0, route_weight=0.4) is valuable
    cache.put(1, 2, _fake_expert_arrays(100), route_weight=0.02)

    assert cache.get(1, 0) is valuable
    assert cache.get(1, 1) is None
    assert cache.get(1, 2) is not None


def test_layer_heuristic_rejects_scan_pollution():
    cache = ExpertCache(
        capacity_bytes=200,
        num_moe_layers=1,
        policy="layer_heuristic",
        total_layers=2,
    )
    valuable = _fake_expert_arrays(100)
    cache.put(1, 0, valuable, route_weight=0.5)
    cache.put(1, 1, _fake_expert_arrays(100), route_weight=0.4)

    # Repeated low-weight one-off misses must not flush the valuable entry.
    for expert_id in range(2, 20):
        assert cache.get(1, expert_id, route_weight=0.001) is None
        cache.put(1, expert_id, _fake_expert_arrays(100), route_weight=0.001)

    assert cache.get(1, 0, route_weight=0.5) is valuable
    assert cache.summary()["admission_rejections"] > 0


# ---------------------------------------------------------------------------
# Heuristic eviction: depth-bias and route-weight-bias
# ---------------------------------------------------------------------------


def test_heuristic_protects_deeper_layer_over_shallow_at_equal_recency_and_weight():
    cache = ExpertCache(
        capacity_bytes=200, policy="heuristic", total_layers=93, top_k=16
    )
    # Same route weight, same insertion recency (both freshly put); only
    # layer differs. The heuristic's depth-bias term should make the
    # shallow-layer entry the eviction victim.
    cache.put(1, 0, _fake_expert_arrays(100), route_weight=1.0 / 16)
    cache.put(90, 0, _fake_expert_arrays(100), route_weight=1.0 / 16)
    cache.put(45, 0, _fake_expert_arrays(100), route_weight=1.0 / 16)  # forces eviction
    assert cache.get(1, 0) is None  # shallowest layer evicted
    assert cache.get(90, 0) is not None
    assert cache.get(45, 0) is not None


def test_heuristic_protects_high_route_weight_over_low_at_equal_recency_and_depth():
    cache = ExpertCache(
        capacity_bytes=200, policy="heuristic", total_layers=93, top_k=16
    )
    # Same layer (so depth term ties), same recency; only route_weight
    # differs -- a much lower-than-typical weight vs a much higher one.
    cache.put(10, 0, _fake_expert_arrays(100), route_weight=0.01)
    cache.put(10, 1, _fake_expert_arrays(100), route_weight=0.01)
    cache.put(10, 2, _fake_expert_arrays(100), route_weight=0.5)  # forces eviction
    # One of the two low-weight entries must be evicted, never the
    # high-weight one.
    survivors = [
        expert_id
        for expert_id in (0, 1, 2)
        if cache.get(10, expert_id) is not None
    ]
    assert 2 in survivors
    assert len(survivors) == 2


def test_heuristic_frequency_term_protects_often_reused_expert():
    cache = ExpertCache(
        capacity_bytes=200, policy="heuristic", total_layers=93, top_k=16
    )
    cache.put(10, 0, _fake_expert_arrays(100), route_weight=1.0 / 16)
    cache.put(10, 1, _fake_expert_arrays(100), route_weight=1.0 / 16)
    # Access (10, 0) many times to build up frequency; leave (10, 1) touched
    # only at insertion.
    for _ in range(20):
        cache.get(10, 0, route_weight=1.0 / 16)
    cache.put(10, 2, _fake_expert_arrays(100), route_weight=1.0 / 16)  # forces eviction
    assert cache.get(10, 0) is not None  # frequently used: protected
    assert cache.get(10, 1) is None  # never reused: evicted


# ---------------------------------------------------------------------------
# clear()
# ---------------------------------------------------------------------------


def test_clear_drops_entries_but_not_stats():
    cache = ExpertCache(capacity_bytes=1000, policy="lru")
    cache.put(0, 0, _fake_expert_arrays(100))
    cache.get(0, 0)
    cache.clear()
    assert cache.occupancy()["bytes"] == 0
    assert cache.occupancy()["expert_count"] == 0
    assert cache.get(0, 0) is None  # cold again after clear
    # Stats accumulate across clear() (by design -- see docstring).
    assert cache.stats["hits"] == 1  # from before clear()
    assert cache.stats["misses"] == 1  # from the post-clear miss
