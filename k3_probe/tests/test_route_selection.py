"""Route selection invariants for benchmark_multilayer's expert selection.

Uses a deterministic synthetic router input (random gate weights and hidden
state of the real shapes) rather than the real checkpoint, so this runs on a
machine with no model weights present.
"""

import pytest
import mlx.core as mx
import numpy as np

from benchmark_layer1_packed import choose_experts
from benchmark_multilayer import (
    choose_experts_coalesced,
    choose_experts_from_router_scores,
    coalesced_router_scores,
    sort_and_truncate_route,
)

NUM_EXPERTS = 896
HIDDEN_SIZE = 7168


def _synthetic_router(seed: int = 20260727):
    rng = np.random.default_rng(seed)
    hidden = mx.array(rng.standard_normal(HIDDEN_SIZE), dtype=mx.float16)
    gate = mx.array(
        rng.standard_normal((NUM_EXPERTS, HIDDEN_SIZE)) * 0.02, dtype=mx.float16
    )
    correction = mx.array(rng.standard_normal(NUM_EXPERTS) * 0.01, dtype=mx.float32)
    return hidden, gate, correction


def test_choose_experts_selects_16_unique_ids_in_range_with_positive_weights():
    hidden, gate, correction = _synthetic_router()
    chosen, weights = choose_experts(hidden, gate, correction)

    assert chosen.shape == (16,)
    assert len(set(chosen.tolist())) == 16
    assert int(chosen.min()) >= 0
    assert int(chosen.max()) < NUM_EXPERTS
    assert np.isfinite(weights).all()
    assert (weights > 0).all()


def test_sort_and_truncate_route_sorts_descending_at_full_top_k():
    hidden, gate, correction = _synthetic_router()
    chosen, weights = choose_experts(hidden, gate, correction)

    chosen_sorted, weights_sorted, effective_top_k, compute_ids, compute_weights = (
        sort_and_truncate_route(chosen, weights, top_k=16)
    )

    assert effective_top_k == 16
    # Sorted descending: no adjacent pair increases.
    assert np.all(np.diff(weights_sorted) <= 0)
    assert set(chosen_sorted.tolist()) == set(chosen.tolist())
    assert np.isfinite(weights_sorted).all()
    assert (weights_sorted > 0).all()
    # top_k covering all 16 experts is a no-op: compute_ids/compute_weights
    # pass through choose_experts()'s original (unsorted) order untouched.
    np.testing.assert_array_equal(compute_ids, chosen)
    np.testing.assert_array_equal(compute_weights, weights)


def test_sort_and_truncate_route_top_k_truncation_renormalizes_to_full_sum():
    hidden, gate, correction = _synthetic_router()
    chosen, weights = choose_experts(hidden, gate, correction)
    chosen_sorted, weights_sorted, _, _, _ = sort_and_truncate_route(
        chosen, weights, top_k=16
    )
    full_sum = float(weights_sorted.sum())

    for k in (1, 4, 8, 12, 15):
        _, _, effective_k, ids_k, weights_k = sort_and_truncate_route(
            chosen, weights, top_k=k
        )
        assert effective_k == k
        assert ids_k.shape == (k,)
        assert len(set(ids_k.tolist())) == k
        # Truncation keeps exactly the k highest-weighted experts, in order.
        np.testing.assert_array_equal(ids_k, chosen_sorted[:k])
        assert np.isfinite(weights_k).all()
        assert (weights_k > 0).all()
        assert np.all(np.diff(weights_k) <= 0)
        np.testing.assert_allclose(float(weights_k.sum()), full_sum, rtol=1e-6)


def test_sort_and_truncate_route_top_k_above_16_clamps_to_num_selected():
    hidden, gate, correction = _synthetic_router()
    chosen, weights = choose_experts(hidden, gate, correction)
    _, _, effective_top_k, compute_ids, compute_weights = sort_and_truncate_route(
        chosen, weights, top_k=64
    )
    assert effective_top_k == 16
    np.testing.assert_array_equal(compute_ids, chosen)
    np.testing.assert_array_equal(compute_weights, weights)


def _small_synthetic_router(positions: int, seed: int = 20260730):
    """Keep the coalescing tests CPU-light while exercising top-16 routing."""
    rng = np.random.default_rng(seed)
    hidden_size = 32
    experts = 24
    inputs = [
        mx.array(rng.standard_normal(hidden_size), dtype=mx.float16)
        for _ in range(positions)
    ]
    gate = mx.array(
        rng.standard_normal((experts, hidden_size)) * 0.02, dtype=mx.float16
    )
    correction = mx.array(rng.standard_normal(experts) * 0.01, dtype=mx.float32)
    return inputs, gate, correction


@pytest.mark.parametrize("positions", [1, 2, 8])
def test_coalesced_router_is_byte_exact_to_sequential_per_position(positions):
    inputs, gate, correction = _small_synthetic_router(positions)

    expected = [choose_experts(hidden, gate, correction) for hidden in inputs]
    actual = choose_experts_coalesced(inputs, gate, correction)

    assert len(actual) == positions
    for (expected_ids, expected_weights), (actual_ids, actual_weights) in zip(
        expected, actual
    ):
        np.testing.assert_array_equal(actual_ids, expected_ids)
        np.testing.assert_array_equal(actual_weights, expected_weights)


@pytest.mark.parametrize("positions", [1, 2, 8])
def test_coalesced_router_score_rows_are_byte_exact_and_share_one_barrier(
    monkeypatch, positions
):
    inputs, gate, _correction = _small_synthetic_router(positions)
    expected_scores = []
    for hidden in inputs:
        score = mx.sigmoid(
            hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32))
        )
        mx.eval(score)
        expected_scores.append(np.asarray(score).copy())

    import benchmark_multilayer

    real_eval = benchmark_multilayer.mx.eval
    barriers = []

    def record_eval(*values):
        barriers.append(len(values))
        return real_eval(*values)

    monkeypatch.setattr(benchmark_multilayer.mx, "eval", record_eval)
    actual_scores = coalesced_router_scores(inputs, gate)

    assert barriers == [positions]
    for expected, actual in zip(expected_scores, actual_scores):
        np.testing.assert_array_equal(actual, expected)


def test_coalesced_router_rejects_malformed_inputs():
    inputs, gate, correction = _small_synthetic_router(1)

    with pytest.raises(ValueError, match="list or tuple"):
        coalesced_router_scores(iter(inputs), gate)
    with pytest.raises(ValueError, match="at least one"):
        coalesced_router_scores([], gate)
    with pytest.raises(ValueError, match="rank 1"):
        coalesced_router_scores([inputs[0][None, :]], gate)
    with pytest.raises(ValueError, match="hidden size"):
        coalesced_router_scores([inputs[0][:-1]], gate)
    with pytest.raises(ValueError, match="shape"):
        coalesced_router_scores(inputs, gate[0])
    with pytest.raises(ValueError, match="rank 1"):
        choose_experts_from_router_scores(np.zeros((1, 24)), correction)
    with pytest.raises(ValueError, match="at least 16"):
        choose_experts_from_router_scores(np.zeros(15), correction[:15])
    with pytest.raises(ValueError, match="length"):
        choose_experts_from_router_scores(np.zeros(24), correction[:23])
