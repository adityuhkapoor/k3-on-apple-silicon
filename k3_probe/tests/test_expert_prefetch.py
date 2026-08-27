"""Cross-layer expert prefetch (expert_prefetch.py): synthetic-shard tests.

Builds small fake two-layer safetensors shards on disk (real MXFP4 byte
content does not matter here -- only that reads are byte-identical whether
they go through the normal load_packed_expert path or the prefetch path, and
that the prediction/hit-rate/waste bookkeeping is correct) so this runs on a
machine with no model weights present.
"""

from __future__ import annotations

import json
import struct
import threading
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from expert_prefetch import (
    ExpertPrefetcher,
    RouteReusePagePrefetcher,
    predict_topk_experts,
)
from safetensor_reader import SafeTensorShard


NUM_EXPERTS = 8
HIDDEN_SIZE = 16
PACKED_SHAPE = (8, 4)
SCALE_SHAPE = (8, 1)


def _bf16_bytes(array: np.ndarray) -> bytes:
    """Encode float32 values as raw BF16 bytes (top 16 bits), matching the
    real checkpoint's on-disk layout and SafeTensorShard.numpy()'s decode
    (uint16 << 16 reinterpreted as float32).
    """
    bits = array.astype("<f4").view("<u4")
    return (bits >> 16).astype("<u2").tobytes()


def _build_layer_shard(
    path: Path, layer: int, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Write one synthetic layer shard with a gate, correction bias, and
    NUM_EXPERTS experts' packed w1/w2/w3 tensors, using real tensor-name
    conventions for `layer` (expert_prefetch.py's _block_prefix embeds the
    actual layer index in every name it reads). Returns the raw NumPy
    arrays used, keyed by tensor name, for the test to compare against.
    """
    prefix = f"language_model.model.layers.{layer}.block_sparse_moe"
    tensors: dict[str, tuple[str, tuple[int, ...], np.ndarray, bytes]] = {}

    gate_values = rng.standard_normal((NUM_EXPERTS, HIDDEN_SIZE)).astype(np.float32) * 2.0
    gate_bytes = _bf16_bytes(gate_values)
    tensors[f"{prefix}.gate.weight"] = (
        "BF16", (NUM_EXPERTS, HIDDEN_SIZE), gate_values, gate_bytes
    )

    correction = (rng.standard_normal(NUM_EXPERTS).astype(np.float32) * 0.01)
    tensors[f"{prefix}.gate.e_score_correction_bias"] = (
        "F32", (NUM_EXPERTS,), correction, correction.tobytes()
    )

    raw_by_name: dict[str, np.ndarray] = {}
    for expert in range(NUM_EXPERTS):
        for projection in ("w1", "w2", "w3"):
            for suffix, shape in (
                ("weight_packed", PACKED_SHAPE),
                ("weight_scale", SCALE_SHAPE),
            ):
                name = f"{prefix}.experts.{expert}.{projection}.{suffix}"
                values = rng.integers(0, 256, size=shape, dtype=np.uint8)
                tensors[name] = ("U8", shape, values, values.tobytes())
                raw_by_name[name] = values

    header = {}
    payload = bytearray()
    offset = 0
    for name, (dtype, shape, _values, data) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(data)],
        }
        payload += data
        offset += len(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode()
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))

    raw_by_name["__gate__"] = gate_values
    raw_by_name["__correction__"] = correction
    return raw_by_name


def _make_two_layer_cache(tmp_path: Path, rng: np.random.Generator):
    """Layer L lives in shard model-{L+1:05d}-of-000096.safetensors, matching
    benchmark_multilayer.run_layer's real path convention. Build layers 5
    (current) and 6 (the one being predicted/prefetched).
    """
    shard5 = _build_layer_shard(tmp_path / "model-00006-of-000096.safetensors", 5, rng)
    shard6 = _build_layer_shard(tmp_path / "model-00007-of-000096.safetensors", 6, rng)
    return shard5, shard6


# ---------------------------------------------------------------------------
# predict_topk_experts
# ---------------------------------------------------------------------------


def test_predict_topk_experts_picks_highest_scoring_ids():
    rng = np.random.default_rng(20260728)
    hidden = mx.array(rng.standard_normal(HIDDEN_SIZE), dtype=mx.float16)
    gate = mx.array(rng.standard_normal((NUM_EXPERTS, HIDDEN_SIZE)) * 0.5, dtype=mx.float16)
    correction = mx.array(np.zeros(NUM_EXPERTS), dtype=mx.float32)

    scores = np.asarray(
        mx.sigmoid(hidden.astype(mx.float32) @ mx.transpose(gate.astype(mx.float32)))
    )
    expected_order = np.argsort(-scores)

    for k in (1, 3, NUM_EXPERTS, NUM_EXPERTS + 5):
        chosen, weights = predict_topk_experts(hidden, gate, correction, k)
        want = set(expected_order[: min(k, NUM_EXPERTS)].tolist())
        assert set(chosen.tolist()) == want
        assert chosen.shape[0] == min(k, NUM_EXPERTS)
        assert np.isfinite(weights).all()
        np.testing.assert_allclose(float(weights.sum()), 1.0, rtol=1e-5)


def test_predict_topk_experts_higher_k_is_a_superset_of_lower_k():
    rng = np.random.default_rng(1)
    hidden = mx.array(rng.standard_normal(HIDDEN_SIZE), dtype=mx.float16)
    gate = mx.array(rng.standard_normal((NUM_EXPERTS, HIDDEN_SIZE)) * 0.5, dtype=mx.float16)
    correction = mx.array(rng.standard_normal(NUM_EXPERTS) * 0.01, dtype=mx.float32)

    small, _ = predict_topk_experts(hidden, gate, correction, 3)
    large, _ = predict_topk_experts(hidden, gate, correction, 6)
    assert set(small.tolist()) <= set(large.tolist())


# ---------------------------------------------------------------------------
# ExpertPrefetcher: hit/miss, byte-identity, waste accounting
# ---------------------------------------------------------------------------


def test_prefetch_hits_are_byte_identical_to_a_direct_disk_read(tmp_path):
    rng = np.random.default_rng(20260728)
    shard5_raw, shard6_raw = _make_two_layer_cache(tmp_path, rng)

    prefetcher = ExpertPrefetcher(tmp_path, topk=4, max_workers=2, cache_layers=2)
    try:
        # Mirrors run_layer's real call site: predict layer 6 from layer 5's
        # post-attention hidden state, using layer 6's OWN gate.
        hidden = mx.array(
            rng.standard_normal(HIDDEN_SIZE, dtype=np.float32), dtype=mx.float16
        )
        predicted = prefetcher.predict_and_prefetch(6, hidden)
        assert predicted is not None
        assert 1 <= len(predicted) <= 4

        direct_shard = SafeTensorShard(tmp_path / "model-00007-of-000096.safetensors")
        for expert_id in predicted.tolist():
            arrays = prefetcher.take(6, expert_id)
            assert arrays is not None
            for projection in ("w1", "w2", "w3"):
                base = (
                    "language_model.model.layers.6.block_sparse_moe.experts."
                    f"{expert_id}.{projection}"
                )
                expected_packed = direct_shard.numpy(f"{base}.weight_packed")
                expected_scale = direct_shard.numpy(f"{base}.weight_scale")
                np.testing.assert_array_equal(
                    np.asarray(arrays[f"{projection}_packed"]), expected_packed
                )
                np.testing.assert_array_equal(
                    np.asarray(arrays[f"{projection}_scale"]), expected_scale
                )
        direct_shard.close()

        not_predicted = [e for e in range(NUM_EXPERTS) if e not in predicted.tolist()]
        assert not_predicted, "test fixture should leave at least one non-predicted expert"
        assert prefetcher.take(6, not_predicted[0]) is None

        assert prefetcher.stats["hits"] == len(predicted)
        assert prefetcher.stats["misses"] == 1
    finally:
        prefetcher.shutdown()


def test_finalize_layer_reports_hit_rate_and_wasted_bytes(tmp_path):
    rng = np.random.default_rng(20260728)
    _make_two_layer_cache(tmp_path, rng)

    prefetcher = ExpertPrefetcher(tmp_path, topk=4, max_workers=2, cache_layers=2)
    try:
        hidden = mx.array(
            rng.standard_normal(HIDDEN_SIZE, dtype=np.float32), dtype=mx.float16
        )
        predicted = prefetcher.predict_and_prefetch(6, hidden)
        predicted_ids = predicted.tolist()

        # Simulate the real router picking a DIFFERENT (but partially
        # overlapping) set of 4 experts than what was predicted, to exercise
        # both the hit path and the miss-with-fallback path.
        all_ids = list(range(NUM_EXPERTS))
        actual_ids = [e for e in all_ids if e not in predicted_ids][:2] + predicted_ids[:2]
        assert len(actual_ids) == 4

        for expert_id in actual_ids:
            prefetcher.take(6, expert_id)  # hit or miss, exactly as run_layer does

        record = prefetcher.finalize_layer(6, actual_ids)
        assert record is not None
        assert record["layer"] == 6
        assert set(record["predicted_ids"]) == set(predicted_ids)
        assert record["actual_ids"] == actual_ids
        expected_overlap = set(predicted_ids) & set(actual_ids)
        assert record["overlap_count"] == len(expected_overlap)
        assert record["hit_rate"] == pytest.approx(len(expected_overlap) / len(actual_ids))
        assert record["bytes_prefetched"] > 0
        assert record["bytes_used"] >= 0
        assert record["bytes_wasted"] >= 0
        # Every prefetched byte is either used or wasted, nothing double
        # counted or lost.
        assert record["bytes_used"] + record["bytes_wasted"] == record["bytes_prefetched"]

        # The layer's cache entry is dropped once finalized (bounded cache).
        assert 6 not in prefetcher._layers
        summary = prefetcher.summary()
        assert summary["layers_recorded"] == 1
        assert summary["hit_rate_mean"] == pytest.approx(record["hit_rate"])
    finally:
        prefetcher.shutdown()


def test_predict_and_prefetch_returns_none_for_missing_shard(tmp_path):
    rng = np.random.default_rng(20260728)
    _make_two_layer_cache(tmp_path, rng)
    prefetcher = ExpertPrefetcher(tmp_path, topk=4)
    try:
        hidden = mx.array(rng.standard_normal(HIDDEN_SIZE), dtype=mx.float16)
        # Layer 90 has no shard under tmp_path (only layers 5/6 were built).
        assert prefetcher.predict_and_prefetch(90, hidden) is None
        assert prefetcher.take(90, 0) is None
    finally:
        prefetcher.shutdown()


def test_predict_and_prefetch_is_idempotent_per_layer(tmp_path):
    """Calling predict_and_prefetch twice for the same target layer (e.g. if
    a caller mistakenly re-issued it) must not double-submit a background
    read or double-count prefetch_batches_issued.
    """
    rng = np.random.default_rng(20260728)
    _make_two_layer_cache(tmp_path, rng)
    prefetcher = ExpertPrefetcher(tmp_path, topk=4)
    try:
        hidden = mx.array(rng.standard_normal(HIDDEN_SIZE), dtype=mx.float16)
        first = prefetcher.predict_and_prefetch(6, hidden)
        second = prefetcher.predict_and_prefetch(6, hidden)
        np.testing.assert_array_equal(first, second)
        assert prefetcher.stats["prefetch_batches_issued"] == 1
    finally:
        prefetcher.shutdown()


def test_route_reuse_prefetch_is_bounded_and_timing_only(tmp_path, monkeypatch):
    """Exact route hints schedule bounded reads and retain no expert arrays."""
    rng = np.random.default_rng(20260801)
    _make_two_layer_cache(tmp_path, rng)
    touched = []
    release = threading.Event()

    def fake_touch(path, names):
        touched.append((Path(path).name, tuple(names)))
        release.wait(timeout=2)
        return 123

    monkeypatch.setattr(RouteReusePagePrefetcher, "_touch_worker", staticmethod(fake_touch))
    prefetcher = RouteReusePagePrefetcher(tmp_path, max_workers=1, max_pending=1)
    try:
        assert prefetcher.issue(6, [3, 2, 3]) is True
        # The same layer cannot be submitted twice while pending.
        assert prefetcher.issue(6, [3, 2]) is False
        release.set()
        prefetcher.shutdown()
        summary = prefetcher.summary()
        assert summary["batches_issued"] == 1
        assert summary["batches_completed"] == 1
        assert summary["bytes_touched"] == 123
        assert len(touched) == 1
        assert len(touched[0][1]) == 2 * 3 * 2
        assert summary["pending"] == 0
    finally:
        # shutdown is idempotent for the test's exception path only if the
        # executor was not already closed; avoid a second call here.
        pass
