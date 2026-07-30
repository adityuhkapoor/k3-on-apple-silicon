import numpy as np
import mlx.core as mx

from k3_probe.golden import runtime_capture


def test_array_record_binds_dtype_shape_and_bytes():
    value = mx.array([1.0, 2.0], dtype=mx.float32)
    record = runtime_capture.array_record("logits", (0,), value)
    assert record["dtype"] == "<f4"
    assert record["shape"] == [2]
    assert len(record["sha256"]) == 64


def test_routes_root_binds_weights_not_only_expert_ids():
    records = [
        {
            "layer": 1,
            "chosen_experts": [7, 3],
            "route_weights": [0.75, 0.25],
        }
    ]
    first = runtime_capture.routes_root(records, step=0)
    changed = runtime_capture.routes_root(
        [{**records[0], "route_weights": [0.5, 0.5]}], step=0
    )
    assert first != changed


def test_execution_sites_derive_fallback_from_observed_path():
    records = [
        {
            "layer": 1,
            "chosen_experts": [7],
            "direct_grouped_expert_ingestion": False,
        }
    ]
    assert runtime_capture.execution_sites(records, direct_grouped=True) == [
        {"layer": 1, "fill_count": 0, "compute_count": 1, "fallback_count": 1}
    ]
