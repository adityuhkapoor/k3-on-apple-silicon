import pytest

from k3_probe.experiments.profile_reporting import (
    profiles_from_capture,
    summarize_profiles,
)


def _profile(scale):
    return {
        "gate_up_ms": 4.0 * scale,
        "activation_ms": 1.0 * scale,
        "down_ms": 3.0 * scale,
        "route_weight_ms": 1.0 * scale,
        "combine_ms": 1.0 * scale,
        "barrier_total_ms": 10.0 * scale,
        "quantized_matmul_ops": 48,
        "gate_up_quantized_matmul_ops": 32,
        "down_quantized_matmul_ops": 16,
    }


def test_summary_reports_stage_shares_and_logical_operations():
    summary = summarize_profiles([_profile(1), _profile(2), _profile(3)])
    assert summary["case_count"] == 3
    assert summary["barrier_total"]["median_ms"] == 20.0
    assert summary["stages"]["gate_up_ms"]["median_ms"] == 8.0
    assert summary["stages"]["gate_up_ms"]["share_of_median_stage_sum_pct"] == 40.0
    assert summary["logical_operations_per_case"]["quantized_matmul"] == 48
    assert summary["dispatch_count"]["available"] is False


def test_capture_extraction_filters_layers_and_preserves_step():
    document = {
        "result": {
            "steps": [
                {
                    "step": 2,
                    "routed_expert_profiles": {"4": _profile(1), "9": _profile(2)},
                }
            ]
        }
    }
    rows = profiles_from_capture(document, layers={9})
    assert len(rows) == 1
    assert rows[0]["layer"] == 9
    assert rows[0]["sequence_index"] == 2


def test_empty_summary_is_rejected():
    with pytest.raises(ValueError, match="at least one"):
        summarize_profiles([])
