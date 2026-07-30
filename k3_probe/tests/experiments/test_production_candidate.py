"""Unit tests for experiments.candidates.production_mlx.

Uses synthetic monkeypatched stand-ins for benchmark_moe_packed.routed_experts
so this suite runs without MLX or a checkpoint present, and specifically
proves the dependency is imported lazily (only inside the call), never at
module import time.

Run with: PYTHONPATH=k3_probe pytest -q k3_probe/tests/experiments/test_production_candidate.py
"""

from __future__ import annotations

import importlib
import sys
import types

import numpy as np
import pytest

from experiments.candidates.production_mlx import (
    ExpertRecordError,
    METADATA,
    production_mlx_candidate,
)

MODULE_NAME = "benchmark_moe_packed"
CANDIDATE_MODULE_NAME = "experiments.candidates.production_mlx"


class _RecordingRoutedExperts:
    def __init__(self):
        self.calls = []

    def __call__(self, hidden_state, experts, weights):
        self.calls.append(
            {"hidden_state": hidden_state, "experts": experts, "weights": weights}
        )
        return "routed-result"


@pytest.fixture
def fake_routed_experts(monkeypatch):
    recorder = _RecordingRoutedExperts()
    fake_module = types.ModuleType(MODULE_NAME)
    fake_module.routed_experts = recorder
    monkeypatch.setitem(sys.modules, MODULE_NAME, fake_module)
    return recorder


def _records(*ids):
    return {expert_id: {"marker": f"record-{expert_id}"} for expert_id in ids}


class TestLazyImport:
    def test_module_import_does_not_touch_benchmark_moe_packed(self, monkeypatch):
        monkeypatch.delitem(sys.modules, MODULE_NAME, raising=False)
        monkeypatch.delitem(sys.modules, CANDIDATE_MODULE_NAME, raising=False)

        importlib.import_module(CANDIDATE_MODULE_NAME)

        assert MODULE_NAME not in sys.modules

    def test_call_fails_when_benchmark_moe_packed_is_unimportable(self, monkeypatch):
        # sys.modules[name] = None forces ImportError on the next `import name`,
        # simulating an environment with no MLX/checkpoint dependency available.
        monkeypatch.setitem(sys.modules, MODULE_NAME, None)

        with pytest.raises(ImportError):
            production_mlx_candidate("hidden", _records(1, 2), [1, 2], [0.5, 0.5])

    def test_call_imports_and_invokes_only_when_actually_called(self, fake_routed_experts):
        assert fake_routed_experts.calls == []

        production_mlx_candidate("hidden", _records(1, 2), [1, 2], [0.5, 0.5])

        assert len(fake_routed_experts.calls) == 1


class TestOrderingAndValidation:
    def test_mapping_input_is_ordered_by_expert_ids(self, fake_routed_experts):
        records = _records(5, 2, 9)
        production_mlx_candidate("hidden", records, [9, 5, 2], [0.1, 0.2, 0.7])

        call = fake_routed_experts.calls[0]
        assert call["experts"] == [records[9], records[5], records[2]]

    def test_sequence_input_is_passed_through_in_given_order(self, fake_routed_experts):
        ordered = [{"marker": "a"}, {"marker": "b"}]
        production_mlx_candidate("hidden", ordered, [7, 3], [0.4, 0.6])

        call = fake_routed_experts.calls[0]
        assert call["experts"] == ordered

    def test_routing_scores_are_converted_to_numpy_array(self, fake_routed_experts):
        production_mlx_candidate("hidden", _records(1, 2), [1, 2], [0.3, 0.7])

        weights = fake_routed_experts.calls[0]["weights"]
        assert isinstance(weights, np.ndarray)
        np.testing.assert_allclose(weights, np.array([0.3, 0.7]))

    def test_hidden_state_passed_through_unchanged(self, fake_routed_experts):
        sentinel_hidden_state = object()
        production_mlx_candidate(sentinel_hidden_state, _records(1), [1], [1.0])

        assert fake_routed_experts.calls[0]["hidden_state"] is sentinel_hidden_state

    def test_empty_expert_ids_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", {}, [], [])

    def test_duplicate_expert_ids_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", _records(1, 2), [1, 1, 2], [0.1, 0.2, 0.7])

    def test_missing_record_in_mapping_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", _records(1), [1, 2], [0.5, 0.5])

    def test_extra_records_in_mapping_not_referenced_by_ids_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", _records(1, 2, 3), [1, 2], [0.5, 0.5])

    def test_sequence_length_mismatch_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate(
                "hidden", [{"marker": "a"}], [1, 2], [0.5, 0.5]
            )

    def test_routing_scores_length_mismatch_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", _records(1, 2), [1, 2], [1.0])

    @pytest.mark.parametrize("scores", [0.5, [[0.5]], [float("nan")], [float("inf")]])
    def test_malformed_routing_scores_rejected(self, scores):
        # Input rejection occurs before importing the production MLX module.
        sys.modules.pop(MODULE_NAME, None)
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", _records(1), [1], scores)
        assert MODULE_NAME not in sys.modules

    @pytest.mark.parametrize("expert_ids", [[-1], [True], ["1"]])
    def test_invalid_expert_ids_rejected(self, expert_ids):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", [{"marker": "a"}], expert_ids, [1.0])

    def test_unsupported_expert_records_type_rejected(self, fake_routed_experts):
        with pytest.raises(ExpertRecordError):
            production_mlx_candidate("hidden", "not-a-mapping-or-sequence", [1], [1.0])


class TestMetadata:
    def test_metadata_name_matches_candidate(self):
        assert METADATA.name == "production_mlx"

    def test_metadata_declares_mlx_hardware_and_packed_format(self):
        assert "apple_silicon_mlx" in METADATA.supported_hardware
        assert "mxfp4_packed" in METADATA.supported_weight_formats
