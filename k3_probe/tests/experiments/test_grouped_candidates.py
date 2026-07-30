import pytest

from experiments.candidates.metal_grouped_gate_up import (
    METADATA as METAL_METADATA,
    MetalGroupedGateUpCandidate,
)
from experiments.candidates.mlx_grouped_16 import (
    METADATA as GROUPED_METADATA,
    MLXGrouped16Candidate,
)


def test_metal_candidate_declares_only_the_threadgroup_sweep():
    assert dict(METAL_METADATA.configuration_options) == {
        "rows_per_group": (32, 64, 128)
    }


def test_grouped_native_candidate_has_no_tuning_or_fallback():
    assert dict(GROUPED_METADATA.configuration_options) == {}
    assert MLXGrouped16Candidate.metadata["fallback_used"] is False


def test_metal_candidate_has_no_fallback():
    assert MetalGroupedGateUpCandidate.metadata["fallback_used"] is False


def test_metal_candidate_rejects_unknown_threadgroup_before_execution():
    candidate = MetalGroupedGateUpCandidate()
    with pytest.raises(ValueError, match="rows_per_group"):
        candidate(
            None,
            (),
            (),
            (),
            rows_per_group=96,
        )


def test_grouped_candidate_rejects_non_sixteen_expert_contract():
    candidate = MLXGrouped16Candidate()
    with pytest.raises(ValueError, match="must not be empty"):
        candidate(None, (), (), ())
