from dataclasses import replace

import numpy as np
import pytest

from k3_probe.experiments.capture import load_routed_expert_case
from k3_probe.experiments.operators.routed_experts import (
    invoke_candidate,
    validate_case,
)
from k3_probe.tests.experiments.test_capture import _capture


def test_candidate_receives_stable_ordered_interface(tmp_path):
    manifest, _ = _capture(tmp_path)
    case = load_routed_expert_case(manifest, checkpoint_root=tmp_path)
    observed = {}

    def candidate(hidden_state, expert_records, expert_ids, routing_scores):
        observed["hidden"] = hidden_state
        observed["ids"] = tuple(expert_ids)
        observed["records"] = tuple(record.expert_id for record in expert_records)
        observed["scores"] = routing_scores
        return np.arange(4, dtype=np.float32)[None]

    result = invoke_candidate(candidate, case)
    assert result.shape == (1, 4)
    assert observed["ids"] == tuple(range(16))
    assert observed["records"] == observed["ids"]
    assert observed["hidden"] is case.hidden_state
    assert observed["scores"] is case.routing_scores


def test_misaligned_records_are_rejected_before_candidate(tmp_path):
    manifest, _ = _capture(tmp_path)
    case = load_routed_expert_case(manifest, checkpoint_root=tmp_path)
    called = False

    def candidate(*args):
        nonlocal called
        called = True

    malformed = replace(case, expert_records=tuple(reversed(case.expert_records)))
    with pytest.raises(ValueError, match="order"):
        invoke_candidate(candidate, malformed)
    assert not called


def test_invalid_candidate_output_is_rejected(tmp_path):
    manifest, _ = _capture(tmp_path)
    case = load_routed_expert_case(manifest, checkpoint_root=tmp_path)
    with pytest.raises(ValueError, match="shape"):
        invoke_candidate(lambda *args: np.zeros(3), case)


def test_validate_case_rejects_nonfinite_scores(tmp_path):
    manifest, _ = _capture(tmp_path)
    case = load_routed_expert_case(manifest, checkpoint_root=tmp_path)
    scores = case.routing_scores.copy()
    scores[0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        validate_case(replace(case, routing_scores=scores))
