import numpy as np

from k3_probe.experiments.correctness import check_case, output_hash


def case():
    output = np.array([3.0, 5.0], dtype=np.float32)
    return {
        "hidden_state": np.array([1.0, 2.0], dtype=np.float32),
        "expert_records": [], "expert_ids": [7, 2],
        "routing_scores": np.array([0.6, 0.4], dtype=np.float32),
        "reference_output": output,
    }


def test_exact_candidate_passes_and_hash_is_stable():
    def candidate(hidden, records, ids, scores):
        return {"output": np.array([3.0, 5.0], dtype=np.float32), "expert_ids": ids}
    result, _ = check_case(candidate, case())
    assert result.passed and result.exact and result.deterministic
    assert result.output_hash == output_hash(case()["reference_output"])


def test_fallback_and_wrong_order_fail_explicitly():
    def candidate(hidden, records, ids, scores):
        return {"output": np.array([3.0, 5.0], dtype=np.float32),
                "expert_ids": list(reversed(ids)), "fallback_used": True}
    result, _ = check_case(candidate, case())
    assert not result.passed
    assert result.fallback_used and not result.expert_order_ok


def test_wrong_dtype_and_nonfinite_fail():
    def candidate(hidden, records, ids, scores):
        return np.array([np.inf, 5.0])
    result, _ = check_case(candidate, case())
    assert not result.passed and not result.dtype_ok and not result.finite
