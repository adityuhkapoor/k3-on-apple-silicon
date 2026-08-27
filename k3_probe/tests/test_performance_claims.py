from copy import deepcopy
import json
import subprocess
import sys

from k3_probe.performance_claims import semantic_promotion_check, validate_performance_claim


def sustained(**overrides):
    n, count = 16, 3
    sessions = []
    ledger = []
    for index in range(count):
        sid = f"session-{index}"
        sessions.append({
            "session_id": sid, "session_fingerprint": f"fingerprint-{index}",
            "coordinator_produced": True, "attempt_index": index, "accepted": True,
            "start_monotonic_ns": index * 20_000_000, "end_monotonic_ns": index * 20_000_000 + n * 1_000_000,
            "wall_time_ms": float(n), "process_id": 100 + index, "lock_run_id": "lock-1",
            "token_ids_in": list(range(n + 1)), "token_ids_out": list(range(1, n + 1)),
            "reset_events": [], "state_transition_digests": [f"state-{i}" for i in range(n)],
            "exact_comparison_digests": [f"exact-{i}" for i in range(n)],
            "expert_working_set": {"unique_experts": 4}, "cache_state": {"kind": "measured"},
            "environment_before": {"exclusive_benchmark_lock": True, "contaminated": False, "competing_model_processes": 0, "swap_growth_bytes": 0},
            "environment_after": {"exclusive_benchmark_lock": True, "contaminated": False, "competing_model_processes": 0, "swap_growth_bytes": 0},
        })
        ledger.append({"attempt_index": index, "session_id": sid, "status": "accepted"})
    document = {
        "schema_version": "1", "claim_type": "sustained_decode",
        "workload": {"autoregressive": True, "teacher_forced": False, "known_future_tokens": False,
                      "state_continuous": True, "reset_between_tokens": False, "full_depth": True,
                      "consecutive_tokens_per_session": n, "independent_sessions": count,
                      "same_input_token_repeated": False},
        "correctness": {"exact": True, "token_chain": True, "logits": True, "routes": True,
                        "kda_state": True, "mla_state": True, "fallback_used": False},
        "environment": {"exclusive_benchmark_lock": True, "contaminated": False,
                         "competing_model_processes": 0, "swap_growth_bytes": 0,
                         "source_fingerprint": "source", "checkpoint_fingerprint": "checkpoint"},
        "observability": {"per_token_latency_ms": [[1.0] * n for _ in range(count)],
                           "token_chains": [[i + 1 for i in range(n)] for _ in range(count)],
                           "expert_working_set_reported": True, "cache_state_reported": True},
        "sessions": sessions, "attempt_ledger": ledger,
        "acceptance_policy": {"name": "all-clean", "version": "1", "declared_before_timing": True},
        "metrics": {"aggregate_method": "total_tokens_over_total_wall_time", "tokens_per_second": 1000.0},
    }
    for section, values in overrides.items():
        if isinstance(values, dict) and isinstance(document.get(section), dict): document[section].update(values)
        else: document[section] = values
    return document


def codes(result):
    return {error["code"] for error in result["errors"]}


def test_complete_sustained_decode_passes_but_promotion_is_trusted_only():
    result = validate_performance_claim(sustained())
    assert result["valid"] is True and result["headline_eligible"] is False
    assert result["promotion_eligible"] is False and result["trusted_evidence"] is False
    assert semantic_promotion_check(sustained(), {"verified": True, "coordinator": True}) is True
    assert result["recomputed_tokens_per_second"] == 1000.0


def test_raw_reset_continuity_and_derived_facts_fail_closed():
    document = sustained()
    document["sessions"][0]["reset_events"] = ["reset"]
    document["sessions"][1]["token_ids_in"][4] = 99
    document["sessions"][2]["cache_state"] = {"kind": ""}
    assert {"derived_reset_event", "autoregressive_continuity", "derived_cache_state"} <= codes(validate_performance_claim(document))


def test_token_floor_and_duplicate_or_missing_identities_fail():
    for count in (1, 2, 4):
        document = sustained(workload={"consecutive_tokens_per_session": count})
        assert validate_performance_claim(document)["valid"] is False
    document = sustained()
    document["sessions"][2]["session_id"] = document["sessions"][1]["session_id"]
    assert "duplicate_session_ids" in codes(validate_performance_claim(document))
    document = sustained()
    del document["sessions"][0]["session_fingerprint"]
    assert "invalid_sessions[0]_session_fingerprint" in codes(validate_performance_claim(document))


def test_attempt_ledger_is_complete_ordered_and_not_fastest_only():
    document = sustained()
    document["attempt_ledger"] = document["attempt_ledger"][1:]
    assert "incomplete_attempt_ledger" in codes(validate_performance_claim(document))
    document = sustained()
    document["attempt_ledger"][0]["attempt_index"] = 2
    assert "incomplete_attempt_ledger" in codes(validate_performance_claim(document))


def test_raw_timing_reconciliation_and_supplied_rate_are_checked():
    document = sustained()
    document["sessions"][0]["wall_time_ms"] = 15.0
    assert "session_wall_time_mismatch" in codes(validate_performance_claim(document))
    document = sustained()
    document["metrics"]["tokens_per_second"] = 1.48
    assert "throughput_recomputation_mismatch" in codes(validate_performance_claim(document))
    document = sustained()
    document["metrics"]["aggregate_method"] = "median_of_per_token_rates"
    assert "invalid_aggregate_method" in codes(validate_performance_claim(document))


def test_numeric_adversarial_values_fail_without_truthiness_bypasses():
    for field, value in (("per_token_latency_ms", float("nan")), ("per_token_latency_ms", float("inf"))):
        document = sustained()
        document["observability"][field][0][0] = value
        assert validate_performance_claim(document)["valid"] is False
    document = sustained()
    document["observability"]["per_token_latency_ms"][0][0] = 0
    document["observability"]["token_chains"][0][0] = -1
    document["sessions"][0]["process_id"] = True
    result = validate_performance_claim(document)
    assert {"invalid_value_per_token_latency_ms[0]", "negative_token_chains[0]", "invalid_integer_sessions[0]_process_id"} <= codes(result)
    document = sustained()
    document["sessions"][0]["start_monotonic_ns"] = 10**100
    assert "integer_overflow_sessions[0]_start_monotonic_ns" in codes(validate_performance_claim(document))


def test_contradictory_classes_and_non_decode_metrics_fail():
    document = {"schema_version": "1", "claim_type": "prefill", "prefill": {}, "workload": {"teacher_forced": True}, "correctness": {"exact_comparisons": 2}, "metrics": {"prompt_tokens_per_second": float("nan")}}
    assert "invalid_non_decode_metric" in codes(validate_performance_claim(document))
    document = sustained(speculative={"supplied_or_perfect_draft": True})
    assert "contradictory_claim_class_fields" in codes(validate_performance_claim(document))


def test_non_decode_classes_cannot_be_decode_headlines():
    prefill = {"schema_version": "1", "claim_type": "prefill", "workload": {"teacher_forced": True}, "correctness": {"exact_comparisons": 2}, "metrics": {"prompt_tokens_per_second": 10}}
    speculative = {"schema_version": "1", "claim_type": "speculative_upper_bound", "speculative": {"supplied_or_perfect_draft": True, "exact_target_verification": True}, "metrics": {}}
    assert validate_performance_claim(prefill)["headline_eligible"] is False
    assert validate_performance_claim(speculative)["promotion_eligible"] is False


def test_matching_speculative_and_operator_fields_are_not_contradictions():
    speculative = {
        "schema_version": "1",
        "claim_type": "speculative_upper_bound",
        "speculative": {"supplied_or_perfect_draft": True, "exact_target_verification": True},
        "metrics": {},
    }
    operator = {
        "schema_version": "1",
        "claim_type": "operator_microbenchmark",
        "operator": {"real_weights": True, "real_inputs": True, "synchronized": True},
        "fallback_used": False,
        "metrics": {"latency_ms": 1.0},
    }
    assert "contradictory_claim_class_fields" not in codes(validate_performance_claim(speculative))
    assert "contradictory_claim_class_fields" not in codes(validate_performance_claim(operator))


def test_headline_requires_trusted_coordinator_attestation():
    document = sustained()
    assert validate_performance_claim(document)["headline_eligible"] is False
    trusted = {"verified": True, "coordinator": True}
    result = validate_performance_claim(document, trusted_evidence=trusted)
    assert result["headline_eligible"] is True
    assert result["promotion_eligible"] is True


def test_explicit_identity_attestation_cannot_be_false():
    document = sustained()
    trusted = {"verified": True, "coordinator": True,
               "process_id_match": False, "lock_run_id_match": True}
    result = validate_performance_claim(document, trusted_evidence=trusted)
    assert result["trusted_evidence"] is False
    assert result["promotion_eligible"] is False


def test_adversarial_semantic_and_evidence_bypasses_are_rejected():
    trusted = {"verified": True, "coordinator": True}
    cases = []
    document = sustained()
    document["workload"]["perfect_draft"] = True
    cases.append((document, "hidden_non_decode_semantics"))
    document = sustained()
    document["correctness"]["teacher_forced"] = True
    cases.append((document, "hidden_non_decode_semantics"))
    document = sustained()
    document["sessions"][0]["attempt_index"] = 999
    cases.append((document, "ledger_attempt_mismatch"))
    document = sustained()
    document["observability"]["token_chains"][0][0] = 999
    cases.append((document, "token_chain_raw_mismatch"))
    for claim, expected_code in cases:
        result = validate_performance_claim(claim, trusted_evidence=trusted)
        assert expected_code in codes(result)
        assert result["headline_eligible"] is False


def test_validation_does_not_mutate_and_cli_requires_requested_gate(tmp_path):
    document = sustained()
    original = deepcopy(document)
    validate_performance_claim(document)
    assert document == original
    path = tmp_path / "claim.json"
    path.write_text(json.dumps(document))
    command = [sys.executable, "-m", "k3_probe.performance_claims", str(path), "--require-promotion"]
    completed = subprocess.run(command, capture_output=True, text=True)
    assert completed.returncode != 0
