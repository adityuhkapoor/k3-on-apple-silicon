import copy
import hashlib
import json

import pytest

from k3_probe.golden import storage, verifier


def _digest(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


def _digest_field(seed: str, shape=(4,)):
    return {"dtype": "<f4", "shape": list(shape), "sha256": _digest(seed)}


def _step(trace_id: str, index: int):
    tag = f"{trace_id}-{index}"
    return {
        "step": index,
        "token_id_in": index,
        "token_id_out": index + 1,
        "logits": _digest_field(f"logits-{tag}"),
        "final_hidden": _digest_field(f"hidden-{tag}"),
        "routes_sha256": _digest(f"routes-{tag}"),
        "kda_state_root_sha256": _digest(f"kda-{tag}"),
        "mla_state_root_sha256": _digest(f"mla-{tag}"),
    }


def _trace(trace_id: str, token_ids, step_count: int):
    ids = list(token_ids)
    return {
        "trace_id": trace_id,
        "input_token_ids": ids,
        "input_token_ids_sha256": storage.hash_token_ids(ids),
        "reset_state": True,
        "generated_steps": [_step(trace_id, i) for i in range(step_count)],
    }


def _oracle_manifest(**overrides):
    manifest = {
        "schema_version": storage.SCHEMA_VERSION,
        "reference_commit": "a" * 40,
        "production_source_fingerprint": _digest("source"),
        "checkpoint_fingerprint": _digest("checkpoint"),
        "checkpoint_shard_count": 96,
        "checkpoint_manifest_sha256": _digest("manifest"),
        "model_config_sha256": _digest("config"),
        "tokenizer_sha256": _digest("tokenizer"),
        "native_extension_sha256": _digest("native"),
        "trusted_digest_helper_sha256": _digest("helper"),
        "mlx_version": "0.21.0",
        "python_version": "3.12.13",
        "macos_version": "15.1",
        "hardware": "Apple M5 Max",
        "decode_policy": "greedy",
    }
    manifest.update(overrides)
    return manifest


LAYER_COUNT = 3
LAYER_POLICY = {
    layer: {"fill_count": 10 + layer, "compute_count": 5 + layer} for layer in range(LAYER_COUNT)
}


def _execution_sites():
    return [
        {
            "layer": layer,
            "fill_count": expected["fill_count"],
            "compute_count": expected["compute_count"],
            "fallback_count": 0,
        }
        for layer, expected in LAYER_POLICY.items()
    ]


def _identity_from_manifest(manifest):
    return {field: manifest[field] for field in storage.ORACLE_IDENTITY_FIELDS}


def _trace_submission(golden_trace, step_count):
    return {
        "input_token_ids": list(golden_trace["input_token_ids"]),
        "reset_confirmed": True,
        "generated_steps": copy.deepcopy(list(golden_trace["generated_steps"][:step_count])),
    }


def _valid_submission(golden, trace_ids, steps_per_trace):
    return {
        "suite_root": golden.suite_root,
        "identity": _identity_from_manifest(golden.oracle_manifest),
        "fallback_used": False,
        "execution_sites": _execution_sites(),
        "traces": {tid: _trace_submission(golden.traces[tid], steps_per_trace[tid]) for tid in trace_ids},
    }


def _assert_fails(outcome, *, component=None):
    assert not outcome.passed
    assert outcome.failure is not None
    if component is not None:
        assert outcome.failure.component == component
    public = outcome.public_view()
    assert set(public) == {"passed", "trace_id", "step", "component", "reason"}
    assert "expected" not in public
    assert "actual" not in public


@pytest.fixture()
def golden(tmp_path):
    manifest = _oracle_manifest()
    traces = [
        _trace("public-1", (1, 2, 3), 4),
        _trace("public-2", (4, 5), 4),
        _trace("held-out", (6, 7, 8, 9), 4),
    ]
    return storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=traces)


@pytest.fixture()
def promotion_submission(golden):
    trace_ids = tuple(sorted(golden.traces))
    steps = {tid: len(golden.traces[tid]["generated_steps"]) for tid in trace_ids}
    submission = _valid_submission(golden, trace_ids, steps)
    return submission, trace_ids, steps


# --- happy paths --------------------------------------------------------------


def test_promotion_happy_path(golden, promotion_submission):
    submission, *_ = promotion_submission
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    assert outcome.passed
    assert outcome.failure is None
    assert outcome.public_view() == {"passed": True}


def test_fast_happy_path(golden):
    submission = _valid_submission(golden, ("public-1", "public-2"), {"public-1": 3, "public-2": 3})
    outcome = verifier.verify_fast(
        golden, submission, fast_trace_ids=("public-1", "public-2"), layer_policy=LAYER_POLICY
    )
    assert outcome.passed


def test_fast_tier_ignores_recurrent_state_value(golden):
    submission = _valid_submission(golden, ("public-1", "public-2"), {"public-1": 3, "public-2": 3})
    submission["traces"]["public-1"]["generated_steps"][0]["kda_state_root_sha256"] = None
    outcome = verifier.verify_fast(
        golden, submission, fast_trace_ids=("public-1", "public-2"), layer_policy=LAYER_POLICY
    )
    assert outcome.passed


# --- mutation matrix: token / logit / hidden / route / state ------------------


def test_token_out_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0]["token_id_out"] = 999
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="token_id_out")


def test_token_in_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0]["token_id_in"] = 999
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="token_id_in")


def test_logits_sha256_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0]["logits"]["sha256"] = _digest("wrong")
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="logits.sha256")


def test_logits_dtype_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0]["logits"]["dtype"] = "float16"
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="logits.dtype")


def test_final_hidden_shape_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0]["final_hidden"]["shape"] = [1, 1, 1]
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="final_hidden.shape")


def test_final_hidden_sha256_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0]["final_hidden"]["sha256"] = _digest("wrong")
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="final_hidden.sha256")


@pytest.mark.parametrize("field", ["routes_sha256", "kda_state_root_sha256", "mla_state_root_sha256"])
def test_hash_root_mismatch_rejected(golden, promotion_submission, field):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0][field] = _digest("wrong")
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component=field)


# --- mutation matrix: missing / null values ------------------------------------


@pytest.mark.parametrize("field", ["routes_sha256", "kda_state_root_sha256", "mla_state_root_sha256"])
def test_hash_root_null_rejected(golden, promotion_submission, field):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][0][field] = None
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component=field)


def test_identity_missing_field_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    del submission["identity"]["hardware"]
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="identity")


def test_identity_null_field_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["identity"]["hardware"] = None
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="identity")


def test_identity_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["identity"]["hardware"] = "Apple M1"
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="identity")
    assert "expected" in outcome.trusted_diagnostics
    assert "actual" in outcome.trusted_diagnostics


def test_submission_missing_top_level_field_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    del submission["execution_sites"]
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="submission")


def test_submission_extra_top_level_field_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["unexpected"] = True
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="submission")


def test_submission_not_a_mapping_rejected(golden):
    outcome = verifier.verify_promotion(golden, "not-a-mapping", layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="submission")


def test_promotion_rejects_missing_trace(golden, promotion_submission):
    submission, *_ = promotion_submission
    del submission["traces"]["held-out"]
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="traces")


def test_fast_rejects_extra_trace_beyond_required_set(golden):
    submission = _valid_submission(
        golden, ("public-1", "public-2", "held-out"), {"public-1": 3, "public-2": 3, "held-out": 3}
    )
    outcome = verifier.verify_fast(
        golden, submission, fast_trace_ids=("public-1", "public-2"), layer_policy=LAYER_POLICY
    )
    _assert_fails(outcome, component="traces")


def test_wrong_generated_step_count_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"].pop()
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="generated_steps")


def test_step_index_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["generated_steps"][1]["step"] = 99
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="step")


def test_reset_not_confirmed_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["reset_confirmed"] = False
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="reset_confirmed")


def test_input_token_ids_mismatch_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["public-1"]["input_token_ids"] = [9, 9, 9]
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="input_token_ids")


# --- mutation matrix: stale suite root -----------------------------------------


def test_stale_suite_root_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["suite_root"] = "0" * 64
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="suite_root")


# --- mutation matrix: fallback --------------------------------------------------


def test_fallback_used_true_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["fallback_used"] = True
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="fallback")


def test_fallback_used_non_boolean_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["fallback_used"] = 0
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="fallback")


# --- mutation matrix: echoed/incomplete execution-site telemetry --------------


def test_execution_sites_wrong_length_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"].pop()
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="execution_sites")


def test_execution_sites_out_of_range_layer_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"][0]["layer"] = 99
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="execution_sites")


def test_execution_sites_nonzero_fallback_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"][0]["fallback_count"] = 1
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="execution_sites")


def test_promotion_allows_topology_count_changes(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"][0]["fill_count"] += 1
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    assert outcome.passed


def test_diagnostic_verify_can_still_enforce_topology_counts(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"][0]["fill_count"] += 1
    outcome = verifier.verify(
        golden, submission, required_trace_ids=tuple(sorted(golden.traces)),
        steps_per_trace={tid: 4 for tid in golden.traces},
        check_recurrent_state=True, layer_policy=LAYER_POLICY,
        enforce_execution_counts=True,
    )
    _assert_fails(outcome, component="execution_sites")


def test_execution_sites_null_count_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"][0]["compute_count"] = None
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="execution_sites")


def test_execution_sites_missing_record_field_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    del submission["execution_sites"][0]["fallback_count"]
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="execution_sites")


# --- mutation matrix: duplicate layers ------------------------------------------


def test_execution_sites_duplicate_layer_rejected(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["execution_sites"][2]["layer"] = 0
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    _assert_fails(outcome, component="execution_sites")
    assert "duplicate" in outcome.failure.reason


def test_load_submission_json_rejects_duplicate_top_level_key():
    with pytest.raises(verifier.GoldenVerificationError, match="duplicate"):
        verifier.load_submission_json('{"a": 1, "a": 2}')


def test_load_submission_json_rejects_duplicate_nested_key():
    with pytest.raises(verifier.GoldenVerificationError, match="duplicate"):
        verifier.load_submission_json('{"a": {"b": 1, "b": 2}}')


def test_load_submission_json_rejects_duplicate_layer_records():
    text = json.dumps(
        [
            {"layer": 0, "fill_count": 1, "compute_count": 1, "fallback_count": 0},
            {"layer": 0, "fill_count": 1, "compute_count": 1, "fallback_count": 0},
        ]
    )
    # No duplicate object keys here (distinct list entries) -- parses fine; the
    # semantic duplicate-layer rejection is exercised via verify() above.
    assert len(verifier.load_submission_json(text)) == 2


def test_load_submission_json_round_trips_plain_object():
    document = {"a": 1, "b": {"c": 2}}
    assert verifier.load_submission_json(json.dumps(document)) == document


def test_load_submission_json_rejects_malformed_json():
    with pytest.raises(verifier.GoldenVerificationError, match="malformed"):
        verifier.load_submission_json("{not json")


# --- held-out confidentiality ---------------------------------------------------


def test_held_out_trace_failure_hides_expected_digest_from_public_view(golden, promotion_submission):
    submission, *_ = promotion_submission
    submission["traces"]["held-out"]["generated_steps"][1]["routes_sha256"] = _digest("wrong")
    outcome = verifier.verify_promotion(golden, submission, layer_policy=LAYER_POLICY)
    assert not outcome.passed
    assert outcome.failure.trace_id == "held-out"
    assert outcome.failure.step == 1
    public = outcome.public_view()
    assert "expected" not in public
    assert "actual" not in public
    golden_digest = golden.traces["held-out"]["generated_steps"][1]["routes_sha256"]
    assert golden_digest not in json.dumps(public)
    assert outcome.trusted_diagnostics["expected"] == golden_digest


# --- reproducibility -------------------------------------------------------------


def test_verify_reproducible_passes_when_both_runs_match(golden, promotion_submission):
    submission, trace_ids, steps = promotion_submission
    submission_b = copy.deepcopy(submission)
    outcome = verifier.verify_reproducible(
        golden,
        submission,
        submission_b,
        required_trace_ids=trace_ids,
        steps_per_trace=steps,
        check_recurrent_state=True,
        layer_policy=LAYER_POLICY,
    )
    assert outcome.passed


def test_verify_reproducible_fails_if_first_run_fails(golden, promotion_submission):
    submission, trace_ids, steps = promotion_submission
    bad = copy.deepcopy(submission)
    bad["fallback_used"] = True
    outcome = verifier.verify_reproducible(
        golden,
        bad,
        submission,
        required_trace_ids=trace_ids,
        steps_per_trace=steps,
        check_recurrent_state=True,
        layer_policy=LAYER_POLICY,
    )
    _assert_fails(outcome, component="fallback")


def test_verify_reproducible_fails_if_second_run_fails(golden, promotion_submission):
    submission, trace_ids, steps = promotion_submission
    bad = copy.deepcopy(submission)
    bad["traces"]["public-1"]["generated_steps"][0]["routes_sha256"] = _digest("wrong")
    outcome = verifier.verify_reproducible(
        golden,
        submission,
        bad,
        required_trace_ids=trace_ids,
        steps_per_trace=steps,
        check_recurrent_state=True,
        layer_policy=LAYER_POLICY,
    )
    _assert_fails(outcome, component="routes_sha256")


def test_candidate_result_root_detects_differences():
    a = {"x": 1, "y": [1, 2, 3]}
    b = {"x": 1, "y": [1, 2, 4]}
    assert verifier.candidate_result_root(a) == verifier.candidate_result_root(dict(a))
    assert verifier.candidate_result_root(a) != verifier.candidate_result_root(b)


# --- trusted-caller-side malformed input raises, not fails ---------------------


class _FakeSuite:
    pass


def test_verify_raises_for_invalid_golden_suite_object():
    with pytest.raises(verifier.GoldenVerificationError, match="suite_root/oracle_manifest/traces"):
        verifier.verify(
            _FakeSuite(),
            {},
            required_trace_ids=("a",),
            steps_per_trace={"a": 1},
            check_recurrent_state=False,
            layer_policy=LAYER_POLICY,
        )


def test_verify_raises_for_duplicate_required_trace_ids(golden):
    with pytest.raises(verifier.GoldenVerificationError, match="duplicate"):
        verifier.verify(
            golden,
            {},
            required_trace_ids=("public-1", "public-1"),
            steps_per_trace={"public-1": 1},
            check_recurrent_state=False,
            layer_policy=LAYER_POLICY,
        )


def test_verify_raises_for_empty_layer_policy(golden):
    with pytest.raises(verifier.GoldenVerificationError, match="layer_policy"):
        verifier.verify(
            golden,
            {},
            required_trace_ids=("public-1",),
            steps_per_trace={"public-1": 1},
            check_recurrent_state=False,
            layer_policy={},
        )


def test_verify_raises_for_non_contiguous_layer_policy(golden):
    policy = {0: {"fill_count": 1, "compute_count": 1}, 2: {"fill_count": 1, "compute_count": 1}}
    with pytest.raises(verifier.GoldenVerificationError, match="contiguously"):
        verifier.verify(
            golden,
            {},
            required_trace_ids=("public-1",),
            steps_per_trace={"public-1": 1},
            check_recurrent_state=False,
            layer_policy=policy,
        )


def test_verify_raises_when_steps_per_trace_exceeds_golden(golden):
    with pytest.raises(verifier.GoldenVerificationError, match="exceeds"):
        verifier.verify(
            golden,
            {},
            required_trace_ids=("public-1",),
            steps_per_trace={"public-1": 999},
            check_recurrent_state=False,
            layer_policy=LAYER_POLICY,
        )


def test_verify_raises_for_unknown_required_trace(golden):
    with pytest.raises(verifier.GoldenVerificationError, match="unknown trace"):
        verifier.verify(
            golden,
            {},
            required_trace_ids=("does-not-exist",),
            steps_per_trace={"does-not-exist": 1},
            check_recurrent_state=False,
            layer_policy=LAYER_POLICY,
        )
