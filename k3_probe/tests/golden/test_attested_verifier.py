import copy

from k3_probe.golden import verifier
from k3_probe.tests.test_golden_integration import (
    _oracle_identity,
    _trace,
)
from k3_probe.golden import storage


def _candidate_identity():
    return {
        "candidate_commit": "b" * 40,
        "candidate_source_fingerprint": "1" * 64,
        "candidate_native_extension_sha256": "2" * 64,
        "candidate_loaded_modules_sha256": "3" * 64,
        "candidate_launch_sha256": "4" * 64,
        "candidate_git_dirty": False,
    }


def _submission(suite):
    step = dict(suite.traces["integration"]["generated_steps"][0])
    return {
        "suite_root": suite.suite_root,
        "identity": {
            field: suite.oracle_manifest[field]
            for field in storage.ORACLE_IDENTITY_FIELDS
        },
        "candidate_identity": _candidate_identity(),
        "fallback_used": False,
        "execution_sites": [
            {"layer": 0, "fill_count": 1, "compute_count": 1, "fallback_count": 0}
        ],
        "traces": {
            "integration": {
                "input_token_ids": [17, 23],
                "reset_confirmed": True,
                "generated_steps": [step],
            }
        },
    }


def test_modified_candidate_identity_can_pass_without_claiming_oracle_source(tmp_path):
    suite = storage.create_golden_suite(
        tmp_path, oracle_manifest=_oracle_identity(), traces=[_trace()]
    )
    outcome = verifier.verify_attested(
        suite,
        _submission(suite),
        expected_candidate_identity=_candidate_identity(),
        required_trace_ids=("integration",),
        steps_per_trace={"integration": 1},
        check_recurrent_state=True,
        layer_policy={0: {"fill_count": 1, "compute_count": 1}},
    )
    assert outcome.passed


def test_candidate_cannot_echo_a_different_source_identity(tmp_path):
    suite = storage.create_golden_suite(
        tmp_path, oracle_manifest=_oracle_identity(), traces=[_trace()]
    )
    submission = _submission(suite)
    submission["candidate_identity"]["candidate_source_fingerprint"] = "9" * 64
    outcome = verifier.verify_attested(
        suite,
        submission,
        expected_candidate_identity=_candidate_identity(),
        required_trace_ids=("integration",),
        steps_per_trace={"integration": 1},
        check_recurrent_state=True,
        layer_policy={0: {"fill_count": 1, "compute_count": 1}},
    )
    assert not outcome.passed
    assert outcome.failure.component == "candidate_identity.candidate_source_fingerprint"
