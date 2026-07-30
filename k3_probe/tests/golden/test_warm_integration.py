import hashlib

import pytest

from k3_probe.golden import storage
from k3_probe.golden.warm_integration import (
    WarmIntegrationError,
    candidate_submission_from_responses,
    trace_record_from_response,
)
from k3_probe.tests.test_golden_integration import _oracle_identity


def _hash(label):
    return hashlib.sha256(label.encode()).hexdigest()


def _response(ids):
    return {
        "ok": True,
        "result": {
            "input_token_ids": ids,
            "consumed_prefix_token_ids": ids,
            "reset_confirmed": True,
            "generated_steps": [
                {
                    "step": 0,
                    "token_id_in": ids[-1],
                    "token_id_out": 42,
                    "logits": {"dtype": "<f4", "shape": [4], "sha256": _hash("l")},
                    "final_hidden": {
                        "dtype": "<f4",
                        "shape": [4],
                        "sha256": _hash("h"),
                    },
                    "routes_sha256": _hash("r"),
                    "kda_state_root_sha256": _hash("k"),
                    "mla_state_root_sha256": _hash("m"),
                }
            ],
            "execution_sites": [
                {"layer": 1, "fill_count": 1, "compute_count": 1, "fallback_count": 0}
            ],
            "fallback_used": False,
        },
    }


def test_trace_adapter_rejects_prefix_claim_without_exact_consumption():
    response = _response([1, 2])
    response["result"]["consumed_prefix_token_ids"] = [1]
    with pytest.raises(WarmIntegrationError, match="consume"):
        trace_record_from_response("x", [1, 2], response)


def test_response_adapter_builds_attested_candidate_submission(tmp_path):
    response = _response([1, 2])
    trace = trace_record_from_response("x", [1, 2], response)
    suite = storage.create_golden_suite(
        tmp_path, oracle_manifest=_oracle_identity(), traces=[trace]
    )
    identity = {
        "candidate_commit": "b" * 40,
        "candidate_source_fingerprint": "1" * 64,
        "candidate_native_extension_sha256": "2" * 64,
        "candidate_loaded_modules_sha256": "3" * 64,
        "candidate_launch_sha256": "4" * 64,
        "candidate_git_dirty": False,
    }
    submission = candidate_submission_from_responses(
        golden_suite=suite,
        candidate_identity=identity,
        trace_responses={"x": response},
    )
    assert submission["candidate_identity"] == identity
    assert submission["fallback_used"] is False
    assert submission["traces"]["x"]["generated_steps"][0]["token_id_out"] == 42
