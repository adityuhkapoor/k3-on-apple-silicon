"""Cross-module contract tests for the golden trace verifier foundation."""

import hashlib

from k3_probe.golden import canonical, schema, storage, verifier


def _hash(label: str) -> str:
    return hashlib.sha256(label.encode()).hexdigest()


def _oracle_identity():
    return {
        "schema_version": 1,
        "reference_commit": "a" * 40,
        "production_source_fingerprint": _hash("source"),
        "checkpoint_fingerprint": _hash("checkpoint"),
        "checkpoint_shard_count": 96,
        "checkpoint_manifest_sha256": _hash("manifest"),
        "model_config_sha256": _hash("config"),
        "tokenizer_sha256": _hash("tokenizer"),
        "native_extension_sha256": _hash("native"),
        "trusted_digest_helper_sha256": _hash("helper"),
        "mlx_version": "0.32.0",
        "python_version": "3.12.13",
        "macos_version": "26.0",
        "hardware": "Apple Silicon",
        "decode_policy": "greedy",
    }


def _array(label: str):
    return {"dtype": "<f4", "shape": [1, 4], "sha256": _hash(label)}


def _trace():
    token_ids = [17, 23]
    return {
        "trace_id": "integration",
        "input_token_ids": token_ids,
        "input_token_ids_sha256": storage.hash_token_ids(token_ids),
        "reset_state": True,
        "generated_steps": [
            {
                "step": 0,
                "token_id_in": 23,
                "token_id_out": 42,
                "logits": _array("logits"),
                "final_hidden": _array("hidden"),
                "routes_sha256": _hash("routes"),
                "kda_state_root_sha256": _hash("kda"),
                "mla_state_root_sha256": _hash("mla"),
            }
        ],
    }


def test_storage_and_schema_share_token_digest_contract():
    token_ids = [17, 23]
    assert storage.hash_token_ids(token_ids) == canonical.canonical_int_sequence_digest(
        "input_token_ids", token_ids
    )
    assert schema.TraceRecord.from_dict(_trace()).input_token_ids == tuple(token_ids)


def test_published_suite_parses_and_verifies_across_modules(tmp_path):
    suite = storage.create_golden_suite(
        tmp_path, oracle_manifest=_oracle_identity(), traces=[_trace()]
    )
    schema.OracleManifest.from_dict(dict(suite.oracle_manifest))
    schema.TraceRecord.from_dict(dict(suite.traces["integration"]))

    identity = {
        field: suite.oracle_manifest[field] for field in storage.ORACLE_IDENTITY_FIELDS
    }
    submission = {
        "suite_root": suite.suite_root,
        "identity": identity,
        "fallback_used": False,
        "execution_sites": [
            {"layer": 0, "fill_count": 1, "compute_count": 1, "fallback_count": 0}
        ],
        "traces": {
            "integration": {
                "input_token_ids": [17, 23],
                "reset_confirmed": True,
                "generated_steps": [dict(suite.traces["integration"]["generated_steps"][0])],
            }
        },
    }
    outcome = verifier.verify_promotion(
        suite, submission, layer_policy={0: {"fill_count": 1, "compute_count": 1}}
    )
    assert outcome.passed
