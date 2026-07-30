"""Unit tests for golden.schema: strict versioned manifest/trace-record parsing.

Run with: pytest k3_probe/tests/golden/test_schema.py -q  (from the repo root)
"""

from __future__ import annotations

import pytest

from k3_probe.golden import canonical, schema


def _array_spec_dict(**overrides):
    base = {"dtype": "<f4", "shape": [3], "sha256": "a" * 64}
    base.update(overrides)
    return base


def _generated_step_dict(step=0, **overrides):
    base = {
        "step": step,
        "token_id_in": 10,
        "token_id_out": 20,
        "logits": _array_spec_dict(),
        "final_hidden": _array_spec_dict(shape=[8]),
        "routes_sha256": "b" * 64,
        "kda_state_root_sha256": "c" * 64,
        "mla_state_root_sha256": "d" * 64,
    }
    base.update(overrides)
    return base


def _trace_record_dict(trace_id="short-01", token_ids=(1, 2, 3), num_steps=2, **overrides):
    ids_hash = canonical.canonical_int_sequence_digest("input_token_ids", tuple(token_ids))
    base = {
        "trace_id": trace_id,
        "input_token_ids": list(token_ids),
        "input_token_ids_sha256": ids_hash,
        "reset_state": True,
        "generated_steps": [_generated_step_dict(step=i) for i in range(num_steps)],
    }
    base.update(overrides)
    return base


def _trace_suite_dict(traces=None, **overrides):
    if traces is None:
        traces = [_trace_record_dict()]
    base = {"schema_version": 1, "traces": traces}
    base.update(overrides)
    return base


def _oracle_manifest_dict(**overrides):
    base = {
        "schema_version": 1,
        "reference_commit": "a" * 40,
        "production_source_fingerprint": "a" * 64,
        "checkpoint_fingerprint": "a" * 64,
        "checkpoint_shard_count": 96,
        "checkpoint_manifest_sha256": "a" * 64,
        "model_config_sha256": "a" * 64,
        "tokenizer_sha256": "a" * 64,
        "native_extension_sha256": "a" * 64,
        "trusted_digest_helper_sha256": "a" * 64,
        "mlx_version": "0.20.0",
        "python_version": "3.12.13",
        "macos_version": "15.0",
        "hardware": "Apple M5 Max",
        "decode_policy": "greedy",
        "trace_suite_root": "a" * 64,
    }
    base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# ArraySpec
# ---------------------------------------------------------------------------


def test_array_spec_valid_round_trip():
    spec = schema.ArraySpec.from_dict(_array_spec_dict(), context="ArraySpec")
    assert spec.dtype == "<f4"
    assert spec.shape == (3,)
    assert spec.sha256 == "a" * 64


def test_array_spec_rejects_unknown_field():
    data = _array_spec_dict(extra="nope")
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


@pytest.mark.parametrize("key", ["dtype", "shape", "sha256"])
def test_array_spec_rejects_missing_field(key):
    data = _array_spec_dict()
    del data[key]
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


@pytest.mark.parametrize("key", ["dtype", "shape", "sha256"])
def test_array_spec_rejects_null_field(key):
    data = _array_spec_dict()
    data[key] = None
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_ambiguous_native_dtype_string():
    data = _array_spec_dict(dtype="float32")
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_object_dtype_string():
    data = _array_spec_dict(dtype="object")
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_big_endian_dtype_string():
    data = _array_spec_dict(dtype=">f4")
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_unparseable_dtype_string():
    data = _array_spec_dict(dtype="not-a-real-dtype")
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_negative_shape_dimension():
    data = _array_spec_dict(shape=[3, -1])
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_bool_shape_dimension():
    data = _array_spec_dict(shape=[True, 3])
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


def test_array_spec_rejects_non_list_shape():
    data = _array_spec_dict(shape={"0": 3})
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


@pytest.mark.parametrize(
    "bad_hash",
    [
        "a" * 63,  # too short
        "a" * 65,  # too long
        "A" * 64,  # uppercase
        "z" * 64,  # non-hex char
    ],
)
def test_array_spec_rejects_malformed_sha256(bad_hash):
    data = _array_spec_dict(sha256=bad_hash)
    with pytest.raises(schema.SchemaError):
        schema.ArraySpec.from_dict(data, context="ArraySpec")


# ---------------------------------------------------------------------------
# GeneratedStep
# ---------------------------------------------------------------------------


def test_generated_step_valid_round_trip():
    step = schema.GeneratedStep.from_dict(_generated_step_dict(), context="GeneratedStep")
    assert step.step == 0
    assert step.token_id_in == 10
    assert step.token_id_out == 20
    assert isinstance(step.logits, schema.ArraySpec)
    assert isinstance(step.final_hidden, schema.ArraySpec)


def test_generated_step_rejects_unknown_field():
    data = _generated_step_dict(extra=1)
    with pytest.raises(schema.SchemaError):
        schema.GeneratedStep.from_dict(data, context="GeneratedStep")


@pytest.mark.parametrize(
    "key",
    [
        "step",
        "token_id_in",
        "token_id_out",
        "logits",
        "final_hidden",
        "routes_sha256",
        "kda_state_root_sha256",
        "mla_state_root_sha256",
    ],
)
def test_generated_step_rejects_missing_field(key):
    data = _generated_step_dict()
    del data[key]
    with pytest.raises(schema.SchemaError):
        schema.GeneratedStep.from_dict(data, context="GeneratedStep")


@pytest.mark.parametrize(
    "key",
    [
        "step",
        "token_id_in",
        "token_id_out",
        "logits",
        "final_hidden",
        "routes_sha256",
        "kda_state_root_sha256",
        "mla_state_root_sha256",
    ],
)
def test_generated_step_rejects_null_field(key):
    data = _generated_step_dict()
    data[key] = None
    with pytest.raises(schema.SchemaError):
        schema.GeneratedStep.from_dict(data, context="GeneratedStep")


@pytest.mark.parametrize("key", ["step", "token_id_in", "token_id_out"])
def test_generated_step_rejects_bool_where_int_required(key):
    data = _generated_step_dict()
    data[key] = True
    with pytest.raises(schema.SchemaError):
        schema.GeneratedStep.from_dict(data, context="GeneratedStep")


@pytest.mark.parametrize("key", ["step", "token_id_in", "token_id_out"])
def test_generated_step_rejects_negative_int(key):
    data = _generated_step_dict()
    data[key] = -1
    with pytest.raises(schema.SchemaError):
        schema.GeneratedStep.from_dict(data, context="GeneratedStep")


# ---------------------------------------------------------------------------
# TraceRecord
# ---------------------------------------------------------------------------


def test_trace_record_valid_round_trip():
    record = schema.TraceRecord.from_dict(_trace_record_dict())
    assert record.trace_id == "short-01"
    assert record.input_token_ids == (1, 2, 3)
    assert record.reset_state is True
    assert len(record.generated_steps) == 2
    assert [s.step for s in record.generated_steps] == [0, 1]


def test_trace_record_rejects_unknown_field():
    data = _trace_record_dict(extra="nope")
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


@pytest.mark.parametrize(
    "key",
    ["trace_id", "input_token_ids", "input_token_ids_sha256", "reset_state", "generated_steps"],
)
def test_trace_record_rejects_missing_field(key):
    data = _trace_record_dict()
    del data[key]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_input_token_ids_as_mapping():
    data = _trace_record_dict()
    data["input_token_ids"] = {"0": 1, "1": 2, "2": 3}
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_generated_steps_as_mapping():
    data = _trace_record_dict()
    data["generated_steps"] = {"0": _generated_step_dict(step=0)}
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_bool_token_id():
    data = _trace_record_dict(token_ids=(1, 2, 3))
    data["input_token_ids"] = [1, True, 3]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_negative_token_id():
    data = _trace_record_dict()
    data["input_token_ids"] = [1, -2, 3]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_empty_token_ids():
    data = _trace_record_dict()
    data["input_token_ids"] = []
    # The stored hash won't match an empty sequence either, but the emptiness
    # check must fire (fail closed) regardless of hash correctness.
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_tampered_token_ids_with_stale_hash():
    data = _trace_record_dict(token_ids=(1, 2, 3))
    # Mutate a token but leave the previously-computed hash in place.
    data["input_token_ids"] = [1, 2, 4]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_tampered_hash_with_correct_token_ids():
    data = _trace_record_dict(token_ids=(1, 2, 3))
    data["input_token_ids_sha256"] = "f" * 64
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_reset_state_false():
    data = _trace_record_dict(reset_state=False)
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_reset_state_non_bool():
    data = _trace_record_dict()
    data["reset_state"] = 1
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_empty_generated_steps():
    data = _trace_record_dict()
    data["generated_steps"] = []
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_duplicate_step_numbers():
    data = _trace_record_dict()
    data["generated_steps"] = [
        _generated_step_dict(step=0),
        _generated_step_dict(step=0),
    ]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_reordered_steps():
    data = _trace_record_dict()
    data["generated_steps"] = [
        _generated_step_dict(step=1),
        _generated_step_dict(step=0),
    ]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


def test_trace_record_rejects_gapped_steps():
    data = _trace_record_dict()
    data["generated_steps"] = [
        _generated_step_dict(step=0),
        _generated_step_dict(step=2),
    ]
    with pytest.raises(schema.SchemaError):
        schema.TraceRecord.from_dict(data)


# ---------------------------------------------------------------------------
# TraceSuiteManifest
# ---------------------------------------------------------------------------


def test_trace_suite_valid_round_trip():
    suite = schema.TraceSuiteManifest.from_dict(
        _trace_suite_dict(
            traces=[
                _trace_record_dict(trace_id="a"),
                _trace_record_dict(trace_id="b"),
            ]
        )
    )
    assert suite.schema_version == 1
    assert [t.trace_id for t in suite.traces] == ["a", "b"]


def test_trace_suite_rejects_unknown_schema_version():
    data = _trace_suite_dict(schema_version=2)
    with pytest.raises(schema.SchemaError):
        schema.TraceSuiteManifest.from_dict(data)


def test_trace_suite_rejects_duplicate_trace_id():
    data = _trace_suite_dict(
        traces=[_trace_record_dict(trace_id="dup"), _trace_record_dict(trace_id="dup")]
    )
    with pytest.raises(schema.SchemaError):
        schema.TraceSuiteManifest.from_dict(data)


def test_trace_suite_rejects_empty_traces():
    data = _trace_suite_dict(traces=[])
    with pytest.raises(schema.SchemaError):
        schema.TraceSuiteManifest.from_dict(data)


def test_trace_suite_rejects_traces_as_mapping():
    data = _trace_suite_dict()
    data["traces"] = {"a": _trace_record_dict(trace_id="a")}
    with pytest.raises(schema.SchemaError):
        schema.TraceSuiteManifest.from_dict(data)


def test_trace_suite_rejects_unknown_field():
    data = _trace_suite_dict(extra="nope")
    with pytest.raises(schema.SchemaError):
        schema.TraceSuiteManifest.from_dict(data)


# ---------------------------------------------------------------------------
# OracleManifest
# ---------------------------------------------------------------------------


def test_oracle_manifest_valid_round_trip():
    manifest = schema.OracleManifest.from_dict(_oracle_manifest_dict())
    assert manifest.schema_version == 1
    assert manifest.reference_commit == "a" * 40
    assert manifest.checkpoint_shard_count == 96
    assert manifest.decode_policy == "greedy"


def test_oracle_manifest_rejects_unknown_field():
    data = _oracle_manifest_dict(extra="nope")
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


@pytest.mark.parametrize("key", list(_oracle_manifest_dict().keys()))
def test_oracle_manifest_rejects_missing_field(key):
    data = _oracle_manifest_dict()
    del data[key]
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


@pytest.mark.parametrize("key", list(_oracle_manifest_dict().keys()))
def test_oracle_manifest_rejects_null_field(key):
    data = _oracle_manifest_dict()
    data[key] = None
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_rejects_unknown_schema_version():
    data = _oracle_manifest_dict(schema_version=999)
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


@pytest.mark.parametrize(
    "bad_commit",
    ["a" * 39, "a" * 41, "A" * 40, "g" * 40],
)
def test_oracle_manifest_rejects_malformed_reference_commit(bad_commit):
    data = _oracle_manifest_dict(reference_commit=bad_commit)
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_rejects_unsupported_decode_policy():
    data = _oracle_manifest_dict(decode_policy="sampling")
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_rejects_zero_checkpoint_shard_count():
    data = _oracle_manifest_dict(checkpoint_shard_count=0)
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_rejects_negative_checkpoint_shard_count():
    data = _oracle_manifest_dict(checkpoint_shard_count=-5)
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_rejects_bool_checkpoint_shard_count():
    data = _oracle_manifest_dict(checkpoint_shard_count=True)
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_rejects_malformed_hex_digest_field():
    data = _oracle_manifest_dict(checkpoint_fingerprint="not-hex" * 8)
    with pytest.raises(schema.SchemaError):
        schema.OracleManifest.from_dict(data)


def test_oracle_manifest_is_a_frozen_dataclass():
    manifest = schema.OracleManifest.from_dict(_oracle_manifest_dict())
    with pytest.raises(Exception):
        manifest.schema_version = 2


# ---------------------------------------------------------------------------
# Deep copy sanity: mutating the input dict after parsing must not affect the
# already-constructed dataclass (values are copied into immutable tuples).
# ---------------------------------------------------------------------------


def test_trace_record_is_independent_of_source_dict_mutation():
    data = _trace_record_dict()
    record = schema.TraceRecord.from_dict(data)
    original_ids = record.input_token_ids
    data["input_token_ids"].append(999)
    assert record.input_token_ids == original_ids
