import hashlib
import json
import stat
from pathlib import Path

import pytest

from k3_probe.golden import storage


def _digest(seed: str) -> str:
    return hashlib.sha256(seed.encode()).hexdigest()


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


def _digest_field(seed: str, shape=(4,)):
    return {"dtype": "<f4", "shape": list(shape), "sha256": _digest(seed)}


def _step(index: int, seed: str = ""):
    tag = seed or str(index)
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


def _trace(trace_id: str = "trace-a", token_ids=(1, 2, 3), step_count: int = 2, **overrides):
    ids = list(token_ids)
    record = {
        "trace_id": trace_id,
        "input_token_ids": ids,
        "input_token_ids_sha256": storage.hash_token_ids(ids),
        "reset_state": True,
        "generated_steps": [_step(i, seed=f"{trace_id}-{i}") for i in range(step_count)],
    }
    record.update(overrides)
    return record


def _suite_kwargs(**trace_overrides):
    return dict(
        oracle_manifest=_oracle_manifest(),
        traces=[
            _trace("trace-a", (1, 2, 3), 2, **trace_overrides),
            _trace("trace-b", (4, 5), 3),
        ],
    )


# --- creation happy path -----------------------------------------------------


def test_create_and_load_round_trip(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    assert storage.is_sha256_hex(suite.suite_root)
    assert suite.suite_dir.exists()
    assert suite.oracle_manifest["trace_suite_root"] == suite.suite_root
    assert set(suite.traces) == {"trace-a", "trace-b"}

    loaded = storage.load_golden_suite(suite.suite_dir)
    assert loaded.suite_root == suite.suite_root
    assert loaded.oracle_manifest == suite.oracle_manifest
    assert dict(loaded.traces["trace-a"]) == dict(suite.traces["trace-a"])


def test_suite_root_is_deterministic_given_same_content(tmp_path):
    suite_a = storage.create_golden_suite(tmp_path / "a", **_suite_kwargs())
    suite_b = storage.create_golden_suite(tmp_path / "b", **_suite_kwargs())
    assert suite_a.suite_root == suite_b.suite_root


def test_suite_root_independent_of_trace_input_order(tmp_path):
    kwargs = _suite_kwargs()
    reordered = dict(kwargs)
    reordered["traces"] = list(reversed(kwargs["traces"]))
    suite_a = storage.create_golden_suite(tmp_path / "a", **kwargs)
    suite_b = storage.create_golden_suite(tmp_path / "b", **reordered)
    assert suite_a.suite_root == suite_b.suite_root


def test_directory_name_is_content_addressed(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    assert suite.suite_dir.name == suite.suite_root


def test_distinct_suites_get_distinct_directories(tmp_path):
    suite_one = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    distinct_kwargs = _suite_kwargs()
    distinct_kwargs["oracle_manifest"] = _oracle_manifest(hardware="Apple M2 Ultra")
    suite_two = storage.create_golden_suite(tmp_path, **distinct_kwargs)
    assert suite_one.suite_root != suite_two.suite_root
    assert suite_one.suite_dir != suite_two.suite_dir
    assert suite_one.suite_dir.exists() and suite_two.suite_dir.exists()


def test_permissions_are_restrictive(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    dir_mode = stat.S_IMODE(suite.suite_dir.stat().st_mode)
    assert dir_mode == 0o500
    manifest_path = suite.suite_dir / storage.SUITE_MANIFEST_NAME
    file_mode = stat.S_IMODE(manifest_path.stat().st_mode)
    assert file_mode == 0o400
    traces_dir = suite.suite_dir / storage.TRACES_DIR_NAME
    assert stat.S_IMODE(traces_dir.stat().st_mode) == 0o500
    for trace_file in traces_dir.iterdir():
        assert stat.S_IMODE(trace_file.stat().st_mode) == 0o400


# --- create-new-only / no overwrite ------------------------------------------


def test_create_never_overwrites_identical_suite(tmp_path):
    storage.create_golden_suite(tmp_path, **_suite_kwargs())
    with pytest.raises(storage.GoldenStorageError, match="already exists"):
        storage.create_golden_suite(tmp_path, **_suite_kwargs())


def test_create_never_overwrites_when_directory_pre_created(tmp_path):
    suite = storage.create_golden_suite(tmp_path / "a", **_suite_kwargs())
    target_root = tmp_path / "b"
    target_root.mkdir()
    (target_root / suite.suite_dir.name).mkdir()
    with pytest.raises(storage.GoldenStorageError, match="already exists"):
        storage.create_golden_suite(target_root, **_suite_kwargs())


def test_storage_module_exposes_no_update_api():
    assert not hasattr(storage, "update_golden_suite")
    assert not hasattr(storage, "overwrite_golden_suite")


# --- oracle manifest validation ----------------------------------------------


def test_manifest_missing_field_rejected(tmp_path):
    manifest = _oracle_manifest()
    del manifest["mlx_version"]
    with pytest.raises(storage.GoldenStorageError, match="invalid fields"):
        storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=[_trace()])


def test_manifest_extra_field_rejected(tmp_path):
    manifest = _oracle_manifest(unexpected_field="nope")
    with pytest.raises(storage.GoldenStorageError, match="invalid fields"):
        storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=[_trace()])


def test_manifest_caller_supplied_trace_suite_root_rejected(tmp_path):
    manifest = _oracle_manifest()
    manifest["trace_suite_root"] = _digest("spoofed")
    with pytest.raises(storage.GoldenStorageError, match="trace_suite_root"):
        storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=[_trace()])


def test_manifest_bad_schema_version_rejected(tmp_path):
    manifest = _oracle_manifest(schema_version=999)
    with pytest.raises(storage.GoldenStorageError, match="schema_version"):
        storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=[_trace()])


@pytest.mark.parametrize("field", list(storage._ORACLE_MANIFEST_HASH_FIELDS))
def test_manifest_malformed_hash_field_rejected(tmp_path, field):
    manifest = _oracle_manifest(**{field: "not-a-hash"})
    with pytest.raises(storage.GoldenStorageError, match=field):
        storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=[_trace()])


def test_manifest_non_positive_shard_count_rejected(tmp_path):
    manifest = _oracle_manifest(checkpoint_shard_count=0)
    with pytest.raises(storage.GoldenStorageError, match="checkpoint_shard_count"):
        storage.create_golden_suite(tmp_path, oracle_manifest=manifest, traces=[_trace()])


# --- trace record validation --------------------------------------------------


def test_empty_traces_rejected(tmp_path):
    with pytest.raises(storage.GoldenStorageError, match="non-empty"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[])


def test_duplicate_trace_id_rejected(tmp_path):
    traces = [_trace("dup"), _trace("dup")]
    with pytest.raises(storage.GoldenStorageError, match="duplicate trace_id"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=traces)


def test_trace_missing_field_rejected(tmp_path):
    record = _trace()
    del record["reset_state"]
    with pytest.raises(storage.GoldenStorageError, match="invalid fields"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_trace_extra_field_rejected(tmp_path):
    record = _trace()
    record["unexpected"] = True
    with pytest.raises(storage.GoldenStorageError, match="invalid fields"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_trace_id_must_be_non_empty_string(tmp_path):
    record = _trace(trace_id="")
    with pytest.raises(storage.GoldenStorageError, match="trace_id"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


@pytest.mark.parametrize(
    "trace_id",
    ["../escape", "a/b", "/etc/passwd", "a\\b", "trace id", "trace/../../x"],
)
def test_trace_id_rejects_path_unsafe_characters(tmp_path, trace_id):
    record = _trace(trace_id=trace_id)
    with pytest.raises(storage.GoldenStorageError, match="trace_id"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_reset_state_must_be_true(tmp_path):
    record = _trace()
    record["reset_state"] = False
    with pytest.raises(storage.GoldenStorageError, match="reset_state"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_input_token_ids_sha256_mismatch_rejected(tmp_path):
    record = _trace()
    record["input_token_ids_sha256"] = _digest("wrong")
    with pytest.raises(storage.GoldenStorageError, match="input_token_ids_sha256"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_negative_token_id_rejected(tmp_path):
    record = _trace()
    record["input_token_ids"] = [1, -2, 3]
    with pytest.raises(storage.GoldenStorageError, match="non-negative"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_bool_token_id_rejected(tmp_path):
    with pytest.raises(storage.GoldenStorageError, match="integers"):
        storage._validate_token_ids([1, True, 3])


def test_empty_generated_steps_rejected(tmp_path):
    record = _trace()
    record["generated_steps"] = []
    with pytest.raises(storage.GoldenStorageError, match="non-empty"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_step_index_must_match_position(tmp_path):
    record = _trace(step_count=2)
    record["generated_steps"][1]["step"] = 5
    with pytest.raises(storage.GoldenStorageError, match="step"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_step_missing_field_rejected(tmp_path):
    record = _trace()
    del record["generated_steps"][0]["routes_sha256"]
    with pytest.raises(storage.GoldenStorageError, match="invalid fields"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


@pytest.mark.parametrize("field", ["routes_sha256", "kda_state_root_sha256", "mla_state_root_sha256"])
def test_step_hash_root_null_rejected(tmp_path, field):
    record = _trace()
    record["generated_steps"][0][field] = None
    with pytest.raises(storage.GoldenStorageError, match=field):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_step_digest_missing_dtype_rejected(tmp_path):
    record = _trace()
    del record["generated_steps"][0]["logits"]["dtype"]
    with pytest.raises(storage.GoldenStorageError, match="logits"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_step_digest_negative_shape_rejected(tmp_path):
    record = _trace()
    record["generated_steps"][0]["final_hidden"]["shape"] = [-1]
    with pytest.raises(storage.GoldenStorageError, match="final_hidden"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


def test_negative_token_id_in_out_rejected(tmp_path):
    record = _trace()
    record["generated_steps"][0]["token_id_in"] = -1
    with pytest.raises(storage.GoldenStorageError, match="token_id_in"):
        storage.create_golden_suite(tmp_path, oracle_manifest=_oracle_manifest(), traces=[record])


# --- load-time tamper detection ----------------------------------------------


def _make_writable(path: Path) -> None:
    for entry in [path, *path.rglob("*")]:
        try:
            entry.chmod(0o700 if entry.is_dir() else 0o600)
        except FileNotFoundError:
            pass


def test_load_rejects_missing_manifest(tmp_path):
    suite_dir = tmp_path / "empty"
    suite_dir.mkdir()
    with pytest.raises(storage.GoldenStorageError, match="oracle manifest"):
        storage.load_golden_suite(suite_dir)


def test_load_rejects_missing_traces_dir(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    _make_writable(suite.suite_dir)
    import shutil

    shutil.rmtree(suite.suite_dir / storage.TRACES_DIR_NAME)
    with pytest.raises(storage.GoldenStorageError, match="traces directory"):
        storage.load_golden_suite(suite.suite_dir)


def test_load_rejects_manifest_tampering(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    _make_writable(suite.suite_dir)
    manifest_path = suite.suite_dir / storage.SUITE_MANIFEST_NAME
    document = json.loads(manifest_path.read_text())
    document["hardware"] = "Apple M1"
    manifest_path.write_text(json.dumps(document))
    with pytest.raises(storage.GoldenStorageError, match="tampered|corrupted"):
        storage.load_golden_suite(suite.suite_dir)


def test_load_rejects_trace_content_tampering(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    _make_writable(suite.suite_dir)
    trace_path = suite.suite_dir / storage.TRACES_DIR_NAME / "trace-a.json"
    document = json.loads(trace_path.read_text())
    document["generated_steps"][0]["routes_sha256"] = _digest("tampered")
    trace_path.write_text(json.dumps(document))
    with pytest.raises(storage.GoldenStorageError, match="tampered|corrupted"):
        storage.load_golden_suite(suite.suite_dir)


def test_load_rejects_extra_trace_file_not_reflected_in_root_hash(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    _make_writable(suite.suite_dir)
    extra = suite.suite_dir / storage.TRACES_DIR_NAME / "trace-c.json"
    extra.write_text(json.dumps(_trace("trace-c")))
    with pytest.raises(storage.GoldenStorageError, match="tampered|corrupted"):
        storage.load_golden_suite(suite.suite_dir)


def test_load_rejects_filename_trace_id_mismatch(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    _make_writable(suite.suite_dir)
    trace_path = suite.suite_dir / storage.TRACES_DIR_NAME / "trace-a.json"
    document = json.loads(trace_path.read_text())
    renamed = suite.suite_dir / storage.TRACES_DIR_NAME / "renamed.json"
    renamed.write_text(json.dumps(document))
    trace_path.unlink()
    with pytest.raises(storage.GoldenStorageError, match="does not match its trace_id"):
        storage.load_golden_suite(suite.suite_dir)


def test_load_rejects_unexpected_entry_in_traces_dir(tmp_path):
    suite = storage.create_golden_suite(tmp_path, **_suite_kwargs())
    _make_writable(suite.suite_dir)
    (suite.suite_dir / storage.TRACES_DIR_NAME / "notes.txt").write_text("hello")
    with pytest.raises(storage.GoldenStorageError, match="unexpected entry"):
        storage.load_golden_suite(suite.suite_dir)


# --- hashing helpers -----------------------------------------------------------


def test_hash_token_ids_deterministic():
    assert storage.hash_token_ids([1, 2, 3]) == storage.hash_token_ids([1, 2, 3])
    assert storage.hash_token_ids([1, 2, 3]) != storage.hash_token_ids([1, 2, 4])


def test_compute_suite_root_rejects_manifest_with_root_already_set():
    manifest = _oracle_manifest()
    manifest["trace_suite_root"] = _digest("x")
    with pytest.raises(storage.GoldenStorageError):
        storage.compute_suite_root(manifest, {})


def test_is_sha256_hex():
    assert storage.is_sha256_hex(_digest("x"))
    assert not storage.is_sha256_hex("nope")
    assert not storage.is_sha256_hex(_digest("x").upper())
    assert not storage.is_sha256_hex(None)
