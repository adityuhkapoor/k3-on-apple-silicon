from pathlib import Path

import numpy as np
import pytest

from k3_probe.experiments.capture import (
    ExpertWeightReference,
    capture_routed_expert_case,
)
from k3_probe.experiments.runner import load_cases, run_experiment


def _references() -> list[ExpertWeightReference]:
    names = {
        f"{projection}_{kind}": f"experts.{{expert}}.{projection}.weight_{kind}"
        for projection in ("w1", "w2", "w3")
        for kind in ("packed", "scale")
    }
    return [
        ExpertWeightReference(
            expert_id=expert,
            shard_path="model-00002-of-000096.safetensors",
            tensor_names={
                key: value.format(expert=expert) for key, value in names.items()
            },
        )
        for expert in range(16)
    ]


def test_capture_load_materialize_run_and_report_provenance(tmp_path):
    manifest = tmp_path / "case.json"
    hidden = np.arange(8, dtype=np.float32)
    expected = hidden * np.float32(2)
    capture_hash = capture_routed_expert_case(
        manifest,
        layer=3,
        token_index=7,
        sequence_index=2,
        hidden_state=hidden,
        expert_ids=list(range(16)),
        routing_scores=np.full(16, 1 / 16, dtype=np.float32),
        expert_references=_references(),
        reference_output=expected,
        checkpoint_fingerprint="checkpoint-abc",
        source_fingerprint="source-def",
    )

    loaded_records = []

    def record_loader(record):
        loaded_records.append(record.expert_id)
        return {"expert_id": record.expert_id}

    cases = load_cases(
        [str(manifest)],
        checkpoint_root=tmp_path,
        record_loader=record_loader,
    )
    assert loaded_records == list(range(16))
    assert cases[0]["capture_hash"] == capture_hash

    calls = 0

    def candidate(hidden_state, expert_records, expert_ids, routing_scores):
        nonlocal calls
        calls += 1
        assert [record["expert_id"] for record in expert_records] == list(expert_ids)
        return np.asarray(hidden_state) * np.float32(2)

    ticks = iter(np.arange(10_000, dtype=np.float64) / 1000)
    report = run_experiment(
        cases,
        {"production_mlx": candidate},
        ["production_mlx"],
        warmups=1,
        repeats=2,
        sync=lambda _value=None: None,
        clock=lambda: float(next(ticks)),
    )
    assert calls > 0
    assert loaded_records == list(range(16)), "weights were reloaded during execution"
    assert report["environment"]["checkpoint_fingerprint"] == "checkpoint-abc"
    assert report["environment"]["captured_source_fingerprint"] == "source-def"
    assert report["environment"]["case_hashes"] == [capture_hash]
    assert report["results"][0]["correctness"][0]["passed"]


def test_raw_npz_cannot_bypass_manifest_verification(tmp_path):
    payload = tmp_path / "case.npz"
    np.savez(payload, hidden_state=np.ones(1))
    with pytest.raises(ValueError, match="verified JSON manifests"):
        load_cases([str(payload)], checkpoint_root=Path(tmp_path), record_loader=lambda x: x)
