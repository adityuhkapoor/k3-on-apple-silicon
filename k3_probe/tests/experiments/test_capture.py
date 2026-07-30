import json
from pathlib import Path

import numpy as np
import pytest

from k3_probe.experiments.capture import (
    ExpertWeightReference,
    capture_routed_expert_case,
    load_routed_expert_case,
)


def _refs(path: str = "model-00002-of-000096.safetensors"):
    return [
        ExpertWeightReference(
            expert_id=i,
            shard_path=path,
            tensor_names={
                f"{projection}_{kind}": (
                    f"model.layers.1.mlp.experts.{i}.{projection}.weight_{kind}"
                )
                for projection in ("w1", "w2", "w3")
                for kind in ("packed", "scale")
            },
        )
        for i in range(16)
    ]


def _capture(tmp_path: Path, **overrides):
    arguments = dict(
        layer=1,
        token_index=3,
        sequence_index=2,
        hidden_state=np.arange(8, dtype=np.float32)[None],
        expert_ids=list(range(16)),
        routing_scores=np.linspace(0.01, 0.16, 16, dtype=np.float32),
        expert_references=_refs(),
        reference_output=np.arange(4, dtype=np.float32)[None],
        checkpoint_fingerprint="checkpoint-sha",
        source_fingerprint="source-sha",
    )
    arguments.update(overrides)
    manifest = tmp_path / "case.json"
    digest = capture_routed_expert_case(manifest, **arguments)
    return manifest, digest


def test_roundtrip_preserves_order_without_reading_checkpoint(tmp_path):
    manifest, digest = _capture(tmp_path)
    root = tmp_path / "checkpoint"  # Deliberately does not exist.
    case = load_routed_expert_case(manifest, checkpoint_root=root)
    assert case.capture_hash == digest
    assert case.expert_ids == tuple(range(16))
    assert [record.expert_id for record in case.expert_records] == list(range(16))
    assert case.expert_records[0].shard_path == (
        root / "model-00002-of-000096.safetensors"
    ).resolve()
    np.testing.assert_array_equal(case.hidden_state, np.arange(8, dtype=np.float32)[None])
    assert not case.hidden_state.flags.writeable


def test_hash_is_deterministic(tmp_path):
    first, digest1 = _capture(tmp_path / "a")
    second, digest2 = _capture(tmp_path / "b")
    assert first.name == second.name
    assert digest1 == digest2


def test_payload_corruption_is_rejected(tmp_path):
    manifest, _ = _capture(tmp_path)
    document = json.loads(manifest.read_text())
    payload = manifest.parent / document["tensor_payload"]
    with np.load(payload) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["hidden_state"][0, 0] += 1
    np.savez_compressed(payload, **arrays)
    with pytest.raises(ValueError, match="payload|hash"):
        load_routed_expert_case(manifest, checkpoint_root=tmp_path)


def test_manifest_tampering_is_rejected(tmp_path):
    manifest, _ = _capture(tmp_path)
    document = json.loads(manifest.read_text())
    document["token_index"] = 999
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="hash mismatch"):
        load_routed_expert_case(manifest, checkpoint_root=tmp_path)


def test_malformed_expert_count_rejected(tmp_path):
    with pytest.raises(ValueError, match="exactly 16"):
        _capture(
            tmp_path,
            expert_ids=list(range(15)),
            routing_scores=np.ones(15),
            expert_references=_refs()[:15],
        )


@pytest.mark.parametrize("shard", ["../escape.safetensors", "/tmp/external.safetensors"])
def test_unsafe_checkpoint_reference_rejected_by_default(tmp_path, shard):
    with pytest.raises(ValueError, match="unsafe"):
        _capture(tmp_path, expert_references=_refs(shard))


def test_loader_rejects_payload_path_traversal_before_io(tmp_path):
    manifest, _ = _capture(tmp_path)
    document = json.loads(manifest.read_text())
    document["tensor_payload"] = "../case.npz"
    manifest.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="unsafe tensor_payload"):
        load_routed_expert_case(manifest, checkpoint_root=tmp_path)


def test_nonfinite_scores_rejected(tmp_path):
    scores = np.ones(16, dtype=np.float32)
    scores[2] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        _capture(tmp_path, routing_scores=scores)
