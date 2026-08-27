from pathlib import Path

import pytest

from k3_probe.lab.evidence import EvidenceRecord, GateVerdict, hmac_signer, hmac_verifier
from k3_probe.lab.store import EvidenceStore, IdentitySealer, StoreError


def _record(i=1, predecessor=None):
    return EvidenceRecord.create(
        experiment_id="e", stage="audit", verdict=GateVerdict.PASS,
        predecessor_root=predecessor, manifest_root="1" * 64,
        matrix_root="2" * 64, oracle_root="3" * 64, candidate_root="4" * 64,
        trusted_raw_event_root="5" * 64,
        measurements={"i": i}, signer=hmac_signer("k", b"secret"),
    )


def test_identity_sealer_rejects_traversal_and_symlinks(tmp_path: Path):
    (tmp_path / "driver.py").write_bytes(b"driver")
    manifest = IdentitySealer(tmp_path).seal(["driver.py"])
    assert manifest["files"][0]["sha256"]
    with pytest.raises(StoreError):
        IdentitySealer(tmp_path).seal(["../driver.py"])
    (tmp_path / "link.py").symlink_to(tmp_path / "driver.py")
    with pytest.raises(StoreError):
        IdentitySealer(tmp_path).seal(["link.py"])


def test_evidence_store_reload_and_checkpoint(tmp_path: Path):
    verifier = hmac_verifier({"k": b"secret"})
    store = EvidenceStore(tmp_path / "evidence", verifier=verifier)
    first = store.append(_record())
    second = _record(2, first.record_root)
    store.append(second)
    reloaded = EvidenceStore(tmp_path / "evidence", verifier=verifier)
    assert reloaded.tip == second.record_root


def test_evidence_store_rejects_wrong_key(tmp_path: Path):
    signed = _record()
    with pytest.raises(StoreError):
        EvidenceStore(tmp_path / "evidence", verifier=hmac_verifier({"k": b"wrong"})).append(signed)
