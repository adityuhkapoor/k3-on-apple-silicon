import pytest

from k3_probe.lab.evidence import (
    EvidenceChain, EvidenceError, EvidenceRecord, GateVerdict, hmac_signer, hmac_verifier,
)


ROOTS = dict(manifest_root="1" * 64, matrix_root="2" * 64,
             oracle_root="3" * 64, candidate_root="4" * 64)


def record(**kwargs):
    values = {"experiment_id": "e", "stage": "isolated_real_case",
              "verdict": GateVerdict.PASS, **ROOTS, **kwargs}
    return EvidenceRecord.create(**values)


def test_chain_requires_predecessor_and_verifies():
    chain = EvidenceChain()
    first = record()
    chain.append(first)
    second = record(stage="captured_replay", predecessor_root=first.record_root)
    chain.append(second)
    chain.verify()
    assert chain.tip == second.record_root


def test_chain_rejects_wrong_predecessor():
    with pytest.raises(EvidenceError):
        EvidenceChain().append(record(predecessor_root="wrong"))


def test_promotable_requires_raw_events_and_signature():
    with pytest.raises(EvidenceError):
        EvidenceRecord.create(experiment_id="e", stage="decode", verdict=GateVerdict.PROMOTABLE,
                              **ROOTS)
    unsigned = EvidenceRecord.create(experiment_id="e", stage="decode", verdict=GateVerdict.PROMOTABLE,
                                     trusted_raw_event_root="5" * 64, **ROOTS)
    with pytest.raises(EvidenceError):
        EvidenceChain().append(unsigned)
    signed = EvidenceRecord.create(experiment_id="e", stage="decode", verdict=GateVerdict.PROMOTABLE,
                                   trusted_raw_event_root="5" * 64,
                                   signer=hmac_signer("test", b"secret"), **ROOTS)
    EvidenceChain(verifier=hmac_verifier({"test": b"secret"})).append(signed)


def test_tamper_breaks_root_verification():
    chain = EvidenceChain()
    chain.append(record(measurements={"median_ms": 1.0}))
    object.__setattr__(chain.records[0], "measurements", {"median_ms": 2.0})
    with pytest.raises(EvidenceError):
        chain.verify()


def test_forged_signature_and_root_are_rejected_at_construction():
    with pytest.raises(EvidenceError):
        EvidenceRecord(schema_version=1, experiment_id="e", stage="decode",
                       verdict=GateVerdict.PROMOTABLE, predecessor_root=None,
                       manifest_root="not-a-digest", matrix_root="2" * 64,
                       oracle_root="3" * 64, candidate_root="4" * 64,
                       trusted_raw_event_root="5" * 64, gates={}, measurements={},
                       failures=(), verifier_signature={"key_id": "x", "alg": "hmac-sha256",
                                                         "signature": "0" * 64}, record_root="6" * 64)


def test_forged_well_formed_record_root_is_rejected():
    with pytest.raises(EvidenceError, match="record_root"):
        EvidenceRecord(
            schema_version=1, experiment_id="e", stage="decode",
            verdict=GateVerdict.PASS, predecessor_root=None,
            manifest_root="1" * 64, matrix_root="2" * 64,
            oracle_root="3" * 64, candidate_root="4" * 64,
            trusted_raw_event_root=None, gates={}, measurements={},
            failures=(), verifier_signature=None, record_root="f" * 64,
        )
