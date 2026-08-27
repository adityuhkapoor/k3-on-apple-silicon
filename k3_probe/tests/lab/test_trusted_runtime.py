import base64

import pytest

from k3_probe.lab.manifest import TrustLevel
from k3_probe.lab.trusted_runtime import (
    EventDescriptor,
    LaunchAttestation,
    RuntimeProtocolError,
    TrustedTraceCollector,
)


def _descriptors():
    return (
        EventDescriptor(
            event_id="logits.position_0", sequence_domain="decode", layer=None,
            position=0, dtype="float32", shape=(3,), byte_order="little",
            expected_bytes=12, chunk_sizes=(4, 8),
        ),
        EventDescriptor(
            event_id="routes.layer_0.position_0", sequence_domain="decode", layer=0,
            position=0, dtype="uint32", shape=(1,), byte_order="little",
            expected_bytes=4, chunk_sizes=(4,),
        ),
    )


def _collector(level=TrustLevel.PROMOTION_ISOLATED, **kwargs):
    attestation = LaunchAttestation(17, 3, "nonce", "source", "exe", level)
    return TrustedTraceCollector(attestation, _descriptors(), **kwargs)


def _handshake():
    return {"pid": 17, "parent_pid": 3, "nonce": "nonce",
            "source_root": "source", "executable_root": "exe"}


def _event(seq, event_id, chunk_index, payload):
    return {
        "seq": seq,
        "event_id": event_id,
        "chunk_index": chunk_index,
        "payload_b64": base64.b64encode(payload).decode("ascii"),
    }


def _complete(collector):
    collector.accept_handshake(_handshake())
    collector.accept_event(_event(0, "logits.position_0", 0, b"1234"))
    collector.accept_event(_event(1, "logits.position_0", 1, b"56789012"))
    collector.accept_event(_event(2, "routes.layer_0.position_0", 0, b"abcd"))


def test_collector_canonicalizes_typed_raw_payloads_and_schedule():
    collector = _collector()
    _complete(collector)
    root = collector.finalize()
    assert len(root) == 64
    assert collector.events[0].payload_sha256 != collector.events[-1].payload_sha256
    assert collector.events[0].sequence_domain == "decode"
    assert collector.events[0].dtype == "float32"
    assert collector.events[0].shape == (3,)
    assert collector.events[-1].layer == 0
    assert collector.total_bytes == 16
    collector.assert_promotion_ready()


@pytest.mark.parametrize("field, value", [
    ("sha256", "candidate-claim"),
    ("root", "candidate-root"),
    ("kda_root", "candidate-root"),
    ("mla_root", "candidate-root"),
    ("exact", True),
    ("fallback_used", False),
    ("speedup", 9.0),
    ("signature", "candidate-signature"),
])
def test_worker_digest_root_and_verdict_fields_are_rejected_and_abort(field, value):
    collector = _collector()
    collector.accept_handshake(_handshake())
    message = _event(0, "logits.position_0", 0, b"1234")
    message[field] = value
    with pytest.raises(RuntimeProtocolError, match="forbidden"):
        collector.accept_event(message)
    assert collector.aborted
    assert collector.abort_reason
    with pytest.raises(RuntimeProtocolError, match="terminally aborted"):
        collector.accept_event(_event(0, "logits.position_0", 0, b"1234"))


def test_handshake_order_and_sequence_are_fail_closed_and_terminal():
    collector = _collector()
    with pytest.raises(RuntimeProtocolError, match="before handshake"):
        collector.accept_event(_event(0, "logits.position_0", 0, b"1234"))
    assert collector.aborted
    with pytest.raises(RuntimeProtocolError, match="terminally aborted"):
        collector.accept_handshake(_handshake())


def test_descriptor_identity_and_chunk_order_are_enforced():
    collector = _collector()
    collector.accept_handshake(_handshake())
    with pytest.raises(RuntimeProtocolError, match="descriptor schedule"):
        collector.accept_event(_event(0, "routes.layer_0.position_0", 0, b"1234"))
    assert collector.aborted

    collector = _collector()
    collector.accept_handshake(_handshake())
    with pytest.raises(RuntimeProtocolError, match="descriptor schedule"):
        collector.accept_event(_event(0, "logits.position_0", 1, b"1234"))
    assert collector.aborted


def test_payload_length_and_global_byte_cap_are_enforced():
    collector = _collector()
    collector.accept_handshake(_handshake())
    with pytest.raises(RuntimeProtocolError, match="length"):
        collector.accept_event(_event(0, "logits.position_0", 0, b"123"))
    assert collector.aborted

    with pytest.raises(RuntimeProtocolError, match="exceeds global byte cap"):
        TrustedTraceCollector(
            LaunchAttestation(17, 3, "nonce", "source", "exe", TrustLevel.PROMOTION_ISOLATED),
            _descriptors(), max_total_bytes=15,
        )


def test_finalize_missing_coverage_is_terminal_and_cannot_be_repaired():
    collector = _collector()
    collector.accept_handshake(_handshake())
    collector.accept_event(_event(0, "logits.position_0", 0, b"1234"))
    with pytest.raises(RuntimeProtocolError, match="missing"):
        collector.finalize()
    assert collector.aborted
    with pytest.raises(RuntimeProtocolError, match="terminally aborted"):
        collector.accept_event(_event(1, "logits.position_0", 1, b"56789012"))


def test_same_host_trace_cannot_promote():
    collector = _collector(TrustLevel.DIAGNOSTIC_SAME_HOST)
    _complete(collector)
    collector.finalize()
    with pytest.raises(RuntimeProtocolError, match="same-host"):
        collector.assert_promotion_ready()


def test_post_finalize_event_is_terminal():
    collector = _collector()
    _complete(collector)
    collector.finalize()
    with pytest.raises(RuntimeProtocolError, match="after finalization"):
        collector.accept_event(_event(3, "logits.position_0", 0, b"1234"))
    assert collector.aborted


def test_invalid_descriptor_is_rejected_before_worker_launch():
    with pytest.raises(RuntimeProtocolError, match="chunk sizes"):
        EventDescriptor(
            event_id="bad", sequence_domain="decode", layer=None, position=0,
            dtype="float32", shape=(1,), byte_order="little", expected_bytes=4,
            chunk_sizes=(3,),
        )
