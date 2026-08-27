"""Adversarial model-free tests for verifier-owned worker launch."""

import base64
import os
import sys

import pytest

from k3_probe.lab.launch import (
    LaunchError,
    PeerCredentialStatus,
    launch_worker,
    recv_json_frame,
)
from k3_probe.lab.manifest import TrustLevel
from k3_probe.lab.trusted_runtime import EventDescriptor, TrustedTraceCollector


def _descriptor():
    return (EventDescriptor(
        event_id="logits.position_0", sequence_domain="decode", layer=None,
        position=0, dtype="uint8", shape=(4,), byte_order="little",
        expected_bytes=4, chunk_sizes=(4,),
    ),)


def _worker(body: str) -> list[str]:
    prelude = r'''
import json, os, socket, struct
s = socket.socket(fileno=int(os.environ["K3_TRACE_FD"]))
def send(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    s.sendall(struct.pack("!I", len(raw)) + raw)
'''
    return [sys.executable, "-c", prelude + "\n" + body]


def _valid_trace_body() -> str:
    return r'''
import base64, time
send({"pid": os.getpid(), "parent_pid": os.getppid(),
      "nonce": os.environ["K3_TRACE_NONCE"],
      "source_root": os.environ["K3_TRACE_SOURCE_ROOT"],
      "executable_root": os.environ["K3_TRACE_EXECUTABLE_ROOT"]})
send({"seq": 0, "event_id": "logits.position_0", "chunk_index": 0,
      "payload_b64": base64.b64encode(b"abcd").decode("ascii")})
time.sleep(10)
'''


def test_socketpair_worker_is_attested_and_reaped_after_complete_trace():
    launch = launch_worker(_worker(_valid_trace_body()), source_root="a" * 64,
                           executable_root="b" * 64, timeout_seconds=2)
    collector = TrustedTraceCollector(launch.attestation, _descriptor())
    try:
        assert launch.trust_level is TrustLevel.DIAGNOSTIC_SAME_HOST
        launch.accept_handshake(collector)
        launch.recv_event(collector)
        assert len(launch.finish(collector)) == 64
        assert launch.process.poll() is not None
    finally:
        launch.terminate_reap()


def test_promotion_request_is_explicitly_demoted_without_os_isolation():
    launch = launch_worker(_worker("import time; time.sleep(10)"), source_root="source",
                           executable_root="executable",
                           requested_trust_level=TrustLevel.PROMOTION_ISOLATED)
    try:
        assert launch.requested_trust_level is TrustLevel.PROMOTION_ISOLATED
        assert launch.trust_level is TrustLevel.DIAGNOSTIC_SAME_HOST
        assert launch.peer_credential_status is PeerCredentialStatus.NOT_PORTABLE_FOR_INHERITED_SOCKETPAIR
        assert "promotion isolation unavailable" in launch.promotion_blocker
    finally:
        launch.terminate_reap()


def test_wrong_handshake_identity_is_terminal_and_reaped():
    body = r'''
import time
send({"pid": 1, "parent_pid": os.getppid(),
      "nonce": os.environ["K3_TRACE_NONCE"],
      "source_root": os.environ["K3_TRACE_SOURCE_ROOT"],
      "executable_root": os.environ["K3_TRACE_EXECUTABLE_ROOT"]})
time.sleep(10)
'''
    launch = launch_worker(_worker(body), source_root="source", executable_root="executable")
    collector = TrustedTraceCollector(launch.attestation, _descriptor())
    with pytest.raises(LaunchError, match="handshake failed"):
        launch.accept_handshake(collector)
    assert collector.aborted
    assert launch.process.poll() is not None


def test_missing_worker_frame_times_out_and_reaps():
    launch = launch_worker(_worker("import time; time.sleep(10)"), source_root="source",
                           executable_root="executable", timeout_seconds=0.1)
    collector = TrustedTraceCollector(launch.attestation, _descriptor())
    with pytest.raises(LaunchError, match="handshake failed"):
        launch.accept_handshake(collector)
    assert collector.aborted
    assert launch.process.poll() is not None


def test_minimal_environment_excludes_secrets_and_dynamic_loader_inputs():
    body = r'''
send({"keys": sorted(os.environ), "parent": os.environ["K3_TRACE_PARENT_PID"]})
'''
    launch = launch_worker(
        _worker(body), source_root="source", executable_root="executable",
        inherited_environment={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"), "SAFE": "yes",
            "HOME": "/private", "SECRET_TOKEN": "do-not-leak", "PYTHONPATH": "/poison",
            "DYLD_INSERT_LIBRARIES": "/poison",
        },
        environment_allowlist=("PATH", "SAFE"),
    )
    try:
        report = recv_json_frame(launch.endpoint, 2, maximum_bytes=4096)
        assert report["parent"] == str(os.getpid())
        keys = set(report["keys"])
        assert {
            "K3_TRACE_EXECUTABLE_ROOT", "K3_TRACE_FD", "K3_TRACE_NONCE",
            "K3_TRACE_PARENT_PID", "K3_TRACE_SOURCE_ROOT", "PATH", "SAFE",
        } <= keys
        # macOS may synthesize locale/CoreFoundation compatibility variables at
        # exec; the launcher must at least not copy caller secrets/import or
        # loader controls into the child environment.
        assert {"HOME", "SECRET_TOKEN", "PYTHONPATH", "DYLD_INSERT_LIBRARIES"}.isdisjoint(keys)
    finally:
        launch.terminate_reap()


def test_untrusted_event_root_or_verdict_fields_cause_terminal_reap():
    body = r'''
import base64, time
send({"pid": os.getpid(), "parent_pid": os.getppid(),
      "nonce": os.environ["K3_TRACE_NONCE"],
      "source_root": os.environ["K3_TRACE_SOURCE_ROOT"],
      "executable_root": os.environ["K3_TRACE_EXECUTABLE_ROOT"]})
send({"seq": 0, "event_id": "logits.position_0", "chunk_index": 0,
      "payload_b64": base64.b64encode(b"abcd").decode("ascii"), "root": "forged"})
time.sleep(10)
'''
    launch = launch_worker(_worker(body), source_root="source", executable_root="executable")
    collector = TrustedTraceCollector(launch.attestation, _descriptor())
    launch.accept_handshake(collector)
    with pytest.raises(LaunchError, match="event protocol failed"):
        launch.recv_event(collector)
    assert collector.aborted
    assert launch.process.poll() is not None
