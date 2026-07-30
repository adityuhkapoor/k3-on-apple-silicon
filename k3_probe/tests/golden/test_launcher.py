import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from k3_probe.golden.launcher import (
    CandidateWorker,
    GoldenLaunchError,
    private_socket_location,
    validate_handshake,
)


def test_private_socket_location_is_mode_0700_and_random():
    first_dir, first_socket = private_socket_location()
    second_dir, second_socket = private_socket_location()
    try:
        assert first_dir.stat().st_mode & 0o777 == 0o700
        assert second_dir.stat().st_mode & 0o777 == 0o700
        assert first_socket != second_socket
        assert not first_socket.exists()
        assert len(os.fsencode(first_socket)) < 104
    finally:
        first_dir.rmdir()
        second_dir.rmdir()


def test_handshake_binds_pid_parent_source_nonce_and_fingerprints(tmp_path):
    process = SimpleNamespace(pid=1234)
    worker = CandidateWorker(process, tmp_path / "x.sock", tmp_path, "nonce", tmp_path)
    handshake = {
        "pid": 1234,
        "parent_pid": os.getpid(),
        "executable": str(Path(os.sys.executable).resolve()),
        "source_root": str(tmp_path),
        "nonce": "nonce",
        "source_fingerprint": "source",
        "checkpoint_fingerprint": "checkpoint",
    }
    response = {"result": {"golden_handshake": handshake}}
    assert validate_handshake(
        worker,
        response,
        expected_source_fingerprint="source",
        expected_checkpoint_fingerprint="checkpoint",
    ) == handshake
    response["result"]["golden_handshake"]["nonce"] = "wrong"
    with pytest.raises(GoldenLaunchError, match="nonce"):
        validate_handshake(
            worker,
            response,
            expected_source_fingerprint="source",
            expected_checkpoint_fingerprint="checkpoint",
        )
