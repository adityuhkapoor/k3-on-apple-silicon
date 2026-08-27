"""Trusted-process launch helpers for golden verification.

The verifier owns a fresh mode-0700 directory and unpredictable Unix socket,
launches one warm worker, validates its PID/source/nonce handshake, and
destroys the worker and directory transactionally.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .identity import hash_git_identity, sha256_stream


class GoldenLaunchError(RuntimeError):
    pass


@dataclass
class CandidateWorker:
    process: subprocess.Popen
    socket_path: Path
    private_dir: Path
    nonce: str
    source_root: Path

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        shutil.rmtree(self.private_dir, ignore_errors=True)

    def __enter__(self) -> "CandidateWorker":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()


def private_socket_location() -> tuple[Path, Path]:
    # Darwin's sockaddr_un.sun_path is short (104 bytes).  TMPDIR commonly
    # expands under a long system-specific path, so force a compact /tmp location.
    directory = Path(tempfile.mkdtemp(prefix="k3g-", dir="/tmp"))
    os.chmod(directory, 0o700)
    return directory, directory / f"{secrets.token_hex(16)}.sock"


def launch_warm_candidate(
    *,
    source_root: Path,
    python_executable: Path,
    cache_dir: Path,
    max_resident_gib: float = 62.0,
    env: Mapping[str, str] | None = None,
) -> CandidateWorker:
    source_root = source_root.resolve(strict=True)
    python_executable = python_executable.absolute()
    if not python_executable.is_file():
        raise GoldenLaunchError(f"python executable does not exist: {python_executable}")
    private_dir, socket_path = private_socket_location()
    nonce = secrets.token_hex(32)
    command = [
        # Preserve a virtual-environment executable path.  Resolving its
        # symlink to the base interpreter discards the venv and its MLX install.
        str(python_executable),
        str(source_root / "k3_probe" / "warm_server.py"),
        "--cache",
        str(cache_dir.resolve(strict=True)),
        "--socket",
        str(socket_path),
        "--max-resident-gib",
        str(max_resident_gib),
        "--golden-nonce",
        nonce,
        "--expected-parent-pid",
        str(os.getpid()),
    ]
    launch_env = dict(os.environ)
    launch_env.update(env or {})
    launch_env["PYTHONPATH"] = str(source_root / "k3_probe")
    process = subprocess.Popen(
        command,
        cwd=source_root,
        env=launch_env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return CandidateWorker(process, socket_path, private_dir, nonce, source_root)


def validate_handshake(
    worker: CandidateWorker,
    response: Mapping[str, Any],
    *,
    expected_source_fingerprint: str,
    expected_checkpoint_fingerprint: str,
) -> Mapping[str, Any]:
    result = response.get("result")
    if not isinstance(result, Mapping):
        raise GoldenLaunchError("worker ping has no result object")
    handshake = result.get("golden_handshake")
    if not isinstance(handshake, Mapping):
        raise GoldenLaunchError("worker omitted golden handshake")
    expected = {
        "pid": worker.process.pid,
        "parent_pid": os.getpid(),
        "source_root": str(worker.source_root),
        "nonce": worker.nonce,
        "source_fingerprint": expected_source_fingerprint,
        "checkpoint_fingerprint": expected_checkpoint_fingerprint,
    }
    for field, value in expected.items():
        if handshake.get(field) != value:
            raise GoldenLaunchError(f"worker handshake mismatch: {field}")
    executable = handshake.get("executable")
    if not isinstance(executable, str) or not Path(executable).is_file():
        raise GoldenLaunchError("worker executable identity is missing or invalid")
    return handshake


def candidate_attestation(
    *,
    source_root: Path,
    native_extension: Path,
    loaded_module_paths: Sequence[str],
    launch_command: Sequence[str],
    launch_environment: Mapping[str, str],
) -> dict[str, Any]:
    """Independently compute the candidate-specific identity."""
    from .identity import hash_loaded_modules

    git = hash_git_identity(source_root)
    loaded = hash_loaded_modules(loaded_module_paths)
    launch_bytes = json.dumps(
        {
            "command": list(launch_command),
            "environment": dict(sorted(launch_environment.items())),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode()
    return {
        "candidate_commit": git.head_commit,
        "candidate_source_fingerprint": git.combined_sha256,
        "candidate_native_extension_sha256": sha256_stream(native_extension),
        "candidate_loaded_modules_sha256": loaded.root_sha256,
        "candidate_launch_sha256": hashlib.sha256(launch_bytes).hexdigest(),
        "candidate_git_dirty": git.dirty,
    }
