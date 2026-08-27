"""Verifier-owned, inherited-socket worker launch boundary.

This module is intentionally model-free.  It creates a connected Unix
``socketpair`` before the worker exists and passes *only* the worker endpoint
through ``pass_fds``.  There is no listening pathname for another process to
discover or connect to.

It is a diagnostic same-host launcher, not an isolation boundary.  In
particular, an inherited socketpair cannot portably provide a peer PID after
``fork`` (on Linux ``SO_PEERCRED`` describes the socket creator), and this
module does not impose the OS/VM confinement required for promotion.  Requests
for ``promotion_isolated`` are therefore deliberately demoted to
``diagnostic_same_host`` and carry a machine-readable blocker.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import struct
import subprocess
import time
from typing import Any, Mapping, Sequence
import uuid

from .manifest import TrustLevel
from .trusted_runtime import LaunchAttestation, RuntimeProtocolError, TrustedTraceCollector


class LaunchError(RuntimeError):
    """Raised for a terminal verifier-owned worker launch failure."""


class PeerCredentialStatus(StrEnum):
    """Whether an OS peer credential can authenticate this transport.

    A socketpair has no pathname and is preferable to a listening socket, but
    its credential is generally inherited from the verifier-created endpoint.
    It must not be mistaken for authentication of the post-fork worker.
    """

    NOT_PORTABLE_FOR_INHERITED_SOCKETPAIR = "not_portable_for_inherited_socketpair"
    DIAGNOSTIC_ONLY = "diagnostic_only"


_DEFAULT_ENV_ALLOWLIST = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ")
_REQUIRED_ENV_KEYS = {
    "K3_TRACE_FD", "K3_TRACE_NONCE", "K3_TRACE_SOURCE_ROOT",
    "K3_TRACE_EXECUTABLE_ROOT", "K3_TRACE_PARENT_PID",
}
_HANDSHAKE_MAX_BYTES = 16 * 1024
# EventDescriptor permits a 64-MiB *decoded* raw chunk.  Base64 plus the JSON
# envelope is larger, so cap wire frames independently while still permitting
# every legal descriptor frame.  This remains a strict finite cap.
_FRAME_MAX_BYTES = ((64 * 1024 * 1024 + 2) // 3) * 4 + 8 * 1024
_PS_LINE = re.compile(
    r"^\s*(?P<ppid>\d+)\s+(?P<start>[A-Z][a-z]{2}\s+[A-Z][a-z]{2}\s+\d{1,2}\s+"
    r"\d{2}:\d{2}:\d{2}\s+\d{4})\s+(?P<exe>.+?)\s*$"
)


@dataclass(frozen=True)
class ProcessIdentity:
    """Stable process facts checked before and after the worker handshake."""

    pid: int
    parent_pid: int
    start_time: str
    executable: str


@dataclass(frozen=True)
class WorkerLaunch:
    """A live worker and the verifier facts captured at launch.

    Call :meth:`accept_handshake` before accepting events.  Any identity,
    framing, timeout, or collector error terminally terminates and reaps the
    worker, then closes the verifier endpoint.
    """

    process: subprocess.Popen[bytes]
    endpoint: socket.socket
    attestation: LaunchAttestation
    process_identity: ProcessIdentity
    requested_trust_level: TrustLevel
    peer_credential_status: PeerCredentialStatus
    promotion_blocker: str
    timeout_seconds: float

    @property
    def trust_level(self) -> TrustLevel:
        return self.attestation.trust_level

    @property
    def is_live(self) -> bool:
        return self.process.poll() is None

    def _terminal(self, reason: str) -> None:
        self.terminate_reap()
        raise LaunchError(reason)

    def assert_identity(self) -> ProcessIdentity:
        """Fail closed on exit, PID reuse, parent drift, or executable drift."""
        if self.process.poll() is not None:
            self._terminal("worker exited before protocol completion")
        try:
            observed = inspect_process(self.process.pid)
        except LaunchError:
            self._terminal("unable to attest worker process identity")
        expected = self.process_identity
        if (observed.pid != expected.pid or observed.parent_pid != expected.parent_pid
                or observed.start_time != expected.start_time
                or not _same_executable(observed.executable, expected.executable)):
            self._terminal("worker process identity changed or could not be verified")
        return observed

    def accept_handshake(self, collector: TrustedTraceCollector, *, timeout_seconds: float | None = None) -> None:
        """Read one bounded framed handshake and feed it to the raw collector."""
        try:
            if collector.attestation != self.attestation:
                raise LaunchError("collector launch attestation does not match worker launch")
            self.assert_identity()
            message = recv_json_frame(self.endpoint, _timeout(timeout_seconds, self.timeout_seconds),
                                      maximum_bytes=_HANDSHAKE_MAX_BYTES)
            collector.accept_handshake(message)
            self.assert_identity()
        except (LaunchError, RuntimeProtocolError, OSError, ValueError, json.JSONDecodeError):
            _abort_collector(collector, "handshake transport or identity failure")
            self._terminal("worker handshake failed")

    def recv_event(self, collector: TrustedTraceCollector, *, timeout_seconds: float | None = None) -> None:
        """Receive exactly one bounded event frame under the trusted schedule."""
        try:
            self.assert_identity()
            message = recv_json_frame(self.endpoint, _timeout(timeout_seconds, self.timeout_seconds),
                                      maximum_bytes=_FRAME_MAX_BYTES)
            collector.accept_event(message)
        except (LaunchError, RuntimeProtocolError, OSError, ValueError, json.JSONDecodeError):
            _abort_collector(collector, "event transport or identity failure")
            self._terminal("worker event protocol failed")

    def finish(self, collector: TrustedTraceCollector) -> str:
        """Finalize a complete trace after a final process-identity check."""
        try:
            self.assert_identity()
            root = collector.finalize()
        except (LaunchError, RuntimeProtocolError):
            _abort_collector(collector, "trace finalization or identity failure")
            self._terminal("worker trace finalization failed")
        self.terminate_reap(grace_seconds=0.25)
        return root

    def terminate_reap(self, *, grace_seconds: float = 1.0) -> None:
        """Close transport and reap a process, escalating from TERM to KILL."""
        try:
            self.endpoint.close()
        except OSError:
            pass
        if self.process.poll() is not None:
            try:
                self.process.wait(timeout=0)
            except subprocess.TimeoutExpired:
                pass
            return
        try:
            self.process.terminate()
            self.process.wait(timeout=max(0.0, grace_seconds))
            return
        except (ProcessLookupError, subprocess.TimeoutExpired):
            pass
        try:
            self.process.kill()
        except ProcessLookupError:
            return
        try:
            self.process.wait(timeout=1.0)
        except subprocess.TimeoutExpired as exc:
            raise LaunchError("worker could not be reaped") from exc

    def __enter__(self) -> "WorkerLaunch":
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.terminate_reap()


def minimal_environment(
    *,
    inherited: Mapping[str, str] | None = None,
    allowlist: Sequence[str] = _DEFAULT_ENV_ALLOWLIST,
    trace_environment: Mapping[str, str],
) -> dict[str, str]:
    """Return the only environment visible to a candidate child.

    The caller must explicitly opt in to each inherited variable.  Dynamic
    loader, Python import, credential, and home-directory variables are never
    copied implicitly.
    """
    source = os.environ if inherited is None else inherited
    if isinstance(allowlist, (str, bytes)) or not isinstance(allowlist, Sequence):
        raise LaunchError("environment allowlist must be a sequence")
    result: dict[str, str] = {}
    for key in allowlist:
        if not isinstance(key, str) or not key or key in _REQUIRED_ENV_KEYS:
            raise LaunchError("environment allowlist contains an invalid key")
        value = source.get(key)
        if value is not None:
            if not isinstance(value, str) or "\x00" in value:
                raise LaunchError("environment allowlist contains an invalid value")
            result[key] = value
    if set(trace_environment) != _REQUIRED_ENV_KEYS:
        raise LaunchError("trace environment has unexpected or missing keys")
    for key, value in trace_environment.items():
        if not isinstance(value, str) or not value or "\x00" in value:
            raise LaunchError("trace environment contains an invalid value")
        result[key] = value
    return result


def launch_worker(
    command: Sequence[str | os.PathLike[str]],
    *,
    source_root: str,
    executable_root: str,
    requested_trust_level: TrustLevel = TrustLevel.DIAGNOSTIC_SAME_HOST,
    timeout_seconds: float = 30.0,
    cwd: str | os.PathLike[str] | None = None,
    inherited_environment: Mapping[str, str] | None = None,
    environment_allowlist: Sequence[str] = _DEFAULT_ENV_ALLOWLIST,
) -> WorkerLaunch:
    """Create a verifier-owned socketpair, spawn a diagnostic worker, attest it.

    The worker command is never passed to a shell.  Candidate stdout/stderr are
    suppressed so protocol payloads and token prefixes cannot be leaked through
    the verifier's diagnostics.
    """
    argv = _validated_command(command)
    if not isinstance(source_root, str) or not source_root:
        raise LaunchError("source_root must be a non-empty sealed root")
    if not isinstance(executable_root, str) or not executable_root:
        raise LaunchError("executable_root must be a non-empty sealed root")
    if not isinstance(requested_trust_level, TrustLevel):
        raise LaunchError("requested_trust_level must be a TrustLevel")
    timeout = _timeout(timeout_seconds, None)
    if cwd is not None and (not Path(cwd).is_dir() or Path(cwd).is_symlink()):
        raise LaunchError("candidate working directory is not an existing regular directory")

    verifier_endpoint, worker_endpoint = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    nonce = uuid.uuid4().hex
    # This launcher deliberately cannot satisfy the OS/VM isolation part of
    # promotion.  Treat every session as diagnostic even where the caller asks
    # for promotion, rather than accidentally emitting promotable evidence.
    effective_level = TrustLevel.DIAGNOSTIC_SAME_HOST
    blocker = (
        "promotion isolation unavailable: inherited socketpair has no portable "
        "post-fork peer-credential attestation and OS/VM isolation is not active"
    )
    trace_environment = {
        "K3_TRACE_FD": str(worker_endpoint.fileno()),
        "K3_TRACE_NONCE": nonce,
        "K3_TRACE_SOURCE_ROOT": source_root,
        "K3_TRACE_EXECUTABLE_ROOT": executable_root,
        "K3_TRACE_PARENT_PID": str(os.getpid()),
    }
    environment = minimal_environment(
        inherited=inherited_environment, allowlist=environment_allowlist,
        trace_environment=trace_environment,
    )
    worker_endpoint.set_inheritable(True)
    try:
        process = subprocess.Popen(
            argv,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=os.fspath(cwd) if cwd is not None else None,
            env=environment,
            close_fds=True,
            pass_fds=(worker_endpoint.fileno(),),
            start_new_session=True,
        )
    except (OSError, ValueError) as exc:
        verifier_endpoint.close(); worker_endpoint.close()
        raise LaunchError("worker process could not be launched") from exc
    finally:
        # The verifier must never retain a duplicate of the child endpoint.
        worker_endpoint.close()

    try:
        identity = inspect_process(process.pid)
        expected_executable = _resolve_executable(argv[0], environment)
        if identity.parent_pid != os.getpid() or not _same_executable(identity.executable, expected_executable):
            _terminate_process(process)
            verifier_endpoint.close()
            raise LaunchError("initial worker process identity attestation failed")
    except Exception:
        verifier_endpoint.close()
        _terminate_process(process)
        raise
    attestation = LaunchAttestation(
        pid=process.pid,
        parent_pid=os.getpid(),
        nonce=nonce,
        source_root=source_root,
        executable_root=executable_root,
        trust_level=effective_level,
    )
    return WorkerLaunch(
        process=process,
        endpoint=verifier_endpoint,
        attestation=attestation,
        process_identity=identity,
        requested_trust_level=requested_trust_level,
        peer_credential_status=PeerCredentialStatus.NOT_PORTABLE_FOR_INHERITED_SOCKETPAIR,
        promotion_blocker=blocker,
        timeout_seconds=timeout,
    )


def recv_json_frame(endpoint: socket.socket, timeout_seconds: float, *, maximum_bytes: int) -> Mapping[str, Any]:
    """Read a canonical JSON object with a bounded 4-byte network-order frame."""
    if not isinstance(maximum_bytes, int) or maximum_bytes <= 0:
        raise LaunchError("maximum frame bytes must be positive")
    previous = endpoint.gettimeout()
    endpoint.settimeout(_timeout(timeout_seconds, None))
    try:
        length = struct.unpack("!I", _recv_exact(endpoint, 4))[0]
        if not (0 < length <= maximum_bytes):
            raise LaunchError("worker frame length is invalid or exceeds the configured cap")
        raw = _recv_exact(endpoint, length)
    except socket.timeout as exc:
        raise LaunchError("worker protocol timed out") from exc
    finally:
        endpoint.settimeout(previous)
    try:
        value = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LaunchError("worker frame is not valid UTF-8 JSON") from exc
    if not isinstance(value, Mapping):
        raise LaunchError("worker frame must be a JSON object")
    return value


def send_json_frame(endpoint: socket.socket, value: Mapping[str, Any]) -> None:
    """Small model-free test helper; production workers own their send path."""
    try:
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise LaunchError("frame value is not canonical JSON") from exc
    if not raw or len(raw) > _FRAME_MAX_BYTES:
        raise LaunchError("frame is empty or exceeds the cap")
    endpoint.sendall(struct.pack("!I", len(raw)) + raw)


def inspect_process(pid: int) -> ProcessIdentity:
    """Read PID, PPID, immutable start marker, and executable without a shell."""
    if isinstance(pid, bool) or not isinstance(pid, int) or pid <= 0:
        raise LaunchError("worker PID is invalid")
    proc = Path("/proc") / str(pid)
    stat = proc / "stat"
    executable = proc / "exe"
    if stat.is_file() and executable.exists():
        try:
            raw = stat.read_text()
            _prefix, remainder = raw.rsplit(")", 1)
            fields = remainder.split()
            # fields begins with stat field 3 (state): ppid is index 1 and
            # starttime (field 22) is index 19.
            parent_pid = int(fields[1])
            start_time = f"linux-ticks:{fields[19]}"
            return ProcessIdentity(pid, parent_pid, start_time, os.path.realpath(executable))
        except (OSError, ValueError, IndexError) as exc:
            raise LaunchError("unable to read Linux process identity") from exc
    try:
        result = subprocess.run(
            ["/bin/ps", "-o", "ppid=", "-o", "lstart=", "-o", "comm=", "-p", str(pid)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            check=False, timeout=2.0,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LaunchError("host does not expose a usable process identity mechanism") from exc
    line = result.stdout.decode("utf-8", "replace").strip()
    match = _PS_LINE.fullmatch(line)
    if result.returncode != 0 or match is None:
        raise LaunchError("host process identity query failed")
    return ProcessIdentity(
        pid=pid,
        parent_pid=int(match.group("ppid")),
        start_time=f"ps-lstart:{match.group('start')}",
        executable=match.group("exe"),
    )


def _validated_command(command: Sequence[str | os.PathLike[str]]) -> list[str]:
    if isinstance(command, (str, bytes)) or not isinstance(command, Sequence) or not command:
        raise LaunchError("worker command must be a non-empty argument sequence")
    argv = [os.fspath(part) for part in command]
    if any(not isinstance(part, str) or not part or "\x00" in part for part in argv):
        raise LaunchError("worker command contains an invalid argument")
    return argv


def _resolve_executable(command: str, environment: Mapping[str, str]) -> str:
    if os.path.isabs(command):
        resolved = command
    else:
        resolved = shutil.which(command, path=environment.get("PATH")) or ""
    if not resolved or not Path(resolved).is_file():
        raise LaunchError("worker executable cannot be resolved")
    return os.path.realpath(resolved)


def _same_executable(left: str, right: str) -> bool:
    try:
        if os.path.samefile(left, right):
            return True
    except OSError:
        pass
    return _darwin_python_execution_image(left) == _darwin_python_execution_image(right)


def _darwin_python_execution_image(path: str) -> str:
    """Normalize Homebrew framework-Python's documented exec trampoline.

    On macOS a framework Python launched from ``Versions/X/bin/python`` often
    execs ``Resources/Python.app/.../Python``.  This is a specific immutable
    execution-image transition, not permission to accept arbitrary executable
    drift.  All other paths remain exact realpaths.
    """
    resolved = os.path.realpath(path)
    marker = "/Frameworks/Python.framework/Versions/"
    if marker not in resolved:
        return resolved
    prefix, suffix = resolved.split(marker, 1)
    version, separator, executable = suffix.partition("/")
    if (separator and executable.startswith("bin/python")
            and executable[len("bin/python"):].replace(".", "").isdigit()):
        candidate = (f"{prefix}{marker}{version}/Resources/Python.app/Contents/MacOS/Python")
        if Path(candidate).is_file():
            return candidate
    return resolved


def _recv_exact(endpoint: socket.socket, count: int) -> bytes:
    data = bytearray()
    while len(data) < count:
        piece = endpoint.recv(count - len(data))
        if not piece:
            raise LaunchError("worker closed protocol channel early")
        data.extend(piece)
    return bytes(data)


def _timeout(value: float | None, default: float | None) -> float:
    selected = default if value is None else value
    if isinstance(selected, bool) or not isinstance(selected, (int, float)) or not (0.01 <= selected <= 3600.0):
        raise LaunchError("worker timeout must be between 0.01 and 3600 seconds")
    return float(selected)


def _terminate_process(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    try:
        process.terminate(); process.wait(timeout=1.0)
        return
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass
    try:
        process.kill(); process.wait(timeout=1.0)
    except (ProcessLookupError, subprocess.TimeoutExpired):
        pass


def _abort_collector(collector: TrustedTraceCollector, reason: str) -> None:
    """Best-effort terminal transport abort; worker reaping still proceeds."""
    try:
        collector.abort_from_transport(reason)
    except RuntimeProtocolError:
        # It may already be aborted by the collector or finalized before a
        # post-finalization transport violation.  Either way it cannot be
        # repaired into a valid trace.
        pass


__all__ = [
    "LaunchError", "PeerCredentialStatus", "ProcessIdentity", "WorkerLaunch",
    "inspect_process", "launch_worker", "minimal_environment", "recv_json_frame",
    "send_json_frame",
]
