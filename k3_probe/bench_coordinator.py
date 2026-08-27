"""Fail-closed, model-free coordinator for K3 hardware benchmarks."""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from typing import Any, Callable, Mapping, Sequence


EXIT_LOCKED = 10
EXIT_PREFLIGHT = 11
EXIT_WARM_SERVER = 12
EXIT_CHILD = 13
EXIT_MALFORMED = 14
EXIT_CORRECTNESS = 15
EXIT_POSTFLIGHT = 16
EXIT_PUBLICATION = 17
DEFAULT_LOCK = Path("/tmp/k3-benchmark.lock")
# A child may report measurements and correctness evidence, but it must not
# author the coordinator's verdict.  Keeping these fields out of the accepted
# top-level envelope prevents a stale/broken driver from publishing e.g.
# ``decision: advance`` on a slower run.
UNTRUSTED_VERDICT_FIELDS = frozenset({"decision", "promotion_decision", "verdict"})


class CoordinatorError(Exception):
    def __init__(self, code: int, reason: str):
        super().__init__(reason)
        self.code = code
        self.reason = reason


def _utc() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    except BaseException:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)
        raise


class RunLock:
    def __init__(self, path: Path, metadata: Mapping[str, Any]):
        self.path = path
        self.metadata = metadata
        self.stream: Any = None

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            self.stream.seek(0)
            diagnostic = self.stream.read().strip()
            self.stream.close()
            raise CoordinatorError(EXIT_LOCKED, f"benchmark lock held: {diagnostic or 'metadata unavailable'}") from exc
        self.stream.seek(0)
        self.stream.truncate()
        json.dump(dict(self.metadata), self.stream, sort_keys=True)
        self.stream.write("\n")
        self.stream.flush()
        os.fsync(self.stream.fileno())
        return self

    def __exit__(self, *_: Any) -> None:
        if self.stream is not None:
            fcntl.flock(self.stream.fileno(), fcntl.LOCK_UN)
            self.stream.close()


def _run_text(command: Sequence[str]) -> str | None:
    try:
        return subprocess.run(command, text=True, capture_output=True, timeout=5, check=False).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def _swap_used_bytes() -> int | None:
    text = _run_text(("sysctl", "-n", "vm.swapusage"))
    if not text:
        return None
    import re
    match = re.search(r"used\s*=\s*([0-9.]+)([KMGTP])", text)
    if not match:
        return None
    units = {"K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40, "P": 2**50}
    return int(float(match.group(1)) * units[match.group(2)])


def _vm_pageouts() -> int | None:
    text = _run_text(("vm_stat",))
    if not text:
        return None
    import re
    match = re.search(r"Pageouts:\s+(\d+)\.", text)
    return int(match.group(1)) if match else None


def _memory_pressure() -> str:
    """Return the macOS pressure class, or unknown when the probe is absent."""
    text = _run_text(("memory_pressure", "-Q")) or _run_text(("memory_pressure",))
    if not text:
        return "unknown"
    import re
    match = re.search(
        r"(?:system-wide\s+)?memory\s+pressure\s*:\s*(normal|warn|critical)",
        text,
        flags=re.IGNORECASE,
    )
    if match:
        return match.group(1).lower()
    # Some macOS releases expose only a terse class in quiet mode.
    lowered = text.lower()
    for value in ("critical", "warn", "normal"):
        if value in lowered:
            return value
    return "unknown"


def _processes() -> list[dict[str, Any]]:
    text = _run_text(("ps", "-axo", "pid=,ppid=,etime=,state=,lstart=,command=")) or ""
    rows = []
    import re
    for line in text.splitlines():
        match = re.match(r"\s*(\d+)\s+(\d+)\s+(\S+)\s+(\S+)\s+(.{24})\s+(.*)$", line)
        if not match:
            continue
        command = match.group(6)
        # Inspect argv tokens, not the entire rendered command line. Agent
        # prompts and environment strings can contain words such as
        # ``benchmark_`` or ``k3_probe`` without owning a model process; the
        # previous substring scan falsely contaminated valid postflight runs.
        try:
            argv = shlex.split(command)
        except ValueError:
            argv = command.split()
        executable = Path(argv[0]).name if argv else ""
        # A terminal shell's ``-c`` payload is not its own argv.  Parsing the
        # payload as though it were executable arguments would rediscover
        # words from the command string (including k3_probe modules) and mark
        # the harmless parent shell as a competitor; the real child process
        # is listed separately by ps and is scanned on its own.
        if executable in {"sh", "bash", "zsh", "fish", "dash"}:
            continue
        relevant = executable in {"warm_server.py", "warm_server", "bench_coordinator.py"}
        relevant = relevant or any(
            token in {
                "k3_probe.bench_coordinator",
                "k3_probe.warm_server",
                "k3_probe.benchmark_multilayer",
            }
            or Path(token).name in {"warm_server.py", "bench_coordinator.py"}
            or (Path(token).suffix == ".py" and "k3_probe" in token and "benchmark_" in Path(token).name)
            for token in argv[1:]
        )
        if relevant:
            rows.append({"pid": int(match.group(1)), "ppid": int(match.group(2)), "elapsed": match.group(3),
                         "state": match.group(4), "start": match.group(5).strip(), "command": command})
    return rows


def probe_warm_server(socket_path: str, *, timeout: float = 5.0,
                      expected_source_root: str | None = None,
                      expected_source_fingerprint: str | None = None,
                      expected_checkpoint_fingerprint: str | None = None) -> dict[str, Any]:
    """Probe ping and stats before reusing a resident warm server."""
    try:
        from .warm_client import call
        ping = call("ping", socket_path=socket_path, timeout=timeout)
        stats = call("stats", socket_path=socket_path, timeout=timeout)
    except Exception as exc:  # noqa: BLE001 - convert wire failures to a gate
        raise CoordinatorError(EXIT_WARM_SERVER, f"warm-server probe failed: {exc}") from exc
    if ping.get("ok") is not True or stats.get("ok") is not True:
        raise CoordinatorError(EXIT_WARM_SERVER, "warm-server ping/stats did not return ok")
    identity = dict(ping.get("result") or {})
    if identity.get("ready") is not True:
        raise CoordinatorError(EXIT_WARM_SERVER, "warm-server is not ready")
    expected = {
        "source_root": expected_source_root,
        "source_fingerprint": expected_source_fingerprint,
        "checkpoint_fingerprint": expected_checkpoint_fingerprint,
    }
    for field, value in expected.items():
        if value is not None and identity.get(field) != value:
            raise CoordinatorError(EXIT_WARM_SERVER, f"warm-server {field} mismatch")
    return {"ping": ping, "stats": stats}


def system_snapshot() -> dict[str, Any]:
    return {
        "captured_at": _utc(),
        "load_average": list(os.getloadavg()),
        "swap_used_bytes": _swap_used_bytes(),
        "pageouts": _vm_pageouts(),
        "memory_pressure": _memory_pressure(),
        "processes": _processes(),
        "platform": platform.platform(),
    }


def repository_identity(root: Path) -> dict[str, Any]:
    def git(*args: str) -> str:
        result = subprocess.run(["git", "-C", str(root), *args], text=True,
                                capture_output=True, timeout=20, check=False)
        return result.stdout
    head = git("rev-parse", "HEAD").strip()
    status = git("status", "--porcelain=v1", "--untracked-files=all")
    diff = git("diff", "--binary", "HEAD")
    # `git diff` does not contain untracked-file bytes.  Hash the complete
    # tracked+untracked file set as well as git's status so edits to untracked
    # trust code cannot evade the postflight mutation check.
    listed = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others",
         "--exclude-standard", "-z"],
        capture_output=True, check=False,
    ).stdout.split(b"\0")
    digest = hashlib.sha256()
    digest.update(head.encode())
    digest.update(b"\0")
    digest.update(status.encode())
    digest.update(b"\0")
    digest.update(diff.encode())
    for raw_name in sorted(value for value in listed if value):
        relative = raw_name.decode("utf-8", errors="surrogateescape")
        path = root / relative
        digest.update(relative.encode("utf-8", errors="surrogateescape"))
        digest.update(b"\0")
        try:
            if path.is_file() and not path.is_symlink():
                with path.open("rb") as handle:
                    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(chunk)
            else:
                digest.update(b"<non-regular>")
        except OSError as exc:
            digest.update(f"<unreadable:{type(exc).__name__}>".encode())
        digest.update(b"\0")
    return {"head": head, "dirty": bool(status), "tree_state_sha256": digest.hexdigest()}


def _descendants(root: int, processes: Sequence[Mapping[str, Any]]) -> set[int]:
    descendants = {root}
    changed = True
    while changed:
        changed = False
        for row in processes:
            if row.get("ppid") in descendants and row.get("pid") not in descendants:
                descendants.add(int(row["pid"])); changed = True
    return descendants


def contamination(before: Mapping[str, Any], after: Mapping[str, Any] | None = None,
                  *, owner_pid: int, child_pid: int | None = None,
                  max_swap_growth: int = 0, max_pageouts: int = 0,
                  allowed_pids: set[int] | None = None) -> list[str]:
    current = after or before
    processes = list(current.get("processes") or [])
    allowed = _descendants(owner_pid, processes)
    if child_pid is not None:
        allowed |= _descendants(child_pid, processes)
    for pid in allowed_pids or ():
        allowed |= _descendants(int(pid), processes)
    # Process names are not an authority boundary: an unrelated coordinator
    # (or a child whose command merely contains this substring) must not be
    # exempted from contamination checks.  The only allowed processes are the
    # coordinator and its explicitly-attested child tree.
    competitors = [p for p in processes if p.get("pid") not in allowed]
    if competitors:
        return [f"undeclared competing K3 process(es): {[p.get('pid') for p in competitors]}"]
    reasons: list[str] = []
    if current.get("memory_pressure") == "critical":
        reasons.append("critical memory pressure")
    if after is not None:
        for field, allowance, label in (("swap_used_bytes", max_swap_growth, "swap"), ("pageouts", max_pageouts, "page-outs")):
            a, b = before.get(field), after.get(field)
            if isinstance(a, int) and isinstance(b, int) and b - a > allowance:
                reasons.append(f"{label} grew by {b-a}, allowance {allowance}")
    return reasons


def _parse_expected(text: str) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def parse_requirements(items: Sequence[str]) -> list[tuple[str, Any]]:
    requirements = []
    for item in items:
        if "=" not in item:
            raise ValueError(f"requirement must be path=value: {item}")
        path, value = item.split("=", 1)
        if not path or any(not part for part in path.split(".")):
            raise ValueError(f"invalid requirement path: {path}")
        requirements.append((path, _parse_expected(value)))
    return requirements


def check_requirements(candidate: Mapping[str, Any], requirements: Sequence[tuple[str, Any]]) -> list[str]:
    failures = []
    for path, expected in requirements:
        value: Any = candidate
        for part in path.split("."):
            if not isinstance(value, Mapping) or part not in value:
                failures.append(f"missing {path}"); break
            value = value[part]
        else:
            if value != expected:
                failures.append(f"{path}: expected {expected!r}, got {value!r}")
    return failures


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(value), sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _progress(path: Path, state: str, started: float,
              *, history: Path | None = None, **extra: Any) -> None:
    document = {"schema": "k3.benchmark.progress.v1", "state": state,
                "updated_at": _utc(), "elapsed_seconds": time.monotonic() - started,
                **extra}
    _atomic_json(path, document)
    if history is not None:
        _append_jsonl(history, document)


def _terminate_group(child: subprocess.Popen[Any]) -> None:
    """Terminate, then force-kill and reap an entire benchmark process group."""
    if child.poll() is not None:
        child.wait()
        return
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGTERM)
    try:
        child.wait(timeout=5)
        return
    except subprocess.TimeoutExpired:
        pass
    with contextlib.suppress(ProcessLookupError):
        os.killpg(child.pid, signal.SIGKILL)
    try:
        child.wait(timeout=5)
    except subprocess.TimeoutExpired as exc:
        raise CoordinatorError(EXIT_CHILD, "child process group could not be reaped") from exc


def run_coordinated(*, name: str, result: Path, progress: Path, command: Sequence[str],
                    requirements: Sequence[tuple[str, Any]], lock_path: Path = DEFAULT_LOCK,
                    replace: bool = False, timeout: float | None = None,
                    snapshot_provider: Callable[[], Mapping[str, Any]] = system_snapshot,
                    max_swap_growth: int = 0, max_pageouts: int = 0,
                    progress_history: Path | None = None,
                    warm_socket: str | None = None,
                    warm_probe_timeout: float = 5.0,
                    expected_source_root: str | None = None,
                    expected_source_fingerprint: str | None = None,
                    expected_checkpoint_fingerprint: str | None = None,
                    repository_root: Path | None = None) -> int:
    started = time.monotonic()
    root = (repository_root or Path.cwd()).resolve()
    run_id = uuid.uuid4().hex
    if progress_history is None:
        progress_history = progress.with_name(progress.name + ".jsonl")
    metadata = {"schema": "k3.benchmark.lock.v1", "run_id": run_id,
                "pid": os.getpid(), "parent_pid": os.getppid(),
                "process_start_time": time.time(), "name": name, "command": list(command),
                "repository_root": str(root), "acquired_at": _utc()}
    try:
        _progress(progress, "acquiring_lock", started, history=progress_history, benchmark=name,
                  run_id=run_id)
        with RunLock(lock_path, metadata):
            _progress(progress, "preflight", started, history=progress_history, benchmark=name,
                      run_id=run_id)
            if result.exists() and not replace:
                raise CoordinatorError(EXIT_PREFLIGHT, f"result already exists: {result}")
            before = dict(snapshot_provider())
            warm_identity = None
            warm_server_pids: set[int] = set()
            if warm_socket is not None:
                warm_identity = probe_warm_server(
                    warm_socket,
                    timeout=warm_probe_timeout,
                    expected_source_root=expected_source_root,
                    expected_source_fingerprint=expected_source_fingerprint,
                    expected_checkpoint_fingerprint=expected_checkpoint_fingerprint,
                )
                before["warm_server"] = warm_identity
                # A resident warm server is an explicitly declared part of
                # this benchmark.  It is allowed only when its PID came from
                # the live socket identity probe; unrelated model processes
                # remain contamination failures.
                server_pid = (warm_identity.get("ping", {}).get("result", {})
                              if isinstance(warm_identity, Mapping) else {}).get("server_pid")
                if isinstance(server_pid, int) and server_pid > 0:
                    warm_server_pids.add(server_pid)
            source_before = repository_identity(root)
            reasons = contamination(before, owner_pid=os.getpid(), allowed_pids=warm_server_pids)
            if reasons:
                raise CoordinatorError(EXIT_PREFLIGHT, "; ".join(reasons))
            run_dir = Path(tempfile.mkdtemp(prefix=f"k3-bench-{name}-"))
            candidate_path = run_dir / "candidate.json"
            environment = os.environ.copy()
            environment["K3_BENCH_CANDIDATE_RESULT"] = str(candidate_path)
            environment["K3_BENCH_RUN_DIR"] = str(run_dir)
            environment["K3_BENCH_RUN_ID"] = run_id
            _progress(progress, "running_child", started, history=progress_history,
                      benchmark=name, run_id=run_id, run_directory=str(run_dir))
            child_started = time.monotonic()
            try:
                child = subprocess.Popen(list(command), env=environment, start_new_session=True)
                _progress(progress, "running_child", started, history=progress_history,
                          benchmark=name, run_id=run_id, child_pid=child.pid,
                          run_directory=str(run_dir))
                returncode = child.wait(timeout=timeout)
                child_elapsed_seconds = time.monotonic() - child_started
            except subprocess.TimeoutExpired as exc:
                _terminate_group(child)
                raise CoordinatorError(EXIT_CHILD, "child timed out") from exc
            except KeyboardInterrupt as exc:
                _terminate_group(child)
                raise CoordinatorError(EXIT_CHILD, "coordinator interrupted") from exc
            if returncode != 0:
                raise CoordinatorError(EXIT_CHILD, f"child exited {returncode}")
            _progress(progress, "correctness", started, history=progress_history,
                      benchmark=name, run_id=run_id, child_pid=child.pid)
            try:
                candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CoordinatorError(EXIT_MALFORMED, f"candidate JSON unavailable or malformed: {exc}") from exc
            if not isinstance(candidate, dict):
                raise CoordinatorError(EXIT_MALFORMED, "candidate JSON must be an object")
            verdict_fields = sorted(UNTRUSTED_VERDICT_FIELDS.intersection(candidate))
            if verdict_fields:
                raise CoordinatorError(
                    EXIT_CORRECTNESS,
                    "candidate-authored verdict fields are forbidden: "
                    + ", ".join(verdict_fields),
                )
            failures = check_requirements(candidate, requirements)
            if failures:
                raise CoordinatorError(EXIT_CORRECTNESS, "; ".join(failures))
            semantic_validation = None
            if "performance_claim" in candidate:
                from .performance_claims import validate_performance_claim
                claim = candidate.get("performance_claim")
                if not isinstance(claim, Mapping):
                    raise CoordinatorError(EXIT_CORRECTNESS, "performance_claim must be an object")
                sessions = claim.get("sessions")
                attested = isinstance(sessions, list) and bool(sessions) and all(
                    isinstance(session, Mapping)
                    and session.get("coordinator_produced") is True
                    and session.get("process_id") == child.pid
                    and session.get("lock_run_id") == run_id
                    for session in sessions
                )
                semantic_validation = validate_performance_claim(
                    claim,
                    trusted_evidence={
                        "verified": attested,
                        "coordinator": True,
                        "process_id_match": attested,
                        "lock_run_id_match": attested,
                        "run_id": run_id,
                        "child_pid": child.pid,
                    },
                )
                if not semantic_validation["valid"]:
                    raise CoordinatorError(EXIT_CORRECTNESS, "invalid performance claim semantics")
            _progress(progress, "postflight", started, history=progress_history,
                      benchmark=name, run_id=run_id, child_pid=child.pid)
            after = dict(snapshot_provider())
            if warm_socket is not None:
                after["warm_server"] = probe_warm_server(
                    warm_socket,
                    timeout=warm_probe_timeout,
                    expected_source_root=expected_source_root,
                    expected_source_fingerprint=expected_source_fingerprint,
                    expected_checkpoint_fingerprint=expected_checkpoint_fingerprint,
                )
            source_after = repository_identity(root)
            if source_after != source_before:
                raise CoordinatorError(EXIT_POSTFLIGHT, "benchmark child mutated repository state")
            reasons = contamination(before, after, owner_pid=os.getpid(), child_pid=child.pid,
                                    max_swap_growth=max_swap_growth, max_pageouts=max_pageouts,
                                    allowed_pids=warm_server_pids)
            if reasons:
                raise CoordinatorError(EXIT_POSTFLIGHT, "; ".join(reasons))
            published = dict(candidate)
            if semantic_validation is not None:
                published["performance_claim_validation"] = semantic_validation
            published["coordinator"] = {"schema": "k3.benchmark.provenance.v1", "benchmark": name,
                "command": list(command), "pid": os.getpid(), "child_pid": child.pid,
                "run_id": run_id,
                "started_at": metadata["acquired_at"], "completed_at": _utc(),
                # This is the only wall clock used for an end-to-end claim
                # produced by this coordinator.  It brackets the entire child
                # process, including its warm-socket session, and is therefore
                # conservative (startup/serialization can only make it
                # larger).  Candidate-reported timers remain diagnostics.
                "timing": {
                    "clock": "coordinator.time.monotonic",
                    "child_wall_seconds": child_elapsed_seconds,
                    "candidate_timers_are_untrusted": True,
                },
                "repository_root": str(root), "requirements": [{"path": p, "expected": v} for p, v in requirements],
                "preflight": before, "postflight": after}
            if semantic_validation is not None:
                published["coordinator"]["trust_attestation"] = {
                    "verified": semantic_validation.get("trusted_evidence") is True,
                    "process_id_match": semantic_validation.get("trusted_evidence") is True,
                    "lock_run_id_match": semantic_validation.get("trusted_evidence") is True,
                    "child_pid": child.pid,
                    "run_id": run_id,
                }
            published["coordinator"]["source_identity"] = source_before
            _progress(progress, "publishing", started, history=progress_history,
                      benchmark=name, run_id=run_id)
            try:
                _atomic_json(result, published)
            except OSError as exc:
                raise CoordinatorError(EXIT_PUBLICATION, str(exc)) from exc
            _progress(progress, "complete", started, history=progress_history,
                      benchmark=name, run_id=run_id, result=str(result))
            return 0
    except CoordinatorError as exc:
        _progress(progress, "failed", started, history=progress_history, benchmark=name,
                  run_id=run_id, exit_code=exc.code, reason=exc.reason)
        return exc.code


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    run = sub.add_parser("run")
    run.add_argument("--name", required=True)
    run.add_argument("--result", type=Path, required=True)
    run.add_argument("--progress", type=Path, required=True)
    run.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    run.add_argument("--require", action="append", default=[])
    run.add_argument("--timeout", type=float)
    run.add_argument("--replace", action="store_true")
    run.add_argument("--max-swap-growth", type=int, default=0)
    run.add_argument("--max-pageouts", type=int, default=0)
    run.add_argument("--progress-history", type=Path)
    run.add_argument("--warm-socket")
    run.add_argument("--warm-probe-timeout", type=float, default=5.0)
    run.add_argument("--expected-source-root")
    run.add_argument("--expected-source-fingerprint")
    run.add_argument("--expected-checkpoint-fingerprint")
    run.add_argument("command", nargs=argparse.REMAINDER)
    status = sub.add_parser("status"); status.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    doctor = sub.add_parser("doctor"); doctor.add_argument("--lock", type=Path, default=DEFAULT_LOCK)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.action == "status":
        metadata: Any = None
        with contextlib.suppress(OSError, json.JSONDecodeError): metadata = json.loads(args.lock.read_text())
        probe = args.lock.open("a+")
        try:
            try: fcntl.flock(probe.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB); held = False
            except BlockingIOError: held = True
        finally: probe.close()
        print(json.dumps({"held": held, "metadata": metadata}, indent=2)); return 0
    if args.action == "doctor":
        snapshot = system_snapshot(); reasons = contamination(snapshot, owner_pid=os.getpid())
        print(json.dumps({"healthy": not reasons, "reasons": reasons, "snapshot": snapshot}, indent=2))
        return 0 if not reasons else EXIT_PREFLIGHT
    command = list(args.command)
    if command and command[0] == "--": command.pop(0)
    if not command:
        print("bench_coordinator: child command required after --", file=sys.stderr); return EXIT_CHILD
    try: requirements = parse_requirements(args.require)
    except ValueError as exc:
        print(f"bench_coordinator: {exc}", file=sys.stderr); return EXIT_CORRECTNESS
    return run_coordinated(name=args.name, result=args.result, progress=args.progress, command=command,
                           requirements=requirements, lock_path=args.lock, replace=args.replace,
                           timeout=args.timeout, max_swap_growth=args.max_swap_growth,
                           max_pageouts=args.max_pageouts, progress_history=args.progress_history,
                           warm_socket=args.warm_socket, warm_probe_timeout=args.warm_probe_timeout,
                           expected_source_root=args.expected_source_root,
                           expected_source_fingerprint=args.expected_source_fingerprint,
                           expected_checkpoint_fingerprint=args.expected_checkpoint_fingerprint)


if __name__ == "__main__":
    raise SystemExit(main())
