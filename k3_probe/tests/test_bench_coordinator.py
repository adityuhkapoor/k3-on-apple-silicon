from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

from k3_probe import bench_coordinator as bc


def clean_snapshot(**overrides):
    value = {"processes": [], "memory_pressure": "normal", "swap_used_bytes": 0, "pageouts": 0}
    value.update(overrides)
    return value


def child_command(payload="{\"status\":\"complete\",\"exact\":true}", exit_code=0):
    code = "import os,pathlib,sys; pathlib.Path(os.environ['K3_BENCH_CANDIDATE_RESULT']).write_text(sys.argv[1]); raise SystemExit(int(sys.argv[2]))"
    return [sys.executable, "-c", code, payload, str(exit_code)]


def run(tmp_path: Path, **kwargs):
    values = dict(name="unit", result=tmp_path / "result.json", progress=tmp_path / "progress.json",
                  command=child_command(), requirements=bc.parse_requirements(["status=complete", "exact=true"]),
                  lock_path=tmp_path / "lock", snapshot_provider=clean_snapshot)
    values.update(kwargs)
    return bc.run_coordinated(**values), values


def test_success_publishes_atomically_with_provenance(tmp_path):
    code, values = run(tmp_path)
    assert code == 0
    result = json.loads(values["result"].read_text())
    assert result["exact"] is True
    assert result["coordinator"]["benchmark"] == "unit"
    assert json.loads(values["progress"].read_text())["state"] == "complete"
    history = values["progress"].with_name(values["progress"].name + ".jsonl")
    states = [json.loads(line)["state"] for line in history.read_text().splitlines()]
    assert states[0] == "acquiring_lock" and states[-1] == "complete"
    assert result["coordinator"]["run_id"]
    timing = result["coordinator"]["timing"]
    assert timing["clock"] == "coordinator.time.monotonic"
    assert timing["child_wall_seconds"] > 0
    assert timing["candidate_timers_are_untrusted"] is True


def test_candidate_authored_verdict_is_rejected(tmp_path):
    payload = '{"status":"complete","exact":true,"decision":"advance"}'
    code, values = run(tmp_path, command=child_command(payload))
    assert code == bc.EXIT_CORRECTNESS
    assert not values["result"].exists()


def test_stale_metadata_is_recoverable(tmp_path):
    lock = tmp_path / "lock"; lock.write_text('{"pid":999999}')
    code, _ = run(tmp_path, lock_path=lock)
    assert code == 0


def test_live_kernel_lock_is_not_stolen(tmp_path):
    lock = tmp_path / "lock"
    helper = subprocess.Popen([sys.executable, "-c",
        "import fcntl,sys,time; f=open(sys.argv[1],'w'); fcntl.flock(f,fcntl.LOCK_EX); print('ready',flush=True); time.sleep(10)", str(lock)], stdout=subprocess.PIPE, text=True)
    assert helper.stdout.readline().strip() == "ready"
    try:
        code, values = run(tmp_path, lock_path=lock)
        assert code == bc.EXIT_LOCKED
        assert not values["result"].exists()
    finally:
        helper.terminate(); helper.wait()


def test_child_failure_malformed_and_correctness_fail_closed(tmp_path):
    code, values = run(tmp_path / "exit", command=child_command(exit_code=3))
    assert code == bc.EXIT_CHILD and not values["result"].exists()
    code, values = run(tmp_path / "bad", command=child_command("not json"))
    assert code == bc.EXIT_MALFORMED and not values["result"].exists()
    code, values = run(tmp_path / "wrong", command=child_command('{"status":"complete","exact":false}'))
    assert code == bc.EXIT_CORRECTNESS and not values["result"].exists()


def test_timeout_fails_without_publication(tmp_path):
    command = [sys.executable, "-c", "import time; time.sleep(10)"]
    code, values = run(tmp_path, command=command, timeout=.05)
    assert code == bc.EXIT_CHILD and not values["result"].exists()


def test_preflight_and_postflight_contamination(tmp_path):
    competitor = {"pid": 777777, "ppid": 1, "command": "python k3_probe/benchmark_real.py"}
    code, values = run(tmp_path / "pre", snapshot_provider=lambda: clean_snapshot(processes=[competitor]))
    assert code == bc.EXIT_PREFLIGHT and not values["result"].exists()
    snapshots = iter([clean_snapshot(), clean_snapshot(swap_used_bytes=5)])
    code, values = run(tmp_path / "post", snapshot_provider=lambda: next(snapshots))
    assert code == bc.EXIT_POSTFLIGHT and not values["result"].exists()


def test_unrelated_coordinator_is_not_exempt_from_contamination():
    competitor = {"pid": 777778, "ppid": 1, "command": "python -m k3_probe.bench_coordinator run"}
    reasons = bc.contamination(
        clean_snapshot(processes=[competitor]), owner_pid=os.getpid()
    )
    assert reasons and "777778" in reasons[0]


def test_declared_warm_server_pid_is_allowed_but_other_models_are_not():
    warm = {"pid": 777779, "ppid": 1, "command": "python k3_probe/warm_server.py"}
    other = {"pid": 777780, "ppid": 1, "command": "python k3_probe/warm_server.py"}
    reasons = bc.contamination(
        clean_snapshot(processes=[warm, other]),
        owner_pid=os.getpid(),
        allowed_pids={warm["pid"]},
    )
    assert reasons and "777780" in reasons[0] and "777779" not in reasons[0]


def test_process_scan_ignores_agent_prompt_text(monkeypatch):
    fable = (
        "  101 1 00:01 S Sat Aug  1 22:00:00 2026 "
        "claude -p '# benchmark_ k3_probe.bench_coordinator text'"
    )
    warm = (
        "  102 1 00:01 S Sat Aug  1 22:00:00 2026 "
        "python /tmp/k3_probe/warm_server.py --socket /tmp/x"
    )
    monkeypatch.setattr(bc, "_run_text", lambda _command: fable + "\n" + warm)
    rows = bc._processes()
    assert [row["pid"] for row in rows] == [102]


def test_process_scan_ignores_shell_wrapper_payload(monkeypatch):
    shell = (
        "  103 1 00:01 S Sat Aug  1 22:00:00 2026 "
        "/bin/zsh -c PYTHONPATH=. python -m k3_probe.bench_coordinator doctor"
    )
    monkeypatch.setattr(bc, "_run_text", lambda _command: shell)
    assert bc._processes() == []


def test_memory_pressure_probe_parses_macos_output(monkeypatch):
    monkeypatch.setattr(
        bc, "_run_text",
        lambda command: "System-wide memory pressure: Normal" if command[0] == "memory_pressure" else None,
    )
    assert bc._memory_pressure() == "normal"


def test_repository_identity_hashes_untracked_bytes(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.email", "test@example.invalid"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "config", "user.name", "Test"], check=True)
    tracked = tmp_path / "tracked.txt"; tracked.write_text("tracked")
    subprocess.run(["git", "-C", str(tmp_path), "add", "tracked.txt"], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "commit", "-qm", "init"], check=True)
    untracked = tmp_path / "trust_module.py"; untracked.write_text("VALUE = 1\n")
    first = bc.repository_identity(tmp_path)["tree_state_sha256"]
    untracked.write_text("VALUE = 2\n")
    second = bc.repository_identity(tmp_path)["tree_state_sha256"]
    assert first != second


def test_warm_probe_requires_ping_and_stats(monkeypatch):
    responses = {
        "ping": {"ok": True, "result": {"ready": True, "source_root": "/repo"}},
        "stats": {"ok": True, "result": {"resident_cache_stats": {}}},
    }
    monkeypatch.setattr("k3_probe.warm_client.call", lambda cmd, **kwargs: responses[cmd])
    identity = bc.probe_warm_server("/tmp/fake.sock", expected_source_root="/repo")
    assert identity["ping"]["result"]["ready"] is True


def test_existing_result_preserved_without_replace(tmp_path):
    result = tmp_path / "result.json"; result.write_text('{"old":true}\n')
    code, _ = run(tmp_path, result=result)
    assert code == bc.EXIT_PREFLIGHT
    assert json.loads(result.read_text()) == {"old": True}


def test_paths_and_arguments_are_not_shell_evaluated(tmp_path):
    spaced = tmp_path / "space dir"; spaced.mkdir()
    payload = '{"status":"complete","exact":true,"argument":"a; touch SHOULD_NOT_EXIST"}'
    code, values = run(spaced, command=child_command(payload))
    assert code == 0
    assert not Path("SHOULD_NOT_EXIST").exists()
    assert json.loads(values["result"].read_text())["argument"].startswith("a;")


def test_requirement_parser_is_typed_and_missing_fails():
    assert bc.parse_requirements(["a=true", "b=3", "c=text"]) == [("a", True), ("b", 3), ("c", "text")]
    assert bc.check_requirements({"a": {}}, [("a.b", True)]) == ["missing a.b"]


def test_status_cli_reports_live_kernel_state(tmp_path, capsys):
    assert bc.main(["status", "--lock", str(tmp_path / "lock")]) == 0
    assert json.loads(capsys.readouterr().out)["held"] is False
