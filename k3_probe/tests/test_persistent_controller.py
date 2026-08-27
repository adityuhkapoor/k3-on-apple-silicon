import json
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

from k3_probe.persistent_controller import (
    ControllerError, PersistentController, _decision_output, _quota_error,
)


def config(tmp_path: Path) -> dict:
    repo = tmp_path / "repo"
    repo.mkdir()
    prompt = tmp_path / "prompt.txt"
    prompt.write_text("Choose the next evidence-producing action.")
    return {
        "repo_root": str(repo), "control_dir": str(tmp_path / "control"),
        "fable_prompt": str(prompt), "api_budget_usd": 5,
        "max_iterations": 2,
    }


def completed(code=0, stdout="{}", stderr=""):
    return subprocess.CompletedProcess([], code, stdout, stderr)


def fake_claude(tmp_path: Path, body: str) -> Path:
    path = tmp_path / "fake_claude.py"
    path.write_text("#!/usr/bin/env python3\n" + body)
    path.chmod(0o755)
    return path


def test_init_is_durable_and_idempotent(tmp_path):
    controller = PersistentController(config(tmp_path))
    first = controller.initialize()
    second = controller.initialize()
    assert first == second
    assert first["status"] == "needs_fable"
    assert (tmp_path / "control" / "evidence_index.json").exists()


def test_subscription_quota_falls_back_to_api(tmp_path):
    calls = []
    controller = None

    def runner(command, **kwargs):
        calls.append(kwargs["env"].get("ANTHROPIC_API_KEY"))
        if len(calls) == 1:
            return completed(1, stderr="You hit your usage limit; resets at 1pm")
        decision = json.dumps({"action": "blocked", "reason": "done"})
        return completed(stdout=json.dumps({"result": decision, "total_cost_usd": 0.25}))

    controller = PersistentController(config(tmp_path), runner=runner, key_loader=lambda: "anthropic-test-key-long")
    controller.initialize()
    decision = controller.run_fable()
    assert decision["action"] == "blocked"
    assert calls == [None, "anthropic-test-key-long"]
    assert controller.state()["api_spend_usd"] == 0.25


def test_real_claude_session_limit_envelope_falls_back_to_api(tmp_path):
    calls = []
    quota_envelope = {
        "is_error": True,
        "terminal_reason": "api_error",
        "api_error_status": 429,
        "result": "You've hit your session limit · resets 5:20pm (America/New_York)",
        "total_cost_usd": 0,
    }
    paid_envelope = {
        "is_error": False,
        "result": json.dumps({"action": "blocked", "reason": "test complete"}),
        "total_cost_usd": 0.37,
    }

    def runner(command, **kwargs):
        calls.append(kwargs["env"].get("ANTHROPIC_API_KEY"))
        if len(calls) == 1:
            return completed(1, stdout=json.dumps(quota_envelope))
        return completed(0, stdout=json.dumps(paid_envelope))

    controller = PersistentController(
        config(tmp_path), runner=runner, key_loader=lambda: "anthropic-test-key-long",
    )
    controller.initialize()
    assert controller.run_fable()["action"] == "blocked"
    assert calls == [None, "anthropic-test-key-long"]
    assert controller.state()["api_spend_usd"] == 0.37
    costs = [json.loads(line) for line in controller.cost_path.read_text().splitlines()]
    assert costs[-1]["provider"] == "anthropic_api"
    assert costs[-1]["reported_cost_usd"] == 0.37


def test_real_subprocess_session_limit_falls_back_to_api(tmp_path):
    claude = fake_claude(tmp_path, r'''
import json, os
if not os.environ.get("ANTHROPIC_API_KEY"):
    print(json.dumps({"is_error": True, "api_error_status": 429,
        "result": "You've hit your session limit · resets 5:20pm",
        "total_cost_usd": 0}))
    raise SystemExit(1)
print(json.dumps({"is_error": False, "total_cost_usd": 0.19,
    "result": json.dumps({"action": "blocked", "reason": "done"})}))
''')
    cfg = config(tmp_path)
    cfg["claude_executable"] = str(claude)
    controller = PersistentController(cfg, key_loader=lambda: "anthropic-real-subprocess-test")
    controller.initialize()
    assert controller.run_fable()["action"] == "blocked"
    assert controller.state()["api_spend_usd"] == 0.19
    assert json.loads((controller.root / "fable_turn_0000.json").read_text())["api"] is True


def test_nonquota_failure_does_not_spend_api(tmp_path):
    controller = PersistentController(config(tmp_path), runner=lambda *a, **k: completed(1, stderr="MCP failed"),
                                      key_loader=lambda: (_ for _ in ()).throw(AssertionError()))
    controller.initialize()
    with pytest.raises(Exception, match="Fable failed"):
        controller.run_fable()
    assert controller.state()["api_spend_usd"] == 0
    assert controller.state()["status"] == "needs_fable"
    assert controller.state()["active_action"] is None


def test_real_subprocess_fable_timeout_is_recoverable(tmp_path):
    claude = fake_claude(tmp_path, "import time\ntime.sleep(2)\n")
    cfg = config(tmp_path)
    cfg.update({"claude_executable": str(claude), "fable_timeout_seconds": 0.05})
    controller = PersistentController(cfg)
    controller.initialize()
    with pytest.raises(subprocess.TimeoutExpired):
        controller.run_fable()
    assert controller.state()["status"] == "needs_fable"
    assert controller.state()["active_action"] is None


def test_luna_result_is_indexed_and_returns_to_fable(tmp_path):
    controller = PersistentController(config(tmp_path), runner=lambda *a, **k: completed(stdout="implemented"))
    controller.initialize()
    controller.run_luna({"action": "luna", "experiment_id": "x", "prompt": "build x"})
    assert controller.state()["status"] == "needs_fable"
    evidence = json.loads(controller.evidence_path.read_text())
    assert evidence["artifacts"][0]["kind"] == "luna_result"


def test_luna_timeout_is_saved_as_evidence_and_clears_running_state(tmp_path):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"], output="partial")
    controller = PersistentController(config(tmp_path), runner=timeout)
    controller.initialize()
    controller.run_luna({"action": "luna", "experiment_id": "slow", "prompt": "x", "timeout_seconds": 1})
    assert controller.state()["status"] == "needs_fable"
    artifact = tmp_path / "control" / "experiments" / "slow" / "luna_result.json"
    assert json.loads(artifact.read_text())["timed_out"] is True


def test_benchmark_timeout_is_saved_as_evidence_and_clears_running_state(tmp_path, monkeypatch):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"], stderr="deadline")
    controller = PersistentController(config(tmp_path), runner=timeout)
    controller.initialize()
    monkeypatch.setattr(controller, "_safe_benchmark_command", lambda decision: ["fake-python", "driver.py"])
    decision = {
        "action": "benchmark", "experiment_id": "slow_bench", "source_experiment_id": "source",
        "command": ["ignored", "ignored.py"], "requirements": sorted({
            "status=complete", "exact=true", "checks.token=true", "checks.logits=true",
            "checks.routes=true", "checks.kda=true", "checks.mla=true", "fallback_used=false",
            'performance_claim.schema_version="1"',
        }), "timeout_seconds": 1,
    }
    controller.run_benchmark(decision)
    assert controller.state()["status"] == "needs_fable"
    artifact = controller.root / "artifacts" / "slow_bench.controller.json"
    assert json.loads(artifact.read_text())["timed_out"] is True


def test_quota_classifier_is_specific():
    assert _quota_error("usage limit reached; resets at 2")
    assert _quota_error("You've hit your session limit · resets 5:20pm")
    assert not _quota_error("connector startup timed out")


def test_decision_output_accepts_one_fenced_decision():
    decision = {"action": "luna", "experiment_id": "x", "prompt": "inspect"}
    text = "Useful explanation.\n```json\n" + json.dumps(decision) + "\n```"
    assert _decision_output(text) == decision


def test_decision_output_rejects_ambiguous_decisions():
    text = json.dumps({"action": "blocked"}) + "\n" + json.dumps({"action": "complete"})
    assert _decision_output(text) is None


def test_malformed_fable_decision_does_not_leave_running_checkpoint(tmp_path):
    envelope = {"result": "analysis only; no decision", "total_cost_usd": 0}
    controller = PersistentController(
        config(tmp_path), runner=lambda *a, **k: completed(stdout=json.dumps(envelope)),
    )
    controller.initialize()
    with pytest.raises(ControllerError, match="exactly one JSON decision"):
        controller.run_fable()
    assert controller.state()["status"] == "needs_fable"
    assert controller.state()["active_action"] is None


def test_experiment_id_and_benchmark_gates_fail_closed():
    with pytest.raises(ControllerError):
        PersistentController._validate_decision({"action": "luna", "experiment_id": "../escape", "prompt": "x"})
    with pytest.raises(ControllerError, match="mandatory gates"):
        PersistentController._validate_decision({"action": "benchmark", "experiment_id": "safe", "source_experiment_id": "source", "command": ["x"], "requirements": []})


def test_unknown_api_cost_disables_paid_fallback(tmp_path):
    calls = 0
    def runner(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 1:
            return completed(1, stderr="usage limit reached")
        return completed(stdout=json.dumps({"result": json.dumps({"action": "blocked", "reason": "x"})}))
    controller = PersistentController(config(tmp_path), runner=runner, key_loader=lambda: "anthropic-test-key-long")
    controller.initialize()
    with pytest.raises(ControllerError, match="cost is unknown"):
        controller.run_fable()
    assert controller.state()["status"] == "budget_exhausted"


def test_unattended_mode_is_disabled_by_default(tmp_path):
    controller = PersistentController(config(tmp_path))
    with pytest.raises(ControllerError, match="unattended run is disabled"):
        controller.run()


def test_decide_pauses_before_action_execution(tmp_path):
    controller = None
    calls = []
    def runner(command, **kwargs):
        calls.append(command)
        decision = {"action": "luna", "experiment_id": "candidate", "prompt": "build"}
        return completed(stdout=json.dumps({"result": json.dumps(decision)}))
    controller = PersistentController(config(tmp_path), runner=runner)
    state = controller.decide()
    assert state["status"] == "decision_pending"
    assert len(calls) == 1
    assert Path(state["pending_decision"]).exists()


def test_unattended_restart_resumes_interrupted_luna_without_new_fable_call(tmp_path):
    cfg = config(tmp_path)
    cfg.update({"allow_unattended": True, "max_iterations": 1})
    calls = []
    controller = PersistentController(
        cfg, runner=lambda command, **kwargs: (calls.append(command) or completed(stdout="ok")),
    )
    controller.initialize()
    decision = {"action": "luna", "experiment_id": "resume_me", "prompt": "continue"}
    decision_path = controller.root / "decision_0000.json"
    decision_path.write_text(json.dumps(decision))
    controller._save(
        status="running_luna", active_action="resume_me", pending_decision=str(decision_path),
    )
    controller.run()
    assert len(calls) == 1
    assert calls[0][0:4] == ["codex", "exec", "-m", "gpt-5.6-luna"]
    assert (controller.root / "experiments" / "resume_me" / "luna_result.json").exists()
    assert controller.state()["controller_pid"] is None


def test_unattended_restart_blocks_if_interrupted_action_lost_its_decision(tmp_path):
    cfg = config(tmp_path)
    cfg.update({"allow_unattended": True, "max_iterations": 1})
    controller = PersistentController(cfg, runner=lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    controller.initialize()
    controller._save(status="running_benchmark", active_action="lost", pending_decision=None)
    state = controller.run()
    assert state["status"] == "blocked"
    assert "lacks recoverable decision" in state["next_action"]
    assert controller.state()["controller_pid"] is None


def test_real_process_lock_rejects_duplicate_controller(tmp_path):
    claude = fake_claude(tmp_path, r'''
import json, time
time.sleep(1.0)
print(json.dumps({"total_cost_usd": 0,
    "result": json.dumps({"action": "blocked", "reason": "done"})}))
''')
    cfg = config(tmp_path)
    cfg.update({"claude_executable": str(claude), "allow_unattended": True, "max_iterations": 1})
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(cfg))
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    command = [
        sys.executable, "-m", "k3_probe.persistent_controller", "run", "--config", str(config_path),
    ]
    first = subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env,
    )
    try:
        lock_path = tmp_path / "control" / "controller.lock"
        deadline = time.time() + 3
        while time.time() < deadline:
            if lock_path.exists() and PersistentController(cfg).health()["runtime"]["active"]:
                break
            time.sleep(0.02)
        else:
            pytest.fail("first controller never became observably active")
        duplicate = subprocess.run(command, capture_output=True, text=True, env=env, timeout=3)
        assert duplicate.returncode == 1
        assert "another persistent controller owns the loop" in duplicate.stderr
        assert first.wait(timeout=4) == 0
    finally:
        if first.poll() is None:
            first.terminate()
            first.wait(timeout=3)
    health = PersistentController(cfg).health()["runtime"]
    assert health["active"] is False
    assert health["lock_held"] is False
