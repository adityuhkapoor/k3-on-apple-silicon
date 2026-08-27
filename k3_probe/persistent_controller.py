"""Persistent Fable/Luna experiment controller.

The controller is intentionally model-agnostic.  Fable writes one small decision
document per turn; the controller executes exactly one bounded Luna task or one
lock-protected benchmark and then returns the evidence to Fable.  All state is
durable, so quota failures and process restarts do not restart the research loop.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence


SCHEMA = "k3.persistent-controller.v1"
TERMINAL = {"complete", "blocked", "budget_exhausted"}
QUOTA_PATTERNS = (
    r"usage limit", r"rate limit.*reset", r"quota", r"hit your limit",
    r"hit your (?:session|usage) limit", r"resets at", r"credit balance.*too low",
)
EXPERIMENT_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
MANDATORY_BENCHMARK_REQUIREMENTS = {
    "status=complete", "exact=true", "checks.token=true", "checks.logits=true",
    "checks.routes=true", "checks.kda=true", "checks.mla=true", "fallback_used=false",
    "performance_claim.schema_version=\"1\"",
}


class ControllerError(RuntimeError):
    pass


def _utc() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, raw = tempfile.mkstemp(prefix=f".{path.name}.", dir=path.parent)
    tmp = Path(raw)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _append_jsonl(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(value, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _quota_error(text: str) -> bool:
    lowered = text.lower()
    return any(re.search(pattern, lowered) for pattern in QUOTA_PATTERNS)


def _json_output(text: str) -> Mapping[str, Any] | None:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, Mapping) else None


def _decision_output(text: str) -> Mapping[str, Any] | None:
    """Accept a plain decision or one JSON object embedded in model prose."""
    direct = _json_output(text)
    if direct and direct.get("action") in {"luna", "benchmark", "complete", "blocked"}:
        return direct
    decoder = json.JSONDecoder()
    candidates: list[Mapping[str, Any]] = []
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except json.JSONDecodeError:
            continue
        if isinstance(value, Mapping) and value.get("action") in {
            "luna", "benchmark", "complete", "blocked",
        }:
            candidates.append(value)
    return candidates[0] if len(candidates) == 1 else None


def _cost(document: Mapping[str, Any] | None) -> float:
    if not document:
        return 0.0
    value = document.get("total_cost_usd", 0.0)
    return float(value) if isinstance(value, (int, float)) and value >= 0 else 0.0


class PersistentController:
    def __init__(
        self,
        config: Mapping[str, Any],
        *,
        runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        key_loader: Callable[[], str] | None = None,
    ) -> None:
        self.config = dict(config)
        self.repo = Path(self.config["repo_root"]).resolve()
        self.root = Path(self.config["control_dir"]).resolve()
        self.runner = runner
        self.key_loader = key_loader or self._keychain_key
        self.state_path = self.root / "controller_checkpoint.json"
        self.decision_path = self.root / "decision.json"
        self.evidence_path = self.root / "evidence_index.json"
        self.ledger_path = self.root / "experiment_ledger.jsonl"
        self.cost_path = self.root / "cost_ledger.jsonl"
        self.progress_path = self.root / "progress.log"

    def initialize(self) -> Mapping[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        os.chmod(self.root, 0o700)
        if not self.state_path.exists():
            _atomic_json(self.state_path, {
                "schema": SCHEMA,
                "status": "needs_fable",
                "iteration": 0,
                "api_spend_usd": 0.0,
                "active_action": None,
                "last_evidence": None,
                "next_action": "ask Fable for the first bounded decision",
                "updated_at": _utc(),
            })
        if not self.evidence_path.exists():
            _atomic_json(self.evidence_path, {"schema": SCHEMA, "artifacts": []})
        for path in (self.ledger_path, self.cost_path, self.progress_path):
            path.touch(exist_ok=True)
        return self.state()

    def state(self) -> Mapping[str, Any]:
        return json.loads(self.state_path.read_text())

    def health(self) -> Mapping[str, Any]:
        """Return checkpoint state plus independently verified runtime liveness."""
        self.initialize()
        state = dict(self.state())
        pid = state.get("controller_pid")
        pid_alive = False
        if isinstance(pid, int) and pid > 0:
            try:
                os.kill(pid, 0)
                pid_alive = True
            except OSError:
                pass
        lock_held = False
        lock_path = self.root / "controller.lock"
        with lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            except BlockingIOError:
                lock_held = True
        state["runtime"] = {
            "active": bool(pid_alive and lock_held),
            "controller_pid": pid,
            "pid_alive": pid_alive,
            "lock_held": lock_held,
        }
        return state

    def _save(self, **updates: Any) -> Mapping[str, Any]:
        state = dict(self.state())
        state.update(updates)
        state["updated_at"] = _utc()
        _atomic_json(self.state_path, state)
        with self.progress_path.open("a", encoding="utf-8") as handle:
            handle.write(f"{state['updated_at']} status={state['status']} next={state.get('next_action')}\n")
        return state

    def _record(self, kind: str, **fields: Any) -> None:
        _append_jsonl(self.ledger_path, {"ts": _utc(), "kind": kind, **fields})

    def _keychain_key(self) -> str:
        service = self.config.get("keychain_service", "kimi-k3-fable-anthropic-api")
        account = self.config.get("keychain_account") or os.environ.get("USER", "")
        result = subprocess.run(
            ["security", "find-generic-password", "-a", account, "-s", service, "-w"],
            capture_output=True, text=True,
        )
        key = result.stdout.strip()
        if result.returncode or len(key) < 20:
            raise ControllerError("Anthropic API credential is unavailable in Keychain")
        return key

    def _fable_prompt(self) -> str:
        base = Path(self.config["fable_prompt"]).read_text()
        state = self.state()
        evidence = json.loads(self.evidence_path.read_text())
        return (
            f"{base}\n\nCONTROLLER TURN\n"
            f"State: {json.dumps(state, sort_keys=True)}\n"
            f"Evidence index: {json.dumps(evidence, sort_keys=True)}\n"
            "Return exactly one JSON decision in your response. Do not run a hardware "
            "benchmark yourself. action must be luna, benchmark, complete, or blocked."
        )

    def _fable_command(self, max_budget: float) -> list[str]:
        return [
            self.config.get("claude_executable", "claude"), "-p", "--model", "fable",
            "--effort", "max", "--permission-mode", "bypassPermissions",
            "--add-dir", str(self.repo), "--add-dir", str(self.root),
            "--tools", "Read,Glob,Grep", "--no-session-persistence",
            "--output-format", "json", "--max-budget-usd",
            str(max_budget), self._fable_prompt(),
        ]

    def _run_fable_once(self, api: bool, max_budget: float) -> subprocess.CompletedProcess[str]:
        env = dict(os.environ)
        env.pop("ANTHROPIC_API_KEY", None)
        if api:
            env["ANTHROPIC_API_KEY"] = self.key_loader()
        return self.runner(
            self._fable_command(max_budget), cwd=self.repo, env=env, capture_output=True,
            text=True, timeout=float(self.config.get("fable_timeout_seconds", 1800)),
        )

    def run_fable(self) -> Mapping[str, Any]:
        self._save(status="running_fable", active_action="fable",
                   next_action="Fable must write one decision")
        turn_budget = float(self.config.get("fable_turn_budget_usd", 8))
        try:
            first = self._run_fable_once(api=False, max_budget=turn_budget)
        except subprocess.TimeoutExpired:
            self._save(status="needs_fable", active_action=None,
                       next_action="retry Fable after timeout")
            raise
        combined = (first.stdout or "") + "\n" + (first.stderr or "")
        used_api = False
        result = first
        if first.returncode and _quota_error(combined):
            remaining = float(self.config.get("api_budget_usd", 0)) - float(self.state().get("api_spend_usd", 0))
            if remaining <= 0:
                return self._save(status="budget_exhausted", active_action=None,
                                  next_action="increase API budget or wait for subscription reset")
            self._record("subscription_quota", returncode=first.returncode)
            try:
                result = self._run_fable_once(api=True, max_budget=min(turn_budget, remaining))
            except subprocess.TimeoutExpired:
                self._save(status="needs_fable", active_action=None,
                           next_action="retry paid Fable after timeout; cost may require review")
                raise
            used_api = True
        parsed = _json_output(result.stdout or "")
        if used_api and (not parsed or not isinstance(parsed.get("total_cost_usd"), (int, float))):
            self._save(status="budget_exhausted", active_action=None,
                       next_action="API call ended without trustworthy cost accounting")
            raise ControllerError("API cost is unknown; paid fallback disabled")
        turn_cost = _cost(parsed) if used_api else 0.0
        if used_api:
            spend = float(self.state().get("api_spend_usd", 0)) + turn_cost
            _append_jsonl(self.cost_path, {"ts": _utc(), "provider": "anthropic_api",
                                          "reported_cost_usd": turn_cost, "cumulative_usd": spend})
            self._save(api_spend_usd=spend)
        log = self.root / f"fable_turn_{int(self.state()['iteration']):04d}.json"
        _atomic_json(log, {
            "returncode": result.returncode, "api": used_api,
            "stdout": result.stdout, "stderr": result.stderr,
            "reported_cost_usd": turn_cost,
        })
        if result.returncode:
            self._save(status="needs_fable", active_action=None,
                       next_action="retry Fable after recorded failure")
            raise ControllerError(f"Fable failed with exit code {result.returncode}; see {log}")
        raw_decision = parsed.get("result") if parsed else None
        if not isinstance(raw_decision, str):
            self._save(status="needs_fable", active_action=None,
                       next_action="retry Fable after missing decision")
            raise ControllerError("Fable returned without a JSON decision result")
        decision = _decision_output(raw_decision)
        if decision is None:
            self._save(status="needs_fable", active_action=None,
                       next_action="repair or retry malformed Fable decision")
            raise ControllerError("Fable result does not contain exactly one JSON decision")
        try:
            self._validate_decision(decision)
        except ControllerError:
            self._save(status="needs_fable", active_action=None,
                       next_action="retry Fable after invalid decision")
            raise
        archived = self.root / f"decision_{int(self.state()['iteration']):04d}.json"
        _atomic_json(archived, decision)
        self._record("fable_decision", decision=decision, api=used_api, artifact=str(archived))
        return decision

    @staticmethod
    def _validate_decision(decision: Any) -> None:
        if not isinstance(decision, Mapping) or decision.get("action") not in {"luna", "benchmark", "complete", "blocked"}:
            raise ControllerError("decision must select luna, benchmark, complete, or blocked")
        if decision["action"] in {"luna", "benchmark"} and (
            not isinstance(decision.get("experiment_id"), str)
            or not EXPERIMENT_ID.fullmatch(decision["experiment_id"])
        ):
            raise ControllerError("experiment action requires experiment_id")
        if decision["action"] == "luna" and not isinstance(decision.get("prompt"), str):
            raise ControllerError("luna action requires prompt")
        if decision["action"] == "benchmark" and not isinstance(decision.get("command"), list):
            raise ControllerError("benchmark action requires an argv command list")
        if decision["action"] == "benchmark":
            if not isinstance(decision.get("source_experiment_id"), str) or not EXPERIMENT_ID.fullmatch(decision["source_experiment_id"]):
                raise ControllerError("benchmark requires a valid source_experiment_id")
            requirements = {str(value) for value in decision.get("requirements", [])}
            missing = MANDATORY_BENCHMARK_REQUIREMENTS - requirements
            if missing:
                raise ControllerError(f"benchmark is missing mandatory gates: {sorted(missing)}")

    def _safe_benchmark_command(self, decision: Mapping[str, Any]) -> list[str]:
        source = (self.root / "experiments" / decision["source_experiment_id"] / "source").resolve()
        if not source.is_dir():
            raise ControllerError("benchmark source has no completed isolated Luna workspace")
        command = [str(value) for value in decision["command"]]
        if len(command) < 2:
            raise ControllerError("benchmark command must be project Python plus a driver")
        allowed_python = (self.repo / ".venv312" / "bin" / "python").resolve()
        try:
            executable = Path(command[0]).resolve(strict=True)
            driver = Path(command[1]).resolve(strict=True)
        except OSError as exc:
            raise ControllerError("benchmark executable or driver does not exist") from exc
        if executable != allowed_python:
            raise ControllerError("benchmark executable is not registered project Python")
        if source not in driver.parents or driver.suffix != ".py":
            raise ControllerError("benchmark driver must be inside its Luna workspace")
        profile = self.root / "benchmark.sb"
        profile.write_text(
            '(version 1)\n(allow default)\n'
            f'(deny file-write* (subpath "{self.repo}"))\n'
            f'(allow file-write* (subpath "{self.root}"))\n'
        )
        return ["/usr/bin/sandbox-exec", "-f", str(profile), *command]

    def _index_artifact(self, path: Path, *, kind: str, experiment_id: str) -> None:
        index = json.loads(self.evidence_path.read_text())
        entry = {"path": str(path), "kind": kind, "experiment_id": experiment_id,
                 "sha256": _sha256(path), "bytes": path.stat().st_size, "ts": _utc()}
        index.setdefault("artifacts", []).append(entry)
        _atomic_json(self.evidence_path, index)
        self._save(last_evidence=entry)

    def run_luna(self, decision: Mapping[str, Any]) -> None:
        experiment_id = decision["experiment_id"]
        workdir = self.root / "experiments" / experiment_id
        source = workdir / "source"
        if not source.exists():
            existing = list((self.root / "experiments").glob("*/source"))
            if len(existing) >= int(self.config.get("max_luna_workspaces", 10)):
                raise ControllerError("Luna workspace retention limit reached; review and prune old experiments")
            workdir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(
                self.repo, source,
                ignore=shutil.ignore_patterns(".git", ".venv", ".venv312", "build", "logs", "__pycache__"),
            )
        self._save(status="running_luna", active_action=experiment_id,
                   next_action="wait for bounded Luna implementation")
        command = [
            self.config.get("codex_executable", "codex"), "exec", "-m", "gpt-5.6-luna",
            "-s", "workspace-write", "--ephemeral", "--skip-git-repo-check",
            "-C", str(source), decision["prompt"],
        ]
        try:
            result = self.runner(command, cwd=source, capture_output=True, text=True,
                                 timeout=float(decision.get("timeout_seconds", 1800)))
        except subprocess.TimeoutExpired as exc:
            artifact = workdir / "luna_result.json"
            _atomic_json(artifact, {"returncode": None, "timed_out": True,
                                    "stdout": exc.stdout or "", "stderr": exc.stderr or "",
                                    "decision": dict(decision)})
            self._index_artifact(artifact, kind="luna_result", experiment_id=experiment_id)
            self._record("luna_timeout", experiment_id=experiment_id)
            self._save(status="needs_fable", active_action=None,
                       next_action="Fable must review Luna timeout")
            return
        artifact = workdir / "luna_result.json"
        _atomic_json(artifact, {"returncode": result.returncode, "stdout": result.stdout,
                                "stderr": result.stderr, "decision": dict(decision)})
        self._index_artifact(artifact, kind="luna_result", experiment_id=experiment_id)
        self._record("luna_complete", experiment_id=experiment_id, returncode=result.returncode)
        self._save(status="needs_fable", active_action=None,
                   next_action="Fable must review Luna result")

    def run_benchmark(self, decision: Mapping[str, Any]) -> None:
        experiment_id = decision["experiment_id"]
        final = self.root / "artifacts" / f"{experiment_id}.json"
        progress = self.root / "artifacts" / f"{experiment_id}.progress.json"
        prior_hash = _sha256(final) if final.exists() else None
        command = [sys.executable, "-m", "k3_probe.bench_coordinator", "run",
                   "--name", experiment_id, "--result", str(final), "--progress", str(progress)]
        if decision.get("warm_socket"):
            command.extend(["--warm-socket", str(decision["warm_socket"])])
        for option, key in (
            ("--expected-source-root", "expected_source_root"),
            ("--expected-source-fingerprint", "expected_source_fingerprint"),
            ("--expected-checkpoint-fingerprint", "expected_checkpoint_fingerprint"),
        ):
            if decision.get(key):
                command.extend([option, str(decision[key])])
        for requirement in decision.get("requirements", []):
            command.extend(["--require", str(requirement)])
        command.append("--")
        command.extend(self._safe_benchmark_command(decision))
        self._save(status="running_benchmark", active_action=experiment_id,
                   next_action="wait for exclusive benchmark result")
        try:
            result = self.runner(command, cwd=self.repo, capture_output=True, text=True,
                                 timeout=float(decision.get("timeout_seconds", 7200)))
        except subprocess.TimeoutExpired as exc:
            log = self.root / "artifacts" / f"{experiment_id}.controller.json"
            _atomic_json(log, {"returncode": None, "timed_out": True,
                               "stdout": exc.stdout or "", "stderr": exc.stderr or "",
                               "decision": dict(decision)})
            self._index_artifact(log, kind="benchmark_controller", experiment_id=experiment_id)
            self._record("benchmark_timeout", experiment_id=experiment_id)
            self._save(status="needs_fable", active_action=None,
                       next_action="Fable must review benchmark timeout")
            return
        log = self.root / "artifacts" / f"{experiment_id}.controller.json"
        _atomic_json(log, {"returncode": result.returncode, "stdout": result.stdout,
                           "stderr": result.stderr, "decision": dict(decision)})
        self._index_artifact(log, kind="benchmark_controller", experiment_id=experiment_id)
        if result.returncode == 0 and final.exists() and _sha256(final) != prior_hash:
            self._index_artifact(final, kind="benchmark_result", experiment_id=experiment_id)
        self._record("benchmark_complete", experiment_id=experiment_id, returncode=result.returncode)
        self._save(status="needs_fable", active_action=None,
                   next_action="Fable must review benchmark result")

    def decide(self) -> Mapping[str, Any]:
        self.initialize()
        state = self.state()
        if state["status"] in TERMINAL:
            return state
        if state["status"] == "decision_pending":
            raise ControllerError("a decision is already pending explicit execution")
        decision = self.run_fable()
        decision_path = self.root / f"decision_{int(self.state()['iteration']):04d}.json"
        return self._save(status="decision_pending", active_action=decision.get("experiment_id"),
                          pending_decision=str(decision_path),
                          next_action="inspect the decision, then run execute explicitly")

    def execute_pending(self) -> Mapping[str, Any]:
        self.initialize()
        state = self.state()
        if state["status"] != "decision_pending":
            raise ControllerError("no reviewed decision is pending")
        decision = json.loads(Path(state["pending_decision"]).read_text())
        self._validate_decision(decision)
        action = decision["action"]
        if action == "luna":
            self.run_luna(decision)
        elif action == "benchmark":
            self.run_benchmark(decision)
        else:
            if action == "complete" and not self._completion_proven():
                raise ControllerError("complete decision lacks a promoted >1 tok/s evidence artifact")
            self._save(status=action, active_action=None,
                       next_action=decision.get("reason", action))
        state = self.state()
        return self._save(iteration=int(state["iteration"]) + 1, pending_decision=None)

    def _completion_proven(self) -> bool:
        from .performance_claims import validate_performance_claim
        index = json.loads(self.evidence_path.read_text())
        for entry in reversed(index.get("artifacts", [])):
            if entry.get("kind") != "benchmark_result":
                continue
            try:
                artifact_path = Path(entry["path"])
                if _sha256(artifact_path) != entry.get("sha256"):
                    continue
                artifact = json.loads(artifact_path.read_text())
                claim = artifact["performance_claim"]
                coordinator = artifact.get("coordinator")
                attestation = coordinator.get("trust_attestation") if isinstance(coordinator, Mapping) else None
                if not isinstance(attestation, Mapping):
                    continue
                # Re-validate the claim using the coordinator-produced
                # attestation.  Never synthesize a trusted=True literal here.
                validation = validate_performance_claim(claim, trusted_evidence=attestation)
                if validation["promotion_eligible"] and validation["recomputed_tokens_per_second"] > 1.0:
                    return True
            except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
                continue
        return False

    def _locked(self, operation: Callable[[], Mapping[str, Any]]) -> Mapping[str, Any]:
        lock_path = self.root / "controller.lock"
        with lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ControllerError("another persistent controller owns the loop") from exc
            return operation()

    def run(self) -> Mapping[str, Any]:
        self.initialize()
        if self.config.get("allow_unattended") is not True:
            raise ControllerError("unattended run is disabled; use supervised step mode")
        lock_path = self.root / "controller.lock"
        with lock_path.open("a+") as lock:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ControllerError("another persistent controller owns the loop") from exc
            self._save(controller_pid=os.getpid())
            try:
                limit = int(self.config.get("max_iterations", 100))
                for _ in range(limit):
                    state = self.state()
                    if state["status"] in {"running_fable"}:
                        state = self._save(status="needs_fable", active_action=None,
                                           next_action="recover interrupted Fable turn")
                    elif state["status"] in {"running_luna", "running_benchmark"}:
                        pending = state.get("pending_decision")
                        if not isinstance(pending, str) or not Path(pending).is_file():
                            return self._save(status="blocked", active_action=None,
                                              next_action="interrupted action lacks recoverable decision")
                        state = self._save(status="decision_pending",
                                           next_action="resume interrupted action")
                    if state["status"] == "decision_pending":
                        state = self.execute_pending()
                    elif state["status"] not in TERMINAL:
                        state = self.decide()
                        if state["status"] == "decision_pending":
                            state = self.execute_pending()
                    if state["status"] in TERMINAL:
                        return state
                return self._save(status="blocked", next_action="max_iterations reached")
            finally:
                if self.state().get("controller_pid") == os.getpid():
                    self._save(controller_pid=None)


def _load_config(path: str) -> Mapping[str, Any]:
    value = json.loads(Path(path).read_text())
    if not isinstance(value, Mapping):
        raise ControllerError("config must be a JSON object")
    for field in ("repo_root", "control_dir", "fable_prompt"):
        if not isinstance(value.get(field), str):
            raise ControllerError(f"config requires {field}")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("init", "status", "decide", "execute", "run"))
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        controller = PersistentController(_load_config(args.config))
        if args.command == "init": result = controller.initialize()
        elif args.command == "status": result = controller.health()
        elif args.command == "decide": result = controller._locked(controller.decide)
        elif args.command == "execute": result = controller._locked(controller.execute_pending)
        else: result = controller.run()
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    except (ControllerError, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        print(f"persistent_controller: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
