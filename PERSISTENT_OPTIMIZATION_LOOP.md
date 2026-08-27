# Persistent K3 optimization loop

The controller converts Fable from a report writer into a resumable experiment
architect. Fable emits one decision, Luna performs bounded mechanical work, and
hardware commands pass through the exclusive benchmark coordinator. Evidence is
indexed and returned to Fable on the next turn.

## Configure

Create a private JSON file outside Git, for example
`/tmp/k3-controller-config.json`:

```json
{
  "repo_root": "/absolute/path/to/kimi-k3-mac",
  "control_dir": "/tmp/k3-persistent-controller",
  "fable_prompt": "/absolute/path/to/FABLE_PERSISTENT_CONTROLLER_PROMPT.md",
  "api_budget_usd": 25,
  "fable_turn_budget_usd": 8,
  "fable_timeout_seconds": 1800,
  "max_iterations": 100,
  "keychain_service": "kimi-k3-fable-anthropic-api"
}
```

The Anthropic key remains in macOS Keychain. Subscription authentication is always
attempted first. API authentication is used only after a recognized quota response;
connector failures and quiet processes do not trigger paid fallback.

## Operate

```bash
PYTHONPATH=. .venv312/bin/python -m k3_probe.persistent_controller init --config /tmp/k3-controller-config.json
PYTHONPATH=. .venv312/bin/python -m k3_probe.persistent_controller status --config /tmp/k3-controller-config.json
PYTHONPATH=. .venv312/bin/python -m k3_probe.persistent_controller decide --config /tmp/k3-controller-config.json
PYTHONPATH=. .venv312/bin/python -m k3_probe.persistent_controller execute --config /tmp/k3-controller-config.json
PYTHONPATH=. .venv312/bin/python -m k3_probe.persistent_controller run --config /tmp/k3-controller-config.json
```

`decide` and `execute` remain available for debugging. Automatic `run` is safe only
because Fable can select either sandboxed Luna work or a registered Python driver
inside a completed Luna workspace; deterministic fidelity and semantic gates decide
whether evidence advances.

Fable returns one JSON decision in its structured response:

```json
{"action":"luna","experiment_id":"cache_v1","prompt":"bounded implementation contract"}
```

or:

```json
{
  "action":"benchmark",
  "experiment_id":"cache_v1_layer",
  "source_experiment_id":"cache_v1",
  "command":["/absolute/repo/.venv312/bin/python","/tmp/k3-persistent-controller/experiments/cache_v1/source/candidate_driver.py"],
  "requirements":["status=complete","exact=true","checks.token=true","checks.logits=true","checks.routes=true","checks.kda=true","checks.mla=true","fallback_used=false","performance_claim.schema_version=\"1\""]
}
```

`complete` and `blocked` are terminal decisions. All other actions return the state
to Fable with newly indexed evidence.

## Safety boundary

- The controller has its own nonblocking process lock.
- Only the benchmark coordinator may publish hardware evidence.
- Luna works beneath `control_dir/experiments/<experiment_id>` and never commits.
- Fable never receives the API key.
- Every Fable decision, Luna result, benchmark result, and reported API cost is
  fsynced before the loop advances.
- Nothing automatically updates `CURRENT_STATE` or README headlines.
