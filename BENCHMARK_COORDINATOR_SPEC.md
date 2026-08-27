# K3 benchmark coordinator contract

Status: implementation contract for the minimal, high-leverage coordinator.
Workflow-repair requirements are normative in `WORKFLOW_REPAIR_SPEC.md`.

## Outcome

Every hardware benchmark must enter through one command that prevents duplicate
55-GiB model loads, reuses one healthy warm server, rejects contaminated machine
state, preserves useful progress after interruption, and publishes a final result
only after declared correctness gates pass.

The initial implementation is deliberately small. It is not a scheduler, daemon,
dashboard, or benchmark-definition framework.

## Command surface

```text
python -m k3_probe.bench_coordinator run \
  --name <stable-name> \
  --result <final.json> \
  --progress <progress.json> \
  --correctness <gate-expression-or-result-field> \
  -- <benchmark command and arguments>

python -m k3_probe.bench_coordinator status
python -m k3_probe.bench_coordinator doctor
```

`run` executes exactly one child command. The child is responsible for the model
operation and writes its candidate JSON to the path supplied in
`K3_BENCH_CANDIDATE_RESULT`. The coordinator owns the public final-result path.

## Hard invariants

1. At most one coordinator-controlled hardware benchmark may run at a time.
2. A live lock is never stolen. A stale metadata file is not itself a live lock.
3. A second 55-GiB model process is never started when a healthy warm server exists.
4. An unhealthy or identity-mismatched warm server is never silently reused.
5. Preflight contamination blocks execution; contamination arising during the run
   invalidates the result.
6. A failed, interrupted, contaminated, malformed, or correctness-failing run never
   appears at the requested final-result path.
7. Final publication is an `fsync` followed by an atomic same-directory rename.
8. The coordinator never kills an unrelated process automatically.

## Exclusive ownership

- Lock path defaults to `/tmp/k3-benchmark.lock` and is configurable for tests.
- Open the lock file and acquire `fcntl.flock(fd, LOCK_EX | LOCK_NB)`. The open file
  descriptor remains alive for the entire run.
- After acquiring the kernel lock, write and flush metadata containing schema,
  coordinator-owned `run_id`, coordinator PID, parent PID, process start time, benchmark name, command, repository
  root, source commit/dirty state, socket path, and UTC acquisition time.
- On contention, read metadata for diagnostics and exit with a distinct nonzero code.
- PID existence alone never grants or transfers ownership; the kernel lock is the
  authority. This avoids PID-reuse and stale-file races.

## Warm-server contract

1. Probe the configured Unix socket with `ping`, then `stats`.
2. Accept reuse only when the response is healthy and reports the expected source root,
   source fingerprint, checkpoint fingerprint, resident GiB range, and server PID.
3. If the socket is absent and preflight is clean, start exactly one server while still
   holding the benchmark lock. Record its PID and stream startup progress.
4. Wait for readiness with a configurable timeout and early-exit detection.
5. A server started by the coordinator is owned by it. Reused servers are not. The
   coordinator may shut down only a server it started, and only when explicitly asked.
6. Benchmarks that cannot use the warm protocol must declare
   `--standalone-model-process`; this remains lock-protected and must pass a stricter
   process-count preflight.

The first release may support reuse-only mode before automatic startup. It must fail
clearly rather than falling back to a fresh `WarmContext` inside the benchmark child.

## Machine-state snapshot

Capture before and after the child:

- relevant processes with PID, parent PID, elapsed time, state, command, and start time;
- warm-server identity and ownership;
- physical memory totals and available/free estimate;
- macOS memory-pressure state;
- `vm.swapusage` used bytes;
- page-in/page-out counters from `vm_stat`;
- load average;
- measured macOS memory-pressure class (`normal`, `warn`, `critical`, or
  `unknown` when the platform probe is unavailable);
- result/progress paths and source identity.

Relevant-process detection is explicit and recorded. It includes `warm_server.py`,
`WarmContext`, known K3 benchmark drivers, and commands whose executable arguments
resolve inside this repository. The coordinator itself and its declared child tree are
excluded by PID ancestry, not by substring guesses alone.

## Contamination policy

Preflight is rejected when any of the following holds:

- another benchmark holds the lock;
- more than one live K3 model-owning process exists;
- a standalone model process exists while warm-server reuse was requested;
- memory pressure is critical;
- swap is actively growing during a short preflight sampling window;
- an undeclared competing K3 benchmark process exists;
- the target final result already exists unless `--replace` is explicitly supplied.

Postflight invalidates the run when:

- a new undeclared competing K3 process appeared;
- swap used grew by more than the configurable allowance;
- page-outs grew beyond the configurable allowance;
- memory pressure became critical;
- the warm-server identity changed or disappeared;
- the child exceeded its timeout or exited nonzero.

Default thresholds should be conservative and empirically configurable. They are
recorded in every artifact. Absolute lifetime swap counters are diagnostic only; deltas
during the controlled interval decide validity.

## Progress and result lifecycle

The progress document is atomically replaced at each transition:

```text
acquiring_lock -> preflight -> starting_or_reusing_server -> running_child
-> correctness -> postflight -> publishing -> complete
```

It contains timestamps, elapsed time, child PID, latest child heartbeat/message when
available, environment snapshots, and a human-readable reason on failure. ETA is
optional and absent unless the child supplies total/completed work.
Every transition is also appended, with `fsync`, to a sibling JSONL history file;
reusing a latest-state path must not erase earlier failures.

The child writes only a candidate result in a coordinator-created private temporary
directory. After child success, the coordinator:

1. parses the candidate as a JSON object;
2. validates required schema/name/source fields;
3. evaluates the declared correctness gate;
4. performs postflight contamination checks;
5. embeds coordinator provenance and environment snapshots;
6. writes and `fsync`s a temporary file beside the final destination;
7. atomically renames it to the final path.

Rejected candidate artifacts remain in the private run directory for diagnosis and are
clearly marked non-publishable. They are never copied to `benchmark_results` as accepted
evidence.

## Correctness gate

The minimal gate is declarative: the command specifies required JSON paths and expected
values, for example:

```text
--require status=complete
--require exact=true
--require checks.token=true
--require checks.logits=true
--require checks.kda=true
--require checks.mla=true
```

Missing paths fail closed. Future integration may call the golden verifier directly,
but the coordinator must not duplicate model-specific correctness logic initially.
When a `performance_claim` envelope is present, the coordinator derives trust from
its own child PID and run ID. A session whose `process_id` or `lock_run_id` does not
match is rejected; the coordinator never passes a hardcoded trusted boolean.

## Exit codes

- `0`: accepted and atomically published.
- `10`: lock held / duplicate benchmark.
- `11`: preflight contamination.
- `12`: warm-server unavailable or identity mismatch.
- `13`: child failure or timeout.
- `14`: malformed candidate result.
- `15`: correctness gate failed.
- `16`: postflight contamination.
- `17`: publication failure.

## Required tests (no model weights)

1. Two coordinators race; exactly one child executes.
2. Stale lock metadata with no kernel lock is recoverable.
3. A live kernel lock with stale-looking metadata is never stolen.
4. Healthy fake warm server is reused; no server child is started.
5. Missing/unhealthy/mismatched server fails closed in reuse-only mode.
6. Pre-existing duplicate model processes reject preflight.
7. Child-created competing process invalidates postflight.
8. Swap/page-out delta crossing the configured threshold invalidates the run.
9. SIGINT/SIGTERM leaves no accepted final result and releases the lock.
10. Nonzero child exit, timeout, malformed JSON, missing correctness field, and false
    correctness field all fail without publication.
11. Readers observe either the old complete result or the new complete result, never a
    partial file.
12. Existing final result is preserved unless explicit replacement was authorized.
13. A reused warm server is never shut down by cleanup.
14. Paths with spaces and long child argument lists are passed without shell evaluation.

All tests use fake process/snapshot providers and the existing fake Unix-socket warm
server patterns. They must not import MLX, load the checkpoint, or execute inference.

## Initial implementation boundary

Ship first:

- lock and metadata;
- reuse-only warm-server verification;
- process/memory/swap snapshots;
- pre/post contamination decisions;
- subprocess execution without a shell;
- progress state file;
- declarative correctness requirements;
- atomic final publication;
- unit and subprocess-level adversarial tests.

Defer:

- queues, remote workers, dashboards, scheduling, automatic ETA prediction;
- automatic recovery or killing processes;
- generic benchmark registries;
- automatic warm-server startup if reuse-only proves sufficient initially.

## Operating rule

Agents may inspect code, generate candidates, and analyze artifacts concurrently. Only
the coordinator lock owner may run a hardware benchmark. Any result produced outside
the coordinator is diagnostic and cannot be promoted to canonical evidence.
