# Fable workflow review — experiment log

Chronological, append-only. Each entry: what was run, exact command, exact
observed result. This is the raw evidence backing the findings register in
`FABLE_WORKFLOW_REVIEW_2026-08-02.md` and `fable_workflow_review_checkpoint.json`.

## 2026-08-02T00:xx — Phase 1: scope reading

```
ls -la *.md | head -50
ls -la benchmark_results/experiments/ | tail -40
wc -l <all 14 explicitly-required artifacts>
```
Result: confirmed all required paths exist; `route_reuse_screen8_postreboot_v5.json`
is 57372 lines / 1.1 MB — too large to read in full without displacing other
context, so it is inspected structurally (Python key-dump) instead of via `Read`.
All six spec `.md` files and `HANDOFF.md` (1287 lines) exist at repo root.

Read in full (via Read tool, not reproduced here): `PERSISTENT_OPTIMIZATION_LOOP.md`,
`AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md`, `BENCHMARK_COORDINATOR_SPEC.md`,
`PERFORMANCE_CLAIM_VALIDATION_SPEC.md`, `TRUSTED_RUNTIME_PROMOTION_SPEC.md`,
`WARM_RUNTIME_VERIFIER_INTEGRATION_SPEC.md`, `benchmark_results/CURRENT_STATE.md`,
`benchmark_results/CURRENT_STATE.json`,
`benchmark_results/experiments/composition_sweep_inventory_2026-08-01.md`,
`benchmark_results/experiments/route_reuse_prefetch_candidate_2026-08-01.md`,
`benchmark_results/experiments/route_reuse_prefetch_candidate_2026-08-01.json`,
`k3_probe/bench_coordinator.py` (425 lines), `k3_probe/persistent_controller.py` (577 lines).

Key self-assessment already present in the specs themselves (AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md
§15): coordinator/semantic-validator = "strong foundations"; "no verifier-owned
sealed golden suite or promotion-isolated raw-runtime verification path has
yet been demonstrated"; "trusted raw-runtime evidence path: not complete";
"enforced promotion graph: not complete". This review independently verifies
(not merely repeats) that self-assessment against actual code below.

## Phase 2: verify implementation reality vs spec narrative

### Inventory of what exists on disk

```
ls k3_probe/ ; ls k3_probe/lab/ ; find . -maxdepth 3 -iname "golden*" ; find . -iname "warm_integration*" -o -iname "runtime_capture*" ; find . -iname "performance_claims*"
```
Result: `k3_probe/lab/` exists with `evidence.py, launch.py, manifest.py,
route_reuse_screen_driver.py, store.py, trace_adapter.py, trusted_runtime.py,
verify_runtime.py, README.md, __init__.py`. `k3_probe/golden/` exists with
`canonical.py, schema.py, storage.py, identity.py, verifier.py, launcher.py,
runtime_capture.py, warm_integration.py`. `k3_probe/performance_claims.py`
exists at top level (not inside `lab/`).

```
wc -l k3_probe/performance_claims.py k3_probe/lab/*.py k3_probe/golden/*.py
```
Result: 6057 lines total across the two trust-stack packages. `performance_claims.py`
alone is 510 lines.

### Test inventory

```
ls k3_probe/tests/ | grep -iE "lab|golden|coordinator|controller|performance_claim|prefetch|trusted|verify_runtime|manifest|evidence|launch"
ls k3_probe/tests/golden/
find k3_probe/tests -iname "*lab*" -o -iname "*trusted*" -o -iname "*manifest*" -o -iname "*evidence*"
```
Result: dedicated test modules exist for every major piece —
`k3_probe/tests/test_bench_coordinator.py`, `test_persistent_controller.py`,
`test_performance_claims.py`, `test_expert_prefetch.py`,
`k3_probe/tests/golden/{test_attested_verifier,test_canonical,test_identity,
test_launcher,test_launcher_venv,test_runtime_capture,test_schema,test_storage,
test_verifier,test_warm_integration}.py`, `k3_probe/tests/lab/{test_manifest,
test_trusted_runtime,test_evidence}.py`.

### Direct test run (operational path only)

```
PYTHONPATH=. .venv312/bin/python -m pytest k3_probe/tests/test_bench_coordinator.py \
  k3_probe/tests/test_persistent_controller.py k3_probe/tests/test_performance_claims.py \
  k3_probe/tests/test_expert_prefetch.py -q
```
Result: `52 passed in 2.51s`. No failures, no skips reported in this subset.

### Structural inspection of the largest artifact (no full read)

```python
import json
data = json.load(open('benchmark_results/experiments/route_reuse_screen8_postreboot_v5.json'))
# recursive key/type dump to depth 3
```
Result: top-level keys = `A_median_ms, B_median_ms, candidate, coordinator,
decision, exact, exact_checks, fallback_used, host_gate, ping, protected_scope,
runs, schema, scope, speedup, status`. No `performance_claim` key anywhere.
`coordinator.requirements` has only 3 entries. `runs` has 4 entries (2 per arm).

```python
print(data['coordinator']['requirements'])   # [{'expected':'complete','path':'status'}, {'expected':True,'path':'exact'}, {'expected':False,'path':'fallback_used'}]
print(data['coordinator']['command'])        # ['.venv312/bin/python', 'k3_probe/lab/route_reuse_screen_driver.py']
print(data['coordinator']['started_at'], data['coordinator']['completed_at'])  # 2026-08-02T00:18:06Z -> 00:23:07Z (~5 min)
print(data['coordinator']['source_identity']) # {'dirty': True, 'head': 'b58ee76...', 'tree_state_sha256': '708d35d6...'}
```

### Wiring cross-reference sweep

```
grep -n "k3_probe\.lab\|from \.lab\|import lab" k3_probe/bench_coordinator.py k3_probe/persistent_controller.py
```
Result: **no matches** — the operational loop never imports the verifier-owned
`lab` package.

```
grep -rln "lab\.verify_runtime\|lab\.evidence\|lab\.trusted_runtime\|from k3_probe\.lab\|from \.\." k3_probe/*.py k3_probe/lab/*.py | grep -v "k3_probe/lab/"
```
Result: **no matches** outside `k3_probe/lab/` itself.

```
grep -rl '"performance_claim"' benchmark_results/*.json benchmark_results/experiments/*.json
```
Result: **no matches** — no artifact anywhere carries the semantic envelope.

```
grep -rn "PROMOTABLE" --include="*.py" --include="*.json" --include="*.md" .
```
Result: appears only inside spec `.md` prose, `k3_probe/lab/evidence.py`,
`k3_probe/lab/manifest.py`, and their own tests in `k3_probe/tests/lab/`.
Never in a produced `benchmark_results` artifact.

```
grep -rln "sustained_decode" --include="*.py" . | grep -v "/tests/\|__pycache__"
```
Result: only `k3_probe/performance_claims.py` itself. No driver constructs
this claim type.

### Durability / git tracking sweep

```
git ls-files k3_probe/performance_claims.py     # empty
git ls-files k3_probe/lab/ | head -20            # empty
git status --porcelain=v1 k3_probe/performance_claims.py k3_probe/lab/ k3_probe/bench_coordinator.py k3_probe/persistent_controller.py
```
Result: all four report `??` (untracked).

```
git status --porcelain=v1 -uall | awk '{print $1}' | sort | uniq -c
```
Result: `123 ??`, `79 M`, `0` staged.

```
git log -1 --format="%H %cI %s"
```
Result: `b58ee7602c9cf82358397ed6b4bfbd0b31511d5b 2026-07-31T09:15:37-04:00 Add privacy guard for commits and pushes`.

```
cat .gitignore
```
Result: only build/venv/pycache/binary patterns — none of `k3_probe/lab/`,
`k3_probe/tests/`, `k3_probe/performance_claims.py`,
`k3_probe/bench_coordinator.py`, `k3_probe/persistent_controller.py`, or the
spec `.md` files are covered by any ignore rule. Their untracked status is
genuine, not intentional exclusion.

```
git status --porcelain=v1 -uall | grep '^??' | sed ... | awk -F/ '{print $1"/"$2}' | sort | uniq -c | sort -rn
```
Result: breakdown of the 123 untracked paths — 62 under
`benchmark_results/experiments`, 16 under `k3_probe/tests`, 10 under
`k3_probe/lab`, 20 individual files directly under `k3_probe/` (including
the three safety-critical modules), plus all top-level spec `.md` files.

---

### Host-state gate calibration check (direct, not delegated)

```
grep -rniE "thermal|therm_state|pmset.*therm|memory_pressure\b" k3_probe/*.py
grep -rn '"memory_pressure"' k3_probe/*.py k3_probe/tests/*.py
grep -rniE "compress" k3_probe/bench_coordinator.py k3_probe/warm_server.py
```
Result: `"memory_pressure": "unknown"` (bench_coordinator.py:172) is a hardcoded
literal never overwritten by real measurement anywhere in production code —
the only other occurrence of a non-"unknown" value is inside the TEST file's
fake snapshot (`test_bench_coordinator.py:13`, value `"normal"`). No thermal
or memory-compression state is captured anywhere (zero real hits; one
unrelated comment about numerical drift order in a different benchmark file).

### Test coverage inventory (direct, not delegated)

```
grep -n "^def test_" k3_probe/tests/test_bench_coordinator.py
grep -n "^def test_" k3_probe/tests/test_persistent_controller.py
```
Result: coordinator tests explicitly cover `test_stale_metadata_is_recoverable`,
`test_live_kernel_lock_is_not_stolen`, `test_preflight_and_postflight_contamination`,
`test_paths_and_arguments_are_not_shell_evaluated`. Controller tests explicitly
cover `test_unattended_restart_resumes_interrupted_luna_without_new_fable_call`,
`test_unattended_restart_blocks_if_interrupted_action_lost_its_decision`,
`test_real_process_lock_rejects_duplicate_controller`. These map directly onto
the spec's stated invariants, not just adjacent behavior.

### Real-world interruption/recovery trail (direct inspection of on-disk artifacts, not delegated)

```
ls -la benchmark_results/experiments/route_reuse_screen8*.json benchmark_results/experiments/route_reuse_hw_ab*.json
cat <each .progress.json in the route_reuse_screen8_postreboot v1..v5 and route_reuse_hw_ab_2026-08-01* trail>
```
Result — a real, in-the-wild multi-attempt campaign on 2026-08-01/02, each
`.progress.json` capturing the terminal state of one attempt:
- `route_reuse_hw_ab_2026-08-01`: exit 13 "coordinator interrupted" (real Ctrl-C/interrupt handled cleanly, no orphan lock).
- `route_reuse_hw_ab_2026-08-01-rerun`: exit 16 "undeclared competing K3 process(es): [60012]" (real postflight contamination catch of an orphan from the previous interrupt).
- `route_reuse_hw_ab_2026-08-01-final`: exit 10 "benchmark lock held: ..." — the lock was held by a *different, concurrently running* persistent-controller-driven experiment (`ab_cache48_schema_parity_14`, driven from `/private/tmp/k3-persistent-controller/experiments/...` via `sandbox-exec`, PID 60310/parent 60011). Proves the exclusive lock correctly serializes a manual driver invocation against an unrelated autonomous-loop benchmark, and reveals the lab is actually operated as two concurrent workflows (manual/ad hoc + persistent-controller-autonomous) contending for one resource.
- `route_reuse_screen8_postreboot` (v1): exit 13 "child exited 1" (driver bug) — failed closed, nothing published.
- `_v2`: exit 14 "candidate JSON unavailable or malformed: ... candidate.json" (child crashed before writing) — failed closed.
- `_v3`: exit 15 "exact: expected True, got {'token_id_in': True, ...(all True)...}" — the driver at this point emitted `exact` as a dict of sub-checks rather than a top-level bool; `check_requirements()`'s strict `value != expected` (not a truthiness cast) correctly rejected the shape mismatch even though every sub-value was `True` and a naive `bool(dict)` truthy check would have wrongly accepted it.
- `_v4`: exit 16 "page-outs grew by 2713, allowance 0" — a real postflight swap/page-out contamination catch, discarding a run that ran 319s of real wall-clock work.
- `_v5`: state `complete`, references the accepted final result (this is the artifact analyzed as F7/F8 above).

No `_v1`..`_v4` "final result" JSON exists anywhere — only their `.progress.json`
failure records and the eventual `_v5.json` full result. This is strong
positive field evidence that the fail-closed publish path genuinely works
under real, repeated, real-world failure conditions, not just in unit tests.

Important nuance: each `.progress.json` is atomically *overwritten in place*
at every state transition (`_atomic_json`, full replace, no jsonl append) —
so only the *last* state of a given `--progress` path ever survives. The
entire v1-v5 failure trail above only exists because the human/agent operator
manually chose a new `--name`/`--progress` filename suffix (`_v2`, `_v3`, ...)
on each retry. Had a retry reused the same progress path (the more natural
default for "retry the same experiment"), the earlier failure evidence would
have been silently overwritten and lost. The coordinator itself does not
enforce append-only history per logical experiment.

```
ls -la /tmp/k3-persistent-controller   # No such file or directory (no live control_dir right now)
cat /tmp/k3-benchmark.lock             # stale metadata from the v5 run's acquisition; kernel lock itself is released (process 1866 has exited)
```
Confirms the "stale metadata is not a live lock" design in a real post-hoc state, matching `test_stale_metadata_is_recoverable`.

## Background subagents launched (results pending as of this log entry)

1. **lab-stack-audit** — full read of `k3_probe/lab/{manifest,evidence,store,
   trusted_runtime,verify_runtime,trace_adapter,launch}.py` + their tests in
   `k3_probe/tests/lab/`, with test execution, hunting specifically for
   trust-boundary gaps per AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md §3-§13.
2. **golden-stack-audit** — full read of `k3_probe/golden/{canonical,schema,
   storage,identity,verifier,launcher,runtime_capture,warm_integration}.py`
   cross-referenced against `GOLDEN_TRACE_VERIFIER_SPEC.md` /
   `GOLDEN_TRACE_VERIFIER_STATUS.md`, with test execution.
3. **handoff-history** — full read of `HANDOFF.md` (1287 lines) for prior
   promotion attempts, host-state incidents, and any documented spec/impl gaps.
4. **warm-server-timing-audit** — full read of `k3_probe/warm_server.py`,
   `warm_protocol.py`, `warm_client.py`, `warm_handlers.py` for how session
   timing, resets, and warm-server identity/health are actually implemented.

(Continued below as results land.)

## Subagent results (all 4 landed)

### 1. lab-stack-audit — `k3_probe/lab/` full code + test audit

Ran `PYTHONPATH=. .venv312/bin/python -m pytest k3_probe/tests/lab/ -q` → **53 passed, 0 failed**.
Headline: `verify_runtime.py`'s real-argument branch (`--oracle/--suite/--candidate/--stage/--evidence-store`)
does only flag-presence validation, then unconditionally prints `"UNMEASURED"`
and exits 2 (`verify_runtime.py:50-63`); never imports `manifest.py`, `launch.py`,
or `store.py`. Its own test is named
`test_real_command_fails_closed_until_isolated_adapter_exists`. `PromotionStateMachine`'s
stage-graph/predecessor-root/signature enforcement (`manifest.py:545-614`) is
genuinely correctly built and tested (`test_manifest.py:210-282`) but is
instantiated nowhere outside its own exports/tests. `evidence.py`'s Ed25519
signer/verifier is real code, but the `cryptography` package is **not installed**
in `.venv312` and **not declared** in `k3_probe/requirements.txt`; every test
uses `hmac_signer`/`hmac_verifier` (shared secret, same process) instead; code
and README self-disclose this ("Local HMAC signing is only a test/trusted-storage
provider and cannot represent promotion-isolated evidence" -- `README.md:19-20`).
`launch.py` hardcodes `effective_level = TrustLevel.DIAGNOSTIC_SAME_HOST`
regardless of request (`launch.py:257-264`) and its own docstring says "not an
isolation boundary" (`launch.py:8-14`). Zero `TODO`/`FIXME`/`NotImplementedError`
markers found anywhere in the package. `route_reuse_screen_driver.py` confirmed
to import none of the surrounding package's trust primitives despite living in
the same directory; its real hardware invocation is as a coordinator subprocess,
never as an imported module.

### 2. golden-stack-audit — `k3_probe/golden/` full code + test audit

Headline: zero cross-imports between `k3_probe/golden/` and any of
`bench_coordinator.py`/`persistent_controller.py`/`performance_claims.py`/`k3_probe/lab/`
in any direction -- a third, separately disconnected trust island. It IS
imported by two real production files -- `warm_handlers.py:524` (lazy,
`golden_trace_step`) and `perfect_draft.py:39` -- feeding only the
perfect-draft/layer-major diagnostic line of work, never the sustained-decode
promotion path. `verifier.py`'s "expected" side is genuinely tamper-evident
(golden suite root re-verified on load, `storage.py:429-433`), but the
"actual"/submitted side is a bare candidate-supplied hash string with no
recomputation from raw bytes anywhere in `verifier.py`, because
`runtime_capture.py` computes digests *inside the same worker being tested*
and `warm_integration.py` copies them verbatim (`deepcopy(dict(step))`,
`warm_integration.py:58`) into the submission. `identity.py` has both a
`STRONG` (full checkpoint content hash) and `SAMPLED` (diagnostic-only per
spec) mode plus a fail-closed `require_strong_checkpoint_manifest` helper, but
none of `schema.py`/`storage.py`/`verifier.py` reference these at all, and
`build_checkpoint_manifest` has zero callers outside its own file/tests --
capability without enforcement. `launcher.py`'s `validate_handshake` checks
worker-*self-reported* PID/nonce/fingerprints with zero `SO_PEERCRED`/peer-credential
checks anywhere in `golden/` (contrasted with `k3_probe/lab/launch.py`, which
does implement peer-credential checking). `storage.py`'s `create_golden_suite`
is genuinely sound (content-addressed, atomic rename, read-only modes,
root-reverification on load) but has zero real callers -- no golden suite has
ever been published on disk. A real golden-trace capture *did* happen against
genuine model output (`benchmark_results/golden_trace_compact_campaign_2026-07-30.json`,
`"all_exact": true`, real sha256 digests) per `GOLDEN_TRACE_VERIFIER_STATUS.md`,
but it was not produced via `golden/verifier.py` (its generating script isn't
in the repo) and `git show` on the two commits that touched golden/perfect-draft
verification confirms neither ever changed a `CURRENT_STATE.json` throughput field.

### 3. warm-server-timing-audit — `warm_server.py`/`warm_protocol.py`/`warm_client.py`/`warm_handlers.py`

Headline: **no coordinator-owned clock exists anywhere in this codebase.**
`bench_coordinator.py` has zero references to `warm_client`/`warm_protocol`/`ping`/`stats`/`fingerprint`;
`EXIT_WARM_SERVER = 12` is defined (`bench_coordinator.py:24`) but never raised
anywhere in the repo (dead exit code). `run_coordinated()` only timeout-wraps
the child and republishes its self-reported JSON verbatim. `wall_time_ms_total`
starts at a real monotonic `time.perf_counter()` (`warm_handlers.py:454`) but
the timed window also includes, when the caller requests them (as
`route_reuse_screen_driver.py` does for both arms), `hashlib.sha256` digest
computation and `mx.clear_cache()` (`warm_handlers.py:556-567`) -- host-copy/hash
instrumentation leaking into a "production-shape" timing, contradicting
`AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md` §6 verbatim. `reset()` reports
`"resident_weights_untouched": True`/`"expert_cache_untouched": True` as
unconditional literals, not computed checks (`warm_handlers.py:305-306`); the
only `"reset_confirmed"` field anywhere checks a tautology. Warm-server identity
verification before reuse is not weak but **absent**: `_cmd_stats` never
returns fingerprint/PID under any condition; `_cmd_ping` only carries them
inside `golden_handshake`, gated behind a `--golden-nonce` startup flag that
`route_reuse_screen_driver.py` does not pass. Zero socket peer-authentication
(`SO_PEERCRED` or equivalent) anywhere in the warm stack; contamination
detection is process-tree-based (`ps`/argv matching) and structurally blind to
a rogue same-machine process connecting to the Unix socket directly. The
one-time startup memory-ceiling guard (`resident_weights.py:224-234`) runs
preflight/estimate-based and is entirely absent from the per-request serving
path (`_run_token_step`/`_cmd_sequence`/`_cmd_generate`).

### 4. handoff-history -- `HANDOFF.md` (1287 lines, full read)

Headline: exactly one candidate has ever actually flipped to production
default in this document's history (direct external-buffer MLX ingestion,
July 28, legacy path retained as explicit fallback); every other named
default-off candidate stays default-off through the document's last entry
(July 31), two were rolled back after going live (async layer eval, grouped
KDA projections), and one earlier "3.41x" result was correctly self-corrected
to `reject` as a "cold-start artifact." A ≥10% promotion gate recurs
throughout. No swap/memory-pressure/thermal incident is mentioned anywhere
(zero grep hits) -- what is documented is page-cache-warmth run-to-run
incomparability (with a real mitigation, `run_index`/`config_run_count`) and
one real cross-process network-contention incident. Both narrated
interruptions were resolved by discarding and fully rerunning, never by
resuming in-flight state. **None of the five governance specs this review
reads, and neither `k3_probe/lab/` nor `k3_probe/golden/`, are mentioned
anywhere in HANDOFF.md** -- the entire trust/governance layer under audit in
this review was built on a track that was never cross-linked into the
project's own primary continuity document. Independently re-derived
sustained-throughput timeline matches CURRENT_STATE.json exactly (0.2798 avg
/ 0.2822 median tok/s at 64 tokens, July 30, ~3.6x below goal), with one
minor localized labeling lapse noted (a July 31 single-position perfect-draft
figure presented without the same non-headline disclaimer used elsewhere --
CURRENT_STATE.md itself gets this right, so the lapse is local to HANDOFF.md's
prose, not systemic).

All four subagent transcripts (full detail, more citations than summarized
above) are preserved in the harness's task-notification history for this
session; the condensed versions above carry forward every citation needed for
the findings register.
