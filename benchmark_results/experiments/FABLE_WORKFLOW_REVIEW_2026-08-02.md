# Fable workflow-level review — 2026-08-02

Status: **COMPLETE (7 of 7 phases)**. All required artifacts and specs were
read in full; four background subagents independently audited
`k3_probe/lab/`, `k3_probe/golden/`, the warm-server timing/contamination
stack, and `HANDOFF.md`'s workflow history, with test execution and citation
requirements. Every finding below is tagged MEASURED, DERIVED, or HYPOTHESIS
per the review's own requirement. See `fable_workflow_review_checkpoint.json`
for the complete machine-readable finding register (F1-F43) and
`fable_workflow_review_experiment_log.md` for the full command/output trail.

Companion artifacts:
- `fable_workflow_review_checkpoint.json` — machine-readable phase/finding state.
- `fable_workflow_review_experiment_log.md` — chronological command/output log.

Role: adversarial systems-methodology consultant. Scope: the *workflow* that
discovers, measures, rejects, promotes, and preserves evidence for a lossless
`>=1.0` average-and-median sustained autoregressive tok/s result — not a new
kernel optimization. No resident model has been started to produce this
review; all findings below come from reading code/specs/artifacts already on
disk and running model-free unit tests.

Every finding is tagged **MEASURED** (directly observed in code/artifact/test
output, with citation), **DERIVED** (a necessary logical consequence of
MEASURED facts, stated explicitly), or **HYPOTHESIS** (plausible but not yet
confirmed — flagged for follow-up, never used to justify a verdict on its own).

---

## 0. Method

Read in full: `PERSISTENT_OPTIMIZATION_LOOP.md`, `AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md`,
`BENCHMARK_COORDINATOR_SPEC.md`, `PERFORMANCE_CLAIM_VALIDATION_SPEC.md`,
`TRUSTED_RUNTIME_PROMOTION_SPEC.md`, `WARM_RUNTIME_VERIFIER_INTEGRATION_SPEC.md`,
`benchmark_results/CURRENT_STATE.md`, `benchmark_results/CURRENT_STATE.json`,
`benchmark_results/experiments/composition_sweep_inventory_2026-08-01.md`,
`benchmark_results/experiments/route_reuse_prefetch_candidate_2026-08-01.md/.json`,
`k3_probe/bench_coordinator.py`, `k3_probe/persistent_controller.py`,
`k3_probe/performance_claims.py`, `k3_probe/lab/route_reuse_screen_driver.py`.

Ran directly: the coordinator/controller/performance-claims/prefetch unit
test suites (52 passed); a structural (non-full-load) inspection of the
1.1 MB `route_reuse_screen8_postreboot_v5.json`; repository-wide `grep`
cross-reference sweeps for wiring between the "operational" path
(`bench_coordinator.py` + `persistent_controller.py` + `performance_claims.py`)
and the "verifier-owned" path (`k3_probe/lab/*`); `git status`/`git ls-files`
for durability.

Delegated to four background subagents, each with test execution and
citation requirements, all completed and folded in below: full code audit of
`k3_probe/lab/*` (manifest, evidence, launch, store, trace_adapter,
trusted_runtime, verify_runtime — 53 tests run, 53 passed) and
`k3_probe/golden/*` (canonical, schema, storage, identity, verifier,
launcher, runtime_capture, warm_integration); `HANDOFF.md` (1287 lines) full
history extraction; `k3_probe/warm_server.py` + `warm_protocol.py` +
`warm_client.py` + `warm_handlers.py` timing/contamination internals. Full
transcripts logged in `fable_workflow_review_experiment_log.md`.

---

## 1. Findings register (MEASURED unless stated)

| ID | Claim | Citation |
|----|-------|----------|
| F1 | `trusted_evidence` passed into `validate_performance_claim()` is hardcoded `{"verified": True, "coordinator": True}` at both call sites — not derived from independent re-verification. | `k3_probe/bench_coordinator.py:342-344`, `k3_probe/persistent_controller.py:490-492` |
| F2 | `performance_claim.sessions[]` raw records (timestamps, digests, chains, per-session environment) are entirely candidate-authored inside the same `candidate.json` the coordinator reads; the coordinator's own snapshot is one coarse global before/after pair never cross-checked per-session. | `k3_probe/bench_coordinator.py:285-371`, `k3_probe/performance_claims.py:172-276` |
| F3 | `k3_probe/lab/` (2213 lines: manifest/evidence/launch/store/trace_adapter/trusted_runtime/verify_runtime) is never imported by `bench_coordinator.py` or `persistent_controller.py`. `PROMOTABLE` never appears in any produced artifact. The specs' only legitimate promotion path is disconnected from the loop that touches hardware. | grep sweep, see experiment log |
| F4 | Zero artifacts under `benchmark_results/` carry a `performance_claim` envelope; no driver besides `performance_claims.py` itself constructs one. The semantic validator is fully built and unit-tested (52 passing) but has 0% real-world usage to date. | grep sweep, see experiment log |
| F5 | `bench_coordinator.py`, `persistent_controller.py`, `performance_claims.py`, all of `k3_probe/lab/` and `k3_probe/tests/`, every spec `.md` this review reads, and 62 files under `benchmark_results/experiments/` are untracked in git (not gitignored). Last commit predates essentially all trust infrastructure under review. | `git status --porcelain=v1 -uall`, `git ls-files` |
| F6 | MEASURED+DERIVED: `repository_identity()`'s tree fingerprint is `sha256(head + git status --untracked-files=all + git diff --binary HEAD)`. `git diff` never includes untracked-file *content*. DERIVED: in-place content edits to any untracked file — including the coordinator's own source and the whole `lab/` package — are invisible to the postflight self-mutation check. | `k3_probe/bench_coordinator.py:178-187` |
| F7 | The driver behind the most recent real hardware artifact times its A/B comparison using the warm server's *own* self-reported `wall_time_ms_total` (not an independent coordinator-owned clock), and computes its own advance/reject `"decision"` field inside the untrusted driver before publication. N=2 samples per arm. KDA/MLA roots explicitly not exposed. | `k3_probe/lab/route_reuse_screen_driver.py:98-181` |
| F8 | That same artifact was published under only 3 declarative gates (`status`, `exact`, `fallback_used`), bypassing the controller's 9-item mandatory set entirely — because it was invoked directly, not through `persistent_controller.py`. Confirms F5/F6 empirically (`dirty=true`, fingerprint recorded). | `route_reuse_screen8_postreboot_v5.json: coordinator.*` |

Rejected hypothesis: *"The coordinator's declarative `--require` gate provides
independent correctness verification."* Refuted — `check_requirements()`
(`bench_coordinator.py:246-257`) is pure dict-path equality against
candidate-self-reported values; nothing is recomputed or independently
observed.

F9-F43 (host-state gate internals, the `k3_probe/lab/` and `k3_probe/golden/`
trust-stack audits, warm-server timing internals, and the `HANDOFF.md`
history extraction) are cited inline with full file:line citations throughout
sections 4-9 below, and are recorded in full in
`fable_workflow_review_checkpoint.json`'s `findings_register`.

---

## 2. Q1 — Is the objective correctly defined, physically plausible, and protected?

**Not singularly defined — three drifting versions coexist.**

| Document | Statistic required | Sessions | Long-run check |
|---|---|---|---|
| `AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md` §1/§9 | single pooled `total_tokens/total_wall_time`, strict `>1` | unspecified count here (§9 elsewhere says 3) | none |
| `SUSTAINED_1TOK_EXPERIMENT_SPEC.md` §"Promotion thresholds" (lines 114-118) | **median** sustained `>=1.0` **and** **arithmetic-mean** sustained `>=1.0` (both, independently) | 3 independent 64-token sessions satisfying **both** thresholds | **a continuous 512-token session** (or longest available corpus) must also clear both thresholds in aggregate |
| `k3_probe/performance_claims.py` (the only code that actually gates anything) | single pooled `total_tokens/total_wall_time` via `_validate_raw_sessions` (lines 266-275), strict `> 1.0` checked only in `persistent_controller.py:493` | `independent_sessions >= 3`, each `consecutive_tokens_per_session >= 16` | **not implemented** |

MEASURED: `grep -n "median" k3_probe/performance_claims.py` finds "median" exactly
once, and it is in the **forbidden**-fields tuple
(`median_hot_token_rate`, line 119) — i.e. the code knows how to *reject* an
illegitimate median-of-per-token-rates gaming pattern, but has no mechanism to
*compute or require* the legitimate "median across independent sessions"
statistic `SUSTAINED_1TOK_EXPERIMENT_SPEC.md` actually demands. MEASURED:
`grep -rn "512" k3_probe/*.py` returns only unrelated MLA `kv_rank=512`
dimension hits — no 512-token continuous-session concept exists in code.
MEASURED: `persistent_controller.py` contains zero references to `median`,
`512`, or the filename `SUSTAINED_1TOK_EXPERIMENT_SPEC`. **F18**.

DERIVED: this means the most rigorous, most specific goal statement in the
repository (the dual median+mean gate and the 512-token continuous
requirement) is not what actually gates the persistent controller's one
`action=="complete"` decision path (`_completion_proven()`,
`persistent_controller.py:478-497`) — that path only ever checks the
weaker single-aggregate, 3×16-token-minimum version. A candidate could
satisfy the code's gate while failing the project's own more rigorous
written promotion threshold, and nothing would flag the discrepancy.

**Physically plausible?** DERIVED, weakly yes at the single-step level, unproven
at sustained scale. The same direct-grouped-ingestion code path already
exceeds the target on a hot single-token diagnostic — 1.514 tok/s
(`CURRENT_STATE.md` "Clean full-depth repeat" line) — so 1.0 tok/s is not
obviously blocked by raw per-step compute. The best **genuine** sustained
(64-token, real recurrent attention) result on record is 0.2798 tok/s
aggregate / 0.2822 tok/s median-latency (`CURRENT_STATE.json
.sustained_direct_grouped_generation`), roughly 3.5-3.6x below goal, and that
gap has never been closed even once, let alone sustained for 512 tokens.
No document or artifact claims the 512-token form has ever been attempted.

**Protected against substitution?** Mixed — strong on paper, effectively
theoretical in practice today:
- prefill / teacher-forced / perfect-draft / hot-single-token: well protected
  *in the validator*. `performance_claims.py`'s `_class_contradictions()`
  recursively walks the entire claim document (lines 122-134) hunting for
  `teacher_forced`, `perfect_draft`, `known_future_tokens`, etc. at any
  nesting depth, not just top-level — a genuinely well-designed anti-gaming
  check, and the required adversarial test list from
  `PERFORMANCE_CLAIM_VALIDATION_SPEC.md` is implemented (52 tests passing,
  see F4's companion test run). **But** per F4, zero real artifacts have ever
  been run through this validator, so this protection has never actually
  gated a real publication — it is available, not yet operative.
- batch: named only in prose (`SUSTAINED_1TOK_EXPERIMENT_SPEC.md`: "batch
  throughput ... diagnostic only"), with **no corresponding schema field or
  validator rule** anywhere in `performance_claims.py`. **F19.** Today's
  protection against a batched-throughput number being reported as
  single-stream sustained decode rests entirely on the fact that nothing in
  `warm_server.py`'s architecture currently serves more than one concurrent
  stream — an architectural accident, not an enforced invariant.
- stale-process: the schema carries the right fields to catch this
  (`sessions[].process_id`, `sessions[].lock_run_id`) but **nothing cross-checks
  them against the coordinator's own independently observed `child_pid` /
  lock metadata** — `validate_performance_claim()` receives only the
  candidate's `claim` sub-object, never the surrounding `coordinator`
  provenance block that `bench_coordinator.py` builds *after* semantic
  validation already ran (`bench_coordinator.py:336-364`: validation at line
  342, `coordinator` dict assembled at line 359). **F20.** Combined with F1
  (`trusted_evidence` hardcoded `True`), a stale or otherwise-unrelated
  process's self-reported session data would validate exactly as well as a
  genuine one, provided it is internally arithmetic-consistent.

## 3. Q2 — Does the promotion ladder prove what it claims?

**No — the ladder that is well-built exists in code nobody calls; the code
that actually runs implements a different, weaker ladder.**

The *designed* ladder (`AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md` §11,
`TRUSTED_RUNTIME_PROMOTION_SPEC.md` §12: manifest audit → isolated real case →
captured replay → full layer → all 92 layers → 16 tokens → 64 tokens → three
64-token confirmations → default-off integration) is genuinely rigorous on
paper, and its one real implementation — `k3_probe/lab/manifest.py`'s
`PromotionStateMachine` — is *correctly built*: `next_stage()` computes
exactly one legal successor, `begin()` rejects any manifest whose stage isn't
that computed successor or whose `predecessor_evidence_root` doesn't match the
evidence tip, `finish()` requires a real signed `EvidenceRecord` and
cross-checks manifest/candidate/oracle/matrix/predecessor roots (subagent
findings, `manifest.py:545-614`, tested at `test_manifest.py:210-282`). This
is a genuine, non-trivial piece of correct engineering.

It is also, per the cross-reference sweep (F3) and the lab-stack audit,
**instantiated nowhere outside its own module exports and its own unit
tests.** No real candidate — including the direct-grouped-expert-ingestion
candidate currently sitting default-off in production, and the route-reuse
candidate rejected this week — has ever had its stage progression governed
by this state machine. Two further facts compound this:

- The evidence layer meant to make each stage tamper-evident
  (`k3_probe/lab/evidence.py`) implements real Ed25519 signing code, but the
  `cryptography` package it requires **is not installed in `.venv312` and not
  declared in `k3_probe/requirements.txt`** — the Ed25519 path has never
  executed once, even in tests, which all use `hmac_signer`/`hmac_verifier`
  (a shared secret known to both signer and verifier in the same test
  process — not a boundary between an untrusted candidate and a trusted
  verifier). The code and its own README self-disclose this
  ("Local HMAC signing is only a test/trusted-storage provider and cannot
  represent promotion-isolated evidence" — `README.md:19-20`). **F14.**
- The isolation level that is a *precondition* for any `PROMOTABLE` verdict
  under the contract (`promotion_isolated`: separate OS principal or VM,
  independently attested) is not implemented at all —
  `k3_probe/lab/launch.py` **hardcodes `effective_level =
  TrustLevel.DIAGNOSTIC_SAME_HOST`** regardless of what a caller requests,
  and its own docstring states plainly: "It is a diagnostic same-host
  launcher, not an isolation boundary... this module does not impose the
  OS/VM confinement required for promotion" (`launch.py:8-14, 257-264`).
  **F15.** This means that even if the state machine above were wired up
  and every stage genuinely passed, **no candidate in this repository is
  currently capable of reaching a `PROMOTABLE` verdict** — the ceiling is
  architectural, not evidentiary.

Meanwhile the path that *does* touch real hardware today
(`bench_coordinator.py` + `persistent_controller.py`) implements a
parallel, much shallower notion of promotion that never consults any of the
above: `_completion_proven()` walks the evidence index for any artifact
carrying a `performance_claim`, hardcodes `trusted_evidence` (F1), and
declares victory on a single pooled-aggregate number from as few as 3
sessions of 16 tokens each (F18) — no manifest audit, no isolated-real-case
→ captured-replay → full-layer → 92-layer progression, no signed evidence
chain, no isolation attestation. F3/F16/F17 (lab-stack audit) additionally
confirm: `verify_runtime.py` — the one CLI meant to be *the* verifier-owned
promotion entry point — has a real-argument code path that does nothing but
validate five flags are non-`None` and then unconditionally print
`"UNMEASURED"` and exit 2; its own test is literally named
`test_real_command_fails_closed_until_isolated_adapter_exists`.

Individually, most of the *component* checks the ladder is supposed to
compose (exact-hash comparison, no-swap-growth, no-fallback boolean,
process-tree contamination) are real and independently exercised somewhere
in this repository — `k3_probe/golden/verifier.py` and each benchmark
driver's own A/B `exact_checks`, `bench_coordinator.py`'s `contamination()`,
and the `DELTAFIN_GAP_ANALYSIS.md` real-weight Metal-kernel rejection (a
concrete, correctly-enforced exactness rejection at max-abs `1.19e-7`,
`benchmark_results/experiments/deltafin_metal_whole_moe_real_case_rejection_2026-08-01.json`)
all show exactness gates genuinely firing in practice. What does not exist is
a single mechanism that **chains** these component checks into one
tamper-evident, stage-ordered, independently-attested record from "candidate
proposed" to "PROMOTABLE." The concrete illustration is F7/F8: the most
recent real hardware artifact cleared roughly 2 of the ladder's 9 stages'
worth of checking (token/logits/hidden/routes exact on an 8-token screen;
KDA/MLA explicitly and honestly not exposed; no 16-token, 64-token, or
three-session stage attempted) and computed its own advance/reject verdict
inside the untrusted driver before publication. This particular verdict
happened to be a correct rejection — but nothing in the code would have
stopped an otherwise-identical run that measured `speedup >= 1.0` from
publishing `"decision": "advance_to_16_token_full_gate"` with exactly the
same shallow evidentiary weight, and no downstream mechanism exists that
would refuse to treat that self-declared decision as a real stage pass.

## 4. Q3 — Connectivity: are controller, coordinator, warm wire, registry, and evidence ledger actually connected?

**No. There are four separate systems that each hold a piece of the trust
story, and none of them are wired to each other end to end.**

```
 (1) OPERATIONAL — the only one that touches real hardware and the only
     one with a live "declare complete" decision path
     persistent_controller.py --run_benchmark--> bench_coordinator.py --child-->
     candidate driver --self-reports--> performance_claims.py (trusted_evidence
     hardcoded True, F1) --> evidence_index.json --> _completion_proven()

 (2) k3_probe/lab/  — verifier-owned promotion primitives (manifest,
     evidence, launch, store, trusted_runtime, verify_runtime): correctly
     built where it matters (PromotionStateMachine stage/predecessor/signature
     enforcement), never imported by (1). verify_runtime.py's real path is a
     no-op that prints UNMEASURED. launch.py cannot produce anything above
     diagnostic_same_host even if wired up.

 (3) k3_probe/golden/ — golden-trace capture/verification: genuinely
     tamper-evident suite storage, never imported by (1) or (2). Imported
     only by warm_handlers.py/perfect_draft.py, feeding the perfect-draft
     diagnostic line of work exclusively.

 (4) HANDOFF.md-documented history — the project's actual continuity
     record, which never mentions (2), (3), or any of the five governance
     specs at all (F39/F42).
```

Every one of the master question's named connections has a break:

- **controller ↔ coordinator**: connected and working (`run_benchmark()` shells
  out to `bench_coordinator.py run` with 9 mandatory `--require` gates). This
  edge is real.
- **coordinator ↔ warm wire**: *not* connected. `bench_coordinator.py` has zero
  references to `warm_client`/`warm_protocol`/`ping`/`stats`; `EXIT_WARM_SERVER`
  is defined and never raised anywhere in the repo. The "warm-server contract"
  in `BENCHMARK_COORDINATOR_SPEC.md` (identity check before reuse, refuse an
  unhealthy/mismatched server) has no implementation to point to.
- **coordinator ↔ candidate registry**: there is no candidate registry.
  `_safe_benchmark_command()` only checks that the driver file lives inside a
  Luna workspace and that the interpreter is the pinned venv — it does not
  check the driver against any resolved-manifest/hash allowlist the way
  `AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md` §4's `ResolvedExperimentManifest`
  requires.
- **coordinator/controller ↔ result schema (performance_claims.py)**: connected,
  but the connection is one-directional and self-trusting — `trusted_evidence`
  is a hardcoded literal (F1), never derived from the coordinator's own
  independently observed process/lock/timing state, which the validator never
  even receives (F20).
- **result schema ↔ durable evidence ledger (k3_probe/lab/evidence.py,
  store.py)**: not connected at all. `_completion_proven()` reads
  `evidence_index.json` (a flat JSON array the controller itself appends to,
  with sha256 self-consistency checks) — a real but modest mechanism, wholly
  separate from the signed, hash-chained `EvidenceStore` in `k3_probe/lab/store.py`,
  which has never been instantiated with a real record.
- **warm wire ↔ golden verifier**: connected, but only for the perfect-draft
  diagnostic path (`perfect_draft.py`, `warm_handlers.py`'s `golden_trace_step`),
  never for the sustained-decode path this review is about.

### Every concrete path a good candidate can be wrongly rejected

- A driver that reports a correctness field in a differently-shaped-but-equivalent
  form (F11's v3 case: `exact` as an all-`True` dict instead of a top-level
  `True`) is rejected outright by `check_requirements()`'s strict `!=`
  comparison — this is a *good*, intentional fail-closed behavior, but it
  means a genuinely-passing candidate can be discarded by a pure serialization
  mismatch with no distinction from a real correctness failure. (Observed
  happening for real, not hypothetical — F11.)
- Any transient host page-out during a long session invalidates the entire
  run at `allowance=0` default (F11's v4 case) — correct per the conservative
  design, but means a genuinely-fast, genuinely-correct candidate can lose an
  hour of wall-clock to unrelated OS activity with no partial-credit or retry-
  the-tail-only mechanism.
- Two independently-running experiments (manual invocation vs.
  persistent-controller-driven) contend for one exclusive lock with no queue —
  a good candidate's run can simply fail to start (`EXIT_LOCKED`) because an
  unrelated experiment happened to be running (F11's `-final` case).

### Every concrete path a bad claim can pass

- Any internally-consistent, arithmetically-correct `performance_claim`
  document — regardless of whether the underlying process that produced its
  `sessions[]` records was actually the coordinator's own child, actually held
  the lock, or actually ran on this hardware at all — passes `validate_performance_claim()`
  because `trusted_evidence` is unconditionally `{"verified": True, "coordinator": True}`
  (F1) and no field in the claim is cross-checked against the coordinator's
  independently-observed `child_pid`/lock metadata (F20). This is the same
  mechanism `_completion_proven()` uses to decide whether the entire lab is
  "done" (`persistent_controller.py:490-497`).
- Every timing number produced through this coordinator to date is self-reported
  by the same process being measured — there is no coordinator-owned clock
  anywhere in the codebase (F29) — so a driver with a subtly wrong (not even
  malicious — just buggy) internal timer would produce a fully "coordinator-certified"
  but wrong number, with nothing positioned to catch it.
- A driver may compute its own advance/reject verdict and publish it as a
  `"decision"` field inside the coordinator-attested JSON (F7); nothing
  downstream distinguishes a driver's self-declared verdict from a real gate
  outcome.
- A claim can set `include_output_digest`/`allocator_cache_policy=always` and
  have hashing/cache-clear overhead silently included inside its own timed
  window (F30) — a violation of the contract's own instrumentation-exclusion
  rule that nothing currently detects.
- A reset-then-measure protocol that has a *systematic* (not intermittent)
  state-leak bug would produce internally self-consistent, exact-matching
  results across every "independent" session, because every session in the
  same process passes through the identical buggy reset — self-consistency is
  being used as the only independence proxy today, and it cannot distinguish
  "genuinely independent" from "consistently contaminated" (F33).
- Nothing prevents a `SAMPLED` (spec-defined as diagnostic-only) checkpoint
  identity from being silently accepted wherever a `STRONG` one was intended,
  because no caller of `k3_probe/golden/identity.py` ever invokes the
  fail-closed `require_strong_checkpoint_manifest` helper that exists
  specifically to prevent this (F25).

## 5. Q4 — Are host-state gates calibrated? Is setup separated from timed decode?

**Partially, and unevenly.** Swap and page-out deltas are genuinely measured
(`sysctl -n vm.swapusage`, `vm_stat`) and gated at a conservative
zero-tolerance default — and this is not merely a design claim, it is
*proven working in the field*: a real page-out contamination event
correctly invalidated a real run this week (F11, exit 16, "page-outs grew by
2713, allowance 0"). That part of the host-state gate is calibrated and
trustworthy.

Everything else in "swap, page-outs, compression, cache warming, temperature,
process contamination" is either dead, absent, or only partially mitigated:

- **Memory pressure**: dead code. `system_snapshot()` hardcodes the literal
  string `"unknown"` (`bench_coordinator.py:172`) and never queries real
  pressure state; the gate that checks `== "critical"` (`:217`) can never
  fire regardless of actual host state. This is not a calibration problem —
  there is nothing to calibrate.
- **Memory compression**: not captured at all (no field, no query).
- **Temperature/thermal state**: not captured anywhere in the coordinator or
  warm server, and not even listed as a required field in
  `BENCHMARK_COORDINATOR_SPEC.md`'s own "Machine-state snapshot" section —
  yet `SUSTAINED_1TOK_EXPERIMENT_SPEC.md`'s "Run cleanliness" section
  explicitly requires checking "stable power/thermal state." One governing
  document names the requirement; nothing implements it; the document that
  would enforce it (the coordinator spec) doesn't even carry the field.
- **Cache warming**: reasonably well understood as a confound (documented in
  `HANDOFF.md` with a `run_index`/`config_run_count` mitigation, and
  addressed operationally by the A,B,B,A interleaving pattern in the most
  recent real driver) but not eliminated — see the reset-independence concern
  below.
- **Process contamination**: well designed at the *process* level (PID-ancestry-based,
  correctly excludes the coordinator's own tree, field-tested through a real
  orphan-process catch, F11) but has no visibility at the *socket-client*
  level — the warm server's Unix socket has zero peer-credential
  authentication, and contamination detection cannot see a rogue local
  process that connects and issues RPCs without ever appearing as a
  distinguishable OS process the pattern-matcher flags (F34).

**Setup vs. timed-decode separation is the sharpest concrete finding here.**
`AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md` §6 states plainly: "Timed
production-shape runs must not include host-copy/hash instrumentation."
`warm_handlers.py`'s token-step timer starts at a real monotonic
`time.perf_counter()` and correctly excludes one-time setup (grouped-buffer
allocation, prefetcher construction) — but the *same* timed window also
executes `hashlib.sha256` digest computation and `mx.clear_cache()` whenever
the caller requests `include_output_digest`/`allocator_cache_policy="always"`
(`warm_handlers.py:556-567`), which the most recent real driver does for both
arms of its comparison (F30). Applied identically to both arms, this biases
the *absolute* number, not necessarily the *ratio* between arms — but it is a
direct, named, currently-unenforced contract violation, and "identical bias
cancels out" is an assumption, not something anything currently verifies.

## 6. Q5 — Does the workflow preserve evidence across reboot, interruption, schema changes, and stale locks?

**The mechanics that were actually exercised this week work well. The
mechanics nobody has exercised yet are unproven, and the durability of the
trust *code itself* has a real, specific hole.**

Positive, field-proven evidence (not just unit tests): a real five-attempt
failure/recovery campaign on 2026-08-01/02 (F11) shows the coordinator
correctly handling — with no corruption and no phantom published result — a
real `Ctrl-C`/interrupt, a real orphaned competing process from that
interrupt, a real cross-experiment lock collision against a concurrently
running persistent-controller campaign, a real schema-shape rejection, and a
real page-out contamination event, before a sixth attempt published cleanly.
`persistent_controller.py`'s own interrupted-Luna/interrupted-benchmark
resume logic is exercised by dedicated tests
(`test_unattended_restart_resumes_interrupted_luna_without_new_fable_call`,
`test_unattended_restart_blocks_if_interrupted_action_lost_its_decision`).
Stale-lock handling is correct by construction (kernel `flock` is the sole
authority, never PID existence) and is observably true of the current
on-disk state (`/tmp/k3-benchmark.lock` holds metadata from an exited
process; the kernel lock itself is released).

Two real gaps:

1. **Progress-file history is not append-only.** `_progress()` atomically
   *overwrites* the `--progress` path at every state transition
   (`_atomic_json`, full replace). The entire five-attempt failure trail in
   F11 survived only because the operator manually varied the `--name`/`--progress`
   filename on every retry (`_v2`, `_v3`, ...). Had a retry reused the same
   progress path — the more natural default for "retry the same experiment"
   — the earlier failure evidence would have been silently overwritten and
   lost. The coordinator provides no append-only, per-experiment audit trail
   of its own; durability of the failure history is a caller-discipline
   convention, not a guarantee (F12).
2. **The trust code's own durability has a specific, checkable hole.**
   `bench_coordinator.py`, `persistent_controller.py`, `performance_claims.py`,
   all of `k3_probe/lab/` and `k3_probe/tests/`, every spec `.md` file this
   review reads, and 62 files under `benchmark_results/experiments/` are
   untracked in git — not gitignored, genuinely absent from any commit (F5).
   Worse, `repository_identity()`'s own self-mutation check — the mechanism
   meant to catch "the benchmark child mutated repository state" — computes
   its fingerprint from `git status` (paths only) plus `git diff HEAD`
   (tracked-file content only). `git diff` never carries untracked-file
   *content*. So an in-place content edit to any of these untracked files,
   including the coordinator's own source, changes neither term of the
   fingerprint (F6) — confirmed empirically on the most recent real artifact
   (`route_reuse_screen8_postreboot_v5.json`: `dirty: true`,
   `tree_state_sha256: 708d35d6...`, unchanged by untracked-file content
   edits). The guard cannot see tampering with itself.

Schema-change resilience is confirmed only for one layer: `performance_claims.py`
explicitly checks `schema_version == "1"` and fails closed on mismatch. No
evidence was found — positive or negative — of a tested migration path for
the coordinator's own artifact schema, the `k3_probe/lab/evidence.py` record
schema, or the golden-suite schema; this is flagged as an open question
(HYPOTHESIS: untested, not confirmed broken) rather than a confirmed gap.

Finally, a documentation-continuity gap compounds all of the above: none of
the five governance specs, and neither `k3_probe/lab/` nor `k3_probe/golden/`,
are mentioned anywhere in the project's own 1287-line running handoff
document (F39/F42/F43) — the trust layer this review audits was built on a
track that the project's primary continuity record never cross-references,
independent of and in addition to its git-tracking gap.

## 7. Q6 — Is the goal too narrow, too broad, or internally inconsistent?

**The number is right-sized; its definition is fragmented across three
documents with none of the differences actually enforced in code.** Nothing
in this review found evidence that 1.0 tok/s is arbitrary, too easy, or
physically unreachable — a same-code-path hot single-token measurement
already clears it (1.514 tok/s), and the best genuine sustained result to
date (0.2798 avg / 0.2822 median tok/s at 64 tokens) is a real, honestly
reported ~3.5-3.6x short of it. **Do not lower it.** The problem is
definitional fragmentation (F18):

| | statistic | sessions required | long-run check |
|---|---|---|---|
| `AUTONOMOUS_EXPERIMENT_LAB_CONTRACT.md` | single pooled aggregate, strict `>1` | 3 (stated separately in §9) | none |
| `SUSTAINED_1TOK_EXPERIMENT_SPEC.md` (most complete) | median **and** mean, both `>=1.0` | 3×64-token, both thresholds | **512-token continuous, both thresholds** |
| `performance_claims.py` / `persistent_controller._completion_proven()` (what actually gates the one live completion path) | single pooled aggregate, strict `>1.0` | `>=3`, each `>=16` tokens | **not implemented** |

**Recommended canonical wording** (consolidate into one document —
`SUSTAINED_1TOK_EXPERIMENT_SPEC.md` is already the closest to complete —
and have every other spec and every code docstring cite it by name instead of
paraphrasing):

> A candidate satisfies the K3 sustained-decode objective only when, for one
> resolved manifest and one candidate identity: **(1)** arithmetic-mean
> tokens/second `>= 1.0` **and** median tokens/second `>= 1.0`, both computed
> as `committed_tokens / coordinator-owned wall time` with no host-copy/hash
> instrumentation inside the timed interval, across **at least three
> independent 64-consecutive-token sessions plus one continuous session of at
> least 512 tokens**, all satisfying both thresholds; **(2)** every protected
> observable (token IDs, logits, final hidden states, ordered routes and
> weights, KDA root, MLA root) exactly matches a sealed oracle under
> `promotion_isolated` assurance; **(3)** `fallback_used=false`, swap and
> page-out growth are zero, and memory pressure is an actually-measured
> value, not a placeholder; **(4)** session process/lock identity is verified
> against the coordinator's own independent observation, not self-reported
> only; **(5)** the evidence record is signed by a verifier key the candidate
> cannot access and hash-chained to its predecessor stage.

Non-negotiable invariants worth stating explicitly because this review found
each one currently unenforced somewhere in the chain: *the timer is never the
candidate's own clock; the trust flag is never a hardcoded literal; a
driver's self-declared decision is never treated as a gate outcome; "batch"
and "stale-process" are named exclusions with actual schema fields and
validator rules, not just prose.*

## 8. Q7 — Top five workflow repairs ranked by evidence value per engineering hour

Ranked by how much genuine trustworthiness each buys relative to how much
code it takes, not by architectural purity:

1. **Give the coordinator its own clock; stop timing instrumentation.**
   `bench_coordinator.py` already timestamps process start with
   `time.monotonic()` — extending that ownership to the token-boundary
   events the "sustained throughput" formula is defined on, and moving
   `hashlib.sha256`/`mx.clear_cache()` calls outside `warm_handlers.py`'s
   timed window (`:556-567`), closes the single most repeated, most
   explicitly named requirement in every governing spec ("coordinator-owned
   wall time," verbatim in three documents) for a small, surgical change to
   code that already has the right shape. (F29, F30)
2. **Fix the two dead/never-attempted host-state checks.** Replace the
   hardcoded `"memory_pressure": "unknown"` with a real query, and make
   `bench_coordinator.py` actually call the already-existing `ping`/`stats`
   warm-client RPCs before reuse so `EXIT_WARM_SERVER` can fire at least
   once. Both are near-mechanical edits that convert a named, spec-required
   gate from decorative to real. (F9, F29, F32)
3. **Run one real claim through `performance_claims.py` end to end.** The
   validator is fully built and passes 52 tests, and has *never once* touched
   a produced artifact (F4). Wiring one real driver to emit a genuine
   `sustained_decode` envelope — even a small one — validates months of
   already-correct design work and will surface any remaining plumbing
   friction while the stakes are still low.
4. **Replace the hardcoded `trusted_evidence` with a real cross-check.**
   Thread the coordinator's own independently observed `child_pid` and lock
   metadata into the validation call and compare them against
   `sessions[].process_id`/`lock_run_id` instead of asserting
   `{"verified": True, "coordinator": True}` unconditionally. Both sides of
   this comparison already exist as data; they are simply never compared.
   This is the one repair that directly closes the "stale-process
   substitution" failure mode named in the master question. (F1, F20)
5. **Consolidate the goal statement into one cited document.** Pure
   documentation cost, meaningful risk reduction: today three different
   pass/fail bars coexist, and nothing stops a future decision from
   satisfying the weakest one while believing the strongest one was met. (F18, Q6)

Deliberately ranked *below* these five despite being directionally correct:
installing `cryptography` and wiring real Ed25519 signing into
`k3_probe/lab/evidence.py` (cheap, but signs evidence nobody in the
operational path reads — F3/F14); building the real `promotion_isolated`
VM/OS boundary in `launch.py` (the *correct* eventual answer, but a
substantial systems-engineering project relative to the fact that nothing
today is even attempting to reach `PROMOTABLE` — the actual operating mode is
`diagnostic_same_host` plus human review, which this work doesn't change in
the near term).

## 9. Decision tree

**What must be repaired before the next hardware run** — depends on what that
run is for:
- If it is another manually-reviewed screening run (like the route-reuse
  campaign this week), the existing lock/publish/contamination machinery is
  proven safe against corruption (F11); the one mandatory precondition is
  procedural, not code: whoever reads the result must independently re-derive
  any `"decision"`/`"advance_to_*"` field from the raw numbers rather than
  trusting the driver's self-declared verdict (F7), and must not read
  `"memory_pressure"` in the output as meaning anything (F9).
- If the run's result could plausibly reach `persistent_controller._completion_proven()`
  and result in Fable declaring `action=complete` — i.e. unattended or
  semi-autonomous operation, which is not hypothetical, since a
  persistent-controller-driven experiment was genuinely running concurrently
  with manual work this week (F11's lock-collision case) — repairs #1-#4 in
  Q7 should land first. Today that path's only defense against a confidently
  wrong (not necessarily adversarial) candidate is a well-built validator
  whose trust flag is a hardcoded literal.

**What evidence would prove the workflow trustworthy** — a real
`sustained_decode` claim that (a) passes `performance_claims.py` with
`trusted_evidence` derived from an actual coordinator-independent check
rather than a hardcoded dict, (b) is timed by a coordinator-owned clock, not
a self-reported one, (c) satisfies `SUSTAINED_1TOK_EXPERIMENT_SPEC.md`'s full
threshold (median *and* mean, three 64-token sessions *and* one 512-token
session), and (d) survives one deliberate, real (not unit-test-fake)
end-to-end red-team attempt to feed a fabricated-but-internally-consistent
claim through the actual coordinator+controller wiring and watch it get
rejected. Nothing in this review found that fourth kind of evidence anywhere
— every adversarial test found (52+53 unit tests, `DELTAFIN_GAP_ANALYSIS.md`'s
real kernel rejection) exercises a component in isolation, never the full
wired path with a real coordinator process in the loop.

**Whether the >=1.0 goal remains valid** — yes, unchanged. Nothing found here
suggests the target is mis-scaled; what this review found is a workflow that
has been conservative and mostly self-correcting in its actual promotion
history (one flip in the entire visible history, two rollbacks, one
self-caught false-positive cold-start artifact — F36) while resting that
conservatism on human review rather than on the code-enforced trust ladder,
which is either disconnected (`k3_probe/lab/`, `k3_probe/golden/`) or
theoretical (the operational path's validator, 0% real usage to date). The
goal should stay exactly where it is; what should change is closing the gap
between the protections that exist on paper and the protections that
actually run.

---

*This report will be rewritten section-by-section as each phase completes;
the checkpoint JSON is the authoritative resume point if this run is
interrupted.*
