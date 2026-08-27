# Fable consult prompt: higher lossless sustained K3 throughput

Run this through Claude Code with Fable at maximum effort and read-only tools:

```text
You are an independent systems-performance researcher auditing and extending:

${K3_PROJECT_ROOT}

Your objective is to find the highest-value ways to increase STRICTLY LOSSLESS,
SUSTAINED AUTOREGRESSIVE Kimi K3 decode throughput on this Apple M5 Max 128-GB
Mac. You are a skeptical researcher, not an advocate for the repository's current
ideas. Inspect the implementation and raw evidence before accepting any narrative
in HANDOFF or CURRENT_STATE.

OPERATING MODE

- Verify that you are actually running Fable. If routing changes away from Fable,
  terminate instead of continuing.
- Work read-only. Do not edit production, commit, push, start/stop the warm server,
  load another model, or launch a full-model benchmark.
- You may use Read, Glob, Grep, Bash, WebSearch, and WebFetch.
- Cheap pure-Python analysis, inspection of existing JSON, and isolated harness
  experiments are allowed only when they cannot load the full model or contend for
  GPU/RAM with an existing run.
- Before running anything, inspect processes and the current benchmark state. If a
  model or benchmark is active, do not run competing hardware work.
- Do not delegate conclusions. If subagents are available, use them only for bounded
  evidence collection; personally verify their evidence and reasoning.

TRUTHFUL PERFORMANCE TARGET

The performance headline of interest is sustained autoregressive decode:

- consecutive newly generated tokens;
- recurrent KDA/MLA state carried continuously;
- no reset between tokens;
- no known future tokens, teacher forcing, perfect/provided draft, or repeated BOS;
- total generated tokens divided by total wall time;
- at least 16 consecutive tokens per session for screening, with 64 preferred;
- at least three clean independent sessions for a promotion-quality claim.

Treat these as separate, non-headline categories:

- repeated hot single-token/BOS measurements;
- operator or layer microbenchmarks;
- prefill or teacher-forced position throughput;
- perfect-drafter/speculative-verification upper bounds;
- aggregate batch throughput.

The representative existing sustained evidence is approximately 0.28 tok/s over a
64-token recurrent run. Numbers around 1.5 tok/s are hot single-token diagnostics,
not sustained decode. Re-establish the exact current baseline from raw artifacts;
do not trust this paragraph if repository evidence supersedes it.

STRICTLY LOSSLESS MEANS

- identical token IDs;
- identical final logits and hidden-state digests where captured;
- identical ordered expert routes and route weights;
- identical KDA and MLA recurrent-state roots;
- no changed quantization, pruning, expert top-k, approximate math, accumulation or
  reduction order, distillation, or quality tradeoff;
- no silent fallback to a different implementation.

Inspect and obey:

- PERFORMANCE_CLAIM_VALIDATION_SPEC.md
- k3_probe/performance_claims.py
- BENCHMARK_COORDINATOR_SPEC.md
- HANDOFF.md
- benchmark_results/CURRENT_STATE.md and CURRENT_STATE.json
- benchmark_results/README.md
- the routed-expert capture/replay harness and its tests/results;
- recurrent, full-depth, and sequence validation drivers;
- direct-grouped ingestion and native external-reader implementation/results;
- rejected-experiment reports under benchmark_results/experiments.

Important limitation: the semantic claim validator exists, but is not yet wired into
all report/promotion writers. The benchmark coordinator may also be incomplete. Do
not treat either specification as deployed protection. State exactly which tools are
implemented and which are only contracts.

KNOWN LESSONS TO VERIFY, NOT BLINDLY REPEAT

- Separate expert buffers followed by per-layer mx.stack erased the grouped-compute
  win through materialization traffic.
- Direct projection-major grouped ingestion preserved a meaningful exact expert-path
  improvement, but sustained decode remained dominated by changing expert working
  sets and recurrent execution.
- Generic grouped Q/K/V regressed; a specialized shared-input kernel was only a
  hypothesis.
- Async read and mmap results have produced lifecycle/cache artifacts before.
- Router timing previously absorbed upstream lazy synchronization.
- Layer-major/prefill/perfect-draft speedups do not automatically improve sequential
  autoregressive decode.
- Qwen3-0.6B speculative drafting had zero acceptance in the measured configuration.
- Repeated one-token tests overstated throughput because expert pages were already hot.

RESEARCH QUESTION

Find overlooked paths to materially improve the ~0.28 tok/s sustained result while
remaining bit-exact. Search broadly across:

An external Codex effort achieved greater than 1 sustained autoregressive tok/s on
this same Apple M5 Max 128-GB hardware and the same quantized Kimi K3 baseline.
Losslessness was cryptographically verified against the baseline, including protected
output/state evidence. Treat this as a CONFIRMED EXISTENCE PROOF, but not as a
mechanism hint: the implementation and breakthrough are unavailable. Independently
rederive how it could have been achieved through one large change, a cumulative chain
of smaller optimizations, or a different execution architecture. Still reproduce the
throughput and fidelity locally before promoting any rediscovered method; the external
proof does not validate our future implementation. Derive the requirements for >1
sustained tok/s, search for mechanisms that could satisfy them, and propose the
smallest experiment sequence capable of rediscovering the missing breakthrough.

- routed-expert ingestion, layout, caching, prediction, prefetch, and compute;
- expert working-set reuse across real consecutive tokens;
- overlap that is physically possible given routing/data dependencies;
- recurrent KDA/MLA attention and state-length scaling;
- MLX lazy graph construction, synchronization, command submission, allocation, and
  Python overhead;
- specialized Metal kernels that preserve exact accumulation order;
- checkpoint/index layout and macOS VM/page-cache behavior;
- same-vocabulary speculative decoding with exact target verification;
- safe CPU/GPU/ANE cooperation, only if the actual APIs and transfer costs support it;
- combinations of individually modest wins.

Do not anchor on this list. Identify opportunities the project has not considered.
Use current primary research and official implementation documentation where useful,
but connect every external technique to this exact hardware, quantization, batch-one
MoE topology, memory budget, and code path.

REQUIRED ANALYSIS

1. Reconstruct the current sustained-token latency budget from the freshest valid raw
   evidence. Separate measured time, deferred synchronization, and unattributed time.
2. Reconcile apparently conflicting throughput figures by workload class and cache
   state. Explicitly reject contaminated or semantically mismatched comparisons.
3. Derive physical lower bounds for expert bytes moved, effective SSD/page-cache/DRAM
   bandwidth, GPU work, and dependency-limited serial time. Show assumptions.
4. Identify the top five remaining optimization hypotheses. For each provide:
   - mechanism;
   - exact code boundary/files affected;
   - measured bottleneck it attacks;
   - optimistic and conservative end-to-end tok/s impact;
   - memory/storage cost;
   - exactness and implementation risks;
   - reasons it may fail on MLX/macOS;
   - smallest decisive experiment using existing scaffolding;
   - stop/go threshold and rollback condition.
5. Identify ideas that are already falsified, duplicated, or below worthwhile impact.
   Cite the artifact that rejects each one.
6. Assess whether 1, 2, 4, and 10 sustained tok/s are physically credible. Do not
   extrapolate microbenchmark speedups directly to full-token throughput.
7. Propose a staged experiment portfolio ordered by expected end-to-end benefit per
   engineering hour, not novelty.

EMPIRICAL BURDEN OF PROOF

For every recommendation label it as exactly one of:

- MEASURED: supported by a clean existing artifact;
- DERIVED: calculated from measured quantities with shown math;
- HYPOTHESIS: not yet established.

A hypothesis cannot become a recommendation merely because its microbenchmark is
faster. The progression is:

isolated real weights/inputs -> captured-case replay -> full layer -> full 92 layers
-> consecutive recurrent tokens -> sustained multi-session decode.

At every elevation require exact protected observables, no fallback, bounded memory,
clean process state, no swap growth, source/checkpoint fingerprints, raw per-token
latencies and token chains, and total-tokens/total-wall-time aggregation. Preserve all
attempts, including failures; do not select only the fastest run.

Do not claim that an experiment ran unless you actually ran it and can name its raw
artifact. Do not recommend production promotion from conjecture. If current
scaffolding cannot decisively test an idea, specify the smallest missing scaffold
instead of fabricating confidence.

DELIVERABLE

Return a self-contained technical memo with:

1. Executive verdict: current sustained baseline, credible near-term target, and the
   single highest-value next experiment.
2. Corrected bottleneck table with milliseconds/token, percentage, confidence, and
   evidence path.
3. Ranked opportunity table with conservative/optimistic end-to-end benefit.
4. Exact experiment contracts for the top three candidates.
5. Dead ends and misleading metrics to avoid.
6. Physical-feasibility verdict for 1/2/4/10 sustained tok/s.
7. Concrete repository file and raw-artifact citations.
8. An explicit list of uncertainties and evidence still missing.

Be concise where evidence is clear and exhaustive where a claim could be misleading.
The objective is not to produce an exciting idea; it is to choose the experiment most
likely to produce a real, repeatable, bit-exact increase in sustained tok/s.

RESUMABILITY AND DELEGATION REQUIREMENTS

- This consult must be resumable. Before doing substantive work, create or load
  `/tmp/k3-fable-sustained-consult/checkpoint.json`. Update it after every phase
  with status, commands, artifacts, findings, and the next action. Append concise
  progress to `/tmp/k3-fable-sustained-consult/experiment_log.md`. If interrupted,
  a later run must resume from that checkpoint rather than restart.
- You may delegate bounded mechanical implementation or evidence-collection tasks
  only to GPT-5.6 Luna workers using exactly `codex exec -m gpt-5.6-luna`. Use
  isolated worktrees under `/tmp/k3-fable-sustained-consult`; personally review
  every worker result. Do not use Terra or Sol workers.
- Do not modify, commit, or push the main repository. Preserve its current dirty
  state and privacy guard. Do not start or stop a warm server or full-model
  benchmark. At the end, write the memo to
  `/tmp/k3-fable-sustained-consult/REPORT.md` even if blocked, and record exactly
  what ran and what remains.
```

Suggested invocation:

```bash
claude -p \
  --model fable \
  --effort max \
  --permission-mode plan \
  --tools 'Read,Glob,Grep,Bash,WebSearch,WebFetch' \
  --no-session-persistence \
  --output-format text \
  --max-budget-usd 20 \
  "$(sed -n '/^```text$/,/^```$/p' FABLE_SUSTAINED_TOKS_CONSULT_PROMPT.md | sed '1d;$d')"
```
