# Kimi K3 exhaustive bottleneck analysis

Date: 2026-08-02
Machine: Apple M5 Max, 40-core GPU, 128 GiB unified memory
Runtime: MLX 0.32.0, Python 3.12
Path inspected: warm full-depth decode with direct grouped expert ingestion

This is an attribution and call-frequency study, not a new production
optimization. Every conclusion is labelled **MEASURED**, **DERIVED**, or
**HYPOTHESIS**. The machine-readable dynamic snapshot is
`benchmark_results/exhaustive_bottleneck_dynamic_2026-08-02.json`.

An adversarial Fable review was checked against the underlying figures on
2026-08-02. Its corrections are incorporated below; no new throughput claim
is made by the audit.

## Executive answer

**MEASURED:** The representative 64-token recurrent run is still **0.2798
token/s average** and **0.2822 token/s at the median latency**, with 3.574 s
mean and 3.544 s median per token. Its total wall time is 228.750 s.

**MEASURED:** The largest exposed work in that run is not Python function call
overhead. It is the serial architecture around routed experts and deferred
GPU execution:

| Runtime bucket | 64-token total | Mean/token | What it really means |
|---|---:|---:|---|
| Router timer | 95.519 s | 1.492 s | A deferred-work drain point; includes upstream attention/residual work and is not attributable to router arithmetic alone |
| Expert loading | 85.266 s | 1.332 s | A boundary around 1,472 selected records, native ingestion, buffer reuse, and possible consumer waits; the exact composition is unresolved |
| MoE compute | 40.272 s | 0.629 s | Grouped routed calculation plus shared/static MoE work as reported by the runtime |
| Attention timer | 1.604 s | 25.1 ms | Production-like stage timer; internal barrier profile ranks projections higher, but is non-additive |
| Non-expert load | 11.4 ms | 0.179 ms | Cached layer metadata/weights; not a current bottleneck |

These stage totals are **MEASURED counters**, but they are not an additive
wall-time decomposition: MLX is lazy, the router barrier includes deferred
upstream work, and static MoE is intentionally overlapped with expert I/O.
The sum of the reported stage counters is 222.672 s, while wall time is
228.750 s; that difference is a reminder that the counters are boundaries,
not a disjoint accounting ledger.

**MEASURED:** The first token is an outlier (7.493 s). It has 4.769 s in the
router bucket but only 0.938 s expert loading. Across all 64 tokens, Pearson
correlation with wall time is 0.957 for the router bucket, 0.841 for MoE
compute, 0.055 for expert loading, and 0.422 for the attention bucket. This
is strong evidence that first-use/lazy upstream synchronization dominates the
outlier, not a single cold SSD read.

**MEASURED:** A separate 16-token instrumented session counted 1,472 events
for each class. Their totals were:

| Event | Count | Total | Mean/event | Meaning |
|---|---:|---:|---:|---|
| Route materialization/readback | 1,472 | 23.684 s | 16.090 ms | A route boundary that includes deferred upstream work |
| MoE output materialization | 1,472 | 9.839 s | 6.684 ms | Boundary after the routed-MoE expression |
| Expert-fill synchronization | 1,472 | 52.4 ms | 0.0356 ms | Small; not the expert-read problem |

**MEASURED for that diagnostic session only:** An earlier synchronized router
diagnostic split a roughly 754 ms/token router bucket into approximately
**693 ms upstream lazy synchronization** and **60 ms actual router work**
(about 54 ms gate matmul/sigmoid and 5.8 ms CPU selection/readback). The
production 64-token run reports a 1.492 s/token router boundary, so these
figures are not yet reconciled. Inserted barriers may have moved work between
the two sessions. The safe conclusion is only that CPU `argpartition`, route
sorting, and normalization are not independently large enough to explain the
full wall time; the origin of the remaining GPU work requires a causal trace.

### Adversarial audit of the attribution

The Fable review was checked against the raw numbers above. It exposes three
important corrections, all still subject to measurement:

1. **DERIVED, not measured:** the 0.957 correlation of the router boundary
   with wall time identifies where deferred work is flushed, not where that
   work originated. A covariance/timeline analysis is required before naming
   attention or routing as the source.
2. **HYPOTHESIS:** the KDA barrier-profile components sum to about 1.417 s per
   token, numerically close to the 1.492 s router bucket. This makes KDA
   projections a plausible co-equal target, but the profile inserted barriers
   and cannot establish additive production time.
3. **HYPOTHESIS:** the expert-load bucket is not proven to be storage. The
   production value is about 14.5 ms/layer (1.332 s/92), while the isolated
   page-cache-hot `pread` sample was 3.410 ms/layer. Those tests differ in
   route shape, concurrency, buffer lifetime, and synchronization, so the
   roughly 4x gap is a decisive discrepancy to explain, not a measured 4x
   ingestion penalty.

## The actual execution graph

**DERIVED from `warm_handlers.py`, `benchmark_multilayer.py`, `kda.py`,
`mla.py`, and `benchmark_moe_packed.py`:** One autoregressive token executes:

1. Embedding and dense layer 0.
2. Layers 1–92 in order. Each layer:
   - loads a memoized layer bundle;
   - folds the attention-residual prefix and applies input RMSNorm;
   - runs one recurrent KDA or MLA step;
   - forms the post-attention residual and post-attention RMSNorm;
   - computes the authoritative router gate, sigmoid scores, top-16 route, and
     normalized route weights;
   - starts static/shared-MoE work and fills the 16 selected expert records;
   - runs grouped routed experts, ordered weighting/reduction, routed norm/up,
     and shared-expert combination;
   - materializes the layer output before discarding the layer's external
     expert buffers.
3. Final residual fold, final RMSNorm, LM-head projection, and top-candidate
   selection.

The ordering constraints are real: the next layer depends on the current
layer output; KDA recurrent state and MLA KV state depend on prior tokens;
expert IDs depend on the current router result; and exact reduction order
must be preserved. Static MoE and expert ingestion can overlap, but neither
can be reused across an unknown future token without speculation or route
prediction.

## Dynamic high-frequency census

The following is **MEASURED** from one warm, full-depth BOS token with
count-only instrumentation. The instrumentation is not timing evidence; it
counts actual Python/native seam invocations.

### Per-token structural counts

| Operation/function | Calls/token | Notes |
|---|---:|---|
| `run_layer` | 92 | One per MoE layer |
| `load_layer_bundle` | 92 calls, memoized body | Function is entered per layer; cached bodies avoid repeated materialization after warm-up |
| `kda_step` | 69 | 68 profiled KDA layers plus layer-0 KDA |
| `mla_step` | 24 | MLA layers 3, 7, …, 91 plus layer 92 |
| `prepare_selected_moe` | 92 | Builds routed-down and shared projections |
| `routed_experts_grouped` | 92 | One grouped routed-MoE expression per layer |
| `finish_routed_sum` | 92 | Ordered routed normalization/up plus shared result |
| `choose_experts` | 92 | One authoritative CPU route selection per layer |
| `sort_and_truncate_route` | 92 | Sorts the 16-element route for reporting/optional truncation |
| `causal_conv_step` | 207 | Three KDA causal convolutions per KDA step, including layer 0 |
| `recurrent_kda_step` | 69 | One recurrent state update per KDA layer |
| `rms_norm` (shared KDA implementation) | 490 | Many tiny normalizations; high call count but low measured Python CPU time |
| `apply_attention_residual` | 186 | Layer and exit residual folds |
| `situ`/SiLU gate-up activation | 184–185 | One per routed/static branch, depending on instrumentation seam |
| `quantized_linear.linear` | 1,160 | Resident affine-8-bit projections; GPU work is deferred from Python call time |
| grouped projection helper | 276 | Three MXFP4 dispatch expressions × 92 layers |
| `mx.quantized_matmul` | 1,436 | Observed MLX calls; logical calls can be fused/overlapped by MLX |
| `mx.eval` | 189 | Counted calls, including layer/output boundaries |
| `mx.async_eval` | 92 | Static-MoE overlap submission |
| `mx.synchronize` | 92 | Direct-grouped buffer reuse boundary |
| `mx.concatenate` | 472 | KDA windows, MLA KV append, residual/state assembly |
| `mx.sum` | 809 | Recurrent reductions, convolution, attention, and routed combination |
| `mx.broadcast_to` | 116 | Expert-input expansion and attention assembly |
| native expert read jobs | 1,472 | 16 records × 92 layers |
| grouped native buffer fills | 92 | One 267.75 MiB projection-major fill per layer |
| `safetensor_reader.info` | 8,834 on first full-depth token | Six tensor metadata lookups per expert plus small fixed overhead |

The 1,472 records are parallelized, so this is not 1,472 serial disk waits.
It is still a large amount of submission, plan lookup, completion, view
creation, and lifetime bookkeeping on every token.

### Projection arithmetic census

**DERIVED and cross-checked against the dynamic `mx.quantized_matmul` count:**

- KDA: `68 × 8 = 544` resident quantized-linear projections.
- MLA: `24 × 6 = 144` resident quantized-linear projections.
- Static/shared MoE: `92 × 5 = 460` resident quantized-linear projections.
- Routed experts: `92 × 3 = 276` grouped MXFP4 projection expressions.
- Known structured subtotal: **1,424 logical projection invocations/token**.
- Observed `mx.quantized_matmul`: **1,436**; the remaining 12 belong to
  layer-0/final-path projections. MLX may fuse or schedule these differently,
  so these are not necessarily 1,436 independent Metal command buffers.

The old “4,416 projections/token” number counts each of the 16 experts'
three mathematical projections separately. The promoted direct-grouped path
expresses them as 276 grouped projection calls while preserving the 16-way
arithmetic. Both descriptions are useful; neither should be mistaken for a
hardware dispatch count without Metal counters.

## Expert movement and storage

**MEASURED:** Each selected record is 17,547,264 bytes. A token selects 16
experts in each of 92 MoE layers:

- 1,472 logical expert records/token;
- 25,829,572,608 logical bytes/token = 24.0557 GiB;
- 92 native grouped fills/token;
- one reusable 280,756,224-byte (267.75 MiB) grouped buffer;
- zero failed/short fills in the dynamic snapshot;
- 56.25 GiB active and 59.20 GiB peak memory in the full-depth path.

The 64-token session therefore requests approximately 1.653 TiB of logical
expert payload, even though many pages are served from the OS cache. This is
why a cache/layout/position-major strategy has a much larger ceiling than
micro-optimizing Python route selection.

**MEASURED from the atomic transfer report:** On a page-cache-hot single
layer, parallel `pread` was 3.410 ms, Python/NumPy views 0.0425 ms,
NumPy-to-MLX construction 13.985 ms, and the following eval 0.0994 ms.
Thus MLX ingestion, not Python view construction, dominated the isolated
hot-load path. First-touch samples were roughly 20.7–24.3 ms for `pread` and
14.7–15.8 ms for MLX construction. The direct external-buffer path removed
the payload copy and produced an exact 7.75% steady median improvement in its
clean full-depth A/B; direct grouped ingestion is the current stronger
default-off primitive.

**DERIVED bandwidth reference, not an impossibility proof:** The existing
accounting attributes about 79.6 GiB of resident+routed weight traffic to a
token. At the M5 Max's advertised 614 GB/s peak unified-memory bandwidth, a
read-only ideal is about 139 ms before activations, writes, commands,
synchronizations, arithmetic, or SSD misses. This does **not** prove that
sub-second single-stream latency is physically impossible; it leaves less
than one second for every other cost at a 1 tok/s target, and real batch-1
efficiency may be far below peak. Position sharing, exact verification, or
substantial overlap still has the highest ceiling, but a measured single-token
kernel/bandwidth improvement must not be rejected solely from the 139 ms
calculation.

## Stage statistics across 64 genuine recurrent tokens

The following are **MEASURED counters** from
`direct_grouped_sequence64_fresh_2026-07-30.json`. Stage values overlap and
the router bucket contains lazy upstream work.

| Field | Mean | Median | p10 | p90 | Max | Wall correlation |
|---|---:|---:|---:|---:|---:|---:|
| Wall/token | 3,574.2 ms | 3,544.1 ms | 3,188.8 ms | 3,814.1 ms | 7,493.3 ms | 1.000 |
| Expert load | 1,332.3 ms | 1,364.6 ms | 1,119.9 ms | 1,508.2 ms | 1,824.7 ms | 0.055 |
| Router boundary | 1,492.5 ms | 1,435.5 ms | 1,305.7 ms | 1,600.3 ms | 4,768.9 ms | 0.957 |
| MoE compute | 629.2 ms | 617.7 ms | 536.5 ms | 703.3 ms | 1,563.3 ms | 0.841 |
| Attention | 25.1 ms | 18.8 ms | 15.7 ms | 43.8 ms | 70.0 ms | 0.422 |

The first token is a graph/startup outlier. The next slowest tokens are
route- or MoE-heavy, while the slowest expert-read token (1.825 s expert
load) is not the slowest wall token. This is why a storage-only hypothesis
cannot explain the whole tail. It does **not**, however, prove that expert
loading is cheap: the bucket may contain buffer-reuse fences or waits for the
GPU consumer. The next trace must report per-layer fill start/end, native
read completion, grouped-kernel completion, and synchronization wait time on
one common timeline.

**HYPOTHESIS requiring reconciliation:** the 64-token router mean (1.492
s/token) and the earlier synchronized diagnostic (~0.754 s/token) are not
interchangeable measurements. The diagnostic's inserted synchronization may
have relocated work into other buckets. A covariance matrix across all stage
fields, followed by an additive low-overhead trace, is required before using
bucket correlations for architectural ranking.

## Attention: what is expensive and what is not

The attention report is **MEASURED diagnostic ranking**, not additive
production time. It inserts barriers between suboperations and therefore
destroys normal MLX fusion/overlap.

### KDA (68 layers)

The five large projections consume 82.8% of the barrier-profile total:

| KDA diagnostic component | Median total across KDA layers |
|---|---:|
| V projection | 321.56 ms |
| Q projection | 271.84 ms |
| K projection | 251.96 ms |
| Output-gate projection | 218.54 ms |
| Output projection | 200.25 ms |
| Recurrent update/query | 83.46 ms |
| All three causal convolutions | 68.91 ms |

The recurrent algorithm and convolutions are not the first target based on
this profile alone. Lossless Q/K/V projection grouping remains the best
attention experiment, followed by separate output-gate/output projection
work. However, the component total is about 1.417 s/token, close to the
1.492 s/token production router boundary. **HYPOTHESIS:** attention
projections may therefore be co-equal with expert movement. Because the
profile inserted barriers, this is a ranking hypothesis, not additive timing;
the causal GPU trace must settle it before production work is prioritized.

### MLA (24 layers)

Output projection and output-gate projection together consume 56.1% of the
barrier-profile total. At context lengths one through four, score,
softmax, and weighted-value reduction together are only 4.5%. MLA attention
core optimization is therefore lower priority than its projections for the
current single-stream workload.

## High-frequency functions: what matters and what does not

### Confirmed low-cost/high-count work

**MEASURED:** The Python profiler's inclusive CPU durations were tiny for
`sort_and_truncate_route` (0.713 ms total for 92 calls), `situ` (1.781 ms for
185 calls), `causal_conv_step` (1.091 ms for 207 calls),
`recurrent_kda_step` (1.507 ms for 69 calls), and `quantized_linear.linear`
(1.739 ms for 1,160 Python entries). These numbers are profiler-perturbed,
but they establish that Python dispatch itself is not consuming seconds.
The GPU work behind `quantized_linear.linear` is real; the Python wrapper
duration is not its execution time.

**MEASURED:** `numpy.linalg.norm` appears 94 times in the diagnostic path,
because every layer record computes output L2/finite diagnostics. An
interleaved exact A/B that set `collect_diagnostics=False` showed:

- A1 6,410.9 ms, B1 996.1 ms, A2 646.9 ms, B2 646.6 ms;
- route, logits, hidden, and token outputs were exact;
- A2/B2 were effectively identical after the first-use graph was warm.

This is a **rejected diagnostic-only optimization claim**: the apparent
4.30× mean came from A1 first-use startup, not disabled diagnostics. It does
not explain sustained throughput.

### High-count work worth measuring next

**HYPOTHESIS:** 8,834 `SafeTensorShard.info` lookups and 1,472 `_plan_for`
entries on the first full-depth token indicate a metadata-plan layer that could be
precomputed once per `(shard, layer)` and represented as a flat native offset
table. This is unlikely to save seconds by itself—the old hot-path profile
already showed Python/NumPy metadata below 0.3% of isolated ingestion—but it
could reduce first-token CPU churn and make the native I/O queue cheaper.
The correct test is a model-free offset-table A/B followed by a full-depth
first-token and 64-token run; do not infer a throughput win from call count.

**HYPOTHESIS:** 92 `mx.synchronize` calls are necessary for safe reuse of one
grouped buffer. Double-buffering or a native completion fence could remove
some waits, but prior double-buffer/persistent-worker experiments must be
rechecked with current exact state roots before promotion. A count reduction
alone is not a win if MLX still blocks on the same dependency.

**HYPOTHESIS:** 809 reductions and 472 concatenations are numerous but mostly
small state/activation operations. KDA/MLA report timings and the 64-token
correlations do not identify them as the dominant wall path. They become a
candidate only if a low-overhead Metal counter shows dispatch/launch latency,
not merely a high Python call count.

## Existing hypotheses and their current status

| Candidate | Evidence | Status |
|---|---|---|
| Direct external-buffer ingestion | Exact full-depth A/B; 7.75% steady median improvement | Accepted default-off primitive |
| Direct grouped projection-major ingestion | Exact 64-token chain; 0.2798 tok/s average / 0.2822 median-rate | Best current default-off path; still storage/architecture bound |
| Generic `mx.stack` grouped experts | Exact but slower | Rejected |
| Persistent native read workers | About 0.76% median improvement, worse p90 | Rejected |
| Cross-layer route-reuse prefetch | 44.3% median route recall; measured 0.581× speed | Rejected |
| Whole-shard mmap / per-record mmap | Resource registration/page-table costs dominate | Rejected |
| Compression | About 10.2% storage reduction, roughly 63 ms/expert decompression | Rejected |
| Router arithmetic micro-optimization | The synchronized diagnostic measured about 60 ms/token of router-local work, but the production 1.492 s boundary is unreconciled | Deprioritized as a CPU target; causal attribution still open |
| KDA/MLA softmax/attention-core tuning | Small diagnostic shares at current context | Deprioritized |
| KDA/MLA projection grouping | Barrier profile ranks KDA Q/K/V and MLA output paths highly, but no additive stateful full-depth A/B exists | Under-measured; high-value exact experiment |
| In-situ expert-fill/fence composition | 14.5 ms/layer production bucket versus 3.410 ms isolated hot `pread`; tests are not apples-to-apples | Under-measured; decisive overlap/fence experiment |
| Metal timeline, GPU occupancy, and achieved bandwidth | No kernel timestamps or hardware counters | Unmeasured; highest observability priority |
| SSD miss fraction and page-cache residency | Total logical bytes are known, but actual misses/page faults/queue depth are not | Unmeasured; needed to rank storage/cache work |
| Exact draft acceptance | Position-major verifier is exact, but no real draft policy has an acceptance/break-even measurement | Unmeasured; highest architectural ceiling |
| Perfect-draft layer-major/unique-union execution | Exact and faster for known positions, but not autoregressive | Verification/prefill primitive only |
| Disable per-layer diagnostics | Exact A/B, no steady-state improvement after warm-up | Rejected as throughput fix |

## Ranked bottlenecks by end-to-end leverage

These are **DERIVED priorities**, constrained by the measured data:

1. **Establish the actual GPU critical path.** A low-overhead Metal timeline,
   kernel timestamps, achieved bandwidth, and occupancy determine whether the
   run is launch-bound, bandwidth-bound, or waiting on dependencies. Without
   this, the router and attention rankings remain boundary hypotheses.
2. **Explain the in-situ expert-fill gap.** The production bucket is about
   14.5 ms/layer versus 3.410 ms for an isolated hot `pread` sample. Measure
   native read completion, grouped-buffer reuse fences, GPU-consumer waits,
   and page-cache misses on one common timeline before optimizing storage.
3. **KDA/MLA projection execution.** The barrier profile places roughly 1.417
   s/token in KDA components, close to the 1.492 s router boundary. Exact
   stateful Q/K/V and output-path grouping is therefore a co-equal candidate,
   but only a full recurrent A/B can promote it.
4. **Expose less expert movement per generated token.** True position-major
   reuse, exact speculative verification with sufficient acceptance, or an
   expert bank already in MLX/Metal layout has the largest architectural
   ceiling. The 139 ms bandwidth reference is not an impossibility proof, but
   metadata cleanup cannot account for a 3.5× throughput target.
5. **Reduce grouped expert compute/dispatch overhead.** The current grouped
   expression still issues three logical MXFP4 projections per layer, with
   276 such expressions/token. A fixed-offset native kernel could help, but
   its arithmetic and 16-expert reduction order must remain exact.
6. **SSD/page-cache composition.** Actual miss fraction, page faults, queue
   depth, and expert working-set reuse are not measured. This decides whether
   residency or I/O overlap is worth pursuing.
7. **Metadata, scheduler, and Python churn.** Offset tables, persistent
   queues, route sorting, norms, and bookkeeping remain valid low-risk work,
   but their measured/derived ceiling is small and prior queue variants were
   neutral or slower. They should not lead the investigation.

## Three decisive next experiments

These experiments are **HYPOTHESES with explicit gates**, not claimed wins.

### 1. GPU timeline and additive attribution experiment

Capture eight middle-of-session tokens with low-overhead Metal signposts (or
equivalent native timestamps) for attention, route, native reads, grouped
fills, expert kernels, and materialization. In a separate validation run,
fully flush each stage to obtain an additive reference decomposition. Report
GPU busy fraction, inter-kernel gaps, achieved memory bandwidth, top kernels,
native read completion, and per-stage wait time.

Validity gates: instrumented wall time must remain within 10% of the
uninstrumented control; one resident process; no swap growth; exact token,
logit, hidden, route, KDA, and MLA roots. Use the trace to decide whether the
next candidate is launch/fusion, bandwidth, or dependency-overlap work. Do not
promote a candidate from a bucket shrinking alone.

### 2. In-situ expert-fill and double-buffer experiment

Compare the current single grouped buffer with two alternating buffers. Record
per-layer route-ready time, native read start/end, fill completion, grouped
kernel start/end, and every reuse-fence wait. This specifically tests whether
the 14.5 ms/layer production expert-load bucket is ingestion or a consumer
wait. The candidate changes no arithmetic and must preserve expert order.

Require exact outputs and recurrent state roots, no fallback, bounded memory,
and three interleaved full-depth recurrent A/B pairs. Reject unless the
64-token wall median improves by at least 3% with no more than 2% p90
regression; retain a smaller exact result as diagnostic evidence only.

### 3. Exact weight-sharing and draft-acceptance experiment

Use the validated position-major/unique-union engine with eight consecutive
positions, but require a genuinely causal verifier or exact target-state
checkpoint/restore path. First measure a defined draft policy offline over at
least 256 target tokens: accepted positions, unique records loaded once,
expert bytes per accepted token, and the measured verify/draft break-even.

Only run full autoregressive hardware A/B if measured acceptance exceeds that
break-even. Require exact token IDs, logits, hidden states, ordered
routes/weights, KDA roots, and MLA roots through 64 tokens and three clean
sessions. A perfect-draft or known-position result is not a generation win.

The offset-table/native-plan experiment remains a safe follow-on for first-
token CPU churn, but its prior evidence bounds it below the first three
priorities.

## Harness audit prompted by the review

The promotion harness is intentionally strict for production: exact token
IDs, logits, hidden states, ordered routes/weights, KDA roots, and MLA roots
are required. That requirement must not be relaxed for a candidate described
as lossless. It can nevertheless reject useful *diagnostic* evidence if every
candidate is forced through the same lane.

The audit therefore separates two lanes:

- **Exact promotion lane:** bitwise/cryptographic observables, no fallback,
  unchanged arithmetic order, bounded memory, clean sustained autoregressive
  A/B. Only this lane can change production defaults.
- **Numerical diagnostic lane:** tight tolerances plus token/output/state
  divergence tracking for exploring fusions whose reduction order is not yet
  proven identical. A result in this lane is never called lossless or
  promoted; it only prevents premature architectural abandonment.

Three existing rejection hazards are now recorded explicitly:

1. First-use graph/JIT, mmap registration, or allocator setup can dominate a
   short run. Setup must be separated from steady-state timing and reported
   rather than silently averaged into the candidate.
2. A 2–3% difference is below the demonstrated session noise without paired
   confidence intervals. Interleaved ordering, warmup exclusion, and a
   bootstrap confidence interval are required for small composition results.
3. A stage bucket may shrink while the same work moves to another lazy
   boundary. Promotion decisions use total wall time and protected observables;
   bucket changes are explanatory evidence only.

## Bottom line

The current local K3 is not losing its seconds to one overlooked Python loop.
It is paying for an exact, recurrent, 92-layer architecture that exposes
roughly 24 GiB of routed expert payload per token and runs thousands of
logical projection/reduction operations behind lazy MLX barriers. The most
important unresolved questions are now causal: whether the 1.492 s router
boundary is mostly attention work, what makes in-situ expert loading about
14.5 ms/layer versus the isolated 3.410 ms hot-`pread` sample, and whether
GPU execution is launch-, bandwidth-, or dependency-bound.

The best path toward a material gain remains architectural: first expose the
actual GPU/I/O critical path, then hide or remove expert movement across
positions while preserving causal state, and reduce fixed-shape projection
dispatches where exact arithmetic permits. The 1,472 native read/plan jobs and
8,832 first-route metadata lookups remain valid scheduler/first-token work,
but their measured ceiling is too small to explain 3.5 s/token. The current
evidence does not support claiming a new sustained tok/s improvement from this
analysis alone.
