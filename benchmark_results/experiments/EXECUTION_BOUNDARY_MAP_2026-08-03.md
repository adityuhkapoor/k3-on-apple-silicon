# K3 production execution-boundary map

Date: 2026-08-03
Scope: one genuinely autoregressive token through Layer 0 and MoE layers 1–92
Purpose: separate real critical-path dependencies from timer attribution buckets

## Executive conclusion

The current evidence does not identify a single slow Python function or a
single slow router kernel. It identifies a **serial lazy-graph boundary**:

```text
attention input
  -> KDA/MLA projections + state update
  -> attention residual + post-attention norm
  -> router score evaluation (first mandatory GPU->host boundary)
  -> CPU route selection
  -> expert read/MLX ingestion
  -> routed + shared MoE calculation
  -> output materialization (layer lifetime boundary)
  -> next layer
```

At the route boundary, MLX executes work that was queued earlier. The old
router timer therefore measures a mixture of upstream attention/residual work,
router arithmetic, synchronization, and host readback. The strongest current
optimization target is reducing the amount of work exposed at these serial
boundaries while preserving the exact route and recurrent-state order.

This is a **measured execution-structure finding**, not proof that one custom
KDA kernel is the answer.

## Evidence labels

- **MEASURED**: directly present in a recorded artifact or source-level test.
- **DERIVED**: arithmetic or dependency conclusion from measured facts.
- **HYPOTHESIS**: candidate explanation requiring a clean production A/B.

## 1. Layer-level dependency map

| Stage | Source | Output needed by | Natural evaluation behavior | Classification |
|---|---|---|---|---|
| Embedding | `benchmark_token_window.py:run_layer0` | Layer 0 attention | Embedding is resident and consumed lazily | MEASURED |
| Layer-0 attention | `run_layer0` → `kda_step` | Layer-0 residual/MLP | Layer 0 explicitly evaluates attention output and recurrent state | MEASURED |
| Attention Residual A | `apply_attention_residual` | input RMSNorm | Builds concatenate/norm/softmax/reduction graph | MEASURED |
| Input RMSNorm | `benchmark_multilayer.py:_run_layer_staged` | KDA/MLA | Lazy unless a diagnostic profile is enabled | MEASURED |
| KDA/MLA projections | `kda.py:kda_step`, `mla.py:mla_step` | attention output and next state | Normal path constructs a lazy graph; profiled path inserts barriers | MEASURED |
| Recurrent/cache update | `recurrent_kda_step` or MLA cache append | next layer and next token | Must remain ordered per layer and token | DERIVED |
| Attention Residual B | `apply_attention_residual` | post-attention norm | Lazy graph depends on attention output and residual history | MEASURED |
| Post-attention RMSNorm | `_run_layer_staged` | router input | Usually remains lazy until route score evaluation | MEASURED |
| Router score | `choose_experts` | CPU route selection | `mx.eval(scores)` is the first mandatory boundary for routes | MEASURED |
| Host route selection | `np.asarray`, correction, `argpartition` | expert IDs/weights | CPU only; preserves current argpartition order | MEASURED |
| Expert retrieval | `_run_layer_staged` read/cache branches | routed expert kernels | SSD/OS read, NumPy views, MLX array construction; can overlap only where dependencies permit | MEASURED |
| Static MoE preparation | `prepare_selected_moe` | final MoE output | Queued with `mx.async_eval` when overlap is enabled | MEASURED |
| Routed expert compute | `routed_experts*` | routed sum | Three MXFP4 projections per selected expert | MEASURED |
| Route weighting/reduction | `finish_selected_moe` / `finish_routed_sum` | MoE output | Reduction order is protected for exactness | MEASURED |
| Layer output | `_run_layer_staged` final `mx.eval(output, block_residual)` | next layer | Bounds graph lifetime and external-buffer lifetime | MEASURED |

## 2. Where the historical router time goes

The full-depth router attribution artifact measured a 754.1 ms historical
router boundary:

| Component charged to the boundary | Time | Interpretation |
|---|---:|---|
| Upstream lazy synchronization | 693.2 ms | KDA/MLA + residual/norm work queued before the router |
| Gate matmul + sigmoid | 54.2 ms | Actual GPU router arithmetic |
| Correction/readback/selection/normalization | 5.7 ms | CPU bridge and bookkeeping |
| Other construction/reporting | ~1.2 ms | Graph construction and route reporting |

**MEASURED:** actual router arithmetic is only about 8% of the historical
bucket. **DERIVED:** eliminating CPU top-k or optimizing sigmoid cannot explain
a large end-to-end gain. **HYPOTHESIS:** the 693 ms is a mixture of attention
work and scheduling/dispatch effects, not a single 693 ms operation.

## 3. Why the attention profile is useful but not additive

`kda_step_profiled` and `mla_step_profiled` call `mx.eval` after each logical
sub-operation. This makes the rows useful for ranking independent projections,
but forces synchronization that the production graph normally avoids.

**MEASURED:** KDA diagnostic rows rank the five large projections at 82.8% of
the barrier-profile total; MLA is similarly projection-heavy.
**MEASURED:** those barriers inflate the production-like attention total and
are not valid additive latency savings.
**DERIVED:** a fused projection candidate can be promising, but its only valid
verdict is an unsynchronized full-token A/B with exact recurrent-state roots.

The earlier row-concatenated KDA candidate was exact but neutral/slower in
full-depth timing. That rejects the particular implementation, not the broader
possibility of a native fused projection/dispatch schedule.

## 4. The two mandatory host bridges

### Bridge A: router GPU → CPU

1. MLX evaluates the full score vector.
2. `np.asarray(scores)` makes the route scores visible to Python.
3. NumPy adds the correction vector.
4. `argpartition` selects the 16 experts.
5. NumPy normalizes the selected weights.

**MEASURED:** this bridge is only a few milliseconds of the corrected full
depth attribution; the expensive part is the upstream graph that it triggers.
The bridge is semantically mandatory today because the exact production route
order is selected in NumPy. A GPU route selector is not automatically lossless:
order differences can change floating-point accumulation.

### Bridge B: expert bytes → MLX/Metal tensors

1. Expert record offsets are resolved from the safetensors shard.
2. Parallel `pread`/mmap reads fill CPU-visible buffers.
3. NumPy views describe six packed/scale arrays per expert.
4. `mx.array` creates MLX-owned storage or a backend-managed copy.
5. MXFP4 kernels consume those arrays.

**MEASURED:** on a hot 16-expert layer, NumPy metadata is negligible; the
dominant isolated cost is NumPy-to-MLX ingestion. **MEASURED:** the warm
residency experiment changed sustained throughput only 1.3% and did not lower
the expert-load bucket. **DERIVED:** cache warmth alone is not the current
critical path; direct native ingestion could matter later if the graph/compute
path is reduced.

## 5. What is mathematically serial

These dependencies cannot be removed without changing the model semantics:

1. Token `t+1` depends on the sampled token from token `t`.
2. Each KDA state update depends on the prior state for that layer.
3. Each MLA cache append depends on the prior cache and position.
4. A layer's router depends on its post-attention hidden state.
5. Expert IDs and route weights must be known before selecting expert records.
6. The routed reduction must preserve expert order for strict exactness.
7. The next layer consumes the current layer output and residual state.

These operations can overlap safely only when they consume already-known data:

- expert reads for layer `L+1` can overlap layer `L` work if route prediction
  is treated as a prefetch hint and never as an authority;
- shared/static MoE work can overlap expert reads after the current route is
  known;
- independent KDA Q/K/V projections can be submitted together, but their
  output split and later recurrent update must preserve the established
  arithmetic/order;
- multiple known positions can share projection dispatches in a verifier, but
  that is throughput for known positions, not ordinary autoregressive decode.

## 6. Current measured wall-time picture

The sustained-hot 64-token experiment measured approximately:

| Per-token bucket | Session 1 | Session 2 | Confidence |
|---|---:|---:|---|
| Wall | 3,618.8 ms | 3,571.1 ms | MEASURED, but sessions failed clean-memory gates |
| Router/deferred boundary | 1,557.5 ms | 1,498.2 ms | MEASURED bucket, not pure router |
| Expert loading | 1,254.3 ms | 1,324.9 ms | MEASURED bucket |
| MoE materialization/compute | 685.7 ms | 619.2 ms | MEASURED bucket |
| Attention timer | 24.1 ms | 24.2 ms | MEASURED timer, not complete attention cost |

The buckets overlap and are not additive. The apparent contradiction—small
attention timer but large route boundary—is exactly the lazy-evaluation issue:
attention work is charged where a later consumer first demands its value.

## 7. What the existing analysis has ruled out

- **MEASURED:** CPU route selection is too small to be the main bottleneck.
- **MEASURED:** simple page-cache warming is not the missing >1 tok/s mechanism.
- **MEASURED:** generic `mx.stack` batching loses its advantage once ingestion
  and lifetime costs are included.
- **MEASURED:** fixed arena views did not improve the hot path and were 3.8%
  slower in the isolated complete path.
- **MEASURED:** barrier-heavy per-projection profiling cannot be used as a
  production latency claim.
- **MEASURED:** naive and fused-only QKV row concatenation did not improve
  sustained full-depth throughput.

## 8. The remaining competing hypotheses

Ranked by current evidence rather than by intuition:

1. **H1 — serial graph boundary / dispatch schedule:** the first route demand
   repeatedly exposes queued attention/residual work and prevents useful
   overlap across the 92-layer chain. This best explains the corrected router
   attribution and failed cache-only experiment.
2. **H2 — KDA/MLA projection launch and memory behavior:** large projections
   dominate barrier profiles, but the existing fusion implementation was not a
   suitable native schedule. Needs an unsynchronized candidate.
3. **H3 — per-layer output/lifetime barriers:** the final `mx.eval(output,
   block_residual)` bounds memory and external buffers but may serialize more
   than required. Removing or moving it risks graph growth and must be tested
   with bounded memory.
4. **H4 — expert-to-MLX ingestion:** still a large measured bucket, but cache
   warmth did not improve it. Only direct native/Metal placement—not another
   cache policy—would decisively test this.
5. **H5 — route CPU bridge:** real but too small for a material current gain;
   keep as a secondary optimization after H1/H2.

## 9. Smallest decisive next experiment

Do not use the barrier-heavy profiler again. Add a default-off, one-variable
**boundary schedule A/B** to the warm driver:

| Arm | Schedule | Purpose |
|---|---|---|
| A | Existing schedule: route demand is first attention-side barrier; retain
  current layer-output lifetime barrier | Baseline |
| B | Materialize only the attention output + recurrent state immediately after
  KDA/MLA, then let residual/norm/router proceed; retain all other behavior |
  Test whether moving the same synchronization earlier changes wall time |

Both arms must:

- use one resident process and the coordinator-owned clock;
- run the same 16 consecutive autoregressive tokens first, then 64;
- expose token IDs, logits, hidden, routes/weights, KDA roots, and MLA roots;
- report active/peak memory and swap/page-outs;
- use interleaved A/B ordering with at least three pairs;
- avoid per-suboperation `mx.eval` calls;
- reject any fallback, route-order change, or state mismatch.

Interpretation:

- If B is faster by ≥10% with equal protected observables, the critical issue
  is scheduling/placement of the lazy barrier; optimize that seam.
- If B is neutral, H1 is likely dominated by actual projection/memory work;
  move to a native KDA projection dispatch experiment.
- If B is slower or memory grows, retain the current boundary and prioritize a
  fused/native projection path.

This is a diagnostic schedule experiment, not a production change. Hardware
execution should wait until swap is back to a clean baseline; the current host
still reports several GiB of swap in use after prior resident-model tests.

## Bottom line

The exhaustive analysis did identify the right *class* of bottleneck: deferred
attention/graph work exposed at serial route and layer-lifetime boundaries. It
did not yet identify the final mechanism inside that class. The next experiment
should move one natural synchronization boundary without adding diagnostic
barriers. That is the cleanest way to distinguish scheduling overhead from
genuinely expensive KDA/MLA projection work.
