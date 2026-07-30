# Kimi K3 Mac exhaustive bottleneck analysis

> Router-timer correction, added 2026-07-28: the historical `router_ms`
> bucket is mostly lazy upstream execution. A full-depth diagnostic split a
> steady 754.1 ms router timer into 693.2 ms upstream synchronization and
> only 60.0 ms of actual routing. See
> `ROUTER_BOTTLENECK_ANALYSIS_2026-07-28.md`. Treat earlier references to
> router time as an instrumentation bucket, not router arithmetic.

Date: 2026-07-28  
Machine: 40-GPU-core Apple M5 Max, 128 GiB unified memory  
Production resident set: 55.5373 GiB  
Production routed-expert stream: 24.0557 GiB/token

## Executive result

The runtime has two separate dominant regimes:

1. On a page-cache-hot route, the dominant expert-loading cost is not the
   SSD and not NumPy. It is copying 267.75 MiB/layer into MLX-owned storage.
2. On a first-touch or evicted route, storage/page-cache retrieval becomes
   comparable to or larger than the MLX copy and creates the severe
   token-to-token tail latency.
3. Even if expert loading became free, the measured current runtime still
   spends approximately 2.18 s/token elsewhere. A 0.1-s single-stream token
   is therefore not reachable by optimizing storage alone.
4. At the chip's official 614 GB/s peak memory bandwidth, the 79.593 GiB of
   resident plus routed stored weights have an ideal read-only floor of
   139 ms/token. This ignores activations, output writes, copies, command
   overhead, synchronization, cache misses, and computation. Therefore
   100 ms/token is below the physical single-token floor of the current
   exact representation on this machine.

The best lossless route is a native fixed-record buffer path plus fused
batched Metal kernels. Sub-100-ms *throughput* may eventually be approached
through exact batching or speculative verification, but sub-100-ms
single-stream latency is not a credible target for this representation and
hardware.

## What was measured

The new profiler uses the real Layer 1 shard, the real 16-expert BOS route,
the exact production record layout, 16 persistent read workers, MLX 0.32.0,
and the native MXFP4 kernel. It synchronizes before every measured MLX stage.

Each routed expert is exactly 17,547,264 bytes. The selected 16-expert layer
payload is 280,756,224 bytes (267.75 MiB). Across 92 MoE layers this is
25,829,572,608 bytes (24.0557 GiB) per token.

### Page-cache-hot atomic path

Ten measured iterations after two warmups:

| Stage | Median/layer | Projected over 92 layers | Share of isolated loading |
|---|---:|---:|---:|
| 16 parallel exact `pread` calls | 3.410 ms | 0.314 s | 19.44% |
| Memoryview + 96 NumPy views | 0.0425 ms | 0.0039 s | 0.24% |
| 96 NumPy-to-MLX constructions | 13.985 ms | 1.287 s | 79.75% |
| Following `mx.eval` | 0.0994 ms | 0.0091 s | 0.57% |
| First 16-expert MXFP4 consumption | 3.107 ms | 0.286 s | compute, excluded |

Effective rates:

- hot `pread`: 76.68 GiB/s;
- NumPy-to-MLX ingestion: 18.70 GiB/s.

`mx.array`, rather than the subsequent `mx.eval`, pays almost the entire MLX
ingestion cost. The Python memoryview and NumPy shape/view work are
irrelevant at less than 0.3% of the isolated loading path.

### First-touch/cache-bypassed samples

Five disjoint 16-expert selections were read before any warm reread in their
profiler processes, with `F_NOCACHE` enabled:

| Selection | `pread` wall | MLX construction |
|---|---:|---:|
| 1 | 23.327 ms | 15.815 ms |
| 2 | 20.694 ms | 15.307 ms |
| 3 | 24.251 ms | 14.684 ms |
| 4 | 21.966 ms | 15.299 ms |
| 5 | 22.998 ms | 14.755 ms |
| **Median** | **22.998 ms** | **15.299 ms** |

This projects to 2.116 s/token of retrieval and 1.408 s/token of MLX
ingestion if serialized across all 92 layers. Production overlaps portions
of these operations, so these isolated numbers must not simply be added to
predict wall time.

`F_NOCACHE` is not proof that another process or the system did not already
have a page resident. These numbers are robust descriptions of the observed
first-touch/cache-bypassed software path, not a claim to isolate NAND timing.

### Fixed-record arena experiment

The exact fixed-size layout was exploited by:

- allocating one reusable 267.75-MiB byte arena;
- using parallel `preadv` into 16 disjoint slots;
- constructing one MLX U8 array instead of 96;
- deriving all packed/scale tensors as fixed-offset MLX views.

All 16 expert outputs were exactly identical to the production
representation.

| Path | Read | MLX construct | View evaluation | First compute | Serial total |
|---|---:|---:|---:|---:|---:|
| Production six-array | 3.410 ms | 13.985 ms | included/negligible | 3.107 ms | 20.543 ms |
| One fixed arena | 3.267 ms | 13.605 ms | 0.212 ms | 4.543 ms | 21.329 ms |

The one-allocation arena is 3.8% slower end to end. Reducing Python/MLX
object count does not solve the bulk-copy problem, and sliced arena views
make first kernel consumption slower. This design is useful only if a
native path can fill an MLX/Metal allocation directly and kernels can consume
fixed offsets without generic slicing.

### Lossless compression check

Zstandard level 1 was tested on five real expert records:

- median compressed size: 89.80% of original;
- median decompression: 63.28 ms/expert.

The approximately 10.2% storage saving is overwhelmed by decompression cost.
The already-packed MXFP4 payload is close to incompressible for this purpose.

## Full-depth reconciliation

A fresh production warm server loaded 55.5373 GiB in 120.6 seconds. It then
ran eight genuine autoregressive full-depth tokens.

| Run | Mean wall/token | Mean production `expert_load` | Everything else |
|---|---:|---:|---:|
| Fresh server/filesystem state | 5.216 s | 2.106 s | 3.109 s |
| Same sequence after attention reset, warmer page cache | 3.715 s | 1.531 s | 2.183 s |

Both reset runs produced the identical token chain:

`163584 → 220 → 41325 → 378 → 375 → 4068 → 59 → 136129 → 39793`

The fresh run contained one severe route-dependent token:

- wall time: 10.792 s;
- expert-load timer: 7.600 s.

In the page-cache-warmer reset run, expert loading ranged from 1.250 to
2.020 s/token. Thus the OS page cache materially reduces the tail, but even
the warm route still pays approximately the 1.29-s/token MLX ingestion cost
seen in the microprofile.

The production timer interleaves completed reads with MLX construction and
overlaps static shared/routed MoE work. It is therefore expected to be less
than the sum of isolated stage projections on warm routes.

## Remaining compute bottlenecks

The latest synchronized full-token category profile (which perturbs wall
time by approximately 14%, so use it for composition rather than headline
latency) reports:

| Category | Time/token |
|---|---:|
| Routed-expert retrieval/materialization | 2.869 s |
| Routed expert compute, including projections | 1.135 s |
| KDA attention | 0.675 s |
| Shared expert compute | 0.370 s |
| MLA attention | 0.135 s |
| Router scoring/top-k | 0.105 s |
| Residual/norm/other | 0.161 s |
| LM head | 0.025 s |
| Dense Layer 0 MLP | 0.011 s |
| Weight lookup + embedding | 0.004 s |
| Unattributed | 0.173 s |

The expert kernel alone was approximately 0.802 s/token, or 8.714 ms/MoE
layer. Current expert execution launches three MXFP4 projections for each of
16 experts: 48 expert matvecs/layer and 4,416/token. A generic stacked
"batched expert" implementation was already tested and lost because it adds
stacking/materialization costs; that does not rule out a native fixed-offset
batched Metal kernel.

The page-cache-warm full-depth control demonstrates the practical current
non-loading floor directly: 2.183 s/token. Eliminating every expert-read and
MLX-ingestion nanosecond would still require a further 21.8x speedup to
reach 0.1 s/token.

## Physical lower bounds for 0.1 s/token

Apple specifies 614 GB/s peak unified-memory bandwidth for this 40-core
M5 Max.

| Stored weights consumed/token | Bytes | Ideal time at 614 GB/s |
|---|---:|---:|
| Routed MXFP4 experts | 25.830 GB | 42.1 ms |
| Resident non-expert set | 59.633 GB | 97.1 ms |
| Combined | 85.462 GB | 139.2 ms |

This is a favorable read-only bound. It assumes:

- every byte is supplied at 100% of advertised peak bandwidth;
- no expert staging copies;
- no SSD traffic;
- no activations, state, scales/bias overhead beyond stored totals, or
  output writes;
- no command dispatch, synchronization, arithmetic, or cache conflicts.

At 0.1 s/token, stored weights alone require 854.6 GB/s, 39% above the
chip's advertised peak. The 92 sequential transformer layers would have
only 1.087 ms/layer for attention, routing, 16 experts, shared experts,
residuals, and synchronization combined.

If experts come from SSD rather than RAM, 0.1 seconds would require
258.3 GB/s of expert storage bandwidth alone. No caching algorithm can
make a true miss satisfy that target.

Therefore:

- 0.1-s single-stream latency is physically inconsistent with the current
  exact stored representation on this M5 Max.
- 0.1-s amortized throughput may be possible only by sharing each weight
  read across several tokens/sequences through batching or exact speculative
  verification.

## Optimization priorities

### Priority 1: direct external-buffer MLX/Metal ingestion

MLX's C++ API has a raw-pointer array constructor that attempts to use input
memory without copying. The Python NumPy path measured here still spends
13.985 ms/layer ingesting the payload. A native extension should:

1. allocate page-aligned, Metal-compatible/shared unified-memory buffers;
2. fill them directly with `preadv`/asynchronous file I/O;
3. wrap them as MLX arrays with lifetime-safe deleters;
4. expose the six fixed tensor regions without copy;
5. validate exact expert and full-layer outputs.

Upper bound on the isolated hot-path opportunity: approximately
1.287 s/token. Real production saving will be smaller because reads,
construction, and static MoE work currently overlap.

### Priority 2: native fixed-offset batched MXFP4 kernels

Use the uniform expert record layout directly rather than stacking generic
MLX arrays:

- one dispatch for all 16 W1 projections;
- one dispatch for all 16 W3 projections;
- fused SiTU/gating;
- one dispatch for all 16 W2 projections and weighted reduction.

This targets 4,416 small expert projection launches/token and the
approximately 0.802-s expert-kernel category. The previous generic batching
failure is not dispositive because it copied/stacked tensors instead of
consuming fixed offsets.

### Priority 3: eliminate cold-route tails, not merely improve mean hits

The 64-token trace gives bounded LRU estimates:

| Raw cache capacity | Memory | Simulated hit rate |
|---|---:|---:|
| 16 experts/layer | 24.06 GiB | 27.2% |
| 32 experts/layer | 48.11 GiB | 50.2% |
| 64 experts/layer | 96.22 GiB | 61.4% |

Live MLX expert caches at 8 and 16 GiB already regressed. macOS's page cache
is currently the better raw-byte cache. A future cache experiment should
only be retried as a raw, directly consumable external-buffer cache after
the copy-free path exists; otherwise it duplicates the OS page cache and
still pays NumPy-to-MLX ingestion.

### Priority 4: fuse resident quantized matvec and attention work

Once expert transfer is reduced, the approximately 2.18-s non-loading floor
dominates. Highest categories are routed/shared expert compute and KDA/MLA.
Candidates must avoid generic stacking and extra materializations:

- fixed-shape projection fusion inside KDA and MLA;
- native fused quantized matvec groups;
- reduced Metal command count;
- fused norm/gate/residual epilogues;
- exact state-update kernels.

Compiled attention previously changed exact output and was removed. Any new
kernel must pass exact route/logit/state gates.

### Priority 5: target throughput with lossless batching

The only credible route toward 0.1 s/token on this machine is amortization:

- batch independent sequences so resident weights serve multiple tokens per
  pass;
- use exact speculative decoding, where a draft proposes several tokens and
  K3 verifies them without changing accepted output;
- investigate early-layer/self-drafting so a separate large draft model is
  unnecessary.

These approaches can improve tokens/second while preserving exact outputs,
but they do not make the first single-stream token arrive in 100 ms.

## Rejected or negligible paths confirmed by this analysis

- Optimize NumPy view construction: only 0.24% of isolated hot loading.
- Reduce `mx.eval` barrier alone: only 0.57% after `mx.array`.
- One generic MLX arena/allocation: exact but 3.8% slower.
- Zstandard-compress expert records: only 10.2% smaller and far too slow to
  decompress.
- More than 16 read workers: prior 32-worker test regressed.
- `mmap`: prior production test was 15.2% slower.
- Generic expert batching: prior test regressed.
- Existing live MLX expert cache: 8- and 16-GiB tests regressed.
- Existing cross-layer prediction: only 32–43.5% accurate and 1.47x slower.

## Evidence

- `expert_transfer_hot_persistent_2026-07-28.json`
- `expert_transfer_first_touch_scatter_2026-07-28.json`
- `expert_transfer_first_touch_1_2026-07-28.json` through
  `expert_transfer_first_touch_4_2026-07-28.json`
- `full_depth_bottleneck_reconciliation_2026-07-28.json`
- `unattributed_time_2026-07-28.json`
- `token_breakdown_7s_2026-07-28.json`
- `expert_working_set_2026-07-28.json`
- `mmap_expert_reads_2026-07-28.json`
- `worker_expert_conversion_2026-07-28.json`
- `dlpack_expert_arrays_2026-07-28.json`
- `parallel_expert_reads_16_vs_32_2026-07-28.json`

Profiler source: `k3_probe/profile_expert_transfer.py`.

## Measurement limitations

- `F_NOCACHE` does not prove system-wide physical coldness.
- The fine-grained full-token profiler adds approximately 14% overhead.
- Atomic isolated stage sums do not reproduce overlap in production.
- The 64-token cache trace is one sequence and cannot establish universal
  routing locality.
- Xcode Instruments/`xctrace` is not installed, so Metal hardware-counter
  utilization and DRAM traffic could not be captured in this session.
