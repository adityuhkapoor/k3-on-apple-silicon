# Direct grouped expert ingestion — July 29, 2026

## Verdict

The direct grouped-ingestion candidate is the strongest verified lossless
optimization in the repository. It is integrated behind the default-off
`direct_grouped_expert_ingestion` switch and has passed isolated, full-depth,
repeatability, and recurrent-sequence gates. Production defaults have not
changed.

The implementation owns six persistent, page-aligned, projection-major MLX
buffers for the 16 selected experts. Sixteen exact `preadv` operations scatter
each contiguous checkpoint record directly into its final W1/W2/W3 packed and
scale slots. The proven grouped MLX MXFP4 expression consumes those buffers
without per-expert MLX arrays or `mx.stack`.

## Correctness and safety

- All 12 captured routed-expert cases were bit-exact.
- Two independent full-depth sessions were bit-exact for logits bytes, final
  hidden bytes, all 92 routes, top-five candidates, predicted token, and hidden
  norms.
- Three-token recurrent A/B sequences produced the identical chain
  `163584 → 220 → 41325` and identical per-step hashes and routes.
- The grouped batch uses 280,756,224 bytes (267.75 MiB).
- Full-depth peak MLX memory remained 59.1996 GiB, below the 62-GiB guard.
- Native fills reported zero short reads and zero failed fills.
- Persistent external-buffer A/B refill tests proved that MLX 0.32 observes
  synchronized rewritten bytes exactly and does not reuse stale constants.

## Performance

### Isolated complete path, 12 real cases

Timing boundary: selected IDs through expert ingestion, grouped computation,
and synchronized routed output.

| Path | Median | p90 |
|---|---:|---:|
| External `pread`, scalar experts | 7.080 ms | 8.409 ms |
| Direct grouped ingestion | 5.153 ms | 6.281 ms |

The geometric-mean speedup was 1.3595x; every case individually exceeded the
10% promotion threshold. Retrieval stayed near 3.1–3.4 ms. The gain came from
grouped computation falling from roughly 3.4–4.1 ms to 1.6–2.1 ms.

### Full-depth BOS, clean session 1

| Path | Median token | Median expert load | Median MoE compute |
|---|---:|---:|---:|
| External scalar | 1,496.9 ms | 465.5 ms | 538.5 ms |
| Direct grouped | 779.9 ms | 354.9 ms | 165.2 ms |

Median speedup: 1.919x. Scalar samples were noisy, so this session alone was
not used as the repeatability verdict.

### Full-depth BOS, clean session 2

| Path | Median token | p90 | Throughput |
|---|---:|---:|---:|
| External scalar | 907.1 ms | 1,005.3 ms | 1.102 tok/s |
| Direct grouped | 660.5 ms | 709.5 ms | 1.514 tok/s |

The repeatable median speedup was 1.3734x, with 27.19% lower latency. Grouped
samples were tightly bounded at 651.5–728.2 ms.

### Three-token recurrent sequences

| Path | Median sequence | Throughput |
|---|---:|---:|
| External scalar | 13.392 s | 0.224 tok/s |
| Direct grouped | 11.460 s | 0.262 tok/s |

The recurrent speedup was 1.1687x (14.43% lower latency). Later tokens touch
colder expert pages, making expert loading roughly 1.55–1.99 s per token and
the dominant sustained-generation bottleneck.

## Rejected adjacent experiments

- **Allocator-cache retention:** retaining MLX's free-buffer cache measured
  4,833.5 ms versus 4,741.7 ms for the existing clear policy (0.981x).
- **KDA multistream projections:** exact real layer-1 Q/K/V/G/B/F-a execution
  was 4.1% slower (0.8236 → 0.8573 ms).
- **Async layer evaluation:** a noisy first session appeared 19% faster, but a
  clean repeat was stable and 1.1% slower (1,901.3 → 1,922.0 ms). The
  production flag and larger buffer pool were removed.
- **Whole-shard cached mmap:** looked 6.84x faster in an isolated test with
  mappings prepared outside timing, but four mapped shards charged MLX about
  62.9 GiB and could not coexist safely with the warm model.
- **Selected-record mmap:** solved the accounting problem but was 2.86x slower
  than `pread` because 16 mmap/Metal registrations dominated.
- **Whole-shard mmap per operation:** exact and physically sparse, but first
  Metal consumption deferred about 1.15 s of resource/page-table work. The
  complete path was about 30x slower than `pread`.
- **Persistent native read workers:** avoiding 16 thread creations per fill
  improved median fill time only 3.2300 → 3.2055 ms (1.0077x), below the 10%
  gate, with slightly worse p90. Spawn-per-fill remains the default.
- **Generic grouped experts with `mx.stack`:** exact and faster after weights
  were already stacked, but full-depth integration was 1.3% slower because it
  materialized another 267.75 MiB per layer. Direct grouped ingestion is the
  successful replacement.
- **Hand-written fused Metal gate/up/SiLU:** deterministic maximum absolute
  difference `4.76837158203125e-7`; rejected before timing under the strict
  lossless requirement.

## Evidence

- `direct_grouped_ingestion_12cases_2026-07-29.json`
- `direct_grouped_full_depth_ab_2026-07-29.json`
- `direct_grouped_full_depth_ab_session2_2026-07-29.json`
- `direct_grouped_sequence3_ab_2026-07-29.json`
- `external_async_full_depth_session2_2026-07-29.json`
- `mmap_scalar_12cases_none_2026-07-29.json`
- `mmap_record_parallel_12cases_2026-07-29.json`
- `mmap_shard_per_op_12cases_2026-07-29.json`
- `grouped_persistent_workers_fill_ab_2026-07-29.json`
- `allocator_cache_policy_ab_2026-07-29.json`
- `kda_multistream_real_layer1_2026-07-29.json`
