# Repeated routed-expert harness profile — 2026-07-29

## Measurement

- 12 captured real K3 cases
- 10 warmups per case
- 50 measurements per case, 600 total
- expert weights and MLX buffers materialized before timing
- exclusive GPU lock
- exact output required before recording a case
- result: 12/12 cases bit-exact

## Breakdown

| Synchronization-delimited stage | Median | p10 | p90 | Share of stage-median sum |
|---|---:|---:|---:|---:|
| gate + up projections | 0.5782 ms | 0.5526 ms | 0.6521 ms | 35.2% |
| down projection | 0.3798 ms | 0.3579 ms | 0.4298 ms | 23.1% |
| SiLU activation | 0.3044 ms | 0.2723 ms | 0.3993 ms | 18.5% |
| routing weight | 0.1939 ms | 0.1689 ms | 0.2317 ms | 11.8% |
| ordered combination | 0.1853 ms | 0.1581 ms | 0.2178 ms | 11.3% |
| **Barrier total** | **1.6462 ms** | **1.5620 ms** | **1.8912 ms** | **100%** |

The two clean intact-production sessions measured 0.9465 ms and 0.9494 ms
median. Forced stage boundaries therefore add roughly 0.697 ms, or 73% of
the intact latency. The table ranks isolated work but does not divide the
actual 0.95 ms production latency into additive shares.

## Interpretation

1. Gate/up remains the largest target. It expresses 32 of the case's 48
   logical quantized matmuls and takes 0.5782 ms when isolated.
2. Down is the next projection target: 16 logical quantized matmuls and
   0.3798 ms isolated.
3. SiLU is material at 0.3044 ms, making gate + up + SiLU the sensible first
   fusion boundary.
4. Route weighting and ordered combination together cost 0.3793 ms behind
   barriers. Combining them may change reduction order, so strict exactness
   makes this a later and riskier target.
5. Median case-to-case barrier totals ranged from 1.5954 to 1.8517 ms. With
   fixed shapes and resident weights, route identity only caused modest
   variation; the very large slow-route effects seen end-to-end are primarily
   expert ingestion/system-state effects, not different arithmetic counts.

The 35.2%, 23.1%, and other shares cannot be multiplied directly by full-token
latency. MLX schedules the intact graph across these boundaries, and fusion
still has to perform the underlying arithmetic. Candidate speedup must be
measured against the intact 0.95 ms reference by the harness.
