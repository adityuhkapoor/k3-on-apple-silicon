# Grouped gate/up experiments — 2026-07-29

## Verdict

Two distinct candidates were tested under the strict lossless gate:

1. The hand-written Metal kernel grouping 16 experts and fusing gate + up +
   clipped SiLU was **rejected before timing**.
2. Grouping all 16 experts with MLX's native MXFP4 Metal primitive was
   **bit-exact and promoted by the isolated harness**.

Neither candidate is connected to production or enabled by default.

## Hand-written fused Metal candidate

The kernel performs one grouped dispatch for all 16 experts. Each output row
decodes the gate and up MXFP4 weights together, accumulates both dot products,
and writes only the clipped SiLU product. The down projections and ordered
routing reduction remain unchanged.

| Rows per threadgroup | Exact | Maximum absolute difference | Decision |
|---:|---:|---:|---|
| 32 | No | 4.76837158203125e-7 | Reject |
| 64 | No | 4.76837158203125e-7 | Reject |
| 128 | No | 4.76837158203125e-7 | Reject |

All three configurations produced the same deterministic non-reference hash.
The difference comes from custom Metal accumulation/transcendental execution
not reproducing MLX's native MXFP4 graph bit-for-bit. In accordance with the
gate, none was performance-benchmarked.

## Native MLX grouped-16 candidate

This candidate stacks the 16 ordered expert weights, broadcasts the common
latent, and issues three batched native MXFP4 operations (gate, up, down).
The clipped SiLU expression and final ordered expert reduction are unchanged.
MLX executes these operations on Metal.

| Session | Exact cases | Samples | Reference median | Candidate median | Candidate p90 | Speedup | Decision |
|---|---:|---:|---:|---:|---:|---:|---|
| 1 | 12/12 | 1,200 | 0.9686 ms | 0.6988 ms | 0.7554 ms | 1.386× | Validate |
| 2 | 12/12 | 1,200 | 1.0336 ms | 0.7200 ms | 0.8383 ms | 1.436× | Promote |

The isolated latency reduction was 27.9–30.3%, clearing the 10% gate twice.
No fallback was present, and every case passed shape, dtype, finiteness,
determinism, buffer lifetime, expert order and exact-byte checks.

## Memory and integration constraint

The benchmark's reported incremental operation memory excludes buffers
prepared outside the timer. Stacking one layer's 16 experts duplicates
280,756,224 bytes (0.2615 GiB) of weight storage. The harness holds prepared
copies for all 12 cases, approximately 3.14 GiB.

A full-layer experiment must therefore use a bounded one-layer preparation
cache or construct the stacked representation directly during expert
ingestion. It must not retain stacked copies across 92 layers. This is a
performance result, not yet a production-ready memory design.

## Possible end-to-end prize

The two sessions average roughly a 29.1% reduction in isolated resident
routed-expert compute. If that ratio transferred to the previously measured
525.7 ms full-token MoE compute bucket with no added ingestion cost, the
1,706.9 ms token would project to about 1,553.9 ms:

- 0.586 to 0.644 tokens/s;
- approximately 9.8% more tokens/s.

This is an Amdahl-law projection, not a measured full-token result. The next
step is a default-off, bounded-memory full-layer A/B test with exact hidden,
route and logit checks.
