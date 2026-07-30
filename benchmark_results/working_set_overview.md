# Kimi K3 working-set overview — July 27, 2026

## Bottom line

The 128 GB M5 Max has enough memory for a carefully quantized, storage-backed
K3 runtime. It does not have enough currently free internal SSD space for the
remaining official checkpoint, and it does not have enough memory for BF16
always-used weights.

## Internal SSD

| Measurement | Technical value | Plain meaning |
|---|---:|---|
| Official checkpoint | 1.561 TB | The complete download is enormous. |
| Two existing probe shards | 19.332 GB | These are already preserved and reusable. |
| Remaining checkpoint | 1.542 TB | This is what a full download would still need. |
| Current free internal SSD | 1.853 TB | The remaining checkpoint fits with about 311.5 GB left. |

The two approved cleanup passes increased free space from 1.443 TB to 1.853 TB.
Downloading the remaining checkpoint is now practical and would leave about
311.5 GB for transformed weights, temporary files, and normal macOS use.

## Expert delivery

One real Layer 1 route contains 280,756,224 bytes (267.75 MiB) across the exact
96 packed-value and scale tensors belonging to its 16 selected experts.

| Read mode | Workers | Median | Effective delivery | Plain meaning |
|---|---:|---:|---:|---|
| Warm page cache | 1 | 19.645 ms | 13.31 GiB/s | One reader leaves bandwidth unused. |
| Warm page cache | 4 | 17.035 ms | 15.35 GiB/s | A small amount of parallelism helps. |
| Warm page cache | 8 | 11.888 ms | 21.99 GiB/s | Parallel read-ahead is valuable. |
| Warm page cache | 16 | 9.526 ms | 27.45 GiB/s | Best measured cached delivery. |
| `F_NOCACHE` | 1 | 20.238 ms | 12.92 GiB/s | Cache bypass alone did not expose SSD speed. |
| `F_NOCACHE` | 16 | 10.298 ms | 25.39 GiB/s | Parallel reads still win. |

The apparent throughput is faster than plausible physical SSD throughput,
which means unified-memory/page-cache effects remain present. `F_NOCACHE` is
not proof of a physically cold SSD. A trustworthy cold benchmark needs
privileged cache eviction or a dataset larger than available unified memory.

If every MoE layer needed a completely cold route, one token would request
about 24.056 GiB of expert tensors. That is why cache hit rate and asynchronous
prefetch remain decisive.

## Generation memory

The table includes four-bit non-expert weights, all 69 KDA recurrent states,
compressed MLA cache, expert cache, Attention Residual temporary state, and a
4 GiB runtime workspace allowance.

| Context | Experts kept per MoE layer | Expert cache | Total estimate | Headroom below MLX recommendation | Plain meaning |
|---:|---:|---:|---:|---:|---|
| 128K | 16 | 24.06 GiB | 58.50 GiB | 49.02 GiB | Comfortable baseline. |
| 128K | 32 | 48.11 GiB | 82.56 GiB | Still practical. |
| 128K | 48 | 72.17 GiB | 106.61 GiB | Almost no safety margin. |
| 128K | 64 | 96.22 GiB | 130.67 GiB | Does not fit safely. |
| 1M | 16 | 24.06 GiB | 82.12 GiB | Plausible, with a small expert cache. |
| 1M | 24 | 36.08 GiB | 94.15 GiB | Tight but plausible. |
| 1M | 32 | 48.11 GiB | 106.18 GiB | At the practical ceiling. |
| 1M | 48 | 72.17 GiB | 130.24 GiB | Does not fit safely. |

MLX reports a recommended working-set ceiling of 107.52 GiB on this Mac.
Physical memory is 128 GiB; using all of it would pressure macOS and cause
swapping.

Important fixed costs:

- Four-bit non-expert estimate: 26.637 GiB.
- Original BF16 non-expert weights: 106.547 GiB. In plain terms, these alone
  nearly consume MLX's entire safe memory budget, so quantizing them is
  mandatory.
- All 69 fixed-size KDA states: only 0.433 GiB.
- Full-attention compressed cache: 27,648 bytes per token across 24 layers,
  or 27 GiB at the full 1,048,576-token context.
- Attention Residual history during one generation step: approximately
  112 KiB. It is temporary, not a persistent per-token cache.

## Cache evidence

The two existing deterministic Layer 1 probes selected two routes with four
experts in common, a 25% route overlap. A reusable LRU simulator now exists,
but repeating these two synthetic routes produces artificially excellent cache
results once their 28 unique experts are resident. It is a tool validation,
not a prediction.

For comparison, an independent uniformly random router would hit only
`cache slots / 896`: 1.79% with 16 slots, 3.57% with 32, and 5.36% with 48.
Real K3 routing must be substantially more concentrated or predictable than
uniform random routing for SSD-backed inference to be responsive.

## Decision

Do not download the complete checkpoint yet.

The next evidence-producing step is to free or add storage, then acquire a
small consecutive layer window and record real multi-token router traces. An
8–12-layer window is enough to test whether 16–32 expert slots per layer yield
a useful hit rate. That result determines whether the full 1.42 TiB checkpoint
is operationally worthwhile.
