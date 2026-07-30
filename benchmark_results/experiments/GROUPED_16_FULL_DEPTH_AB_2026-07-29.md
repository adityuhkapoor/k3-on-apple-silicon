# Grouped-16 full-depth A/B — 2026-07-29

## Verdict

The harness-promoted native MLX grouped-16 implementation remains bit-exact
at full depth, but the current integration does not improve token latency.
It is rejected for production and remains default-off.

## Method

- fresh BOS token with zero attention history for every run;
- full 93-layer model;
- resident non-expert weights;
- direct external-buffer expert ingestion;
- four interleaved scalar/grouped pairs with alternating order;
- attention state reset before every run;
- exact logits hash, final hidden norm and every layer's route required.

All four pairs were exact.

| Path | Median token time | Throughput | Median MoE bucket | Median expert reads |
|---|---:|---:|---:|---:|
| Scalar production | 1,951.6 ms | 0.5124 tok/s | 635.0 ms | 451.9 ms |
| Grouped 16 | 1,976.6 ms | 0.5059 tok/s | 694.5 ms | 434.6 ms |

The aggregate median ratio is 0.987x: grouped is about 1.3% slower. Three
warmed paired ratios were clustered around parity; the first grouped run also
paid compilation. There is no evidence of the required 10% full-model gain.

## Why the isolated win disappeared

The isolated harness prepares stacked expert weights outside its timer. In
full-depth inference the current grouped path starts with 16 separate expert
records, then materializes a contiguous stacked representation inside every
layer. That duplicates 280,756,224 bytes (0.2615 GiB) per layer. Across 92 MoE
layers it creates roughly 24.1 GiB of additional materialization traffic per
token.

The grouped native MXFP4 execution itself remains valuable—the harness showed
a reproducible 27.9–30.3% compute reduction once weights were already stacked.
The failed component is the per-layer conversion into that layout.

## Decision

- keep scalar production as default;
- do not claim the projected 0.644 tok/s;
- retain the default-off grouped flag for reproducibility;
- do not pursue more lazy `mx.stack` tuning;
- if revisited, ingest the 16 selected experts directly into the final
  projection-major batched layout, avoiding the extra stack/materialization.

That direct-stacked ingestion must pass the same full-depth exactness gate and
show at least 10% median improvement before production promotion.
