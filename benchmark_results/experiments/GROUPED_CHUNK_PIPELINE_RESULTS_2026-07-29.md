# Intra-layer grouped fill/compute pipeline — July 29, 2026

## Verdict

Rejected. All 12 captured routed-expert cases were exact, but every tested
chunk geometry was slower than the existing 16-expert fill followed by the
single grouped expression.

## Method

The native harness filled contiguous page-disjoint slot ranges and launched
each range's gate/up/SiLU/down expression with `mx.async_eval`. It concatenated
all 16 down rows in original expert order and performed the production
float32 weighted reduction. Both reference and candidates used dedicated
`F_NOCACHE` descriptors so physical retrieval remained inside every timer.

Five warmups and 20 alternating pairs were run for each of 12 real cases.

## Results

| Candidate | Geometric-mean speedup | Decision |
|---|---:|---|
| 2 experts per chunk | 0.3750x | Reject |
| 4 experts per chunk | 0.6014x | Reject |
| 8 experts per chunk | 0.8571x | Reject |

Median stages across cases:

| Path | Complete | Fill | Remaining schedule/sync |
|---|---:|---:|---:|
| Reference, 16-way | 7.680 ms | 5.702 ms | 1.881 ms |
| Two 8-way chunks | 9.018 ms | 7.576 ms | 1.395 ms |
| Four 4-way chunks | 12.881 ms | 11.396 ms | 1.358 ms |
| Eight 2-way chunks | 20.870 ms | 19.279 ms | 1.493 ms |

## Conclusion

Smaller reads lose more I/O throughput than their compute can hide, while
multiple quantized projection groups add dispatch work. The existing 16-way
fill is already the best tested geometry. The native partial-fill experiment
API and candidate were removed after producing the machine-readable result:
`grouped_chunk_pipeline_12cases_2026-07-29.json`.
