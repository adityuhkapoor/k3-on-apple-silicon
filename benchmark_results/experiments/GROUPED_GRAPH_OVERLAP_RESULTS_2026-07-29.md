# Grouped fill / lazy-graph overlap — July 29, 2026

## Verdict

Rejected and removed from the runtime. A real host-worker implementation
overlapped native grouped fill with construction of the lazy grouped MLX
expression, joined and verified the fill generation before evaluation, and
preserved every exact output. It improved the median eight-token sequence by
only 0.46%, far below the 5% continuation threshold.

## Correctness

Three timed alternating pairs plus one excluded warmup pair matched exactly:
generated chain, per-step logits and hidden hashes, all routes, top-five
candidates, and hidden norms.

## Performance

| Path | Eight-token median | Median token |
|---|---:|---:|
| Sequential fill then graph | 32.011 s | 3.695 s |
| Fill/graph overlap | 31.864 s | 3.656 s |

Pair results:

- 30.958 s baseline, 31.089 s overlap;
- 32.011 s baseline, 31.864 s overlap;
- 32.232 s baseline, 32.296 s overlap.

Median per-token buckets:

| Bucket | Baseline | Overlap |
|---|---:|---:|
| Router / upstream GPU drain | 1,745 ms | 1,650 ms |
| Expert read plus candidate overlap | 1,209 ms | 1,206 ms |
| MoE compute/evaluation | 683 ms | 674 ms |

## Conclusion

The consult incorrectly treated most of `moe_compute_ms` as independent
Python/MLX graph-construction time. A real overlap implementation showed that
the available independent construction work is tiny; the bucket is dominated
by dependent evaluation/synchronization that cannot be hidden behind the same
layer's fill. The candidate was removed rather than retained behind a dead
switch.

Machine-readable evidence:
`grouped_graph_overlap_sequence8_ab_2026-07-29.json`.
