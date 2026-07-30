# Position-major routed-expert exactness — July 29, 2026

## Verdict

Position-major grouped execution is the first positive follow-up from the
cold-path consultation. It preserves exact output and materially reduces
isolated routed-expert compute when several token positions are available at
once. It is not yet an end-to-end token-generation speedup.

## Repeated-route prerequisite

Across 12 real captured cases, duplicating the same hidden state and route
remained bit-exact:

| Positions | Median speedup | Minimum case speedup |
|---:|---:|---:|
| 2 | 1.2066x | 1.1915x |
| 3 | 1.2981x | 1.2829x |
| 4 | 1.3313x | 1.3130x |

Every case was exact and faster.

## Consecutive-token routes

Four groups used three consecutive real tokens at layers 33, 44, 47, and 61.
Hidden states, expert IDs/order, and routing scores differed by position.
All outputs were bit-exact.

| Layer | Compute speedup | Unique experts / 48 records |
|---:|---:|---:|
| 33 | 1.7283x | 42 |
| 44 | 1.7193x | 45 |
| 47 | 1.7272x | 42 |
| 61 | 1.7773x | 41 |

Median isolated compute speedup was **1.7278x**; the minimum was 1.7193x.
The short captures offered only an 11.46% mean reduction in expert-record I/O.

## Boundary

Weights were prepared outside the compute timer. KDA and MLA are causal
recurrent operations, so production cannot simply batch independently
generated positions. A trustworthy next prototype must capture layer-entry
hidden states plus KDA/MLA recurrent state, batch only independent projections
and MoE work, and replay state updates in the original order. These results
must not be translated into a full-token throughput claim.

Machine-readable evidence:

- `position_major_exactness_12cases_2026-07-29.json`
- `position_major_real_routes_2026-07-29.json`
