# Expert-only F_NOCACHE — July 29, 2026

## Verdict

Rejected. The default-off candidate was bit-exact but made an eight-token
recurrent sequence 2.21x slower. macOS's file cache retained materially useful
expert pages; bypassing it forced repeated device reads and increased pressure
across the rest of the unified-memory workload.

The implementation used a dedicated descriptor per shard, so `F_NOCACHE`
could not affect resident/static reads from the normal shard descriptor.

## Correctness

Three timed alternating pairs plus one excluded warmup pair matched exactly:

- generated text and token chain;
- logits SHA-256 at every step;
- final-hidden SHA-256 at every step;
- all 92 routed-expert selections;
- top-five candidates;
- hidden-state norms.

All grouped fills completed with zero failures and zero short reads.

## Performance

| Path | Eight-token median | Median token | Throughput |
|---|---:|---:|---:|
| Normal cached descriptor | 47.428 s | 3.019 s | 0.169 tok/s |
| Dedicated `F_NOCACHE` descriptor | 104.977 s | 13.599 s | 0.076 tok/s |

The candidate speedup was 0.4518x, or a 121.34% latency regression.

Median per-token buckets:

| Bucket | Cached | `F_NOCACHE` |
|---|---:|---:|
| Router / upstream GPU drain | 1,382 ms | 5,557 ms |
| Expert read | 990 ms | 3,805 ms |
| MoE graph construction | 551 ms | 2,983 ms |
| Attention build | 24 ms | 70 ms |

The regression was stable in both execution orders:

- pair 0: 47.428 s cached, 105.950 s nocache;
- pair 1: 47.761 s cached, 103.314 s nocache;
- pair 2: 27.501 s cached, 104.977 s nocache.

## Conclusion

The consult's page-cache-pollution hypothesis is falsified for this workload.
The cache provides substantial reuse across a real recurrent route, and
forcing every expert read toward the device also degrades GPU synchronization
and CPU graph construction. Do not enable whole-route expert `F_NOCACHE`.

A future admission-controlled hybrid could use normal descriptors for known
hot experts and nocache descriptors for proven one-shot experts, but it needs
an out-of-sample policy gate and is not justified by this result alone.

Machine-readable evidence:
`expert_nocache_sequence8_ab_2026-07-29.json`.
