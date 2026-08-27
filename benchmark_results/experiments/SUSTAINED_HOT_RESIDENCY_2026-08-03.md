# Sustained-hot residency test — 2026-08-03

## Classification

**Diagnostic only.** Both sessions were rejected as promotion evidence: the
first driver run omitted the coordinator-required `ok` field, and the second
run had 3,142 macOS page-outs during the session. No production default was
changed.

## Workload

- One resident `warm_server.py` process, 55.54 GiB resident weights.
- Two consecutive 64-token autoregressive sessions in that same process.
- Session 2 began after `reset`, which clears recurrent state but retains
  resident weights, MLX buffers, and the OS page cache.
- Full 92-layer path, direct grouped expert ingestion, external ingestion,
  `top_k=16`, identical BOS token and configuration.
- The coordinator declared the warm-server PID and independently timed each
  child socket round trip.

## Measurements

| Session | Coordinator/client wall | Server sum | Aggregate rate | Exact chain/routes |
|---|---:|---:|---:|---|
| 1 (raw failed artifact) | 231.626 s | 231.605 s | 0.2763 tok/s | same digest |
| 2 (raw postflight-rejected artifact) | 228.573 s | 228.550 s | 0.2800 tok/s | same digest |

Session 1 and session 2 matched exactly for all available observables:

- 64 predicted token IDs;
- per-step logits SHA-256 digests;
- per-step final-hidden SHA-256 digests;
- ordered route digest;
- token-chain digest.

The session-2 rate is only **1.33% faster** than session 1 and remains at the
existing ~0.28 tok/s level. Warming the resident process/page cache did not
produce the hypothesized large expert-movement reduction.

Per-token stage means:

| Stage | Session 1 | Session 2 |
|---|---:|---:|
| Wall | 3,618.8 ms | 3,571.1 ms |
| Router boundary (deferred upstream included) | 1,557.5 ms | 1,498.2 ms |
| Expert loading | 1,254.3 ms | 1,324.9 ms |
| MoE materialization/compute | 685.7 ms | 619.2 ms |
| Attention timer | 24.1 ms | 24.2 ms |

The expert-loading bucket was actually higher in the hot session. This rules
out “resident page cache alone” as the missing >1 tok/s mechanism. It also
leaves the deferred router/KDA boundary as the highest-value next target.

## Artifacts

- Raw session 1 candidate (coordinator rejected missing `ok`):
  `/tmp/k3-hot-session1-first.json`
- Raw session 2 candidate (coordinator rejected page-outs):
  `/tmp/k3-hot-session2-first.json`
- Session 1 coordinator progress:
  `/tmp/k3-hot-session1.progress.json`
- Session 2 coordinator progress:
  `/tmp/k3-hot-session2.progress.json`

The raw JSON remains diagnostic rather than a public benchmark claim because
neither run satisfied the clean-session gates.

## Decision

Do not pursue a larger always-resident expert cache as the primary branch.
Proceed to the smallest exact KDA projection-fusion experiment: concatenate
the Q/K/V (then gate if shape-compatible) output rows offline, preserve every
quantization block and row arithmetic, and compare the deferred router/KDA
boundary through the full elevation ladder.
