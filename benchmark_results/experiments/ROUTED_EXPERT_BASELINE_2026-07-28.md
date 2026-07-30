# Routed-expert harness baseline — 2026-07-28

## Verdict

The version-one routed-expert harness is validated against 12 real Kimi K3
cases. The current production MLX operator reproduced every captured output
bit-for-bit, remained deterministic, and produced nearly identical timing in
two independent processes. No Metal candidate was built or integrated.

## Capture set

- 12 unique, content-addressed cases
- layers 33, 44, 47 and 61
- three consecutive autoregressive steps (indices 0, 1 and 2)
- 16 experts per case, in production routing/reduction order
- `(3584,)` latent input and `(3584,)` routed-expert output
- exact checkpoint-relative references to all six MXFP4 tensors per expert
- checkpoint, production-source and payload fingerprints

Layers 33 and 61 came from the fast end of the preliminary live routed-work
profile; layers 44 and 47 came from the slow end. The three-token capture then
exercised different expert selections and system states for those layers.

## Production baseline

| Session | Exact cases | Samples | Median | p90 | Std. dev. |
|---|---:|---:|---:|---:|---:|
| 1 | 12/12 | 1,200 | 0.9465 ms | 1.0323 ms | 0.0791 ms |
| 2 | 12/12 | 1,200 | 0.9494 ms | 0.9902 ms | 0.0821 ms |

Median drift was 0.30%. Weights and buffers were materialized outside the
timer, 25 warmups were used per case, each operation was synchronized, and
reference/candidate measurements used ABBA ordering under the GPU lock.

## Internal stage diagnostic

These figures use an `mx.eval` barrier after every logical stage:

| Isolated stage | Median | p10 | p90 | Share of barrier-stage median sum |
|---|---:|---:|---:|---:|
| gate + up projections | 6.6471 ms | 2.4619 ms | 15.5051 ms | 70.1% |
| SiLU activation | 0.8127 ms | 0.4135 ms | 1.0114 ms | 8.6% |
| down projection | 1.4931 ms | 1.0826 ms | 2.1660 ms | 15.8% |
| routing weight | 0.2917 ms | 0.2074 ms | 0.8334 ms | 3.1% |
| ordered combination | 0.2334 ms | 0.2019 ms | 0.3065 ms | 2.5% |

The median barrier total was 10.8901 ms (p10 4.4323 ms, p90 18.5632 ms).
That is intentionally **not** production latency: the intact lazy production
graph takes about 0.95 ms in the isolated harness. The large gap proves the
barriers inhibit MLX scheduling/batching. Therefore the table identifies
gate/up as the largest isolated work family, but it cannot claim gate/up is
70.1% of production latency or predict a 70% fusion win.

Each case expresses 48 logical quantized matmuls: 32 gate/up and 16 down.
Actual Metal dispatch count is not reported as measured. MLX exposes no
dispatch counter, and this machine has Command Line Tools rather than the
Xcode `xctrace` decoder. A raw Metal capture was successfully produced, but
the temporary 426 MiB trace was moved to Trash after confirming it could not
be decoded here.

## Gate status

- Harness correctness gate: pass
- Production reference establishment: pass
- Repeat-session stability: pass
- Stage profiling: pass as a synchronization-delimited diagnostic
- Actual Metal dispatch count: unavailable on the installed toolchain
- Metal candidate: not started
- Production integration: unchanged

The next authorized step is to build candidate A (gate + up + SiLU) behind
the harness interface, sweep 32/64/128 rows per threadgroup, and reject it
before any full-layer work unless all 12 cases remain exact and isolated
median speedup is at least 10%.
