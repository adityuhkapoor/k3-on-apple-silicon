# Kimi K3 router bottleneck analysis

Date: 2026-07-28  
Machine: 128 GB Apple M5 Max, MLX 0.32.0  
Scope: all 92 MoE routers in a full-depth, reset-state token

## Finding

The production `router_ms` timer is not a pure router timer. MLX lazily builds
the attention output, Attention Residual, and post-attention RMSNorm graph.
`choose_experts()` is the first mandatory `mx.eval`, so it pays that upstream
graph's execution and synchronization before it can evaluate the router gate.

In the steady full-depth diagnostic run:

| Work charged to router timer | Time | Share |
|---|---:|---:|
| Upstream lazy graph synchronization | 693.206 ms | 91.93% |
| Gate FP32 matmul + sigmoid | 54.172 ms | 7.18% |
| Correction + NumPy argpartition | 2.794 ms | 0.37% |
| Gate graph construction | 0.852 ms | 0.11% |
| Scores/correction CPU readback | 0.773 ms | 0.10% |
| Gather + normalize weights | 0.714 ms | 0.09% |
| Route reporting sort | 0.715 ms | 0.09% |
| **Actual router total** | **60.021 ms** | **7.96%** |
| **Historical router timer** | **754.077 ms** | **100%** |

The diagnostic barrier changed attribution, not numerics: its final-logit
SHA-256, all 92 selected-expert lists, prediction, and final hidden norm were
exactly equal to both control runs.

Evidence:

- `router_full_depth_attribution_2026-07-28.json`
- `router_atomic_2026-07-28.json`
- profiler: `k3_probe/profile_router_atomic.py`

## Isolated atomic measurements

Five real router gates (layers 1, 10, 30, 60, and 92), each measured for 30
iterations after five warmups, took 0.237–0.449 ms apiece with a materialized
synthetic input. The representative-layer medians project to approximately
25.2 ms for 92 routers in isolation:

- gate cast/matmul/sigmoid evaluation: 24.33 ms projected;
- score readback: 0.061 ms projected;
- correction add: 0.088 ms projected;
- NumPy argpartition: 0.355 ms projected;
- gather/normalization: 0.119 ms projected;
- route-report sorting: 0.176 ms projected.

The full-depth router core is slower (60.0 ms) because it runs amid the
55.54-GiB resident model and the rest of the layer workload, but it remains a
small part of the former router bucket.

## Candidate decisions

### Persistent FP32 gates: reject

Materializing a gate in FP32 once was exact. Across the isolated layers it
reduced the representative projected router total only from about 25.2 to
22.3 ms/token. Applying this to all gates would increase resident storage by
roughly 1.1 GiB if FP16 gates were replaced, or 2.2 GiB if both forms were
retained. The measured ceiling is too small, and the repository's earlier
full-depth experiment found cached FP32 gates exact-but-slower.

### GPU argpartition: reject for the lossless path

MLX `argpartition` selected the same set of 16 experts in every isolated
sample, but returned a different order from NumPy. K3 accumulates expert
outputs in route order, so changing that order can change floating-point
rounding and final logits. It also offered essentially no isolated timing
advantage after including gate evaluation.

### CPU readback/top-16 optimization: deprioritize

Readback plus correction, selection, normalization, and reporting consume
only about 5.7 ms/full token in the full-depth profile. Even eliminating them
entirely would improve a 1.7-second token by roughly 0.3%.

## Corrected optimization target

The next analysis should split the 693-ms upstream synchronization into:

1. KDA/MLA attention kernel execution;
2. Attention Residual reduction over `block_residual`;
3. post-attention RMSNorm;
4. any queued work from the preceding layer exposed at this barrier;
5. recurrent-state-length effects responsible for the 1.3–13.0-second
   autoregressive step variation.

Router optimization cannot materially move the current 0.1665 tok/s
autoregressive headline. The apparent router bottleneck was primarily an
instrumentation boundary around lazy attention-side work.
