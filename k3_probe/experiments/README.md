# K3 routed-expert experiment harness

This harness gives isolated routed-expert implementations a correctness-first
speed verdict without loading the complete K3 model. Version 1 intentionally
supports only the post-`routed_down` expert latent (`3584` values), 16 ordered
experts, and packed MXFP4 expert weights.

## Capture

Call `capture_routed_expert_case()` from an explicit diagnostic hook after the
router and current production expert path have produced their values. The hook
receives already-observed arrays; it never loads or changes the model.

The warm server exposes that hook without changing its default path:

```json
{
  "cmd": "sequence",
  "num_tokens": 3,
  "profile_routed_experts": true,
  "routed_expert_capture_dir": "/absolute/output/directory",
  "routed_expert_capture_layers": [33, 44, 47, 61]
}
```

Capture/profiling is default-off. A requested capture uses the same ordered
production arithmetic with explicit stage barriers, writes one case per
requested layer and token, and reports the resulting paths in the response.

Each case consists of:

- a canonical JSON manifest;
- a content-addressed NPZ containing the hidden/latent vector, routing scores,
  and reference output;
- 16 ordered checkpoint-relative expert references containing the exact six
  packed/scale tensor names;
- checkpoint, source, and capture fingerprints.

Weights are not duplicated. `load_cases()` verifies the manifest and payload,
resolves every shard beneath `--checkpoint-root`, then reads and evaluates the
16 expert records once before correctness or timing.

## Run

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/experiments/experiment.py \
  --operator routed_experts \
  --cases 'benchmark_cases/routed_experts/*.json' \
  --checkpoint-root /path/to/kimi-k3-checkpoint \
  --candidates production_mlx,metal_fused \
  --sweep rows_per_group=32,64,128 \
  --warmups 25 \
  --repeats 100 \
  --output benchmark_results/experiments/session-1.json
```

Direct NPZ inputs are rejected because they bypass schema, path, and hash
verification. Absolute or traversal shard references are rejected unless the
caller deliberately supplies `--allow-external-paths`.

## Candidate contract

Candidates are registered in `registry.py` and implement:

```python
result = candidate(
    hidden_state,
    expert_records,
    expert_ids,
    routing_scores,
)
```

Metadata declares the exact hardware, input shapes, weight formats,
configuration keys, and implementation version. Unsupported cases are
reported as skips; candidates may never fall back to `production_mlx`.

The gate checks shape, dtype, finiteness, exact bytes, error bounds, output
hash, expert order, repeat determinism, buffer stability, and fallback flags
before timing begins. Valid candidates are timed under an exclusive process
lock with synchronization around every ABBA-ordered sample.

An isolated win remains `Validate` until it repeats in a second clean session.
Only exact candidates with at least a 1.10× median speedup, acceptable p90,
and valid memory behavior can become `Promote`. Full-model integration and
recurrent validation remain separate, default-off steps.

## Stage report

Generate the synchronization-delimited diagnostic breakdown from a saved warm
capture response:

```bash
PYTHONPATH=k3_probe:. .venv312/bin/python \
  -m k3_probe.experiments.profile_reporting \
  --capture-run benchmark_results/experiments/capture-run.json \
  --output benchmark_results/experiments/stage-profile.json \
  --layers 33 44 47 61
```

The report deliberately distinguishes 48 logical quantized matmuls (32
gate/up and 16 down) from actual Metal dispatches. MLX does not expose a
dispatch counter, so actual dispatch count remains unavailable unless the
capture is decoded with Xcode Instruments. Forced `mx.eval` boundaries alter
MLX scheduling; stage numbers rank isolated work and must not be added up or
treated as percentages of the intact production graph.
