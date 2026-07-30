# Kimi K3 inference on a 128 GB Mac

Experimental Apple Silicon inference and optimization work for
[Moonshot AI's Kimi K3](https://huggingface.co/moonshotai/Kimi-K3), built
with [MLX](https://github.com/ml-explore/mlx).

The project runs the 2.8-trillion-parameter, 104-billion-active-parameter
Mixture-of-Experts model on one 128 GB Apple Silicon machine by keeping a
quantized non-expert backbone resident in unified memory and streaming the
16 routed experts selected at each MoE layer.

> [!IMPORTANT]
> This is research software, not an official Moonshot implementation or a
> production serving system. The fastest candidate remains default-off while
> recurrent and long-run validation continues.

## Current result

Measured on one Apple M5 Max with 128 GiB unified memory using the official
Kimi K3 checkpoint and greedy autoregressive decoding:

| Path | Measurement |
|---|---:|
| Original cold path, streaming weights every token | 72.5–80.2 s/token |
| Warm resident production path, four-token sequence | 6.006 s/token mean |
| Direct-grouped candidate, fresh 64-token sequence | **0.2798 token/s average** |
| Direct-grouped candidate, same run | **3.544 s median/token**, p90 3.815 s |

The 64-token figure comes from one fresh-process run. It is the representative
sustained-throughput measurement, not a world-record claim or a multi-machine
average. Candidate exactness was established separately using 12 captured MoE
cases, two full-depth A/B sessions, and a three-token recurrent A/B; the
64-token run was a performance/stability run rather than another paired
production A/B.

See [the optimization progression](OPTIMIZATION_TIMELINE.md),
[the current-state summary](benchmark_results/CURRENT_STATE.md), and its
[machine-readable evidence index](benchmark_results/CURRENT_STATE.json).

### Exact layer-major verification experiment

A separate default-off experiment reorganizes an already-proposed token
window from token-major execution to layers-outer, positions-inner execution.
Position order remains sequential within each layer, preserving KDA and MLA
recurrence. The implementation returns a non-mutating copy of the resulting
per-layer attention state for a future caller to adopt; it does not implement
draft generation, acceptance policy, partial-accept rollback, or production
speculative decoding.

On one fixed eight-token sequence, five uncontended full-depth A/B repeats
measured:

| Path | Median | Mean | p10–p90 |
|---|---:|---:|---:|
| Token-major target | 0.22698 tok/s | 0.22962 tok/s | 0.22457–0.23754 |
| Layer-major target | **0.47563 tok/s** | **0.47723 tok/s** | **0.47158–0.48488** |

The median paired-run speedup was **2.0959x**. Every repeat matched token IDs,
full-logits hashes, final-hidden hashes, ordered expert-route/weight roots,
and final KDA and MLA state roots.

This is a perfect-drafter upper bound: it assumes zero drafting cost and 100%
acceptance. It demonstrates target-verification headroom, not a 2.0959x
generation speedup or real-world speculative-decoding throughput. The
ordinary 64-token autoregressive result above remains the representative
generation measurement. Raw samples and limitations are recorded in
[`perfect_draft_layer_major_width8_sustained_median_5x_2026-07-30.json`](benchmark_results/experiments/perfect_draft_layer_major_width8_sustained_median_5x_2026-07-30.json).

## What changed

The largest accepted improvements are:

- A warm runtime that loads approximately 55.5 GiB of non-expert weights once
  and preserves recurrent KDA and MLA state across tokens.
- Native parallel expert reads, with one coalesced read for each selected
  expert's six tensors.
- Direct ingestion into reusable MLX-owned buffers, avoiding an intermediate
  Python/NumPy-to-MLX copy.
- Direct grouped ingestion of all 16 selected experts into projection-major
  buffers, avoiding per-expert MLX arrays and `mx.stack`.
- Cached immutable metadata, tensor names, read plans, and layer bundles.
- Exact partial top-N selection and reduced synchronization/barrier overhead.

The repository also records unsuccessful experiments—including application
expert caches, cross-layer prefetch, mmap variants, persistent workers,
batched KDA projections, and a custom Metal MXFP4 kernel—so those paths do
not have to be rediscovered.

## Fidelity boundary

This project is not lossless relative to the original checkpoint:

- Always-resident non-expert weights use affine 8-bit quantization, group
  size 64, to fit the 128 GB memory target.
- Routed expert weights remain in the checkpoint's native MXFP4 format and
  are not requantized.
- The router gate remains unquantized.

The 8-bit configuration preserved the observed expert routes in the recorded
comparison; tested 4-bit configurations did not. Those early raw sweep files
remain in the private research archive and are summarized in
[the methodology](METHODOLOGY.md) and
[the results index](benchmark_results/README.md). Later optimization
promotion gates use byte-identical output hashes, but some early experiments
recorded only routes, norms, or numerical error metrics.

Quality validation is currently limited. The included
[16-position teacher-forced smoke result](benchmark_results/quality_perplexity_resident16_2026-07-28.json)
measured perplexity 3.988 on one public-domain passage, but it has no complete
trusted BF16/reference comparison and is not a corpus-quality benchmark.
Route preservation and bit-exactness against the 8-bit production baseline
must not be interpreted as proof of equivalence to unquantized Kimi K3.

## Repository contents

```text
k3_probe/                       inference, capture, benchmark, and validation code
native/external_expert_reader/ native pread/mmap extension for MLX buffers
benchmark_cases/                small captured routed-expert fixtures
benchmark_results/              selected measurements and evidence manifests
research/                       literature and design notes
```

The repository intentionally excludes model weights. The text checkpoint is
approximately 1.45 TiB, is unsuitable for Git distribution, and remains
subject to Moonshot AI's license. Downloading from the official source also
keeps checkpoint identity and license acceptance authoritative.

## Requirements

- Apple Silicon Mac; 128 GiB unified memory is the tested target
- macOS with the MLX Metal backend
- Python 3.12
- Approximately 1.5 TiB free storage for full text-model inference
- CMake 3.27+ and a C++20 compiler for the optional native extension

Most unit and harness tests do not require the checkpoint.

## Quick start

```bash
git clone <repository-url>
cd kimi-k3-mac

python3.12 -m venv .venv312
.venv312/bin/pip install -r k3_probe/requirements.txt

.venv312/bin/pip install -e native/external_expert_reader

PYTHONPATH=k3_probe .venv312/bin/python -m pytest -q k3_probe/tests
```

Obtain and verify the official checkpoint before running full-depth inference:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/download_shards.py \
  --workers 12 --min-free-gib 50
```

Start the warm runtime and request a short sequence:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_server.py \
  --max-resident-gib 62 --socket /tmp/k3_warm.sock

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py sequence \
  --num-tokens 4 --compact --socket /tmp/k3_warm.sock
```

Direct-grouped expert ingestion remains opt-in:

```text
direct_grouped_expert_ingestion=true
```

See [REPRODUCING.md](REPRODUCING.md) for checkpoint requirements, native
build details, benchmark discipline, and known portability constraints.

## Evidence and reproducibility

- Absolute timings are specific to the tested machine, checkpoint volume,
  OS page-cache state, and MLX version.
- Compare candidates with interleaved A/B measurements; expert-page warmth
  can materially change sequential runs.
- `benchmark_results/CURRENT_STATE.json` is the compact public evidence
  manifest. Some historical filenames mentioned by the detailed results
  index belong to the larger private archive and are explicitly identified
  there rather than presented as included files.
- Captured routed-expert fixtures contain inputs and reference outputs, not
  model weights.

## License and security

Original project code is MIT-licensed; see [LICENSE](LICENSE). Kimi K3 model
weights and architecture are governed by Moonshot AI's license, reproduced
in [third_party/KIMI_K3_LICENSE.txt](third_party/KIMI_K3_LICENSE.txt).
This project is independent and is not affiliated with or endorsed by
Moonshot AI.

See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency notices
and [SECURITY.md](SECURITY.md) for vulnerability reporting and the warm
server's local-trust assumptions.

## Related work

The decision to investigate cross-tokenizer speculative verification was
informed by [Deltafin](https://github.com/gavamedia/deltafin), a separate
public K3-on-Apple-Silicon implementation. The MLX layer-major verifier and
exactness harness in this repository were implemented independently; no
Deltafin source is vendored here. The broader technique follows
[speculative decoding](https://arxiv.org/abs/2211.17192) and
[speculative sampling](https://arxiv.org/abs/2302.01318).
