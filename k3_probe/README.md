# Kimi K3 Apple Silicon probe

This directory contains small, Mac-native experiments for reading and timing
official Kimi K3 weights. It intentionally starts with only model shards 1 and
2 rather than downloading the full 1.56 TB checkpoint.

Weights are stored outside the repository at:

`$K3_CACHE_DIR`

Set this to the local checkpoint directory before running real-weight
experiments, for example:

```bash
export K3_CACHE_DIR="${K3_CACHE_DIR:-$HOME/Library/Caches/kimi-k3-probe}"
```

The first milestones are:

1. Read individual tensors from a safetensors shard without loading the shard.
2. Decode K3's MXFP4 routed-expert weights.
3. Compare the decoder against a trusted reference.
4. Time one routed expert on Apple Metal.
5. Build the complete Layer 1 path.

Current official references:

- [Moonshot AI's Kimi K3 model card](https://huggingface.co/moonshotai/Kimi-K3)
  documents the 2.8T/104B architecture, 93 layers, 16-of-896 routing, KDA,
  Gated MLA, SiTU-GLU, and native MXFP4 weights.
- [Apple's MLX unified-memory guide](https://ml-explore.github.io/mlx/build/html/usage/unified_memory.html)
  explains why MLX arrays can be used by the CPU and GPU without explicit
  copies between separate memory pools.
- [Apple's custom Metal kernel guide](https://ml-explore.github.io/mlx/build/html/dev/custom_metal_kernels.html)
  is the API used by `mxfp4_metal.py`.

The optimized packed Layer 1 benchmark keeps all 16 router-selected experts
resident, builds their GPU work together, and synchronizes once:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_moe_packed.py \
  --warmup 10 --iterations 100 \
  --json benchmark_results/layer1_packed_optimized_2026-07-27.json
```

The JSON output includes timings, chosen expert IDs, correctness error, output
range, and Metal memory use.

The complete single-token Layer 1 path, including recurrent Kimi Delta
Attention and Attention Residuals, is:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_layer1_packed.py \
  --warmup 10 --iterations 100 \
  --json benchmark_results/layer1_complete_recurrent_2026-07-27.json
```

`kda.py` follows Moonshot's official `KimiDeltaAttention` call structure and
FLA's official recurrent KDA update. It keeps a 96 × 128 × 128 float32 state
and three four-sample causal-convolution histories. The checkpoint pads
`A_log` to 128 entries; the recurrent kernel addresses it by head, so the 96
live head entries are used.

Storage, memory, and cache probes:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_expert_storage.py \
  --iterations 10 --json benchmark_results/expert_storage_2026-07-27.json

.venv312/bin/python k3_probe/analyze_working_set.py \
  --json benchmark_results/working_set_2026-07-27.json

.venv312/bin/python k3_probe/simulate_expert_cache.py \
  benchmark_results/layer1_packed_optimized_2026-07-27.json \
  benchmark_results/layer1_complete_recurrent_2026-07-27.json \
  --repeat 20 --json benchmark_results/cache_simulation_probe_2026-07-27.json
```

The current cache trace is deliberately labeled a simulator check, not a
full-model prediction: only two synthetic Layer 1 routes exist so far.

Consecutive-layer and checkpoint-integrity tools:

```bash
.venv312/bin/python k3_probe/verify_shards.py \
  $K3_CACHE_DIR \
  --json benchmark_results/shard_status_2026-07-27.json

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_multilayer.py \
  --first 1 --last 5 \
  --json benchmark_results/layers1-5_2026-07-27.json
```

The multi-layer runner reads only the tensors used by each layer, computes
selected experts directly from packed MXFP4, switches between recurrent KDA
and MLA from the shard contents, and implements four-layer Attention Residual
boundaries. Its initial Layer 1 hidden vector and saved Layer 0 block prefix
remain deterministic synthetic inputs until the dense Layer 0 path is added.

The dense Layer 0 MLP quantization sweep applies `mx.quantize` to
`gate_proj`/`up_proj`/`down_proj` and benchmarks each configuration against
the float16 baseline:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_layer0_quantized.py \
  --mode affine --bits 4 --group-size 64 --down-bits 8 \
  --warmup 10 --iterations 100 \
  --json benchmark_results/layer0_mlp_affine4_down8_2026-07-27.json
```

`--mode` selects `mxfp4` or `affine`, `--bits` sets the default weight
precision (2, 4, or 8), `--group-size` sets the quantization group size, and
`--down-bits` optionally overrides precision for `down_proj` alone. The
activation dtype defaults to bfloat16 in `mxfp4` mode and float16 in `affine`
mode (override with `--activation-dtype`). MLX 0.29.3's MXFP4 path returned
garbage with float16 activations; this is fixed in MLX 0.29.4 and later, and
the project now runs MLX 0.32.0 under `.venv312`, where it does not occur.
The bfloat16 default is kept anyway since it costs nothing and remains
correct either way — see HANDOFF.md's "MLX MXFP4/float16 trap" section for
the full history and the fix.

`benchmark_token_window.py` runs a real token through dense Layer 0 and MoE
Layers 1-9 and can optionally quantize Layer 0's weights first:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_token_window.py \
  --last 9 \
  --quantize-mode affine --quantize-bits 4 --quantize-group-size 64 \
  --quantize-scope mlp \
  --json benchmark_results/bos_layers0-9_q4_layer0_2026-07-27.json
```

`--quantize-mode` defaults to `off`, which is a verified no-op reproducing
the original BF16 `bos_layers0-9_2026-07-27.json` run exactly.
`--quantize-scope mlp` quantizes only `gate_proj`/`up_proj`/`down_proj`;
`--quantize-scope all` also quantizes Layer 0's eight linear attention
projections (q/k/v/g/f_a/f_b/b/o_proj). Layer 0 activations reaching these
matmuls are already float32 (`rms_norm` promotes), so the MXFP4/float16 trap
above does not apply on this path.

`compare_route_divergence.py` compares a baseline run against one or more
quantized runs and reports per-layer output-L2 difference and 16-expert-ID
set overlap:

```bash
.venv312/bin/python k3_probe/compare_route_divergence.py \
  --baseline benchmark_results/bos_layers0-9_quantized_off_2026-07-27.json \
  benchmark_results/bos_layers0-9_q4_layer0_2026-07-27.json \
  benchmark_results/bos_layers0-9_q8_layer0_2026-07-27.json \
  benchmark_results/bos_layers0-9_q4_layer0_all_2026-07-27.json \
  benchmark_results/bos_layers0-9_q8_layer0_all_2026-07-27.json \
  --json benchmark_results/route_divergence_layer0_quant_2026-07-27.json
```

The recorded `chosen_experts` in every run is an unordered top-16 set — NumPy
`argpartition` does not rank beyond the pivot — so this comparison reports
set overlap, not whether the top-1 expert itself changed.

`benchmark_multilayer.run_layer` and `benchmark_token_window.py` now support
`--top-k`, returning `chosen_experts` sorted descending by route weight
(`chosen_experts[0]` is the true top-1-by-weight expert) alongside a
`route_weights` field, so `compare_route_divergence.py` can report a real
top-1 comparison whenever both compared runs carry `route_weights`:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/benchmark_token_window.py \
  --last 9 --top-k 8 \
  --json benchmark_results/bos_layers0-9_topk8_2026-07-27.json

.venv312/bin/python k3_probe/compare_route_divergence.py \
  --baseline benchmark_results/bos_layers0-9_topk16_2026-07-27.json \
  benchmark_results/bos_layers0-9_topk15_2026-07-27.json \
  benchmark_results/bos_layers0-9_topk14_2026-07-27.json \
  benchmark_results/bos_layers0-9_topk12_2026-07-27.json \
  benchmark_results/bos_layers0-9_topk8_2026-07-27.json \
  benchmark_results/bos_layers0-9_topk6_2026-07-27.json \
  benchmark_results/bos_layers0-9_topk4_2026-07-27.json \
  --json benchmark_results/topk_truncation_divergence_2026-07-27.json
```

`--top-k` defaults to 16 (every real-token top-16 argpartition selection,
a true no-op). Below 16, the kept experts' router weights are renormalized
to sum to what the full 16 summed to before the layer is computed with only
those experts.

`analyze_route_concentration.py` quantifies how concentrated that route
weight is, independent of any truncation — top-N weight fractions (N in 2,
4, 6, 8, 12, 14, 15), the tail fractions carried by the single and pair of
lowest-weighted experts, and the normalized entropy of the 16-way weight
distribution, per layer and averaged across a layer range. It requires a run
recorded at `--top-k 16` so every layer's `route_weights` covers the full
selection:

```bash
.venv312/bin/python k3_probe/analyze_route_concentration.py \
  --input benchmark_results/bos_layers0-9_topk16_2026-07-27.json \
  --first-layer 1 --last-layer 9 \
  --json benchmark_results/route_concentration_2026-07-27.json
```

## Full-depth generation and the overnight pipeline

`generate_token.py` runs one input token through the complete decoder --
layers 0-92, the final norm, and the LM head -- and reports whether the
result is a valid full-depth prediction:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/generate_token.py \
  --token-id 163584 --last-layer 92 \
  --json benchmark_results/first_token_full_depth_2026-07-27.json
```

`--token-id` defaults to the official BOS token ID. `--last-layer` defaults
to auto-detecting the deepest layer whose shard is fully downloaded locally;
pass `92` explicitly to require full depth or fail. `--quantize-mode`,
`--quantize-bits`, `--quantize-group-size`, `--quantize-scope`, and `--top-k`
carry the same meaning as in `benchmark_token_window.py` above.

`overnight_pipeline.py` waits for the full 96-shard checkpoint download to
finish, re-verifies every shard with `watch_integrity.scan`, relaunches the
download if shards are missing or corrupt (up to twice), then calls
`generate_token.py` at full depth for the BOS token plus three extra tokens
(1000, 5000, 20000), and writes a plain-text summary:

```bash
.venv312/bin/python k3_probe/overnight_pipeline.py
```

`--dry-run` exercises every phase's logic and reporting (including both the
full-depth and truncated-fallback generation paths) without waiting for a
real download or running real generation -- useful for validating the
pipeline itself before an overnight run. The real run writes its log to
`logs/overnight.log` and its summary to `logs/overnight_summary.txt`.

## Warm inference server

`warm_server.py` loads the 55.54-GiB resident weight set once (123.2 s in the
latest measured run) and then answers experiment requests over a Unix domain
socket, instead of paying the residency-build cost on every process launch.
Start it, then drive it with `warm_client.py`:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_server.py \
  --max-resident-gib 62 --socket $TMPDIR/k3_warm.sock
```

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py ping \
  --socket $TMPDIR/k3_warm.sock

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py generate \
  --token-id 163584 --last-layer 92 --socket $TMPDIR/k3_warm.sock

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py sequence \
  --num-tokens 4 --compact --socket $TMPDIR/k3_warm.sock

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py stats \
  --socket $TMPDIR/k3_warm.sock

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py shutdown \
  --socket $TMPDIR/k3_warm.sock
```

Every response includes `run_index` and `config_run_count`. Requests are
handled strictly one at a time on a single thread, and back-to-back runs of
the same configuration in one server process are NOT directly comparable to
each other — page-cache warmth shifts them — so `config_run_count > 1`
is the client's built-in warning that a timing may be flattered. Comparisons
across configurations should interleave them rather than run each
configuration's repeats back to back.

`sequence` performs genuine incremental decoding with every layer's attention
state threaded across steps. `--compact` omits the per-layer route lists but
does not change inference; on the verified four-step response it reduces JSON
payload size by 88.9% (28,476 to 3,147 bytes).

`warm_client.py generate` also accepts `--prefetch`/`--prefetch-topk` and
`--expert-cache`/`--expert-cache-gib`/`--expert-cache-experts-per-layer`/
`--expert-cache-policy`, which exercise `expert_prefetch.py` and
`expert_cache.py` respectively. **Both have already been measured and found
slower than the unmodified baseline, at every tested configuration, with
bit-identical output** — see `benchmark_results/README.md`, "July 28, 2026:
two negative results — both bit-identical, both slower," for the numbers
(prefetch 1.47x slower at top-16; expert cache 0.94-0.91x at 8/16 GiB). The
flags are left in place because the mechanisms are correct and may be useful
for future experiments, not because either is currently expected to help.
Reproduction, if a new idea specifically motivates rerunning them, is via
`validate_expert_prefetch.py` and `validate_expert_cache.py`:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/validate_expert_prefetch.py \
  --json benchmark_results/expert_prefetch_rerun.json

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/validate_expert_cache.py \
  --json benchmark_results/expert_cache_rerun.json
```

## Remote tensor reads over HTTP Range requests

`remote_safetensor_reader.py` is the network twin of `safetensor_reader.py`:
it fetches individual tensors from Hugging Face via Range requests against
safetensors header offsets instead of a local `pread`, and falls back to
local disk transparently once a shard finishes downloading underneath it. Its
built-in self-test byte-compares remote reads against local reads (single
tensors and a coalesced multi-tensor batch) and reports throughput:

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/remote_safetensor_reader.py \
  --self-test --shard model-00002-of-000096.safetensors \
  --n-sample 5 --n-experts 16
```

`--source-ip` pins the connection to a specific local network interface;
`--n-experts` controls how many experts' tensors (96 tensors total, 6 per
expert) are bundled into the coalescing/throughput check.

## Checkpoint layout, download priority, and integrity

`shard_priority.py` reads the official weight index plus each shard's header
to report, per shard, which layers and component types it holds; a
recommended fetch order that front-loads embedding/final-norm/LM-head then
layers in ascending order; and, for every layer K, the shard set needed for a
forward pass through layers 0..K:

```bash
.venv312/bin/python k3_probe/shard_priority.py \
  --headers $TMPDIR/k3-headers \
  --out benchmark_results/shard_priority_2026-07-27.json
```

`watch_integrity.py` incrementally verifies shards as the live download
completes them -- byte-size, header-parse, data-region, and tensor-count
checks plus a small spot-check read -- without ever reading a growing file's
tail or a whole multi-gigabyte shard, so it is safe to run alongside an
active `download_shards.py`:

```bash
.venv312/bin/python k3_probe/watch_integrity.py \
  --headers $TMPDIR/k3-headers \
  --out benchmark_results/integrity_status_2026-07-27.json
```

Add `--watch --interval 120` to poll every 120 seconds and print only
newly-completed or newly-corrupt shards on each pass.

`download_shards.py` is the resumable parallel downloader in active use --
per-file HTTP range resume, retry/backoff, a free-space guard, and
`--source-ip` to pin the network interface:

```bash
.venv312/bin/python k3_probe/download_shards.py \
  --workers 12 --min-free-gib 50
```

`download_chunked.py` is an unvalidated draft alternative (many concurrent
range requests per file instead of one stream per file). It is **UNTESTED
and must not be run at the same time as `download_shards.py`** against the
same files -- it preallocates each target file to full size immediately,
which `download_shards.py` would misread as an already-complete file.
