# Reproducing

## Requirements

- macOS on Apple Silicon with enough unified memory to hold the resident
  weight set (measured 55.5 GiB resident, ~59.2 GiB peak; 128 GiB is the
  design target). MLX's GPU backend is Metal-only.
- Python 3.12 required (tested: 3.12.13). See `k3_probe/requirements.txt` and
  [METHODOLOGY.md](METHODOLOGY.md), "Environment migration," for why both a
  3.12 and a legacy 3.9 environment are documented.
- ~1.5 TiB free disk for the full official checkpoint (96 shards), or a
  partial subset for the smaller probes below.
- CMake >=3.27 and a C++20 compiler, only if building the optional native
  extension.

```bash
python3.12 -m venv .venv312
.venv312/bin/pip install -r k3_probe/requirements.txt
```

## Obtaining the checkpoint (not included)

This repository contains no model weights. The official checkpoint is
`moonshotai/Kimi-K3` on Hugging Face — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for its license terms
before downloading or using it.

```bash
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/download_shards.py \
  --workers 12 --min-free-gib 50
```

This resumes safely if interrupted. By default it downloads into
`$HOME/Library/Caches/kimi-k3-probe`; override with the `--cache` /
`--shard` flags most scripts expose, which default to
`Path.home() / "Library/Caches/kimi-k3-probe"`. Verify integrity with:

```bash
.venv312/bin/python k3_probe/watch_integrity.py \
  --headers /tmp/k3-headers --out /tmp/integrity_status.json
```

A full run does not require the vision shards (95–96); text generation needs
94 of the 96 shards (~1,452.9 GiB). See `k3_probe/shard_priority.py` for the
exact per-layer shard dependency table.

## Building the native extension (optional)

`k3_probe/external_expert_ingestion.py` and the direct-grouped-ingestion
candidate path use `native/external_expert_reader/`, a nanobind extension
that reads routed-expert records directly into MLX-owned buffers. Everything
else in `k3_probe/` runs without it (falls back to pure-Python/MLX paths).

```bash
cd native/external_expert_reader
.venv312/bin/pip install -e .
```

This uses MLX's own CMake integration (`python -m mlx --cmake-dir`) and
nanobind's (`python -m nanobind --cmake_dir`); both come from the `mlx` and
`nanobind` packages already installed via `requirements.txt` plus
`pip install nanobind` if building standalone. `setup.py` invokes
`mlx.extension.CMakeBuild`.

## Running the harness

Most scripts accept `PYTHONPATH=k3_probe` and read/write JSON results under
`benchmark_results/`. Representative examples (see `k3_probe/README.md` for
the complete list with flags):

```bash
# Single full-depth token from the official BOS token ID
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/generate_token.py \
  --token-id 163584 --last-layer 92 --json /tmp/first_token.json

# Warm inference server (loads resident weights once, then serves over a
# Unix domain socket)
PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_server.py \
  --max-resident-gib 62 --socket /tmp/k3_warm.sock

PYTHONPATH=k3_probe .venv312/bin/python k3_probe/warm_client.py sequence \
  --num-tokens 4 --compact --socket /tmp/k3_warm.sock
```

Full-depth runs require the complete checkpoint on disk. Several scripts
(`benchmark_layer1_packed.py`, `benchmark_multilayer.py`, etc.) work with
only the first few shards for faster iteration.

## Running tests

```bash
cd k3_probe
PYTHONPATH=. ../.venv312/bin/python -m pytest
```

Most unit tests run with no checkpoint present. Tests that need real
checkpoint shards (paths under `$HOME/Library/Caches/kimi-k3-probe`, e.g.
`tests/test_safetensor_reader.py`, `tests/test_external_expert_reader.py`)
skip automatically when that shard is absent — they are written to become
more thorough automatically once real weights are available, not to fail
without them. `tests/experiments/` covers the optimization-experiment
harness itself (candidate registry, correctness gating, capture/replay)
independent of any checkpoint.

## Reproducibility constraints

- Warm-server timing comparisons must **interleave** configurations rather
  than run each configuration's repeats back-to-back — OS page-cache
  warmth measurably shifts results within one process. Compare
  `run_index`/`config_run_count` in `warm_client.py` output to check this.
- Recorded absolute timings are specific to the M5 Max / 128 GiB machine and
  checkpoint-volume throughput (~300 GiB free, ~100 MiB/s sustained download
  in the recorded runs) they were measured on; speedup *ratios* between
  configurations measured back-to-back or interleaved on the same machine
  are the portable signal, not absolute seconds/token on different
  hardware.
- `direct_grouped_expert_ingestion` defaults to `false` in production
  configuration even though every measured case is exact — opt in
  explicitly to reproduce the 2026-07-30 sustained-throughput headline.
