# Security policy

## Scope

This repository contains local research/benchmarking tooling: a Python
inference harness, a small native (C++/nanobind) MLX extension that performs
direct file reads (`pread`) into MLX-owned memory, and benchmark
fixtures/results. It is designed to run entirely locally against a
checkpoint the user has downloaded themselves; it does not run a network
service by default, except for:

- `k3_probe/warm_server.py`, which listens on a **Unix domain socket** (not
  a network port) for local inter-process use by `warm_client.py`. It is not
  designed to be exposed to a network and performs no authentication.
- `k3_probe/download_shards.py`, `k3_probe/remote_safetensor_reader.py`, and
  `k3_probe/shard_priority.py`, which make outbound HTTPS requests to
  Hugging Face to download or range-read the official checkpoint.

Treat all of these as developer tooling, not hardened services. Do not
expose `warm_server.py`'s socket, or any wrapper around it, to untrusted
processes or users.

## Reporting a vulnerability

If you find a security issue in this project (for example: a path-handling
bug that could write outside the intended cache directory, an unsafe
deserialization of downloaded/cached data, or a memory-safety issue in the
native extension), please open a GitHub issue on this repository with:

- A description of the issue and its potential impact.
- Steps to reproduce, or a minimal example.
- The affected file(s) and, if applicable, commit/version.

For anything you believe should not be discussed in public before a fix is
available, note that in the issue and a maintainer will follow up on how to
share details privately.

## Handling of secrets and credentials

This project does not require or store API keys, tokens, or credentials.
Downloading the checkpoint via `k3_probe/download_shards.py` uses
unauthenticated Hugging Face HTTP range requests as of this writing; if your
own setup requires authentication (e.g. `HF_TOKEN`), do not commit it to
this repository or to any fork — use environment variables or your shell's
credential store.

## Model weights are not included

This repository does not vendor Kimi K3 model weights. Obtaining and using
those weights is subject to Moonshot AI's own license and any security
considerations they document separately — see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
