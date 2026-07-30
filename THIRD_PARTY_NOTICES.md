# Third-party notices

This project is original code written against several third-party
dependencies and one third-party model. It vendors none of them. This file
is provided for convenience and is not legal advice — always check each
project's own license file for exact, current terms before relying on this
summary.

## Kimi K3 model (weights and architecture) — NOT included in this repository

- Publisher: Moonshot AI.
- Source: https://huggingface.co/moonshotai/Kimi-K3
- License: Moonshot AI's Kimi K3 License. An authoritative copy retrieved
  from Moonshot AI's official repository is included at
  [`third_party/KIMI_K3_LICENSE.txt`](third_party/KIMI_K3_LICENSE.txt).
- **This repository does not include Kimi K3 weights.** Anyone downloading
  or using the checkpoint must read and comply with Moonshot AI's current
  license published alongside the weights. The bundled copy is provided for
  attribution and release auditing; the upstream license remains authoritative.
- This project's original code (the inference harness, benchmarking
  tooling, and native extension in this repository) is independent research
  and is licensed separately under [LICENSE](LICENSE) (MIT). It is not
  affiliated with, endorsed by, or sponsored by Moonshot AI.

## Software dependencies

| Project | Role here | Typical license | Source |
|---|---|---|---|
| MLX | Array/ML framework; GPU (Metal) compute | MIT | https://github.com/ml-explore/mlx |
| nanobind | C++/Python bindings for the native extension | BSD-3-Clause | https://github.com/wjakob/nanobind |
| NumPy | Numerical arrays, reference computation | BSD-3-Clause | https://github.com/numpy/numpy |
| safetensors | Reading the checkpoint's tensor format | Apache-2.0 | https://github.com/huggingface/safetensors |
| huggingface_hub | Checkpoint metadata/URL resolution | Apache-2.0 | https://github.com/huggingface/huggingface_hub |
| requests | HTTP downloads and range reads | Apache-2.0 | https://github.com/psf/requests |
| tiktoken | Tokenization | MIT | https://github.com/openai/tiktoken |
| pytest | Test runner | MIT | https://github.com/pytest-dev/pytest |

None of these projects are vendored in this repository; they are installed
as ordinary dependencies (see `k3_probe/requirements.txt`) and remain under
their own respective licenses and copyright holders. Confirm exact license
text against each project's own repository, since license files are the
authoritative source and this table may lag upstream changes.

## Research references

`research/moe_optimization_arxiv_2026-07.md` and inline citations in
`benchmark_results/` (e.g. to arXiv:2502.12224 for expert-prefetch
prediction-accuracy comparison) reference third-party published research for
context. No text from those papers is reproduced here beyond ordinary
citation.

The layer-major verification experiment was conceptually informed by the
public [Deltafin](https://github.com/gavamedia/deltafin) K3 implementation
and by speculative-decoding research
([arXiv:2211.17192](https://arxiv.org/abs/2211.17192),
[arXiv:2302.01318](https://arxiv.org/abs/2302.01318)). The implementation in
this repository is independent and vendors no Deltafin code.
