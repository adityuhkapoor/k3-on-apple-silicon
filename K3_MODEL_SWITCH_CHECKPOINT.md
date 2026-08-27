# K3 model-switch checkpoint

This checkpoint preserves the research state before any local K3 checkpoint
files are removed.

## Repository state

- Private research repository: `adityuhkapoor/kimi-k3-mac-optimization`
- Public sanitized repository: `adityuhkapoor/k3-on-apple-silicon`
- Current local branch: `main`, four commits ahead of the configured private
  remote at the time of inspection.
- Model weights are intentionally excluded by `.gitignore`; this document and
  the benchmark/source tree are the portable progress record.

## K3 checkpoint pointer

- Source: `moonshotai/Kimi-K3`
- Local cache: `kimi-k3-probe`
- Verified shard count: 96
- Verified checkpoint size: 1,560,936,091,448 bytes (about 1.420 TiB)
- Checkpoint verification evidence:
  `benchmark_results/checkpoint_self_validation_2026-07-28.json`
- Current representative sustained result: 0.2798 tok/s average over 64
  genuine recurrent tokens; see `benchmark_results/CURRENT_STATE.json`.

The upstream checkpoint remains recoverable from its authoritative source; a
GitHub repository is not a suitable storage location for this 1.4 TiB cache.

## Candidate replacement models

| Candidate | MLX artifact | Approx. weights | Native context | Notes |
|---|---|---:|---:|---|
| Qwen3.8-27B | `mlx-community/Qwen3.8-27B-4bit` | 16.1 GB | 262,144 | Current capability/long-horizon recommendation; Apache-2.0 |
| Uncensored Qwen3.5 | `mlx-community/Huihui-Qwen3.5-27B-Claude-4.6-Opus-abliterated-4bit` | 16.1 GB | 262,144 | Third-party refusal-removal derivative; review outputs and provenance |
| GLM-5.2 | `mlx-community/GLM-5.2-4bit` | 418.3 GB | 1,048,576 | Does not fit comfortably on this 128-GB machine |

No K3 files should be removed until the repository progress is committed and
the GitHub remote accepts the backup. GitHub authentication was unavailable
at the time of this checkpoint.
