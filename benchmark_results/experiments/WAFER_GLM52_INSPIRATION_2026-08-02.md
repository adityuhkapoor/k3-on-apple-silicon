# Wafer GLM5.2/AMD inspiration screen

Source: <https://www.wafer.ai/blog/glm52-amd>

## Transferable ideas

Wafer's large single-stream gain came primarily from enabling speculative
decode and fixing framework support around it. Their other changes were
hardware/framework-specific: MXFP4 quantization, FP8 KV cache, ROCm all-reduce
fusion, TP/DP reshaping, and tuned AMD MoE kernel heuristics.

For this project, the exact-safe analogue is an external drafter plus K3-owned
verification. FP8 KV cache and re-quantizing non-expert BF16 weights are not
lossless under our protected-observable contract. ROCm/TP/DP changes do not
apply to one Apple GPU. K3 also has no internal MTP head (`num_nextn_predict_layers=0`).

## Experiment

The pinned Qwen3-0.6B drafter was connected to the exact coalesced-router
verifier. Target token IDs matched exactly, but zero draft tokens were accepted
on the tested France context. End-to-end rate fell from 0.3191 to 0.1644 tok/s
with proposal latency included. The candidate is rejected and remains
default-off; see `qwen06b_coalesced_speculative_france_debug_2026-08-02.json`.

Conclusion: Wafer confirms that a high-acceptance, same-vocabulary drafter is
the highest-upside next direction, but their quantization/cache settings cannot
be imported as lossless optimizations on this M5 path.
