# Recent MoE optimization literature for Kimi K3 on a 128 GB Mac

Reviewed July 27, 2026. Links point to primary arXiv papers.

## Executive conclusion

The literature supports a three-tier K3 design:

1. A protected resident tier for super-experts and consistently hot experts.
2. A predictive cache for experts likely to appear soon.
3. An SSD tier with asynchronous exact-offset reads and optional compact
   fallbacks for misses.

Pruning may eventually reduce the official checkpoint by hundreds of
gigabytes, but it should not be our first optimization. We first need real K3
router and activation traces. Frequency-only pruning is specifically unsafe.

## Papers and relevance

| Paper | Main result | Relevance to K3-on-Mac | Immediate action |
|---|---|---|---|
| [REAP the Experts](https://arxiv.org/abs/2510.13999) | Router-weighted activation-norm pruning beats merging on generative tasks; reports near-lossless code results for Kimi-K2 and Qwen3-Coder after 50% expert pruning. | Extremely promising. A 50% routed-expert reduction would save roughly 723 GB of K3 storage. K3 itself was not evaluated. | Add router-weight × output-norm statistics to traces. Do not prune yet. |
| [MoNE](https://arxiv.org/abs/2507.00390) | Replaces low-use, low-output-variance experts with lightweight “novices”; Qwen2-57B loses only 0.14 average zero-shot points at 25% pruning. | Better failure behavior than deleting an expert: an SSD miss or removed expert could use a compact approximation. | Investigate per-expert constant or low-rank fallback representations. |
| [HC-SMoE](https://arxiv.org/abs/2410.08589) | Hierarchically clusters experts by output similarity and merges clusters without retraining. | Likely the “hierarchical” paper remembered by the user. This is hierarchical clustering, not hierarchical routing. Merging packed MXFP4 weights requires decode/merge/requantize and may damage fine routing. | Use output similarity for cache co-location first; defer destructive merging. |
| [Unveiling Super Experts](https://arxiv.org/abs/2507.23279) | A tiny number of rare experts can be essential; removing only 3 of 6,144 collapsed Qwen3-30B-A3B output. Importance is tied to extreme down-projection activations, not merely frequency. | Critical warning against “delete cold experts.” Rare experts may need permanent protection. | Track activation maxima/outliers and create a never-evict set. |
| [MoE-Infinity](https://arxiv.org/abs/2401.14361) | Batch-one decoding has sparse expert reuse; trace-guided caching yields reported 3.1–16.7× latency improvements on personal machines. | Very close to our operating regime. | Replace the toy LRU trace with real per-request traces and reuse-distance analysis. |
| [FlashMoE](https://arxiv.org/abs/2601.17063) | SSD-backed expert inference with a learned recency/frequency cache; up to 51% hit-rate gain over LRU/LFU and 2.6× system speedup. | Most directly aligned with our SSD-backed design. | Implement adaptive recency + frequency scoring before a heavier neural predictor. |
| [Fate](https://arxiv.org/abs/2502.12224) | Adjacent-layer gate inputs predict experts with no separate GPU predictor; shallow-favoring cache reportedly reaches 99% hit rate on tested models. | Cross-layer prefetch could hide SSD reads behind KDA/MLA and earlier MoE compute. K3 must be measured independently. | Log layer-L hidden vectors and layer-(L+1) expert choices; train/test a small predictor offline. |
| [ExpertFlow](https://arxiv.org/abs/2410.17954) | Predicts the full routing path in one transformer pass, schedules similar tokens, and reports up to 10× throughput improvement. | Full-path prediction is attractive, but its predictor and batching assumptions may cost too much at batch one. | Treat as a later option after simple cross-layer predictors. |
| [PreScope/LayerScope](https://arxiv.org/abs/2509.23638) | Layer-aware prediction, global cross-layer scheduling, and asynchronous I/O; reports 74.6% lower latency. | The global scheduler matches our need to prioritize SSD requests across upcoming layers. | Build an asynchronous request queue with deadlines measured in layer compute time. |
| [Speculating Experts](https://arxiv.org/abs/2603.19289) | Uses current internal representations to predict future experts; reports up to 14% TPOT reduction and sometimes executes predicted experts even when the router disagrees. | Prefetch prediction is useful. Executing a wrong expert changes K3 and should remain experimental. | Prefetch speculatively, but retain exact-router execution initially. |
| [HOBBIT](https://arxiv.org/abs/2411.01433) | Uses lower precision for less-critical cache misses plus token/layer/sequence-level cache policies; reports up to 9.93× over offloading baselines. | K3 experts are already MXFP4, so ordinary mixed precision offers less room. A 2-bit or novice fallback may still help. | Combine its policy hierarchy with MoNE-like fallbacks, not generic 4-bit conversion. |
| [DynaExq](https://arxiv.org/abs/2511.15015) | Maintains hot experts at high precision and cold experts at low precision under a hard memory budget; up to 2.73× throughput over offload/prefetch baselines. | The hot/cold control loop is valuable, but K3’s official experts already start at four bits. | Reuse online hotness promotion/demotion logic for residency, not necessarily precision. |
| [MxMoE](https://arxiv.org/abs/2505.05799) | Sensitivity- and frequency-aware mixed precision plus mixed-precision GroupGEMM; up to 3.4× over full precision. | Its fused heterogeneous-expert execution is relevant if we create compact novice experts. | Keep as a kernel-design reference. |
| [EAQuant](https://arxiv.org/abs/2506.13329) | Preserves routing consistency during quantization and balances calibration of rarely selected experts. | Highly relevant when quantizing K3’s 106.5 GiB BF16 non-expert portion: small router errors can change all subsequent SSD requests. | Make router-choice agreement a mandatory quantization metric. |

## What this changes for the project

### 1. Do not equate “cold” with “useless”

Simple frequency pruning can remove rare super-experts and catastrophically
damage the model. Every trace should record:

- selection frequency;
- router weight;
- routed expert output norm;
- maximum down-projection activation;
- contribution norm after multiplying by route weight;
- co-activation with other experts.

REAP uses the middle three kinds of information more effectively than frequency
alone. Super-expert detection needs outlier statistics.

### 2. Cache before pruning

Caching is reversible and preserves the official model. Pruning and merging
change it. The recommended order is:

1. exact routing traces;
2. adaptive cache and prefetch;
3. identify protected super-experts;
4. test novice fallbacks;
5. only then test pruning on evaluation workloads.

### 3. A 50% prune would be transformative, if K3 tolerates it

Routed experts occupy about 1.446 TB of the checkpoint. A 50% reduction would
save roughly 723 GB and make the whole transformed model much easier to store.
REAP’s Kimi-K2 result makes this a serious research direction, not wishful
thinking. It is not evidence that K3 will behave identically.

### 4. Hierarchy is useful even without changing K3’s router

We can introduce a systems hierarchy while leaving model semantics intact:

- Tier 0: never-evict super/hot experts in unified memory.
- Tier 1: adaptive expert cache in unified memory.
- Tier 2: read-ahead staging buffers.
- Tier 3: exact packed experts on SSD.
- Optional fallback: compact novice approximation, used only in an explicitly
  approximate mode.

Hierarchical clustering can also place similar or commonly co-activated experts
near each other in a transformed storage layout, reducing scattered I/O,
without merging their weights.

## Recommended next experiment

Acquire enough consecutive layers for meaningful traces, then collect at least
10,000 routed token-layer events over coding, prose, math, and tool-use prompts.
For every cache size, compare:

- LRU;
- LFU;
- recency-frequency hybrid;
- contribution-aware cache;
- protected-super-expert + adaptive cache;
- oracle Belady cache as the upper bound;
- one-layer and multi-layer-ahead prefetch accuracy.

Report hit rate, bytes read per token, late-prefetch rate, wasted-prefetch
bytes, and estimated token latency. This experiment will tell us whether
storage-backed exact K3 is fast enough before any irreversible model surgery.
