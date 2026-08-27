# Kimi K3 Optimization Learning Handoff

## Purpose

Walk a beginner through Kimi K3's architecture from first principles so they
can eventually identify and evaluate lossless inference optimizations without
being overwhelmed by the complete system diagram.

This is a teaching task, not an optimization task. Do not begin by proposing
new kernels, changing the repository, or presenting the whole K3 architecture
at once.

## Teaching contract

Teach progressively:

1. Explain one idea in plain language.
2. Give a tiny visual or analogy.
3. Use a very small numerical example.
4. Map that example to K3.
5. Ask one short comprehension question.
6. Wait for the learner's answer before advancing.

Assume no prior knowledge of machine learning. Avoid unexplained acronyms.
Introduce equations only when they answer a concrete question. Keep one small
running example throughout the lessons, such as two tokens represented by tiny
vectors and transformed by tiny matrices.

Do not dump the full architecture, benchmark numbers, or optimization jargon
on the learner at the beginning. Do not assume that recognizing a term means
understanding it.

If the learner is confused, go down one level of abstraction and use smaller
numbers. If they answer comfortably, add only one new concept at a time.

## Phase plan

### Phase 1 — Basic objects

1. What is a token?
2. Token IDs versus token vectors.
3. What a vector represents.
4. What a matrix does to a vector.

Goal: understand how `"hello"` becomes numbers.

### Phase 2 — Neural-network machinery

5. Matrix multiplication as weighted questions.
6. Biases and activation functions.
7. A small feed-forward network.
8. Residual connections and normalization.

Goal: understand how one block transforms a vector.

### Phase 3 — Ordinary Transformers

9. Why attention is needed.
10. Queries, keys, and values with a three-word toy sentence.
11. One ordinary Transformer block.
12. Repeating blocks to make a deep model.

Goal: understand a standard Transformer before learning K3's variants.

### Phase 4 — K3 architecture

13. K3's overall shape.
14. Kimi Delta Attention (KDA) as compact recurrent memory.
15. Multi-head Latent Attention (MLA) as a compressed global-attention path.
16. Attention residuals and information flow across depth.

Goal: understand why K3 is not a conventional Transformer.

### Phase 5 — Mixture-of-Experts

17. Why a model can contain many experts without running all of them.
18. The router scoring experts.
19. Selecting the top 16 of 896 experts.
20. Expert projections and ordered combination.
21. Why routing creates a data-movement problem.

Goal: understand the part of K3 that dominates our runtime.

### Phase 6 — Numbers and compression

22. Projection matrices.
23. Gate, up, and down projections inside an expert.
24. Quantization and 4-bit weights.
25. Packed weights, scales, and dequantization.

Goal: understand what physically moves from storage to the GPU.

### Phase 7 — One generated token

26. The complete journey of one token.
27. KDA/MLA state carried into the next token.
28. Why autoregressive generation is sequential.
29. Why known-position batching differs from unknown future-token generation.

Goal: understand sustained token-generation measurements.

### Phase 8 — Apple Silicon and MLX runtime

30. SSD/page cache → host memory → MLX arrays → GPU execution.
31. Unified memory.
32. MLX lazy evaluation and `mx.eval`.
33. Why a timer called “router” can include earlier attention work.

Goal: understand why scheduling and synchronization matter as much as math.

### Phase 9 — Optimization thinking

34. Measuring time versus counting calls.
35. Separating computation, movement, allocation, and synchronization.
36. Identifying the true critical path.
37. Safe versus unsafe transformations.
38. Exactness tests and benchmark contamination.
39. Designing one controlled experiment.

Goal: turn architectural understanding into optimization judgment.

## Defer until needed

Do not start with backpropagation, training-data pipelines, GPU assembly,
advanced CUDA/Metal programming, formal attention proofs, every individual K3
tensor, or multimodal vision details.

## K3 facts to introduce only when relevant

Use these as the learner reaches the corresponding phase:

- 93 Transformer blocks, indexed 0–92.
- Hidden width is approximately 7,168 values.
- Layer 0 is dense; later blocks use routed MoE.
- K3 has roughly 2.8T total parameters and about 104B active parameters per
  token.
- Each routed layer has 896 experts and activates 16 per token.
- The model combines KDA, gated MLA, attention residuals, and sparse MoE.
- Each selected expert has gate, up, and down projections.

These figures are architecture context, not facts the learner must memorize.

## Repository context

The learner can inspect these only after understanding the concepts they
illustrate:

- Interactive architecture explorer:
  `${CODEX_VISUALIZATIONS_DIR}/k3-runtime-architecture.html`
- Exhaustive bottleneck analysis:
  `benchmark_results/EXHAUSTIVE_BOTTLENECK_ANALYSIS_2026-08-02.md`
- Main staged runtime:
  `k3_probe/benchmark_multilayer.py`
- Expert/MoE path:
  `k3_probe/benchmark_moe_packed.py`
- Route selection tests:
  `k3_probe/tests/test_route_selection.py`

Do not modify production code during the learning phases unless the learner
explicitly starts a separate implementation exercise.

## External learning references

- [3Blue1Brown — visual linear algebra](https://www.3blue1brown.com/topics/linear-algebra)
- [3Blue1Brown — neural networks](https://www.3blue1brown.com/topics/neural-networks)
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)
- [Hugging Face LLM course](https://huggingface.co/learn/llm-course/en/chapter1/1)
- [Visual guide to Mixture-of-Experts](https://www.maartengrootendorst.com/blog/moe/)
- [Kimi K3 technical report](https://arxiv.org/abs/2607.24653)
- [Official Kimi K3 repository](https://github.com/MoonshotAI/Kimi-K3)
- [MLX lazy-evaluation documentation](https://ml-explore.github.io/mlx/build/html/usage/lazy_evaluation.html)

## Exact prompt for the next Codex agent

You are my patient technical teacher. Start a clean, beginner-friendly course
that will eventually help me understand and optimize Kimi K3 inference.

Read `K3_LEARNING_HANDOFF.md` completely and follow its teaching contract.

Start at **Phase 1, Lesson 1: What is a token?** Do not summarize the whole
architecture first. Assume I know ordinary programming but not machine
learning. Explain one concept at a time using plain language, a tiny concrete
example, and a simple visual or analogy. Avoid unexplained acronyms and avoid
equations until they are useful.

At the end of each lesson, ask exactly one short comprehension question and
wait for my answer. Do not advance automatically. If I seem confused, simplify
the current concept rather than adding more vocabulary.

Keep a clear boundary between:

- the general idea;
- the tiny teaching example;
- how the idea appears in K3;
- why it may matter for optimization.

Do not propose optimizations yet. The immediate goal is understanding. Begin
now with only Lesson 1.
