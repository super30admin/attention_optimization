# Week 10 — Day 5: Attention Complexity Optimizations

## Goal
Build interview-grade intuition for **why attention is expensive** and how real systems make it fast:
- **Prefill vs decode** cost
- **KV caching** (why it changes complexity)
- **Streaming / incremental attention**
- **FlashAttention intuition** (tiled softmax without materializing full `T×T` scores)

This lab is **offline** and uses NumPy to keep the focus on algorithms and complexity.

## Outcome
By the end you will be able to:
- Explain why naive self-attention is `O(T^2 d)` time and `O(T^2)` memory
- Explain prefill (prompt processing) vs decode (token-by-token generation)
- Implement KV cache for incremental decoding and quantify the savings
- Implement a numerically-stable **tiled attention** forward pass (FlashAttention-style idea)
- Reason about practical bottlenecks (memory bandwidth vs FLOPs)

## How to Start
Open:
- `attnopt_student_lab.ipynb`

Run top-to-bottom.

## Lab Rules
- Offline-only.
- Deterministic RNG.
- No hardcoded outputs.

## Out of Scope
- GPU kernels / CUDA
- Full FlashAttention v2 implementation
- Multi-query attention details

## Dataset + Why
We use synthetic tensors to isolate compute + memory behavior.

---

## Sections / Tasks

### 0 — Stable softmax + reference attention
- Implement stable softmax
- Implement reference attention that materializes the full score matrix

### 1 — Prefill vs decode
- Measure work when computing attention for all tokens at once (prefill)
- Measure work when generating one token at a time (decode)

### 2 — KV cache
- Implement incremental attention using cached `K,V`
- Show complexity reduction vs recomputing attention from scratch each step

### 3 — Tiled attention (FlashAttention intuition)
- Implement tiled score computation
- Use running `m` (max) and `l` (sum-exp) to keep numerical stability
- Avoid materializing full `T×T` scores

### 4 — Correctness checks
- Compare tiled output vs reference output
- Check max error tolerances

---

## Checkpoint Questions
1. Why does KV caching reduce decode from `O(T^2)` to `O(T)` per new token?
2. Why is attention often memory-bound?
3. How does tiled softmax avoid `T×T` storage?
4. Why do we need max-subtraction and running normalization in tiled softmax?

## Interview Angles / Gotchas
- Explain tradeoffs: cache memory grows with sequence length.
- Show that prefill is still `O(T^2)`.
- Correct handling of numerical stability is crucial.

## Submission Expectations
- Completed notebook
- KV cache implemented and validated
- Tiled attention matches reference within tolerance

## Stretch Problems
- Add causal masking to tiled attention.
- Extend to multi-head shapes.
- Implement multi-query attention (shared K/V).
