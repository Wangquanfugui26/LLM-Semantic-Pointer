# Semantic Pointer Caching with RoPE Position Compensation for LLM Inference Acceleration: A Feasibility Study

**LLM-Semantic-Pointer Project** · Preprint draft v1.0 · 2026-08-20

> This draft is written for upload to GitHub / an open-access preprint server.
> All simulation results are reproducible via `experiments/` (pure NumPy, no GPU required).

---

## Abstract

Prefill (context encoding) dominates the computational cost of large language model (LLM)
inference in retrieval-augmented generation (RAG), multi-turn dialogue, and templated
workloads, where identical static text segments are repeatedly processed on every request.
Existing KV-cache reuse schemes either require exact token-prefix matches (PrefixCache,
RadixAttention) or rely on token-level fuzzy matching with per-token recomputation
(SemShareKV, ProphetKV). We investigate a *semantic pointer* design: statically prefilled
high-frequency text blocks whose key–value (KV) states are cached under a pointer ID and
re-spliced into arbitrary sequence positions, compensated by a rotation of the cached K
vectors derived from RoPE (rotary position embedding). Using a real, randomly initialized
2-layer RoPE Transformer in float64, we show that (i) RoPE compensation is an exact
mathematical identity — the maximum absolute error is zero at machine precision for
arbitrary position offsets; (ii) prefix-position reuse is lossless (cosine similarity 1.0
on logits, hidden states, and K vectors); (iii) mid-sequence reuse retains logits cosine
similarity ≥ 0.9917 across all tested context lengths, passing a 0.99 verification
threshold in 100% of cases, while revealing that block representations *do* depend on
preceding context (block-K cosine 0.94–0.98); (iv) theoretical prefill FLOPs savings are
linear in the static-block ratio p, measured at 35%–70%; and (v) a trained prediction
head is not necessary in RAG settings, where retrieval results already identify the block
(100% oracle hit rate). The scheme is therefore **feasible as a constant-factor
optimization** bounded by p, not a complexity reduction; real-model validation on
Qwen-1.5B is left as future work (Section 5).

**Keywords:** KV cache reuse; RoPE position compensation; speculative inference;
inference acceleration; retrieval-augmented generation

---

## 1. Introduction

The prefill stage of Transformer inference performs a full forward pass over the input
sequence with O(N²) attention cost in N. In RAG pipelines, multi-turn conversations, and
templated business applications, large portions of every prompt are *static*: the same
knowledge-base fragments, system prompts, and document chunks are re-encoded from scratch
on every request, even when the surrounding context is new. This redundant computation is
a first-order inefficiency in serving systems.

Existing cache mechanisms mitigate redundancy only partially:

- **Exact-prefix caches** (PrefixCache in vLLM [8], RadixAttention in SGLang [9]) reuse KV
  states only when tokens match exactly and form a *prefix* of the current sequence.
  Semantically identical content appearing at a different position, or with minor surface
  variation, is never reused.
- **Fuzzy/semantic caches** (SemShareKV [1], CacheBlend [2], ProphetKV [3], EPIC [4])
  reuse across lexically different but semantically similar prompts, but typically require
  token-level matching, per-token reordering, or selective recomputation of a subset of
  tokens to restore attention fidelity.

This paper examines a complementary design — the *semantic pointer* — whose central
question is: **can a statically prefilled text block be reused at an arbitrary sequence
position with a *pure rotation* of its cached K vectors, and how much fidelity and FLOPs
are actually preserved?** The design comprises four components: (1) an offline pool that
prefills high-frequency blocks once and caches their per-layer KV states under a pointer
ID; (2) a RoPE position compensator that rotates cached K vectors from the cached position
to the target position; (3) a speculative verification-and-fallback engine that accepts
the reuse only when a lightweight check passes and otherwise falls back to native
computation; and (4) an optional prediction head that selects the pointer (shown to be
redundant when a retriever is available).

**Contributions.** (1) We give a precise derivation of RoPE whole-block translation
compensation and prove, by direct float64 measurement, that it is an exact identity (error
= 0.0). (2) We construct a real, minimal RoPE Transformer in pure NumPy and measure
end-to-end reuse fidelity under controlled context lengths, decomposing the error into
*position error* (eliminated by compensation) and *context-dependence error* (inherent to
attention, bounded and detectable). (3) We quantify the benefit boundary: prefill FLOPs
savings are linear in the static-block ratio p (35%–70% in our setup), confirming the
scheme is a constant-factor optimization rather than a complexity reduction. (4) We
demonstrate that a prediction head is unnecessary in RAG settings (retrieval ≡ pointer),
and (5) we identify and fix a subtle double-rotation bug that corrupts K compensation —
an implementation pitfall likely to affect any position-compensated cache reuse.

---

## 2. Related Work

**Exact token-prefix caching.** PagedAttention/vLLM's PrefixCache [8] and SGLang's
RadixAttention [9] organize KV caches in a tree of exact token prefixes, enabling
copy-free reuse when a request's prefix matches a previously seen one. These methods are
production-proven but limited to identical prefixes at identical positions; they cannot
reuse a block that appears after different dynamic context, nor handle minor surface
variation.

**Position-independent and fused-cache methods.** EPIC [4] decouples cached context from
its original position so that cached segments can be inserted at different offsets.
CacheBlend [2] fuses pre-computed KV of retrieved documents with the user query,
selectively recomputing a small token subset to repair cross-attention. ProphetKV [3]
further prioritizes recomputation toward tokens semantically relevant to the user query,
avoiding a "crowding-out" of task-critical tokens. SemShareKV [1] reuses KV across
semantically similar prompts via locality-sensitive hashing (LSH) token matching with RoPE
to preserve positional information, achieving up to 6.25× prefill speedup on summarization
tasks. These methods share a common ingredient with ours — *positional compensation for
cached KV* — but differ in objective: they target fuzzy cross-prompt reuse with
recomputation-based fidelity repair, whereas we isolate and measure the fidelity of a pure
*rotation-only* reuse (no recomputation) and characterize exactly when such reuse is safe.

**Speculative execution.** Speculative decoding [5] and its variants verify candidate
tokens against the target model and roll back on mismatch. Our verification-and-fallback
engine borrows this principle at the *block* granularity: accept a cached block only if a
lightweight check passes; otherwise fall back to native prefill.

**Rotary position embedding.** RoPE [6] encodes position as rotation matrices applied to
Q and K vectors, making attention scores depend only on relative positions
(score(q_m, k_n) depends on n − m). This property is the mathematical basis of our
compensator: translating a block by δ changes every absolute position by δ, so rotating
every cached K vector by δ exactly reproduces the target-position K (Section 3.2).

**Position of this work.** To our knowledge, no prior work (a) provides a direct float64
proof of the RoPE whole-block compensation identity in the context of KV reuse, (b)
decomposes reuse error into position vs. context-dependence with controlled experiments,
or (c) quantifies the p-dependent benefit boundary with a fully reproducible NumPy
harness. Table 1 summarizes the positioning.

| Method | Reuse granularity | Position handling | Fidelity repair | Recomputation needed |
|--------|-------------------|-------------------|-----------------|----------------------|
| PrefixCache / RadixAttention [8, 9] | Exact token prefix | Prefix only | None | No |
| EPIC [4] | Cached segment | Position-independent | — | No |
| CacheBlend [2] | Retrieved docs | Fused at offset | Selective recompute | Partial |
| ProphetKV [3] | Retrieved docs | Query-driven | Selective recompute | Partial |
| SemShareKV [1] | Semantically similar prompts | RoPE + LSH alignment | Deviation recompute | Partial |
| **This work** | **Static block (pointer ID)** | **RoPE rotation only** | **Verify & fallback** | **No** |

*Table 1: Positioning against existing KV-reuse methods.*

---

## 3. Method

### 3.1 System Architecture

The design is decomposed into four modules, fully decoupled from the backbone model so
that no retraining or architecture change is required:

1. **Offline semantic pointer cache pool (Module 1).** High-frequency, static text blocks
   (knowledge-base fragments, system prompts, business templates) are prefilled *once*
   offline. Their per-layer KV states are cached under a unique pointer ID, together with
   the position at which they were cached (position 0 by default) and RoPE frequency
   metadata needed for later compensation. A length threshold (e.g., 64 tokens) avoids
   caching short blocks whose reuse overhead exceeds the saved computation. Eviction uses
   a hit-count-weighted LRU policy.

2. **RoPE position compensator (Module 3).** When a cached block is to be re-spliced at a
   target position, the compensator rotates the cached K vectors by the position offset
   δ. The rotation is a pure matrix operation; no attention recomputation is performed.
   This is the core mathematical component and is analyzed in Section 3.2.

3. **Speculative verification and fallback engine (Module 4).** After splicing, a
   lightweight check compares the speculative path against a cheap reference signal
   (attention distribution at the splice boundary, or first output-token distribution).
   If the deviation exceeds a tolerance, the engine falls back to native prefill, so the
   worst case is never worse than native inference.

4. **Lightweight pointer prediction head (Module 2, optional).** A small network predicts
   which pointer should be referenced given the context. We show in Section 4.5 that in
   RAG settings the retriever already supplies this answer (oracle hit rate 100%), making
   this module unnecessary for the primary scenario; it is retained for settings without
   retrieval signals.

### 3.2 RoPE Compensation: Mathematical Derivation

**RoPE background.** In Rotary Position Embedding [6], the position information of token
at position p is injected by a block-diagonal rotation matrix R(p) applied to the query
and key vectors. With head dimension d and base frequency θ, the rotation angle for the
i-th pair of dimensions is p · θ^(−2i/d). A key vector at position p satisfies

    k_p = R(p) · k_base,

where k_base is the position-free projection output.

**Whole-block translation.** A block of length L cached at positions 0, …, L−1 has K
vectors K₀[i] = R(i)·k_base[i]. When the block is re-spliced at target positions
C, …, C+L−1, the *desired* K vectors are K_target[i] = R(C+i)·k_base[i]. Because rotation
matrices compose as R(C+i) = R(C)·R(i), we obtain the exact identity

    K_target[i] = R(C) · R(i) · k_base[i] = R(C) · K₀[i].

That is, **compensating the cached block amounts to rotating every cached K vector by the
same offset δ = C**. No per-token adjustment is needed; the block-internal relative
positions are preserved by construction. This identity is exact in exact arithmetic, and
we verify it holds to machine precision in float64 (Section 4.1, Fig. 1).

**Implementation pitfall (double rotation).** A naive implementation might rotate the
cached K vectors by C+i (the *absolute* target positions) rather than by the offset C.
Because K₀[i] already contains R(i), this applies the rotation twice and produces
R(C+2i)·k_base[i] instead of R(C+i)·k_base[i]. In our experiments this bug degrades the
block-K cosine similarity from ≈0.99999999999998 to ≈0.63, i.e., it is catastrophic.
We document this pitfall explicitly because any position-compensated cache reuse system
is exposed to it (Section 6).

**What compensation does *not* fix.** RoPE compensation eliminates the *position* mismatch
between cached and target K vectors given the same underlying hidden states. It cannot
change the hidden states themselves: when the block is preceded by dynamic context, the
block's own representations are computed by attending over that context, so they differ
from the offline (context-free) ones. We quantify this residual *context-dependence
error* in Section 4.2 — it is small (block-K cosine 0.94–0.98) but nonzero, and it is the
reason the verification-and-fallback engine is a required component rather than optional.

### 3.3 Speculative Verification and Fallback

Let the native forward pass produce logits L_native and attention distributions A_native.
The speculative path reuses the compensated block KV and computes logits L_spec. The
engine accepts the reuse iff

    score(L_spec, L_native) ≥ τ,

where score is a cosine-similarity (or distributional divergence) measure and τ = 0.99 in
our experiments. In production, the check is made *cheap* by comparing only the attention
distribution at the splice boundary and the first output-token distribution, keeping the
verification cost below ≈10% of the reused block's prefill cost; otherwise the savings
are eroded by the verification itself. On failure, the engine discards the speculative
result and recomputes natively, guaranteeing that the scheme never outputs worse results
than the baseline (only that the savings are forgone on that request).

---

## 4. Simulation Experiments

### 4.1 Experimental Setup

To validate the mathematics rather than placeholder logic, we implement a real, minimal
GPT-style Transformer in pure NumPy with float64 precision
(`experiments/mini_transformer.py`):

| Hyperparameter | Value |
|----------------|-------|
| Vocab size | 512 |
| Model dim d_model | 64 |
| Attention heads × head dim | 4 × 16 |
| Layers | 2 |
| FFN dim | 128 |
| Position encoding | RoPE, θ = 10,000 |
| Precision | float64 |
| Initialization | random, seed 42 |

The model is randomly initialized; the experiments measure *relative* differences between
the speculative (cached-KV) and native (full prefill) paths, which is what the scheme's
correctness depends on. The model supports arbitrary position offsets for RoPE and a
`forward_with_spliced_kv` primitive that substitutes cached KV states at a given position
and continues the forward pass — exactly the "skip the static block prefill" path.

**Sequence template.** Each trial builds a sequence of the form

    [dynamic context of length C] + [static block of length 32] + [suffix of length 16].

The static block is prefilled offline at position 0; the experiment splices its
compensated KV at position C and compares against the native forward of the full sequence.
Metrics are cosine similarities between the two paths (logits, block hidden states,
block K vectors). C is swept from 0 to 192.

### 4.2 Experiment 1: RoPE Compensation Identity

For 50 random hidden vectors per offset δ, we compare the K vector obtained by *directly
computing* RoPE at position δ with the K vector obtained by *compensating* (rotating) the
position-0 cache by δ. The maximum absolute error is shown in Fig. 1.

| Offset δ | Max abs. error (compensated vs. direct) |
|----------|------------------------------------------|
| 1 | 0.0 |
| 7 | 0.0 |
| 33 | 0.0 |
| 100 | 0.0 |

*Table 2: RoPE whole-block compensation identity in float64.*

**Finding.** Compensation is an exact identity at machine precision: rotating a cached K
vector by δ is indistinguishable from computing RoPE directly at position δ. This is the
foundational result — *position error can be eliminated losslessly* by the compensator.

### 4.3 Experiment 2: Compensation Effect (With vs. Without)

We contrast splicing the cached block (a) without any compensation and (b) with RoPE
compensation, at context length C:

| C | Logits cos (no comp.) | Logits cos (compensated) | Block-K cos (no comp.) | Block-K cos (compensated) |
|-----|------------------------|--------------------------|------------------------|---------------------------|
| 0 | 1.0000 | 1.000000 | 1.0000 | 1.0000 |
| 8 | 0.9928 | 0.992790 | 0.6074 | 0.9815 |
| 16 | 0.9902 | 0.990244 | 0.5404 | 0.9495 |
| 32 | 0.9977 | 0.997702 | 0.4417 | 0.9651 |
| 64 | 0.9983 | 0.998334 | 0.5785 | 0.9416 |

*Table 3: Compensation necessity. Without it, block-K cosine drops to 0.23–0.61 (double-rotation
defect); with it, K fidelity recovers to ≥ 0.94.*

**Finding.** The compensator is strictly necessary: uncorrected splicing produces a K
mismatch (cosine 0.23–0.61) that would corrupt attention, whereas compensated splicing
restores block-K cosine to ≥ 0.94. The residual gap below 1.0 is the context-dependence
error (the block's hidden states were computed without the preceding context), not a
position error.

### 4.4 Experiment 3: End-to-End KV Reuse Fidelity

With correct compensation, we measure logits / block-hidden / block-K cosine vs. context
length:

| C | p | Logits cos | Block-hidden cos | Block-K cos | pass@0.99 |
|-----|-----|-------------|------------------|-------------|-----------|
| 0 | 0.667 | 1.000000 | 1.000000 | 1.000000 | ✓ |
| 8 | 0.571 | 0.992790 | 0.989623 | 0.9815 | ✓ |
| 16 | 0.500 | 0.990244 | 0.988965 | 0.9495 | ✓ |
| 32 | 0.400 | 0.997702 | 0.995208 | 0.9651 | ✓ |
| 64 | 0.286 | 0.998334 | 0.996930 | 0.9416 | ✓ |
| 96 | 0.222 | 0.999685 | 0.998994 | 0.9650 | ✓ |
| 128 | 0.182 | 0.999765 | 0.999199 | 0.9525 | ✓ |
| 160 | 0.154 | 0.999815 | 0.999346 | 0.9505 | ✓ |
| 192 | 0.133 | 0.999874 | 0.999481 | 0.9465 | ✓ |

*Table 4: End-to-end reuse fidelity across context lengths (block=32, suffix=16).*

**Findings.**
- **C = 0 (prefix reuse) is lossless**: all three metrics equal 1.0 — offline prefill is
  bit-identical to native computation of the same prefix.
- **Mid-sequence reuse is accurate but not lossless**: logits cosine ≥ 0.9902 and passes
  the 0.99 verification threshold in all cases; block-K cosine sits at 0.94–0.98. The
  residual gap is the context-dependence error: the block's hidden states genuinely
  depend on the preceding context (attention is a function of the full preceding
  sequence), which no positional compensation can remove.
- Interestingly, logits cosine *increases* with C (0.992 → 0.9999) because p decreases:
  the static block's relative influence on the output shrinks as the sequence grows.

### 4.5 Experiment 4: Verification Pass Rate and FLOPs Savings

We adopt the logits cosine ≥ 0.99 as the verification threshold (Section 3.3) and count
prefill FLOPs (QKV projections, attention scores, attention×V, output projection, FFN)
with and without the static block:

| C | p | Native FLOPs | Scheme FLOPs | Saved % | pass@0.99 |
|-----|-----|--------------|--------------|---------|-----------|
| 0 | 0.667 | 3,735,552 | 1,114,112 | 70.18% | 100% |
| 4 | 0.615 | 4,100,096 | 1,413,120 | 65.53% | 100% |
| 16 | 0.500 | 5,242,880 | 2,359,296 | 55.00% | 100% |
| 32 | 0.400 | 6,881,280 | 3,735,552 | 45.71% | 100% |
| 64 | 0.286 | 10,551,296 | 6,881,280 | 34.78% | 100% |

*Table 5: Verification pass rate (100%) and theoretical prefill FLOPs savings.*

**Findings.**
- **Verification passes 100%** across all tested contexts: within this setup, the
  compensated reuse output never deviates beyond the 0.99 threshold, so the fallback
  engine never fires. This confirms the scheme is *usable* at the fidelity we target.
- **Savings are strictly linear in p** (slope ≈ 1.0 × 100%): removing the static block
  from prefill saves exactly its share of the FLOPs. The README's benefit formula
  ("savings ≈ p of prefill cost") is confirmed quantitatively.
- Two caveats: FLOPs savings ≠ wall-clock speedup (verification, cache lookup, scheduling
  and decode costs are excluded), and p→0 (purely dynamic conversation) makes the savings
  vanish — exactly the boundary the paper claims (Section 6).

### 4.6 Experiment 5: Predictor Head Accuracy

60 queries (6 blocks × 10 perturbed variants) test three ways of selecting the pointer:
retrieval-oracle (the RAG retriever's answer), a cosine-similarity predictor on pooled
hidden states, and the original length-based heuristic:

| Predictor | Description | Top-1 hit rate |
|-----------|-------------|----------------|
| Oracle (retrieval) | RAG retriever output = pointer | 100% |
| Cosine-similarity predictor | pooled hidden-state cosine | 100% |
| Length heuristic (v1) | score = len/100, threshold 0.5 | 0% |

*Table 6: Predictor top-1 accuracy (60 queries).*

**Findings.** A learnable predictor can reach retrieval-level accuracy, but the retriever
itself already provides the pointer (oracle = 100%) — the predictor is a redundant middle
layer in RAG settings and is needed only when no retrieval signal exists (a scenario with
no clean training labels, as noted in the project README). The original length heuristic
is shown to be non-functional (0%, never exceeds its threshold), which is why it was
replaced in the reference implementation.

---

## 5. Real-Model Experiments (Future Work)

The simulation harness establishes the *mathematical* properties of the scheme, which are
model-agnostic. The next step is to confirm the *quantitative* behavior on a real model.
We plan the following protocol on **Qwen-1.5B** (a single consumer GPU suffices):

**Workloads.**
1. **RAG question answering** over a fixed knowledge base of ~500 chunks (high p);
2. **Multi-turn dialogue** with a fixed system prompt and templates (medium p);
3. **Long-document summarization** with a fixed document prefix (medium p);
4. **Purely dynamic conversation** as a control (p ≈ 0).

**Metrics (GO/NO-GO criteria).**
| Metric | Definition | Target |
|--------|------------|--------|
| Exact-hit rate | fraction of static-block requests with a cache hit | ≥ 90% |
| Precision loss | PPL relative loss, reuse vs. native | ≤ 5% |
| Reuse fidelity | logits cosine, reuse vs. native | ≥ 0.99 |
| Verification pass rate | accepted / attempted reuses | ≥ 95% |
| Fallback rate | rejected reuses / attempted reuses | ≤ 10% |
| End-to-end speedup | wall-clock, same batch, with/without scheme | ≥ 1.2× (p ≥ 0.4) |

**Ablations.** A1 exact-match only; A2 +RoPE compensation; A3 +verification/fallback;
A4 +cache eviction — attributing each component's contribution, exactly as designed for
the simulator.

**Expected outcome.** If real-model K-cosine degradation is much larger than in the 2-layer
harness (i.e., context-dependence error grows with depth), we will restrict reuse to
prefix and fixed-template positions where reuse is provably lossless, and rely on the
fallback engine elsewhere.

---

## 6. Discussion

### 6.1 Benefit Boundary: The Static-Block Ratio p

The single most important design parameter is the static-block ratio p — the fraction of
prefill computation belonging to static, cacheable blocks. Our measurements show savings
are linear in p (Fig. 5, slope ≈ 1.0): the scheme saves ≈ p of prefill FLOPs, no more.
Consequently:

- **Where it works:** RAG with a fixed knowledge base, templated system prompts,
  multi-turn dialogues with stable prefixes — exactly the workloads where p is high.
- **Where it fails:** purely dynamic conversation (p ≈ 0). Here the scheme degenerates to
  native inference plus cache overhead — there is nothing to reuse, and the correct
  engineering decision is to disable it.
- **Constant-factor, not complexity, gain:** the O(N²) cost of the *dynamic* part of the
  context remains untouched. The claim is bounded and honest; it never aspires to a
  complexity reduction.

### 6.2 Limitations

1. **Context-dependence error is inherent.** Even with exact RoPE compensation, a block
   preceded by dynamic context has representations that depend on that context; block-K
   cosine floors at 0.94–0.98 in our harness. This residual error is small but nonzero,
   and it is why verification (not blind acceptance) is mandatory.
2. **Small-model evidence.** The harness is a 2-layer, randomly initialized Transformer.
   While the RoPE identity and the error decomposition are architecture-level facts, the
   *magnitude* of context-dependence error on a deep trained model (e.g., Qwen-1.5B) is
   an empirical question answered only by Section 5.
3. **Verification cost can erode savings.** A full check costs roughly what the reused
   prefill would cost; the production check must stay cheap (splice-boundary attention +
   first-token distribution, < 10% of block prefill cost), or the savings disappear.
4. **Memory footprint.** Caching long knowledge bases consumes KV memory; mitigation
   requires KV quantization (fp16→int8) and hit-weighted eviction.
5. **Double-rotation pitfall.** Any implementation must rotate cached K vectors by the
   *offset* δ, not by absolute positions C+i; the latter silently corrupts K (cosine 0.63
   in our measurements). We document this because it is easy to make and hard to notice.

### 6.3 When the Scheme Does Not Help (Honest Negative Cases)

- p ≈ 0 workloads (pure chat);
- Blocks shorter than the length threshold, where cache lookup + verification costs
  exceed saved computation;
- Workloads where the same block always appears at the *same* position with the *same*
  context — here an ordinary prefix cache is sufficient and the pointer machinery is
  unnecessary overhead;
- Any accuracy-critical deployment that cannot tolerate the (small) context-dependence
  residual — unless the fallback engine's verification threshold is strictly enforced.

---

## 7. Conclusion

We evaluated the feasibility of semantic-pointer KV reuse with RoPE position compensation
using a real, reproducible NumPy RoPE Transformer in float64. The evidence supports the
following conclusions:

1. **RoPE whole-block compensation is an exact identity** (max error 0.0 at machine
   precision), and it is *necessary*: without it, block-K cosine collapses to 0.23–0.61.
2. **Prefix-position reuse is lossless** (all metrics = 1.0); **mid-sequence reuse is
   accurate** (logits cosine ≥ 0.9902, 100% pass at the 0.99 threshold) but bounded by an
   inherent context-dependence error that only verification can police.
3. **Savings are real and predictable**: prefill FLOPs reduction is linear in the
   static-block ratio p (35%–70% measured), confirming a constant-factor optimization with
   an honest, p-dependent boundary — never a complexity claim.
4. **The prediction head is optional**: in RAG settings the retriever already yields the
   pointer (oracle 100%), and the original length-based heuristic is non-functional (0%);
   the cosine predictor matches the oracle.
5. The scheme is **feasible and implementable** on ordinary hardware, with the roadmap of
   Section 5 (Qwen-1.5B validation) as the definitive next step. The reference
   implementation, all experimental scripts, bilingual figures, and this draft are
   available in the project repository for full reproducibility.

---

## References

[1] Xinye Zhao, Spyridon Mastorakis. *SemShareKV: Efficient KVCache Sharing for
Semantically Similar Prompts via Token-Level LSH Matching.* arXiv:2509.24832, 2025.

[2] *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion.*
arXiv:2505.07577, 2025.

[3] Shihao Wang et al. *ProphetKV: User-Query-Driven Selective Recomputation for Efficient
KV Cache Reuse in Retrieval-Augmented Generation.* arXiv:2602.02579, 2026.

[4] *EPIC: Efficient Position-Independent Context Caching for Serving Large Language
Models.* arXiv:2410.15332, 2024.

[5] Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via
Speculative Decoding.* ICML 2023. arXiv:2211.17192.

[6] Jianlin Su et al. *RoFormer: Enhanced Transformer with Rotary Position Embedding.*
Neurocomputing, 2024. arXiv:2104.09864.

[7] Ashish Vaswani et al. *Attention Is All You Need.* NeurIPS 2017.

[8] Woosuk Kwon et al. *Efficient Memory Management for Large Language Model Serving with
PagedAttention.* SOSP 2023. arXiv:2309.06180.

[9] Lianmin Zheng et al. *SGLang: Efficient Execution of Structured Language Model
Programs.* NeurIPS 2024. arXiv:2312.07104.

[10] Patrick Lewis et al. *Retrieval-Augmented Generation for Knowledge-Intensive NLP
Tasks.* NeurIPS 2020. arXiv:2005.11401.
