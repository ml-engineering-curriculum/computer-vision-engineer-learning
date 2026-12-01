# Instruction-Tuned VLM Families — Architecture Comparison

## Why this matters

"VLM" is a crowded category — a dozen families, each with a different image-to-language bridge, a different token budget, and a different training recipe. The staff-altitude choice is not "VLM yes or no"; it is "**which family is the backbone of our visual-chat / grounding / OCR / agent-tool product** for the next 12 months." That decision is cheap to get right and expensive to get wrong — a VLM backbone change retrains your prompts, your fine-tunes, your evaluation harness, and your latency budget.

This chapter names the seven families a CV staff engineer must recognise on reflex, pins the architectural idea each one introduced, and lays out the decision rubric for choosing one as the organisational default.

## The three bridges — how image tokens meet the LLM

Every VLM in this chapter is some combination of:

```
image  →  vision encoder  →  bridge  →  LLM
                  ↑                        ↑
       (CLIP / SigLIP / EVA /          (Vicuna / Llama /
        custom ViT; mod-102 +           Qwen / Gemma;
        chapter 01 of this module)      nlp-engineer track)
```

The **bridge** is the architectural choice that distinguishes the families. Three patterns dominate:

1. **Projector** — a small MLP (or linear layer) that maps every patch feature to the LLM's embedding dimension. All patches become tokens. **LLaVA, LLaVA-NeXT, InternVL, Qwen2-VL, PaliGemma, CogVLM.**
2. **Learned queries / resampler** — a fixed number `K` of learned query vectors cross-attend to the patch grid and emit `K` tokens into the LLM. `K` is typically 32–256. **BLIP-2 (Q-Former), Flamingo (Perceiver Resampler).**
3. **Visual expert / parallel branch** — the LLM's parameters are duplicated into a visual-specialist branch that only activates on image tokens. **CogVLM / CogVLM2.**

Each pattern trades bridge-parameter count against image-token budget against training complexity.

## BLIP-2 — the Q-Former (Li et al., 2023)

[**BLIP-2** (Li et al., ICML 2023, [arXiv:2301.12597](https://arxiv.org/abs/2301.12597))](https://arxiv.org/abs/2301.12597) introduced the **Q-Former** — a small (~100M parameter) Transformer with 32 learned query tokens that cross-attend to a frozen CLIP ViT-g/14 image encoder, trained in two stages:

- **Stage 1** — Q-Former pretraining on image-text data with three losses (image-text contrastive, image-text matching, image-grounded text generation).
- **Stage 2** — plug Q-Former into a frozen LLM (OPT, Flan-T5); train only a linear projection from Q-Former output to LLM input.

The appeal was efficiency: frozen vision encoder + frozen LLM + ~100M trainable parameters trained a usable VLM. The canonical demo of "modular, compute-efficient multimodal pretraining."

**In 2025+ you encounter BLIP-2 as**: a historical-context reference for the resampler idea; an occasional baseline in papers; the ancestor of InstructBLIP, MiniGPT-4, and the broader Q-Former lineage. New products rarely start from BLIP-2 — the projector-based families (LLaVA / Qwen / InternVL) have better open-weights downstream numbers.

## Flamingo — the Perceiver Resampler (Alayrac et al., NeurIPS 2022)

[**Flamingo** (Alayrac et al., NeurIPS 2022, [arXiv:2204.14198](https://arxiv.org/abs/2204.14198))](https://arxiv.org/abs/2204.14198) introduced:

- The **Perceiver Resampler** — same idea as Q-Former, learned queries cross-attending to visual features, but inspired by [Jaegle et al.'s Perceiver IO](https://arxiv.org/abs/2107.14795).
- **Gated cross-attention layers interleaved in a frozen LLM.** Instead of injecting image tokens at the input embedding layer, Flamingo adds cross-attention blocks at every few LLM layers. A learned `tanh` gate (`α = 0` at init) lets training smoothly bring the image modality online without disrupting the frozen LLM.
- **Interleaved image-text training.** Flamingo was explicitly designed for multi-image / interleaved contexts ("here are three photos and three captions; describe the fourth").

Flamingo itself was never open-sourced by DeepMind; the open re-implementation is [**OpenFlamingo** (Awadalla et al., 2023)](https://arxiv.org/abs/2308.01390) and [**IDEFICS / IDEFICS2** (Laurençon et al., 2024)](https://arxiv.org/abs/2405.02246). IDEFICS2 and IDEFICS3 remain practical open-weights VLMs for interleaved-document / multi-image use cases.

**In 2025+ you encounter Flamingo as**: the parent of IDEFICS; the reference architecture when a product needs interleaved image-text (academic figures, slide decks, multi-step visual reasoning with several reference images).

## LLaVA and LLaVA-NeXT — the projector-tuned default (Liu et al., 2023–2024)

[**LLaVA** (Liu et al., NeurIPS 2023, [arXiv:2304.08485](https://arxiv.org/abs/2304.08485))](https://arxiv.org/abs/2304.08485) — "Visual Instruction Tuning" — introduced the minimal architecture that happens to work very well:

- Frozen CLIP ViT-L/14 image encoder.
- A **single linear layer** (LLaVA-1.0) or two-layer MLP (LLaVA-1.5) projecting every image patch feature to the LLM's embedding dimension.
- Vicuna / Llama LLM.
- Two-stage training: (1) projector-only pretraining on CC-595K captions; (2) visual instruction tuning on ~158K GPT-4-generated multi-turn visual conversations.

The surprise was that a tiny projector, trained on a few hundred thousand examples, can match or beat Q-Former-style resamplers trained on much larger data. This established the **projector family** as the default.

### LLaVA-1.5

[**LLaVA-1.5** (Liu et al., CVPR 2024, [arXiv:2310.03744](https://arxiv.org/abs/2310.03744))](https://arxiv.org/abs/2310.03744) refined the recipe — two-layer MLP, more and better instruction data, and task-specific response formatting. Hit the "default open-weights VLM" slot for most of 2024.

### LLaVA-NeXT (LLaVA-1.6)

[**LLaVA-NeXT**](https://llava-vl.github.io/blog/2024-01-30-llava-next/) — same architecture; the key additions are:

- **AnyRes** — dynamic input resolution via patch-tiling. Images are split into 2×2 or 2×3 tiles at up to 672×672 per tile, each tile embedded through the vision encoder, and the tiles concatenated into the LLM. High-resolution images (charts, OCR targets, web screenshots) stop losing information to 336×336 downsampling.
- Mixed training data covering OCR, grounding, and document tasks.

LLaVA-NeXT is the reference projector-family open-weights VLM. The remaining generations ([LLaVA-NeXT-Interleave](https://arxiv.org/abs/2407.07895), [LLaVA-OneVision (arXiv:2408.03326)](https://arxiv.org/abs/2408.03326)) extend to video and interleaved contexts.

### The image-token-budget trade

Every patch becomes a token. At the default 336×336 input with a 14×14 patch, that is `24 × 24 = 576` tokens *per image tile*. LLaVA-NeXT at 5-tile AnyRes consumes ~2880 image tokens per image. This eats directly into the LLM's context budget — a number you should always track when picking between families:

| Family (reference config) | Image tokens per image | Note |
|---|---|---|
| BLIP-2 | 32 | Fixed by Q-Former |
| Flamingo / IDEFICS2 | 64 | Perceiver Resampler |
| LLaVA-1.5 | 576 | 336×336, no tiling |
| LLaVA-NeXT | ~2880 | 5-tile AnyRes |
| InternVL 1.5 | ~up to 4K | Dynamic-resolution tiling |
| Qwen2-VL | variable (dynamic) | Native dynamic resolution + 2D-RoPE |
| PaliGemma | 256 (at 224px) / 1024 (at 448px) | SigLIP ViT with fixed resolution |
| CogVLM | ~1200 | Visual expert branch |

Projector families spend tokens. Resampler families are cheap but discard information. The staff-altitude call hinges on what your downstream task needs.

## InternVL — scaling the open vision tower (Chen et al., 2023+)

[**InternVL** (Chen et al., CVPR 2024, [arXiv:2312.14238](https://arxiv.org/abs/2312.14238))](https://arxiv.org/abs/2312.14238) and its successors ([**InternVL 1.5** (arXiv:2404.16821)](https://arxiv.org/abs/2404.16821), [**InternVL 2.5** (arXiv:2412.05271)](https://arxiv.org/abs/2412.05271), [**InternVL 3** (arXiv:2504.10479)](https://arxiv.org/abs/2504.10479)) — same projector-family architecture, but scales the vision encoder to a 6B-parameter ViT (**InternViT-6B**) trained with a contrastive + generative joint objective.

Two things InternVL got right first:

- **High-resolution dynamic aspect**: tile a large image into 448×448 crops, feed all tiles plus a thumbnail into the LLM. Critical for charts, documents, UI screenshots.
- **The vision tower is open-source at scale.** Most of the ecosystem's vision towers are CLIP / SigLIP checkpoints; InternViT is the open 6B alternative that competes.

**In 2025+ you encounter InternVL as**: a strong alternative to Qwen2-VL for generalist VLM work when the product can afford the compute; the vision tower of choice when you want an open-weights ViT above 1B parameters.

## Qwen-VL and Qwen2-VL — grounding + OCR first class (Bai et al., Wang et al., 2023–2024)

[**Qwen-VL** (Bai et al., [arXiv:2308.12966](https://arxiv.org/abs/2308.12966))](https://arxiv.org/abs/2308.12966) — projector-family VLM with first-class grounding (bounding boxes serialised into the text stream as `<box>(x1,y1),(x2,y2)</box>`) and first-class OCR / document understanding, trained on a mix that includes grounded-text data at scale.

[**Qwen2-VL** (Wang et al., [arXiv:2409.12191](https://arxiv.org/abs/2409.12191))](https://arxiv.org/abs/2409.12191) — the current practical default in its weight class. Key architectural points:

- **Native dynamic resolution.** Images are processed at their native resolution + aspect ratio (within a token budget); no tiling, no fixed grid. The token count scales to image size.
- **Multimodal RoPE (M-RoPE).** Position encoding is factored into temporal / height / width dimensions, letting the model handle images and videos uniformly.
- **Grounding and OCR are the shipping default** — not an add-on. The model outputs box coordinates in a structured format that downstream tooling can parse directly.

**In 2025+ you encounter Qwen2-VL as**: the strongest open-weights general-purpose VLM for most product tasks (OCR, grounding, reasoning, document QA); the default choice when the product needs to "read and point at things." [**Qwen2.5-VL** (arXiv:2502.13923)](https://arxiv.org/abs/2502.13923) and subsequent generations continue the lineage.

## PaliGemma — the lean fine-tune target (Beyer et al., 2024)

[**PaliGemma** (Beyer et al., [arXiv:2407.07726](https://arxiv.org/abs/2407.07726))](https://arxiv.org/abs/2407.07726) — Google's open-weights VLM, deliberately engineered as a **fine-tune base**, not an off-the-shelf chat model:

- SigLIP ViT (So400M at 384px by default) as the vision tower.
- 2B Gemma LLM.
- **Prefix-LM** objective — the image tokens + prefix share bidirectional attention; the suffix is causal. Different from the pure-causal LLaVA family; better for structured output.
- A thin preprocessing stack, deliberately held close to the paper's reported recipe.

PaliGemma ships with **task-specific checkpoints** per benchmark and a canonical recipe for fine-tuning on a new task. [**PaliGemma 2** (arXiv:2412.03555)](https://arxiv.org/abs/2412.03555) and PaliGemma 2 Mix scale this up.

**In 2025+ you encounter PaliGemma as**: the right choice when you want a small, fast, SigLIP-based VLM you plan to fine-tune heavily — specialised OCR, specialised chart QA, specialised industrial inspection.

## CogVLM / CogVLM2 — the visual expert branch (Wang et al., 2023–2024)

[**CogVLM** (Wang et al., [arXiv:2311.03079](https://arxiv.org/abs/2311.03079))](https://arxiv.org/abs/2311.03079) replaces the projector-only bridge with a **visual expert** module — every Transformer layer in the LLM has a parallel copy of its QKV + FFN parameters that fires only on image tokens. The language parameters stay frozen; the visual-expert parameters are new. This keeps the LLM's text-only behaviour intact while giving the model a visual-specialist pathway with full LLM-layer capacity per image token.

**Trade**: ~2× the parameter count of a projector-tuned LLaVA at the same LLM size; cleaner separation of modalities; stronger behaviour on "pure vision" tasks that would have otherwise bled into the text pathway. [**CogVLM2** (arXiv:2408.16500)](https://arxiv.org/abs/2408.16500) continues the line.

**In 2025+ you encounter CogVLM as**: a reference for the "preserve the LLM's text capabilities" approach; a strong model when language-only behaviour must stay pristine (useful when the base model is a tuned Llama / Qwen and the product has a non-vision text path too).

## The decision — picking a VLM backbone for the organisation

```
Product-shape question                         → Default family
──────────────────────────────────────────────────────────────────
General visual chat + OCR + grounding          → Qwen2-VL (or 2.5-VL)
Specialised fine-tune, small compute budget    → PaliGemma 2
Document / chart / web-screenshot heavy        → InternVL 2.5 or Qwen2-VL
Interleaved multi-image / document reasoning   → IDEFICS2 / IDEFICS3
Need to preserve a pristine text-only LLM path → CogVLM2
Historical reproduction / BLIP-2 lineage       → BLIP-2 / InstructBLIP
```

Six fields a shipping decision should resolve:

1. **Licence.** Qwen-VL (Tongyi-Qianwen licence — check your use case), LLaVA (Apache-2.0 model + non-commercial training data upstream in some cases), PaliGemma (Gemma licence), InternVL (MIT/Apache-2.0 per release). Legal review goes first.
2. **Vision tower.** CLIP vs SigLIP changes the preprocessing contract (chapter 01). SigLIP-backed families are the growing default.
3. **Image-token budget.** AnyRes / dynamic tiling spends context tokens; resamplers do not. If you plan to pack a long document + a long user turn into 32k context, count the image tokens first.
4. **Grounding + OCR.** Qwen2-VL and PaliGemma ship these as first-class capabilities; LLaVA-family needs explicit fine-tuning data to match.
5. **Fine-tunability.** PaliGemma and LLaVA-NeXT publish clean fine-tune configs; Qwen2-VL fine-tuning is well-documented but heavier.
6. **Benchmark fit to your task.** MMMU / MMBench / MME / POPE / OCRBench (chapter 05). Do not pick on headline numbers alone — pick on the benchmarks that resemble your traffic.

## Where this lands in the org

- **Standardise one VLM.** Same shape as the embedder in chapter 01 — pick one checkpoint + preprocessing + prompt format, publish a serving surface, make downstream teams consume it. VLM-switching cost is high; a parallel-track proliferation is expensive.
- **Watch the quarterly weight drops.** Qwen releases a new VL every ~6 months; InternVL and LLaVA move on similar cadence; PaliGemma updates happen in sync with Gemma. Build a `vlm-review` cadence (quarterly) rather than chasing every release.
- **The LLM side is nlp-engineer's house.** A VLM upgrade typically also upgrades the LLM backbone. Coordinate with `nlp-engineer` (peer, level 30) on anything that touches the language-side behaviour — hallucination profiles, system-prompt drift, text-only regression.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Li et al. — [BLIP-2 (ICML 2023, arXiv:2301.12597)](https://arxiv.org/abs/2301.12597) | Q-Former and the resampler pattern | 60 min |
| Alayrac et al. — [Flamingo (NeurIPS 2022, arXiv:2204.14198)](https://arxiv.org/abs/2204.14198) | Perceiver Resampler + gated cross-attention | 60 min |
| Liu et al. — [LLaVA (NeurIPS 2023, arXiv:2304.08485)](https://arxiv.org/abs/2304.08485) | The projector-family baseline | 45 min |
| Liu et al. — [LLaVA-1.5 (CVPR 2024, arXiv:2310.03744)](https://arxiv.org/abs/2310.03744) | Projector refinements + instruction-data recipe | 45 min |
| [LLaVA-NeXT blog (2024-01-30)](https://llava-vl.github.io/blog/2024-01-30-llava-next/) | AnyRes dynamic resolution; the current projector-family default | 30 min |
| Chen et al. — [InternVL 1.5 (arXiv:2404.16821)](https://arxiv.org/abs/2404.16821) + [2.5 (arXiv:2412.05271)](https://arxiv.org/abs/2412.05271) | Open 6B vision tower + dynamic tiling | 60–90 min |
| Wang et al. — [Qwen2-VL (arXiv:2409.12191)](https://arxiv.org/abs/2409.12191) | Native dynamic resolution + M-RoPE + grounding | 90 min |
| Beyer et al. — [PaliGemma (arXiv:2407.07726)](https://arxiv.org/abs/2407.07726) + [PaliGemma 2 (arXiv:2412.03555)](https://arxiv.org/abs/2412.03555) | SigLIP-based lean VLM for fine-tuning | 60 min |
| Wang et al. — [CogVLM (arXiv:2311.03079)](https://arxiv.org/abs/2311.03079) | The visual-expert / parallel-branch bridge | 45 min |
| Laurençon et al. — [IDEFICS2 (arXiv:2405.02246)](https://arxiv.org/abs/2405.02246) | The open interleaved-document successor to Flamingo | 60 min |

## Summary

- The three bridges — projector (LLaVA family, InternVL, Qwen2-VL, PaliGemma, CogVLM's language side), resampler (BLIP-2 Q-Former, Flamingo Perceiver Resampler, IDEFICS), visual expert (CogVLM) — are the architectural lens.
- The projector family (LLaVA-NeXT, InternVL, Qwen2-VL, PaliGemma) dominates open-weights VLM work in 2025+.
- Qwen2-VL is the strong default for "general visual chat + OCR + grounding"; PaliGemma is the default when you plan to fine-tune heavily; InternVL competes on high-resolution document tasks; CogVLM when the LLM's text-only pathway must stay pristine.
- Image-token budget is the under-appreciated axis — track it per family when fitting into a context budget.
- Standardise on one backbone, publish a serving surface, treat VLM upgrades on a quarterly review cadence coordinated with the `nlp-engineer` peer.
- Chapter 03 picks up with how to fine-tune one of these — visual instruction tuning, projector-only vs full-parameter, LoRA, and the boundary to `fine-tuning-engineer`.
