# Latent-Diffusion Backbones — SD 1.5 / 2.1 / SDXL / SD 3, FLUX.1, and the Imagen / DALL-E References

## Why this matters

Chapter 01 established the math. This chapter is the staff-level decision table: given a product requirement — licensed commercial use, 1024×1024 at p95 ≤ 5 s on an L4, a brand-aesthetic fine-tune, a complex-prompt benchmark — **which open-weights backbone do you pick, and why**.

"Pick Stable Diffusion" was defensible in 2023. In 2025 the Pareto front is: Stable Diffusion 1.5 (legacy ecosystem), SDXL 1.0 (quality / ecosystem balance), Stable Diffusion 3 / 3.5 (flow-matching, MM-DiT), FLUX.1 family (the current open-weights SOTA; licensed), plus the closed-weights **references** you have to be able to explain even if you cannot deploy them (Imagen 2 / 3 / 4, DALL-E 2 / 3, Midjourney, Ideogram). The choice is not a matter of taste; license, VRAM, latency, and aesthetic-benchmark position each move the answer.

## The one picture that unifies all open-weights text-to-image models

```
text(s) ──► text encoder(s) ──► conditioning c
                                             │
   noise ──► (UNet | MM-DiT) ◄──── timestep t ─┘
              │
              │  one of:  ε-prediction  |  v-prediction  |  flow velocity
              ▼
     (sampler / integrator)
              │
              ▼
          VAE decoder ──► pixels
```

Three axes decide everything else:

- **Prediction / objective**: ε-prediction (SD 1.x) → v-prediction (SD 2.1) → flow-matching (SD 3, FLUX).
- **Backbone**: UNet (SD 1.x / 2.x / SDXL) → MM-DiT (SD 3, FLUX).
- **Text conditioning**: single CLIP-L (SD 1.x) → OpenCLIP-H (SD 2.1) → CLIP-L + OpenCLIP-bigG (SDXL) → CLIP-L + CLIP-G + T5-XXL (SD 3) → CLIP-L + T5-XXL (FLUX).

Every row of the comparison table below is a specific choice on these three axes.

## Stable Diffusion 1.5 — the legacy ecosystem anchor

[**Rombach et al.**, "High-Resolution Image Synthesis with Latent Diffusion Models" (CVPR 2022, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752))](https://arxiv.org/abs/2112.10752) is the latent-diffusion paper. The CompVis team at LMU Munich released Stable Diffusion 1.4 in August 2022; RunwayML continued fine-tuning the same checkpoint and released [**Stable Diffusion 1.5**](https://huggingface.co/runwayml/stable-diffusion-v1-5) in October 2022. The weights have since been mirrored across Hugging Face.

- **Backbone**: ~860 M-parameter UNet; ε-prediction.
- **Text encoder**: single frozen [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) (77 token context).
- **VAE**: `f=8` convolutional VAE; 64×64 latent for 512×512 pixel output.
- **Native resolution**: 512×512. Produces artifacts at 1024×1024 without multi-stage tricks.
- **Noise schedule**: scaled-linear; not zero-terminal-SNR.
- **License**: [CreativeML OpenRAIL-M](https://huggingface.co/spaces/CompVis/stable-diffusion-license). Permits commercial use with use restrictions.

**Why it still shows up in 2025**: the LoRA / ControlNet / IP-Adapter / community-fine-tune ecosystem built around SD 1.5 is still the richest in the field. If you need a specific anime / illustration / photorealism community model, SD 1.5 is often where it lives. Low VRAM (~4 GB inference in fp16) keeps it viable for edge / on-device. Chapter 03's ControlNet and IP-Adapter workflows all originated against SD 1.5 and still ship native SD-1.5 checkpoints.

**Why you should not default to it**: the 77-token CLIP context, 512-native resolution, and absence of a modern text encoder cap prompt-following and compositional quality well below SDXL / SD 3 / FLUX.

## Stable Diffusion 2.1 — the v-prediction rewrite

[Stable Diffusion 2 / 2.1](https://stability.ai/news/stable-diffusion-v2-release) (December 2022) replaced the CLIP-L text encoder with OpenCLIP ViT-H/14 ([LAION trained](https://laion.ai/blog/large-openclip/)), re-trained from scratch on a re-filtered LAION-5B subset, and introduced v-prediction + the 768×768 "base" variant.

- **Text encoder**: OpenCLIP-H ViT-H/14 (1024-dim, longer context than CLIP-L but still 77 BPE tokens).
- **VAE / backbone**: structurally similar to SD 1.x; retrained weights.
- **Prediction**: ε for `stable-diffusion-2-base` (512); **v** for `stable-diffusion-2` and `stable-diffusion-2-1` (768).
- **Noise schedule**: scaled-linear, but SD 2.1 added a variant with improved SNR coverage.
- **License**: CreativeML OpenRAIL++-M.

SD 2.1 was a mixed reception: the LAION-5B re-filter removed NSFW and safety-flagged content aggressively, which hurt perceived aesthetic quality on many prompts the SD 1.5 community had calibrated against. SDXL superseded it operationally within six months. Reach for 2.1 today only if your downstream explicitly needs the v-prediction OpenCLIP-H embedding space (some ControlNets ship a 2.x variant).

## SDXL 1.0 — the two-text-encoder base + refiner default

[**Podell et al.**, "SDXL: Improving Latent Diffusion Models for High-Resolution Image Synthesis" (ICLR 2024, [arXiv:2307.01952](https://arxiv.org/abs/2307.01952))](https://arxiv.org/abs/2307.01952). Released July 2023. Still the strongest open-weights, permissively-licensed, 1024-native model with a mature ecosystem; the shipping default for most production text-to-image work in 2024–2025.

Architectural moves that matter:

- **UNet ~2.6 B parameters** (3x SD 1.x), with a shift of attention compute toward the bottleneck (the "heterogeneous distribution of transformer blocks" in the paper).
- **Dual text encoder**: CLIP ViT-L/14 + OpenCLIP ViT-bigG/14. Both pooled embeddings and per-token embeddings are concatenated; the bigG encoder contributes a 1280-dim per-token stream.
- **Conditioning on original size, crop, and target size**: SDXL injects `(height, width, crop_top, crop_left, target_h, target_w)` as additional conditioning. This fixes the "trained on center-crops → generates center-cropped-looking images" pathology.
- **Base + Refiner**: the official pipeline is a two-stage one — a base model that samples down from `t=1000 → t≈200`, then a refiner model that denoises the last ~200 steps at a lower CFG. In practice most users drop the refiner — the base alone is competitive on many prompts, and the refiner adds latency.
- **1024×1024 native**; multi-aspect variants (1152×896, 896×1152, ...) trained natively.
- **License**: [CreativeML OpenRAIL++-M](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). Permissive commercial use.

Why it's the shipping default:

- Richest **ControlNet / IP-Adapter / LoRA** ecosystem after SD 1.5 (chapter 03).
- Richest **few-step distillation** ecosystem (SDXL Turbo, SDXL Lightning, Hyper-SDXL, LCM-SDXL; chapter 04).
- 1024-native quality is the lowest bar most product requirements accept.
- VRAM: ~12 GB in fp16 for base-only inference at 1024×1024; ~8 GB with CPU offload. Fits consumer-GPU budgets.

Caveats:

- **Prompt-following** is weaker than SD 3 / FLUX for long / compositional prompts. The 77-token CLIP context is still the bottleneck.
- **Text rendering** is poor (no T5 encoder).
- The refiner is optional and often skipped; the official two-stage pipeline is more complexity than most products want.

## Stable Diffusion 3 / 3.5 — MM-DiT and rectified flow

[**Esser et al.**, "Scaling Rectified Flow Transformers for High-Resolution Image Synthesis" (ICML 2024, [arXiv:2403.03206](https://arxiv.org/abs/2403.03206))](https://arxiv.org/abs/2403.03206) introduced the architecture and training recipe behind SD 3; the SD 3 "Medium" weights (2 B parameters) were released June 2024, with [SD 3.5 Large / Large Turbo / Medium](https://stability.ai/news/introducing-stable-diffusion-3-5) in October 2024.

Architectural moves:

- **Backbone = MM-DiT** (Multimodal Diffusion Transformer). Unlike Imagen's cross-attention UNet, MM-DiT treats text and image tokens as **separate streams** processed by a transformer with **two sets of weights per block** (one for each modality) and **joint attention** across them. Both streams carry gradients — text embeddings are updated during inference-conditioning in a way they aren't in cross-attention UNets.
- **Triple text encoder**: CLIP ViT-L/14 + CLIP ViT-G/14 + T5-XXL. T5-XXL (4.7 B parameters, 11B with the SD 3 adaptation) is the leap — long-context, word-aware text rendering, dramatically better compositional prompt-following.
- **Rectified flow + logit-normal timestep sampling**. The training objective is flow matching (chapter 01); the timestep schedule is biased toward middle `t` via a logit-normal distribution, which the paper shows improves large-scale training stability.
- **Variants**: SD 3 Medium (2 B UNet-equivalent); SD 3.5 Large (8 B); SD 3.5 Large Turbo (distilled 4-step); SD 3.5 Medium (2.5 B retrained).
- **License**: [Stability AI Community License](https://stability.ai/community-license-agreement). Free for individuals and businesses < $1 M annual revenue; paid commercial license above.

Why you reach for SD 3 / 3.5:

- **T5-XXL conditioning** is the step-change. Prompts like *"the words 'HELLO WORLD' written on a chalkboard behind a cat"* render text (approximately) correctly — SDXL and SD 1.x cannot.
- **Prompt-following** on compositional prompts is noticeably stronger — multi-object, negation, attribute binding.
- **The ControlNet / IP-Adapter ecosystem** is now solid on SD 3.5 (chapter 03), though less dense than SDXL's.

Caveats:

- **T5-XXL is big.** At fp16, the text encoder alone is ~9.5 GB VRAM. Offload aggressively or use the quantised variants (see Diffusers' `transformer`/`text_encoder_3` sub-quantisation docs).
- The community license is permissive but **non-standard**; verify compliance with your legal review.
- At launch the SD 3 Medium 2 B release had widely-reported anatomy failures on specific human-pose prompts; SD 3.5 Large / Medium fixed most of them but the public perception took a hit.

## FLUX.1 — the current open-weights SOTA

[**Black Forest Labs**, FLUX.1](https://blackforestlabs.ai/announcing-black-forest-labs/) (August 2024). The team that built SD 1.x / 2.x / SDXL / SD 3 regrouped at Black Forest Labs and shipped FLUX.1 as the direct successor. At the time of writing, FLUX.1-dev and FLUX.1-pro sit at or near the top of public text-to-image leaderboards.

Architectural moves:

- **Backbone = 12 B-parameter rectified-flow MM-DiT**. Same paradigm as SD 3 but larger, with a bespoke **double-stream + single-stream** block pattern (the first 19 blocks are MM-DiT-style double-stream; the last 38 are single-stream DiT on concatenated text+image tokens).
- **Text encoding**: CLIP-L + T5-XXL (no CLIP-G). The T5 branch dominates; CLIP serves as a short-caption / style anchor.
- **Rectified flow** training; **guidance-distilled** inference for FLUX.1-dev (the CFG scale is baked in as a model input, so inference is single-pass per step).
- **Resolution**: 1024×1024 native with multi-aspect training; higher resolutions work with graceful degradation.
- **Variants**:
  - `FLUX.1-pro`: closed weights, accessible via Black Forest Labs' API only.
  - `FLUX.1-dev`: open weights with a [**non-commercial license**](https://huggingface.co/black-forest-labs/FLUX.1-dev/blob/main/LICENSE.md). Permits research / evaluation / non-commercial deployment; commercial deployment requires BFL's paid license.
  - `FLUX.1-schnell`: open weights with **Apache 2.0 license**. 1-4 step distilled variant.
  - `FLUX.1-Kontext [dev]` and later: extended variants with in-context / instruction editing capabilities. Non-commercial license.

Why FLUX wins the default 2025-forward:

- **Prompt fidelity**: FLUX.1-dev scores at or above Midjourney v6 / Ideogram 2.0 on public preference leaderboards ([Artificial Analysis image leaderboard](https://artificialanalysis.ai/text-to-image), [LMSYS Chatbot Arena Image](https://lmarena.ai/), and others). <!-- needs-research: cite a specific leaderboard date / rank if included in the final module -->.
- **Text rendering**: among the best open-weights options.
- **Hand / anatomy quality**: significantly better than SDXL / SD 3 Medium.
- **Apache-2.0 `schnell`** gives you a shipping path with no license overhead.

Caveats:

- **Memory**: 12 B parameters + T5-XXL. ~24 GB VRAM fp16 full-precision; 16 GB possible with 8-bit transformer + offload. Not an L4-class model unless you quantise.
- **`dev` license is non-commercial.** Confirm with legal before you ship.
- The guidance-distilled architecture means **negative prompts do not work the way they do in SDXL**. The conditioning is baked into the model; you cannot subtract an anchor. Chapter 03 covers the compensating moves.

## The closed-weights references — Imagen, DALL-E, Midjourney, Ideogram

You cannot deploy these, but you have to be able to explain them.

### Imagen (Google DeepMind)

- [**Saharia et al.**, "Imagen" (NeurIPS 2022, [arXiv:2205.11487](https://arxiv.org/abs/2205.11487))](https://arxiv.org/abs/2205.11487) — the pivotal "replace CLIP with T5-XXL" paper. Pixel-space cascaded diffusion (64 → 256 → 1024) rather than latent. The T5-XXL conditioning insight was the direct ancestor of SD 3 / FLUX.
- [**Imagen 2, 3, 4**](https://deepmind.google/technologies/imagen/) — Google's commercial successors, accessible via Vertex AI. Closed weights. Imagen 3 is competitive with FLUX.1-pro on preference leaderboards.

### DALL-E (OpenAI)

- [**Ramesh et al.**, "DALL-E" (ICML 2021, [arXiv:2102.12092](https://arxiv.org/abs/2102.12092))](https://arxiv.org/abs/2102.12092) — the original discrete-token VQ-VAE + autoregressive model. Historical.
- [**Ramesh et al.**, "DALL-E 2 / unCLIP" (2022, [arXiv:2204.06125](https://arxiv.org/abs/2204.06125))](https://arxiv.org/abs/2204.06125) — two-stage: CLIP image embedding prior + decoder diffusion model. First time diffusion ate autoregressive in the OpenAI stack.
- [**Betker et al.**, "DALL-E 3" (2023, [tech report](https://cdn.openai.com/papers/dall-e-3.pdf))](https://cdn.openai.com/papers/dall-e-3.pdf) — synthetic-caption training data + GPT-prompt-rewriting. The paper that normalised "LLM-rewrite the user's prompt before diffusion." DALL-E 3 ships via ChatGPT and the OpenAI API.

### Midjourney, Ideogram, Adobe Firefly

- **Midjourney** v4 / v5 / v6 — proprietary, no public paper. Closed weights, high aesthetic quality, Discord + web product.
- **Ideogram** — strongest text-rendering of the commercial models at launch; proprietary.
- **Adobe Firefly** — trained on Adobe Stock + licensed content; shipped inside Photoshop / Illustrator; the "copyright-clean" commercial pitch.

What you need from these for a staff review: (a) know the paper-level insight each contributed (T5 conditioning from Imagen; GPT-prompt-rewrite from DALL-E 3), (b) know they exist so stakeholders asking "why don't we use Midjourney" get an honest answer about product constraints, and (c) know they remain the quality ceiling on closed-prompt preference benchmarks — use them as upper-bound baselines in evaluation (chapter 06).

## The comparison table — what to actually pick

Short, opinionated, 2025-forward. Rows are the model; columns are the product requirement.

| Backbone | License | Native res | Text encoder | Backbone type | Default steps / scheduler | Peak VRAM fp16 | Wins at |
|---|---|---|---|---|---|---|---|
| SD 1.5 | OpenRAIL-M | 512 | CLIP-L | UNet, ε | 25 DPM++2M Karras | ~4 GB | Edge / community LoRA ecosystem / lowest VRAM |
| SD 2.1 | OpenRAIL++-M | 768 | OpenCLIP-H | UNet, v | 25 DPM++2M Karras | ~5 GB | Nothing vs SDXL — legacy only |
| **SDXL 1.0** | OpenRAIL++-M | 1024 | CLIP-L + OpenCLIP-bigG | UNet, ε | 30 DPM++2M Karras | ~12 GB | Default shipping model: ecosystem × quality × license |
| SD 3.5 Medium | Stability Community | 1024 | CLIP-L + CLIP-G + T5-XXL | MM-DiT, flow | 28 FlowMatchEuler | ~16 GB | Compositional prompts + text rendering under 8 B params |
| SD 3.5 Large | Stability Community | 1024 | CLIP-L + CLIP-G + T5-XXL | MM-DiT, flow | 28 FlowMatchEuler | ~22 GB | Quality > SDXL; cheaper license than FLUX-dev |
| **FLUX.1-dev** | FLUX NC | 1024 | CLIP-L + T5-XXL | MM-DiT, flow (CFG-distilled) | 20–30 FlowMatchEuler | ~24 GB | Best open-weights quality — **non-commercial** |
| **FLUX.1-schnell** | Apache-2.0 | 1024 | CLIP-L + T5-XXL | MM-DiT, flow (distilled 4-step) | 4 FlowMatchEuler | ~24 GB | Best Apache-2.0 model; 4-step latency budget |
| Imagen 3 / DALL-E 3 / Midjourney | Closed API | — | — | — | — | — | Quality ceiling; evaluation reference only |

## A staff-level decision rubric

Ask the four questions in order; the first "no" determines the choice.

1. **License constraint?**
   - Need **Apache-2.0 / MIT-grade**: FLUX.1-schnell (4-step) or SD 1.5 only.
   - Need "**commercial without a per-seat fee under $1 M revenue**": SDXL 1.0 (OpenRAIL++) or SD 3.5 (community).
   - Need "**commercial at any scale, with vendor liability**": FLUX.1-pro (API), Imagen, DALL-E 3, or an SDXL fine-tune hosted internally.
2. **Latency / VRAM budget?**
   - ≤ 8 GB VRAM: SD 1.5 or an SDXL distilled variant (SDXL Turbo, LCM-SDXL — chapter 04).
   - ≤ 12 GB VRAM: SDXL base at 1024. The baseline shipping choice.
   - ≤ 24 GB VRAM: SD 3.5 Large or FLUX.1-dev with fp8 / quantisation.
   - ≥ 40 GB VRAM: FLUX.1-dev at fp16 is fine.
3. **Prompt-following / text-rendering requirement?**
   - "Render these exact words legibly in the image": FLUX.1 or SD 3.5 — SDXL cannot.
   - Long compositional prompts with multiple subjects / attributes: FLUX.1 > SD 3.5 > SDXL.
   - Short aesthetic prompts ("a photo of..."): SDXL is competitive and cheaper.
4. **Ecosystem requirement?**
   - Need a specific community LoRA / ControlNet / aesthetic fine-tune: SDXL ≈ SD 1.5 > SD 3.5 > FLUX.
   - Building from scratch, no legacy dependency: FLUX.1 if license fits, SDXL otherwise.

**The honest 2025-forward defaults:**

- **Internal R&D / research**: FLUX.1-dev. Best quality per prompt, worth the non-commercial restriction while you iterate.
- **General-purpose shipping product, commercial, no per-image API fee**: SDXL 1.0 base + an SDXL distilled variant for the latency tail (chapter 04). Richest ecosystem, cleanest license, lowest ops overhead.
- **Apache-2.0 required**: FLUX.1-schnell at 4 steps.
- **Low-VRAM / edge**: SD 1.5 + community LoRAs, or SDXL Turbo / LCM-SDXL on constrained GPUs.
- **Benchmark upper bound**: Imagen 3 or DALL-E 3 via API, as a reference you cannot beat but should measure against.

## Fine-tune boundary — whose job is a bespoke aesthetic?

A bespoke aesthetic / brand / character model is a **fine-tuning engineer** problem, not an architecture-selection problem. The split:

- **Chapter-02 computer-vision-engineer scope**: pick the backbone, defend it, validate that *no fine-tune* is required before spending a quarter of GPU time on one. Run the base-model and LoRA baselines yourself.
- **`fine-tuning-engineer` scope (peer, level 30)**: own the full DreamBooth / LoRA / textual-inversion / IP-Adapter-training recipe, the dataset curation, the regression-suite over the aesthetic, and the PEFT / full-fine-tune decision.

The hand-off contract is: you deliver (checkpoint SHA, config, benchmarked quality + VRAM + latency numbers, aesthetic-eval failure modes). They deliver (a fine-tuned LoRA or full checkpoint that fixes the failure modes without regressing the base).

## Memory and latency — the numbers you quote back to product

Approximate, fp16, A100 40 GB / L4 24 GB, 1024×1024 image, 30 steps DPM++2M Karras or 28 FlowMatchEuler. Real numbers depend on scheduler, CFG, and offload. Measure on your own hardware; these are stakes-in-the-ground.

| Backbone | A100 40 GB latency | L4 24 GB latency | VRAM peak fp16 |
|---|---|---|---|
| SD 1.5 (512) | ~1 s | ~2 s | ~4 GB |
| SDXL 1.0 base | ~4 s | ~10 s | ~12 GB |
| SDXL 1.0 base + refiner | ~6 s | ~16 s | ~12 GB |
| SD 3.5 Medium | ~6 s | ~15 s | ~16 GB |
| SD 3.5 Large | ~10 s | OOM without offload | ~22 GB |
| FLUX.1-dev | ~12 s | OOM without fp8 / offload | ~24 GB |
| FLUX.1-schnell (4 steps) | ~2 s | ~5 s | ~24 GB |

Chapter 04 is the systematic way down the latency axis via distillation.

## Where this picks up elsewhere

- **Chapter 03** — controllable generation (ControlNet, IP-Adapter, InstantID). Ecosystem density varies dramatically by backbone — the control-adapter table repeats this chapter's backbone column.
- **Chapter 04** — few-step distillation. SDXL Turbo and FLUX.1-schnell are specific distillations of the backbones here.
- **Chapter 05** — video diffusion. SVD descends from SD 2.1; CogVideoX uses a T5-conditioned MM-DiT in the SD 3 / FLUX lineage.
- **Chapter 06** — evaluation. FID / CLIPScore / HPSv2 numbers are only comparable within the same backbone family; cross-backbone leaderboards are a judgment call with real caveats.
- **mod-105 chapter 01** — the CLIP / SigLIP / T5 text encoders that feed these conditioning streams.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Rombach et al. — [Latent Diffusion (CVPR 2022, arXiv:2112.10752)](https://arxiv.org/abs/2112.10752) | Why diffusion runs in VAE latent space; the SD family's parent paper | 90 min |
| Podell et al. — [SDXL (ICLR 2024, arXiv:2307.01952)](https://arxiv.org/abs/2307.01952) | Dual text encoders; size/crop conditioning; base + refiner | 90 min |
| Esser et al. — [SD 3 / MM-DiT (ICML 2024, arXiv:2403.03206)](https://arxiv.org/abs/2403.03206) | MM-DiT; T5-XXL; rectified-flow training recipe | 2 h |
| Liu et al. — [Rectified Flow (ICLR 2023, arXiv:2209.03003)](https://arxiv.org/abs/2209.03003) | The flow-matching foundation SD 3 and FLUX inherit | 90 min |
| Saharia et al. — [Imagen (NeurIPS 2022, arXiv:2205.11487)](https://arxiv.org/abs/2205.11487) | T5-XXL conditioning insight; cascaded pixel-space diffusion | 90 min |
| Ramesh et al. — [DALL-E 2 / unCLIP (2022, arXiv:2204.06125)](https://arxiv.org/abs/2204.06125) | CLIP-prior + decoder diffusion; the two-stage approach | 60 min |
| Betker et al. — [DALL-E 3 tech report (2023)](https://cdn.openai.com/papers/dall-e-3.pdf) | Synthetic captions + prompt rewriting as a training tool | 45 min |
| [Black Forest Labs — FLUX.1 model cards + blog](https://blackforestlabs.ai/announcing-black-forest-labs/) | Architecture overview; dev / schnell / pro variants | 30 min |
| [Hugging Face Diffusers — SDXL / SD3 / FLUX pipeline docs](https://huggingface.co/docs/diffusers/main/en/api/pipelines/overview) | Concrete loading, scheduler, memory-offload API | 90 min hands-on |

## Summary

- The open-weights backbone landscape in 2025 has four live anchors: SD 1.5 (legacy), SDXL 1.0 (shipping default), SD 3.5 (MM-DiT + T5), FLUX.1 (current SOTA, license-constrained).
- The three axes that move everything: **prediction objective** (ε → v → flow), **backbone** (UNet → MM-DiT), **text encoder** (CLIP → CLIP+bigG → CLIP+CLIP+T5 → CLIP+T5).
- SDXL 1.0 is the honest shipping default for most 2025 commercial text-to-image: license, VRAM, ecosystem density, and quality all line up.
- FLUX.1 is the quality upper bound in open weights, with license (dev) and VRAM caveats; FLUX.1-schnell is the Apache-2.0 escape hatch at 4 steps.
- SD 3.5 occupies the middle ground: T5-XXL conditioning at ~half the VRAM of FLUX-dev.
- Imagen and DALL-E are closed-weights **references** — know the papers, cite them as upper bounds in evaluation, do not try to deploy them.
- The decision is rubric-driven, not vibe-driven: license, VRAM / latency, prompt-following requirement, ecosystem. First "no" wins.
- Bespoke aesthetics hand off to `fine-tuning-engineer`; your chapter-02 job ends at "I picked the right base model and can defend it."
- Chapter 03 picks up controllable generation on top of these backbones.
