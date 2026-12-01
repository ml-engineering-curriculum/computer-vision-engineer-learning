# mod-106-generative-vision-and-diffusion: Generative Vision — Diffusion, Controllable Synthesis, and Video

**Estimated effort:** 16 hours.

## Learning objectives

- Read DDPM and DDIM at engineer depth — forward / reverse SDE, score matching, scheduler families (DDIM, DPM-Solver, Euler, Heun), classifier-free guidance — and use Hugging Face Diffusers as the shipping reference library.
- Compare latent-diffusion backbones — Stable Diffusion 1.5 / 2.1 / SDXL / SD3, FLUX.1 (rectified flow / flow-matching), the Imagen / DALL-E references — and defend the staff-level choice per quality / license / compute budget.
- Ship controllable generation — ControlNet, T2I-Adapter, IP-Adapter, InstantID-style, inpainting / outpainting, image-to-image translation — with a clear taxonomy of which conditioner serves which product need.
- Ship few-step distillation — LCM, SDXL Turbo, LCM-LoRA, SD3-Turbo-style — to meet latency budgets at 1-4 steps; hand off the deep distillation-recipe engineering to `fine-tuning-engineer` (peer, level 30).
- Ship video diffusion at working depth — Stable Video Diffusion, CogVideoX, Wan, and the public SORA references — with the compute / memory / temporal-coherence trade-offs made explicit.
- Evaluate with FID / KID (torch-fidelity + clean-fid for correct usage), CLIPScore, DreamSim; VBench and VBench-2 for video; HPSv2 / ImageReward for human-preference proxies.

## Chapters

1. [DDPM, DDIM, and the score-based foundations](./01-ddpm-ddim-and-score-based-foundations.md) — forward / reverse SDE, score matching, scheduler families, classifier-free guidance, and why Diffusers is the shipping reference.
2. [Latent-diffusion backbones — SD 1.5 / 2.1 / SDXL / SD3, FLUX.1, Imagen / DALL-E references](./02-latent-diffusion-backbones-sd-sdxl-sd3-flux.md) — architecture evolution, rectified flow / flow-matching, and the staff-level backbone-choice rubric.
3. [Controllable generation — ControlNet, T2I-Adapter, IP-Adapter, InstantID, inpainting](./03-controllable-generation-controlnet-adapters-inpainting.md) — a taxonomy of conditioners mapped to product needs, plus the composition rules that keep them stable.
4. [Few-step distillation — LCM, SDXL Turbo, LCM-LoRA, SD3-Turbo](./04-few-step-distillation-lcm-sdxl-turbo.md) — the shipping-side use of distilled samplers at 1-4 steps, and the handoff to `fine-tuning-engineer` for the deep recipe.
5. [Video diffusion — Stable Video Diffusion, CogVideoX, Wan, Sora references](./05-video-diffusion-svd-cogvideox-wan.md) — temporal-coherence, memory, and compute trade-offs at working depth.
6. [Evaluation — FID / KID, CLIPScore, DreamSim, VBench, HPSv2 / ImageReward](./06-evaluation-fid-kid-clipscore-vbench-hpsv2.md) — the right metric for the right question; torch-fidelity vs. clean-fid; human-preference proxies.

## Structure

- `01-…md` … `06-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs (scaffolded).
- `quizzes/`: knowledge checks (scaffolded).
- `resources.md`: external references and curated reading list.

## Position in the curriculum

- **Upstream**: [mod-102 (backbones + pretraining)](../mod-102-deep-cv-architectures-and-pretraining/) supplies the ViT / U-Net / MM-DiT vocabulary used throughout; [mod-105 (vision-language)](../mod-105-vision-language-and-multimodal-models/) ships the CLIP / SigLIP / T5 text encoders that provide the guidance signal.
- **Downstream**: [mod-107 (data engineering + synthetic data)](../mod-107-cv-data-engineering-and-synthetic-data/) consumes diffusion-synthesised data as a training-set augmenter; [mod-108 (evaluation, robustness, safety)](../mod-108-cv-evaluation-robustness-and-safety/) extends the metrics discipline from chapter 06 into deepfake / content-provenance and safety evaluation.
- **Peer handoffs**: deep distillation-recipe engineering (consistency-model training, ADD / LADD / rectified-flow distillation from scratch) hands off to `fine-tuning-engineer` (peer, level 30); app-layer eval harnesses and judges hand off to `ai-eval-engineer` (peer, level 30); on-device deployment of distilled models hands off to `edge-ai-engineer` (peer, level 30) via mod-109.
