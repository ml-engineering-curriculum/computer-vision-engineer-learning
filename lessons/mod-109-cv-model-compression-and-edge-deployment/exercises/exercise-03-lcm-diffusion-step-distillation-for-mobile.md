# exercise-03: LCM-LoRA Diffusion Step-Distillation for Mobile

**Estimated effort:** 3 hours.

## Objective

Walk through **few-step diffusion distillation** on a Stable Diffusion-family model via Latent Consistency Models ([LCM](https://arxiv.org/abs/2310.04378)) + [LCM-LoRA](https://arxiv.org/abs/2311.05556). Run the 4-step LCM-LoRA sampling path with the Hugging Face [`diffusers`](https://huggingface.co/docs/diffusers/) library, benchmark the latency / fidelity / prompt-alignment trade-off against the 25-step baseline, and author a **deployment recipe** for shipping the few-step pipeline to a mobile-class target (iPhone via Core ML, Android via LiteRT, or Snapdragon via QNN).

The exercise exercises chapter 03 (the distillation story) and preludes chapter 06 (Core ML + LiteRT deployment).

## Prerequisites

- Chapter 03 of this module.
- The primary papers: [Luo et al. — LCM (arXiv:2310.04378)](https://arxiv.org/abs/2310.04378), [Luo et al. — LCM-LoRA (arXiv:2311.05556)](https://arxiv.org/abs/2311.05556). Optionally skim [Song et al. — Consistency Models (arXiv:2303.01469)](https://arxiv.org/abs/2303.01469) for the mathematical setup.
- The `diffusers` library at a current version and the published LCM-LoRA checkpoints on Hugging Face (e.g., `latent-consistency/lcm-lora-sdxl`, `latent-consistency/lcm-lora-sdv1-5`).
- A GPU with ≥ 12 GB VRAM (any RTX 30 / 40-series laptop or desktop; A10G; M1 Max or better for CPU/Metal path).
- [`clean-fid`](https://github.com/GaParmar/clean-fid), [`torch-fidelity`](https://github.com/toshas/torch-fidelity), and [HPSv2](https://github.com/tgxs002/HPSv2) installed for the fidelity + prompt-alignment numbers.
- A frozen evaluation prompt set — 100 prompts from one of: DrawBench, PartiPrompts, MS-COCO captions, or GenEval. Pin the subset.

## Problem statement

### Part 1 — pick the base model + the LCM-LoRA

Pick, with rationale:

- **SD 1.5 + `lcm-lora-sdv1-5`** — smaller, fits Core ML on iPhone and LiteRT on handset, lower fidelity ceiling.
- **SDXL + `lcm-lora-sdxl`** — higher fidelity, larger, deployment target is usually Mac / Jetson / datacenter.
- **A fine-tuned LoRA on top of SDXL** + `lcm-lora-sdxl` stacked — tests LCM-LoRA's "LoRAs compose" claim.

Pin the base model SHA, the LCM-LoRA SHA, and the scheduler class (`LCMScheduler`).

### Part 2 — baseline + few-step runs

Generate images for the 100-prompt eval set in **four configurations**:

| Config | Scheduler | Steps | CFG | Notes |
|---|---|---|---|---|
| A | DPM++ 2M Karras | 25 | 7.5 | Baseline |
| B | Euler | 25 | 7.5 | Alternative baseline |
| C | LCM | 8 | 1.0 | LCM-LoRA, mid-step |
| D | LCM | 4 | 1.0 | LCM-LoRA, low-step |

For each config, generate 3 images per prompt (for a total of 300 per config) with seeds `(42, 43, 44)`. Record:

- **Wall-clock** latency per image, p50 / p95 after warm-up, at 512×512 (SD 1.5) or 1024×1024 (SDXL), on a named SKU.
- **VRAM peak** during generation.
- **Fidelity** — FID vs the baseline config using `clean-fid`. (Distance to A, not to a reference distribution.)
- **Prompt alignment** — CLIPScore via `torchmetrics` or the `clean-fid` companion.
- **Human-preference proxy** — HPSv2 score per image, averaged.
- **Qualitative** — for 10 prompts, display a 2×4 grid of A/B/C/D outputs and tag mode-collapse, mode-diversity, or compositional-failure cases.

### Part 3 — quantization and deployment target

Your deployment target: **pick one** from Core ML (iPhone), LiteRT (Android), or QNN (Snapdragon).

Produce a deployment recipe `recipes/lcm-<target>.yaml`:

```yaml
# recipes/lcm-coreml-iphone.yaml
model:
  base: stable-diffusion-v1-5
  base_sha: <pin>
  lcm_lora: latent-consistency/lcm-lora-sdv1-5
  lcm_lora_sha: <pin>
sampler:
  scheduler: LCMScheduler
  steps: 4
  cfg_scale: 1.0
components:
  text_encoder:
    format: coreml
    precision: fp16
  unet:
    format: coreml-mlprogram
    precision: fp16 + palettize(6-bit)
    compute_units: cpuAndNeuralEngine
  vae_decoder:
    format: coreml
    precision: fp16
conversion:
  tool: coremltools >= 8.0 (via the diffusers Core ML path)
  minimum_deployment_target: iOS17
export_hashes:
  sha256: <generated at build-time>
accuracy_budget:
  fid_vs_cuda_fp16_baseline: "< 15"
  clipscore: ">= 0.27"
  hpsv2: ">= 0.27"
latency_slo:
  iphone_15_pro_a17_ane: "< 3 seconds, 4 steps, 512x512"
app_boundary: >
  Client-side Swift app handles tokenisation, seeding, and image post-processing.
  Core ML model is UNet + VAE decoder + text encoder as three MLPackages.
```

You do **not** need to execute the Core ML / LiteRT / QNN conversion — the recipe is the deliverable. If you have a Mac / an Android device, converting the SD 1.5 pipeline is highly recommended (see the `diffusers` Core ML tutorial); otherwise, cite the public `apple/ml-stable-diffusion` repo pattern and defend the recipe choices from it.

### Part 4 — defended memo

A one-page `decision_memo.md`:

- The chosen target surface and user-facing latency SLA.
- Why 4-step (or 8-step) LCM beats both the DPM-25 baseline and alternatives (SDXL Turbo, Hyper-SD, DMD2 — see chapter 03) for this target.
- The measured fidelity cost: FID delta, CLIPScore delta, HPSv2 delta vs baseline, with the per-prompt qualitative observations attached.
- The licensing and model-weights origins — SD 1.5 vs SDXL vs SDXL Turbo have different licenses; confirm the deployment is compatible.
- The handoff: `fine-tuning-engineer` (peer, level 30) is the deeper reviewer for diffusion-specific post-training; this exercise's scope stops at adopting LCM-LoRA, not training a new LCM.

## Requirements

1. **Four configurations** benchmarked on 100 prompts × 3 seeds = 300 images per config.
2. **Latency protocol** from [chapter 04](../04-onnx-and-onnxruntime.md).
3. **Quantitative metrics**: FID, CLIPScore, HPSv2 at minimum. GenEval optional.
4. **Qualitative audit**: 10 prompts shown as 2×4 grids with tagged failure modes.
5. **Deployment recipe YAML** for your chosen mobile target.
6. **Decision memo** that defends the 4-step (or 8-step) LCM choice with cited numbers.
7. **License / weights-origin note** for the selected base model + LCM-LoRA.
8. **No fabricated numbers** — if you cannot run the metric, write `TBD — blocker` in the table.

## Starter guidance

- `diffusers` ships a [`LCMScheduler`](https://huggingface.co/docs/diffusers/api/schedulers/lcm) and a [documented LCM-LoRA path](https://huggingface.co/docs/diffusers/using-diffusers/inference_with_lcm_lora). Start from the official snippet; your value-add is the measurement + recipe, not the pipeline plumbing.
- Keep CFG = 1.0 for LCM — higher values conflict with the consistency objective and degrade quality. The LCM-LoRA readme is specific about this.
- Use a **frozen** seed set for all configs; latency and quality variance across random seeds is high.
- The `clean-fid` call for A-vs-B (not A-vs-reference) is `fid.compute_fid(folder_A, folder_B)`.
- For the Core ML path, the reference is Apple's [`ml-stable-diffusion`](https://github.com/apple/ml-stable-diffusion) repo; palettization recipes are in `coremltools`.
- For the LiteRT path, the AI Edge Torch converter supports SD-family models; conversion recipes on Android are more constrained (memory budget).
- For the QNN path, [`quic/ai-hub-models`](https://github.com/quic/ai-hub-models) has Stable Diffusion variants with published Snapdragon numbers — your recipe should adopt one of those as the compilation starting point.
- Watch out for **prompt collapse** in 4-step LCM — simple prompts look great; long compositional prompts ("a red cube next to a blue sphere on top of a green cone") often fail. Report this.

## Acceptance criteria

A reviewer can:

1. Read the part-2 table and see FID / CLIPScore / HPSv2 / latency across four configurations with explicit SKU.
2. Flip through the 10-prompt qualitative grid and agree the chosen few-step configuration meets the quality bar for the stated use case — or push back with a specific prompt that fails.
3. Open `recipes/lcm-<target>.yaml` and see every component (text encoder, UNet, VAE) with format + precision + compute unit pinned.
4. Read `decision_memo.md` and understand *why 4-step LCM, not SDXL Turbo, not Hyper-SD, not DMD2* — or push back with a specific counter-argument.
5. See the license note and confirm the deployment is compatible.

## Stretch goals

- **Cross-distillation comparison**: run SDXL Turbo and Hyper-SD under the same eval, add two rows to the table, update the memo.
- **Compose a product LoRA with LCM-LoRA**: pick one Hugging Face community LoRA (style, character, concept), load it alongside LCM-LoRA at the standard weight ratio, generate the 100-prompt set at 4 steps, and quantify whether composition preserves the LoRA's characteristic. The "LoRAs compose" claim is the main LCM-LoRA value proposition for app-builders; test it.
- **ControlNet + LCM**: load a ControlNet (canny or depth) and generate the 100-prompt set at 4 steps conditioned on random Canny / depth maps. Report whether 4-step LCM maintains control fidelity.
- **Full Core ML conversion** of the SD 1.5 + LCM-LoRA pipeline on a Mac. Produce `.mlpackage` files and run them in an iPhone-simulator-attached build; attach the Xcode performance report.
- **Energy** — Jetson Orin Nano or Snapdragon handset: measure mJ per image at 4 steps; compare to the 25-step baseline.
- **Red-team review**: hand the memo to a colleague who favors SDXL Turbo and ask them to find a prompt category where Turbo wins. Capture the counter-example; adjust the recipe (keep LCM as default, document the Turbo fallback).
