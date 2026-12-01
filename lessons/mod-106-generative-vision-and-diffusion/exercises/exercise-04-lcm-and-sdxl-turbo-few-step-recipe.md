# exercise-04: LCM and SDXL Turbo Few-Step Recipe

**Estimated effort:** 2 hours.

## Objective

Convert an existing SDXL pipeline from 30 steps to 2-4 steps using three different distilled variants — **LCM-LoRA**, **SDXL Lightning LoRA**, and **SDXL Turbo** — and ship a short memo defending the pick for a specific latency budget. The goal is to internalise the quality / step / license trade-off from chapter 04 by running it on your hardware.

A reviewer should be able to run the full bake-off in < 20 minutes on a 24 GB GPU.

## Prerequisites

- Chapters 01, 02, and 04 of this module.
- Chapter 06 — at least the CLIPScore + HPSv2 sections.
- `torch`, `diffusers`, `transformers`, `accelerate`, `peft`, `open_clip_torch`, `hpsv2`, `pandas`.
- A GPU with ≥ 12 GB VRAM. ≥ 24 GB preferred.
- The exercise-02 prompt set is reusable as your evaluation corpus.

## Problem statement

You are the computer-vision-engineer. Product wants **sub-second image generation on an L4** for an interactive demo. SDXL base at 30 steps is ~10 s on an L4 — way over budget. Your job: pick the right distilled variant, benchmark the quality drop, and defend the pick.

Compare **three distilled SDXL variants** at their recommended step counts, plus the undistilled SDXL base as the reference:

- **SDXL base** @ 30 DPM++ steps — reference / quality ceiling.
- **LCM-LoRA SDXL** @ 4 and 8 steps — composable, Apache-ish via SimianLuo/LCM.
- **SDXL Lightning LoRA** @ 2, 4, and 8 steps — composable, Apache-2.0.
- **SDXL Turbo** @ 1 and 4 steps — full-UNet checkpoint, Stability NC Research license.

Run each on **30 prompts** derived from a product requirement (reuse exercise-02's if applicable).

### Measurement 1 — Latency and VRAM per step budget

For each (model, step_count) pair, generate images for all 30 prompts and measure:

- End-to-end latency p50 / p95 over the 30 prompts.
- Peak VRAM.
- GPU utilisation (optional, via `nvidia-smi` samples).

### Measurement 2 — Quality metrics

For each (model, step_count) pair:

- **CLIPScore** (OpenAI CLIP-L) against the prompt, averaged over the 30 prompts.
- **HPSv2** score (v2.1) per image; mean, median, bottom-decile.
- Visual diff vs. the SDXL base at 30 steps: for 5 representative prompts, grid base vs. distilled side-by-side.

### Measurement 3 — Composition compatibility

Pick **two** of the three distillation methods that come as LoRAs (LCM-LoRA and SDXL Lightning LoRA). For each:

- Load a product-aesthetic LoRA on top (any community aesthetic LoRA will do — `ostris/super-cereal-sdxl-lora`, `goofyai/3d_render_style_xl`, whatever).
- Load a ControlNet (e.g., canny) on top.
- Generate 10 prompts with the triple-composition (distill-LoRA + aesthetic-LoRA + ControlNet).
- Verify the composition works and record the output.

You will find that **SDXL Turbo cannot do this cleanly** — it is a full-UNet replacement, so it does not compose with a LoRA the same way. Note this in the memo.

### Measurement 4 — License and shipping contract

For each candidate, record:

- Checkpoint SHA, LoRA SHA (if applicable).
- License text and URL.
- Scheduler required (`LCMScheduler`, Turbo's config override, etc.).
- Guidance scale (most will be 0.0 or 1.0; **do not** leave CFG at SDXL's default).

## Requirements

1. **One command / notebook** reproduces every measurement and writes a `results.md` and `images/` tree.
2. **Scheduler and CFG scale pinned per variant**. The #1 bug in this exercise is leaving `guidance_scale=7.5` on a distilled model — it either does nothing or regresses quality.
3. **Shared seed per prompt index** across all variants — otherwise variance across random seeds masks the quality signal.
4. **Memo (`memo.md`)** — one page — includes:
   - The latency budget (sub-second on L4).
   - The results table.
   - A **pick** with justification.
   - The composition-compatibility note (LoRA-shaped vs. full-UNet).
   - The license note.
   - A second-choice fallback if the pick is unavailable (checkpoint pulled, license changed).

## Starter guidance

- LCM-LoRA SDXL load pattern:
  ```python
  from diffusers import DiffusionPipeline, LCMScheduler
  pipe = DiffusionPipeline.from_pretrained(
      "stabilityai/stable-diffusion-xl-base-1.0",
      torch_dtype=torch.float16,
  ).to("cuda")
  pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)
  pipe.load_lora_weights("latent-consistency/lcm-lora-sdxl", adapter_name="lcm")
  # at inference: num_inference_steps=4, guidance_scale=1.0
  ```
- SDXL Lightning LoRA (`ByteDance/SDXL-Lightning`) comes in a few variants — `2step`, `4step`, `8step`. Pick based on the step count you're testing; each is a separate LoRA file.
- SDXL Turbo loads as a full pipeline:
  ```python
  from diffusers import AutoPipelineForText2Image
  pipe = AutoPipelineForText2Image.from_pretrained(
      "stabilityai/sdxl-turbo",
      torch_dtype=torch.float16,
  ).to("cuda")
  # at inference: num_inference_steps=1, guidance_scale=0.0
  ```
- For LoRA composition (Measurement 3): use `pipe.set_adapters(["lcm", "aesthetic"], adapter_weights=[1.0, 0.8])` to activate both LoRAs with weights.
- Warm the GPU once before benchmarking; first-run compilation on torch 2.x can be 5-10× slower than steady state.

## Acceptance criteria

A reviewer can:

1. Read the memo and understand which variant was picked, why, and what the quality cost is relative to SDXL base.
2. Reproduce the results table and `images/` grid with one command.
3. See evidence of the composition compatibility (LoRA-shaped composes cleanly; full-UNet does not).
4. Verify the pin: the memo specifies the scheduler, CFG, and step count that go with each pick.
5. See the failure mode when CFG is left at SDXL's default of 7.5 on a distilled model — a short appendix with a side-by-side example.

Self-check: in two sentences, explain *why* classifier-free guidance is baked into most distilled models and what that means for product-side CFG tuning. If you cannot, re-read chapter 04's "Why CFG behaves differently in distilled models" section.

## Stretch goals

- **Hyper-SD comparison**. Add Hyper-SDXL (`ByteDance/Hyper-SD`) to the bake-off; it is often slightly better than Lightning at the same step count.
- **FLUX.1-schnell counterpoint**. If your VRAM permits, add FLUX.1-schnell at 4 steps as a cross-backbone reference. Shows that an Apache-2.0 flow-matching distilled model is a real option.
- **Image-to-image + distilled**. Run SDXL Lightning LoRA in `img2img` mode at `strength=0.5`. Measure the latency and quality against full-prompt generation.
- **Deployment profile**. Write a FastAPI service that serves the picked distilled model with proper warmup, bounded concurrency, and a `/healthz` endpoint reporting the model SHA. Keep it < 150 lines.
- **Compile with `torch.compile`**. Benchmark steady-state latency with and without `torch.compile(mode="max-autotune")`. Report the delta — often another 10-30% on modern GPUs.
- **Reward-feedback demo (read-only)**. Pull one of the published preference-reward checkpoints (HPSv2 model) and compute per-generation rewards for all 30 prompts across variants. Build a histogram showing the distilled models' reward distribution vs. the base's — this previews chapter 06's statistical discipline.
