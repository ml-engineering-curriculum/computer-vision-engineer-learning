# exercise-02: SDXL and FLUX.1 Backbone Choice

**Estimated effort:** 2.5 hours.

## Objective

Ship a **one-page backbone-choice memo** — a reproducible head-to-head between SDXL 1.0 base, SD 3.5 Medium (or Large if your VRAM permits), and FLUX.1-schnell / FLUX.1-dev for a specific product requirement. The memo should defend the staff-level pick with numbers from your own measurement, not with leaderboard quotes.

A reviewer should be able to run the benchmarking harness in < 30 minutes on an A100 / H100 (or on a GPU-rental with a 40+ GB card; FLUX.1-dev at fp16 does not fit on a 24 GB card without offload).

## Prerequisites

- Chapters 01 and 02 of this module.
- Chapter 06 — at least a skim; you will compute CLIPScore and optionally HPSv2.
- `torch`, `diffusers` (pinned version), `transformers`, `accelerate`, `clip` or `open_clip`, `hpsv2`, `pandas`.
- Access to a GPU with ≥ 40 GB VRAM for the full matrix; ≥ 24 GB with CPU offload is workable; ≤ 16 GB restricts you to SDXL + FLUX.1-schnell (skip FLUX-dev / SD 3.5 Large).

## Problem statement

Pick a **product requirement** — a concrete, one-sentence description of what the model is being hired for. Examples (pick one or substitute your own):

- *"Generate thumbnail hero images for product tiles — 1024×1024, 10 variations per product, a short noun-phrase prompt is the only input."*
- *"Illustrate step-by-step cooking recipes — 1024×1024, 4-6 panels, longer compositional prompts with text ('step 2: dice onions')."*
- *"Produce portrait-orientation art for a children's storybook — 896×1152, long sentence-level prompts, consistent whimsical aesthetic."*

The product requirement determines your prompt set and your pass / fail bar.

Compare **at least three backbones**:

- Required: SDXL 1.0 base.
- Required: **either** SD 3.5 Medium **or** FLUX.1-schnell (the Apache-2.0 open path).
- Required: **either** FLUX.1-dev (if non-commercial license is acceptable for the eval) **or** a second configuration of SDXL (base+refiner, or base at a different step / CFG).
- Optional: SD 3.5 Large.

For each backbone, run four measurements on a **shared 60-prompt set** you derive from the product requirement.

### Measurement 1 — Fixed-budget generation quality

- Pick a step count and CFG that each paper / model card recommends; record them per backbone. Do NOT use the same step count across models — the point is to compare each at its own paper-recommended budget.
- Generate one image per prompt per backbone with a **shared seed** (seed=42 per prompt).
- Save all images under `out/<backbone>/<prompt_idx>.png`.

### Measurement 2 — Equal-latency generation quality

- Benchmark end-to-end latency (prompt → first pixel → full image) on your hardware for each backbone at its default config.
- Pick a **target latency** (say, 4 seconds). For each backbone, pick the step count that comes in at or below that latency (SDXL may do 25 steps; FLUX.1-dev may only do 10; FLUX.1-schnell may do 4).
- Re-generate the 60 prompts under the equal-latency config. Save under `out/eql/<backbone>/*.png`.

### Measurement 3 — Prompt-fidelity metrics

For both measurement runs, compute:

- **CLIPScore** against the prompt. Use OpenAI CLIP-L for comparability with published numbers.
- (Optional but recommended) **HPSv2** score per image. Pin the version (v2.1).
- Aggregate: mean, median, and bottom-decile per backbone.

### Measurement 4 — License, VRAM, and latency profile

- Record the license text / URL for each checkpoint.
- Measure peak VRAM on your hardware (`torch.cuda.max_memory_allocated`).
- Record the p50 and p95 end-to-end latency over 20 warm-cache runs per backbone.

## Requirements

1. **One command** (`python run_bakeoff.py --config bakeoff.yaml`) runs all four measurements and writes `results.json`, `results.md`, and `images/`.
2. **Pinned Diffusers version** in `requirements.txt`. Scheduler behaviour changes between minor versions — your results must be reproducible.
3. **Pinned CLIP checkpoint** for CLIPScore (OpenAI ViT-L/14 and its canonical preprocessor).
4. **A `prompts.txt` file** of 60 prompts you derived from the product requirement. Keep them real; do not cherry-pick for one model.
5. The memo (`memo.md`) is **one page** and contains:
   - The product requirement sentence.
   - The three backbones compared.
   - A `results` table with metrics and VRAM / latency.
   - A **pick**, with 2-3 sentences of justification tied to the product requirement.
   - A **license footnote** noting the restrictions and the escape hatch (what you would switch to if the pick's license becomes a problem).
6. **License-aware harness**: FLUX.1-dev is non-commercial; your memo must acknowledge this if you include it.

## Starter guidance

- Diffusers' `StableDiffusionXLPipeline`, `StableDiffusion3Pipeline`, and `FluxPipeline` are the canonical loaders. Use `torch_dtype=torch.float16` for SDXL, `torch_dtype=torch.bfloat16` for SD 3 / FLUX (bf16 is often more stable for flow-matching).
- For FLUX.1-dev at ≤ 24 GB, use `pipe.enable_model_cpu_offload()` and `pipe.enable_sequential_cpu_offload()`. Expect latency to rise substantially.
- The default schedulers per backbone:
  - SDXL → `DPMSolverMultistepScheduler` with `algorithm_type="dpmsolver++"`, `solver_order=2`, `use_karras_sigmas=True`, 25-30 steps, CFG 6-7.
  - SD 3 / 3.5 → `FlowMatchEulerDiscreteScheduler` (default), 28 steps, CFG ~5.
  - FLUX.1-dev → `FlowMatchEulerDiscreteScheduler`, 20 steps, `guidance_scale=3.5` (FLUX uses baked guidance + a scalar).
  - FLUX.1-schnell → `FlowMatchEulerDiscreteScheduler`, 4 steps, `guidance_scale=0.0`.
- CLIPScore reference: use `open_clip_torch` with `ViT-L-14` + `openai` weights, cosine similarity on L2-normalised embeddings, scaled by 2.5.
- Warm the cache once before benchmarking latency. First-run compilation on torch 2.x can be 10× slower than steady state.
- Record `torch.cuda.max_memory_allocated` immediately after each pipeline call; reset with `torch.cuda.reset_peak_memory_stats` between runs.

## Acceptance criteria

A reviewer can:

1. Read the one-page memo and understand which backbone won, on which product requirement, under which metrics.
2. Reproduce the results table by running one command on their own hardware (expect numeric drift within a few percent due to hardware / scheduler nondeterminism).
3. Look at the `out/` grid — the images should let them eyeball-verify the memo's recommendation.
4. Flag the license caveats: your memo should make clear which pick needs which license and what the fallback is.
5. See the **fixed-budget vs. equal-latency** comparison and understand the trade: FLUX.1-dev may win on fixed-budget quality, but SDXL may win on equal-latency once its 25-step is matched against FLUX's 10-step.

Self-check: in two sentences, explain *why* FLUX.1-dev's prompt-following typically beats SDXL's — pointing at T5-XXL as the proximate cause. If you cannot, re-read chapter 02's SD 3 / FLUX sections.

## Stretch goals

- **Add SD 1.5** to the bake-off as a low-cost baseline. On short-prompt product requirements, the gap to SDXL is smaller than you may expect; worth measuring.
- **Negative-prompt stress test**. For SDXL, write 10 prompts of the form "a X without Y" and measure how often each model respects the negation. Expect SDXL to fail on most; FLUX / SD 3 to do better.
- **Text-rendering stress test**. 20 prompts of the form "a sign that says '<word>'" with varying word lengths and complexities. Score with a text-detection + OCR pipeline (`easyocr` or Tesseract). This is where FLUX / SD 3 pull dramatically ahead.
- **Multi-aspect test**. Repeat the top-5 prompts at 1024×1024, 768×1344 (portrait), and 1344×768 (landscape). Verify that each backbone respects the target aspect without major artefacts.
- **VRAM sensitivity**. Quantise FLUX.1-dev's T5 encoder to int8 via `bitsandbytes` or [`optimum-quanto`](https://github.com/huggingface/optimum-quanto); re-benchmark VRAM and quality. This is often the move that makes FLUX fit on a 16 GB card.
- **Reference-upper-bound**. Pick 10 prompts; run them against an API model (Imagen 3 / DALL-E 3 / Midjourney) and compute the CLIPScore / HPSv2 delta. Report "how close to the ceiling is my pick?"
