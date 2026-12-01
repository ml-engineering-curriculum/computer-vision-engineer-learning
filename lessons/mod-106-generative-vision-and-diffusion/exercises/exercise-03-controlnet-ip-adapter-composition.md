# exercise-03: ControlNet + IP-Adapter Composition

**Estimated effort:** 3 hours.

## Objective

Build a **controllable text-to-image pipeline** on SDXL that composes **(a)** one ControlNet for spatial structure, **(b)** one IP-Adapter for reference-image style, and **(c)** optionally an inpainting mask — and tune the scale knobs on a 20-prompt evaluation set. The deliverable is the composed pipeline plus a short "control-knob report" showing what each knob does at the margin.

A reviewer should be able to run the pipeline and reproduce the knob-sweep figures in < 30 minutes on an A100 / H100 (or 24 GB consumer card with CPU offload).

## Prerequisites

- Chapters 02 (SDXL) and 03 (controllable generation) of this module.
- `torch`, `diffusers`, `transformers`, `accelerate`, `controlnet_aux`, `insightface` (for a stretch goal), `pillow`.
- Access to a GPU with ≥ 12 GB VRAM. ≥ 24 GB is comfortable for the full three-adapter stack.
- 20 real photos / source images that match a plausible product (e-commerce photos, portraits, architecture shots — whatever you can acquire with the right to use).

## Problem statement

Pick a **product scenario** that has both a structural constraint and an aesthetic reference. Examples:

- *"Restyle real-estate photos in a watercolour aesthetic while preserving the building's architecture."* → ControlNet-depth + IP-Adapter on a watercolour reference.
- *"Produce poster art of real people in a comic-book style while preserving pose."* → ControlNet-openpose + IP-Adapter on a comic-style reference.
- *"Turn product photos into on-brand marketing imagery that respects the product's silhouette."* → ControlNet-canny + IP-Adapter on a brand reference board.

Any scenario with an explicit structure + an explicit aesthetic qualifies.

### Part 1 — Baseline (text-only SDXL)

- Write 20 prompts tied to your scenario and generate one image per prompt with SDXL 1.0 base, DPM++2M Karras, 30 steps, CFG 7.
- These are your **baseline** — the reference against which the controlled pipeline must prove its value.

### Part 2 — ControlNet alone

- Pick one ControlNet conditioner appropriate to your scenario (e.g., `diffusers/controlnet-depth-sdxl-1.0`, `diffusers/controlnet-canny-sdxl-1.0`, `thibaud/controlnet-openpose-sdxl-1.0`).
- Extract the conditioning from your 20 source photos with the **correct preprocessor** (listed in the model card).
- Generate 20 images at `controlnet_conditioning_scale ∈ {0.5, 0.75, 1.0}`. That is 60 images total.
- Grid them for eyeball review: columns = scale, rows = prompt.

### Part 3 — IP-Adapter alone

- Load the SDXL IP-Adapter (`h94/IP-Adapter`, `sdxl_models/ip-adapter_sdxl.bin`).
- Pick 2-3 reference style images that match your scenario's aesthetic.
- For each prompt + each reference, generate one image at `ip_adapter_scale ∈ {0.3, 0.6, 0.9}`. That is 20 × 2 × 3 = 120 images (pick a subset if cost is an issue).
- Grid them to see how `ip_adapter_scale` moves the output from "prompt-driven with hint of reference" to "reference-copy-ish."

### Part 4 — Composed pipeline

- Compose both: SDXL + ControlNet (your chosen conditioner) + IP-Adapter (your chosen reference).
- Run a **2×2 scale sweep**: `controlnet_conditioning_scale ∈ {0.6, 0.9}` × `ip_adapter_scale ∈ {0.3, 0.6}`.
- Generate 20 × 4 = 80 images.
- Record latency per image and peak VRAM.

### Part 5 — Control-knob report

Write a short Markdown report (~1 page) that:

- Names your scenario and the adapter picks.
- Shows a 2×2 grid of representative images from Part 4.
- Describes **what each knob does** in plain language ("raising `controlnet_conditioning_scale` locks pose but reduces prompt adherence; raising `ip_adapter_scale` pushes the output toward the reference image's palette and texture; the two compete above 0.8+0.8").
- Picks a **default knob setting** for shipping, and justifies it.
- Reports the latency and VRAM profile at that default.

## Requirements

1. **One command or notebook** (`python run_controls.py --config controls.yaml` or `controls.ipynb`) reproduces all four runs.
2. **All ControlNet preprocessors must come from `controlnet_aux`**, called from your code — not hand-rolled. The preprocessor must match the ControlNet's model card.
3. **Adapter scales must be explicit arguments**, not buried defaults. The whole exercise is about tuning them.
4. **Fixed seed per (prompt_idx)**. Changing the ControlNet scale must not change the random seed; the only way to see the knob's effect is to hold noise fixed.
5. **Record the composition contract** in the report:
   - Base model, SHA.
   - ControlNet model, SHA, preprocessor SHA.
   - IP-Adapter model, SHA, reference image hash.
   - Scheduler, step count, CFG.
   - Chosen default scales.
6. The report must explicitly state **what would make you reach for LoRA fine-tuning** instead of (or in addition to) the adapter composition — that is, the handoff signal to `fine-tuning-engineer`.

## Starter guidance

- Diffusers' canonical loader for the composed pipeline:
  ```python
  from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel
  controlnet = ControlNetModel.from_pretrained("<your-controlnet>", torch_dtype=torch.float16)
  pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
      "stabilityai/stable-diffusion-xl-base-1.0",
      controlnet=controlnet,
      torch_dtype=torch.float16,
  ).to("cuda")
  pipe.load_ip_adapter("h94/IP-Adapter", subfolder="sdxl_models", weight_name="ip-adapter_sdxl.bin")
  pipe.set_ip_adapter_scale(0.5)
  ```
- For depth: use `DepthAnythingV2Detector` only if your ControlNet's model card lists it; otherwise stick to `MidasDetector`.
- Keep `num_inference_steps = 25-30`, `guidance_scale = 6-7`. Large CFG plus high adapter scales is the cocktail that produces oversaturated outputs.
- `control_guidance_start = 0.0`, `control_guidance_end = 0.8` is a good default — dropping ControlNet in the last 20% of steps lets the base's prior express detail.
- For reproducibility: pass `generator=torch.Generator("cuda").manual_seed(seed)` and pin `seed` per prompt index.
- To visualise the composed pipeline's effect, show the base-only image, the ControlNet-only image, the IP-Adapter-only image, and the composed image for the **same prompt + seed**.

## Acceptance criteria

A reviewer can:

1. Run the harness end-to-end and reproduce the 2×2 grid and the latency / VRAM numbers.
2. Look at the Part 2 / 3 grids and **see** the knob's monotonic effect (ControlNet scale → fidelity to spatial conditioning; IP-Adapter scale → fidelity to reference).
3. Read the one-page report and get a shipping recommendation with explicit numbers.
4. Verify the composition contract — pipeline component SHAs, scheduler config, default scales — as a reproducible manifest.
5. Understand the hand-off trigger: if the adapter stack can't close the aesthetic gap on your 20 prompts, you reach for `fine-tuning-engineer` with a documented request.

Self-check: in two sentences, explain *why* ControlNet's zero-conv initialisation makes it safe to attach a trainable branch to a frozen base model. If you cannot, re-read chapter 03's ControlNet section.

## Stretch goals

- **Multi-ControlNet**. Add a second conditioner (e.g., pose + canny, or depth + segmentation). Measure how the two compete; show that the sum of scales rarely wants to exceed 1.2.
- **IP-Adapter-FaceID or InstantID**. Adapt the pipeline to use a face identity reference instead of a generic style reference. Carefully: this introduces deepfake / consent risks — do this only on your own face, a licensed model, or synthetic identities. Report on the identity-preservation quality vs. standard IP-Adapter.
- **Inpainting composition**. Load an SDXL inpainting model and add ControlNet + IP-Adapter on top. Mask a specific region of each source photo and generate re-styled inpaints. This is the realistic "edit this product photo" product shape.
- **LCM-LoRA + adapters**. Load the LCM-LoRA SDXL on top of the composed pipeline; re-run at 4-step inference. Measure the quality / latency trade — this is what a 4-step controllable pipeline looks like in production. (This exercise previews chapter 04.)
- **Consent + provenance**. Add a small mock "C2PA signing" step that writes a provenance JSON per output. Not full C2PA (that needs a cert) — but demonstrate the hash + prompt + model-SHA ledger.
- **Preprocessor mismatch demonstration**. Intentionally feed `DepthAnythingV2` depth into a ControlNet trained on `MidasDetector` depth. Show the degraded output; this is the chapter-03 "the preprocessor is part of the contract" lesson made concrete.
