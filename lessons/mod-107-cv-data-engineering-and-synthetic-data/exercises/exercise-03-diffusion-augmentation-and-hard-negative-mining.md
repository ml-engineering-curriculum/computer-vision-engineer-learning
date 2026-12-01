# exercise-03: Diffusion Augmentation and Hard-Negative Mining

**Estimated effort:** 2 hours.

## Objective

Build and evaluate a **generative-augmentation pipeline** using SDXL inpainting as the augmentation operator (chapter 04), then combine it with **hard-negative mining** (chapter 03) on a small detection task. Measure the lift of each on a held-out slice relative to a baseline trained only on real + Albumentations augmentation.

The target is to understand when diffusion augmentation helps, when it hurts, and how to catch the failure modes (mode collapse, spurious-correlation amplification, label-image drift) before they poison a training set.

## Prerequisites

- Chapters 03 and 04 of this module. A pass over the inpainting portion of [mod-106's chapter 03](../../mod-106-generative-vision-and-diffusion/03-controllable-generation-controlnet-adapters-inpainting.md) is useful.
- A small labelled detection dataset. Pascal VOC-2007 or a 1000-image slice of COCO is plenty; a custom small dataset works if you have one. Target: 500–2000 training images, 5–10 classes.
- `torch`, `diffusers`, `transformers`, `albumentations`, `pycocotools`, `fiftyone` (optional but recommended), `open_clip_torch` (for the drift audit).
- A GPU with ≥ 16 GB VRAM for SDXL inpainting at 1024×1024; for 8 GB VRAM use a distilled variant (LCM-SDXL or SDXL-Lightning) at 512×512.
- At least one trained detection baseline you can retrain quickly (YOLOv8n via Ultralytics or Detectron2 Faster R-CNN R50-FPN at 1x schedule).

## Problem statement

### Part 1 — The baseline

Train a detection baseline on your labelled dataset with **only real images + a standard Albumentations policy** (chapter 04's default: flip, colour jitter, random scale, random crop, Mosaic if your framework supports it). Record:

- Overall mAP@0.5 and mAP@0.5:0.95 on the test set.
- Per-class AP.
- Any slice-specific metrics relevant to your dataset.

Commit the trained weights as `baseline.pt`.

### Part 2 — The SDXL-inpainting augmentation operator

Build a Python module `augment/diffusion_bg_resynth.py` that:

1. Loads SDXL-inpainting via [`AutoPipelineForInpainting`](https://huggingface.co/docs/diffusers/main/en/api/pipelines/auto_pipeline). Model id: `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` (or FLUX.1-fill / SDXL-Lightning-inpaint if VRAM-constrained).
2. Takes a training image + its bounding-box annotations.
3. Computes a **background mask** — everything *outside* the bounding boxes, dilated by 16 px to avoid edge halos.
4. Generates a resynthesised background using a prompt drawn from a **prompt bank** you define:
   ```
   prompt_bank = [
       "parking lot at dusk, long shadows, overcast sky",
       "wet pavement reflecting city lights, nighttime, light rain",
       "snow-covered street, cloudy daylight, fog in the distance",
       "dirt road, bright midday sun, dry dust in the air",
       # ... 8-15 total; vary weather, time-of-day, lighting
   ]
   ```
5. Returns the resynthesised image **with original bounding boxes unchanged** (the foreground pixels are preserved).

Generate **synthetic copies of 25% of your training set** — one synthetic variant per image, prompt chosen at random from the bank. Cache to disk (offline generation; this is the chapter-04 recipe). If using SDXL at 25 steps on a single GPU, budget 1-3 ms per image × images = a few hours; use a distilled variant to speed up.

### Part 3 — The generative-augmentation audit (do not skip)

Before training on the synthetic data, run three audits:

1. **Feature-space drift.** Encode all real-background crops and all synthetic-background crops with CLIP ViT-L/14. Compute Fréchet distance between the two distributions. Report the number. A large value (> 150 or so; task-specific) is a red flag.
2. **Mode-collapse check.** For each prompt in the bank, generate 20 outputs with different seeds on a fixed image. Visually compare. If the 20 outputs look suspiciously similar, note the mode collapse.
3. **Spurious-correlation check.** For 50 random synthetic images, bin the background prompt ("night" vs "day" vs "snow") and count how often a detectable artifact (streetlight, puddle, snow pile) appears. If one prompt always adds the same salient feature, flag it.

Report the three audits in `aug_audit.md` — half a page, plus the three numbers / plots.

### Part 4 — Train with the generative-augmented set

Retrain the detector on the **union of the real training set and the synthetic set**. Keep every other hyperparameter identical to the baseline — same model, epochs, optimiser. Measure mAP again. Commit as `aug_diffusion.pt`.

### Part 5 — Hard-negative mining layer

Run the baseline model (`baseline.pt`) on an **unlabelled pool** (the test-time unlabelled images from your dataset if available; otherwise a held-out 1000-image subset of the train set). For each image, compute:

- **TTA disagreement score**: run inference with and without horizontal flip (and optionally ±10% scale). Count the IoU-mismatched boxes between the two forward passes. High-disagreement images are candidates for hard negatives.
- **Low-confidence-high-score score**: count the number of predictions with score in `[0.3, 0.5]` — the "almost confident" regime where detectors fail. High counts indicate ambiguous data.

Pick the top 200 images by a weighted combination (0.5 × TTA + 0.5 × low-conf). These are your hard-negative candidates. In a real programme they'd be sent for labelling; for this exercise, if they already have GT labels, add them to the training set and retrain.

Train again. Commit as `aug_diffusion_plus_hnm.pt`.

### Part 6 — The report (`report.md`, ≤ 2 pages)

A comparison table of the three models on the same test set:

| Model | mAP@0.5 | mAP@0.5:0.95 | per-class AP (one column per class) |
|---|---|---|---|
| `baseline` | | | |
| `aug_diffusion` | | | |
| `aug_diffusion_plus_hnm` | | | |

Then:

- A paragraph on which augmentation helped, which classes benefited, which regressed.
- The three audit numbers from Part 3, with your interpretation.
- A paragraph on **when you would ship this to production** and when you would not. This is the real engineering judgement.
- A paragraph on **what you would hand off** to the `fine-tuning-engineer` peer if you decided you needed a DreamBooth-fine-tuned inpainter for your long-tail classes (chapter 05). Name the artefacts.

## Requirements

1. **The augmentation module** (`augment/diffusion_bg_resynth.py`) must preserve the original bounding boxes bit-identically. Verify by comparing box coordinates before and after.
2. **The audit must run before training** on synthetic data, not after. This is the non-negotiable guardrail from chapter 04.
3. **The prompt bank must be committed** as a file, not hard-coded in the module. It's a versionable artefact.
4. **A `requirements.txt`** with pinned versions of `diffusers`, `torch`, model-training framework, `open_clip_torch`.
5. **Cached synthetic images** (or a script to regenerate them) — the generation is slow; the training runs should not re-invoke the inpainter.
6. **Three comparison runs**, same hyperparameters otherwise.

## Starter guidance

- SDXL-inpaint at `strength=0.99` resynthesises the masked region completely. Lower strengths keep part of the original — useful for subtle augmentation, less dramatic for background change.
- The mask must be a single-channel white-on-black PIL image at the same resolution as the input. White = resynthesise; black = keep.
- Dilate the mask by 16 px (OpenCV `cv2.dilate`) — if the mask is perfectly tight to the bounding boxes, you'll get a visible seam.
- Use [`accelerate`](https://github.com/huggingface/accelerate) or `pipe.enable_model_cpu_offload()` if VRAM is tight.
- For the drift audit, 1000 real + 1000 synthetic crops is enough to compute a stable CLIP-feature Fréchet distance via [`clean-fid`](https://github.com/GaParmar/clean-fid) with `custom_image_tranform` set.
- For hard-negative mining, `ultralytics.YOLO` has a `.predict(augment=True)` that does TTA under the hood. Use it or roll your own.
- Keep the synthetic-fraction modest (25%) — higher fractions risk the "diffusion-slop poisoning" failure mode from chapter 04. If your audit numbers come back clean, you *could* push to 50% as a stretch.

## Acceptance criteria

A reviewer can:

1. Run the augmentation module on one image and see a plausibly-plausible background-resynthesised version with the same foreground objects.
2. Read the audit report (`aug_audit.md`) and see the three numbers plus a go/no-go verdict.
3. Read the comparison table and see the delta between baseline, +diffusion-aug, and +diffusion-aug+HNM.
4. Read the report's ship / no-ship paragraph and understand the reasoning.
5. Identify the hand-off artefacts to `fine-tuning-engineer` from Part 6.

Self-check: in two sentences, explain *why* the "no-op augmentation" (resynthesise background but prompt-steer toward the training-set mode) can still hurt generalisation. If you cannot, re-read chapter 04's generative-augmentation failure-modes section.

## Stretch goals

- **ControlNet-depth grounding.** Use ControlNet-depth to constrain the background resynthesis to match the depth structure of the original. Expect less wild variation, higher label alignment.
- **LCM-LoRA distillation.** Swap the vanilla SDXL-inpaint for LCM-SDXL at 4 steps. Measure the speedup and the quality delta via the audit metrics.
- **Object-resynthesis pattern.** Mask a *foreground* bounding box (not the background) and resynthesise with a class-specific prompt ("a dented silver sedan with rust patches"). Compare mAP; expect intra-class diversity gains if the class is long-tailed, drift otherwise.
- **FiftyOne integration.** Load the real + synthetic dataset into FiftyOne (chapter 06). Visualise the feature-space UMAP with `compute_visualization`. Colour by `real_or_synth`. Expect to see clustering — that's your drift audit at eye level.
- **Combined with active learning.** Run exercise-02's BALD on the hard-negative-mining candidates. Expect BALD and your TTA-disagreement score to correlate strongly on items with class ambiguity.
- **Prompt-bank diversity.** Grow the prompt bank to 50 variations across weather / time / lighting. Rerun the mode-collapse audit. Is diversity higher? Does mAP on rare slices improve?
