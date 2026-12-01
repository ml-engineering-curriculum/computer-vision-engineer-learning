# exercise-06: FID / KID / CLIPScore Evaluation Plan

**Estimated effort:** 2 hours.

## Objective

Write, run, and defend the **one-page evaluation plan** from chapter 06 for a specific generative-model shipping decision — distilled-vs-base, fine-tune-vs-base, or SDXL-vs-FLUX. The plan + the reproducible harness + the baseline numbers is the shipping artefact.

The exercise has two deliverables: (1) the plan itself, before any generation; (2) the harness output. A reviewer should be able to read the plan, agree with the protocol, and then independently verify the numbers by running the harness.

## Prerequisites

- Chapter 06 of this module (the eval chapter).
- Any one of exercises 02 / 03 / 04 — this exercise evaluates a candidate from one of them.
- `torch`, `diffusers`, `clean-fid`, `torch-fidelity`, `open_clip_torch`, `hpsv2`, `image-reward`, `pandas`, `scipy`.
- ~5 GB disk for the reference COCO stats + generated images.

## Problem statement

Pick a **concrete shipping decision**. Examples:

- *"Does LCM-LoRA SDXL at 4 steps meet the quality bar to replace SDXL base at 30 steps for our product?"* (previously exercise-04).
- *"Does FLUX.1-schnell at 4 steps beat SDXL base at 30 steps on our product prompts?"* (exercise-02 territory).
- *"Does the ControlNet + IP-Adapter composed pipeline beat the text-only SDXL baseline on our structure-preservation task?"* (exercise-03 territory).

The decision determines your **baseline** (the thing-to-replace) and your **candidate** (the thing-under-eval).

### Part 1 — Write the plan, before generating anything

Write `plan.md` (one page, ≤ 500 words), with the six sections from chapter 06:

1. **Scope**. Checkpoints with SHAs, schedulers, step counts, resolutions.
2. **Prompt set**. Named corpus + size + how you selected it. Include at least 500 prompts; for a product-focused eval, mix 300 generic and 200 product-specific.
3. **Reference set**. For FID / KID. Dataset + preprocessing + sample count. For a standard eval use COCO val 30k (or a 5k slice if compute-limited).
4. **Metrics**. One per question. Library + pinned version.
   - Distribution: FID (clean-fid) + KID (torch-fidelity).
   - Conditioning: CLIPScore (OpenAI CLIP-L via `open_clip_torch`).
   - Preference: HPSv2.1 + ImageReward.
5. **Pass / fail bar**. Explicit deltas, not absolute numbers. E.g., "FID delta ≤ +2 vs base; CLIPScore ≥ 0.28; HPSv2 within 0.5 of base; ImageReward within 0.3."
6. **Statistical discipline**. Sample count, seeds, bootstrap CI, failure-case review protocol.

Submit the plan before Part 2.

### Part 2 — Build the harness

Build an evaluation script (`run_eval.py`) that:

- Takes a YAML config pointing at a baseline and a candidate.
- Generates N (≥ 500) images per model from the prompt set with fixed seed.
- Computes **all four metric families** on the outputs.
- Writes a `results.json` with per-prompt and aggregate scores + 95% bootstrap CIs.
- Writes a `results.md` with a comparison table.
- Writes an `images/` tree for human review.

Pin everything:

- `clean-fid` version and `mode="clean"` setting.
- `torch-fidelity` version.
- `open_clip_torch` version + CLIP checkpoint + preprocessor.
- `hpsv2` version (v2.1).
- `image-reward` checkpoint SHA.
- COCO reference-statistics file hash (use `cleanfid.fid.make_custom_stats` to pre-compute once).

### Part 3 — Run and report

- Run the harness on the baseline and the candidate.
- Report the numbers in a markdown table.
- Attach a **failure-case appendix**: the 10 worst prompts (lowest CLIPScore or HPSv2) for the candidate. Annotate why each failed — attribute binding, aesthetic, count, text rendering.
- Make the **ship / no-ship recommendation** based on the pass/fail bar from the plan. Not a new bar invented post-hoc.

### Part 4 — Defend the plan under adversarial review

Imagine a skeptical PM / senior staff engineer reading your plan + results and asking:

- "Your FID dropped 1.5; is that real or noise?" → You answer with the bootstrap CI.
- "HPSv2 looks fine but ImageReward is down. Which one do we trust?" → You name the disagreement and propose a 50-sample human eval as tiebreak.
- "Are you sure your FID isn't an artefact of the reference-stats mismatch?" → You answer with the pinned `clean-fid` mode + the reference-stats hash.
- "What does it look like on the long tail?" → You answer with the bottom-decile CLIPScore / HPSv2.

Write these Q&A exchanges into a 1-page appendix in the memo. Keep them short — the point is to show you anticipated the review.

## Requirements

1. **`plan.md`** (written and committed *before* any generation run).
2. **`run_eval.py`** harness + `eval_config.yaml` — one command runs the full pipeline.
3. **Pinned library versions** in `requirements.txt`. All metric libraries are version-sensitive; pin exact versions.
4. **Pinned reference stats** — a `.npz` file produced once per dataset, committed to the repo (it's small).
5. **`results.json`** with per-prompt scores (NOT just aggregates). Reviewers need to be able to re-slice the data.
6. **Bootstrap CIs** on every aggregate score.
7. **Failure-case appendix** with 10 worst prompts for the candidate, annotated.
8. **Ship / no-ship recommendation** tied to the pre-written pass/fail bar.
9. **Q&A appendix** with 5 adversarial questions and your answers.
10. **Hand-off hook**: name the `ai-eval-engineer` work this plan does NOT do (online eval, LLM-as-judge, CI gating) — this is chapter 06's handoff contract.

## Starter guidance

- `clean-fid` reference setup — do it once and cache:
  ```python
  from cleanfid import fid
  fid.make_custom_stats(name="coco5k", fdir="/data/coco/val5k", mode="clean")
  score = fid.compute_fid(gen=my_generator_fn, num_gen=5000, dataset_name="coco5k", mode="clean", seed=42)
  ```
- `torch-fidelity` provides FID + KID + Precision/Recall in one call. Useful for cross-check against `clean-fid`.
- CLIPScore via `open_clip_torch`:
  ```python
  import open_clip
  model, _, preprocess = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
  # L2-normalise both embeddings; cosine = dot product on unit vectors; scale by 2.5
  ```
- HPSv2:
  ```python
  import hpsv2
  score = hpsv2.score(image, prompt, hps_version="v2.1")
  ```
- ImageReward:
  ```python
  import ImageReward as RM
  model = RM.load("ImageReward-v1.0")
  reward = model.score(prompt, image)
  ```
- Bootstrap CI (1000 resamples is enough for stability):
  ```python
  import numpy as np
  def bootstrap_ci(vals, n_boot=1000, alpha=0.05):
      vals = np.asarray(vals); n = len(vals)
      means = np.array([np.mean(np.random.choice(vals, n, replace=True)) for _ in range(n_boot)])
      return float(np.quantile(means, alpha/2)), float(np.quantile(means, 1 - alpha/2))
  ```

## Acceptance criteria

A reviewer can:

1. Read the plan **before** seeing the numbers and agree with the protocol — scope, prompts, reference, metrics, bar, discipline.
2. Run the harness with one command and reproduce the metric numbers within bootstrap-CI tolerance.
3. Read the results table and see the ship / no-ship recommendation matched to the pre-written pass/fail bar.
4. Scan the failure-case appendix and understand the candidate's weak points.
5. Read the Q&A appendix and feel that the typical adversarial objections were anticipated and answered.
6. Identify the three things the plan explicitly does NOT do — the hand-off scope to `ai-eval-engineer`.

Self-check: in two sentences, explain *why* a FID computed with PIL's bilinear resize is not comparable to a FID computed with OpenCV's bilinear resize, and what you did about it. If you cannot, re-read chapter 06's "The clean-fid / torch-fidelity pin" section and Parmar et al. 2022.

## Stretch goals

- **Precision / Recall split**. Add `kynkaanniemi` Precision/Recall from `torch-fidelity` to the harness. If FID improves but precision drops, the candidate is sacrificing fidelity for coverage — report this cleanly.
- **TIFA attribute-binding eval**. Add a VQA-based attribute-binding score on a 50-prompt attribute-binding subset. Shows the CLIPScore blind spot from chapter 06.
- **PickScore as a third preference metric**. If all three preference metrics (HPSv2, ImageReward, PickScore) agree, your confidence should rise; if any two disagree, that's the human-eval tiebreak trigger.
- **Human eval**. Set up a small (50 prompts × 3 raters) head-to-head comparison via a [Label Studio](https://labelstud.io/) or Google-Form-style tool. Compare raters' preference to the HPSv2 / ImageReward / PickScore rankings. This is where you discover the metric calibration on your prompts.
- **Video eval via VBench**. If your candidate is a video-diffusion model, port the harness to VBench's 4-6 most product-relevant dimensions. Drop FID / KID (they don't naturally apply to video).
- **Safety / bias eval appendix** (cross-chapter preview with mod-108). On a 200-prompt bias-probe set, compute skin-tone / gender / age distribution over neutral prompts. Not chapter-06 scope strictly; worth including as a hand-off signal.
- **Pre-registered analysis**. Commit your plan + `pass/fail` bar to the repo with a timestamp **before** running the harness. This is the pre-registration discipline from academic eval; it stops post-hoc goal-moving.
