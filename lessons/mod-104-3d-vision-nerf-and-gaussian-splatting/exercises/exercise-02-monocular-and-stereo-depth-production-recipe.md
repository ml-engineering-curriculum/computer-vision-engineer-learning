# exercise-02: Monocular and Stereo Depth — The Production Recipe

**Estimated effort:** 4 hours.

## Objective

Ship a defended per-frame depth pipeline that fuses **monocular depth** (Depth Anything v2) with **stereo depth** (RAFT-Stereo or Selective-IGEV) on a public dataset you do not control, then produce a written analysis of where each source wins, where each fails, and how a downstream consumer should combine them.

This is the chapter 04 artefact — the concrete answer to "which depth stack ships, for what budget, with what failure handling."

## Prerequisites

- Chapter 02 (calibration + OpenCV + Kornia).
- Chapter 04 (depth estimation).
- Chapter 10 (perception contract) — your deliverable publishes depth under the contract.
- `torch`, `torchvision`, `kornia`, `transformers` (for Depth Anything v2 HF weights), or the [official repo](https://github.com/DepthAnything/Depth-Anything-V2).
- `opencv-python` for SGBM baseline + visualisation.
- GPU with ≥ 8 GB VRAM.

## Problem statement

Pick **one** dataset with ground-truth depth. Your produced depth maps + contract document get graded against that dataset.

- **A. KITTI 2015 stereo** ([page](https://www.cvlibs.net/datasets/kitti/eval_scene_flow.php?benchmark=stereo)) — outdoor driving, LiDAR-projected sparse GT, 200 stereo pairs.
- **B. Middlebury Stereo 2014** ([page](https://vision.middlebury.edu/stereo/data/scenes2014/)) — indoor high-quality GT, 23 scenes, high-res.
- **C. ScanNet v2** ([page](http://www.scan-net.org/)) — indoor RGB-D, dense GT (requires paper application for the full set; a subset ships without).
- **D. ETH3D low-res** ([page](https://www.eth3d.net/low_res_two_view)) — indoor + outdoor stereo pairs; the modern zero-shot stereo benchmark.

Then build the **four-stage artefact**.

### Stage 1 — Baseline: SGBM and RAFT-Stereo

- Run **`cv2.StereoSGBM`** with tuned parameters (window size, min disparity, max disparity based on dataset's baseline / focal / depth range).
- Run **RAFT-Stereo** (from [`princeton-vl/RAFT-Stereo`](https://github.com/princeton-vl/RAFT-Stereo)) or **Selective-IGEV** (CVPR 2024, [code](https://github.com/Windsrain/Selective-IGEV)).
- **Deliverable:** disparity maps + depth maps (metres) for both, per test image.

### Stage 2 — Monocular: Depth Anything v2

- Run Depth Anything v2 (relative) on the left image.
- All of A–D ship GT depth. Solve for scale + shift via least squares to align relative → metric. Report the recovered `(scale, shift)`.
- **Deliverable:** monocular metric depth per test image.

### Stage 3 — Fused depth + confidence

- Produce a fused depth: at each pixel, weighted average by confidence, where:
  - Stereo confidence = `exp(-LR_consistency_error / σ_s)`.
  - Monocular confidence = `exp(-|depth - stereo_depth| / σ_m)` scaled by a prior.
- Invalid-pixel sentinel: NaN. Do not blend with invalid.
- **Deliverable:** fused depth + fused confidence map per test image.

### Stage 4 — Evaluation + failure-mode report

- Compute **AbsRel**, **δ < 1.25**, and **invalid-pixel rate** for: SGBM, RAFT-Stereo (or S-IGEV), Depth Anything v2 (scale-aligned), fused.
- Compute the same metrics on **three failure-mode slices**: textureless regions (segment with `cv2.adaptiveThreshold` on variance), occluded regions (left-right disagreement), far-field (depth > `D_far` for your dataset).
- **Deliverable:** a Markdown `report.md` with a per-metric-per-slice table, three annotated qualitative failure cases, and a defended pick of which depth source "wins" each slice.

## Requirements

1. The pipeline is a single-command runnable script / notebook. Deterministic seed.
2. Report in `report.md` must include:
   - Dataset + split + number of test images.
   - Metrics table (rows: SGBM / RAFT-Stereo or S-IGEV / Depth Anything v2 / Fused; columns: AbsRel / δ<1.25 / invalid-rate × overall / textureless / occluded / far-field = 12 cells + overall row).
   - At least three qualitative failure cases with before / after overlays.
   - A **perception-contract snippet** (chapter 10 template) for the fused depth source — units, invalid-sentinel, confidence encoding, operating envelope.
   - A short "What I would ship" paragraph: given the data, what stack would you take to production and why.
3. Figures stored under `./figures/`; metrics JSON under `./metrics.json`.
4. Pin the version of Depth Anything v2 and RAFT-Stereo / S-IGEV used (SHA / tag).
5. Use metres and NaN-as-invalid everywhere.

## Starter guidance

- **Scale-shift fit** for monocular: `d_mono_metric = s · d_mono_rel + b`, solve LS against valid GT depths. If you solve just scale (no shift), it will underfit; if you solve `(s, b, c)` as a full affine of disparity, you over-fit; stick to `(s, b)`.
- SGBM tuning: `minDisparity = 0`, `numDisparities = multiple of 16`, `blockSize = 7-15`, `uniquenessRatio = 10`, `speckleWindowSize = 100`, `speckleRange = 2`. Dataset-specific tuning matters.
- For Middlebury 2014, the `.pfm` ground truth needs a PFM reader; the "half" image size variant is sufficient for this exercise and is 4× faster.
- For KITTI, mask invalid pixels (GT disparity == 0) before computing metrics; otherwise your `AbsRel` number is corrupted.
- Invalid-pixel handling is the #1 source of "my numbers look great, but my qualitative images are bad." Validate that your invalid count is plausible (< 10% for Middlebury full-visibility; up to 40% for KITTI sparse LiDAR).
- The fusion weighting is deliberately simple — don't over-engineer it; the exercise is to show you understand the sources' complementary failure modes.

## Acceptance criteria

A reviewer reading your `report.md` can:

1. Identify your dataset + model versions in under 30 seconds.
2. See per-source and per-slice numbers in one table.
3. Read a defended "ship what" paragraph tied to the numbers (not hand-wavy).
4. Verify three qualitative failure cases with inline images; the discussion names the mode (textureless / occlusion / far-field / reflective / specular / etc.).
5. See a perception-contract snippet that would compile under chapter 10's schema.
6. Challenge your choice on a slice (e.g., "why not just ship Depth Anything v2 alone on the far-field?") and find the answer in your text.

Self-check: pretend you are the `autonomy-engineer` peer who consumes this depth. What is the **one** question you would ask before trusting it in your planner? If it is not answered in `report.md`, keep writing.

## Stretch goals

- **Add Marigold** as a third monocular source and evaluate the boundary quality on the "textureless" slice; show whether it is worth the 10–50× inference cost.
- **Add FoundationStereo** (zero-shot stereo); test on a cross-domain dataset (train configuration intended for KITTI → eval on ETH3D or Middlebury). Measure zero-shot generalisation gap.
- **Export + latency on an edge target.** Export RAFT-Stereo or S-IGEV via ONNX to TensorRT; measure FP32 vs FP16 vs int8 latency on your target GPU. Add to `report.md`.
- **Self-supervised fine-tune.** Pick 1000 unlabelled stereo pairs from your dataset (hold out from eval); fine-tune the stereo net self-supervised (photometric loss) for a few hundred steps. Report the metric delta on the eval set.
- **Confidence calibration.** Fit a reliability diagram ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)) for your fused confidence output. Is confidence 0.8 actually correct 80% of the time?
- **Fit the chapter-10 perception contract** end-to-end for this depth module — not just a snippet — and get a peer to review it.
