# exercise-05: Instant-NGP NeRF — Scene Reconstruction Walkthrough

**Estimated effort:** 4 hours.

## Objective

Capture (or download) a real-world scene, run SfM to recover poses, and train a NeRF using **two methods** — Nerfacto (the nerfstudio default) and Instant-NGP (either the NVIDIA C++ reference binary or the nerfstudio port) — then evaluate both against held-out views and write a defended comparison.

This is the chapter 08 artefact: ship a NeRF with your own data on the production-standard harness.

## Prerequisites

- Chapter 05 (COLMAP SfM) and chapter 08 (NeRF, Instant-NGP, nerfstudio).
- GPU with ≥ 12 GB VRAM (24 GB recommended for larger scenes). A recent CUDA toolkit.
- [nerfstudio](https://docs.nerf.studio/) installed; [`tiny-cuda-nn`](https://github.com/NVlabs/tiny-cuda-nn) builds OK against your CUDA version.
- Optionally: the [NVIDIA Instant-NGP C++/CUDA binary](https://github.com/NVlabs/instant-ngp).
- A smartphone or camera for capture, or a pre-posed dataset.

## Problem statement

Pick **one** capture source.

- **A. Your own capture.** 50–200 photos of a single, static, textured object (small scene or room). Follow nerfstudio's [capture best practices](https://docs.nerf.studio/quickstart/data_conventions.html) — 60–70% overlap, varying viewpoints, no motion blur, no aggressive auto-exposure.
- **B. Public scene.** Use one of the Mip-NeRF 360 scenes ([page](https://jonbarron.info/mipnerf360/)) — `bicycle`, `bonsai`, `counter`, `garden`, `kitchen`, `room`, `stump`. These are the standard outdoor / indoor benchmark scenes.

Then run the **four-stage** workflow.

### Stage 1 — Data pipeline

- Run `ns-process-data images --data <raw> --output-dir <scene>` (which invokes COLMAP under the hood with `OPENCV` camera model). For option B, convert Barron et al.'s released poses using nerfstudio's `ns-process-data` with the `nerfstudio-data` subcommand.
- Verify: `colmap model_analyzer` on the resulting sparse model, confirm ≥ 80% images registered and mean reprojection error ≤ 1 px.
- Split train / eval: use nerfstudio's default train/eval split (every 8th image held out).
- **Deliverable:** `./scene/transforms.json` + the analyzer printout logged.

### Stage 2 — Train Nerfacto

- `ns-train nerfacto --data ./scene --max-num-iterations 30000`.
- Monitor via Viser at `http://localhost:7007`.
- Record: training wall-clock, peak VRAM, final loss, PSNR / SSIM / LPIPS on held-out via `ns-eval`.
- **Deliverable:** `nerfacto_metrics.json`, a 10 s camera-path render video, 3 held-out view renders.

### Stage 3 — Train Instant-NGP

- Either:
  - Run the NVIDIA C++ `testbed` binary on the `transforms.json`, or
  - Run `ns-train instant-ngp --data ./scene --max-num-iterations 30000`.
- Record the same metrics as stage 2.
- **Deliverable:** `instantngp_metrics.json` + matching render artefacts.

### Stage 4 — Comparison + defence

Write `report.md`:

- Side-by-side metrics table: PSNR, SSIM, LPIPS, wall-clock, VRAM, render FPS, checkpoint size (MB).
- 3 qualitative comparisons on held-out views: both models' renders side-by-side with the ground truth. Discuss where each wins.
- **Pick a target product surface** (chapter 09 decision matrix — AR viewer, VFX hero shot, digital-twin editor, sim-data generator) and defend which of the two you ship. Cite your numbers.
- Short "what I'd try next" list — what single change (Zip-NeRF variant, longer schedule, different sampler, Mip-NeRF 360 unbounded fix) you would try to beat your best number.

## Requirements

1. One command runs the full pipeline (both trainings + both evals) deterministically. Pin the nerfstudio version + any model config overrides.
2. Save the camera-path JSON you use for the render so the video is reproducible.
3. Include in `report.md`: training commands verbatim, nerfstudio version, GPU model.
4. Report held-out metrics on the **standard split** — do NOT eval on train views. `ns-eval` enforces this automatically.
5. Files organised: `./scene/{images, sparse, transforms.json}`, `./outputs/scene/{nerfacto, instant-ngp}/<ts>/`, `./report.md`, `./figures/`, `./videos/`.

## Starter guidance

- **Captures with auto-exposure or auto-focus variation** are the #1 cause of bad NeRFs from phone capture. Lock exposure + focus before shooting.
- Avoid pure-rotation captures (chapter 01). Every frame should see at least ~70% of the previous frame.
- For option B, do not re-run COLMAP on the Mip-NeRF 360 scenes — use the released poses. If you do re-run SfM, calibration conventions may shift and your numbers will not match the paper's.
- **Convention flip.** nerfstudio uses +y-up, OpenCV uses +y-down. `ns-process-data` applies the flip; do not re-apply it elsewhere.
- Nerfacto has an `aabb-scale` hyperparameter that defaults to 1. Scenes larger than ~2 m across need `--pipeline.model.scene-contraction` enabled; check the Nerfacto config for the right flag.
- If PSNR after 30k iterations is below ~22 on a well-registered capture, something is wrong — most likely camera-scale, scene-box, or bad COLMAP poses.
- The **viewer** is non-negotiable in the authoring loop; use it to confirm visually that geometry is forming before trusting the metric.

## Acceptance criteria

A reviewer running your pipeline:

1. Reproduces the full run in ≤ 2 hours wall-clock on a 24 GB GPU.
2. Sees the same PSNR / SSIM / LPIPS within ±1% in the reproduced run (fixed seeds).
3. Reads `report.md` and finds: the training commands, the GPU + nerfstudio versions, the metrics table, the qualitative comparison, the defended pick, and the "what I'd try next" list.
4. Watches both render videos and can tell them apart (one is Nerfacto, one is Instant-NGP) by their failure modes — a reasonable task if the capture is adequate.
5. Opens the Viser viewer on the Nerfacto checkpoint and can navigate the scene interactively.

Self-check: can you explain in two sentences *why* Nerfacto generally beats vanilla Instant-NGP on in-the-wild captures (hint: Mip-NeRF-360 contraction, per-image embeddings, pose refinement)? If not, re-read the Nerfacto docs before submitting.

## Stretch goals

- **Zip-NeRF.** Build the `zipnerf` method from nerfstudio-plugins or the [official repo](https://github.com/jonbarron/camp_zipnerf); train on your scene; add a third column to your metrics table.
- **NeuS or Instant-NSR.** Train an SDF-based NeRF and export a clean mesh via marching cubes; compare its mesh quality against Nerfacto's Poisson mesh export.
- **In-the-wild variant.** Add a per-image appearance embedding (NeRF-W style, which Nerfacto supports) and reshoot the scene with aggressive lighting changes between captures. Compare reconstructions with / without the embedding.
- **Pose refinement.** Turn on BARF-style pose refinement in Nerfacto. Record the recovered pose shifts (output in the logs) and compare against your COLMAP-initial poses.
- **Compression / checkpoint-size.** Measure the checkpoint size of each method. Use `ns-export poisson` to extract a mesh and compare its size (MB) against the full NeRF. Preview the chapter-09 storage-axis analysis.
- **Benchmark against 3D Gaussian Splatting.** Run `ns-train splatfacto --data ./scene`; this previews exercise 06.
