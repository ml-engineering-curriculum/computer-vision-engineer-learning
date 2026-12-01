# exercise-06: 3D Gaussian Splatting — Reconstruction and Interactive Render

**Estimated effort:** 4 hours.

## Objective

Reconstruct the **same scene** you used in exercise 05 with 3D Gaussian Splatting (via gsplat in nerfstudio), evaluate against the NeRF baselines, and ship an interactive deliverable (a `.ply` playable in a web viewer + a rendered video). Then quantify the five-axis NeRF-vs-3DGS defence with your own numbers.

This is the chapter 09 artefact: own the 3DGS production stack, understand how it wins, know where NeRF still beats it.

## Prerequisites

- Exercise 05 completed (same scene + COLMAP `transforms.json`).
- Chapter 09 (3D Gaussian Splatting + NeRF-vs-3DGS defence).
- [nerfstudio](https://docs.nerf.studio/) with the `splatfacto` method; or the reference [`graphdeco-inria/gaussian-splatting`](https://github.com/graphdeco-inria/gaussian-splatting) training code.
- [`gsplat`](https://github.com/nerfstudio-project/gsplat) library (bundled with recent nerfstudio).
- GPU with ≥ 12 GB VRAM (24 GB recommended for larger scenes).
- A web browser for the deliverable viewer ([Luma web viewer](https://lumalabs.ai/), [`.ply` three.js viewer](https://github.com/mkkellogg/GaussianSplats3D), or similar).

## Problem statement

Reuse exercise 05's `./scene` with its COLMAP sparse model + `transforms.json`. Run the **four-stage** workflow.

### Stage 1 — Train splatfacto

- `ns-train splatfacto --data ./scene --max-num-iterations 30000`.
- Enable Mip-Splatting anti-aliasing (`--pipeline.model.use-mip-filter True` if available in your nerfstudio version; otherwise cite the config override).
- Monitor training in Viser; record the Gaussian count over time.
- **Deliverable:** `splatfacto_metrics.json`, final Gaussian count, training wall-clock, peak VRAM.

### Stage 2 — Evaluate against the NeRF baselines

- Run `ns-eval` on the held-out views → PSNR / SSIM / LPIPS.
- Compare against your exercise-05 Nerfacto and Instant-NGP numbers in a single table.
- **Deliverable:** merged `metrics.md` with rows for Nerfacto / Instant-NGP / Splatfacto × columns for PSNR / SSIM / LPIPS / train-wall-clock / render-FPS-at-1080p / checkpoint-MB / peak-train-VRAM.

### Stage 3 — Export + interactive deliverable

- `ns-export gaussian-splat --load-config ... --output-dir ./export` → produces a `.ply` with the 59 per-Gaussian attributes.
- Load the `.ply` in a web viewer (Luma / three.js / Brush). Capture a short interactive-navigation screen recording.
- Render a 10 s camera-path video using `ns-render` on the same camera path as exercise 05.
- **Deliverable:** `./export/scene.ply`, `./videos/splatfacto_render.mp4`, `./videos/splatfacto_interactive.mp4`.

### Stage 4 — Five-axis defence

Write `report.md`:

- The chapter-09 five-axis comparison table filled in with your numbers for Nerfacto vs Splatfacto (and Instant-NGP if applicable):
  - Render-time latency (fps at 1080p).
  - Reconstruction quality (PSNR, SSIM, LPIPS).
  - Storage (checkpoint MB).
  - Editability (qualitative — what would need to change in the pipeline to re-colour / delete part of the scene).
  - Dynamic / mesh / SDF support (mark as N/A for a static scene, but note which method would handle the extension).
- Pick a **concrete target product surface** (chapter 09 matrix) and write a ≤ 300-word defended pick, citing your numbers.
- Qualitative render comparisons: three held-out views, both methods, with annotations of visible differences (floaters, texture bleed, thin-structure handling, boundary sharpness).

## Requirements

1. Same scene as exercise 05. If you capture a new scene, redo exercise 05's Nerfacto / Instant-NGP so the comparison is fair.
2. Pin the nerfstudio + gsplat versions.
3. Mip-Splatting anti-aliasing is on (document the exact flag / config).
4. Interactive deliverable is viewable in a browser.
5. The `metrics.md` table is a single table — do not scatter metrics across the report.

## Starter guidance

- Splatfacto's **initial Gaussian count** comes from the COLMAP sparse point cloud. If that count is < ~5k (very sparse SfM), training may diverge or produce low-quality results. Fix: densify with COLMAP's `image_undistorter` + a slight PatchMatch MVS pass to pre-populate, or increase the initial random-Gaussian count.
- **Densification schedule** (`densify_until_iter`, `densify_grad_threshold`) is the main tuning axis. Defaults in Splatfacto are reasonable; do not over-tune on your first run.
- **Floaters** will appear during training; Mip-Splatting + nerfstudio's default prune schedule handles most of them. If they persist, raise the prune threshold slightly.
- The `.ply` export is **not** a standard `.ply` — it packs 59 attributes per vertex in a non-standard field layout. Use a viewer that specifically supports 3DGS `.ply`s (not generic MeshLab).
- The **FPS at 1080p** measurement depends on the viewer / backend. Use nerfstudio's `ns-render` with `--benchmark` if available, or a clean three.js render loop; report the GPU and the resolution unambiguously.
- "Qualitative differences" should be specific. Instead of "3DGS looks better," say "3DGS reconstructs the specular highlight on the kettle at `(x, y)` while Nerfacto blurs it; Nerfacto reconstructs the thin bicycle spokes at `(x, y)` while 3DGS fragments them."

## Acceptance criteria

A reviewer:

1. Can load `./export/scene.ply` in a web viewer and navigate interactively.
2. Watches `./videos/splatfacto_render.mp4` and matches the camera path to the exercise-05 Nerfacto video.
3. Reads `report.md` and finds a single table with all five metric axes populated for both methods.
4. Finds a defended pick paragraph with a product surface + at least one of your numbers.
5. Reproduces the training in ≤ 1 hour wall-clock on a 24 GB GPU.
6. Sees Mip-Splatting enabled in the config.

Self-check: can you name **one** scene element where your 3DGS underperforms NeRF? (Candidates: thin structures, specular reflections at grazing angles, sky, far-field.) It should be in the "qualitative differences" discussion.

## Stretch goals

- **Compact-3DGS** compression. Apply the Compact-3DGS post-training compression ([Lee et al., CVPR 2024](https://arxiv.org/abs/2311.13681), [code](https://github.com/maincold2/Compact-3DGS)) to the exported checkpoint. Report the size reduction and the metric delta on held-out views.
- **2D Gaussian Splatting (2DGS)**. Train a 2DGS reconstruction ([Huang et al., SIGGRAPH 2024](https://arxiv.org/abs/2403.17888), [code](https://github.com/hbb1/2d-gaussian-splatting)) on the same scene. Extract a mesh. Compare mesh quality vs Nerfacto's Poisson mesh.
- **SuGaR mesh extraction** from the 3DGS reconstruction. Open the mesh in Blender; take a screenshot of it in a 3D editor to demonstrate the editable-primitive claim from chapter 09.
- **Mip-Splatting ablation.** Run two trainings — one with the anti-aliasing filter, one without. Render at 2× and 0.5× the training resolution; show the alias artefacts without the filter.
- **Scaffold-GS or Hierarchical-GS** for a larger scene (city-scale capture, 500+ images). Compare memory + quality against vanilla splatfacto.
- **Perception-contract snippet** for a NeRF/3DGS asset feeding a sim-data generator: coverage map (where was the scene reconstructed well?), appearance envelope (what lighting conditions does the asset support?), render API semantics.
- **Latency benchmark on an edge target.** Measure splatfacto's render FPS on a Jetson Orin / consumer-laptop iGPU. Report the frame-rate against a NeRF (Instant-NGP in TensorRT) baseline.
