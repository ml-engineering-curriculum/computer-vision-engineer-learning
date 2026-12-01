# exercise-02: BEV + Occupancy Prediction Recipe

**Estimated effort:** 4 hours.

## Objective

Starting from the fusion model in [exercise-01](./exercise-01-nuscenes-camera-lidar-fusion-walkthrough.md), add an **occupancy-prediction head** and a **tracker**, and author the full detection + tracking + occupancy pipeline on a nuScenes subset. Report the three tasks with per-slice breakdowns and bootstrap CIs; identify at least one class of failure that boxes-only would miss but occupancy captures. The exercise exercises chapter 03 (BEV + occupancy + 3D detection / tracking / forecasting).

## Prerequisites

- Chapters 01–03 of this module.
- Exercise-01 complete, or an equivalent trained BEVFusion-class model on nuScenes.
- One of the open occupancy datasets built on nuScenes: [Occ3D-nuScenes](https://github.com/Tsinghua-MARS-Lab/Occ3D) or [OpenOccupancy](https://github.com/JeffWang987/OpenOccupancy). Pin the version.
- A 3D-tracking harness — [`mmdetection3d`](https://github.com/open-mmlab/mmdetection3d) has one built in, or use [`AB3DMOT`](https://github.com/xinshuoweng/AB3DMOT) / [`SimpleTrack`](https://github.com/tusen-ai/SimpleTrack) as a standalone.
- GPU with ≥16 GB VRAM; same budget as exercise-01.

## Problem statement

### Part 1 — add the occupancy head

1. Pick an occupancy baseline from Occ3D or OpenOccupancy's reference implementations — [SurroundOcc](https://github.com/weiyithu/SurroundOcc) and [TPVFormer](https://github.com/wzzheng/TPVFormer) both have cleanly-documented training recipes.
2. Train the occupancy head on `v1.0-mini` or `v1.0-trainval` at your compute budget. **Do not try to hit SOTA**; a reasonable baseline is enough.
3. Report on val:
   - **Overall mean IoU** on the Occ3D (or OpenOccupancy) class set, with bootstrap 95% CI.
   - **Per-class IoU** — vehicle / pedestrian / barrier / drivable-surface / sidewalk / terrain / vegetation / background.
   - **Per-distance slice** (0–20 m, 20–40 m, 40+ m).
   - **A "boxes-miss" slice**: find at least 5 keyframes in val where a visible obstacle is **present in the LiDAR scan + visible in at least one camera + NOT in the detection output's box set** (e.g., construction cone, tipped trash can, unusual object). Verify the occupancy head marks the corresponding voxels as occupied. Report the "found by occupancy, missed by detection" count across the mini-val set.

### Part 2 — add the tracker

1. Run a tracker on top of the chosen detector (CenterPoint built-in, AB3DMOT, or SimpleTrack).
2. Report on val:
   - **HOTA, MOTA, IDF1, AMOTA** — the nuScenes tracking metrics; `nuscenes-devkit` ships the eval code.
   - **Per-class tracking** — vehicles vs pedestrians separately.
   - **ID-switches per track-minute** — the direct "identity drift" number.
   - **Track-lifecycle histogram** — distribution of track durations; flag unusually-short or unusually-long tracks.
3. Visualise the tracker output on at least one 20-second scene; verify qualitatively that identities persist through occlusions.

### Part 3 — compose the pipeline

Wire the three heads into one `perception_pipeline.py` that reads a sample and emits:

- A list of `TrackedObject` records matching the chapter 07 schema stub.
- An `OccupancyGrid` record with voxel labels at the chosen grid resolution.
- A `SensorHealth` record (stubbed — not functional for this exercise).

Run the pipeline on a few val scenes and save the output for one representative scene as `pipeline_output.json`.

### Part 4 — the report

Write `bev_pipeline_report.md`:

- The three metric tables (detection, tracking, occupancy) with CIs.
- The "boxes-miss" slice analysis — at least 3 concrete examples with screenshots + commentary on why boxes missed and how occupancy caught.
- A per-field analysis of the pipeline output: class-distribution, confidence-distribution, track-length histogram.
- An **honest limitations section**: what are the five known weaknesses of this pipeline? Candidates: far-object small-size regression, night-scene camera degradation, occupancy's voxel resolution bounding small-object fidelity, tracker ID-switch rate on crowds, latency without compression.
- A **pass / fail bar** per task, attempting to apply the mod-108 discipline: what accuracy / HOTA / mIoU would you require before promoting this to a shadow-mode deployment? Where you fall short, be explicit.

## Requirements

1. **Three-task pipeline** — detection + tracking + occupancy — composable from a single config.
2. **Bootstrap 95% CIs** on every top-line number.
3. **Per-slice breakdowns** (per-class + per-distance + per-weather where relevant) on at least two of the three tasks.
4. **"Boxes-miss" slice evidence** — occupancy catches something boxes miss, at least 3 examples with screenshots.
5. **Tracker ID-switch analysis** — report ID-switches per track-minute explicitly.
6. **Composed pipeline output** — `pipeline_output.json` for one val scene matching the chapter 07 schema shape.
7. **Honest limitations + pass / fail bars.**
8. **Reproducibility**: configs, commit SHA, versions pinned.

## Starter guidance

- Occupancy training is **memory-intensive** — the dense 3D voxel grid is large. Start with a coarse grid (0.5 m / 0.4 m voxel) and small range (±40 m) to fit; refine if memory allows.
- Tracking on CenterPoint output works well out of the box because CenterPoint regresses velocity; associate on `(center + velocity · Δt)` distance.
- For the "boxes-miss" slice, look at nuScenes' `instance` table for low-frequency classes (`traffic_cone`, `barrier`, `construction_vehicle`) and find frames where the detector failed on them but points are visibly present in the LiDAR. These are your examples.
- `nuscenes-devkit`'s `DetectionEval` + `TrackingEval` classes do the heavy lifting on metrics; do not re-implement.
- **Do not confuse detection confidence with tracking confidence**. The tracker consumes detections above a threshold, but it should output its own confidence (track-confirmed score) that is independent.
- When composing the pipeline, keep the detection head's output format stable; don't change it across tasks. The chapter 07 contract is easier to build when the detection → tracker → publisher data-flow is typed.

## Acceptance criteria

A reviewer can:

1. Run the pipeline on a validation scene and recover the reported outputs.
2. Open the three metric tables and verify they match the eval script output.
3. Find the three "boxes-miss" example screenshots and confirm the occupancy head actually caught them.
4. Read the limitations + pass/fail-bars section and understand what would need to improve before shadow deployment.
5. Open `pipeline_output.json` and find chapter 07 schema shape (identity, lifecycle, geometry, uncertainty, sources, health).

Self-check: ask a colleague unfamiliar with occupancy to read the "boxes-miss" slice section. If they come away saying "I see why boxes alone would miss this," the section is clear.

## Stretch goals

- Train on `v1.0-trainval` for the full standard epoch count; re-report.
- Add **occupancy-flow prediction** — train a second occupancy head on the Waymo Occupancy-Flow challenge data, or use nuScenes BEV-based motion-flow predictions. Report flow endpoint error.
- Implement **ensemble-based epistemic uncertainty**: train 3 occupancy models with different seeds; report agreement as an uncertainty signal. Show at least one OOD scene where the ensemble disagrees.
- Compose the detection output with a motion-forecasting head (Wayformer-like, trained on a small subset). Report minADE@6 at 3 and 5 seconds.
- Run the full pipeline through a TensorRT engine ([mod-109](../../mod-109-cv-model-compression-and-edge-deployment/)); report p50 / p95 / p99 latency on your dev GPU. Confirm it fits a 100-ms AV budget or document why it doesn't yet.
- Author a **shadow-mode deployment plan**: how would you ship this against a fleet to collect disagreement data without altering vehicle behaviour? Half a page, no implementation.
