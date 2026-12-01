# exercise-01: nuScenes Camera–LiDAR Fusion Walkthrough

**Estimated effort:** 4 hours.

## Objective

Stand up a **working camera + LiDAR fusion detector** on a [nuScenes](https://www.nuscenes.org/) subset, with the full calibration / sync / transform chain traced end-to-end, and defend a fusion-stage choice (early / mid / late) against at least one alternative with measured numbers. The deliverable is not a leaderboard submission — it is the dataloader + the fusion model + the transform-chain audit + a short defended-choice report. The exercise exercises chapter 02 (datasets + calibration + sync + fusion-stage taxonomy) and sets up chapter 03's BEV depth.

## Prerequisites

- Chapters 01 + 02 of this module.
- A nuScenes account + the [`v1.0-mini`](https://www.nuscenes.org/nuscenes#download) or `v1.0-trainval` download (mini is 4 GB and enough for this exercise; trainval is ~300 GB).
- [`nuscenes-devkit`](https://github.com/nutonomy/nuscenes-devkit) installed.
- [`mmdetection3d`](https://github.com/open-mmlab/mmdetection3d) **or** [`OpenPCDet`](https://github.com/open-mmlab/OpenPCDet) installed with a working CenterPoint + BEVFusion config.
- A GPU with ≥16 GB VRAM for BEVFusion training (an A10G / 3090 / 4090-class is enough with batch-size tuning); CPU-only is impractical.
- Chapter 02 of [mod-108](../../mod-108-cv-evaluation-robustness-and-safety/) — the uncertainty + slicing discipline the final report sits inside.

## Problem statement

### Part 1 — the dataset tour and transform-chain audit

Before training, **audit the geometry** on 10 random keyframes from `v1.0-mini`:

1. For each sample, load the LiDAR point cloud. Using the nuScenes dev-kit calibration APIs, project every LiDAR point into **each of the six cameras** using the full transform chain (LiDAR → ego-at-LiDAR-time → ego-motion-compensate → ego-at-camera-time → camera → image via intrinsics). Save a visualisation overlay of the projected LiDAR points colored by depth on each camera image.
2. Compute the **inlier re-projection error** for a ground-truth 3D box: project its 8 corners into each camera they are visible in; measure the IoU between the projected 2D convex hull and the dataset's 2D box annotation (when present). Report mean / p95 of IoU; investigate any outlier.
3. Write `transform_chain_audit.md` with:
   - The chain as a diagram / pseudocode.
   - Which function in the dev-kit implements each step (name + line reference).
   - The measured re-projection IoU statistics.
   - Any discrepancies you found and how you resolved them.

If step 1 renders LiDAR points floating in the sky or onto wrong objects, the chain is broken — **stop and fix before continuing**. More exercises have failed on this step than any other.

### Part 2 — train three baselines on a small subset

Pick a 3D-detection benchmark configuration from `mmdetection3d` or `OpenPCDet`. Train three variants on the `train-mini` + eval on `val-mini` for a bounded compute budget (each ≤ 2 hours on your GPU):

1. **Camera-only BEV detector** — e.g., BEVDet or BEVFormer-tiny.
2. **LiDAR-only BEV detector** — e.g., CenterPoint-Voxel or PointPillars.
3. **Camera + LiDAR mid-fusion** — e.g., BEVFusion (either the MIT HAN variant or the PKU variant).

For each variant, report:

- Overall mAP + nuScenes Detection Score (NDS) on the val split, with **bootstrap 95% CIs** per [mod-108 chapter 04](../../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md).
- Per-class breakdown.
- Per-distance slice (0–20 m, 20–40 m, 40–60 m, 60–80 m).
- Per-weather / lighting slice using nuScenes' `scene` metadata (day / night / rain where labelled).

Latency numbers are nice but secondary for this exercise; focus on accuracy and the fusion comparison.

### Part 3 — defended fusion-stage choice

Write `fusion_choice.md` with:

- A table comparing the three variants on the metrics above.
- A clearly defended choice: "we would ship **X-fusion** because <measured reason>."
- One honest reject: at least one variant must be written up as "rejected because <measured reason with numbers>."
- An explicit note on which failure modes each variant is most susceptible to — e.g., camera-only on night scenes, LiDAR-only on small far objects, mid-fusion on calibration drift.
- A **redundancy design**: how would you add a late-fusion redundant chain to the chosen mid-fusion model (chapter 02). Do not implement; sketch the architecture in half a page.

### Part 4 — stub the perception-contract fields (preview of exercise-06)

For the chosen final model, write out a JSON / Protobuf sketch of the `TrackedObject` message you would publish (chapter 07 template). Fill in the fields with example values from one eval sample. Do not implement the publisher; the artifact is the sketch.

## Requirements

1. **Transform-chain audit deliverable** (`transform_chain_audit.md`) with re-projection IoU statistics on at least 10 keyframes.
2. **Three trained variants** — camera-only, LiDAR-only, mid-fusion — on a reproducible subset.
3. **Accuracy report** with overall + per-class + per-distance + per-weather tables and bootstrap CIs on every top-line number.
4. **Defended choice** with at least one honest reject.
5. **Redundancy design sketch** for the late-fusion chain.
6. **Perception-contract stub** for one sample.
7. **Reproducibility**: all configs, commit SHA, nuScenes version, dependency pins committed. `README.md` describes the exact commands.

## Starter guidance

- `mmdetection3d`'s [nuScenes tutorial](https://mmdetection3d.readthedocs.io/en/latest/user_guides/dataset_prepare.html) is the fastest way in. `OpenPCDet`'s nuScenes support is equally viable; pick one.
- The BEVFusion config in `mmdetection3d`'s model zoo is a good starting point — don't try to rebuild BEVFusion from scratch for this exercise.
- For `train-mini`, 5 epochs at a small batch size is enough to generate meaningful (not SOTA) comparison numbers. Do not try to hit leaderboard numbers; this is a working-depth exercise.
- Re-projection errors above ~2-3 px in the audit usually mean you missed a motion-compensation step between LiDAR scan time and camera shutter time. The dev-kit's `LidarPointCloud.transform` + ego-pose interpolation is the canonical path.
- nuScenes `v1.0-mini` has only 10 scenes; don't over-interpret small-slice tails. Per-class numbers on rare classes will have very wide CIs. State this honestly in the report.
- For the per-weather / lighting slicing, use the `scene.description` text field — scenes are tagged with `"rain"`, `"night"`, etc.
- The NDS metric decomposition (mAP + mATE + mASE + mAOE + mAVE + mAAE) is in the dev-kit; report the sub-metrics for the chosen variant.

## Acceptance criteria

A reviewer can:

1. Clone the repo, follow `README.md`, and reproduce the transform-chain audit in <10 minutes on a GPU box.
2. Read `transform_chain_audit.md` and confirm the geometry is correct.
3. Run the eval script for each of the three variants and recover the reported numbers.
4. Read `fusion_choice.md` and understand why the chosen variant wins and why the rejected variant was rejected, with numbers.
5. Find the redundancy sketch and the perception-contract stub.

Self-check: hand `fusion_choice.md` to a colleague who has never seen nuScenes. If they cannot tell from the document which model you would ship and why, revise.

## Stretch goals

- Expand to `v1.0-trainval` and train for the full standard epoch count on the chosen mid-fusion model; re-report with real CIs.
- Add radar as a third modality (BEVFusion-radar variants exist in the literature; see chapter 02). Report whether radar adds NDS over camera + LiDAR, and on which slices.
- Add a **sensor-blackout eval**: zero out one camera or the LiDAR at inference and measure the degradation. Report what the model does — graceful degradation, catastrophic failure, or in-between.
- Run the same recipe on [Waymo Open Dataset](https://waymo.com/open/) and compare. Note: this is a much larger dataset; budget accordingly.
- Replace the mid-fusion detector with [BEVFusion-sparse](https://arxiv.org/abs/2208.10208) or [DAL](https://arxiv.org/abs/2403.08350) and compare.
- Hand the full report to a colleague and ask them to perform an adversarial read: "what claim in this report could be wrong?" Record what they find.
