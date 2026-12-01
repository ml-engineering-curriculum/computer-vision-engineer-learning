# exercise-03: COLMAP SfM and ORB-SLAM3 Walkthrough

**Estimated effort:** 4 hours.

## Objective

Reconstruct the same scene **twice** — once with COLMAP (SfM, offline) and once with ORB-SLAM3 (VI-SLAM, online). Compare poses and trajectories against the dataset's ground truth, name the divergences, and produce a one-page defended recommendation: "for a product with latency budget L and quality budget Q, which pipeline ships?".

This is the chapter 05 + 06 artefact — the SfM-vs-SLAM comparison in your own hands and your own numbers.

## Prerequisites

- Chapters 01 (multi-view geometry), 05 (COLMAP SfM), 06 (ORB-SLAM3).
- COLMAP (CLI binary or `pycolmap`), hloc (optional but recommended), ORB-SLAM3 (build from the [`UZ-SLAMLab/ORB_SLAM3`](https://github.com/UZ-SLAMLab/ORB_SLAM3) source — allow ≥ 30 min for the first build).
- `evo` ([evaluation tool](https://github.com/MichaelGrupp/evo)) for trajectory metrics.
- A dataset with ground-truth trajectory **and** stereo-inertial or RGB-D data:
  - [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) (stereo + IMU, mm-level motion-capture GT).
  - [TUM VI benchmark](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) (stereo + IMU + indoor/outdoor).
  - [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) (stereo, GPS GT; no IMU — ORB-SLAM3 runs stereo mode).

## Problem statement

Pick **one** sequence with ground-truth trajectory. Run the following five stages.

### Stage 1 — COLMAP reconstruction

- Prepare the image set (extract from `.bag` or use the dataset's images directly); for video-style data, subsample to ~1 frame per 0.25 m of motion (dataset-dependent).
- Run COLMAP automatic reconstruction with the correct camera model (`OPENCV` for KITTI / EuRoC rectified; `OPENCV_FISHEYE` for TUM VI).
- Run `colmap model_analyzer` on the result. Record: images registered / total, mean reprojection error, point count, triangulation-angle histogram, number of components.
- **Deliverable:** COLMAP sparse model + the analyzer output in `colmap/analysis.txt`.

### Stage 2 — COLMAP with hloc (optional but strongly encouraged)

- Rerun the matching stage with hloc + SuperPoint + LightGlue. Keep COLMAP for the final triangulation + BA.
- **Deliverable:** compare `analysis.txt` between SIFT-based and learned-feature-based runs. Which registered more images? Which has lower reprojection error?

### Stage 3 — ORB-SLAM3 live run

- Configure ORB-SLAM3 with the dataset's intrinsics + IMU parameters + `Tcb` (camera-IMU extrinsic). EuRoC / TUM VI ship these as YAML configs.
- Run stereo-inertial or stereo mode (dataset-dependent).
- Output the full pose trajectory as TUM format (`timestamp tx ty tz qx qy qz qw` per line).
- **Deliverable:** `orbslam3_trajectory.txt`.

### Stage 4 — Trajectory alignment + metrics

- Extract COLMAP poses in TUM format (`colmap/images.bin` → TUM). If COLMAP recovered fewer images than ORB-SLAM3 recorded, limit both to the common set.
- Align both to GT with a sim(3) alignment (`evo_traj tum --align ...`).
- Compute **Absolute Trajectory Error (ATE)** RMS, median, max, and **Relative Pose Error (RPE)** RMS. Produce a trajectory-over-GT plot.
- **Deliverable:** `metrics.md` with a 3-row table (COLMAP / ORB-SLAM3 / GT-match-rate) × 4 columns; plus the alignment plot.

### Stage 5 — Defence one-pager

Write a one-page `recommendation.md` answering:

- For a product requiring 30 Hz pose + occasional map updates: which pipeline wins and why (quantitative)?
- For a product requiring offline reconstruction of 1000 phone photos into a NeRF-ready map: which pipeline wins and why?
- Where did each pipeline **fail silently** on your sequence? (loop-closure drift in SLAM, under-registered regions in SfM, etc.)
- What one hyperparameter / config change would you make to each, and what do you expect it to buy you?

## Requirements

1. All commands captured in a single `run.sh` or Jupyter notebook that is deterministic (fixed seeds, pinned versions).
2. `metrics.md` and `recommendation.md` both < 1 page; plots inline.
3. Pin COLMAP + ORB-SLAM3 commit SHAs in the README.
4. Coordinate conventions — explicitly state in the writeup whether each pipeline's poses are world-to-camera or camera-to-world, and how you converted for comparison.
5. If you ran hloc, include a two-line table in `metrics.md`: `SIFT_registered | hloc_registered` and `SIFT_reproj | hloc_reproj`.

## Starter guidance

- **COLMAP camera model mismatch is the #1 bug.** EuRoC publishes K matrices for the *rectified* images; use `PINHOLE`. TUM VI publishes raw fisheye; use `OPENCV_FISHEYE`. If unsure, run a tiny subset first and check reprojection error.
- `colmap model_analyzer --path sparse/0` is your best friend. Read its output before doing anything else.
- ORB-SLAM3's **first-run build** compiles OpenCV 4.x bindings, g2o, and DBoW2 — allow 20–40 min. There are pre-built Docker images on GitHub if you want to skip.
- **Timestamp alignment** between ORB-SLAM3 output and GT is where most RMSE bugs come from. Use `evo_traj --align_timestamp` or round both to a common cadence.
- When sim(3) alignment reports a huge scale (> 1.5 or < 0.7), one of the pipelines is wrong. COLMAP is monocular-inferred-scale unless you anchor it; ORB-SLAM3 stereo-inertial is metric.
- For KITTI, ORB-SLAM3 stereo-only mode (no IMU) works but drifts more; report both numbers if you want full credit.
- The **defence** section is where staff-level readers judge you. Avoid "it depends"; give numbers.

## Acceptance criteria

A reviewer running your `run.sh`:

1. Reproduces both reconstructions in under 2 hours wall-clock on a 16-core machine with a reasonable GPU.
2. Sees the analyzer output confirms COLMAP registered ≥ 80% of submitted images (or your writeup explains why not).
3. Sees ATE RMS for ORB-SLAM3 within ~2× of the published EuRoC / KITTI number for that sequence (e.g., EuRoC MH_01 should be sub-10 cm for stereo-inertial; if you're at 1 m, something is wrong).
4. Reads `recommendation.md` and can identify your pick + the two numeric reasons, without ambiguity.
5. Challenges the recommendation on one axis (e.g., "but what if the deployment is on a resource-constrained edge?") and finds a line in your writeup addressing it.

Self-check: can you explain in three bullets *why* a loop closure creates a jump in the `map` frame but not in the `odom` frame (chapter 06 clause 4)? Put it in `recommendation.md` if your consumer is autonomy.

## Stretch goals

- **GLOMAP.** Rerun stage 1 with [GLOMAP](https://github.com/colmap/glomap) instead of incremental COLMAP. Compare wall-clock and accuracy.
- **DROID-SLAM.** Run DROID-SLAM ([code](https://github.com/princeton-vl/DROID-SLAM)) on the same sequence and add a row to the metrics table. Where does it win / lose vs ORB-SLAM3?
- **MASt3R-SfM.** Point MASt3R-SfM at a 100-image subset; record wall-clock and ATE. This is the "pose-free" option; note where it wins vs COLMAP.
- **Loop closure ablation.** In ORB-SLAM3, disable loop closure; rerun; show the ATE delta and plot the drift.
- **Perception-contract snippet.** Write the chapter-10 contract snippet for the ORB-SLAM3 pose output on this sequence — lifecycle states, covariance plumbing, `map`/`odom` frame separation.
- **Export COLMAP → nerfstudio-ready `transforms.json`** and attach a sanity-check inference that the convention flip is correct.
