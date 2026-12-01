# exercise-04: PointNet, Point Transformer V3, and the LiDAR Segmentation Bake-off

**Estimated effort:** 4 hours.

## Objective

Train a point-cloud semantic segmentation head on a public LiDAR or indoor-RGBD dataset using **two** of the chapter-07 architecture families — a point-based baseline (PointNet / PointNet++ / PointNeXt) and a modern frontier model (Point Transformer V3) — and defend the production choice in a short written report.

This is the chapter 07 artefact: carry the point-cloud families in your hands, know their relative strengths, and ship a defended pick.

## Prerequisites

- Chapter 07 (point-cloud deep learning).
- Chapter 10 (perception contract) for the "what do I publish" clause.
- `torch` + CUDA ≥ 12.0 compatible GPU with ≥ 16 GB VRAM.
- One of: [Pointcept](https://github.com/Pointcept/Pointcept) (recommended; ships PTv3 + PointNet++ + PointNeXt + MinkUNet under one config), [OpenPCDet](https://github.com/open-mmlab/OpenPCDet) (autonomy detection), or [MMDetection3D](https://github.com/open-mmlab/mmdetection3d).
- Working `MinkowskiEngine` **or** `spconv` **or** `torchsparse` build (any one; they are not mutually compatible in the same env — pick in advance).
- [Open3D](http://www.open3d.org/) for visualisation.

## Problem statement

Pick **one** dataset + task.

- **A. SemanticKITTI** ([page](http://www.semantic-kitti.org/)) — driving LiDAR, 22 sequences, 28 classes (19 evaluated). Standard autonomy benchmark.
- **B. nuScenes-lidarseg** ([page](https://www.nuscenes.org/lidar-segmentation)) — driving LiDAR, 1000 scenes, 32 classes (16 evaluated).
- **C. ScanNet v2 semantic** ([page](http://www.scan-net.org/)) — indoor RGB-D, 20 classes.
- **D. S3DIS** ([page](http://buildingparser.stanford.edu/dataset.html)) — indoor static scans, 13 classes, 6 areas (area-5 is the standard held-out).

Then run the **five-stage** workflow.

### Stage 1 — Data pipeline

- Download the dataset; convert to the Pointcept / MMDetection3D canonical format.
- Implement the dataset's standard augmentations (random SO(3) rotation, mirror, scale jitter, per-point drop; LaserMix / PolarMix for A / B).
- **Deliverable:** one augmented training sample visualised in Open3D alongside the raw sample (two screenshots).

### Stage 2 — Train model 1: point-based baseline

- Train **PointNet++** or **PointNeXt** to convergence on your dataset (a reduced schedule is fine — document the schedule in your writeup).
- Report the **per-class mIoU + overall mIoU** on the held-out split. For SemanticKITTI the held-out is sequence 08; for ScanNet the published val set; for S3DIS, area 5.
- **Deliverable:** `metrics_pointnetpp.json` and a `confusion_matrix_pointnetpp.png`.

### Stage 3 — Train model 2: Point Transformer V3

- Train **PTv3** on the same data + same augmentations + similar step budget.
- Report the same metrics as stage 2.
- **Deliverable:** `metrics_ptv3.json` and `confusion_matrix_ptv3.png`.

### Stage 4 — Fair-comparison report

- Build a single markdown `report.md` with side-by-side numbers:
  - Per-class mIoU, overall mIoU, parameters, FLOPs, inference latency (ms per sample on the eval GPU), training wall-clock, peak train VRAM.
  - **Three qualitative error cases** per model — a class the model systematically miscategorises — with the raw point cloud, GT, and prediction rendered side by side.
  - A **failure-mode analysis**: which classes benefit most from PTv3's better capacity? Are any classes **worse** under PTv3 (overfit / regressed)?

### Stage 5 — Defence paragraph

Close `report.md` with a ≤ 300-word defence: given a **concrete deployment surface** (pick one from the chapter-07 decision matrix — e.g., "robotaxi 10 Hz segmentation on a 128-beam LiDAR, Jetson Orin edge compute"), which model do you ship and why? Include at least one benchmark-cited reason and one of your own numbers.

## Requirements

1. One command (`run.sh` or a Make target) reproduces both trainings + eval end-to-end. Deterministic seed.
2. Pin the sparse-conv backend (`MinkowskiEngine` X.Y.Z or `spconv` X.Y.Z or `torchsparse` X.Y.Z) in `requirements.txt` and in the report.
3. `report.md` is self-contained — all tables, images, config excerpts inline.
4. Latency measurements are averaged over ≥ 100 samples with warm-up; report GPU + driver + batch size.
5. If you cannot match the published mIoU within 3 absolute points on the standard split, document the gap and the likely cause (reduced schedule, batch size, augmentation).

## Starter guidance

- **Pointcept is the easiest path.** `configs/semantic_kitti/semseg-pt-v3m1-0-base.py` ships a working PTv3 config out of the box. Same for PointNet++ / PointNeXt / MinkUNet in the same folder. Use Pointcept unless you have a strong reason not to.
- **Voxel size** is a hyperparameter. Keep it fixed across the two models for fair comparison — Pointcept's default `grid_size=0.05` m is a good starting point for indoor; `0.1` m for driving.
- **Augmentations matter more than architecture.** Keep them identical between the two runs.
- **PTv3 serialisation order** (Z-order / Hilbert / random) is a hyperparameter. Use the default; do not over-tune.
- Inference latency: use `torch.cuda.synchronize()` + `time.perf_counter()`, warm up 20 batches, average 100. Do not report un-synchronised CUDA times.
- When reporting class-level mIoU, the "rare classes" (bicycle, motorcycle, bicyclist on SemanticKITTI; sofa, bookcase on ScanNet) are where architecture differences show up. Call them out.
- Do NOT compare models trained with different schedules / augmentations. The whole point of the exercise is a **fair** comparison.
- Convert everything to metres and standardise the origin convention; log it in `report.md`.

## Acceptance criteria

A reviewer reading `report.md`:

1. Sees the dataset + split + schedule in the first paragraph.
2. Finds a single numbers table that covers both models — mIoU, params, FLOPs, latency, VRAM.
3. Sees three qualitative error cases per model with per-class annotations.
4. Reads the defence paragraph and can trace the pick to **at least** one benchmark citation and one of your numbers.
5. Verifies the training was reproducible (pinned backend, seed, run command).
6. Can read the perception-contract snippet (stretch goal #2 below) if you shipped it.

Self-check: can you name one class where PTv3 **will** underperform PointNet++? (Hint: very sparse, low-feature-count classes — because the serialisation hurts when neighbourhood size is tiny.) Is that in your report?

## Stretch goals

- **Add MinkUNet** as a third architecture (sparse-voxel family). You now have one point-based + one serialised-point-based + one voxel-based model.
- **Write the chapter-10 perception-contract snippet** for the segmentation output: per-class confidence, invalid-sentinel, calibration-staleness, operating envelope.
- **Deploy inference** on an edge target. Export PTv3 or MinkUNet to ONNX; measure TensorRT FP16 latency on a Jetson AGX Orin (or your edge target). The sparse-conv ONNX path is non-trivial — document the pitfalls.
- **Class-balanced sampling** for the long-tail classes. Rerun PTv3 with lovász-softmax or class-balanced sampling; show the mIoU delta on rare classes.
- **Unseen-domain evaluation.** Train on SemanticKITTI, evaluate on nuScenes (or vice-versa). Report the domain-gap mIoU drop.
- **Boundary-IoU** ([Cheng et al., CVPR 2021, arXiv:2103.16562](https://arxiv.org/abs/2103.16562)) as a secondary metric; it exposes class-boundary quality that mIoU hides.
- **Fit the PointNeXt result against vanilla PointNet++** on the same data. Confirm or refute the "training recipe matters more than architecture" claim from the Qian et al. paper.
