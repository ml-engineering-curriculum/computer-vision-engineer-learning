# Calibration and the Two Reference Libraries — OpenCV and Kornia

## Why this matters

A 3D vision stack stands on two legs: the **projective camera** it assumes (chapter 01) and the **calibration + differentiable geometry library** it is written in. For 20+ years, [OpenCV](https://opencv.org/) has been the imperative, C++-rooted reference — every pose-estimation function in `cv2.calib3d` is the de-facto spec. For the last five years, [Kornia](https://kornia.readthedocs.io/) has been the autograd-native, PyTorch-first reference — the library your SLAM / NeRF / depth-net training loop actually compiles through.

A staff-altitude CV engineer uses both, knows exactly which side of the boundary each call lives on, and shepherds the team onto a single consistent convention (right-handed, camera-points-down-`+z`, OpenCV distortion unless the sensor forces fisheye). This chapter is the operations manual for that boundary.

## Calibration — Zhang's method and what actually happens in `cv2.calibrateCamera`

[Zhang (PAMI 2000, "A flexible new technique for camera calibration," [IEEE DOI](https://doi.org/10.1109/34.888718))](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf) is the method under every production calibration workflow. The recipe:

1. Print a planar target of known geometry (checkerboard, Charuco, April-tag grid).
2. Capture `N ≥ 10` images from diverse orientations — include pitch / yaw / roll, cover the image area, do not image the target from similar angles.
3. Detect 2D corner coordinates in each image (sub-pixel refinement; `cv2.cornerSubPix` with `(11,11)` window).
4. Known 3D target coordinates + detected 2D coordinates per image → one homography per image.
5. Each homography imposes two constraints on the image of the absolute conic (ω); 2N constraints solve for 5 intrinsics (closed form).
6. Refine `K, distCoeffs, {R_i, t_i}` by minimizing total reprojection error with Levenberg–Marquardt.

### Calibration targets — which one, when

| Target | Why pick it | Pitfall |
|---|---|---|
| Chessboard (`cv2.findChessboardCorners` + `cv2.findChessboardCornersSB`) | Simple, universal, every tutorial uses it | Must be fully visible; occlusion of a single corner drops the image |
| ChArUco ([`cv2.aruco.detectMarkers`](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html)) | Partial-visibility tolerant, auto-identified corners | Needs the OpenCV contrib `aruco` module |
| April-tag grid ([Kalibr](https://github.com/ethz-asl/kalibr)) | Robust detection; standard in robotics / VI calibration | Requires the Kalibr ecosystem |
| Circles grid (`cv2.findCirclesGrid`) | Sub-pixel accuracy from centroid fit | Perspective distortion of the circle itself is not corrected by default |

**For a new production workflow, default to ChArUco.** The partial-visibility tolerance is what lets you image a wide-FoV camera all the way to the edges.

### What "good calibration" looks like

- **Mean reprojection error (RMS)** ≤ 0.5 px for a typical rolling-shutter rig; ≤ 0.3 px for a locked-down global-shutter industrial camera. `cv2.calibrateCamera` returns this as its first return value. **Do not trust an RMS without a per-image histogram** — a 0.4 px mean can hide a single image at 2 px that dominates the fit.
- **Principal point** within ~5% of image centre for a well-centered lens, up to ~20% for wide-FoV lenses. If your calibration says `cx, cy` is 70% off-centre, you have a bug, not a lens.
- **Focal length consistency** between `fx` and `fy` within 1% for modern sensors (square pixels).
- **Distortion coefficients** that shrink smoothly: `|k1| > |k2| > |k3|` for a normal lens. If `k3` is larger than `k1`, you are overfitting with too few images / too little coverage.
- Visualize the undistorted grid with `cv2.undistort`; straight lines should be straight.

### Fisheye and wide-FoV

Default radial polynomial breaks around ~90° FoV. For wide lenses, use the Kannala–Brandt model exposed as `cv2.fisheye`:

- `cv2.fisheye.calibrate` — the calibration function; different flags, different distortion vector (4 params: `k1, k2, k3, k4`).
- `cv2.fisheye.undistortImage` or `cv2.fisheye.initUndistortRectifyMap` for warp.

Omnidirectional (near-180°+) cameras need the Scaramuzza / OCamCalib model ([toolbox](https://sites.google.com/site/scarabotix/ocamcalib-omnidirectional-camera-calibration-toolbox-for-matlab)) or MEI / Mei–Rives (`cv2.omnidir`). The ADAS surround-view cameras most teams ship against are in this regime.

### Stereo and multi-camera calibration

For a stereo rig, calibrate each camera individually, then run `cv2.stereoCalibrate` to estimate the inter-camera rotation `R` and translation `t`. Then `cv2.stereoRectify` returns rectification transforms so corresponding points lie on the same row in both images — the input contract for every stereo matcher (SGM, RAFT-Stereo, chapter 04).

For a camera rig of three or more cameras (full 360° on a car), [Kalibr](https://github.com/ethz-asl/kalibr) is the reference tool. It calibrates intrinsics + inter-camera extrinsics + IMU–camera extrinsics jointly from one dataset — what every VI-SLAM / autonomy stack uses.

### IMU–camera calibration (teaser for chapter 06)

Visual-inertial systems need the 6-DOF transform between the camera frame and the IMU frame, plus IMU intrinsics (bias, random walk, scale). [Kalibr](https://github.com/ethz-asl/kalibr) is the standard tool; [AllanTools](https://pypi.org/project/AllanTools/) computes IMU noise characteristics from a stationary dataset. Chapter 06 ships ORB-SLAM3 on top of this; this chapter just marks the dependency.

## OpenCV — the imperative reference stack

[OpenCV's `calib3d` module](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) is what every other library ultimately defers to. The functions a staff CV engineer must carry on reflex:

| Function | Purpose |
|---|---|
| `cv2.calibrateCamera`, `cv2.fisheye.calibrate` | Single-camera intrinsics + distortion from N views of a target |
| `cv2.stereoCalibrate`, `cv2.stereoRectify` | Stereo-pair extrinsics + rectification |
| `cv2.undistort`, `cv2.initUndistortRectifyMap` + `cv2.remap` | Apply distortion correction (always precompute maps) |
| `cv2.findChessboardCorners`, `cv2.findChessboardCornersSB`, `cv2.cornerSubPix` | Target detection |
| `cv2.findHomography`, `cv2.findFundamentalMat`, `cv2.findEssentialMat` | Two-view geometry; default RANSAC method is now USAC_MAGSAC |
| `cv2.recoverPose` | Decompose E into (R, t) with cheirality check |
| `cv2.solvePnP`, `cv2.solvePnPRansac`, `cv2.solvePnPGeneric` | 2D–3D pose estimation (PnP — "perspective-n-point") |
| `cv2.triangulatePoints` | Linear (DLT) triangulation for two views |
| `cv2.Rodrigues` | Rotation vector ↔ rotation matrix |
| `cv2.projectPoints` | Project 3D points through `(K, R, t, distCoeffs)` to 2D |

Two operational notes most teams learn only after a bug:

- OpenCV's `(R, t)` convention is **world-to-camera**: `X_cam = R · X_world + t`. The camera's position in the world is `C = −R^T · t`. Half of all SfM bugs are the sign / inversion of this relationship.
- `cv2.USAC_MAGSAC` as the RANSAC method is a strict win over `cv2.RANSAC` for F / E / H estimation and PnP (Barath et al., CVPR 2020, [arXiv:1912.05909](https://arxiv.org/abs/1912.05909)). Change your default.

### The CUDA path

OpenCV ships a CUDA module (`cv2.cuda_*`) and a DNN module (`cv2.dnn`) — these exist, but are not the high-performance path for new work. For GPU warp / colour / featurize, the practical choice in 2024+ is Kornia (PyTorch) or NVIDIA CV-CUDA; see below.

## Kornia — the differentiable-CV reference

[Kornia](https://kornia.readthedocs.io/) ([Riba et al., "Kornia: an Open Source Differentiable Computer Vision Library for PyTorch," WACV 2020, arXiv:1910.02190](https://arxiv.org/abs/1910.02190)) implements the classical computer-vision pipeline — colour conversions, filters, feature detectors, matchers, homographies, warps, pose estimation — as **differentiable PyTorch operators**. Every op runs on GPU and backpropagates through its inputs.

This matters for three reasons:

1. **Training geometric priors.** Depth self-supervision (Monodepth2), stereo self-supervision, unsupervised pose nets, NeRF training — all require back-propagating through a projective warp. Kornia makes that one autograd-traced function.
2. **Online data augmentation with geometric consistency.** Kornia's `kornia.augmentation` has a batched, GPU-accelerated augmentation stack that tracks the associated transform matrix — so you can warp labels (keypoints, masks, depth, bounding boxes) consistently with the image. This is the modern replacement for Albumentations when you need differentiable / matrix-tracked augs.
3. **Classical CV on GPU, compile-time.** The kornia + `torch.compile` path is routinely 10–30× faster than equivalent OpenCV code for batched workloads (feature extraction over a 10k-image batch, LAF warping, dense warping).

### The modules a staff CV engineer must know

| Module | Purpose | Example API |
|---|---|---|
| `kornia.geometry.camera` | Pinhole / fisheye / Kannala–Brandt camera models | `PinholeCamera`, `project_points`, `unproject_points` |
| `kornia.geometry.transform` | Rigid, similarity, affine, projective warps | `warp_affine`, `warp_perspective`, `get_perspective_transform` |
| `kornia.geometry.epipolar` | F / E, essential-matrix decomposition, triangulation | `find_fundamental`, `essential_from_fundamental`, `triangulate_points` |
| `kornia.geometry.liegroup` | `SO(3)`, `SE(3)` with exp / log maps | `So3`, `Se3`, `.exp()`, `.log()` |
| `kornia.feature` | SIFT, DISK, KeyNet, SOLD²; descriptors; matchers (LightGlue) | `KeyNetHardNet`, `LightGlue` |
| `kornia.augmentation` | GPU, batched, matrix-tracked augmentations | `AugmentationSequential`, `RandomAffine`, `RandomPerspective` |
| `kornia.losses` | Depth / disparity / SSIM / focal / Dice losses | `ssim_loss`, `depth_smoothness_loss` |

Minimal differentiable projective warp:

```python
import torch
import kornia as K

# Intrinsics as a batched tensor
K_mat = torch.tensor([[[fx, 0., cx], [0., fy, cy], [0., 0., 1.]]])
# Camera in SE(3) — differentiable
pose = K.geometry.liegroup.Se3.exp(torch.randn(1, 6, requires_grad=True))
# Project a batch of 3D points to pixels — fully differentiable
pts_cam = pose.transform(pts_world)  # (B, N, 3)
pix = K.geometry.camera.project_points(pts_cam, K_mat)  # (B, N, 2)
loss = (pix - pix_gt).pow(2).mean()
loss.backward()  # gradients flow into pose and pts_world
```

### Kornia feature stack vs OpenCV feature stack

OpenCV ships SIFT, ORB, AKAZE, BRISK — all imperative, CPU-bound, non-differentiable, with no top-of-charts descriptor on modern benchmarks.

Kornia ships SIFT, DISK ([Tyszkiewicz et al., NeurIPS 2020](https://arxiv.org/abs/2006.13566)), KeyNetHardNet, [LoFTR](https://arxiv.org/abs/2104.00680), [LightGlue](https://arxiv.org/abs/2306.13643), [ALIKED](https://arxiv.org/abs/2304.03608) — the current research frontier, GPU-accelerated and differentiable. The matcher of choice for 2024+ work is **LightGlue** with ALIKED or SuperPoint features; this is what [hloc](https://github.com/cvg/Hierarchical-Localization) (chapter 05) now defaults to.

A production hand-off rule: use **OpenCV for pipelines that must run on CPU without PyTorch** (SLAM in robotics C++, inference-only on constrained edge hardware), **Kornia for pipelines that train or run inside a PyTorch service**. Don't mix the two feature stacks in the same component without knowing you're doing it.

## Convention hygiene — the single most common bug source

A multi-person 3D vision project ships ten different `(R, t)` conventions in its first year. Pick one at the module boundary and do not negotiate downstream.

| Convention axis | Default to pick | Why |
|---|---|---|
| Handedness | Right-handed world | OpenCV, Ceres, GTSAM, ROS all assume right-handed |
| Camera axes | `+z` forward, `+x` right, `+y` down | OpenCV convention; what every pinhole derivation assumes |
| Pose semantics | World-to-camera | OpenCV + Ceres default; matches `X_cam = R X_world + t` |
| Rotation storage | Quaternion `(w, x, y, z)` wire, matrix at compute | Single convention across the codebase |
| Image origin | Top-left `(0, 0)`, `+u` right, `+v` down | OpenCV + PIL default; most hardware libraries agree |
| Depth unit | Metres | SI; decouples from focal-length units |

**Document these at the top of the module's README and in the perception-contract schema (chapter 10).** Half of the "COLMAP ↔ NeRF ↔ gsplat" interop bugs in the wild are convention mismatches, not algorithmic.

Specifically: **nerfstudio, Blender, and OpenGL use different camera-axis conventions than OpenCV / COLMAP.** nerfstudio's docs ship a [conversion reference](https://docs.nerf.studio/quickstart/data_conventions.html); do not guess.

## Drift detection — when a calibration has gone stale

Calibration ages. Thermal drift, mechanical shock, lens re-mount on a factory floor — each shifts intrinsics / extrinsics measurably. Build observability from day one:

- **Reprojection error on known fiducials** placed in the scene — a Charuco tag in the corner of every frame, re-measured daily.
- **Stereo rectification residual** — on a rectified stereo pair, correspondences should lie within ±0.5 px of the same row. Track the 99th-percentile row-residual over a rolling week; alarm on a 2× jump.
- **Vanishing-point consistency** (for cameras imaging known-parallel scene structure — roads, hallways). Chapter 8 of H&Z; compute live.

Make re-calibration a ticketable event, not a surprise. Chapter 10's perception contract includes "calibration-staleness < T days" as a monitored predicate.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Zhang — ["A flexible new technique for camera calibration" (PAMI 2000)](https://www.microsoft.com/en-us/research/wp-content/uploads/2016/02/tr98-71.pdf) | The calibration method every production workflow is running under the hood | 60–90 min |
| Kannala & Brandt — ["A generic camera model and calibration method for conventional, wide-angle, and fish-eye lenses" (PAMI 2006, [IEEE DOI](https://doi.org/10.1109/TPAMI.2006.153))](https://users.aalto.fi/~kannalj1/publications/calibration.pdf) | The fisheye model under `cv2.fisheye` | 45 min |
| [OpenCV calib3d tutorial](https://docs.opencv.org/4.x/d9/db7/tutorial_py_table_of_contents_calib3d.html) | API conventions, flags, common pitfalls | 90 min |
| Riba et al. — ["Kornia" (WACV 2020, arXiv:1910.02190)](https://arxiv.org/abs/1910.02190) | Why differentiable classical CV matters | 45 min |
| [Kalibr](https://github.com/ethz-asl/kalibr) README + wiki | The multi-camera + IMU calibration workflow every VI-SLAM team runs | 2 h |
| [nerfstudio data conventions](https://docs.nerf.studio/quickstart/data_conventions.html) | The axis / pose conventions NeRF-world uses — chapter 08 depends on this | 20 min |

## Summary

- Calibration uses Zhang's method under the hood; ChArUco is the default target; aim for ≤ 0.5 px RMS and sanity-check `cx, cy, fx, fy, distCoeffs` individually, not just the RMS.
- OpenCV's `calib3d` is the imperative reference; `cv2.USAC_MAGSAC` as RANSAC is a strict upgrade from vanilla RANSAC.
- Kornia is the differentiable-CV reference — use it when your pipeline trains or runs inside PyTorch, and when augmentations need matrix-tracked geometric consistency.
- Pin conventions at the module boundary: right-handed world, `+z` forward camera, world-to-camera pose, quaternion storage, metres. Document in the perception contract (chapter 10).
- Monitor calibration drift as a first-class observability signal; stale calibration is the hidden root cause of half of the 3D-stack bugs you will inherit.
