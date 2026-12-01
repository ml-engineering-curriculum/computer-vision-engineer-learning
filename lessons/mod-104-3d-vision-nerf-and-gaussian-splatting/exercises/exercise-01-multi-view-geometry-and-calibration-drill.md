# exercise-01: Multi-View Geometry and Calibration Drill

**Estimated effort:** 3 hours.

## Objective

Rebuild the calibration + two-view geometry pipeline from first principles — intrinsics from a ChArUco target, fundamental matrix with RANSAC, essential matrix + pose recovery, DLT triangulation, bundle adjustment with Ceres (or `pyceres`). Ship it as a reproducible Python notebook / script that a CV reviewer can run against your test data in < 10 minutes.

This is the *mechanical* substrate of chapter 01 and chapter 02 — once you can do this on reflex, nothing else in the module looks hard.

## Prerequisites

- Chapters 01 (multi-view geometry + camera models) and 02 (calibration + OpenCV / Kornia).
- `opencv-python` + `opencv-contrib-python` (for `aruco`), `pyceres` (or Ceres directly), `kornia`, `matplotlib`.
- Hartley & Zisserman chapters 4, 6, 7, 9 at scan-through depth.
- Access to a camera (phone or webcam) and a printed ChArUco board, OR a public calibration dataset (e.g., [EuRoC MAV](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) or the [KITTI stereo pairs](https://www.cvlibs.net/datasets/kitti/raw_data.php)).

## Problem statement

Pick **one** of two tracks.

- **Track A — Your own capture.** Print a ChArUco board (`cv2.aruco.CharucoBoard`). Capture ≥ 20 images of it from diverse angles with your phone or laptop camera. Then capture two overlapping scenes of a textured desk / shelf (Scene 1 and Scene 2) — 2 to 10 posed images each.
- **Track B — Public dataset.** Use the [EuRoC MAV](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) `cam0` stream (or a KITTI sequence). Treat the first 20 images as a calibration view; pick two views with sufficient baseline as the test pair.

Then build the following **five-stage pipeline**, with a numeric or visual check at each stage.

### Stage 1 — Camera calibration

- Detect ChArUco corners (`cv2.aruco.detectMarkers` + `cv2.aruco.interpolateCornersCharuco`) OR load known intrinsics for the public dataset.
- Run `cv2.aruco.calibrateCameraCharuco` (or the dataset's published values).
- **Deliverable:** `K`, `distCoeffs`, per-image RMS histogram, undistorted sample image + grid overlay.

### Stage 2 — Feature extraction and matching

- Extract SIFT features with OpenCV, **and** extract ALIKED features with Kornia.
- Match with mutual nearest neighbour + Lowe ratio test; then also with LightGlue in Kornia.
- **Deliverable:** inlier count + match visualisation for both feature stacks.

### Stage 3 — Two-view geometry

- Estimate the essential matrix `E` from matched points with `cv2.findEssentialMat(method=cv2.USAC_MAGSAC)`.
- Recover `(R, t)` with `cv2.recoverPose`.
- **Deliverable:** the number of RANSAC inliers, the recovered `(R, t)`, a visualisation of a few epipolar lines overlaid on both images.

### Stage 4 — Triangulation

- Triangulate inlier correspondences with `cv2.triangulatePoints` (DLT).
- Verify cheirality (`z > 0` in both camera frames).
- **Deliverable:** a 3D scatter plot of triangulated points; reprojection-error histogram.

### Stage 5 — Bundle adjustment

- Build a two-view BA problem in `pyceres` (or `ceres-python`). Decision variables: `(R_1=I, t_1=0)` fixed; `(R_2, t_2)`, `K`, and all 3D points free.
- Use Huber loss with `δ = 1.5 px`.
- **Deliverable:** before-and-after reprojection-error histogram; show BA reduces mean reprojection error by ≥ 30% vs the DLT initialization.

## Requirements

1. The notebook / script runs end-to-end on one command.
2. All numeric outputs are in a single JSON report at the end (`report.json`): intrinsics, reprojection error, inlier counts, pose, triangulated-point count, BA improvement delta.
3. Every stage emits a single PNG visualisation (6 total; ~1920×1080). Store under `./figures/`.
4. Pin the OpenCV + Kornia + pyceres versions in a `requirements.txt`.
5. Add a short "convention sanity check" assertion: `(R, t)` is world-to-camera (OpenCV convention); `np.linalg.det(R)` is `+1` not `-1`; `norm(quaternion(R)) == 1`.
6. Use `cv2.USAC_MAGSAC`, not `cv2.RANSAC`.

## Starter guidance

- The **single most common bug** is axis / handedness mismatch when you pass the first camera's identity pose into BA. Pin it: `P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])`.
- `cv2.triangulatePoints` returns points in **homogeneous** coordinates — remember to divide by `w`.
- When pose recovery gives you `(R, t)`, `t` is unit-norm (the essential-matrix trick). Scale is undetermined; you can anchor it to any convenient value for this exercise.
- For stage 5, start with `pyceres` — the Python binding is strict about Jacobian shapes; follow their [two-view SfM tutorial](https://github.com/cvg/pyceres/tree/master/examples). If you cannot install `pyceres`, use `scipy.optimize.least_squares` with the sparse Jacobian — slower but equivalent for a two-view toy.
- For the ChArUco target, [OpenCV's tutorial](https://docs.opencv.org/4.x/da/d13/tutorial_aruco_calibration.html) is the canonical reference. Do not re-derive.
- Report the **triangulation-angle histogram** — correspondences with `α < 1°` are untrustworthy and should not count in the "triangulation worked" assertion.

## Acceptance criteria

A reviewer running your notebook can:

1. Reproduce every numeric result (deterministic seed; pinned versions).
2. Read `report.json` and know: mean reprojection error pre-calibration, post-calibration, pre-BA, post-BA; inlier counts; pose quality.
3. Inspect the six PNG figures and verify visually: undistorted grid is straight; epipolar lines land on corresponding points; triangulated points form a recognisable scene geometry.
4. Verify the convention-sanity assertion (`det(R) == 1`, world-to-camera direction) passed.
5. Agree that BA reduced reprojection error by ≥ 30% from DLT (this is the test that catches "BA is really a no-op" bugs).

Self-check: can you explain in two sentences *why* the 8-point algorithm needs normalization (Hartley 1997)? If not, re-read H&Z §11.1 before submitting.

## Stretch goals

- **Add a third view** and extend BA to three-view. Re-run; the reprojection-error delta vs two-view BA should be positive.
- **Compare SIFT + mutual-NN + ratio test** against **ALIKED + LightGlue** quantitatively: inlier counts, final BA reprojection error, wall-clock time.
- **Degeneracy detection.** Make a second test pair with (near-)pure rotation. Show that `cv2.findEssentialMat` returns an unreliable pose and `cv2.findHomography`'s inlier count is near-equal to E's. Write a two-line detector for this.
- **Rotation parameterisations.** Fit BA with the rotation parameterised as (a) axis-angle, (b) quaternion with unit-norm projection, (c) `so(3)` Lie-algebra via Kornia. Compare convergence speed.
- **MAGSAC++ ablation.** Rerun stage 3 with `cv2.RANSAC` (default) vs `cv2.USAC_MAGSAC`. Report the inlier-count delta and the pose RMSE against ground-truth (if the public dataset gives it).
