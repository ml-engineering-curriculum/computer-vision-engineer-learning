# Multi-View Geometry and Camera Models at Engineer Depth

## Why this matters

Every 3D vision system in production — stereo depth on a warehouse robot, structure-from-motion for an inspection drone, NeRF / 3DGS for a digital-twin pipeline, visual-inertial SLAM for an AR headset — rests on the same classical substrate: a projective camera model, two-view epipolar geometry, triangulation, and non-linear refinement (bundle adjustment). The deep-learning layer on top (RAFT, DUSt3R, Instant-NGP, 3D Gaussian Splatting) does not replace this substrate; it rides on it. When a NeRF explodes after 2k iterations, the first hypothesis is "COLMAP's intrinsics are wrong" — and you need the geometry to read the hypothesis.

This chapter treats **Hartley & Zisserman (2nd ed.) chapters 1–9** as the canonical reference ([Cambridge University Press, 2004](https://www.cambridge.org/core/books/multiple-view-geometry-in-computer-vision/0B6F289C78B2B23F596CAA76D3D43F7A); draft chapters [archived here](https://www.robots.ox.ac.uk/~vgg/hzbook/)) and pins what a staff-altitude CV engineer must *actually* carry day-to-day versus what they can look up when the problem arrives.

## Reading Hartley & Zisserman at engineer depth

H&Z is 650 pages of projective geometry. Read it twice in your career: once in school at depth, once as an engineer looking for the two formulas that unblock your ticket. The engineer re-read is a scanning read — know what is where, carry the key formulas, defer proofs.

| Chapter | Topic | What a staff CV engineer must carry |
|---|---|---|
| 1 | Introduction — the projective transformation | The idea that homographies, affine, Euclidean are nested special cases; what each preserves |
| 2 | Projective geometry 2D | Homography matrix `H`, DLT, the line at infinity, conics (cross-reference only) |
| 3 | Projective geometry 3D | The plane at infinity, the absolute conic (why calibration is possible) |
| 4 | Estimation — 2D projective transformations | Normalized DLT, the 4-point algorithm, RANSAC framing |
| 5 | Algorithm evaluation | Covariance propagation, Monte-Carlo validation, geometric vs algebraic error |
| 6 | Camera models | Pinhole model, K matrix, finite / infinite cameras, principal point, skew |
| 7 | Computation of the camera matrix P | DLT for P, resectioning, calibration from a known scene |
| 8 | More single-view geometry | Vanishing points, the IAC and ω, single-view metrology (useful for camera prior from a single image) |
| 9 | Epipolar geometry and the fundamental matrix | **Carry this chapter in your head.** F / E, 7-point / 8-point algorithms, epipolar constraint, degeneracies |

Chapters 10–22 (trifocal tensor, N-view, autocalibration, duality) are deep reference — you read them when the problem forces you to.

## The pinhole camera model — the one formula everyone must carry

A world point `X = (X, Y, Z, 1)^T` (homogeneous 3D coordinate) projects to an image point `x = (u, v, 1)^T` through:

```
x  =  K · [R | t] · X
     ─────    ─────
     intrinsics  extrinsics
```

where `K` is the 3×3 upper-triangular intrinsic matrix:

```
       ⎡ fx   s    cx ⎤
K  =   ⎢ 0    fy   cy ⎥
       ⎣ 0    0    1  ⎦
```

- `fx, fy` — focal lengths in pixels (usually `fx ≈ fy`; strictly equal for square pixels).
- `cx, cy` — principal point in pixels (usually near the image centre; **do not** assume exactly `(W/2, H/2)`).
- `s` — axis skew; zero for every modern sensor.

`[R | t]` is the 3×4 extrinsic matrix — `R` is the world-to-camera rotation and `t` is the world-origin's position in camera coordinates (**not** the camera's position in world coordinates — this sign error is the single most common bug in SfM code).

The full camera matrix `P = K · [R | t]` is 3×4; `x ~ P · X`, where `~` means "equal up to a positive scalar" (projective equivalence).

### Lens distortion — the non-linear correction nobody skips

Real lenses do not satisfy the linear pinhole model. OpenCV's standard distortion model has five parameters (`k1, k2, p1, p2, k3`) — three radial (even-order polynomial in `r = sqrt(x^2 + y^2)`) and two tangential:

```
x_distorted = x · (1 + k1·r^2 + k2·r^4 + k3·r^6)  +  [tangential terms]
```

The right way to think about this operationally: you calibrate once per lens → store `K` and `distCoeffs` → undistort every incoming frame through `cv2.undistort` or `cv2.initUndistortRectifyMap` (precompute the maps, remap each frame; this is ~10× faster). After undistortion, the pinhole model holds.

Fisheye and omnidirectional lenses need a different model — `cv2.fisheye` (Kannala-Brandt) or the Scaramuzza / OCamCalib model. Wide-FoV ADAS cameras ship with the Kannala-Brandt model; do not try to fit a 5-param radial polynomial to a 180° lens.

See chapter 02 for the calibration workflow end-to-end.

## Two-view geometry — F, E, and the epipolar constraint

Given two images of a static scene from different viewpoints, and a point `x` in the first image, the corresponding point `x'` in the second image is constrained to lie on a line — the **epipolar line**. The algebraic form:

```
x'^T · F · x  =  0
```

where `F` is the 3×3 **fundamental matrix**. F has 7 degrees of freedom (9 elements, minus scale, minus `det F = 0`). The epipolar constraint is **the** geometric foundation under SfM, visual SLAM, two-view triangulation, and multi-view self-supervision.

The **essential matrix** `E` is the calibrated version: `E = K'^T · F · K`. E has 5 DOF and decomposes into a relative rotation + translation up to scale:

```
E  =  [t]_× · R
```

where `[t]_×` is the skew-symmetric matrix of `t`. Decomposition via SVD gives four candidate `(R, t)` pairs; cheirality (both triangulated points in front of both cameras) selects the correct one.

### Estimating F and E — the 7-, 8-, and 5-point algorithms

- **8-point algorithm** (linear). Needs 8 correspondences, normalized by Hartley's recipe (chapter 11 of H&Z): center and scale each image so correspondences have mean 0 and avg distance √2. Without normalization, the condition number explodes and F is numerical garbage. `cv2.findFundamentalMat(..., method=cv2.FM_8POINT)`.
- **7-point algorithm**. Exploits `det F = 0` for one fewer correspondence. The minimum needed to run inside RANSAC with F.
- **5-point algorithm** (Nistér, PAMI 2004, [IEEE DOI](https://doi.org/10.1109/TPAMI.2004.17)). Estimates **E** from 5 correspondences when K is known — the production default for monocular VO / visual SLAM. `cv2.findEssentialMat(..., method=cv2.RANSAC)`.

In production, you almost always run one of these inside **RANSAC** (or MAGSAC++ / USAC, which are faster and better; see OpenCV's [`cv2.USAC_MAGSAC`](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html)). RANSAC iterations needed: `N = log(1 - p) / log(1 - w^s)` where `w` is inlier ratio, `s` is the sample size, `p` is confidence (typically 0.999). A 5-point RANSAC at `w = 0.5` needs ~145 iterations; at `w = 0.2`, ~3500. This is why outlier rejection on the correspondences (ratio test, mutual nearest neighbor) *before* RANSAC makes or breaks the pipeline.

### Degeneracies — the scenarios where F / E fail silently

A staff-level reflex is to name degeneracies on reflex and detect them on the inlier set:

- **Pure rotation.** Baseline is zero → no triangulation. E is rank-deficient; F collapses to a homography. Diagnose: if the translation component of recovered pose is ~zero relative to rotation, you have pure rotation — fall back to a homography, don't triangulate.
- **Planar scene.** All correspondences lie on a plane → F is ambiguous (one-parameter family). Diagnose: fit a homography H; if its inlier count ≈ F's inlier count, the scene is degenerate for F.
- **Short baseline / small motion.** Triangulation angle `α < ~2°` → depth error scales as `1/sin α`. Diagnose: reject triangulated points whose parallax angle is below a floor (COLMAP's default is 1.5° for sparse SfM).
- **Repeating structure.** Correspondences are visually valid but geometrically misassigned (classic problem on façades, chessboard-pattern textures, rows of identical seats). Diagnose: track inlier ratio across RANSAC; mutual-ratio-test tuning or geometric verification (homography on planes + F across planes) is the fix.

GCRANSAC / MAGSAC++ handle some of these better than classical RANSAC; see [Barath et al., CVPR 2020](https://arxiv.org/abs/1912.05909).

## Triangulation — from two 2D points to one 3D point

Given corresponding points `x`, `x'` and camera matrices `P`, `P'`, triangulate `X`:

- **Linear (DLT) triangulation.** Stack the four linear equations from `x × P·X = 0` and `x' × P'·X = 0`, solve by SVD. Fast, biased, every production codebase uses it as an initialization. `cv2.triangulatePoints`.
- **Optimal (midpoint / Hartley–Sturm) triangulation.** Minimize reprojection error; non-linear refinement on top of DLT. H&Z §12.5 gives the closed form for two views; for N views, drop into bundle adjustment.

The one practical fact engineers often miss: **DLT triangulation is not translation-invariant** without input normalization. Use `cv2.triangulatePoints` then always, immediately, refine with reprojection minimization if the triangulated depth matters downstream.

## Bundle adjustment — the final refinement every SfM / SLAM pipeline runs

Bundle adjustment (BA) jointly refines camera parameters (`K_i`, `R_i`, `t_i`) and 3D points `X_j` by minimizing total reprojection error:

```
   min    Σ_{i, j in V}  ρ( ‖ x_ij  −  π(K_i, R_i, t_i, X_j) ‖² )
 K,R,t,X
```

where `V` is the set of (camera, point) visibility pairs, `π` is the projection function (including distortion), and `ρ` is a robust loss (Huber or Cauchy) that de-weights outliers.

This is a sparse non-linear least squares problem. The sparsity structure — each observation touches exactly one camera and one point — is what makes it tractable at million-point scale. The canonical solvers:

- **[Ceres Solver](http://ceres-solver.org/)** (Google). The reference BA implementation; what COLMAP, OpenMVG, and most research codebases use. Documented in [Agarwal, Mierle et al.](https://ceres-solver.org/ceres-solver.pdf). C++ with Python bindings via [`pyceres`](https://github.com/cvg/pyceres).
- **[g2o](https://github.com/RainerKuemmerle/g2o)** (Rainer Kümmerle et al., ICRA 2011). ORB-SLAM3's default backend. C++, graph-first API.
- **[GTSAM](https://gtsam.org/)** (Dellaert, Georgia Tech). iSAM2 incremental smoothing; dominant in robotics VI-SLAM / factor-graph work.

The **Schur complement** is the trick: eliminate the `X_j` block, solve the reduced normal equations on `K, R, t` only, back-substitute `X_j`. Agarwal et al.'s [sparse BA survey](https://www.cs.cornell.edu/~snavely/research/bundle_adjustment_survey.pdf) is the staff-level reference.

A production smell test: BA is diverging or oscillating. Nine times in ten, one of the following is wrong — wrong distortion model, duplicate points not merged, principal point initialized at exactly `(W/2, H/2)` with no prior slack, or a few outlier correspondences with 100-pixel residuals pulling the gradient. Robust Huber loss with `δ = 1.5 px` mitigates the last; the others are structural bugs in the pipeline before BA.

## Rotations in practice — SO(3), SE(3), and the parameterizations that do not explode

Rotations are the single most error-prone part of practical 3D vision. You will see six parameterizations in code; carry the trade-offs:

| Parameterization | Dimensions | When to use | Pitfall |
|---|---|---|---|
| Rotation matrix `R ∈ SO(3)` | 9 (6 constraints) | Storage, export, interop | Can't be freely optimized — must project to SO(3) |
| Euler angles (XYZ, ZYX, ...) | 3 | Human reading only | Gimbal lock; convention per-library; do not use for math |
| Quaternion (unit) | 4 (1 constraint) | Interpolation, storage | Normalization drift; double cover (`q` and `−q` are same) |
| Axis-angle / Rodrigues | 3 | Optimization — compact, no constraints | Discontinuous at `‖θ‖ = π` |
| `so(3)` Lie-algebra tangent | 3 | Optimization on manifolds | Needs exp / log maps (`cv2.Rodrigues`, SE(3) in Sophus / theseus) |
| 6D continuity (Zhou et al., [arXiv:1812.07035](https://arxiv.org/abs/1812.07035)) | 6 | Neural network outputs for rotations | Must Gram-Schmidt; worth it — 3D / 4D representations hurt learning |

Operational defaults:
- Store rotations as quaternions, pass across the wire as quaternions.
- Optimize in `so(3)` / `se(3)` with Sophus / Lie-group libraries in C++, or `kornia.geometry.liegroup` in Python.
- Neural nets predicting rotations should output the 6D continuous representation (Zhou et al.), not a quaternion and not Euler angles.

The [`Sophus` library](https://github.com/strasdat/Sophus) is the C++ reference for SE(3) / SO(3); [`theseus`](https://github.com/facebookresearch/theseus) brings Lie-group optimization to PyTorch; [`pypose`](https://github.com/pypose/pypose) is the newer Python-first option.

## What the pipeline looks like end-to-end

```
raw frames  →  undistort  →  feature extraction (SIFT / SuperPoint / ALIKED)
                               ↓
                             correspondences (mutual-NN + ratio test)
                               ↓
          essential matrix (5-point + MAGSAC++)   ──── degeneracy check
                               ↓
                   recover (R, t) up to scale
                               ↓
                   triangulate (DLT → optimal)
                               ↓
                   bundle-adjust (Ceres / g2o / GTSAM)
                               ↓
                   dense depth / NeRF / 3DGS / SLAM map
```

This chapter covers up to the dashed line; chapter 02 covers calibration (the inputs to this pipeline); chapter 05 covers how COLMAP implements it at scale; chapter 06 covers how ORB-SLAM3 runs it online.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Hartley & Zisserman — [chapters 1, 2, 4, 6, 7, 9](https://www.robots.ox.ac.uk/~vgg/hzbook/) | The projective-geometry substrate; carry chapter 9 in your head | 8–12 h first read; 2 h re-read |
| Agarwal et al. — [Building Rome in a Day (ICCV 2009)](https://grail.cs.washington.edu/rome/rome_paper.pdf) | What large-scale SfM looked like before COLMAP; the Schur-complement trick at scale | 60–90 min |
| Nistér — [Efficient 5-point solver (PAMI 2004)](https://doi.org/10.1109/TPAMI.2004.17) | The 5-point algorithm every modern SfM / VO uses | 45 min |
| Barath et al. — [MAGSAC++ (CVPR 2020)](https://arxiv.org/abs/1912.05909) | The RANSAC variant that is the current default in OpenCV | 30 min |
| Zhou et al. — [6D continuity (CVPR 2019)](https://arxiv.org/abs/1812.07035) | Why neural nets output rotations in 6D, not quaternions | 30 min |
| Ceres Solver — [docs](http://ceres-solver.org/) | The reference BA implementation; read the tutorial + bundle adjustment examples | 2 h |

## Summary

- The pinhole model `x = K [R|t] X` plus a distortion correction is the entire input contract for every 3D vision pipeline in this module.
- Carry the fundamental matrix / essential matrix / epipolar constraint in your head; know the 5-point algorithm, its RANSAC framing, and its degeneracies (pure rotation, planar scene, short baseline).
- Triangulation is DLT then non-linear refinement — never trust raw DLT depth for anything downstream.
- Bundle adjustment is a sparse non-linear least squares problem; Ceres / g2o / GTSAM are the three solvers you must recognise by name.
- Rotations: optimize in Lie-algebra, store as quaternions, output from NNs as 6D continuous — never Euler.
- Chapters 02 (calibration + Kornia / OpenCV) and 05 (COLMAP SfM) build directly on this substrate.
