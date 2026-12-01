# Classical CV Vocabulary — The Shared Language This Role Keeps

## Why this matters

Modern CV is dominated by learned feature extractors, but the vocabulary the field uses — image formation, pinhole and lens models, photometric calibration, filtering, edges, features, segmentation fundamentals — is still classical. Papers assume it. Downstream engineers use it. Interviewers test it. A staff-altitude CV Engineer who cannot discuss distortion models with a camera-sensor vendor, or who cannot read the geometry section of a modern SLAM paper, is at a real disadvantage.

This chapter refreshes the vocabulary that the rest of the track consumes. It leans on two canonical references:

- **Szeliski, *Computer Vision: Algorithms and Applications* (2nd ed., 2022)**, [free PDF via szeliski.org/Book/](https://szeliski.org/Book/). Chapters 1–4 are the usable minimum: introduction, image formation, image processing, model fitting and optimization. Later chapters (feature detection, segmentation, recognition, 3D reconstruction, deep learning) are referenced throughout the track.
- **Forsyth & Ponce, *Computer Vision: A Modern Approach* (2nd ed., 2012)**, [publisher page](https://www.pearson.com/en-us/subject-catalog/p/computer-vision-a-modern-approach/P200000003519). Treat Forsyth & Ponce as the complementary reference for parts of this vocabulary that Szeliski covers more briefly — the physical-optics side of image formation, probabilistic models for recognition, texture.

Neither book is a prerequisite for shipping a deep model today. Both are prerequisites for being credible at this altitude.

## Image formation (Szeliski ch. 2; Forsyth & Ponce part I)

The scene-to-sensor pipeline every camera-based perception stack rides on:

```
scene radiance (W/m²/sr) → lens → aperture → sensor (Si or InGaAs) →
analog gain + ADC → raw Bayer pixels → ISP (demosaic, white balance,
gamma, tone-map) → 8/10/12-bit image → ...
```

### The pinhole camera

The simplest useful camera model. A 3D world point `X = (X, Y, Z)` projects to a 2D image point `x = (u, v)` via:

```
u = fx · X/Z + cx
v = fy · Y/Z + cy
```

packaged in the intrinsic matrix `K` you met in chapter 03. Homogeneous coordinates make the maths clean and generalise to projective transformations (used in multi-view geometry — `mod-104`).

### Lenses and distortion

Real lenses add radial and tangential distortion. The Brown–Conrady model with coefficients `(k1, k2, p1, p2, k3)` is the default for perspective lenses; the Kannala–Brandt model handles fisheye / wide-angle. Undistortion is a per-pixel remap that straightens lines before downstream processing — [`cv2.undistort`](https://docs.opencv.org/) and [`cv2.fisheye.undistortImage`](https://docs.opencv.org/) are the usable implementations.

### The digital-camera pipeline

The sensor array measures spectral intensity per pixel through a colour filter array (Bayer pattern is the common one). The ISP then:

- **Demosaics (debayer).** Interpolates full RGB per pixel from the Bayer mosaic.
- **Linearises and white-balances.** Normalises illumination colour.
- **Tone-maps.** Compresses HDR scene radiance into the display-bit output range.
- **Denoises and sharpens.** Trades signal-to-noise for perceived crispness.
- **Gamma / colour-space encodes.** Outputs sRGB or Rec. 709 or Rec. 2020 depending on target.

Each stage affects downstream model behaviour. A staff-altitude engineer can argue with a sensor vendor about the ISP tune. Reference: [Szeliski ch. 2](https://szeliski.org/Book/) for the physics; [OpenCV docs](https://docs.opencv.org/) for working APIs.

### Photometric calibration

Separate from geometric calibration. Photometric calibration pins down the mapping from sensor radiance to pixel values — essential for any method that fuses images across different cameras, different exposures, or different white balances. HDR merging, multi-exposure fusion, and PBR-inverse-rendering pipelines all depend on it.

## Image processing: filtering, pyramids, edges (Szeliski ch. 3)

### Linear filtering and convolution

The operation every CNN inherits. A 2D linear filter `h(i, j)` convolved with image `f(x, y)` produces:

```
g(x, y) = Σᵢⱼ h(i, j) · f(x − i, y − j)
```

Gaussian smoothing, box blur, Sobel / Scharr gradient, Laplacian edge enhancement are all linear filters. The standard library is OpenCV (`cv2.filter2D`, `cv2.GaussianBlur`), scipy.ndimage, Kornia (differentiable PyTorch), DALI (GPU-accelerated preprocessing).

### Non-linear filtering

Median, bilateral, non-local means. The bilateral filter smooths while preserving edges — a prior that shows up repeatedly in low-level vision tasks. Learned analogues (guided filtering, learned bilateral) are common in production ISPs.

### Image pyramids and multi-scale

A Gaussian pyramid is a cascade of downsampled, blurred versions of the image; a Laplacian pyramid stores the differences. Multi-scale processing is the direct ancestor of feature-pyramid networks (FPN) and transformer window hierarchies (Swin). Understanding the pyramid helps you reason about the receptive field of modern architectures.

### Edge detection

The Canny pipeline (smooth → gradient → non-maximum suppression → hysteresis thresholding) is still a usable baseline for edge maps and a canonical interview topic. Modern learned edge detectors (HED, DexiNed, EDTER) fill the quality gap; the classical pipeline remains the explanation and the fallback.

### Morphological operations

Erosion, dilation, opening, closing, skeletonisation. The toolbox for cleaning up binary masks after segmentation. Still used in most production segmentation post-processing.

## Features: detection, description, matching (Szeliski ch. 7 in the 2nd ed. 2022 reorganisation)

Learned backbones have mostly displaced classical features at the top of modern pipelines, but the vocabulary persists everywhere — SLAM front-ends (ORB in ORB-SLAM3), SfM pipelines (COLMAP uses SIFT), calibration targets, data-augmentation debugging, interviewer favourites.

- **SIFT (Scale-Invariant Feature Transform, Lowe 2004)** — multi-scale DoG keypoints with 128-D orientation-normalised gradient descriptors. Patent-expired; free in OpenCV `cv2.SIFT_create`.
- **SURF (2006)** — faster SIFT variant. Still patented in some jurisdictions; check your use case.
- **ORB (Oriented FAST + Rotated BRIEF, 2011)** — binary descriptor, extremely fast. The default feature in ORB-SLAM3 and other real-time SLAM stacks.
- **BRISK, AKAZE, KAZE, FAST+BRIEF** — related families with different speed / robustness trade-offs.
- **Learned features** — SuperPoint (Magic Leap, 2018), R2D2, DISK; LoFTR for learned dense matching; LightGlue / SuperGlue as learned matchers. Covered at working depth in `mod-104`.

The classical interface — keypoints + descriptors + matching with a nearest-neighbour + RANSAC filter — is still the cognitive scaffolding on which learned alternatives sit.

## Segmentation fundamentals

Before the deep segmentation families (`mod-103`), four classical methods ground the vocabulary:

- **Thresholding and Otsu's method.** Finds an optimal single threshold by minimising intra-class variance. Still used for binary segmentation of microscopy images and industrial inspection with controlled lighting.
- **Region growing and watershed.** Floods seeds through gradient landscapes to grow contiguous regions. The intuition behind many instance-separation heuristics.
- **Graph-cut / normalised-cut / GrabCut.** Models segmentation as a minimum-cut problem on a pixel graph. Still a useful mental model for understanding dense prediction.
- **Active contours and level sets.** Continuous curve-evolution methods. Historical lineage behind modern mask-refinement techniques.

Szeliski ch. 5 (2nd ed.) and Forsyth & Ponce part V both cover these. The CV Engineer uses them rarely in production but references them regularly in review and in hiring.

## Colour spaces

Memorise the usable ones and when each is used:

- **RGB / sRGB** — default display colour space. Default input to most models.
- **HSV / HSL** — hue-saturation decomposition. Useful for colour-based thresholding and augmentation.
- **Lab / CIELAB** — perceptually uniform, used in some low-level vision losses and colour-matching pipelines.
- **YCbCr / YUV** — luminance + chrominance; the native space for most video codecs and for some low-light pipelines.
- **Linear RGB vs gamma-encoded RGB** — the distinction that bites train/inference parity when augmentation libraries handle gamma differently.

## Geometric transformations

A refresher in the transformation hierarchy:

- **Rigid (6-DoF)** — rotation + translation. Preserves distances and angles. Sensor extrinsics are rigid transforms.
- **Similarity (7-DoF)** — adds uniform scale.
- **Affine (6-DoF in 2D, 12-DoF in 3D)** — preserves parallelism; the natural model for many augmentation families.
- **Projective / homography (8-DoF in 2D)** — the 2D-to-2D transformation induced by a plane in the scene, used in panorama stitching and planar-tracking.
- **General non-linear** — lens distortion, optical-flow warping, image-registration deformable transforms.

Understanding what each preserves matters when you choose an augmentation (e.g., random perspective warp vs random affine), when you set up a calibration pattern, and when you read a classical-paper derivation.

## The honest scope of this chapter

This chapter is a *refresh*, not a textbook. If you have never seen the vocabulary before, you are not ready for level 40 — go read Szeliski 1–4 and Forsyth & Ponce parts I–III first (listed in [`PREREQUISITES.md`](../../PREREQUISITES.md)). If you have seen it but it is rusty, the exercise 03 reading plan is designed to get you fluent again in one focused session.

What this chapter does *not* teach: the full multi-view geometry stack (`mod-104`), deep feature families (`mod-102`), modern detection / segmentation heads (`mod-103`). This is the ground underneath those.

## Summary

- Szeliski 2nd ed. (2022) chapters 1–4 and Forsyth & Ponce are the canonical vocabulary this role is expected to stay fluent in.
- Image formation — pinhole, lens distortion models, the digital-camera pipeline, photometric calibration — grounds everything in chapter 03 of this module and in `mod-104`.
- Image processing — linear and non-linear filtering, pyramids, edges, morphology — is the classical heritage every CNN layer and every post-processing pass inherits.
- Classical features (SIFT / SURF / ORB) and their learned successors (SuperPoint, LoFTR, LightGlue) are the vocabulary of SLAM, SfM, and interviews.
- Classical segmentation (thresholding, region growing, graph cut, active contours) remains referenced in review even when production uses learned segmentation.
- Colour-space and geometric-transformation vocabulary is the lingua franca of augmentation debugging and papers.
