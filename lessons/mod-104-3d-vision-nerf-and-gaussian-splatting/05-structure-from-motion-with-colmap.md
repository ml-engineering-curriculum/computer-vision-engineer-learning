# Structure-from-Motion with COLMAP

## Why this matters

Structure-from-motion (SfM) is the offline batch reconstruction primitive that sits upstream of **every** NeRF (chapter 08), **every** 3D Gaussian Splatting training (chapter 09), and **every** multi-view stereo pipeline (chapter 04). Give it a bag of images with no pose information; it returns calibrated cameras, sparse 3D points, and visibility — the input contract every neural-reconstruction method depends on.

[**COLMAP**](https://colmap.github.io/) ([Schönberger & Frahm, CVPR 2016, "Structure-from-Motion Revisited," arXiv:1604.04143](https://arxiv.org/abs/1604.04143)) is the reference SfM implementation. It is open-source (BSD), it ships as a C++ binary + Python bindings ([`pycolmap`](https://github.com/colmap/pycolmap)), and its database format is the de-facto interchange format for 3D vision pipelines. The nerfstudio, gsplat, OpenSplat, OpenMVS, and Instant-NGP data pipelines all consume a COLMAP export directly.

This chapter pins what COLMAP does, where it breaks, how to run it well, and the modern options (GLOMAP, hloc, Pixel-Perfect SfM) that augment or replace parts of it.

## The SfM pipeline COLMAP implements

COLMAP implements the **incremental SfM** pipeline, described in two canonical papers:

- [Schönberger & Frahm, CVPR 2016, arXiv:1604.04143](https://arxiv.org/abs/1604.04143) — "Structure-from-Motion Revisited" (the overall pipeline).
- [Schönberger, Zheng, Pollefeys & Frahm, ECCV 2016, arXiv:1607.00949](https://arxiv.org/abs/1607.00949) — "Pixelwise View Selection for Unstructured Multi-View Stereo" (the MVS half).

Stages:

```
raw images
   ↓
Feature extraction (SIFT by default, can swap to DL features via hloc)
   ↓
Image matching  (exhaustive / sequential / vocab-tree / spatial)
   ↓
Geometric verification (F / E / H + RANSAC; triple-camera checks)
   ↓
Initial two-view reconstruction  (seed pair with large baseline, many inliers)
   ↓
Incremental registration  (one image at a time via PnP RANSAC)
   ↓ ← Triangulate new points ← Local BA ← Image selection ←
   ↓
Global bundle adjustment  (Ceres, with Schur complement)
   ↓
Dense reconstruction  (PatchMatch MVS) — optional
   ↓
Export: cameras.bin, images.bin, points3D.bin  (the universal format)
```

### Each stage in operational detail

- **Feature extraction.** Default: SIFT (GPU-accelerated when CUDA is available). Modern replacement via hloc (below): SuperPoint / ALIKED / DISK / AKAZE. One image → ~2–8k keypoints + descriptors. Store in the COLMAP SQLite database.
- **Image matching.** Which image pairs to match? `exhaustive` (every pair, O(N²)) for small sets; `sequential` (temporal neighbours) for video; `vocabulary_tree` ([Schönberger et al., CVPR 2016, arXiv:1604.05788](https://arxiv.org/abs/1604.05788)) for large collections; `spatial` using GPS priors.
- **Geometric verification.** Each candidate match is verified by F / E / H estimation under RANSAC. Three models: F (general), E (calibrated), H (planar). COLMAP keeps whichever explains the matches with highest inlier count; this is also the stage that detects planar-degenerate pairs.
- **Initial two-view.** Pick a seed pair with many inliers and a strong baseline (> some threshold on triangulation angle). Triangulate initial 3D points.
- **Incremental registration.** For each next image: find images with best 2D–3D correspondence overlap, register via PnP (`solvePnPRansac`), triangulate new points from new correspondences, locally bundle-adjust to prevent drift.
- **Global BA.** After every K new cameras (or at the end), run a global bundle adjustment on all cameras + points. This is where Ceres's Schur-complement + sparse solvers are load-bearing.

### What gets written to disk

COLMAP outputs (binary and text forms):

- `cameras.bin / cameras.txt` — intrinsics per camera model (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `FULL_OPENCV`, `FOV`, `SIMPLE_RADIAL_FISHEYE`, `RADIAL_FISHEYE`, `OPENCV_FISHEYE`, `THIN_PRISM_FISHEYE`).
- `images.bin / images.txt` — one entry per registered image: image id, quaternion + translation (world-to-camera, following OpenCV convention), camera id, name, 2D observations → 3D point ids.
- `points3D.bin / points3D.txt` — one entry per triangulated 3D point: xyz, rgb, error, visibility across images.

Every downstream tool (nerfstudio's `ns-process-data`, Instant-NGP's `colmap2nerf.py`, gsplat's data loader, Polycam exports) consumes these three files. Memorize the schema.

## Running COLMAP well — the operational checklist

A poorly run COLMAP produces drifted or partial reconstructions silently. Staff-level reflex: **check these before trusting the output**.

1. **Camera model match.** Use `SIMPLE_RADIAL` or `OPENCV` for a well-calibrated standard lens; `OPENCV_FISHEYE` for fisheye. Default `SIMPLE_PINHOLE` is only appropriate when you already have intrinsics and distortion is negligible.
2. **Shared vs per-image intrinsics.** For a single-camera capture, set `--ImageReader.single_camera 1`. For a rig with different cameras per image, leave it off.
3. **Image coverage.** How many images registered out of how many submitted? `colmap model_analyzer` on the output reports this. < 80% registered → the capture has gaps, re-shoot.
4. **Reprojection error.** Mean < 1 px after global BA is healthy; > 2 px indicates a camera-model mismatch, bad matches, or short-baseline degeneracy.
5. **Point count.** 10k–200k points is typical for a 100-image capture. < 5k points means the scene is textureless or the matcher is failing.
6. **Baseline / parallax.** The triangulation-angle histogram (output of `model_analyzer`) should be centered above ~3°; a mass below 1° means most 3D points are poorly triangulated.
7. **Multiple components.** `model_analyzer` reports the number of connected components. More than one → your capture has a gap and the reconstruction split into disconnected sub-maps. Either re-shoot the gap or merge via `model_merger`.
8. **Loop closures.** On a video capture, verify that end-of-capture frames are matched to beginning frames (`sequential_matching` with `--SequentialMatching.loop_detection 1`).

```bash
# Minimal canonical invocation (CLI). pycolmap mirrors this API.
colmap automatic_reconstructor \
    --workspace_path ./reconstruction \
    --image_path    ./images \
    --quality       high \
    --camera_model  OPENCV \
    --single_camera 1 \
    --dense 0        # skip PatchMatch MVS if you only want sparse SfM for NeRF / 3DGS

colmap model_analyzer --path ./reconstruction/sparse/0
```

## When COLMAP breaks

Classic failure modes a staff-level engineer learns to diagnose:

- **Textureless surfaces, specular objects, vegetation.** SIFT finds nothing or hallucinates matches. Fix: switch feature extractor to a learned descriptor (SuperPoint / DISK / ALIKED) via hloc.
- **Repetitive structure** (building façades, chessboard-textured floors, rows of identical seats). SIFT mismatches geometrically; RANSAC inlier count is high but the pose is wrong. Fix: tighten geometric verification (`--SiftMatching.cross_check 1` and increase `--SiftMatching.min_num_inliers`), or use geometric constraints from ArUco markers in the scene.
- **Rolling-shutter capture under ego-motion.** COLMAP's camera model does not account for rolling shutter; reconstructions drift. Fix: use a global-shutter sensor, slow the capture motion, or run [COLMAP-RS](https://github.com/bastianwandt/colmap-rs) / RS-aware SfM.
- **Symmetric scenes** (hotel-room-type interiors). The reconstruction finds an energy minimum that is a 180° mirror of the true scene. Fix: force a seed pair with known orientation.
- **Pure rotation or zero-baseline captures.** Pre-flagged in chapter 01; COLMAP aborts the triangulation. Fix: re-shoot with translation.
- **Global BA diverges on 10k+ images.** The Schur complement memory grows quadratically in the number of cameras. Fix: switch to the hierarchical / global SfM approach (GLOMAP, below) or bucket the capture.
- **Reconstruction captures a single dominant plane.** Planar scene degeneracy from chapter 01. Fix: move the camera; vary heights.

## The modern SfM stack — hloc, Pixel-Perfect SfM, GLOMAP

### hloc — learned features in the COLMAP pipeline

[**Hierarchical-Localization (hloc)** (Sarlin et al., CVPR 2019, arXiv:1812.03506)](https://arxiv.org/abs/1812.03506), [`cvg/Hierarchical-Localization`](https://github.com/cvg/Hierarchical-Localization) is the most important shipping-stack improvement to COLMAP in the last five years. It swaps SIFT + nearest-neighbour matching for:

- **Image retrieval** via NetVLAD / DINOv2 / SALAD global descriptors — choose which pairs to match without O(N²) brute force.
- **Local features** via SuperPoint ([DeTone et al., CVPRW 2018, arXiv:1712.07629](https://arxiv.org/abs/1712.07629)), DISK ([Tyszkiewicz et al., NeurIPS 2020, arXiv:2006.13566](https://arxiv.org/abs/2006.13566)), ALIKED ([Zhao et al., arXiv:2304.03608](https://arxiv.org/abs/2304.03608)), [XFeat (Potje et al., CVPR 2024)](https://arxiv.org/abs/2404.19174).
- **Matching** via SuperGlue ([Sarlin et al., CVPR 2020, arXiv:1911.11763](https://arxiv.org/abs/1911.11763)) or LightGlue ([Lindenberger et al., ICCV 2023, arXiv:2306.13643](https://arxiv.org/abs/2306.13643)).

Then feed the matches + database into COLMAP for triangulation + BA. The result is dramatically better on textureless / repetitive / low-light captures.

For a 2024+ production stack: **hloc + SuperPoint + LightGlue + COLMAP** is the shipping configuration. ALIKED replaces SuperPoint when running on scenes with many thin structures (power lines, fences).

### Pixel-Perfect SfM

[**Pixel-Perfect SfM** (Lindenberger et al., ICCV 2021, arXiv:2108.08291)](https://arxiv.org/abs/2108.08291) refines COLMAP features + geometry jointly with a direct photometric loss — effectively a differentiable BA over features. Improves camera pose RMSE by 2–10× on challenging captures; essential input for the highest-quality NeRF / 3DGS training.

### GLOMAP — global SfM at scale

[**GLOMAP: A General Global Structure-from-Motion Pipeline** (Pan et al., ECCV 2024, arXiv:2407.20219)](https://arxiv.org/abs/2407.20219), [`colmap/glomap`](https://github.com/colmap/glomap). Where COLMAP is **incremental**, GLOMAP is **global** — it rotation-averages + translation-averages + solves all points at once. ~10× faster than COLMAP on large collections (2000+ images) with comparable or better accuracy. Drop-in CLI; uses COLMAP's database format.

**Default to GLOMAP** when the capture has > ~500 images and the images are all already extracted and matched. Default to COLMAP for < 500 images or when the pipeline has specific per-image intrinsic calibration requirements.

### Deep SfM — DUSt3R / MASt3R-SfM

[**MASt3R-SfM** (Duisterhof et al., 2024, arXiv:2409.19152)](https://arxiv.org/abs/2409.19152), building on DUSt3R / MASt3R (chapter 04), skips feature extraction and matching entirely: a pointmap network outputs per-image pointmaps in a shared frame, from which cameras + 3D points are solved via lightweight optimization. 100 images → poses + sparse map in minutes, no SIFT.

For 2024: use MASt3R-SfM for **feasibility prototyping** on unfamiliar captures; use COLMAP / GLOMAP + hloc for the **shipping pipeline**. The two are complementary, not substitutes — yet.

## COLMAP output → downstream formats

Every neural reconstruction tool needs some transformation of the COLMAP output. The common targets:

- **nerfstudio.** `ns-process-data images --data <path>` runs COLMAP + exports to the nerfstudio "transforms.json" format. [docs](https://docs.nerf.studio/quickstart/custom_dataset.html).
- **Instant-NGP.** [`colmap2nerf.py`](https://github.com/NVlabs/instant-ngp/blob/master/scripts/colmap2nerf.py) packaged in NVLabs' repo. Writes a `transforms.json` with `camera_angle_x` (field of view), `aabb_scale`, and a list of per-image poses.
- **3D Gaussian Splatting.** The `gaussian-splatting` reference code reads COLMAP sparse output directly; no conversion needed. gsplat similarly.
- **nerfbaselines / OpenSplat.** Direct COLMAP consumption.

**Coordinate convention is the biggest footgun.** COLMAP uses OpenCV convention (`+z` forward). nerfstudio / Blender / OpenGL use `+z` back. Every converter applies a coordinate flip. If your NeRF renders upside-down or mirrored, it is a convention bug, not an algorithm bug.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Schönberger & Frahm — [COLMAP (CVPR 2016)](https://arxiv.org/abs/1604.04143) | The full incremental SfM pipeline; every design choice in modern SfM is from this paper | 90 min |
| Schönberger et al. — [COLMAP MVS (ECCV 2016)](https://arxiv.org/abs/1607.00949) | PatchMatch MVS; pixelwise view selection | 60 min |
| Sarlin et al. — [hloc (CVPR 2019)](https://arxiv.org/abs/1812.03506) | How to put learned features into COLMAP; the modern shipping configuration | 60 min |
| DeTone et al. — [SuperPoint (CVPRW 2018)](https://arxiv.org/abs/1712.07629) | The self-supervised keypoint + descriptor that replaces SIFT | 45 min |
| Sarlin et al. — [SuperGlue (CVPR 2020)](https://arxiv.org/abs/1911.11763) + Lindenberger et al. — [LightGlue (ICCV 2023)](https://arxiv.org/abs/2306.13643) | Learned matching — why SuperGlue / LightGlue beats nearest-neighbour + ratio | 60 min |
| Lindenberger et al. — [Pixel-Perfect SfM (ICCV 2021)](https://arxiv.org/abs/2108.08291) | Photometric BA; the highest-quality input for NeRF / 3DGS | 60 min |
| Pan et al. — [GLOMAP (ECCV 2024)](https://arxiv.org/abs/2407.20219) | Global SfM; 10× speedup for large collections | 45 min |
| Duisterhof et al. — [MASt3R-SfM (2024)](https://arxiv.org/abs/2409.19152) | Pose-free SfM; the 2024 prototyping option | 45 min |
| [COLMAP official docs](https://colmap.github.io/) | Every CLI flag, the database schema, the camera models | 2 h |

## Summary

- COLMAP is the reference open-source SfM pipeline; its binary + database format is the universal interchange format for 3D vision work.
- The shipping configuration in 2024 is **hloc (SuperPoint/ALIKED + LightGlue) + COLMAP** (or GLOMAP for large collections).
- Validate every reconstruction with `colmap model_analyzer`: fraction registered, reprojection error, triangulation angle, component count.
- Know the failure modes — textureless, repetitive, rolling-shutter, planar, symmetric — and the fixes (learned features, tighter verification, re-shoot, specific CLI flags).
- Downstream NeRF / 3DGS pipelines all consume COLMAP output; mind the coordinate-convention flip in every converter.
- MASt3R-SfM is the new prototyping option; COLMAP / GLOMAP remain the shipping baselines.
