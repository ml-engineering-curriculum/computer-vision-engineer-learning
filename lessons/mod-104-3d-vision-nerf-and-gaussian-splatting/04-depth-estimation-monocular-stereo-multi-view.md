# Depth Estimation — Monocular, Stereo, Multi-View at Production Quality

## Why this matters

Depth is the plumbing layer every downstream 3D product consumes — AR anchors, robot manipulation, free-viewpoint video, scene reconstruction, NeRF / 3DGS initialization, SLAM relocation. "Just use a RealSense" is not a staff-level answer: the sensor, the baseline, the lighting, the ego-motion, and the latency budget determine which of three qualitatively different depth stacks you ship.

This chapter pins the three stacks — **monocular, stereo, multi-view** — names the current best-in-class model in each, and makes the staff-level choice between them defensible per deployment surface. Chapter 05 (COLMAP SfM) is the offline-reconstruction extreme of the multi-view axis; chapter 06 (ORB-SLAM3) is the online extreme; this chapter is the per-frame-depth layer.

## The task, three regimes

Depth estimation predicts, per pixel, the distance to the scene surface along the camera's optical ray. The three regimes differ in **what information is available at inference time**:

| Regime | Input at inference | What the network has to infer |
|---|---|---|
| Monocular | A single RGB image | Depth up to an unknown scale (absolute depth needs priors) |
| Stereo | A rectified pair (left + right) with known baseline | Disparity → absolute depth via triangulation |
| Multi-view | ≥ 2 posed views (poses known from SfM / SLAM / IMU) | Per-view depth or a joint TSDF / occupancy field |

Known camera intrinsics + pose remove one or both axes of ambiguity. The "which depth stack" question becomes "how many views can I assume at inference, and do I know their poses?".

### Metrics the field reports

- **AbsRel** — mean absolute relative error: `mean(|d - d*| / d*)`. Monocular benchmarks headline this.
- **δ < 1.25^k** — fraction of pixels where `max(d/d*, d*/d) < 1.25^k`. The classic NYUv2 / KITTI depth metric.
- **Disparity end-point error** — for stereo, in pixels of disparity.
- **D1-all (KITTI)** — percentage of pixels with disparity error > 3 px or > 5%.
- **Chamfer distance / completeness / accuracy** — for reconstructed point clouds / meshes.

Canonical benchmarks: [NYUv2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html), [KITTI stereo + depth](https://www.cvlibs.net/datasets/kitti/eval_depth.php), [Middlebury Stereo v3](https://vision.middlebury.edu/stereo/), [ETH3D](https://www.eth3d.net/), [Sintel depth](http://sintel.is.tue.mpg.de/depth), [DTU](https://roboimagedata.compute.dtu.dk/), [ScanNet](https://www.scan-net.org/).

## Monocular depth — the "scale ambiguity" regime

A single image has a scale ambiguity: a toy car 10 cm away and a real car 10 m away project to the same pixel. Monocular depth networks learn two different things:

- **Relative depth** (ordinal, up to scale and shift). Headline model: [**Depth Anything v2** (Yang et al., 2024, [arXiv:2406.09414](https://arxiv.org/abs/2406.09414))](https://arxiv.org/abs/2406.09414), building on [MiDaS v3.1](https://github.com/isl-org/MiDaS) and [ZoeDepth](https://arxiv.org/abs/2302.12288).
- **Metric depth** (absolute, in metres). [**Metric3D** (Yin et al., ICCV 2023, [arXiv:2307.10984](https://arxiv.org/abs/2307.10984))](https://arxiv.org/abs/2307.10984), [**ZoeDepth**](https://arxiv.org/abs/2302.12288), [**UniDepth** (Piccinelli et al., CVPR 2024, [arXiv:2403.18913](https://arxiv.org/abs/2403.18913))](https://arxiv.org/abs/2403.18913).

### The current best-in-class — Depth Anything v2 + fine-tuned metric head

[**Depth Anything v2**](https://depth-anything-v2.github.io/) trains a ViT backbone on 62M+ pseudo-labelled images — the "scale-data, data-centric" recipe, [SA-1B](https://arxiv.org/abs/2304.02643) for depth. Variants:

- **Relative** — zero-shot across any domain; this is what you ship unless you need metres.
- **Metric fine-tunes** — outdoor-metric (KITTI) and indoor-metric (NYUv2) heads for metre-accurate depth in those regimes.

For a production monocular stack in 2024+:

- Default to Depth Anything v2 (small / base / large / giant — pick on your latency budget).
- If you need metric depth, fine-tune a metric head on your domain's calibrated pairs, or run a scale-alignment step from a known-size object / sparse IMU-triangulated anchors.
- Cross-check against UniDepth when you need zero-shot metric depth without any domain data.

### Diffusion-based monocular depth

[**Marigold** (Ke et al., CVPR 2024 best student paper, [arXiv:2312.02145](https://arxiv.org/abs/2312.02145))](https://arxiv.org/abs/2312.02145) repurposes Stable Diffusion as a depth generator. Typically **best boundaries**, **best thin-structure handling**, but 10–50× slower than Depth Anything v2 and probabilistic (needs ensembling for sharp output). Ship when boundary quality is contractual and latency is not.

### Monocular self-supervision — when labels do not exist

[**Monodepth2** (Godard et al., ICCV 2019, [arXiv:1806.01260](https://arxiv.org/abs/1806.01260))](https://arxiv.org/abs/1806.01260) and descendants train a depth + ego-motion network with a photometric reprojection loss on monocular video — no labels. This is the production path for **domain-specific monocular depth** where you have unlabelled camera video but no LiDAR. The modern descendant is [**ManyDepth**](https://arxiv.org/abs/2104.14540) + [**HR-Depth**](https://arxiv.org/abs/2012.07356); for driving, [**SurroundDepth**](https://arxiv.org/abs/2204.03636).

### Where monocular depth breaks

- **Reflective surfaces, transparent objects, specular highlights** — brightness-constancy / texture priors fail.
- **Mirror, glass, screens** — the network returns depth of the *reflected / refracted* scene, which is often worse than returning nothing. SAM / segmentation masking of these regions is the practical fix.
- **Distant objects** — monocular depth saturates past ~50 m without strong priors (focal length / horizon cues).
- **Scale drift over a video** — single-frame monocular has no temporal anchor; sparse SLAM (chapter 06) is the fix.

## Stereo depth — the "triangulate across a known baseline" regime

A rectified stereo pair reduces depth to one-dimensional disparity search. Given baseline `B` and focal length `f`:

```
Z  =  f · B / d_disparity
```

Stereo is the oldest and still the most-shipped production depth technology — because it is cheap, calibrated, and physically grounded.

### Classical stereo — SGM and the OpenCV reference

[**Semi-Global Matching (SGM)** (Hirschmüller, PAMI 2008, [IEEE DOI](https://doi.org/10.1109/TPAMI.2007.1166))](https://elib.dlr.de/51946/1/180Hirschmueller.pdf) is still the baseline and the default in every serious stereo product:

- Dense disparity via mutual-information or census cost + semi-global aggregation along 8 or 16 paths.
- Classical, O(W·H·D_max); real-time on CPU for 480p, fast on GPU/FPGA for 1080p.
- Ships as `cv2.StereoSGBM` in OpenCV; variants on NVIDIA VPI, Intel RealSense firmware, and every automotive-grade stereo camera.
- Still competitive on KITTI D1-all when tuned.

When to ship SGM in 2024: **constrained compute**, **no PyTorch runtime available**, or **as a sanity-check / fallback** on top of a deep stereo net.

### Deep stereo — the RAFT-Stereo family

[**RAFT-Stereo** (Lipson et al., 3DV 2021, [arXiv:2109.07547](https://arxiv.org/abs/2109.07547))](https://arxiv.org/abs/2109.07547) adapts RAFT (chapter 03) to stereo by replacing the 4D correlation volume with a 1D disparity cost volume (same image rows). The **production default for deep stereo in 2024** is a descendant:

- [**IGEV-Stereo / Selective-IGEV** (Xu et al., CVPR 2023 / 2024, [arXiv:2303.06615](https://arxiv.org/abs/2303.06615))](https://arxiv.org/abs/2303.06615) — iterative geometry encoding; current frontier on KITTI / Middlebury / ETH3D.
- [**FoundationStereo** (Wen et al., CVPR 2025, [arXiv:2501.09898](https://arxiv.org/abs/2501.09898))](https://arxiv.org/abs/2501.09898) — zero-shot generalization across stereo domains; the "Depth Anything of stereo."
- [**CroCo-Stereo** (Weinzaepfel et al., ICCV 2023, [arXiv:2211.10408](https://arxiv.org/abs/2211.10408))](https://arxiv.org/abs/2211.10408) — cross-view completion pretraining; very strong zero-shot.
- [**NMRF-Stereo**](https://arxiv.org/abs/2403.11193), [**Mocha-Stereo**](https://arxiv.org/abs/2404.06842) — CVPR 2024 frontier.

### The stereo decision matrix

| Scenario | Default | Why |
|---|---|---|
| Automotive ADAS, hard-real-time | SGM on FPGA / tuned deep stereo on orin | Latency floor; SGM is auditable |
| Indoor robot (RealSense / ZED) | Vendor firmware (SGM + variants) + Selective-IGEV refinement | Vendor firmware is the floor; deep stereo is the ceiling |
| Cloud batch stereo | FoundationStereo / Selective-IGEV | Best quality |
| Zero-shot new sensor | FoundationStereo / CroCo-Stereo | Domain transfer without labels |
| Edge AR headset | Specialized compact stereo net (MobileStereoNet / anchor-free variants) | Memory + latency + power triple-constraint |

Operational facts:
- Rectification is not optional. An un-rectified pair ruins every stereo matcher. `cv2.stereoRectify` is the function; chapter 02 covered calibration.
- Occluded regions (visible in one view only) are structurally undetermined. Every stereo net returns **something** there — it is the network's fill prior, not a measurement. Mask occlusions with left-right consistency check: `|d_LR + d_RL| < threshold` is the production heuristic.
- Specular surfaces, textureless walls, fog / rain → all drop stereo quality. These are the places you reach for monocular depth as a fallback (or active sensing — projected IR pattern, time-of-flight).

## Multi-view depth and MVS — the "I have many posed images" regime

Multi-view stereo (MVS) uses `N ≥ 3` posed images to reconstruct a single consistent depth / point cloud / mesh. This is the offline-reconstruction regime: SfM (chapter 05) provides poses → MVS densifies.

### The classical reference — PatchMatch MVS and COLMAP MVS

[**COLMAP's PatchMatch MVS** (Schönberger et al., ECCV 2016, [arXiv:1607.00949](https://arxiv.org/abs/1607.00949))](https://arxiv.org/abs/1607.00949) is the baseline ships. Given SfM output: per-view depth from photo-consistency over neighbor views, geometric consistency filter, fuse to point cloud. The default MVS pipeline every team starts with.

Other classical references:
- [**OpenMVS**](https://github.com/cdcseacave/openMVS) — dense reconstruction + meshing + texturing.
- [**MVE** (Multi-View Environment)](https://github.com/simonfuhrmann/mve) — academic reference.

### Deep MVS — the learned frontier

- [**MVSNet** (Yao et al., ECCV 2018, [arXiv:1804.02505](https://arxiv.org/abs/1804.02505))](https://arxiv.org/abs/1804.02505) — the template every deep MVS follows.
- [**CasMVSNet** (Gu et al., CVPR 2020, [arXiv:1912.06378](https://arxiv.org/abs/1912.06378))](https://arxiv.org/abs/1912.06378) — cascaded cost volumes; one of the first production-friendly deep MVS.
- [**MVSFormer**](https://arxiv.org/abs/2208.02541) and variants — transformer MVS; current frontier on DTU / Tanks and Temples.

### The 2024 pose-free primitive — DUSt3R / MASt3R

[**DUSt3R** (Wang et al., CVPR 2024, [arXiv:2312.14132](https://arxiv.org/abs/2312.14132))](https://arxiv.org/abs/2312.14132) and its successor [**MASt3R** (Leroy et al., ECCV 2024, [arXiv:2406.09756](https://arxiv.org/abs/2406.09756))](https://arxiv.org/abs/2406.09756) take **two or more uncalibrated, unposed images** and output pointmaps in a shared coordinate frame — effectively solving depth + relative pose + correspondence jointly, without SfM. This is the biggest practical shift in multi-view depth in a decade:

- No calibration needed (though it helps).
- No SfM needed.
- Works on 2–100 images; longer sequences via [MASt3R-SfM](https://arxiv.org/abs/2409.19152).
- Reference: [`naver/dust3r`](https://github.com/naver/dust3r), [`naver/mast3r`](https://github.com/naver/mast3r).

For a **feasibility prototype**, DUSt3R / MASt3R will give you dense depth + pose + correspondence from a handful of phone photos in minutes. For a **production pipeline** on thousands of images, COLMAP + deep MVS (or MASt3R-SfM) is still the shipping path because it scales linearly and is auditable.

## The staff-level decision — which depth stack, when

| Deployment surface | Primary depth | Reason |
|---|---|---|
| Mobile AR, single camera | Monocular (Depth Anything v2 metric fine-tune) + IMU for scale | One sensor; scale from IMU |
| Robot with stereo + IMU | Stereo (SGM floor, deep stereo refine) + monocular fallback | Baseline → metric; deep for textureless |
| Automotive ADAS | Stereo (hard-real-time SGM / FPGA) + monocular secondary | Safety-case tolerance for stereo; mono cross-check |
| Drone inspection / mapping | Multi-view MVS offline + stereo rig online | Batch MVS for the map; stereo for live |
| Content capture (phone → asset) | DUSt3R / MASt3R → MVS → NeRF / 3DGS | Zero calibration overhead; capture-to-asset |
| Industrial metrology | Active stereo (projected IR) + calibrated stereo | Sub-mm; passive stereo saturates on smooth parts |
| Novel-view synthesis (NeRF / 3DGS) training | Multi-view poses from COLMAP + optional monocular prior | Chapter 08 depends on calibrated poses |

Three cross-cutting defaults:
- **Default to stereo** when the hardware allows. It is metric, auditable, and has a sensor-physics floor on failure modes.
- **Add monocular as a secondary** for stereo's failure cases (textureless, far field).
- **Add multi-view** for the 3D asset / map layer, not the per-frame task.

## Shipping notes — things that bite in production

- **Depth unit convention.** Metres across the whole stack. Store as float32. Do not ship uint16 mm without stamping the scale factor.
- **Invalid pixels.** Every depth map has them. Pick a sentinel (NaN or 0) and enforce it across the pipeline. Do not let the sentinel be a legal "0 metres" depth.
- **Confidence.** Every deep depth net can expose a confidence or uncertainty head (Monodepth2's reconstruction error, Marigold's ensemble std, SEA-RAFT's Laplace head). Downstream consumers almost always want this. Expose it from day one.
- **Scale alignment across sources.** If your pipeline mixes monocular relative + stereo absolute + MVS, you need an alignment step (sim(3) at a minimum). Do not blend without explicit alignment.
- **Rolling shutter.** Monocular / stereo on a rolling-shutter sensor with ego-motion gets a slanted "pseudo-disparity" artefact. Correct at the sensor level or downstream with ego-motion.
- **Temperature drift.** Stereo baselines expand ~10 ppm / °C. A 20 cm rig varies by ~2 mm across 10 °C — enough to matter at 20 m range. Monitor the rectification residual (chapter 02).

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Yang et al. — [Depth Anything v2 (2024)](https://arxiv.org/abs/2406.09414) | The current monocular-depth default and the data-scaling recipe | 60 min |
| Piccinelli et al. — [UniDepth (CVPR 2024)](https://arxiv.org/abs/2403.18913) | Zero-shot metric monocular | 45 min |
| Ke et al. — [Marigold (CVPR 2024)](https://arxiv.org/abs/2312.02145) | Diffusion-based monocular depth; boundary quality | 45 min |
| Hirschmüller — [SGM (PAMI 2008)](https://elib.dlr.de/51946/1/180Hirschmueller.pdf) | The classical stereo floor; still shipping | 60 min |
| Lipson et al. — [RAFT-Stereo (3DV 2021)](https://arxiv.org/abs/2109.07547) | The template of modern deep stereo | 60 min |
| Xu et al. — [Selective-IGEV (CVPR 2024)](https://arxiv.org/abs/2303.06615) | Current best-in-class deep stereo on multiple benchmarks | 45 min |
| Yao et al. — [MVSNet (ECCV 2018)](https://arxiv.org/abs/1804.02505) | The template of deep MVS | 60 min |
| Schönberger et al. — [COLMAP MVS (ECCV 2016)](https://arxiv.org/abs/1607.00949) | The classical MVS pipeline every team starts with | 60 min |
| Wang et al. — [DUSt3R (CVPR 2024)](https://arxiv.org/abs/2312.14132) + [MASt3R (ECCV 2024)](https://arxiv.org/abs/2406.09756) | The 2024 pose-free pointmap primitive | 90 min |
| Godard et al. — [Monodepth2 (ICCV 2019)](https://arxiv.org/abs/1806.01260) | Self-supervised monocular when you have video but no labels | 60 min |

## Summary

- Three depth regimes — monocular, stereo, multi-view — mapped by what information is available at inference.
- Monocular default: Depth Anything v2 (relative) or a metric fine-tune (metric). Marigold for boundary-critical use. Monodepth2-style self-supervision when labels are scarce.
- Stereo default: SGM floor + Selective-IGEV / FoundationStereo refinement. Mask occluded pixels with LR check.
- Multi-view default: COLMAP + deep MVS for scalable batch reconstruction; DUSt3R / MASt3R for pose-free prototyping.
- The staff-level call is per surface and per failure-mode tolerance. Ship stereo when hardware allows; mono as secondary; MVS for the map layer.
