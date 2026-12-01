# BEV, Occupancy, and 3D Detection / Tracking / Motion Forecasting

## Why this matters

Chapter 02 ended with "mid-fusion in a shared representation is where the industry has landed." That shared representation is almost always the **bird's-eye view (BEV)** — a 2D top-down grid in ego-vehicle coordinates, with one or more feature channels per cell. BEV is the lingua franca of production AV perception because it:

- Matches the planner's native coordinate system (the planner thinks in top-down roadspace, not image space).
- Composes multiple sensors cleanly — every sensor's features can be re-projected into the same BEV grid.
- Factors out the pinhole-projection curse — a small pedestrian 100 m away is a tiny image patch but a well-defined BEV cell.
- Makes **3D detection, tracking, occupancy, map inference, and motion forecasting** downstream tasks of the same underlying representation.

Over the past five years, BEV went from a research curiosity to the architectural default. This chapter is the working-depth tour: how BEV is constructed from cameras ([LSS](https://arxiv.org/abs/2008.05711) / [BEVFormer](https://arxiv.org/abs/2203.17270)), how camera + LiDAR fuse in BEV ([BEVFusion](https://arxiv.org/abs/2205.13542)), how 3D detection and tracking come out of a BEV decoder, how **occupancy prediction** ([Occ3D](https://arxiv.org/abs/2304.14365), [SurroundOcc](https://arxiv.org/abs/2303.09551)) handles the "something is there but I don't have a class for it" case that 3D-box output misses, and how **motion forecasting** sits on top as a dense prediction head.

## The BEV paradigm in one page

Three concrete design decisions define a BEV representation:

1. **Grid extent + resolution.** nuScenes BEV papers conventionally use `[-50, 50] m × [-50, 50] m` horizontal × 1-cell-deep vertical. Resolution typically `0.5 m` to `0.1 m` per cell. Higher resolution = more memory + compute + better small-object fidelity; lower resolution = cheaper + coarser.
2. **Height treatment.** Two choices: collapse height into one 2D plane (fastest, loses occlusion info), or keep a small vertical dimension (voxel-like, truer 3D at more cost). BEV-detection papers overwhelmingly collapse height into feature channels; occupancy papers (next section) keep a volumetric grid.
3. **Camera-to-BEV lifting.** How do you turn a 2D image feature into a BEV cell when depth is ambiguous? The two dominant answers:
   - **Depth-explicit lifting** — predict a depth distribution per pixel, splat features into BEV at the predicted depths. [LSS (Lift-Splat-Shoot)](https://arxiv.org/abs/2008.05711).
   - **Query-based lifting** — initialise a BEV-grid of learnable queries; let them attend into image features at the geometrically-plausible positions. [BEVFormer](https://arxiv.org/abs/2203.17270).

Both work. LSS is faster and depth-supervised when depth is available (LiDAR); BEVFormer is more flexible with temporal attention and multi-camera geometry.

### Lift-Splat-Shoot — depth-explicit lifting

[Philion & Fidler, "Lift, Splat, Shoot" (ECCV 2020, arXiv:2008.05711)](https://arxiv.org/abs/2008.05711) frames the camera-to-BEV lift as per-pixel depth distribution. The network produces, for each pixel, `(context_feature, depth_distribution)` where depth is binned over a frustum. Each image pixel contributes to the BEV grid cell at each depth bin weighted by its predicted probability. Multiple cameras splat into the same BEV grid; aggregation (sum or mean) across cameras + depths produces the BEV feature map.

This is still the architecture pattern used by [BEVDet](https://arxiv.org/abs/2112.11790), [BEVDepth](https://arxiv.org/abs/2206.10092) (adds explicit LiDAR-supervised depth), and [BEVStereo](https://arxiv.org/abs/2209.10248) (stereo-depth refinement).

Depth supervision matters. [BEVDepth (Li et al., AAAI 2023, arXiv:2206.10092)](https://arxiv.org/abs/2206.10092) showed that supervising the depth distribution with LiDAR projections (where available) dramatically improved camera-only BEV detection on nuScenes. The lesson: if you have LiDAR in training but need camera-only at inference, use the LiDAR to supervise depth; you get a much better camera-only BEV.

### BEVFormer — query-based lifting

[Li, Chen, Liang, Jiang, Zhou, Xie, Wei, Qiao, Sima — "BEVFormer" (ECCV 2022, arXiv:2203.17270)](https://arxiv.org/abs/2203.17270) initialises a 2D grid of learnable BEV queries. Each query, representing one BEV cell, attends into 2D image features through a **spatial cross-attention** that samples at the pixel locations where the BEV cell projects into each image. BEVFormer additionally maintains **temporal self-attention** across BEV grids from previous frames, which is how the architecture gets velocity + motion out "for free."

The architecture has two advantages worth noting:

- It is naturally multi-camera: the query attends into whichever cameras geometrically see this BEV cell.
- Temporal fusion falls out of a self-attention over past BEV grids, warped by ego motion — [BEVFormer v2](https://arxiv.org/abs/2211.10439), [StreamPETR](https://arxiv.org/abs/2303.11926), [SOLOFusion](https://arxiv.org/abs/2210.02443), and [HoP](https://arxiv.org/abs/2304.00967) all extend this idea.

BEVFormer became the reference backbone for the surround-camera-only nuScenes leaderboard for a period; the query-based paradigm persists.

## BEVFusion — camera + LiDAR in BEV

Two papers of the same name hit the problem concurrently:

- [Liu, Tang, Amini, Yang, Mao, Rus, Han — "BEVFusion" (ICRA 2023, arXiv:2205.13542)](https://arxiv.org/abs/2205.13542). MIT HAN lab.
- [Liang, Chen, Han, Jiang, Zhu, Li, Han, Wang, Yan — "BEVFusion" (NeurIPS 2022, arXiv:2205.13790)](https://arxiv.org/abs/2205.13790). PKU + A*STAR.

Both lift camera features into BEV (LSS-style), rasterise LiDAR into the same BEV grid (voxelise + pillar-encode or similar), and concatenate / fuse the two BEV feature maps. A joint BEV encoder then processes the fused representation; a detection head reads out 3D boxes.

What BEVFusion got right:

- **One shared decoder for both modalities.** The detector doesn't care which modality supplied which cell; it reads a unified BEV feature map.
- **Easy graceful degradation.** If LiDAR is absent, the LiDAR branch zeroes out; the camera branch still provides a BEV. Likewise for camera degradation.
- **Clean separation of concerns.** Each modality's encoder is independently debuggable; bugs at the fusion stage are localisable.

Follow-up architectures of note:

- [UniAD (Hu et al., CVPR 2023 Best Paper, arXiv:2212.10156)](https://arxiv.org/abs/2212.10156) — unified AV stack that puts BEV detection, tracking, mapping, occupancy, and motion planning in a single end-to-end network. Read for the integration framing, not as a shipping baseline.
- [PETR / PETRv2 (Liu et al., ECCV 2022 / ICCV 2023, arXiv:2203.05625 / 2206.01256)](https://arxiv.org/abs/2203.05625) — 3D position-embedded transformer for camera-only.
- [StreamPETR (Wang et al., ICCV 2023, arXiv:2303.11926)](https://arxiv.org/abs/2303.11926) — temporal PETR with streaming query propagation.
- [FUTR3D (Chen et al., CVPR 2023, arXiv:2203.10642)](https://arxiv.org/abs/2203.10642) — modality-agnostic 3D detection transformer.
- [CMT (Yan et al., ICCV 2023, arXiv:2301.01283)](https://arxiv.org/abs/2301.01283) — cross-modal transformer for camera + LiDAR.

## 3D detection — what the BEV decoder emits

A BEV-based 3D detection head emits, per object:

- `center: (x, y, z)` in ego coordinates.
- `size: (length, width, height)`.
- `rotation: yaw` (usually; pitch / roll held near zero for ground-plane objects).
- `velocity: (vx, vy)` — critical for AV; comes from temporal BEV or explicit velocity head.
- `class: one-of-K` + `confidence`.
- Optional: `attribute` (e.g., pedestrian-standing-vs-walking, vehicle-stopped-vs-moving-vs-parked).

### Anchor-based vs query-based heads

- **Anchor-based + CenterPoint.** [CenterPoint (Yin et al., CVPR 2021, arXiv:2006.11275)](https://arxiv.org/abs/2006.11275) is the classical BEV detection head — regress a centre heatmap over the BEV grid; local offset and size regressions decode into 3D boxes. Still a strong baseline.
- **Query-based (DETR3D, Deformable DETR3D).** [DETR3D (Wang et al., CoRL 2021, arXiv:2110.06922)](https://arxiv.org/abs/2110.06922) uses object queries that sample into multi-camera features via 3D-to-2D projection. [BEVFormer](https://arxiv.org/abs/2203.17270), [PETR](https://arxiv.org/abs/2203.05625), and follow-ons use this pattern.

Head choice is secondary to the representation choice; both work in BEV.

### Metrics — nuScenes NDS, Waymo mAPH

- **nuScenes [Detection Score (NDS)](https://www.nuscenes.org/object-detection?externalData=all&mapData=all&modalities=Any)** = weighted sum of (mAP across IoU-like centre-distance thresholds) + (five True Positive error metrics: translation, scale, orientation, velocity, attribute). More informative than mAP alone because it penalises velocity error and attribute error directly.
- **Waymo [mAPH](https://waymo.com/open/challenges/)** = mean Average Precision weighted by heading accuracy. Bakes in the heading-is-important invariant.
- **KITTI 3D AP** at IoU thresholds 0.7 (vehicles) / 0.5 (pedestrians, cyclists), computed per-difficulty-tier (easy / moderate / hard).
- **Argoverse 2 CDS (Composite Detection Score)** — similar weighted-metric composition to NDS.

Report the dataset-native metric alongside standard IoU-mAP; a paper that reports only mAP on nuScenes is skipping the velocity / attribute story.

## Multi-object tracking in BEV

Tracking lifts single-frame detections into persistent object identities that the planner can reason about. [Mod-103](../mod-103-detection-segmentation-tracking-production/) covered 2D MOT (SORT / DeepSORT / ByteTrack / OC-SORT). 3D BEV tracking shares the frame:

- **[AB3DMOT (Weng et al., IROS 2020, arXiv:2008.08063)](https://arxiv.org/abs/2008.08063)** — a Kalman-filter + Hungarian-association baseline on 3D detections. "The SORT of 3D."
- **[CenterPoint tracking (built-in)](https://arxiv.org/abs/2006.11275)** — velocity-regressed boxes predict future positions one frame ahead, matched by greedy distance. Simple and strong; shipped as the paper's default.
- **[SimpleTrack (Pang et al., ECCV 2022, arXiv:2111.09621)](https://arxiv.org/abs/2111.09621)** — dissection of what matters in 3D MOT; a strong tracking-pipeline baseline.
- **Query-based tracking (MOTR / MUTR3D / PF-Track).** [MOTR (Zeng et al., ECCV 2022, arXiv:2105.03247)](https://arxiv.org/abs/2105.03247) in 2D; [MUTR3D (Zhang et al., CVPRW 2022, arXiv:2205.00613)](https://arxiv.org/abs/2205.00613) extends it to 3D. The query-based detectors can carry identity across frames by propagating queries — tracking is the forward pass.
- **Metric: [HOTA (Luiten et al., IJCV 2021, arXiv:2009.07736)](https://arxiv.org/abs/2009.07736)** for a balanced detection + association view; **MOTA / IDF1** also still reported.

A production AV tracker typically combines a learned 3D detection stage with a classical Kalman + Hungarian association stage for interpretability and safe fallback — chapter 07's perception contract carries the track lifecycle (new / tentative / confirmed / lost) so the planner can reason about freshness.

## Occupancy prediction — the "not everything has a class" output

3D detection emits bounding boxes for a fixed class set. Everything the detector does not know about ("small debris ahead", "construction cones in a shape the ontology doesn't cover", "a tipped-over trash can") is invisible to a box-only output. This is the AV industry's classic long-tail failure mode: the planner does not steer around what the perception does not report.

**Occupancy prediction** addresses this: the output is a dense 3D voxel grid where each voxel is "occupied" (something is there) / "free" (nothing is there), optionally with a semantic label. The planner can then plan around "occupied, unknown-class" voxels even when they are out-of-distribution for the detector.

### Reference work

- **[Occ3D (Tian, Jiang, Yuan et al., NeurIPS 2023, arXiv:2304.14365)](https://arxiv.org/abs/2304.14365)** — large-scale 3D-occupancy benchmark on top of nuScenes and Waymo, defining a voxelised ground truth derived from LiDAR accumulation.
- **[SurroundOcc (Wei et al., ICCV 2023, arXiv:2303.09551)](https://arxiv.org/abs/2303.09551)** — surround-camera 3D occupancy from multi-camera input only.
- **[OpenOccupancy (Wang et al., ICCV 2023, arXiv:2303.03991)](https://arxiv.org/abs/2303.03991)** — surround occupancy benchmark + baselines.
- **[TPVFormer (Huang et al., CVPR 2023, arXiv:2302.07817)](https://arxiv.org/abs/2302.07817)** — tri-perspective-view representation for efficient 3D occupancy.
- **[OccFormer (Zhang et al., ICCV 2023, arXiv:2304.05316)](https://arxiv.org/abs/2304.05316)** — transformer-based semantic scene completion.
- **[CVPR 2023 / 2024 Autonomous Driving Challenge — Occupancy Prediction track](https://opendrivelab.com/challenge2023/)** — curated the benchmark cycle.

### How occupancy complements detection

| Capability | Detection (boxes) | Occupancy (voxels) |
|---|---|---|
| Known-class objects | ✅ (box + class + velocity) | ⚠️ (voxel + semantic, no identity) |
| Unknown-class obstacles | ❌ | ✅ |
| Shape of the obstacle | ❌ (axis-aligned box) | ✅ (voxel mask) |
| Object identity / tracking | ✅ | ❌ (no instance) |
| Memory / latency | low | high (dense 3D grid) |

The staff-altitude practice ships both: detection + tracking for the known-class, tracked, planned-against targets; occupancy for the dense "where is the drivable surface and where is non-drivable stuff" prior that the planner uses as a general-purpose obstacle field.

### Occupancy flow

[Waymo Open Dataset's Occupancy Flow Fields challenge](https://waymo.com/open/challenges/2022/occupancy-flow-prediction-challenge/) adds **flow** to occupancy — a predicted motion vector field over the occupancy grid. [Mahjourian et al. (CVPR 2022, arXiv:2203.03875)](https://arxiv.org/abs/2203.03875) is the reference. This closes the loop from "there's something there" to "there's something there, moving this way" without requiring a discrete object identity.

## Motion forecasting — cite-and-adopt at working depth

Motion forecasting ("given the current scene and the last few seconds, where will each agent be in the next 3-8 seconds?") is often operated as a separate stage downstream of tracking, with its own peer team (prediction / behaviour) in many AV orgs. The CV engineer at working depth should know:

- **The benchmarks**: [Argoverse 2 Motion Forecasting](https://www.argoverse.org/av2.html#forecasting-link), [Waymo Motion Prediction](https://waymo.com/open/challenges/motion-prediction/), [nuScenes Prediction Challenge](https://www.nuscenes.org/prediction).
- **The metrics**: minADE (minimum Average Displacement Error over K predictions), minFDE (Final Displacement Error), MR (Miss Rate). "K=6 trajectories" is the common multi-modal setting.
- **The reference architectures**:
  - **[Scene Transformer (Ngiam et al., ICLR 2022, arXiv:2106.08417)](https://arxiv.org/abs/2106.08417)** — attention over agent + map tokens.
  - **[MultiPath++ (Varadarajan et al., ICRA 2022, arXiv:2111.14973)](https://arxiv.org/abs/2111.14973)** — anchor-free trajectory prediction.
  - **[Wayformer (Nayakanti et al., ICRA 2023, arXiv:2207.05844)](https://arxiv.org/abs/2207.05844)** — transformer-based with learned early fusion.
  - **[MTR (Shi et al., NeurIPS 2022, arXiv:2209.13508)](https://arxiv.org/abs/2209.13508)** — Motion Transformer, Waymo Motion Prediction Challenge winner at release.
  - **[QCNet (Zhou et al., CVPR 2023, arXiv:2306.10508)](https://arxiv.org/abs/2306.10508)** — query-centric motion prediction.
- **The end-to-end story**: [UniAD](https://arxiv.org/abs/2212.10156) puts prediction + planning + detection into one model. Elegant; not necessarily what a safety-cased L4 stack ships; useful mental model.

Where the CV engineer draws the line: if the forecasting team is its own group, the CV engineer publishes tracks (with velocity + history + per-track uncertainty) and lets them own the forecast. If the forecasting is part of the perception pipeline (smaller org, embedded roboticist), the CV engineer adopts one of the above as a shipping architecture rather than inventing. Chapter 07 covers the contract either way.

## Ego-motion, HD maps, and the perception priors

Two priors that make BEV perception dramatically easier:

### Ego-motion from VIO / wheel-odometry / IMU

Chapter 02's calibration + sync section already assumed you have an ego-motion trajectory. Where does it come from? In order of decreasing accuracy at 10-second scale:

- **Visual-inertial odometry (VIO)** — [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), [OpenVINS](https://github.com/rpng/open_vins), or production equivalents. Fuses IMU + camera features. Covered in [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/).
- **LiDAR odometry + GNSS/IMU** — production AV stack; FAST-LIO, LOAM-family.
- **Wheel odometry + IMU** — cheapest; drifts; OK for short time horizons.

### HD maps as perception prior

An HD map provides lane geometry, stop lines, crosswalks, speed limits, traffic-signal positions, etc. [Argoverse 2](https://www.argoverse.org/av2.html) and nuScenes include detailed HD maps; production AV fleets maintain their own.

Two architectural choices:

- **Map-prior fusion**: feed the HD-map rasterised into the BEV grid as additional input channels. [VectorNet (Gao et al., CVPR 2020, arXiv:2005.04259)](https://arxiv.org/abs/2005.04259) started the vector-map encoder tradition; [MapTR (Liao et al., ICLR 2023, arXiv:2208.14437)](https://arxiv.org/abs/2208.14437) is the current reference for online map inference.
- **Online map inference ("mapless")**: predict the map from current perception, no HD-map prior. [MapTR](https://arxiv.org/abs/2208.14437), [VectorMapNet (Liu et al., ICML 2023, arXiv:2206.08920)](https://arxiv.org/abs/2206.08920), [MapNeXt](https://arxiv.org/abs/2401.07323). This is where the industry is moving because HD-map maintenance at fleet scale is expensive.

Both are valid; the staff-altitude call is a build-vs-adopt decision about the HD-map pipeline (your org or not, your freshness SLA or not).

## The BEV + occupancy + tracking + forecasting stack — reference flow

A plausible shipping flow for an L3 / L4 AV stack:

```
        ┌────────────┐     ┌──────────┐     ┌────────┐
cameras │camera BEV  │     │          │     │        │
───────▶│encoder (LSS├────▶│          │     │        │
        │  / BEVForm)│     │          │     │        │
        └────────────┘     │          │     │        │
                           │ BEV      │     │ 3D det │     ┌────────┐
        ┌────────────┐     │ fusion   ├────▶│ head   ├────▶│tracker │
LiDAR   │LiDAR BEV   │     │ encoder  │     │        │     │(Kalman │     ┌───────┐
───────▶│pillars/vxls├────▶│          │     └────────┘     │ + Hung │────▶│output │
        │(Pillarsenc)│     │          │     ┌────────┐     │ assoc) │     │contract│
        └────────────┘     │          ├────▶│occ head├─────┼────────┼────▶│       │
                           │          │     │        │     └────────┘     └───────┘
        ┌────────────┐     │          │     └────────┘           ▲
radar   │radar BEV   │     │          │                          │
───────▶│tracklets   ├────▶│          │     ┌──────────────┐     │
        │(Doppler)   │     │          │────▶│ ego-motion + │     │
        └────────────┘     └──────────┘     │ HD map prior │─────┘
                                            └──────────────┘
```

The three heads (detection, occupancy, optional forecasting) read from the same BEV. The tracker consumes detection + velocity + ego motion; the output contract composes detection tracks + occupancy + per-sensor status into the message the planner reads.

## The eval harness that goes with this chapter

Reporting a 3D-detection number on nuScenes without:

- Bootstrap 95% CIs on NDS + mAP ([mod-108 chapter 04](../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md)),
- Per-class breakdown (car vs bicycle vs pedestrian),
- Per-distance slice (close / mid / far),
- Per-weather slice (clear / rain / night),
- Per-modality-availability slice (camera-only / LiDAR-only / fused),

is not a launch-grade report. The BEV decoder's accuracy drops dramatically on far pedestrians and in rain; an aggregate NDS hides it. [mod-108 chapter 05](../mod-108-cv-evaluation-robustness-and-safety/05-corruption-robustness-and-distribution-shift.md) is where the corruption / shift discipline lives — inherit it.

## Reference implementations worth reading

- **[`mmdetection3d`](https://github.com/open-mmlab/mmdetection3d)** — OpenMMLab's reference 3D-detection framework. Ships CenterPoint, PointPillars, BEVFusion, BEVDet, BEVFormer, FCOS3D, PETR, StreamPETR and others.
- **[`OpenPCDet`](https://github.com/open-mmlab/OpenPCDet)** — OpenMMLab's point-cloud-focused detection framework.
- **[`CVPR Autonomous Driving Challenge` references](https://opendrivelab.com/)** — curated open-source baselines for BEV detection, occupancy, end-to-end driving.
- **[UniAD reference implementation](https://github.com/OpenDriveLab/UniAD)** — the end-to-end stack.

## Summary

- **BEV** is the shared representation. Camera-to-BEV happens via **LSS-style depth-explicit lifting** (BEVDet / BEVDepth) or **BEVFormer-style query-based attention**; both work. BEV grid extent + resolution + height treatment are the hyperparameters.
- **BEVFusion** is the reference camera + LiDAR fusion — one BEV grid, both modalities splat in, one shared decoder.
- **3D detection heads** are either **CenterPoint-style** heatmap regressors or **DETR3D-style** query-based transformers. nuScenes **NDS**, Waymo **mAPH**, Argoverse 2 **CDS** are the dataset-native metrics.
- **MOT in BEV** inherits SORT / Kalman-style association plus 3D refinements (AB3DMOT, SimpleTrack) or query-propagation (MUTR3D). **HOTA** is the balanced metric.
- **Occupancy prediction** (Occ3D, SurroundOcc, OpenOccupancy) covers what boxes miss — dense 3D obstacle field, including unknown-class obstacles. Production stacks ship **detection + tracking + occupancy** together.
- **Motion forecasting** sits downstream of tracking. Working-depth references: Scene Transformer, MultiPath++, Wayformer, MTR, QCNet. The CV engineer publishes tracks; the forecasting team often owns the forecast.
- **HD map + ego motion** are first-class perception priors; fuse them into the BEV grid or predict them online ([MapTR](https://arxiv.org/abs/2208.14437)).
- **Launch-grade reporting** requires per-class, per-distance, per-weather, per-modality-availability slices with bootstrap CIs — inherit from [mod-108](../mod-108-cv-evaluation-robustness-and-safety/).
- Next chapter: robotics perception in simulation — Isaac Sim / Isaac Lab for manipulation, Habitat for embodied nav, CARLA for driving — and the sim-to-real recipe from [mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md).
