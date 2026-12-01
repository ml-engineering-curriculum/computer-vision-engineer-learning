# AV Sensor Fusion — Datasets, Calibration, Synchronisation, and the Early-vs-Mid-vs-Late Taxonomy

## Why this matters

An AV perception stack reads from a heterogeneous sensor suite because no single modality is sufficient. Cameras are dense and semantic but monocular 3D is ill-posed and performance collapses in low light / glare / adverse weather. LiDAR is accurate in 3D and range but sparse at distance, degraded by rain / fog / snow, and carries no colour / texture. Radar is weather-robust and gives Doppler velocity "for free" but is low-resolution and historically noisy. GNSS + IMU gives pose but drifts. The engineering job is to compose the suite so the strengths cover for the weaknesses, and to do it in a way that the downstream planner can trust under failures.

This chapter sets the dataset landscape (the four open benchmarks the industry measures itself against), the calibration + synchronisation discipline that every fusion recipe assumes, and the early-vs-mid-vs-late fusion taxonomy that frames the architectural choice. Chapter 03 puts a specific architecture on top — BEV representations, [BEVFormer](https://arxiv.org/abs/2203.17270), [BEVFusion](https://arxiv.org/abs/2205.13542), and the 3D detection / tracking / forecasting output that feeds the perception contract.

## The four open AV datasets

Each open benchmark solves a different "ships in prod" purpose. A staff-altitude engineer knows which to pick for which decision.

### nuScenes

[nuScenes](https://www.nuscenes.org/) ([Caesar et al., CVPR 2020, arXiv:1903.11027](https://arxiv.org/abs/1903.11027)) is the reference open full-sensor-suite AV dataset. 1,000 scenes of 20 s each, recorded in Boston and Singapore. The sensor suite: 6 cameras (surround, 12 Hz), 1 top-mounted 32-beam LiDAR (20 Hz), 5 radars (13 Hz), GNSS, IMU. Fully annotated 3D bounding boxes for 23 classes at 2 Hz keyframes. Map data + HD map included.

Pick nuScenes when:

- You need **all three modalities** (camera + LiDAR + radar) in one open set. It is the only one of the four with radar.
- You want the industry-standard **surround-camera** benchmark — BEV papers (BEVFormer, BEVFusion, StreamPETR) all report on nuScenes first.
- You want the [nuScenes Detection Score (NDS)](https://www.nuscenes.org/object-detection?externalData=all&mapData=all&modalities=Any) which composes mAP with true-positive metrics (translation, scale, orientation, velocity, attribute error) — more informative than mAP alone for AV.

Gotchas:

- 32-beam LiDAR is **sparser than the 64- or 128-beam** that most production fleets ship. Models tuned on nuScenes LiDAR can over-rely on dense point returns when ported.
- Annotations at 2 Hz means **tracking supervision is interpolated** — HOTA-style trackers can over-fit to the interpolation cadence.
- Boston + Singapore is a specific weather / road-type distribution; it is not a global ODD surrogate.

### Waymo Open Dataset

[Waymo Open Dataset](https://waymo.com/open/) ([Sun et al., CVPR 2020, arXiv:1912.04838](https://arxiv.org/abs/1912.04838)) is the large-scale open AV dataset from Waymo. 1,150 scenes of 20 s each in the original `Perception` release; the dataset has been expanded multiple times (`Perception v1.4.x`, `Motion Prediction`, `Occupancy Flow`, `Camera-Only Depth`). 5 LiDARs (1 top, 4 short-range), 5 cameras (front + front-left + front-right + side-left + side-right), 10 Hz synchronised. Annotations at 10 Hz. Larger scale than nuScenes by about 5×, and from a production AV fleet.

Pick Waymo when:

- You want **production-grade sensor density + sync quality** — the LiDAR is dense and the cameras are time-synced to microsecond precision.
- You need the **Motion Prediction** or **Occupancy Flow** benchmark tasks.
- You want the **long-tail, higher-speed highway distribution** that nuScenes (predominantly urban) does not cover.

Gotchas:

- **No radar.** Waymo publicly de-emphasised radar; models ported to radar-equipped production fleets need re-training.
- Licensing is **non-commercial** on the open release. Production work on Waymo-trained models often re-trains on an internal equivalent.
- [Waymo Open Sim Agents Challenge](https://waymo.com/open/challenges/sim-agents/) and [Waymax](https://arxiv.org/abs/2310.08710) extend the dataset into a simulator — know they exist.

### KITTI

[KITTI](https://www.cvlibs.net/datasets/kitti/) ([Geiger et al., CVPR 2012](http://www.cvlibs.net/publications/Geiger2012CVPR.pdf)) is the canonical early AV dataset — Karlsruhe, 2012. 2 colour + 2 grayscale stereo cameras, 1 top-mounted 64-beam LiDAR (Velodyne HDL-64E), GNSS/IMU. 7,481 training images for 3D object detection on the primary benchmark.

Pick KITTI when:

- You need a **small, quickly-reproducible benchmark** for prototyping or paper-replication. Every 3D-detection paper of the past decade has a KITTI number.
- You want the **KITTI-360** ([Liao et al., TPAMI 2022, arXiv:2109.13410](https://arxiv.org/abs/2109.13410)) extension — 73 km of driving with panoptic + instance + 3D labels.
- You want a **stereo** benchmark — KITTI remains the reference stereo-depth benchmark alongside stereo vision in [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/).

Gotchas:

- Small (compared to Waymo, nuScenes) and **narrow ODD** (single city, daytime, dry). Results on KITTI do not predict production performance.
- No radar; only forward cameras (no surround).
- Many papers report KITTI numbers on "moderate" difficulty without noting the shift from "easy" or "hard" — read the Leaderboard carefully.

### Argoverse 2

[Argoverse 2](https://www.argoverse.org/av2.html) ([Wilson et al., NeurIPS Datasets 2021, arXiv:2301.00493](https://arxiv.org/abs/2301.00493)) is the sucessor to Argoverse 1 and the benchmark most aligned with motion forecasting + map-rich perception. 1,000 scenes of 15 s for 3D perception; 250,000 scenarios for motion forecasting; stereo depth; LiDAR-only ("Lidar dataset"), map-change detection. 7 ring cameras, 2 stereo cameras, 2 LiDARs (VLS-32C + custom), high-quality HD maps.

Pick Argoverse 2 when:

- You are doing **motion forecasting** — Argoverse 2 is the current open-source reference.
- You want to combine **HD map prior + camera + LiDAR** — the dataset's map lineage is deeper than nuScenes / Waymo's.
- You want **map-change detection** or **Lidar-only** benchmarks.

Gotchas:

- Non-commercial research license.
- The sensor suite spec is specific (VLS-32C + custom second LiDAR + 7 ring cameras); production fleets differ.

### Honorable mentions

Know these exist, do not necessarily train on them:

- [Lyft Level 5](https://woven.toyota/en/perception-dataset) (now Woven by Toyota) — similar surround-camera + LiDAR shape to nuScenes.
- [A2D2 (Audi)](https://www.a2d2.audi/) — Audi's open dataset.
- [ONCE](https://once-for-auto-driving.github.io/) — large-scale Chinese-market dataset.
- [BDD100K](https://bair.berkeley.edu/blog/2018/05/30/bdd/) — 100k-scene driving video, 2D labels only.
- [Cityscapes](https://www.cityscapes-dataset.com/) — the reference urban semantic-segmentation benchmark (not 3D).
- [Mapillary Vistas](https://www.mapillary.com/dataset/vistas) — diverse urban semantic-segmentation.

### How to pick for a given program

| Need | Start from |
|---|---|
| All three modalities + surround + radar | **nuScenes** |
| Production-scale, production-density LiDAR + motion forecasting + occupancy flow | **Waymo Open** |
| Small, fast, paper-comparable, stereo | **KITTI** / **KITTI-360** |
| Motion forecasting + HD-map-rich perception | **Argoverse 2** |

In production you typically **train on an internal fleet dataset** (10-100× the volume) and **report on one of the open benchmarks** for publication / external credibility. The open benchmark number is a credibility prop; the internal fleet number is the shipping number.

## Calibration — the geometric assumption under every fusion recipe

Multi-sensor fusion is impossible without calibration. The physics:

- **Intrinsics** per camera — focal length, principal point, lens distortion. Produces the pinhole-plus-distortion camera model. Calibrated with a checkerboard / ChArUco / dot-grid pattern; computed via Zhang's algorithm (OpenCV's `cv2.calibrateCamera`). [mod-104 chapter on calibration](../mod-104-3d-vision-nerf-and-gaussian-splatting/) is the deeper reference.
- **Extrinsics** between every sensor pair — a 6-DoF rigid transform expressing one sensor's frame in another's. Extrinsics for cameras are usually estimated from shared targets (checkerboards visible to multiple cameras) or from vehicle-frame measurements; camera-to-LiDAR extrinsics are estimated by aligning a known target (reflective checkerboard) visible to both. Extrinsics for radars are harder — radar does not see checkerboards; usually computed from manufacturer survey + bundle-adjustment-style refinement over driving logs.
- **Vehicle frame** — a consistent `ego` frame (usually rear-axle-centred, x forward, y left, z up) to which every sensor's transform is pinned. The nuScenes convention is this exactly; Waymo's `VEHICLE` frame is similar.
- **GNSS / IMU alignment** — the IMU's own frame is calibrated to the ego frame; the GNSS antenna's lever-arm from the IMU is known. Visual-inertial calibration uses tools like [Kalibr](https://github.com/ethz-asl/kalibr) ([Furgale et al., IROS 2013](https://ieeexplore.ieee.org/document/6696514)).

Three practical realities the staff engineer must internalise:

1. **Calibration drifts.** Vehicles vibrate, cameras loosen, rooftop sensors shift after thermal cycles. Production AV teams run **online self-calibration** — using the perception stack's own outputs (lane-edge priors, LiDAR-to-image re-projection residuals, feature tracks) to refine extrinsics in the field. nuScenes / Waymo provide calibration per-scene *because* it changes.
2. **Latency is part of the calibration.** A 30-ms shutter lag on a camera relative to a LiDAR timestamp projects a 30-ms × 30 m/s = 0.9 m misalignment at highway speed. Sync (below) and the interpolated-pose correction are as important as the spatial calibration.
3. **Datasets lie slightly about calibration.** Even top-tier open datasets have a residual sub-pixel calibration error that bounds the best-achievable BEV projection. Reporting a model's pixel-accurate claim on these datasets when the dataset's own calibration is ±0.3 px is dishonest.

### The transform chain

A canonical nuScenes-style transform chain for a camera detection:

```
image pixel
  → camera intrinsics (K)
  → camera frame (3D ray)
  → camera-to-ego extrinsic (T_ego_cam at time t_cam)
  → ego frame at t_cam
  → ego-motion-compensate from t_cam to t_ref (using IMU integration between timestamps)
  → ego frame at t_ref
  → ego-to-global (T_global_ego at t_ref, from GNSS+IMU)
  → global frame
```

Any BEV / fusion pipeline is this chain, batched. Getting the chain right is 60% of the engineering work on a BEV codebase and 90% of the subtle bugs. The nuScenes dev-kit's `LidarPointCloud.from_file` → `transform_points` idiom shows it directly; the Waymo tfrecord transforms are equivalent.

### Tooling

- [OpenCV `calibrateCamera` + `stereoCalibrate`](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html) — the baseline.
- [Kalibr](https://github.com/ethz-asl/kalibr) — multi-camera, camera-IMU, IMU-IMU calibration.
- [`autoware_universe` calibration tools](https://github.com/autowarefoundation/autoware_universe) — open-source AV-stack calibration suite.
- [nuScenes dev-kit](https://github.com/nutonomy/nuscenes-devkit) and [Waymo Open Dataset tools](https://github.com/waymo-research/waymo-open-dataset) — the dataset-native transform utilities.
- [OpenCalib](https://github.com/PJLab-ADG/SensorsCalibration) ([Yan et al., arXiv:2205.14087](https://arxiv.org/abs/2205.14087)) — open-source toolbox for camera / LiDAR / radar / IMU calibration.

## Time synchronisation — the invisible-when-right, catastrophic-when-wrong layer

Multi-sensor systems do not sample at the same time. Cameras run on their own shutter clocks, LiDARs run on their own scan periods, radars on their own PRF, IMUs at a higher rate than any of the sensors. Fusion requires a common timebase.

### The two synchronisation regimes

- **Hardware trigger.** A master clock (PPS from GNSS, PTP over Ethernet) distributes a shared time reference and fires sensor exposures / scans at known instants. Production AV fleets use this; it gets you to microsecond-level sync.
- **Software timestamp + interpolation.** Each sensor stamps its own data on arrival; the fusion stage interpolates to a common reference time. Looser (sub-10-ms) but works with heterogeneous sensors that don't share a trigger.

nuScenes uses a mix; Waymo is PTP-synchronised; KITTI uses software timestamps. Internal AV fleets are almost always PTP.

### The common-time reference

Fusion chooses a reference time — usually the LiDAR scan's end-of-sweep time, because LiDAR sweeps are the longest-duration single sensor observation. Every other sensor's data gets **motion-compensated** to that reference time using the ego pose trajectory. The code pattern:

```python
# For each camera frame at t_cam, motion-compensate to t_ref:
pose_ego_at_cam  = pose_trajectory.at(t_cam)
pose_ego_at_ref  = pose_trajectory.at(t_ref)
T_ref_cam = inv(pose_ego_at_ref) @ pose_ego_at_cam @ T_ego_cam
# use T_ref_cam to project the detection into the reference ego frame.
```

The LiDAR itself is motion-compensated **per-point** (not per-scan) — a rotating 20-Hz LiDAR samples 50 ms of ego motion over a single sweep. Reporting a LiDAR point without scan-time motion-compensation skews near-obstacle geometry by tens of centimetres at 30 m/s.

### Why this is the perception engineer's problem

A typical `BEVFusion`-style stack treats calibration + sync as part of the dataloader. When the dataloader is quietly wrong (wrong extrinsic transpose, no motion compensation, LiDAR timestamps in nanoseconds-vs-microseconds mismatch), the model trains on ever-so-slightly-misaligned inputs and **the architecture learns to compensate** for the misalignment. When the misalignment changes in production (new vehicle, recalibrated sensor), accuracy collapses in ways that are not obvious from eval metrics. Verifying the transform chain end-to-end on a small set of ground-truth projections — LiDAR-point-to-image re-projection, 3D-box-to-image overlay — is a first-week discipline.

## The fusion-stage taxonomy — early, mid, late

"How do you fuse camera + LiDAR + radar?" is answered by where in the network the fusion happens. Three operating points.

### Early (input-level) fusion

Concatenate raw sensor data at the input. For camera + LiDAR, the classic recipe is **painted-LiDAR**: project each LiDAR point onto the image, carry the image colour / semantic-segmentation label as a per-point feature, run a 3D detector on the painted points.

Papers:

- [PointPainting (Vora et al., CVPR 2020, arXiv:1911.10150)](https://arxiv.org/abs/1911.10150) — paint LiDAR with image-segmentation class scores.
- [PointAugmenting (Wang et al., CVPR 2021, arXiv:2103.00223)](https://arxiv.org/abs/2103.00223) — paint with CNN features.

Pros:

- Conceptually simple; LiDAR architecture almost unchanged.
- Explicitly uses camera semantics.

Cons:

- Depends on accurate calibration + sync at full input resolution. Residual mis-alignment paints the wrong colours onto the wrong points.
- Difficult to recover from a camera failure — the LiDAR features depend on the image stream.
- Historically the weakest of the three patterns on the open benchmarks.

### Mid (feature-level) fusion

Each modality has its own encoder; features from the encoders are fused in a shared representation (increasingly: the BEV grid). This is where the industry has landed.

Papers:

- [BEVFusion (Liu et al., ICRA 2023, arXiv:2205.13542)](https://arxiv.org/abs/2205.13542) — the reference BEV-space camera + LiDAR fusion; chapter 03 is the depth.
- [BEVFusion (Liang et al., NeurIPS 2022, arXiv:2205.13790)](https://arxiv.org/abs/2205.13790) — concurrent, similar idea (two "BEVFusion" papers exist in the literature; both worth knowing).
- [TransFusion (Bai et al., CVPR 2022, arXiv:2203.11496)](https://arxiv.org/abs/2203.11496) — transformer-based soft-association fusion.
- [DeepInteraction (Yang et al., NeurIPS 2022, arXiv:2208.11112)](https://arxiv.org/abs/2208.11112) — bidirectional modality interaction.

Pros:

- Modality-specific encoders capture each sensor's statistics without forcing one into the other's coordinate system at the input.
- A failed sensor can be masked out of the BEV grid without collapsing the pipeline.
- Dominates the open benchmarks.

Cons:

- More complex than early fusion; BEV grid resolution + range is a hyperparameter with real latency / accuracy consequences.
- Transform chain correctness is critical (see "Calibration").

### Late (decision-level) fusion

Each modality runs an independent detector; outputs are fused in a post-processing stage — Kalman-filter-based tracker that associates camera 2D boxes with LiDAR 3D boxes and radar velocity returns.

Pros:

- Very simple, easy to debug, easy to swap modality implementations.
- Robust to individual-sensor failure — a degraded camera does not affect the LiDAR detector.
- The classical AV industry baseline; still used in production safety stacks as a redundant check against learned mid-fusion.

Cons:

- Loses cross-modal feature-level information — a dim camera detection that would be strengthened by a confirming LiDAR cluster is not boosted at the decision level, or is boosted only by heuristic score-weighting.
- Historically lower performance ceiling than mid-fusion on open benchmarks.

### The staff-altitude call

A production L4 / L3 AV stack typically runs **mid-fusion as the primary + late-fusion as a redundancy check**. The mid-fusion stack does the hard perception work; the late-fusion stack is a conservative independent-chain safety net that the planner falls back to if the primary emits unusually high uncertainty or if a sensor subsystem flags degraded.

A manipulation robot or XR system typically runs **mid-fusion only** — the redundancy regime is structured around actuation limits and gripper force rather than a redundant perception chain.

Chapter 03 is the mid-fusion depth (BEVFormer, BEVFusion). The chapter-07 perception contract is where the late-fusion redundancy surfaces to the planner.

## Radar — the modality that is easy to over-skim

Radar is the AV modality most CV engineers under-value. Three facts worth internalising:

1. **Radar gives Doppler velocity natively.** Each return carries a relative-velocity component. For a 30 m/s ego on a highway, radar sees other vehicles' relative motion *directly* — the camera + LiDAR must derive velocity from two frames, radar reports it from one scan. For motion-forecasting / crash-imminent regimes, this is first-class information.
2. **Radar is weather-robust.** Rain, fog, snow degrade camera and LiDAR; radar sees through. The staff-altitude practice is to maintain a radar-only fallback perception path for degraded-weather ODD regions.
3. **Modern radar is dense enough to look like sparse LiDAR.** [4D imaging radar](https://www.bosch-mobility.com/en/mobility-topics/radar-sensor/) returns azimuth + elevation + range + Doppler and gives on the order of 10k points per scan on a single front radar — within an order of magnitude of a short-range LiDAR. The old "radar is one scalar per detection" mental model is outdated.

Papers worth knowing (not training on):

- [RadarScenes (Schumann et al., FUSION 2021, arXiv:2104.02493)](https://arxiv.org/abs/2104.02493) — open radar dataset with point-level annotations.
- [CRUW / CRUW3D](https://www.cruwdataset.org/home) — camera-radar fusion benchmark.
- [RadarNet (Yang et al., ECCV 2020, arXiv:2007.14366)](https://arxiv.org/abs/2007.14366) — early camera-radar fusion.
- [CRAFT (Kim et al., CVPR 2023, arXiv:2209.06535)](https://arxiv.org/abs/2209.06535) — camera-radar BEV fusion.

### The radar + camera + LiDAR shipping pattern

- Radar tracks are maintained in parallel to the BEV camera-LiDAR stack.
- Radar supplies **early velocity confirmations** — a BEV detection with a matched radar Doppler is a high-confidence track.
- Radar is the **adverse-weather fallback** — when a weather classifier flags heavy rain / fog, the planner's confidence in camera + LiDAR is down-weighted and radar's weight is up-weighted in the uncertainty model.

The perception contract (chapter 07) carries the per-modality source of each detection + an overall uncertainty that reflects modality health — not a single conflated confidence.

## Where the role draws the line

- **Sensor hardware selection and bring-up** — chip selection, lens choice, radar PRF, LiDAR beam pattern — sits with the sensor / hardware team. The CV engineer specifies the *output* requirements (resolution, FPS, dynamic range, calibration precision); the hardware team sources and integrates.
- **PTP / time-sync infrastructure** — the fleet-side plumbing that distributes clock across the compute ECUs and the sensor ECUs — sits with embedded / networking engineering. The CV engineer specifies the sync spec and validates the result.
- **Planning / controls** — consumes the perception output; does not sit in this module.
- **Full safety case** — handed to the FS engineer (chapter 06).

The CV engineer **owns**: the dataloader that reads the sensor outputs, the calibration + transform chain inside that dataloader, the fusion architecture, the training recipe, the eval harness, and the perception-output contract.

## Summary

- The open AV benchmarks are **nuScenes** (full suite + radar, surround cameras), **Waymo Open** (production-grade sync + motion / occupancy benchmarks, no radar), **KITTI** (small, paper-comparable, stereo), **Argoverse 2** (map-rich + motion forecasting).
- **Calibration** (intrinsics + extrinsics + ego frame + GNSS/IMU alignment) and **time synchronisation** (hardware trigger or interpolated software timestamp, motion-compensated to a reference time) are the geometric and temporal preconditions of every fusion recipe.
- The **fusion-stage taxonomy** is early (input, painted-LiDAR style), mid (feature-level, BEV-space, dominant today), late (decision-level, independent chains, used as redundancy). Production L3 / L4 typically runs **mid as primary + late as redundancy**.
- **Radar** is under-valued — Doppler velocity native, weather-robust, 4D imaging radar is now a first-class modality.
- The role **owns** the dataloader, calibration transform chain, fusion architecture, training recipe, eval, and output contract. It **does not own** sensor hardware selection, PTP infra, planning / controls, or the full safety case.
- Next chapter: the BEV + occupancy paradigm — BEVFormer, BEVFusion, Occ3D — and the 3D detection / tracking / motion forecasting output that feeds the perception contract.
