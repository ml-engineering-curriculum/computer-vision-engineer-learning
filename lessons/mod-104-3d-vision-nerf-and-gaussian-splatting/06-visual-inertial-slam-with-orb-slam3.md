# Visual-Inertial SLAM with ORB-SLAM3 — and When to Reach for SLAM vs. SfM

## Why this matters

SfM (chapter 05) is the **offline, batch** 3D reconstruction primitive — "give me all the images, I'll give you a globally consistent map." SLAM is the **online, incremental** 3D localisation primitive — "I'm walking / driving / flying through this scene *right now*, give me my pose at 30+ Hz and a map I can revisit." The two share a geometric substrate (chapter 01: features, F / E, triangulation, BA) but serve different product requirements and different peer handoffs.

A staff-altitude CV engineer picks between them on the basis of **latency**, **sensor configuration**, and **the downstream contract** — AR headset latency budget vs. inspection-drone mapping accuracy vs. robot autonomy control loop. This chapter pins the SLAM stack — specifically [**ORB-SLAM3**](https://github.com/UZ-SLAMLab/ORB_SLAM3) ([Campos et al., T-RO 2021, arXiv:2007.11898](https://arxiv.org/abs/2007.11898)) as the reference — and writes the perception-contract boundary to the autonomy / robotics peer (deep motion-planning / controls scope lives outside this track; see chapter 10).

## The SLAM task

Simultaneous Localisation and Mapping: given a stream of sensor observations `z_1, z_2, ..., z_t` (images + optional IMU + optional LiDAR), estimate the current camera pose `T_t ∈ SE(3)` and the map `M` jointly. The classical decomposition:

- **Tracking (front-end).** Per-frame: extract features, match against local map / previous frame, estimate pose via PnP + motion model prior. 30+ Hz, must be real-time.
- **Mapping (back-end).** Keyframes-only: triangulate new map points, run local bundle adjustment on a sliding window. Few Hz.
- **Loop closure.** Detect that the current frame sees a previously-mapped region; add a global BA constraint to correct accumulated drift.
- **Relocalisation.** On tracking failure (lost): search the map for a matching keyframe, recover pose, resume tracking.

The system is built of three threads running at different rates (tracking, local mapping, loop closing) communicating via a shared keyframe + map structure.

### Visual-inertial — why the IMU matters

A monocular visual SLAM has three structural problems:
- **Scale ambiguity** — the recovered map is up to an unknown scale.
- **Scale drift** — the inferred scale drifts over time with no anchor.
- **Degeneracies** — pure rotation → zero translation → cannot triangulate (chapter 01).

An IMU (accelerometer + gyroscope) at 200–1000 Hz **observes gravity + acceleration + angular velocity** — fixing all three. The cost is tight-coupled fusion complexity and IMU–camera extrinsic calibration (chapter 02).

Monocular VI-SLAM is the AR / phone-based mapping baseline. Stereo + IMU is the robotics / autonomy baseline. Both are shipping with ORB-SLAM3 today.

## ORB-SLAM3 — the reference open-source stack

[**ORB-SLAM3** (Campos, Elvira, Rodríguez, Montiel, Tardós — University of Zaragoza, T-RO 2021, arXiv:2007.11898)](https://arxiv.org/abs/2007.11898), [`UZ-SLAMLab/ORB_SLAM3`](https://github.com/UZ-SLAMLab/ORB_SLAM3). The third iteration of the ORB-SLAM line (ORB-SLAM, 2015 → ORB-SLAM2, 2017 → ORB-SLAM3, 2020) and the open-source VI-SLAM that every autonomy team compares against.

### What ORB-SLAM3 supports

- **Camera configurations.** Monocular, stereo, RGB-D, monocular-inertial, stereo-inertial.
- **Camera models.** Pinhole + radial distortion, fisheye (Kannala–Brandt) — same models as OpenCV (chapter 02).
- **Multi-map SLAM (Atlas).** When tracking is lost, instead of discarding the current map, store it; try to merge with a later-recovered map when a region is re-observed. This is the system-level contribution that distinguishes ORB-SLAM3 from its predecessors.
- **Tight-coupled visual-inertial MLE.** Initialises IMU bias + scale + gravity jointly with the visual map; refines with BA.
- **Loop closure + place recognition.** DBoW2 bag-of-words over ORB descriptors.

### The ORB-SLAM3 architecture

```
       sensor stream
            ↓
      TRACKING thread (30+ Hz)
   ┌─── per frame: extract ORB → match to local map → PnP pose
   │    → motion model → emit pose + decide keyframe
   │
   ↓
      LOCAL MAPPING thread (few Hz, per keyframe)
   ┌─── triangulate new points → local BA (window of K keyframes)
   │    → cull redundant keyframes
   │
   ↓
      LOOP CLOSURE thread (on candidate detection)
   ┌─── place recognition (DBoW2) → sim(3) alignment
   │    → pose-graph optimization → full-map BA → publish updated map
```

All three threads share one Atlas (set of maps). Tracking can lose track, ask relocalisation; relocalisation can fail, Tracking creates a new sub-map; later loop closure can merge it back.

### Operational tuning

The settings yaml most teams edit:

- `ORBextractor.nFeatures` — features per frame; typical 1000–2000. Higher = better tracking on texture-rich scenes, slower.
- `ORBextractor.nLevels` — scale-space levels; 8 default. Higher = better large-motion tolerance.
- `Camera.fx/fy/cx/cy`, `Camera.k1..k4` — intrinsics; chapter 02.
- `IMU.NoiseGyro`, `IMU.NoiseAcc`, `IMU.GyroWalk`, `IMU.AccWalk` — IMU noise params from Kalibr / AllanTools.
- `Tcb` — the SE(3) extrinsic between IMU and camera. Measured via Kalibr; mis-estimated extrinsic is the single most common VI-SLAM bug.

### Performance envelope

Reported on the [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) (ETH drone sequences, standard VIO benchmark):
- Stereo-inertial ORB-SLAM3 achieves ~2–4 cm RMS absolute trajectory error (ATE) on EuRoC.
- Real-time on an Intel i7 / Jetson AGX Orin at 30 Hz.
- Monocular-inertial ATE ~5 cm RMS.

Pin the numbers to *your* capture, not to EuRoC — scene scale, motion profile, IMU quality, and lighting all change the error envelope.

## Other SLAM systems a staff CV engineer must recognize

### Open-source VIO / VI-SLAM

| System | Sensor config | Why you'd pick it | Reference |
|---|---|---|---|
| [**OpenVINS**](https://github.com/rpng/open_vins) | Mono or stereo + IMU, EKF-based | ROS2-native; MSCKF-style filter is low-latency for drones | [Geneva et al., ICRA 2020](https://arxiv.org/abs/1904.03796) |
| [**VINS-Mono / VINS-Fusion**](https://github.com/HKUST-Aerial-Robotics/VINS-Mono) | Mono / stereo + IMU, tightly-coupled nonlinear | Drone / quadrotor default; well-tuned | [Qin et al., T-RO 2018, arXiv:1708.03852](https://arxiv.org/abs/1708.03852) |
| [**Kimera**](https://github.com/MIT-SPARK/Kimera-VIO) | Stereo-inertial + semantics + mesh | ROS-friendly; integrated with dynamic-scene rejection + mesh reconstruction | [Rosinol et al., ICRA 2020](https://arxiv.org/abs/1910.02490) |
| [**Basalt**](https://github.com/VladyslavUsenko/basalt) | Stereo + IMU | Research-grade, best ATE on EuRoC in many ablations | [Usenko et al., T-RO 2020](https://arxiv.org/abs/1907.04523) |
| [**MSCKF2**](https://github.com/daniilidis-group/msckf_mono) | Mono + IMU | Low-latency filter baseline | [Mourikis & Roumeliotis, ICRA 2007](https://doi.org/10.1109/ROBOT.2007.364024) |
| [**LVI-SAM**](https://github.com/TixiaoShan/LVI-SAM) | LiDAR + Visual + IMU | Autonomy stacks where LiDAR is present | [Shan et al., ICRA 2021](https://arxiv.org/abs/2104.10831) |

### Deep / learned SLAM

| System | What it does | Reference |
|---|---|---|
| **DROID-SLAM** | End-to-end deep SLAM; dense BA layer trained with full differentiability | [Teed & Deng, NeurIPS 2021, arXiv:2108.10869](https://arxiv.org/abs/2108.10869) |
| **DPV-SLAM** | DROID-SLAM at edge compute budget | [Lipson et al., ECCV 2024, arXiv:2408.17059](https://arxiv.org/abs/2408.17059) |
| **DeepFactors** | Factor-graph SLAM with learned depth + pose + residuals | [Czarnowski et al., RA-L 2020, arXiv:2001.05049](https://arxiv.org/abs/2001.05049) |
| **NICE-SLAM, Co-SLAM** | SLAM + online neural map (replaces the geometric map with a NeRF-like representation) | [Zhu et al., CVPR 2022](https://arxiv.org/abs/2112.12130), [Wang et al., CVPR 2023](https://arxiv.org/abs/2304.14377) |

Classical ORB-SLAM3 is still the production default for a VI-SLAM in 2024. DROID-SLAM is the strongest-quality offline / online option when GPU is available at runtime; classical filters (OpenVINS / Basalt) still win on CPU-only, low-latency edge deployments.

### LiDAR-inertial SLAM — the autonomy-stack analogue

When the sensor suite includes a LiDAR (automotive, factory robots, surveying), the SLAM stack shifts to **LIO** (LiDAR-Inertial Odometry):

- [**LOAM** (Zhang & Singh, RSS 2014)](https://www.ri.cmu.edu/pub_files/2014/7/Ji_LidarMapping_RSS2014_v8.pdf) — the template.
- [**LIO-SAM**](https://github.com/TixiaoShan/LIO-SAM) ([Shan et al., IROS 2020, arXiv:2007.00258](https://arxiv.org/abs/2007.00258)) — tightly-coupled LIO.
- [**FAST-LIO2**](https://github.com/hku-mars/FAST_LIO) ([Xu et al., T-RO 2022, arXiv:2107.06829](https://arxiv.org/abs/2107.06829)) — IEKF-based, real-time on an embedded CPU.

These are owned by the robotics / autonomy peer; coordinate the perception-contract boundary (chapter 10), but do not take on ownership unless you are also the autonomy engineer.

## SLAM vs. SfM — the staff-level decision

Both pipelines estimate cameras + 3D points from images. Pick between them by **which constraint binds first**.

| Axis | SfM (COLMAP) | SLAM (ORB-SLAM3) |
|---|---|---|
| Timing | Offline, batch | Online, real-time |
| Latency budget | Minutes to hours | 30+ Hz (33 ms) |
| Input | Unordered images | Ordered stream + optional IMU |
| Global consistency | Explicit global BA | Loop closure + pose-graph |
| Accuracy on EuRoC | ~mm (with hloc + global BA on 1k images) | ~cm (stereo-inertial) |
| Scale resolution | Needs priors (IMU, known object, metric reference) | IMU resolves monocular scale |
| Map persistence | Explicit, re-loadable artifact | Possible but needs engineering (Atlas save/load) |
| Recovery from failure | N/A (batch) | Relocalisation + Atlas multi-map |
| Compute | CPU + optional GPU | CPU (ORB-SLAM3) or GPU (DROID-SLAM) |

The quick heuristic:

- **Latency < 100 ms per pose** needed → SLAM.
- **Many unordered images (phone capture, drone survey) processed once → an asset** → SfM.
- **Robot / AR / autonomy needs pose + map live** → SLAM.
- **NeRF / 3DGS training on an archive of images** → SfM.
- **NeRF / 3DGS on a live walkthrough** → SLAM front-end → SfM-style densification → NeRF.
- **AR headset relocalising against an existing building map** → map built offline with SfM; localise live with a lightweight PnP against that map (hloc at scale).

Hybrids ship in the wild: **offline SfM → load map → online relocalise via PnP** is the most common large-scale AR / autonomy pattern (see [HLoc at scale](https://github.com/cvg/Hierarchical-Localization) and [Kapture](https://github.com/naver/kapture)).

## The perception contract to the autonomy / robotics peer

SLAM feeds motion planning / control. The handoff is where staff-level mistakes get expensive. Chapter 10 writes the full contract; the SLAM-specific boundary:

- **Publish pose as `(T, cov)`** — the SE(3) transform and a 6×6 covariance. Downstream controllers plan uncertainty-aware trajectories; raw pose with no covariance invites a state estimator rewrite.
- **Timestamp everything in a single clock.** IMU, image, pose, map update — one monotonic hardware clock. Clock drift between sensor clocks is the second-most common VI-SLAM bug.
- **Expose lifecycle state.** `INIT`, `TRACKING_OK`, `TRACKING_LOST`, `RELOCALIZING`, `MAP_MERGING`. Downstream controllers behave differently per state; do not absorb that complexity into pose alone.
- **Report drift budgets.** For a bounded-latency autonomy stack, publish the current estimated drift as a pose-covariance-growth-rate; let the planner decide when to slow down.
- **Pre-compute the loop-closure jitter.** When a loop closure fires, the whole map snaps — downstream controllers that treated pose as locally smooth see a step. Coordinate the frame hygiene: publish the raw tracked pose + the locally-smoothed pose in separate frames (ROS tf: `odom` vs `map`).

The deep motion-planning / control scope is **not in this track** — see the (unbootstrapped) `robotics-controls-engineer` track for Kalman-filter design, MPC, trajectory optimisation. The CV engineer owns the perception input to that stack and the contract that binds them.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Campos et al. — [ORB-SLAM3 (T-RO 2021)](https://arxiv.org/abs/2007.11898) | The reference VI-SLAM paper; read once end-to-end | 2 h |
| Mur-Artal et al. — [ORB-SLAM (T-RO 2015)](https://arxiv.org/abs/1502.00956) + [ORB-SLAM2 (T-RO 2017)](https://arxiv.org/abs/1610.06475) | The lineage; the ORB feature + DBoW2 place recognition that is still used | 90 min |
| Qin et al. — [VINS-Mono (T-RO 2018)](https://arxiv.org/abs/1708.03852) | The alternate optimisation-based VIO | 60 min |
| Mourikis & Roumeliotis — [MSCKF (ICRA 2007)](https://doi.org/10.1109/ROBOT.2007.364024) | The filter-based VIO lineage; what underlies many AR headsets | 60 min |
| Teed & Deng — [DROID-SLAM (NeurIPS 2021)](https://arxiv.org/abs/2108.10869) | End-to-end deep SLAM; where the field is heading when GPU is at runtime | 90 min |
| Rosinol et al. — [Kimera (ICRA 2020)](https://arxiv.org/abs/1910.02490) | Integrated semantic + mesh + VIO | 60 min |
| Furgale, Rehder, Siegwart — [Kalibr paper (IROS 2013)](https://furgalep.github.io/bib/furgale_iros13.pdf) | IMU–camera extrinsic + temporal calibration | 45 min |
| [EuRoC MAV dataset](https://projects.asl.ethz.ch/datasets/doku.php?id=kmavvisualinertialdatasets) + [TUM VI](https://cvg.cit.tum.de/data/datasets/visual-inertial-dataset) + [KITTI odometry](https://www.cvlibs.net/datasets/kitti/eval_odometry.php) | The three benchmark datasets every VI-SLAM paper reports on | 60 min |

## Summary

- SLAM is the online cousin of SfM; the two share a geometric substrate (chapter 01) but serve different latency / sensor / downstream contracts.
- ORB-SLAM3 is the open-source VI-SLAM reference — read its paper, build it once, trace the three-thread architecture.
- Visual-inertial fusion resolves monocular scale, scale drift, and pure-rotation degeneracies; the IMU is non-negotiable for a monocular robot / AR deployment.
- Pick SLAM when latency is contractual, images arrive in order, and a persistent map + pose stream feed a downstream controller.
- Pick SfM when the input is an archive, you want the best possible global accuracy, and the output is an asset (a map, a NeRF, a 3DGS reconstruction).
- The perception-contract boundary with the autonomy / robotics peer — pose + covariance + lifecycle state + drift budget — is chapter 10.
