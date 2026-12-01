# The Perception-for-Autonomous-Systems Mandate

## Why this matters

The modules so far in this track have treated the deployment target as abstract: a Jetson, a phone, a server. In `mod-110` the deployment target *is* the product. An autonomous vehicle moving at 30 m/s cannot wait for a 200 ms VLM round-trip; a quadruped on a construction site that mis-classifies a hole in the floor as drivable is a lawsuit; an AR headset that drops the hand-tracker below 90 Hz makes the user nauseous within seconds. The perception stack in these systems is a **real-time, safety-adjacent, physical-world controller input**, and the engineering practice around it is not optional.

Three verticals share the same shape of problem — "sensors in, world-model out, action downstream" — but partition the trade-space differently:

- **Autonomous vehicles (AV)**. Multi-camera + LiDAR + radar; 10–30 Hz at camera; tens-of-meters-to-hundreds-of-meters range; failure modes graded by [SAE J3016](https://www.sae.org/standards/content/j3016_202104/) level; regulated by UNECE / NHTSA / local-authority frameworks; the perception output feeds a planner that moves a 2-ton object through a world containing humans.
- **Robotics** (manipulation + mobile + humanoid). RGB-D + wrist cameras + tactile; 30–120 Hz; close-range; simulation-first training because real data is scarce, expensive, or dangerous to collect; the perception output feeds a policy that moves a gripper / drive-train / limb through a workcell, home, or warehouse.
- **AR / XR**. On-device cameras + IMU + depth + eye trackers; 60–120 Hz hand / head / eye; 20–50 ms motion-to-photon latency budget; everything runs on battery-constrained silicon in a headset on a user's head; the perception output feeds a renderer that makes the world appear modified.

The CV engineer at staff altitude is expected to ship into any of these without re-learning the vocabulary — and crucially, to **publish a perception-output contract** that a downstream autonomy / robotics-controls / XR-runtime team can build against. That contract is the artefact this module produces.

The industry references for the three verticals are well-documented. AV: [nuScenes](https://www.nuscenes.org/) ([Caesar et al., CVPR 2020, arXiv:1903.11027](https://arxiv.org/abs/1903.11027)), [Waymo Open Dataset](https://waymo.com/open/) ([Sun et al., CVPR 2020, arXiv:1912.04838](https://arxiv.org/abs/1912.04838)), [KITTI](https://www.cvlibs.net/datasets/kitti/) ([Geiger et al., CVPR 2012](http://www.cvlibs.net/publications/Geiger2012CVPR.pdf)), and [Argoverse 2](https://www.argoverse.org/av2.html) ([Wilson et al., NeurIPS Datasets 2021, arXiv:2301.00493](https://arxiv.org/abs/2301.00493)) are the open benchmarks; [BEVFormer](https://arxiv.org/abs/2203.17270) and [BEVFusion](https://arxiv.org/abs/2205.13542) are the reference BEV architectures; [Occ3D](https://arxiv.org/abs/2304.14365) / [OpenOccupancy](https://arxiv.org/abs/2303.03991) / [SurroundOcc](https://arxiv.org/abs/2303.09551) are the reference occupancy stacks. Robotics: [Isaac Sim](https://developer.nvidia.com/isaac-sim) + [Isaac Lab](https://isaac-sim.github.io/IsaacLab/), [AI Habitat](https://aihabitat.org/) ([Savva et al., ICCV 2019, arXiv:1904.01201](https://arxiv.org/abs/1904.01201); [Habitat 3.0 arXiv:2310.13724](https://arxiv.org/abs/2310.13724)), and [CARLA](https://carla.org/) ([Dosovitskiy et al., CoRL 2017, arXiv:1711.03938](https://arxiv.org/abs/1711.03938)) are the open simulators carried over from [mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md). XR: the [OpenXR specification](https://www.khronos.org/openxr/) defines the runtime; [MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker) ([Zhang et al., arXiv:2006.10214](https://arxiv.org/abs/2006.10214)) is an open reference for hand tracking. Regulation: [ISO 26262](https://www.iso.org/standard/68383.html) for functional safety; [ISO 21448](https://www.iso.org/standard/77490.html) for SOTIF; [UNECE WP.29 Regulation No. 157 (ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) for L3 lane-keeping; [SAE J3016](https://www.sae.org/standards/content/j3016_202104/) for the driving-automation levels vocabulary.

This chapter names the scope, the peer handoffs, and the shipping artefacts.

## What "perception for autonomous systems" actually covers

Seven workstreams, each with a chapter:

1. **This chapter — the mandate.** The three verticals; the perception-contract framing; the peer boundaries to downstream autonomy / robotics-controls, to a dedicated functional-safety-engineer track, and to `senior-agentic-ai-engineer` on embodied / agentic workflows.
2. **AV sensor fusion — the datasets, calibration, and synchronisation** (chapter 02). The four open AV datasets; intrinsic / extrinsic calibration; time synchronisation across cameras + LiDAR + radar; the early-vs-mid-vs-late fusion taxonomy and the staff-altitude choice.
3. **BEV + occupancy + 3D detection / tracking / motion forecasting** (chapter 03). The BEV paradigm and why it took over AV perception; [BEVFormer](https://arxiv.org/abs/2203.17270) and [BEVFusion](https://arxiv.org/abs/2205.13542) at working depth; occupancy prediction ([Occ3D](https://arxiv.org/abs/2304.14365)); 3D detection on nuScenes / Waymo; multi-object tracking in BEV; motion forecasting at a cite-and-adopt depth.
4. **Robotics perception in sim + sim-to-real** (chapter 04). Isaac Sim / Isaac Lab for manipulation; Habitat for embodied navigation; CARLA for driving; the sim-to-real recipe carried through from [mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md).
5. **AR / XR CV on-device** (chapter 05). Hand tracking ([MediaPipe Hands](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)), eye tracking, body pose ([MediaPipe Pose](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) / [BlazePose](https://arxiv.org/abs/2006.10204)), on-device SLAM ([ARKit](https://developer.apple.com/documentation/arkit) / [ARCore](https://developers.google.com/ar) / [OpenXR](https://www.khronos.org/openxr/)), foveated rendering, and the mod-109 deployment constraint ([Jetson](https://developer.nvidia.com/embedded/jetson-orin) + [Snapdragon XR2](https://www.qualcomm.com/products/mobile/snapdragon/xr-vr-ar/snapdragon-xr2-gen-2-platform)).
6. **FuSa + SOTIF + R157 + J3016 engineering slice** (chapter 06). The subset of the regulatory stack this role authors — the ML-engineering evidence slice — versus the deep functional-safety-practitioner work that lives with a dedicated FS-engineer track.
7. **The perception-contract handoff** (chapter 07). The output-API contract the CV team publishes to planning / controls / behaviour-prediction / XR-runtime: schema, uncertainty fields, staleness fields, lifecycle fields; the agentic / embodied boundary to `senior-agentic-ai-engineer`.

Each workstream produces a shipping artefact. The role is successful when those artefacts exist, are current, and are referenced by the downstream team. The role is failing when the hand-off looks like "here is a checkpoint, call `model(image) → boxes`, good luck", with no per-slice accuracy, no uncertainty, no latency contract, no calibration provenance, and no fallback when the sensor fails.

## What this role does NOT do

The peer map is tight. The failure mode of a staff CV engineer in an autonomous-systems org is accidentally owning planning, controls, safety-case authoring, or regulatory submission leadership.

- **Downstream autonomy / robotics-controls team** owns the planner, the behaviour-prediction stack *when it is driving the motion plan rather than the perception output*, the controller, and the actuation. The CV engineer publishes the perception-output API (chapter 07); the downstream team is the consumer. The failure pattern: CV engineering writing the trajectory planner because "the perception format was easier to debug inside the planner." Stop. Publish the API; let the downstream team write the planner. (This aicg track does not yet bootstrap a `robotics-controls-engineer` curriculum; the peer may be in-house.)
- **A dedicated functional-safety engineer / safety-case author** owns the full ISO 26262 lifecycle: hazard analysis and risk assessment (HARA), ASIL decomposition, the safety-concept document, the safety case, the TÜV / notified-body engagement, the ISO/PAS 21448 SOTIF process at full depth, the independent-confirmation-measures discipline, and the regulatory-submission narrative. The CV engineer authors the **ML-engineering evidence slice** inside that frame (chapter 06): the dataset Datasheets, the model Model Cards, the per-slice eval report, the robustness suite, the compressed-model accuracy delta, the monitoring plan — but the CV engineer does not sign the safety case. The failure pattern: CV engineering unilaterally declaring that "our detector is ASIL-B capable." Only the FS-engineer, with the organisation's safety-case process behind them, can make that claim.
- **[`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (peer, level 40)** owns the embodied / agentic layer — when a VLM-as-policy, a vision-language-action (VLA) model, or an agent loop is **driving the embodied behaviour** rather than reading from the perception output. The CV engineer provides the perception primitives (grounded detections, segmentation masks, 3D poses, occupancy); the agentic peer composes those into an agent loop. VLA / embodied-agent architectures (RT-X, Octo, Open-X-Embodiment) sit on this boundary; this module cites them and hands off deeper work.
- **[`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30)** owns deep CUDA / kernel / fused-op work. The real-time perception stack has hot paths that occasionally justify custom kernels (a CUDA kernel for a LiDAR voxelisation, a TensorRT plugin for a BEV deformable-attention layer). The CV engineer's job is to profile, identify the hot path, file the kernel ask with a contract, and integrate the result. The CV engineer does not hand-roll CUDA.
- **[`ai-infra-mlops`](../../../ai-infra-mlops-learning/) (peer, level 25)** owns the fleet-side deployment plumbing for the on-vehicle / on-robot / on-headset artefact when it exists at that org — OTA updates, model-version management, monitoring. The CV engineer supplies the artefact + the SLOs.
- **[`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/) (peer, level 30)** owns deep benchmarking / statistical / calibration methodology. Every "we achieved X mAP / Y NDS on nuScenes" in the ML-engineering evidence slice (chapter 06) gets reported with the uncertainty discipline that peer specifies ([mod-108 chapter 04](../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md)).

The leverage of a staff CV engineer in an autonomous-systems org is in **picking the right sensor-fusion architecture per deployment, per compute envelope, per regulatory regime** and **publishing a defensible perception-output contract** — not in owning the planner or the safety case.

## Four load-bearing ideas that run through the module

### 1. The level-of-automation vocabulary ([SAE J3016](https://www.sae.org/standards/content/j3016_202104/)) governs what "perception shipping" even means

[SAE J3016](https://www.sae.org/standards/content/j3016_202104/) defines six levels of driving automation, 0–5. The levels are not marketing categories; they correspond to **who is the fallback-ready user when the automation reaches its limit**:

- **L0–L2** — the human is the fallback-ready user at all times. Perception can contribute to warnings / lane-keeping / adaptive cruise but the driver is in the loop. Regulatory and liability framing: driver-assist.
- **L3** — the system is the fallback-ready user *within its operational design domain (ODD)*; the human must resume control on request with sufficient lead time. [UNECE R157 ALKS](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) is the first L3-oriented international regulation. Regulatory and liability framing: driver-out-of-loop, in-ODD.
- **L4** — the system is the fallback-ready user, no human intervention expected, within the ODD (e.g., a geofenced robotaxi service). Regulatory framing: deployer-is-liable.
- **L5** — full automation across all ODDs; no production system meets L5.

Why this matters for a CV engineer: the perception-output contract, the eval bar, the robustness bar, the monitoring loop, and the regulatory submission are **all different** across levels. An L2 lane-keeping detector that misses a car once per hour is acceptable because the driver is watching; an L4 detector that misses a car once per hour is a service shut-down. The staff-altitude practice is to know which level the product is targeting, and ground the bar in J3016's definitions — not in the model's confidence histogram.

### 2. The perception output is a contract, not a checkpoint

The sin that dooms an AV / robotics / XR program is treating perception as "we ship a model; downstream consumes the model's output." That framing collapses when:

- The model gets re-trained and its output schema changes silently; downstream crashes.
- The model's confidence distribution shifts under compression / quantisation; the planner's confidence-gated behaviours misfire.
- The sensor fails or a camera is occluded by mud; the model happily emits a box; the planner has no idea the camera is dead.
- A new model is faster; downstream has a per-frame-count assumption; subtle off-by-one bug in tracking.

The staff-altitude practice is to publish an **output contract** — a typed, versioned, schema-validated API with explicit fields for every property downstream might rely on: box corners, class, class-conditional confidence, uncertainty (predictive + epistemic where defined), object-id with tracking lineage, velocity, sensor-of-origin, sensor-status flags, clock timestamp, pipeline-latency breakdown. Chapter 07 is the depth; this chapter establishes the framing.

### 3. The three verticals share a stack but partition latency and regulation very differently

The same CV engineer can ship into all three verticals, but the **budgets and the audits are not the same**:

| Dimension | AV | Robotics | AR / XR |
|---|---|---|---|
| Camera / sensor rate | 10–30 Hz typical | 30–120 Hz typical | 60–120 Hz typical |
| Perception loop budget | ~100 ms end-to-end | 10–50 ms (manipulation faster) | motion-to-photon <20 ms is the user-facing budget |
| Sensor suite | Multi-camera + LiDAR + radar + IMU + GNSS + HD map | RGB-D + wrist cam + tactile + proprio | Cameras + IMU + ToF/structured-light depth + eye-tracker |
| Benchmark lineage | nuScenes / Waymo / KITTI / Argoverse 2 | Habitat / Isaac Lab / Open-X-Embodiment / RLBench | MediaPipe / Ego4D / AssemblyHands / HO-3D |
| Regulatory regime | ISO 26262 + ISO 21448 + UNECE R157 + NHTSA FMVSS + GB/T (China) | ISO 10218 + ISO/TS 15066 (collab robots) + domain-specific | Primarily user-safety + ergonomics; biometric regulation for eye/face (EU AI Act) |
| Primary failure mode | Collision | Mis-grasp / collision with environment | Motion sickness / mis-registration / privacy |

The staff-altitude pattern is to **pick the vertical first**, let the pick drive the dataset / simulator / benchmark / regulation choices, and keep the cross-vertical craft (BEV, SLAM, sim-to-real, calibration) general. The failure pattern is to build a "generic" perception library that fits neither L4 AV budgets nor XR latency budgets — in trying to cover both, it ships into neither.

### 4. Simulation is the training bed; real-world logs are the test bed; neither alone is sufficient

Every serious autonomous-systems program is simulation-heavy. The economics do not work otherwise: an L4 safety case requires scenario coverage across weather, time-of-day, actor behaviour, and rare edge cases that cost millions of road miles per rare event to encounter. Simulators ([Isaac Sim](https://developer.nvidia.com/isaac-sim), [CARLA](https://carla.org/), [Applied Intuition](https://www.appliedintuition.com/), Waymo's internal, Cruise's internal) generate those scenarios on demand. [Mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md) is the craft; chapter 04 of this module is the vertical-specific depth.

But simulation alone does not ship. The validation set is **real-world logs** — nuScenes / Waymo / in-house fleet data, re-played through the perception stack (see [Waymax](https://arxiv.org/abs/2310.08710)) and augmented with on-road log-replay regression testing. Reporting a simulator-only accuracy number and calling it done is how perception bugs ship to fleet. The staff-altitude practice is a three-way report at every major model change: sim performance, open-benchmark performance, and real-fleet-log performance — with the sim-to-real gap (chapter 04) explicitly tracked.

## The shipping artefacts the module produces

By the end of the module you will have authored (or sketched the contracts for):

- A **multi-sensor fusion recipe** — camera + LiDAR + radar on one of nuScenes / Waymo / KITTI / Argoverse 2, with the calibration / sync / fusion-stage decisions defended. (Exercise 01.)
- A **BEV + occupancy reference pipeline** — BEVFormer-style or BEVFusion-style, with the 3D detection / tracking / forecasting output schema wired through. (Exercise 02.)
- A **sim-to-real training recipe** — Isaac Sim / Habitat / CARLA, with the DR axes, mixed-batch ratio, and sim-to-real gap report. (Exercise 03.)
- An **AR / XR on-device perception pipeline** — hand + body pose on a headset-class SoC, within the motion-to-photon budget, with the mod-109 edge-deploy artefacts attached. (Exercise 04.)
- An **ISO 26262 + ISO 21448 + UNECE R157 + J3016 ML-engineering evidence slice** — the document bundle the CV team owns inside the organisation's safety case. (Exercise 05.)
- A **perception-output-contract specification** — the typed, versioned API published to autonomy / robotics-controls / XR-runtime, with uncertainty / staleness / lifecycle fields. (Exercise 06.)

## How this module sits in the track

- **Upstream**: [mod-102](../mod-102-deep-cv-architectures-and-pretraining/) for backbones; [mod-103](../mod-103-detection-segmentation-tracking-production/) for 2D detection / tracking primitives; [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) for multi-view geometry + point clouds + SLAM; [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) for sim stack + Datasheets; [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) for eval + robustness + model-card discipline; [mod-109](../mod-109-cv-model-compression-and-edge-deployment/) for Jetson / QNN / Snapdragon XR edge deploy.
- **Downstream**: [mod-111](../mod-111-cv-verticals-medical-geospatial-industrial/) for the non-autonomous verticals; [mod-112](../mod-112-staff-scope-cv-program-leadership/) for portfolio-level program leadership; [project-103](../../projects/project-103-end-to-end-vertical-perception-system/) option A is the AV-vertical composition of this module.
- **Peer handoffs**: planning / controls / behaviour-prediction → downstream autonomy / robotics-controls team; full safety-case authoring → dedicated FS-engineer track; embodied / agentic policy → `senior-agentic-ai-engineer`; deep kernel / plugin authoring → `ai-infra-performance`; fleet-side OTA / model-registry → `ai-infra-mlops`; benchmark statistical rigour → `model-evaluation-engineer`.

## Recommended reading before chapter 02

| Reference | Read for | Time |
|---|---|---|
| [SAE J3016 (2021, Levels of Driving Automation)](https://www.sae.org/standards/content/j3016_202104/) | The level vocabulary every AV conversation uses | 60 min |
| Caesar et al. — [nuScenes (CVPR 2020, arXiv:1903.11027)](https://arxiv.org/abs/1903.11027) | The reference AV multimodal dataset | 60 min |
| Sun et al. — [Waymo Open Dataset (CVPR 2020, arXiv:1912.04838)](https://arxiv.org/abs/1912.04838) | The large-scale AV dataset | 60 min |
| Li et al. — [BEVFormer (ECCV 2022, arXiv:2203.17270)](https://arxiv.org/abs/2203.17270) | The canonical BEV camera architecture | 60 min |
| Liu et al. — [BEVFusion (ICRA 2023, arXiv:2205.13542)](https://arxiv.org/abs/2205.13542) | The canonical camera-LiDAR BEV fusion | 60 min |
| [Isaac Sim documentation (overview)](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html) | The robotics-sim reference stack | 60 min |
| [UNECE Regulation No. 157 (ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) (skim) | The first international L3-oriented regulation | 60 min |
| [ISO 21448:2022 (SOTIF) overview](https://www.iso.org/standard/77490.html) | Safety-of-the-intended-functionality framing for ML | 45 min |
| [OpenXR specification (introduction sections)](https://registry.khronos.org/OpenXR/specs/1.1/html/xrspec.html) | The XR runtime standard | 45 min |

## Summary

- The CV engineer in an autonomous-systems org owns the **sensor-fusion architecture, the perception-output contract, and the ML-engineering evidence slice** of the regulatory package — not planning, not controls, not the safety case, not embodied agent policies.
- The module covers three verticals (AV, robotics, AR/XR) that share a craft (sensor fusion, BEV, SLAM, sim-to-real) but partition latency and regulation very differently.
- Four load-bearing ideas: **J3016 levels govern what "shipping" means**, **the perception output is a contract**, **budgets and audits differ sharply across AV / robotics / XR**, and **sim trains; real-world logs test — neither alone ships**.
- Deliverables: multi-sensor fusion recipe, BEV + occupancy pipeline, sim-to-real training recipe, AR/XR on-device perception pipeline, ISO 26262 + SOTIF + R157 + J3016 engineering slice, perception-output-contract specification.
- Next chapter: AV sensor fusion — the four datasets (nuScenes / Waymo / KITTI / Argoverse 2), calibration, time synchronisation, and the early-vs-mid-vs-late fusion taxonomy.
