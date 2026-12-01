# The Production Perception Stack, End to End

## Why this matters

If you cannot sketch the production perception stack from sensor to monitoring dashboard on a whiteboard in five minutes, you cannot lead the design discussion. The rest of this curriculum drills into each block — backbones (`mod-102`), task heads (`mod-103`), 3D (`mod-104`), VLMs (`mod-105`), generative (`mod-106`), data (`mod-107`), eval (`mod-108`), compression (`mod-109`), vertical deployments (`mod-110`, `mod-111`). This chapter is the shared map that every subsequent module hangs off.

The stack is also the artefact a staff-altitude CV Engineer is most often asked to defend: at architecture review, at onboarding, at an incident post-mortem, at the quarterly roadmap presentation, at the funder / board / safety-case readout. You will draw it hundreds of times.

## The block diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                       PRODUCTION PERCEPTION STACK                           │
└─────────────────────────────────────────────────────────────────────────────┘

[1] SENSOR ARRAY                       │ RGB | stereo | RGBD | LiDAR | radar | IMU
    (physical layer)                   │ GNSS | thermal | event camera (opt.)
                                       │
            ↓ raw frames + point clouds + ego-motion
                                       │
[2] CALIBRATION + SYNCHRONISATION      │ intrinsics + extrinsics + distortion
    (geometry + time)                  │ hardware trigger / PTP time sync
                                       │
            ↓ calibrated, time-aligned multi-modal bundle
                                       │
[3] PREPROCESSING + AUGMENTATION       │ decode | debayer | ISP | undistort
    (training + inference)             │ crop | resize | normalise | augment
                                       │                     (OpenCV, Kornia, DALI,
                                       │                      Albumentations)
                                       │
            ↓ tensors ready for the model
                                       │
[4] BACKBONE + TASK HEADS              │ CNN (ResNet / EfficientNet / ConvNeXt) or
    (deep learning core)               │ ViT / Swin / DINOv2 feature extractor
                                       │ + detection / segmentation / depth /
                                       │   keypoint / VLM / generative heads
                                       │
            ↓ raw head outputs (logits, masks, boxes, embeddings, features)
                                       │
[5] POST-PROCESSING + TRACKING + FUSION│ NMS | mask upsample | class filter
    (make outputs actionable)          │ tracker (SORT / ByteTrack / OC-SORT)
                                       │ BEV / occupancy / late-fusion module
                                       │
            ↓ perception messages conforming to the handoff contract
                                       │
[6] DEPLOYMENT (CLOUD + EDGE)          │ ONNX / TensorRT / Triton / DeepStream
    (serving surface)                  │ OpenVINO / Core ML + MLX / LiteRT
                                       │ Jetson / Qualcomm NPU / mobile DSP
                                       │
            ↓ live perception stream to downstream consumers
                                       │
[7] MONITORING + RETRAINING LOOP       │ drift + latency + slice metrics +
    (closed-loop operations)           │ corner-case capture → active-learning →
                                       │ relabel → retrain → canary → rollout
```

The arrow directions matter: data flows down, but feedback flows *up* (block 7 feeds block 3 and block 4 via dataset updates, and block 2 via recalibration triggers). Monitoring is not an afterthought — it is the control loop that keeps everything else from drifting.

## What each block is actually doing

### [1] Sensor array

The physical layer. See chapter 03 for details on the RGB / stereo / RGBD / LiDAR / radar / IMU mix, but the operating principle at this altitude is that **the sensor plan is a joint design with the perception plan**. Adding a surround-view camera adds detection surface but burns compute and latency; adding an IMU gives you ego-motion but requires a sensor-fusion kalman or VIO front-end; adding LiDAR gives you metric depth but forces calibration + synchronisation overhead.

### [2] Calibration + synchronisation

Per-sensor intrinsics (focal, principal point, distortion) and inter-sensor extrinsics (6-DoF rigid transforms) are the geometric glue that lets block 5 project a LiDAR point onto a camera image. Time alignment is the temporal glue. Both drift over the device's life, and both need a recalibration protocol — covered in chapter 03.

### [3] Preprocessing + augmentation

Two code paths, one shared contract. Training-time preprocessing adds augmentation (Albumentations, Kornia, torchvision transforms, NVIDIA DALI for GPU-side pipelines, diffusion-based synthetic augmentation at `mod-107`). Inference-time preprocessing must exactly match the normalisation and resize used at training time, or mAP will silently collapse. A staff-altitude failure mode is keeping these in two unrelated codebases and letting them drift.

### [4] Backbone + task heads

The deep-CV core. Covered in depth by `mod-102` (backbones + pretraining), `mod-103` (detection / segmentation / tracking heads), `mod-104` (3D heads), `mod-105` (VLMs), `mod-106` (generative). At staff altitude the role's output is a *defended choice* per deployment surface — not "we always use YOLO" but "for the wearable-XR surface we standardise on a MobileViT backbone with a lightweight anchor-free head because int8 latency on the Hexagon NPU is 12 ms within a 16 ms budget; for the cloud-AV offline-perception surface we standardise on DINOv2 features with a DETR-family head because we need higher recall at the cost of latency."

### [5] Post-processing + tracking + fusion

Raw head outputs are rarely what downstream consumers want. The post-processing block runs NMS, mask upsample, class filtering, confidence calibration, and (for multi-object pipelines) a temporal tracker that stitches detections across frames into stable IDs. For multi-sensor stacks this is also where **sensor fusion** happens — late fusion of per-sensor detections (easier to debug), mid fusion of BEV features (BEVFormer / BEVFusion, covered in `mod-110`), or early fusion of raw sensor tensors (highest capacity, hardest to debug).

The output of block 5 is the actual payload downstream autonomy / robotics / product teams consume. Chapter 04 pins down the schema.

### [6] Deployment (cloud + edge)

Two surfaces, usually both. Cloud serving uses Triton + TensorRT on NVIDIA GPUs (or equivalents), scales with request traffic, and tolerates larger models. Edge serving runs on-device — Jetson Orin / Thor for robotics and AV, Qualcomm Hexagon for mobile and XR, Apple Neural Engine via Core ML for iOS, LiteRT + MediaPipe for Android, OpenVINO for Intel-class industrial compute. `mod-109` is entirely about this block: what you compress (int8 / int4 / pruning / distillation), how you export (ONNX → engine), and what you measure (MLPerf Inference CV workloads for cross-vendor comparison).

### [7] Monitoring + retraining loop

The outer loop. Three signals are mandatory:

- **Latency + throughput** per model, per hardware target, per release.
- **Drift** — input drift (feature-distribution shift, visualised via FiftyOne), output drift (score / class-distribution shift), and performance drift (per-slice mAP / IoU vs a held-out reference set).
- **Corner-case capture** — triggered by low confidence, by shadow-model disagreement, or by downstream-team flags. Captured frames go into active-learning queues (BALD, CORESET), get relabelled, and feed the next retrain.

`mod-107` covers the data-engineering side of this loop; `mod-108` covers the eval + model-card side. The important point here is that the loop *exists* and has a named owner.

## Reference implementations you should know

Working CV engineers will recognise the stack in these open stacks. Study them as reference architectures:

- **[NVIDIA DeepStream](https://developer.nvidia.com/deepstream-sdk)** — full edge-perception stack (ingest → preprocess → infer → tracker → analytics) on Jetson, with reference pipelines that map 1:1 to blocks 1–6 above.
- **[MMDetection](https://mmdetection.readthedocs.io/) / [MMSegmentation](https://mmsegmentation.readthedocs.io/) / [MMTracking](https://mmtracking.readthedocs.io/)** — covers blocks 3–5 for detection / segmentation / tracking at research-codebase depth.
- **[Detectron2](https://detectron2.readthedocs.io/)** — Meta's reference detector framework; same block 3–5 scope.
- **[Ultralytics](https://docs.ultralytics.com/)** — thin production pipeline around YOLO v8–v11; shows blocks 3–6 compressed into a single CLI.
- **[Autoware](https://autoware.org/)** — open AV perception + planning stack (ROS 2); shows blocks 1–5 wired to downstream planning.
- **[CARLA](https://carla.readthedocs.io/)** — AV simulator; useful for block 1 (sensor stubs) and block 7 (closed-loop evaluation).

## The staff-altitude call: *which* block to insist on

A level-30 engineer will tune block 4 (model) because that is what they have the most training on. A staff-altitude CV Engineer is often most valuable by insisting the team invest in the block the team wants to skip:

- **Block 2 (calibration)** — because calibration drift is invisible until it is catastrophic.
- **Block 3 (preprocessing contract)** — because train/inference skew is the quietest and most expensive bug class.
- **Block 5 (post-processing + handoff contract)** — because tracker ID switches and schema changes break downstream planners, and the planner team cannot fix them.
- **Block 7 (monitoring + retraining)** — because deploy-and-forget is the failure mode that costs post-launch headcount quarters later.

A good review question: "If we cut 30% of the perception budget this quarter, which block do we cut, and what does that cost us in six months?" The level-30 answer is "cut monitoring." The staff-altitude answer is "we don't."

## Summary

- The production perception stack has seven blocks: sensor array, calibration + sync, preprocessing + augmentation, backbone + task heads, post-processing + tracking + fusion, deployment (cloud + edge), and monitoring + retraining.
- Data flows down; feedback flows up. The monitoring loop is a first-class component, not a dashboard afterthought.
- Each block has a public reference implementation (DeepStream, MM-family, Detectron2, Ultralytics, Autoware, CARLA). Studying them is part of the role.
- The staff-altitude contribution is often insisting on the unglamorous block — calibration, preprocessing contract, post-processing schema, monitoring — that lower altitudes would skip.
- Exercise 02 asks you to draw this diagram for a chosen deployment scenario and defend one block-level trade-off in writing.
