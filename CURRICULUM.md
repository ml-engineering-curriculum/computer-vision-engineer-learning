# Computer Vision Engineer Curriculum

<!-- aicg:orientation:start -->
> **Start here:** [Module 00: Your Relationship to the Model](lessons/00-your-relationship-to-the-model/README.md). Where this role sits relative to the model, what it owns, and who it works with across the sibling curricula.
<!-- aicg:orientation:end -->

**Role level:** 40 (staff-altitude deep specialist — ML Engineering family)
**Planned scope:** 12 modules + 3 projects, 346 hours (196h modules + 150h projects)
**Source of truth:** [`.aicg/curriculum-plan.json`](.aicg/curriculum-plan.json)

## Overview

The Computer Vision Engineer at level 40 is the staff-altitude deep CV specialist in the ML Engineering family. The role is hired across autonomous vehicles, robotics, AR/VR/XR, defense / geospatial, medical imaging, and industrial / retail / security CV — and across every vertical it owns the same shape of work: the perception-stack architecture, the deep-CV backbone and task-head choice, detection / segmentation / tracking / 3D / VLM / generative-vision engineering at production rigour, CV data engineering at portfolio scope, CV evaluation and robustness at product-launch standard, model compression and edge deployment, and the staff-scope CV program leadership that coordinates the peer tracks the organisation depends on.

Postings for this packet were deferred — see [`JOB_REQUIREMENTS.md`](JOB_REQUIREMENTS.md) `Status` section. The first autonomous `aicg org research` cycle will populate the posting evidence and either confirm the module topology or propose adjustments via `.aicg/curriculum-plan-delta.json`.

## Ownership Rule

Assign primary coverage to the lowest-level role that genuinely requires the skill. Higher-level tracks link to that owner unless additional depth, architectural context, or leadership scope is required. This role defers:

- **Down** to [`senior-ml-engineer-learning`](../senior-ml-engineer-learning) (level 30) for single-team ML engineering, to [`ml-engineer-learning`](../ml-engineer-learning) (level 20) for ML / PyTorch fundamentals, to [`ai-infra-junior-engineer-learning`](../ai-infra-junior-engineer-learning) (level 10) for engineering-craft prerequisites.
- **Sideways at lower level** to [`training-pipeline-engineer-learning`](../training-pipeline-engineer-learning) (peer, level 25) for distributed-training platform engineering; to [`ai-infra-performance-learning`](../ai-infra-performance-learning) (peer, level 30) for deep CUDA-kernel / fused-op / TensorRT-plugin depth; to [`fine-tuning-engineer-learning`](../fine-tuning-engineer-learning) (peer, level 30) for the generative-vision post-training stack; to [`model-evaluation-engineer-learning`](../model-evaluation-engineer-learning) (peer, level 30) for benchmark / statistical / calibration methodology; to [`ai-eval-engineer-learning`](../ai-eval-engineer-learning) (peer, level 30) for the application-layer VLM / agentic-vision evaluation harness; to [`nlp-engineer-learning`](../nlp-engineer-learning) (peer, level 30) for the language side of the VLM contract.
- **Sideways at same level** to [`staff-ml-engineer-learning`](../staff-ml-engineer-learning) (level 40, generalist ladder counterpart); to [`senior-agentic-ai-engineer-learning`](../senior-agentic-ai-engineer-learning) (level 40, agentic systems); to [`ai-infra-senior-architect-learning`](../ai-infra-senior-architect-learning) (level 40, infra architecture); to [`ai-infra-team-lead-learning`](../ai-infra-team-lead-learning) (level 40, engineering-manager path).
- **Sideways to governance / security** to [`ai-risk-engineer-learning`](../ai-risk-engineer-learning) (peer, level 25) for the engineering craft of AI risk and to [`ai-infra-security-learning`](../ai-infra-security-learning) (level 35) for deep ML/AI security at platform scale.
- **Up** to [`principal-ml-engineer-learning`](../principal-ml-engineer-learning) (level 50) for org- and industry-wide ML technical direction.
- **Out of scope** to robotics-controls / motion-planning (this role ships the perception layer; downstream controls sits with a `robotics-controls-engineer` track if ever bootstrapped) and to safety-certification leadership (full ISO 26262 functional-safety-practitioner work and full FDA 510(k) / PMA submission authoring — this role authors the ML-engineering slice of the evidence but does not lead the certification program).

## Module Plan

| Module | Title | Hours | Status |
|---|---|---|---|
| [mod-101](lessons/mod-101-cv-role-and-perception-stack-architecture) | The Computer Vision Engineer Role and the Perception-Stack Architecture at Staff Altitude | 10 | planned |
| [mod-102](lessons/mod-102-deep-cv-architectures-and-pretraining) | Deep CV Architectures and Pretraining at Production Scale | 18 | planned |
| [mod-103](lessons/mod-103-detection-segmentation-tracking-production) | Detection, Segmentation, and Multi-Object Tracking at Production Scale | 20 | planned |
| [mod-104](lessons/mod-104-3d-vision-nerf-and-gaussian-splatting) | 3D Vision — Depth, Point Clouds, NeRF, 3D Gaussian Splatting, and SLAM | 22 | planned |
| [mod-105](lessons/mod-105-vision-language-and-multimodal-models) | Vision-Language and Multimodal Foundation Models | 18 | planned |
| [mod-106](lessons/mod-106-generative-vision-and-diffusion) | Generative Vision — Diffusion, Controllable Synthesis, and Video | 16 | planned |
| [mod-107](lessons/mod-107-cv-data-engineering-and-synthetic-data) | CV Data Engineering, Active Learning, and Synthetic Data at Portfolio Scope | 14 | planned |
| [mod-108](lessons/mod-108-cv-evaluation-robustness-and-safety) | CV Evaluation, Robustness, and Safety at Product-Launch Rigour | 16 | planned |
| [mod-109](lessons/mod-109-cv-model-compression-and-edge-deployment) | Model Compression and Edge Deployment for CV | 18 | planned |
| [mod-110](lessons/mod-110-perception-for-autonomous-systems) | Perception for Autonomous Systems — AV, Robotics, AR-VR | 18 | planned |
| [mod-111](lessons/mod-111-cv-verticals-medical-geospatial-industrial) | CV Verticals — Medical Imaging, Geospatial / Remote Sensing, Industrial / Retail / Security | 14 | planned |
| [mod-112](lessons/mod-112-staff-scope-cv-program-leadership) | Staff-Scope CV Program Leadership and Communication | 12 | planned |
| | **Total module hours** | **196** | |

## Project Plan

| Project | Title | Hours | Status |
|---|---|---|---|
| [project-101](projects/project-101-production-perception-stack) | Production Perception Stack — Detection / Segmentation / Tracking + Edge Deploy | 50 | planned |
| [project-102](projects/project-102-multimodal-vlm-application) | Multimodal VLM Application with Fine-Tune, Evaluation, and Controllable Generation | 40 | planned |
| [project-103](projects/project-103-end-to-end-vertical-perception-system) | End-to-End Vertical Perception System for One Regulated Domain | 60 | planned |
| | **Total project hours** | **150** | |

## Per-module summaries

### [mod-101 — The Computer Vision Engineer Role and the Perception-Stack Architecture at Staff Altitude](lessons/mod-101-cv-role-and-perception-stack-architecture) (10h)

Positions the role on the level ladder, diagrams the production perception stack end-to-end (sensor array → calibration → preprocessing → backbone + task heads → post-processing + tracking + fusion → deployment → monitoring + retraining), and names the hand-off contracts to downstream autonomy / robotics / product / platform teams. Cites Szeliski (2nd ed., 2022) and Forsyth & Ponce as the shared classical-CV vocabulary this role stays fluent in across industries. Sets the paper-reading cadence that mod-112 operationalises.

### [mod-102 — Deep CV Architectures and Pretraining at Production Scale](lessons/mod-102-deep-cv-architectures-and-pretraining) (18h)

Compares CNN (ResNet, EfficientNet, ConvNeXt) and transformer (ViT, Swin, MaxViT, DeiT) backbones; defends the staff-level choice per deployment surface. Authors a self-supervised pretraining plan (DINOv2, MAE, SimCLR / MoCo / BYOL) and the transfer-learning standard adopted across the organisation. Uses `timm`, PyTorch Vision, and Hugging Face Transformers as the shipping references. Hands off distributed-training platform engineering to `training-pipeline-engineer` (peer, level 25) and GPU-kernel depth to `ai-infra-performance` (peer, level 30).

### [mod-103 — Detection, Segmentation, and Multi-Object Tracking at Production Scale](lessons/mod-103-detection-segmentation-tracking-production) (20h)

Covers one-stage detectors (YOLO v8-v11), two-stage detectors (Faster R-CNN), set-prediction detectors (DETR / Deformable DETR / DINO-DETR); semantic / instance / panoptic segmentation with Mask R-CNN, Mask2Former, and SAM / SAM 2; multi-object tracking with SORT / DeepSORT / ByteTrack / OC-SORT; open-vocabulary detection with Grounding DINO + OWL-ViT; evaluation on COCO, ADE20K, LVIS, Open Images V7. Uses Detectron2, MMDetection, MMSegmentation, MMTracking, and Ultralytics as the shipping frameworks.

### [mod-104 — 3D Vision — Depth, Point Clouds, NeRF, 3D Gaussian Splatting, and SLAM](lessons/mod-104-3d-vision-nerf-and-gaussian-splatting) (22h)

Reads Hartley & Zisserman at engineer depth (multi-view geometry, calibration, triangulation, bundle adjustment). Ships monocular / stereo / multi-view depth + optical flow (RAFT); SfM with COLMAP; visual-inertial SLAM with ORB-SLAM3; point-cloud deep learning (PointNet / PointNet++ / Point Transformer V3); NeRF (Instant-NGP + nerfstudio) and 3D Gaussian Splatting (gsplat) with a defended choice between them. Deep robotics-controls depth is linked out.

### [mod-105 — Vision-Language and Multimodal Foundation Models](lessons/mod-105-vision-language-and-multimodal-models) (18h)

CLIP + SigLIP embedder standardisation; comparison of instruction-tuned VLM families (BLIP-2, Flamingo, LLaVA / LLaVA-NeXT, InternVL, Qwen-VL / Qwen2-VL, PaliGemma, CogVLM); a VLM fine-tune (visual-instruction tune, projector / full-param / LoRA) with deep post-training depth handed off to `fine-tuning-engineer` (peer, level 30); open-vocabulary detection by bridging a VLM with Grounding DINO / OWL-ViT; VLM evaluation on MMMU, MMBench, MME, POPE, SEED-Bench. App-layer VLM eval handed off to `ai-eval-engineer` (peer, level 30); language-side depth to `nlp-engineer` (peer, level 30); VLM-as-tool for agents to `senior-agentic-ai-engineer` (peer, level 40).

### [mod-106 — Generative Vision — Diffusion, Controllable Synthesis, and Video](lessons/mod-106-generative-vision-and-diffusion) (16h)

DDPM / DDIM / scheduler families / CFG; latent-diffusion backbones (Stable Diffusion 1.5 / 2.1 / SDXL / SD3, FLUX.1); controllable generation (ControlNet, T2I-Adapter, IP-Adapter, InstantID, inpainting); few-step distillation (LCM, SDXL Turbo); video diffusion at working depth (Stable Video Diffusion, CogVideoX, Wan, public SORA refs). Evaluation with FID / KID (torch-fidelity + clean-fid), CLIPScore, DreamSim, VBench, HPSv2 / ImageReward. Hugging Face Diffusers as the shipping reference library.

### [mod-107 — CV Data Engineering, Active Learning, and Synthetic Data at Portfolio Scope](lessons/mod-107-cv-data-engineering-and-synthetic-data) (14h)

Labelling program (Label Studio / CVAT / Scale Nucleus / Roboflow), ontology governance, inter-rater agreement, adjudication; active-learning loop (BALD, CORESET, Learning Loss); augmentation with Albumentations + DALI + diffusion-based generative augmentation; synthetic-data program (Isaac Sim / Omniverse / CARLA / Applied Intuition for autonomy; diffusion-based for long-tail); dataset versioning (DVC + FiftyOne); datasheets-for-datasets slice for every production dataset. Pipeline infrastructure handed off to `ai-infra-ml-platform` + `ai-infra-mlops` (peers).

### [mod-108 — CV Evaluation, Robustness, and Safety at Product-Launch Rigour](lessons/mod-108-cv-evaluation-robustness-and-safety) (16h)

Evaluation plan (mAP / IoU ranges, panoptic quality, HOTA / MOTA, FID / KID / CLIPScore / HPSv2 / VBench, MMMU / MMBench / POPE) with bootstrap CIs and per-slice breakdowns; robustness suite (ImageNet-C, ImageNet-A / R, WILDS, RobustBench, Foolbox + ART grounded in NIST AI 100-2 + MITRE ATLAS); demographic / fairness audit (NIST FRVT methodology); CV model-card + dataset-card template. Deep statistical-methodology depth handed off to `model-evaluation-engineer` (peer, level 30); risk-register packaging to `ai-risk-engineer` (peer, level 25).

### [mod-109 — Model Compression and Edge Deployment for CV](lessons/mod-109-cv-model-compression-and-edge-deployment) (18h)

Quantization (FP16 / BF16 / int8 / int4 with GPTQ / AWQ / SmoothQuant / torchao / NNCF), pruning, distillation (MobileSAM / FastSAM, DeiT distillation, LCM for diffusion); deployment stacks — ONNX + ONNX Runtime; TensorRT + Triton + Torch-TensorRT + DeepStream for NVIDIA; OpenVINO for Intel; Core ML + MLX for Apple; LiteRT + MediaPipe for cross-mobile; Qualcomm AI Hub / QNN SDK + Hexagon NPU; Jetson Orin / Thor for edge. MLPerf Inference CV workloads for cross-vendor comparison. Deep CUDA-kernel / fused-op / TensorRT-plugin authoring handed off to `ai-infra-performance` (peer, level 30).

### [mod-110 — Perception for Autonomous Systems — AV, Robotics, AR-VR](lessons/mod-110-perception-for-autonomous-systems) (18h)

AV multi-camera + LiDAR + radar fusion (nuScenes / Waymo Open / KITTI / Argoverse 2); BEV + occupancy prediction (BEVFormer / BEVFusion); robotics perception in Isaac Sim + Habitat + CARLA with sim-to-real transfer; AR / XR CV (hand / eye / body-pose tracking, SLAM-on-device at XR latency, foveated rendering); AV ML-engineering slice of ISO 26262 + ISO 21448 SOTIF + UNECE WP.29 R157 ALKS + SAE J3016. Full functional-safety-practitioner work linked out.

### [mod-111 — CV Verticals — Medical Imaging, Geospatial / Remote Sensing, Industrial / Retail / Security](lessons/mod-111-cv-verticals-medical-geospatial-industrial) (14h)

Medical imaging (DICOM, MONAI, nnU-Net, FDA SaMD + GMLP + PCCP ML-engineering evidence slice); geospatial / remote sensing (Sentinel-2 / Landsat / Maxar / Planet, change detection, super-resolution, SAMGEO); industrial / retail / security CV (face recognition with NIST FRVT reporting, person re-ID, anomaly detection with PatchCore / PaDiM); biometric regulation (EU AI Act Annex III + Articles 5, 6). Full regulatory-affairs leadership linked out.

### [mod-112 — Staff-Scope CV Program Leadership and Communication](lessons/mod-112-staff-scope-cv-program-leadership) (12h)

Multi-team CV roadmap + build-vs-adopt call across CV platforms (labelling, synthetic data, experiment tracking, model registry, inference serving, monitoring); CVPR / ICCV / ECCV / NeurIPS / ICLR paper-reading cadence; cross-audience briefing (product / infra / safety / regulator / executive); portfolio-scope CV model-risk register (with Weights & Biases / MLflow / Arize Phoenix / Fiddler / Evidently); mentorship of L25-L30 CV engineers + CV-engineer promotion rubric. Org- and industry-wide direction handed up to `principal-ml-engineer` (level 50); engineering-manager path handed sideways to `ai-infra-team-lead` (peer, level 40); generalist staff-ML scope coordinated with `staff-ml-engineer` (peer, level 40).

## Per-project summaries

### [project-101 — Production Perception Stack — Detection / Segmentation / Tracking + Edge Deploy](projects/project-101-production-perception-stack) (50h)

Integrates mod-102, mod-103, mod-107, mod-108, and mod-109. Pick a concrete perception use-case (drone / robot indoor nav, retail shopper tracking, industrial defect detection, wildlife monitoring, security analytics). Author dataset + synthetic-data program slice, backbone + task-head architecture, evaluation plan + robustness suite + model card, and compression + edge-deploy for one target (Jetson Orin Nano, OpenVINO on Intel NUC, Core ML on iPhone, or LiteRT on Pixel). Deliverable: a `/perception-stack/` folder with training code, evaluation report (with bootstrap CIs, per-slice tables, corruption + adversarial deltas), export artefacts, a demo app that runs inference on the target device, and routed handoffs to peer tracks.

### [project-102 — Multimodal VLM Application with Fine-Tune, Evaluation, and Controllable Generation](projects/project-102-multimodal-vlm-application) (40h)

Integrates mod-105, mod-106, mod-108, and mod-109. Pick one VLM-powered application (document understanding + extraction, visual Q&A, VLM image moderation with controllable-generation-based synthetic positive-rate testing, VLM grounding for an agentic workflow). Ship an open-VLM fine-tune (LLaVA-NeXT / Qwen2-VL / InternVL) + a controllable-generation pipeline (ControlNet + SDXL / Flux + LCM) that produces counterfactual images round-tripping into the eval set. Evaluate on MMMU + MMBench + POPE + task-specific. Compress the VLM + diffusion pipeline for one deployment target. Deep post-training depth handed off to `fine-tuning-engineer` (peer, level 30).

### [project-103 — End-to-End Vertical Perception System for One Regulated Domain](projects/project-103-end-to-end-vertical-perception-system) (60h)

Integrates mod-101, mod-102 or 104, mod-103, mod-107, mod-108, mod-109, mod-110 or 111, and mod-112. Pick one regulated vertical: (A) AV perception on nuScenes / Waymo with ISO 26262 + ISO 21448 + UNECE R157 ML-engineering evidence slice; (B) Medical 3D segmentation on BraTS / KiTS / BTCV with MONAI + nnU-Net + FDA SaMD + GMLP + PCCP evidence slice; (C) AR / XR on-device perception at XR latency budgets with edge-deploy evidence slice. Compose the full staff-altitude package — perception-stack architecture, backbone + task-head, dataset + synthetic-data program, eval + robustness + model card + residual-risk, deployment target, vertical-regulatory evidence package, and staff-scope program framing (cadence, roadmap position, audit-ready briefing pack, portfolio-scope risk-register entry, mentorship note). Deliverable: a `/vertical-perception-package/` folder with all artefacts, a two-page executive summary the sponsoring VP can sign, and a delegation contract routing follow-ups to the right peer / higher-level / vertical owners.
