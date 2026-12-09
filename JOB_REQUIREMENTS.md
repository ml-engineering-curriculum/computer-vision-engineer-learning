# Job Requirements — Computer Vision Engineer

**Role level:** 40 (staff-altitude deep specialist — ML Engineering family)
**Track:** `computer-vision-engineer-learning`
**Research window:** 2026-09-10 → 2026-12-09 (last 90 days)
**Today:** 2026-12-09
**Live postings sampled this cycle:** 28 (23 strictly in-window + 5 slightly outside but actively open)

This file documents the requirements catalog for the Computer Vision Engineer curriculum. Raw normalised data lives in [`.aicg/job-requirements.json`](.aicg/job-requirements.json); the planned curriculum lives in [`.aicg/curriculum-plan.json`](.aicg/curriculum-plan.json); the strictly-additive proposed delta lives in [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json).

## Status — first live-posting cycle

The 2026-12 cycle is the first autonomous research pass with `WebSearch` + `WebFetch` enabled. It replaces the 2026-11 bootstrap packet that grounded every theme on canonical public references without live-posting evidence.

- **Postings sampled:** 28.
- **Strictly in-window (>= 2026-09-10):** 23.
- **Slightly outside the 90-day window but still actively open on the employer careers page:** 5 (Waymo Staff MLE VLM 2026-07-23, Planet Labs Senior ML 2026-08-29, Catapult Principal CV 2026-08-04, OpenAI SWE API Multimodal 2026-08-01, Black Forest Labs MTS 2026-08-29). Flagged with `window_flag` in [`.aicg/job-requirements.json`](.aicg/job-requirements.json).
- **Seniority split:** 14 `level_40_ic_strict` (Staff / Principal / Senior-Staff / Lead / MTS / Tech-Lead), 13 `senior_or_above_supplementary` (Senior IC with staff-scope responsibilities cited), 1 `research_scientist_supplementary` (Google DeepMind Research Scientist with engineering scope).
- **Vertical coverage:** AV (5), robotics (5), defense perception (3), AR/VR/XR (4), frontier lab / foundation models (4), medical imaging (2), geospatial (2), industrial/retail/security/sports/agri (5). Secondary pass next cycle should retry Apple Vision Products Group, Apple Machine Intelligence, Microsoft Mixed Reality, Anthropic vision safety, Magic Leap, and Tesla Autopilot Staff CV — all failed to render a current Staff+ CV posting through the standard ATS fan-out this cycle.
- **Outcome:** Every requirement theme that clears the continuity-bias bar (>=30% frequency AND >=3 postings) is already owned by one of `mod-101..mod-112` at the correct depth. Zero net-new modules, exercises, or projects are justified. See [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json) for the empty-delta rationale.

## Methodology

1. Fanned out WebSearch queries against the title variants and employer clusters catalogued in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `research_status.needs_research_note` from the previous cycle, split into four parallel sub-tasks (AV + robotics; AR/VR + frontier labs + VFM startups; medical + geospatial + defense; industrial + retail + security + sports + agri).
2. For every hit, `WebFetch` the posting page and captured the employer, title, URL, posting date, location, seniority bucket (`level_40_ic_strict` | `senior_or_above_supplementary` | `research_scientist_supplementary`), published salary range verbatim, and 3-8 verbatim required-qualification bullets plus 0-6 verbatim preferred-qualification bullets.
3. Tagged each posting with structured `theme_tags` for frequency scoring.
4. Scored each of the 12 pre-existing requirement themes against the 28-posting sample, converting the `needs-research` sentinel into a real decimal frequency plus n/denominator.
5. Applied the **ownership rule** and the **continuity bias** (default to no change; only propose net-new content on >=3 postings, >=30% frequency, and no existing module can be extended).
6. Routed every requirement to the existing `mod-101..mod-112` or to a peer / higher-level track per the role hierarchy. No requirement in this cycle's sample met the net-new bar.

## Requirement themes — scored against n=28

| # | Theme | Freq | n/N | Owner role | Coverage | Status |
|---|---|---|---|---|---|---|
| 1 | Positioning the Computer Vision Engineer at staff altitude — perception stack architecture across camera / LiDAR / radar / RGBD / multi-view pipelines + data / train / eval / deploy contracts across teams | 0.50 | 14/28 | `computer-vision-engineer` (this) | [`mod-101-cv-role-and-perception-stack-architecture`](lessons/mod-101-cv-role-and-perception-stack-architecture) | covered |
| 2 | Deep CV backbones at production scale — ResNet / EfficientNet / ConvNeXt CNN families; ViT / Swin / MaxViT / DeiT transformers; DINO / DINOv2 / MAE / SimCLR / MoCo self-supervised pretraining | 0.54 | 15/28 | `computer-vision-engineer` | [`mod-102-deep-cv-architectures-and-pretraining`](lessons/mod-102-deep-cv-architectures-and-pretraining) | covered |
| 3 | Detection, segmentation (instance / semantic / panoptic), multi-object tracking, keypoint / pose — YOLO, DETR, Mask R-CNN / Mask2Former, SAM / SAM 2, Grounding DINO / OWL-ViT; Detectron2 / MMDetection / MMSegmentation / MMTracking / Ultralytics | 0.64 | 18/28 | `computer-vision-engineer` | [`mod-103-detection-segmentation-tracking-production`](lessons/mod-103-detection-segmentation-tracking-production) | covered |
| 4 | 3D vision — monocular / stereo / multi-view depth, point-cloud deep learning (PointNet / PointNet++ / Point Transformer V3), NeRF + Instant-NGP, 3D Gaussian Splatting, SfM / MVS (COLMAP), SLAM (ORB-SLAM3), sensor calibration | 0.57 | 16/28 | `computer-vision-engineer` | [`mod-104-3d-vision-nerf-and-gaussian-splatting`](lessons/mod-104-3d-vision-nerf-and-gaussian-splatting) | covered |
| 5 | Vision-language and multimodal foundation models — CLIP / SigLIP contrastive, BLIP-2 / Flamingo / LLaVA / InternVL / Qwen-VL / PaliGemma / CogVLM instruction-tuned VLMs, open-vocabulary detection, VLM fine-tuning | 0.25 | 7/28 | `computer-vision-engineer` | [`mod-105-vision-language-and-multimodal-models`](lessons/mod-105-vision-language-and-multimodal-models) | below 30% but strategic; retain |
| 6 | Generative vision — latent diffusion (SD / SDXL / Flux), flow-matching, controllable generation (ControlNet / IP-Adapter), few-step distillation (LCM), video diffusion (SVD / CogVideoX / Wan / SORA refs), 3D / avatar generation, GAN baselines (StyleGAN) | 0.14 | 4/28 | `computer-vision-engineer` | [`mod-106-generative-vision-and-diffusion`](lessons/mod-106-generative-vision-and-diffusion) | below 30% but strategic; retain |
| 7 | CV data engineering at portfolio scope — labelling platforms (Label Studio / CVAT / Scale / Roboflow), active-learning + hard-negative-mining, synthetic-data generation (Omniverse / Isaac Sim / CARLA / diffusion-based), dataset versioning (DVC / FiftyOne), fairness and demographic audit, datasheets | 0.54 | 15/28 | `computer-vision-engineer` | [`mod-107-cv-data-engineering-and-synthetic-data`](lessons/mod-107-cv-data-engineering-and-synthetic-data) | covered |
| 8 | CV evaluation and robustness at product-launch rigour — mAP / IoU / panoptic / HOTA / MOTA / FID / CLIPScore / VBench / MMMU; common-corruption (ImageNet-C), distribution shift (ImageNet-A/R, WILDS), adversarial (RobustBench, Foolbox, ART), demographic (NIST FRVT), model cards | 0.46 | 13/28 | `computer-vision-engineer` | [`mod-108-cv-evaluation-robustness-and-safety`](lessons/mod-108-cv-evaluation-robustness-and-safety) | covered |
| 9 | Model compression and edge deployment for CV — int8 / int4 PTQ (GPTQ / AWQ / SmoothQuant / torchao / NNCF), pruning, distillation (MobileSAM / FastSAM), LCM-style diffusion distillation; ONNX / TensorRT + Triton / DeepStream / OpenVINO / Core ML + MLX / LiteRT / Qualcomm AI Hub / Jetson | 0.57 | 16/28 | `computer-vision-engineer` | [`mod-109-cv-model-compression-and-edge-deployment`](lessons/mod-109-cv-model-compression-and-edge-deployment) | covered |
| 10 | Perception for autonomous systems — AV multi-camera + LiDAR + radar fusion (nuScenes / Waymo / KITTI / Argoverse 2), BEV + occupancy, visual-inertial odometry, SLAM, AR/XR sensor pipelines, robotics perception in Isaac Sim / Habitat / CARLA; ISO 26262 / ISO 21448 SOTIF / UNECE R157 / SAE J3016 | 0.50 | 14/28 | `computer-vision-engineer` | [`mod-110-perception-for-autonomous-systems`](lessons/mod-110-perception-for-autonomous-systems) | covered |
| 11 | CV verticals — medical imaging (DICOM, MONAI, nnU-Net, FDA SaMD + GMLP + PCCP), geospatial / remote sensing (Sentinel / Landsat / Maxar / Planet, change detection, super-resolution, SAR / EO / OPIR), industrial / retail / security CV (face recognition with FRVT, person re-ID, anomaly detection, EU AI Act Annex III / Articles 5, 6) | 0.46 | 13/28 | `computer-vision-engineer` | [`mod-111-cv-verticals-medical-geospatial-industrial`](lessons/mod-111-cv-verticals-medical-geospatial-industrial) | covered |
| 12 | Staff-scope CV program leadership — multi-team CV roadmap, build-vs-adopt call on CV platforms, CVPR / ICCV / ECCV / NeurIPS currency, cross-audience briefing (product / infra / safety / regulator), portfolio-scope CV model-risk register, mentorship of L25-L30 CV engineers | 0.46 | 13/28 | `computer-vision-engineer` | [`mod-112-staff-scope-cv-program-leadership`](lessons/mod-112-staff-scope-cv-program-leadership) | covered |
| 13 | Python / PyTorch / NumPy / OpenCV / pandas fluency | 0.96 | 27/28 (prereq) | `ml-engineer` (level 20) | Listed in [`PREREQUISITES.md`](PREREQUISITES.md); not re-taught | prerequisite |
| 14 | Single-team ML engineering — training loop, model packaging, experiment loop, one-model reliability, A/B | 0.86 | 24/28 (prereq) | `senior-ml-engineer` (level 30) | Listed in [`PREREQUISITES.md`](PREREQUISITES.md); not re-taught | prerequisite |
| 15 | Distributed-training platform engineering (FSDP / DeepSpeed / Megatron / TorchTitan / cluster orchestration) | 0.18 | 5/28 (peer) | `training-pipeline-engineer` (level 25) | CV training-job contract authored in mod-102 and mod-105; platform peer-consumed | peer-consumed |
| 16 | Deep GPU-kernel / fused-op / CUDA-graph / TensorRT-plugin optimisation beyond mod-109 working depth | 0.14 | 4/28 (peer) | `ai-infra-performance` (level 30) | Working depth in mod-109; deep depth linked out | peer-consumed |
| 17 | Deep post-training stack for VLMs and generative CV (SFT / PEFT / LoRA / RLHF / DPO on diffusion and VLM) | 0.21 | 6/28 (peer) | `fine-tuning-engineer` (level 30) | Architectural judgement in mod-105 + mod-106; deep post-training linked out | peer-consumed |
| 18 | Application-layer VLM / agent evaluation engineering (traces, judges, eval-gated CI/CD, online eval) | 0.04 | 1/28 (peer) | `ai-eval-engineer` (level 30) | Hand-off in mod-105 + mod-108; depth linked out | peer-consumed |
| 19 | Engineering craft of AI risk — red-team / adversarial-ML / fairness / privacy / guardrails — for CV systems | 0.11 | 3/28 (peer) | `ai-risk-engineer` (level 25) | CV-specific robustness + demographic audit in mod-108; deep governance linked out | peer-consumed |
| 20 | Org- and industry-wide ML technical direction, multi-year CV platform strategy, board-level framing | 0.07 | 2/28 (next-up) | `principal-ml-engineer` (level 50) | Linked out | higher-level |

## Emerging themes — below curriculum threshold this cycle

Each is scored against the n=28 sample. All are below the 30% / 3-posting threshold for net-new content; none trigger a plan-delta item. Full detail lives in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `emerging_themes_below_threshold`.

| # | Emerging theme | Freq | n/N | Current coverage | Recommendation |
|---|---|---|---|---|---|
| E1 | World models for autonomous driving / robotics (Wayve GAIA, Tesla training-time world models, V-JEPA line) | 0.00 | 0/28 | Partially addressed via mod-104 + mod-106 + mod-112 paper-reading cadence | Watch — zero explicit requirements this cycle |
| E2 | Scene-graph generation / visual reasoning benchmarks (GQA, VSR, Winoground, EgoSchema) | 0.00 | 0/28 | Covered by mod-105 VLM benchmarks | Watch — informational |
| E3 | CV-as-tool for agent frameworks (GUI-grounding VLMs, screen understanding — ShowUI, CogAgent, WebVoyager, Claude Computer Use) | 0.00 | 0/28 | Hand-off from mod-105 into `senior-agentic-ai-engineer` (level 40 peer) | Watch |
| E4 | AR/VR-specific CV (hand tracking, eye tracking, foveated rendering, SLAM-on-device, body-pose at XR latency budgets) | 0.18 | 5/28 | Covered by mod-110 AR/VR slice + mod-104 NeRF/3DGS | Watch; extend mod-110 with an XR-specific exercise next cycle if threshold crossed |
| E5 | VLM-as-a-service infrastructure (hosted inference, VLM caching / KV-share, image preprocessing at inference time) as CV-flavoured LLMOps | 0.04 | 1/28 | Partially covered by mod-109 | Watch for 'CV ML Infra Engineer' as a distinct title |
| E6 | Vision Foundation Models framed as a distinct hiring surface (Shield AI 'vision or multimodal foundation models', Waymo VLM foundation-models track, Planet geospatial FMs, BFL image/video generation FMs) | 0.18 | 5/28 | Already covered across mod-102 + mod-105 + mod-106 | Watch; if 'Vision Foundation Models Engineer' codifies as a distinct title next cycle, extend mod-102 and/or mod-105 with an exercise rather than opening a new module |
| E7 | ML-engineering slice of safety-case / functional-safety certification (FMEA, hazard analysis, ISO 26262 / ISO 21448 SOTIF / IEC 61508 evidence authoring) | 0.11 | 3/28 | Covered by mod-110 (automotive FS) + mod-111 (FDA SaMD/GMLP/PCCP) | Watch; concentrated in humanoid-robotics + defense + agri |

## Posting evidence

28 postings sampled across the title variants, verticals, and employer clusters called out for next-cycle research in the previous packet. Direct URLs and verbatim requirement text live in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `postings[]`.

### Posting index

| ID | Employer | Title | Date posted | Location | Seniority | Salary |
|---|---|---|---|---|---|---|
| post-kodiak-staff-perception | Kodiak | Staff Autonomy Engineer, Perception | (live) | Mountain View, CA | Staff IC | $200k-$255k |
| post-waymo-ss-perception-sim-realism | Waymo | Senior Staff MLE, Perception, Simulation Realism | (live) | Mountain View, CA | Senior-Staff IC | $298k-$368k |
| post-shield-ai-swe-perception | Shield AI | Staff SWE (Perception) | 2026-11-02 | Boston / San Diego / Dallas / UK | Staff IC | $195.2k-$292.8k |
| post-agility-ss-perception | Agility Robotics | Senior Staff AI SWE, Perception | 2026-12-08 | Hybrid CA/OR/PA + remote | Senior-Staff IC | $238k-$372k |
| post-figure-helix-ai-perception | Figure | Helix AI Engineer, Perception | 2026-10-28 | San Jose, CA | Senior+ IC | $200k-$400k |
| post-nuro-sr-swe-perception | Nuro | Senior SWE, Perception ML | 2026-10-09 | Mountain View, CA | Senior IC | $193.9k-$291.2k |
| post-zoox-ss-mle-perception | Zoox | Senior Staff MLE - Perception | (live) | Boston, MA | Senior-Staff IC | $277k-$389k |
| post-wayve-sr-mle-adas | Wayve | Senior MLE, ADAS | 2026-10-16 | London, UK | Senior IC | not published |
| post-waymo-staff-vlm-foundation | Waymo | Staff MLE - VL Foundation Models | 2026-07-23 (outside; live) | Mountain View, CA | Staff IC | $251k-$310k |
| post-niantic-sr-cv-embodied | Niantic Spatial | Senior CV Engineer, Embodied AI | 2026-09-24 | San Francisco, CA | Senior IC | $229.5k-$255k |
| post-bfl-mts-image-video-gen | Black Forest Labs | MTS - Image / Video Generation | 2026-08-29 (outside; live) | Freiburg, DE | MTS (Staff) | EUR 130k-340k |
| post-openai-se-api-multimodal | OpenAI | SWE, API Multimodal | 2026-08-01 (outside; live) | San Francisco, CA | Senior+ IC | $266k-$445k |
| post-snap-cv-ml-photon | Snap Inc. | CV & ML Engineer, Photon-Efficient Event-Driven Imaging | 2026-11-10 | London, UK | Senior IC | not published |
| post-snap-cv-data-capture | Snap Inc. | CV Engineer, Data Capture | 2026-11-10 | Vienna, AT | Senior IC | not published |
| post-meta-rl-cv-engineer | Meta (Reality Labs) | CV Engineer (Reality Labs) | 2026-12-08 | Pittsburgh, PA | Senior IC | not published |
| post-deepmind-rs-gemini-vision | Google DeepMind | Research Scientist, Gemini Vision | 2026-10-01 | MTV / Zurich | RS (supplementary) | $174k-$252k |
| post-shield-ai-edge-intel-staff | Shield AI | Staff AI/ML Engineer, Edge Intelligence (Perception) | 2026-11-25 | San Diego, CA | Staff IC | $200k-$300k |
| post-shield-ai-perception-r5611 | Shield AI | Staff Engineer, Perception (R5611) | 2026-11-17 | London, UK | Staff IC | not published |
| post-caci-staff-cv-aiml | CACI International | Staff Computer Vision AI/ML Engineer | 2026-11-20 | Aurora, CO / King of Prussia, PA | Staff IC | $98.5k-$206.8k |
| post-intuitive-sr-cv-ml-medical | Intuitive Surgical | Senior CV & ML Engineer (Medical Imaging) | 2026-09-23 | Aubonne, CH (hybrid) | Senior IC | not published |
| post-intuitive-staff-vision-new | Intuitive Surgical | Staff SWE - Vision - New Platforms | 2026-09-22 | Sunnyvale, CA | Staff IC | not published |
| post-planet-sr-ml-engineer | Planet Labs | Senior ML Engineer | 2026-08-29 (outside; live) | Arlington, VA (hybrid) | Senior IC | $160.6k-$200.8k |
| post-verkada-sr-cv-swe | Verkada | Senior SWE - Computer Vision | 2026-09-28 | San Mateo, CA | Senior IC | $200k-$300k |
| post-motorola-sr-swe-cv-camera | Motorola Solutions (Avigilon) | Senior SWE (AI/CV - Camera Systems) | 2026-11-01 | Waltham, MA | Senior IC | $140k-$170k |
| post-hawk-eye-sr-cv-android | Hawk-Eye Innovations (SMT) | Senior CV Engineer (Android) | 2026-10-12 | Budapest, HU (hybrid) | Senior IC | not published |
| post-blue-river-sr-manager-perception | Blue River / John Deere | Sr Robotics Software Manager, Perception | 2026-11-23 | Remote US | Staff Lead/Manager | $174k-$305k |
| post-metropolis-staff-cv-perception | Metropolis | Staff CV Engineer, Perception | 2026-11-01 | Seattle, WA | Staff IC | $220k-$250k |
| post-catapult-principal-cv | Catapult Sports | Principal CV Engineer | 2026-08-04 (outside; live) | London, UK (hybrid) | Principal IC | not published |

### Representative quote clusters

**Detection / segmentation / tracking (18/28, 64%)** — the dominant theme:

> "Experience with training and deploying Deep Learning models on sensor data... modern computer vision techniques..." — Zoox, Senior Staff MLE - Perception
>
> "Deep hands-on experience with scene understanding: semantic, instance, or panoptic segmentation; open-vocabulary detection... Experience taking 2D perception into 3D, such as multi-view label fusion, 3D semantic segmentation, instance tracking across views." — Niantic Spatial, Senior CV Engineer, Embodied AI
>
> "Experience training either convolutional-based CV models (e.g. YOLOv3-11) or transformer-based CV models." — CACI International, Staff Computer Vision AI/ML Engineer

**3D vision + SLAM (16/28, 57%)** — strongly cited across AV, robotics, defense, AR/VR:

> "Domain expertise in at least one of the following areas: 3D Vision, VIO / SLAM, Vision-Language Model (VLM), Diffusion Models... Proficiency with geometric computer vision concepts, including perspective transformation, the pinhole camera model, and epipolar geometry." — Figure, Helix AI Engineer, Perception
>
> "Hands-on experience with 3D reconstruction, photogrammetry, structure from motion, Gaussian splatting, neural rendering, or meshing." — Niantic Spatial
>
> "Strong expertise in VIO, visual SLAM, vision-based navigation, or GNSS-denied localization... OpenVINS, VINS-Fusion, ORB-SLAM3, GTSAM, Ceres Solver, OpenCV, or Kalibr." — Shield AI, Staff Engineer, Perception (R5611)
>
> "Experience with latest graphics techniques such as NERF and Gaussian splatting." — Meta Reality Labs, CV Engineer

**Edge deployment / compression (16/28, 57%)**:

> "Experience optimizing models for edge deployment using quantization, pruning, or distillation... Familiarity with NVIDIA Jetson or other edge compute platforms." — Shield AI, Staff AI/ML Engineer, Edge Intelligence
>
> "Experience with edge deployment of perception pipelines (e.g., Jetson, Qualcomm)." — Metropolis, Staff CV Engineer, Perception
>
> "Running inference on Android or embedded devices... Expert-level knowledge of applied computer vision, mobile/embedded inference runtimes, model optimization, C++/Android NDK/JNI." — Hawk-Eye Innovations, Senior CV Engineer (Android)

**Perception for autonomous systems (14/28, 50%)**:

> "Deep expertise in 2D and 3D object detection, multi-modal sensor fusion (camera, LiDAR), tracking, and offboard ground-truth generation for autonomous vehicles." — Waymo, Senior Staff MLE Perception / Simulation Realism
>
> "Demonstrated experience architecting ML/perception systems for safety-critical or safety-rated contexts... Direct experience supporting a safety case or certification submission... Experience representing technical architecture to regulators or safety auditors." — Agility Robotics, Senior Staff AI SWE Perception

**Staff-scope leadership (13/28, 46%)**:

> "Proven track record of senior technical leadership setting technical vision, architecting complex ML systems, and mentoring senior engineers and research scientists... navigating complex organizations to gather requirements from diverse customers and aligning them into a unified technical roadmap." — Waymo, Senior Staff MLE Perception
>
> "Proven ability to operate with high ambiguity, define technical roadmaps, and drive complex, multi-quarter technical initiatives across multiple teams." — Waymo, Staff MLE Vision-Language Foundation Models
>
> "Lead the design and development of perception algorithms and systems that power Metropolis's 'AI for the Real World'... emphasis on technical leadership and mentorship within the ML team." — Metropolis, Staff CV Engineer, Perception

## Ownership map — quick reference for next cycle

Ownership assignments from the bootstrap packet all survive this cycle. Each sits at the lowest-level role that genuinely requires the skill; higher-level tracks link back rather than duplicate:

- **ML Engineer** (level 20, [`ml-engineer-learning`](../ml-engineer-learning)) — classical ML, PyTorch, sklearn, packaging fundamentals. **This CV engineer assumes them and does not re-teach them.** (Frequency 27/28, 96% — universal prerequisite.)
- **Senior ML Engineer** (level 30, [`senior-ml-engineer-learning`](../senior-ml-engineer-learning)) — single-team ML engineering, one-model reliability, A/B experimentation. **This CV engineer inherits them.** (Frequency 24/28, 86% — near-universal prerequisite.)
- **NLP Engineer** (peer, level 30, [`nlp-engineer-learning`](../nlp-engineer-learning)) — language-specific depth. **This CV engineer owns the vision-side of the VLM contract; language depth is linked out.**
- **Fine-Tuning Engineer** (peer, level 30, [`fine-tuning-engineer-learning`](../fine-tuning-engineer-learning)) — post-training stack (SFT / PEFT / LoRA / RLHF / DPO). **This CV engineer owns the staff-altitude architectural call; deep recipe depth is linked out.** (Frequency 6/28, 21%.)
- **Model Evaluation Engineer** (peer, level 30, [`model-evaluation-engineer-learning`](../model-evaluation-engineer-learning)) — benchmark / statistical / calibration methodology. **This CV engineer uses the methodology; deep methodology-of-methodology is linked out.**
- **AI Eval Engineer** (peer, level 30, [`ai-eval-engineer-learning`](../ai-eval-engineer-learning)) — application-layer LLM / agent / VLM eval engineering. **This CV engineer hands off the VLM-as-application evaluation contract.** (Frequency 1/28, 4%.)
- **Training Pipeline Engineer** (peer, level 25, [`training-pipeline-engineer-learning`](../training-pipeline-engineer-learning)) — distributed-training platform. **This CV engineer authors the training-job contract; peer builds the platform.** (Frequency 5/28, 18%.)
- **AI Infra Performance** (peer, level 30, [`ai-infra-performance-learning`](../ai-infra-performance-learning)) — GPU-kernel / CUDA-graph / TensorRT-plugin depth. **Working depth in mod-109; deep depth linked out.** (Frequency 4/28, 14%.)
- **AI Risk Engineer** (peer, level 25, [`ai-risk-engineer-learning`](../ai-risk-engineer-learning)) — engineering craft of AI risk. **This CV engineer produces CV-specific adversarial-robustness + demographic-audit evidence that peer packages into risk artifacts.** (Frequency 3/28, 11%.)
- **Staff ML Engineer** (peer, level 40, [`staff-ml-engineer-learning`](../staff-ml-engineer-learning)) — generalist staff ML in the same family. **This CV engineer is the CV-specialist counterpart.**
- **Senior Agentic AI Engineer** (peer, level 40, [`senior-agentic-ai-engineer-learning`](../senior-agentic-ai-engineer-learning)) — agentic-systems altitude. **CV-as-tool for agents hands off here.**
- **AI Infra Senior Architect** (peer, level 40, [`ai-infra-senior-architect-learning`](../ai-infra-senior-architect-learning)) — infra-architecture counterpart.
- **AI Infra Team Lead** (peer, level 40, [`ai-infra-team-lead-learning`](../ai-infra-team-lead-learning)) — engineering-manager path. **This CV engineer is the IC-staff counterpart.**
- **Principal ML Engineer** (next-up, level 50, [`principal-ml-engineer-learning`](../principal-ml-engineer-learning)) — org- and industry-wide ML technical direction. **Linked up.** (Frequency 2/28, 7%.)

## Salary evidence

Full tables with verbatim ranges live in [`.aicg/job-requirements.json`](.aicg/job-requirements.json) `salary_summary`.

**Staff IC (US, n=11 with published range)** — mid-points cluster $220k-$320k base at AV / robotics / defense; Waymo Staff VLM and OpenAI Senior+ API Multimodal reach $334k-$355k mid, signalling a premium band for frontier-lab-adjacent Staff CV foundation-model work. Floor: $195,200 (Shield AI Staff SWE Perception). CACI's $98.5k floor is anomalous for a US Staff title — likely a GS-grade federal band for TS/SCI defense work.

**Senior IC with staff-scope responsibilities (US, n=6 with published range)** — $140k-$400k. Low end (Motorola Avigilon $140k-$170k) overlaps with mid-level IC bands; Figure's $200k-$400k is anomalously wide and driven by equity + humanoid-robotics premium.

**Frontier-lab EU premium (n=2)** — Black Forest Labs MTS EUR 130k-340k (Freiburg); DeepMind Research Scientist Zurich USD $174k-$252k + 15% bonus + equity. Both reach the top of the EU private-sector band and match US AV/robotics Staff mid-points when equity is included.

**Non-US without published range (n=10)** — Shield AI UK, Catapult UK, Wayve UK, Hawk-Eye HU, Snap UK/AT, Meta RL (US — not published on sampled listing), Intuitive Surgical CH and US (not published). Next cycle should re-check for pay-transparency drift on US-listed Meta RL + Intuitive roles; several US states added CV-engineer transparency requirements in 2026.

**Baseline for year-over-year drift** — this cycle is the first with live salary data. Next cycle should compare mid-point drift per bucket and surface any >5% YoY delta in [`.aicg/curriculum-plan-delta.json`](.aicg/curriculum-plan-delta.json) `rationale` if it bears on which sub-vertical to emphasise.
