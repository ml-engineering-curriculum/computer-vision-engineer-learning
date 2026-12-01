# Resources — mod-101

Curated references for the Computer Vision Engineer role, the production perception stack, the classical-CV vocabulary, the vertical regulatory shape, and the paper-reading cadence this module sets up.

## Canonical textbooks

- Szeliski, R. [*Computer Vision: Algorithms and Applications*, 2nd edition, 2022 (free PDF via the author's site)](https://szeliski.org/Book/). Required: chapters 1–4 at minimum. Return to later chapters as the track progresses.
- Forsyth, D. A. & Ponce, J. [*Computer Vision: A Modern Approach*, 2nd edition, 2012 (publisher page)](https://www.pearson.com/en-us/subject-catalog/p/computer-vision-a-modern-approach/P200000003519). Complementary vocabulary — particularly for image formation, probabilistic recognition, and texture.
- Hartley, R. & Zisserman, A. [*Multiple View Geometry in Computer Vision*, 2nd edition, 2004](https://www.robots.ox.ac.uk/~vgg/hzbook/). Referenced in chapter 03; depth study lives in `mod-104`.

## Core open-source libraries

- [OpenCV](https://docs.opencv.org/) — the classical-CV reference library. Calibration, feature detection, filtering, morphological ops, I/O.
- [Kornia](https://kornia.readthedocs.io/) — differentiable PyTorch computer-vision; useful for augmentation and learned pipelines.
- [NVIDIA DALI](https://docs.nvidia.com/deeplearning/dali/) — GPU-side data loading + augmentation pipelines.
- [Albumentations](https://albumentations.ai/docs/) — CPU-side augmentation library.
- [PyTorch Vision](https://pytorch.org/vision/stable/index.html), [`timm`](https://huggingface.co/docs/timm/index), [Hugging Face Transformers](https://huggingface.co/docs/transformers/index) and [Diffusers](https://huggingface.co/docs/diffusers/index) — modern backbones, VLMs, diffusion.
- [Detectron2](https://detectron2.readthedocs.io/) — Meta's detector / segmentation reference framework.
- [MMDetection](https://mmdetection.readthedocs.io/), [MMSegmentation](https://mmsegmentation.readthedocs.io/), [MMTracking](https://mmtracking.readthedocs.io/) — OpenMMLab research codebases.
- [Ultralytics YOLO](https://docs.ultralytics.com/) — production YOLO distributions.
- [NVIDIA DeepStream SDK](https://developer.nvidia.com/deepstream-sdk) — full edge-perception pipeline reference.
- [Autoware](https://autoware.org/) — open AV stack; reference for the perception → autonomy handoff.
- [Open3D](https://www.open3d.org/docs/release/), [PCL](https://pointclouds.org/documentation/) — point-cloud tooling.
- [COLMAP](https://colmap.github.io/) — Structure-from-Motion + MVS; referenced in chapter 03, depth in `mod-104`.
- [FiftyOne (Voxel51)](https://docs.voxel51.com/), [DVC](https://dvc.org/doc) — dataset inspection + versioning.
- [Weights & Biases](https://docs.wandb.ai/), [MLflow](https://mlflow.org/docs/latest/index.html) — experiment + model registry.

## Calibration + synchronisation references

- [Zhang, Z. "A Flexible New Technique for Camera Calibration," IEEE PAMI 2000](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/) — the paper underneath `cv2.calibrateCamera`.
- Brown, D. C. "Decentering Distortion of Lenses," Photogrammetric Engineering, 1966 — the classical distortion model (often referred to as Brown–Conrady).
- Kannala, J. & Brandt, S. S. "A Generic Camera Model and Calibration Method for Conventional, Wide-Angle, and Fish-Eye Lenses," IEEE PAMI 2006 — the wide-angle / fisheye calibration model.
- [ROS 2 `tf2`](https://docs.ros.org/en/rolling/Concepts/About-Tf2.html) — frame-graph infrastructure.
- [IEEE 1588 PTP](https://standards.ieee.org/standard/1588-2019.html) — Precision Time Protocol standard.
- [Kalibr](https://github.com/ethz-asl/kalibr) — multi-sensor (camera, IMU, LiDAR) calibration toolbox from ETH.

## Benchmarks and public datasets

- [COCO](https://cocodataset.org/), [ImageNet / ImageNet-V2](https://www.image-net.org/), [ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/), [LVIS](https://www.lvisdataset.org/), [Open Images V7](https://storage.googleapis.com/openimages/web/index.html) — core classification / detection / segmentation benchmarks.
- [KITTI](https://www.cvlibs.net/datasets/kitti/), [nuScenes](https://www.nuscenes.org/), [Waymo Open Dataset](https://waymo.com/open/), [Argoverse 2](https://www.argoverse.org/av2.html), [ScanNet / ScanNet++](https://www.scan-net.org/) — AV + 3D benchmarks.
- [ImageNet-C](https://arxiv.org/abs/1903.12261), [ImageNet-A / ImageNet-R](https://arxiv.org/abs/1907.07174), [WILDS](https://wilds.stanford.edu/), [RobustBench](https://robustbench.github.io/) — robustness.
- [MMMU](https://arxiv.org/abs/2311.16502), [MMBench](https://arxiv.org/abs/2307.06281), [MME](https://arxiv.org/abs/2306.13394), [VBench](https://arxiv.org/abs/2311.17982) — multimodal and generative evaluation (depth in `mod-105`, `mod-106`).
- [NIST FRVT](https://www.nist.gov/programs-projects/face-technology-evaluations-fte) — face-recognition evaluation.

## Perception message / contract prior art

- [ROS 2 `vision_msgs`](https://github.com/ros-perception/vision_msgs) — standardised message types for detections, classifications, poses.
- [nuScenes devkit](https://github.com/nutonomy/nuscenes-devkit) — reference schemas for a production AV perception dataset.
- [Waymo Open Dataset tutorial](https://github.com/waymo-research/waymo-open-dataset) — alternative AV schema.
- [Argoverse 2](https://www.argoverse.org/av2.html) — alternative AV schema; strong lane + map ontology.
- [Apollo perception interfaces](https://github.com/ApolloAuto/apollo) — Baidu's open AV perception stack.
- [DICOM standard](https://www.dicomstandard.org/), [HL7 FHIR](https://www.hl7.org/fhir/) — medical imaging + clinical-data interchange standards.

## Vertical regulatory references

### Autonomous systems

- [ISO 26262 — Road vehicles — Functional safety](https://www.iso.org/standard/68383.html).
- [ISO 21448 — Road vehicles — Safety of the Intended Functionality (SOTIF)](https://www.iso.org/standard/77490.html).
- [UNECE WP.29 R157 ALKS — Automated Lane Keeping Systems](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks).
- [SAE J3016 — Taxonomy and Definitions for Terms Related to Driving Automation Systems](https://www.sae.org/standards/content/j3016_202104/).
- [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac/sim), [CARLA](https://carla.readthedocs.io/), [AI Habitat](https://aihabitat.org/), [Applied Intuition](https://www.appliedintuition.com/) — simulators.

### Medical imaging

- [FDA — Good Machine Learning Practice for Medical Device Development: Guiding Principles](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles).
- [FDA — Software as a Medical Device (SaMD) framework](https://www.fda.gov/medical-devices/digital-health-center-excellence/software-medical-device-samd).
- [FDA — Predetermined Change Control Plans for ML-enabled devices](https://www.fda.gov/medical-devices/software-medical-device-samd/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligencemachine).
- [IEC 62304](https://www.iec.ch/publications/iec-62304-medical-device-software-software-life-cycle-processes), [ISO 14971](https://www.iso.org/standard/72704.html).
- [EU MDR 2017/745](https://eur-lex.europa.eu/eli/reg/2017/745/oj) and [IVDR 2017/746](https://eur-lex.europa.eu/eli/reg/2017/746/oj).
- [MONAI](https://docs.monai.io/) and [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) — reference frameworks.

### Biometric / privacy

- [EU AI Act (Regulation (EU) 2024/1689)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) — Article 5 bans, Annex III high-risk categories.
- [EU GDPR Article 9 — special categories of personal data](https://gdpr-info.eu/art-9-gdpr/).
- [NIST FRVT programme](https://www.nist.gov/programs-projects/face-technology-evaluations-fte).
- [Illinois BIPA](https://www.ilga.gov/legislation/ilcs/ilcs3.asp?ActID=3004) — biometric information privacy.

### Governance / risk / security

- [NIST AI Risk Management Framework (AI 100-1)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.100-1.pdf).
- [NIST AI 100-2 — Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations](https://csrc.nist.gov/pubs/ai/100/2/e2023/final).
- [MITRE ATLAS — Adversarial Threat Landscape for AI Systems](https://atlas.mitre.org/).
- [FedRAMP](https://www.fedramp.gov/) — US federal cloud-authorisation framework.

### Industrial / robotics safety

- [ISO 10218 — Safety of industrial robots](https://www.iso.org/standard/73933.html).
- [ISO/TS 15066 — Collaborative robots](https://www.iso.org/standard/62996.html).
- [ISO 13482 — Personal-care robots](https://www.iso.org/standard/53820.html).

## Paper-reading venues and feeds

- [CVF Open Access](https://openaccess.thecvf.com/) — CVPR, ICCV, ECCV, WACV proceedings.
- [NeurIPS proceedings](https://papers.neurips.cc/) and [OpenReview](https://openreview.net/group?id=NeurIPS.cc).
- [ICML proceedings (PMLR)](https://proceedings.mlr.press/).
- [ICLR via OpenReview](https://openreview.net/group?id=ICLR.cc).
- [arXiv cs.CV](https://arxiv.org/list/cs.CV/recent).
- [Hugging Face Papers](https://huggingface.co/papers) — curated daily digest.
- [Papers With Code](https://paperswithcode.com/) — paper + code + benchmark cross-reference.
- [SIGGRAPH / SIGGRAPH Asia](https://www.siggraph.org/), [3DV](https://3dvconf.github.io/), [MICCAI](https://www.miccai.org/), [ICRA / IROS / RSS](https://www.ieee-ras.org/) — adjacent venues.
- Lab research blogs — [Google DeepMind](https://deepmind.google/research/), [Meta FAIR](https://ai.meta.com/research/), [NVIDIA Research](https://research.nvidia.com/), [Microsoft Research](https://www.microsoft.com/en-us/research/), [Apple ML Research](https://machinelearning.apple.com/), [Anthropic](https://www.anthropic.com/research), [OpenAI](https://openai.com/research), [Stability AI](https://stability.ai/news), [Hugging Face](https://huggingface.co/blog).

## Documentation + model-card standards

- Mitchell, M. et al. ["Model Cards for Model Reporting"](https://arxiv.org/abs/1810.03993), FAT* 2019.
- Gebru, T. et al. ["Datasheets for Datasets"](https://arxiv.org/abs/1803.09010), CACM 2021.

## Prior art the chapters reference directly

- [ViT](https://arxiv.org/abs/2010.11929), [Swin](https://arxiv.org/abs/2103.14030), [ConvNeXt](https://arxiv.org/abs/2201.03545), [DINOv2](https://arxiv.org/abs/2304.07193), [MAE](https://arxiv.org/abs/2111.06377) — backbone families (`mod-102`).
- [DETR](https://arxiv.org/abs/2005.12872), [YOLO](https://arxiv.org/abs/1506.02640), [Mask R-CNN](https://arxiv.org/abs/1703.06870), [Mask2Former](https://arxiv.org/abs/2112.01527), [Segment Anything (SAM)](https://arxiv.org/abs/2304.02643), [Grounding DINO](https://arxiv.org/abs/2303.05499), [OWL-ViT](https://arxiv.org/abs/2205.06230), [ByteTrack](https://arxiv.org/abs/2110.06864), [OC-SORT](https://arxiv.org/abs/2203.14360) — detection / segmentation / tracking (`mod-103`).
- [NeRF](https://arxiv.org/abs/2003.08934), [Instant-NGP](https://arxiv.org/abs/2201.05989), [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079), [ORB-SLAM3](https://arxiv.org/abs/2007.11898), [BEVFormer](https://arxiv.org/abs/2203.17270), [BEVFusion](https://arxiv.org/abs/2205.13542) — 3D / BEV (`mod-104`, `mod-110`).
- [CLIP](https://arxiv.org/abs/2103.00020), [SigLIP](https://arxiv.org/abs/2303.15343), [BLIP-2](https://arxiv.org/abs/2301.12597), [LLaVA](https://arxiv.org/abs/2304.08485) — VLMs (`mod-105`).
- [Stable Diffusion / Latent Diffusion](https://arxiv.org/abs/2112.10752), [SDXL](https://arxiv.org/abs/2307.01952), [ControlNet](https://arxiv.org/abs/2302.05543), [LCM](https://arxiv.org/abs/2310.04378), [Stable Video Diffusion](https://arxiv.org/abs/2311.15127) — generative (`mod-106`).
- [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) — cross-vendor inference benchmarking (`mod-109`).
