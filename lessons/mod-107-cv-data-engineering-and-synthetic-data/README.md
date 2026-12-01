# mod-107-cv-data-engineering-and-synthetic-data: CV Data Engineering, Active Learning, and Synthetic Data at Portfolio Scope

**Estimated effort:** 14 hours.

## Learning objectives

- Author the CV labelling program across teams — Label Studio / CVAT / Scale Nucleus / Roboflow choice, labelling-ontology governance, inter-rater agreement measurement, labelling-quality review-and-adjudication loop.
- Ship an active-learning loop — uncertainty-based (BALD / entropy), diversity-based (CORESET / k-means-diverse), and loss-prediction / Learning Loss variants — with hard-negative mining folded in; feed back into the labelling queue.
- Ship an augmentation plan with Albumentations, the Diffusers-based generative-augmentation line (SDXL inpainting as synthetic-augmentation operator), and DALI for GPU data-loading at scale.
- Ship a synthetic-data program with Isaac Sim / Omniverse / CARLA / Applied Intuition for autonomous systems, and diffusion-based synthetic data for long-tail classes — with the sim-to-real gap made explicit and the sim-to-real transfer recipe.
- Ship dataset versioning with DVC and FiftyOne as the dataset-and-model analysis tool of choice; author Datasheets-for-Datasets slices for every production dataset.
- Coordinate with `ai-infra-ml-platform` (peer, level 30) and `ai-infra-mlops` (peer, level 25) on the pipeline infrastructure; this role authors the contract, that peer builds the pipeline.

## Chapters

1. [The CV data-engineering mandate](./01-the-cv-data-engineering-mandate.md) — scope of the role, peer handoffs, the artefacts the module produces.
2. [The labelling programme — platform, ontology, inter-rater agreement, adjudication](./02-labelling-platform-and-ontology-governance.md) — Label Studio / CVAT / Scale Nucleus / Roboflow; ontology governance; Cohen's κ / Krippendorff's α; three-tier review.
3. [Active learning — BALD, CORESET, Learning Loss, and hard-negative mining](./03-active-learning-and-hard-negative-mining.md) — uncertainty / diversity / loss-prediction families; the AL loop as a system; calibration audit.
4. [Augmentation at scale — Albumentations, Diffusers, DALI](./04-augmentation-albumentations-diffusers-dali.md) — Albumentations policy; SDXL inpainting as generative augmentation; NVIDIA DALI for GPU-side pipelines.
5. [Synthetic data at programme scope — Isaac Sim / CARLA / Applied Intuition and diffusion for long-tail](./05-synthetic-data-isaac-sim-carla-and-diffusion.md) — simulator ecosystems; diffusion synthesis; the sim-to-real transfer recipe.
6. [Dataset versioning, analysis, and governance — DVC, FiftyOne, Datasheets](./06-dataset-versioning-fiftyone-and-datasheets.md) — DVC version control; FiftyOne analysis plane; Datasheets-for-Datasets; slice definitions as a first-class artefact.
7. [The handoff contract with ML platform and MLOps](./07-handoff-contract-with-ml-platform-and-mlops.md) — the six contracts CV engineering authors; the RACI; what CV engineering does *not* do.

## Structure

- `01-…md` … `07-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts.
- `labs/`: long-form hands-on labs (scaffolded).
- `quizzes/`: knowledge checks (scaffolded).
- `resources.md`: external references and curated reading list.

## Position in the curriculum

- **Upstream**: [mod-103 (detection / segmentation / tracking)](../mod-103-detection-segmentation-tracking-production/) supplies the model families this module trains and evaluates; [mod-106 (generative vision)](../mod-106-generative-vision-and-diffusion/) supplies the diffusion backbone used by chapter 04's generative augmentation and chapter 05's diffusion-based synthesis.
- **Downstream**: [mod-108 (CV evaluation, robustness, safety)](../mod-108-cv-evaluation-robustness-and-safety/) consumes this module's slice definitions and Datasheets as the eval contract; [mod-109 (compression / edge deployment)](../mod-109-cv-model-compression-and-edge-deployment/) consumes production-dataset calibration slices for quantisation-aware fine-tuning; [mod-110 (perception for autonomous systems)](../mod-110-perception-for-autonomous-systems/) consumes the simulator + sim-to-real work from chapter 05 at vertical depth.
- **Peer handoffs**: pipeline construction → `ai-infra-ml-platform` (peer, level 30); registry / rollout / monitoring → `ai-infra-mlops` (peer, level 25); deep fine-tuning recipes for synthesis → `fine-tuning-engineer` (peer, level 30).
