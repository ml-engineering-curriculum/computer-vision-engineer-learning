# The CV Data-Engineering Mandate

## Why this matters

Every production CV system you will ship is, at the artefact level, two things: **a model binary** and **the dataset that produced it**. The model is cheap to train again; the dataset — labels, provenance, slice definitions, augmentation policy, synthetic-data mix, versioning, and governance — is the thing you cannot reconstruct if you lose it. A staff-level computer-vision engineer owns the dataset as a first-class product.

The industry evidence for this framing is well-documented. [Sambasivan et al., "Everyone wants to do the model work, not the data work: Data Cascades in High-Stakes AI" (CHI 2021)](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/) is the most cited paper on the failure mode — teams under-invest in data engineering, and the compounding downstream errors (labelling drift, hidden label noise, poorly-defined slices) dominate the final model's failure modes. Andrew Ng's "data-centric AI" campaign (see [Landing AI's data-centric-AI campaign materials, 2021-onwards](https://landing.ai/data-centric-ai/)) made the same point at keynote scale. The practical consequence for this module: assume the biggest wins on a stuck CV system come from fixing the data, not tuning the model.

This chapter sets the scope of the role, names the peer handoffs, and previews the artefacts the rest of the module produces.

## What "CV data engineering" actually covers

Six workstreams, each with a chapter in this module:

1. **The labelling program** (chapter 02). Platform choice (Label Studio / CVAT / Scale Nucleus / Roboflow), labelling-ontology governance, inter-rater agreement measurement, review-and-adjudication loop. The contract between CV engineering and the labelling vendor / in-house annotation team.
2. **The active-learning loop** (chapter 03). BALD / entropy / loss-prediction / CORESET / k-means-diverse acquisition strategies, with hard-negative mining folded in. Feeds the labelling queue so labelling spend goes to the examples that most reduce model uncertainty.
3. **The augmentation plan** (chapter 04). Albumentations for deterministic image-space augmentation, Diffusers-based generative augmentation (SDXL inpainting as a synthetic-augmentation operator), and NVIDIA DALI for GPU-side data-loading at training throughput.
4. **The synthetic-data program** (chapter 05). Simulator-based synthesis for autonomous systems (Isaac Sim / Omniverse / CARLA / Applied Intuition), diffusion-based synthesis for long-tail classes, and the sim-to-real transfer recipe (domain randomisation, GAN / diffusion-based style transfer, calibrated real data mix-in).
5. **Dataset versioning and analysis** (chapter 06). DVC for dataset version control; FiftyOne as the dataset-and-model analysis tool of choice; Datasheets-for-Datasets slices authored for every production dataset.
6. **Handoff contract with ML platform / MLOps** (chapter 07). What CV engineering authors — contracts, slice specs, acceptance tests — and what `ai-infra-ml-platform` (peer, level 30) and `ai-infra-mlops` (peer, level 25) build to serve those contracts.

Each workstream has one or more shipping artefacts. The role is successful when those artefacts exist, are current, and are referenced in design docs by other teams. The role is failing when the dataset is a Google Drive folder and the only person who knows the slice definitions is the previous engineer.

## What this role does NOT do

Equally important. The peer map:

- **`ai-infra-ml-platform` (peer, level 30)** owns the pipeline infrastructure — the Ray / Spark / Flink / Airflow / Argo Workflows / Kubeflow Pipelines plumbing that moves data through pretraining, training, eval. CV engineering **authors the contract** (what format, what slices, what guarantees) and **consumes the pipeline**. CV engineering does not build the pipeline.
- **`ai-infra-mlops` (peer, level 25)** owns the model-registry / deployment / monitoring surface — MLflow / Weights & Biases / Comet infrastructure, canary rollouts, shadow traffic, drift detection. CV engineering supplies the datasets, slices, and quality gates. MLOps supplies the serving and observability.
- **`fine-tuning-engineer` (peer, level 30)** owns the fine-tuning recipe depth — DreamBooth, LoRA, ControlNet training from scratch, consistency-model training. CV engineering uses pretrained + lightly-tuned models to generate synthetic data; fine-tuning engineering owns the deep training recipe when the problem calls for it.
- **The annotation vendor / in-house annotation team** does the labelling itself. CV engineering writes the ontology, calibrates the raters, and runs the adjudication loop. CV engineering does not label production data at scale (though you *will* label a 100-image calibration pack, often).
- **Product / domain SMEs** own what matters. "Is this a van or a truck?" is a product question. CV engineering formalises the answer into the ontology.

The failure mode I see most often at the staff-engineer level: a CV engineer who tries to own the labelling pipeline itself (the Airflow DAG, the S3-to-Label-Studio bridge, the auto-assignment logic) instead of owning the **contract** that pipeline implements. The platform team is better at the plumbing; your leverage is in specifying what the plumbing must guarantee.

## Three load-bearing ideas that run through the module

### 1. Datasets are versioned, slice-defined products

A production dataset has a version (immutable artefact), a schema (image fields, annotation fields, slice fields), a datasheet ([Gebru et al., "Datasheets for Datasets", CACM 2021, arXiv:1803.09010](https://arxiv.org/abs/1803.09010)), and a set of slice definitions used by eval. "Dataset" is an engineering object with the same shipping rigour as a model artefact — not a folder. DVC + FiftyOne together provide the practical implementation surface. Chapter 06 is this story end-to-end.

### 2. Labelling is a measurable programme, not a vendor invoice

Inter-rater agreement (Cohen's κ, Krippendorff's α, boundary-IoU-based agreement for segmentation) is measured, tracked, and used to gate the ontology. The review-and-adjudication loop (double-blind labelling on a hold-out, senior adjudication, back-propagation of corrections into the ontology spec) is a named process with named owners. If the labelling programme does not produce a monthly IAA report, you do not have a labelling programme. Chapter 02 covers this in depth.

### 3. More data ≠ better. More of the right data ≠ cheaper. The right ratio of real / synthetic / augmented data ≠ guessable

Active learning (chapter 03), augmentation (chapter 04), and synthetic data (chapter 05) all exist to answer **the same question**: given a fixed labelling budget and a fixed training compute budget, what subset of data should you label and what synthesis policy should you apply to maximise test-slice performance under distribution shift? The three chapters attack the question from three angles; the answer is always a mix, and the mix is problem-specific.

The industry evidence for "not just more data": [Birodkar, Mobahi, Bengio, "Semantic Redundancies in Image-Classification Datasets: The 10% You Don't Need" (arXiv 1901.11409)](https://arxiv.org/abs/1901.11409) showed that 10% of ImageNet can be deleted without accuracy loss (and 30% can be deleted with a selective-labelling strategy). [Sorscher, Geirhos, Shekhar, Ganguli, Morcos, "Beyond neural scaling laws: beating power law scaling via data pruning" (NeurIPS 2022, arXiv:2206.14486)](https://arxiv.org/abs/2206.14486) extended this to a scaling-law statement: with the right subset selection, loss can decrease *exponentially* in dataset size instead of as a power law. This is the empirical ground under active learning.

## The shipping artefacts the module produces

By the end of the module you will have authored (or sketched the contracts for) these artefacts:

- A **labelling spec** — the ontology document, the calibration pack, the IAA target, the adjudication SLA.
- An **active-learning policy** — the acquisition function, the pool size, the per-round label budget, the uncertainty-calibration audit cadence.
- An **augmentation policy YAML** — Albumentations transforms with per-split parameters, a Diffusers-based generative-augmentation operator spec, and the DALI pipeline the training job consumes.
- A **synthetic-data recipe** — either the Isaac Sim / CARLA scenario spec (for autonomous systems) or the diffusion-based long-tail synthesis recipe (for general vision) — with a documented sim-to-real transfer strategy and a measured real-vs-sim slice gap.
- A **dataset version** in DVC with a FiftyOne analysis view and a Datasheet-for-Datasets markdown file. One per production dataset.
- A **handoff contract** document — the one-page spec that `ai-infra-ml-platform` and `ai-infra-mlops` implement against.

These are not research artefacts. They are the governance surface that keeps the CV portfolio running when models get retrained monthly and labelling spend measures in six to seven figures.

## How this module sits in the track

- **Upstream**: [mod-103 (detection / segmentation / tracking)](../mod-103-detection-segmentation-tracking-production/) supplies the model families this module trains and evaluates; [mod-106 (generative vision)](../mod-106-generative-vision-and-diffusion/) supplies the diffusion backbone used by chapter 04's generative augmentation and chapter 05's diffusion-based synthesis.
- **Downstream**: [mod-108 (CV evaluation, robustness, safety)](../mod-108-cv-evaluation-robustness-and-safety/) consumes this module's slice definitions and Datasheets as the eval contract; [mod-109 (compression / edge)](../mod-109-cv-model-compression-and-edge-deployment/) consumes the production-dataset calibration slice for quantisation-aware fine-tuning.
- **Peer handoffs**: pipeline construction → `ai-infra-ml-platform`; registry / rollout / monitoring → `ai-infra-mlops`; deep fine-tuning recipes → `fine-tuning-engineer`.

## Recommended reading before chapter 02

| Reference | Read for | Time |
|---|---|---|
| Sambasivan et al. — [Data Cascades (CHI 2021)](https://research.google/pubs/everyone-wants-to-do-the-model-work-not-the-data-work-data-cascades-in-high-stakes-ai/) | The failure mode the module exists to prevent | 45 min |
| Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) | The governance artefact chapter 06 produces | 60 min |
| Sorscher et al. — [Beyond neural scaling laws (NeurIPS 2022, arXiv:2206.14486)](https://arxiv.org/abs/2206.14486) | Why active learning + pruning is a scaling-law-level move | 90 min |
| Northcutt, Athalye, Mueller — [Pervasive Label Errors in Test Sets (NeurIPS 2021, arXiv:2103.14749)](https://arxiv.org/abs/2103.14749) | The state of label noise in benchmark datasets | 30 min |
| [Hugging Face — "The Data-Centric AI" talks (NeurIPS / MLSys workshops)](https://datacentricai.org/) | Field context | 60 min |

## Summary

- The CV engineer owns the **dataset as a product**: labelling, active-learning policy, augmentation policy, synthetic-data mix, versioning, slice definitions, datasheets.
- The role **does not** build the pipeline infrastructure — that is `ai-infra-ml-platform`'s workstream. Nor does it own model registry / serving / monitoring — that is `ai-infra-mlops`'s workstream.
- The module is structured around six workstreams: labelling, active learning, augmentation, synthetic data, versioning / analysis / datasheets, and the handoff contract.
- Three load-bearing ideas: **versioned sliced-defined dataset products**, **labelling as a measurable programme**, and **the right mix of real / synthetic / augmented data beats more data**.
- Deliverables by module end: labelling spec, AL policy, augmentation policy, synthetic-data recipe, DVC + FiftyOne + Datasheet for one dataset, and the ML-platform / MLOps handoff contract.
- Next chapter: the labelling programme — platform choice, ontology governance, inter-rater agreement, review-and-adjudication loop.
