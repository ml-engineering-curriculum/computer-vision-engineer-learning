# The CV Evaluation Mandate

## Why this matters

Every production CV system you will ship goes through one gate: the evaluation. Not the loss curve, not the leaderboard number, not the demo on curated test images — the *gate*. The gate is a document that says: "under this operating point, on these slices, with this uncertainty, after this robustness sweep, with this demographic error-rate decomposition, this model may replace the current production model." If that document does not exist, the model is not launch-ready; a research artefact is not a product.

A staff-altitude CV engineer owns that gate. [mod-103](../mod-103-detection-segmentation-tracking-production/) ships a detector; [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) ships a NeRF; [mod-106](../mod-106-generative-vision-and-diffusion/) ships a diffusion model. This module ships the **evaluation plan, robustness suite, fairness audit, model card, and dataset card** that make those model artefacts launch-safe.

The industry evidence for this framing is well-documented. The [NIST AI Risk Management Framework (AI RMF 1.0, 2023)](https://www.nist.gov/itl/ai-risk-management-framework) makes measure-and-manage the core of trustworthy AI; its [Generative AI Profile (AI 600-1, 2024)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) extends the same discipline to generative systems. The [NIST Face Recognition Vendor Test (FRVT, ongoing)](https://pages.nist.gov/frvt/) is the canonical demographic-differential methodology — years of per-demographic error-rate reporting, including [FRVT Part 3: Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280). [Mitchell et al., "Model Cards for Model Reporting" (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) and [Gebru et al., "Datasheets for Datasets" (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) define the governance artefacts. [Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations" (ICLR 2019, arXiv:1903.12261)](https://arxiv.org/abs/1903.12261) and [Koh et al., "WILDS" (ICML 2021, arXiv:2012.07421)](https://arxiv.org/abs/2012.07421) define the robustness benchmarks. [NIST AI 100-2 (2024) — Adversarial Machine Learning Taxonomy](https://doi.org/10.6028/NIST.AI.100-2e2023) and [MITRE ATLAS](https://atlas.mitre.org/) define the adversarial-threat taxonomy.

This chapter names the scope, the peer handoffs, and the shipping artefacts.

## What "CV evaluation, robustness, and safety" actually covers

Eight workstreams, each with a chapter in this module:

1. **Detection / segmentation / tracking metrics** (chapter 02). COCO mAP at IoU ranges, panoptic quality (PQ), MOTA / IDF1 / HOTA for MOT. The core correctness metrics for the classic CV tasks.
2. **Generative and VLM eval metrics** (chapter 03). FID / KID / CLIPScore / HPSv2 / VBench for generative image / video; MMMU / MMBench / POPE for vision-language models. The metrics for the newer modalities this track covers.
3. **Uncertainty and slice reporting** (chapter 04). Bootstrap confidence intervals, per-class and per-slice decompositions, statistical significance testing, calibration audits (ECE / reliability diagrams). The discipline that distinguishes "number" from "load-bearing number".
4. **Corruption and distribution-shift robustness** (chapter 05). ImageNet-C common corruptions, ImageNet-A natural adversarial, ImageNet-R style / rendition, WILDS real-world distribution shifts. The suite that measures "will this model survive the real world."
5. **Adversarial robustness** (chapter 06). RobustBench leaderboard and methodology; Foolbox + ART as the attack engines; [NIST AI 100-2](https://doi.org/10.6028/NIST.AI.100-2e2023) as the threat taxonomy; MITRE ATLAS as the TTP library. The suite that measures "what can a motivated attacker do."
6. **Demographic / fairness evaluation** (chapter 07). NIST FRVT methodology for face recognition; per-demographic FMR / FNMR at operating points; the demographic-differential audit template generalised to non-face CV tasks.
7. **Model and dataset cards** (chapter 08, part 1). The CV-specific model card and dataset card every team adopts — per-class / per-demographic / per-condition tables, failure-mode gallery, intended-use scope, OOD flag.
8. **Risk-register handoff and app-layer boundary** (chapter 08, part 2). Packaging robustness + demographic-audit evidence into a risk register for `ai-risk-engineer`; where the boundary to `ai-eval-engineer` sits for app-layer VLM eval.

Each workstream produces a shipping artefact. The role is successful when those artefacts exist, are current, and are referenced by the deployment gate. The role is failing when "the model passed eval" means "COCO AP went up" with no robustness number, no per-slice table, no calibration audit, and no fairness breakdown.

## What this role does NOT do

The peer map is tight; the failure mode of a staff CV engineer is to accidentally own the whole evaluation stack.

- **`model-evaluation-engineer` (peer, level 30)** owns the depth of benchmark / statistical / calibration methodology that is *not* CV-specific: bootstrap variance estimators, [Hollisko-DeLong-Clarke-Pepe-style ROC comparison](https://doi.org/10.2307/2531595) and related, calibration-curve theory, scoring rules (Brier, log-loss), permutation testing. This role **consumes that depth** and applies it to CV surfaces (detection APs, segmentation mIoU, VLM scores). The failure pattern: CV engineering reinventing the bootstrap variance estimator from scratch when the eval-engineering peer already has a reviewed implementation. Use the peer's library; contribute CV-specific extensions back.
- **`ai-risk-engineer` (peer, level 25)** owns the risk-register / risk-management surface: likelihood × impact scoring, enterprise risk acceptance criteria, [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework) GOVERN / MAP / MEASURE / MANAGE loops, ISO / IEC 42001 AI-management-system alignment, EU AI Act annex-II traceability. CV engineering **supplies the evidence** (the adversarial-robustness numbers, the demographic-differential tables, the failure-mode gallery). The risk-engineering peer packages that evidence into the risk register and runs the governance loop. The failure pattern: CV engineering writing a residual-risk statement in a model card without talking to the risk-engineering peer, so the number does not match the enterprise risk schema.
- **`ai-eval-engineer` (peer, level 30)** owns the **app-layer** evaluation harness for LLM / VLM applications — [DeepEval](https://github.com/confident-ai/deepeval), [Promptfoo](https://www.promptfoo.dev/), [ragas](https://github.com/explodinggradients/ragas), [LangSmith](https://docs.smith.langchain.com/), [TruLens](https://www.trulens.org/) — plus app-specific golden-set authoring, LLM-as-judge rubrics, end-to-end regression suites. **Model-level** VLM evaluation ([MMMU](https://mmmu-benchmark.github.io/) / [MMBench](https://mmbench.opencompass.org.cn/) / [POPE](https://arxiv.org/abs/2305.10355)) is CV-owned and is in chapter 03; everything above the model call in the app graph is `ai-eval-engineer`-owned. The failure pattern: CV engineering trying to own the agentic / tool-using / retrieval-augmented harness for a VLM-powered product.
- **`ai-infra-mlops` (peer, level 25)** builds the eval-runner infrastructure and the deployment gate — the pipeline that executes the eval, stores the metrics, blocks the promotion. CV engineering **writes the predicates** the gate evaluates (chapter 04 in [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)'s handoff contract). CV engineering does **not** operate the registry / rollout / monitoring plane.
- **The red team / offensive-security team** runs the live adversarial-attack testing against production. CV engineering **supplies the threat model** (chapter 06) and consumes the red-team report. CV engineering does not conduct ongoing penetration testing of the serving stack.

The leverage of a staff-altitude CV engineer in evaluation is in **specifying what must be measured and what the pass / fail bar is** — not in owning every metric pipeline.

## Three load-bearing ideas that run through the module

### 1. Aggregate numbers hide long-tail collapse

COCO mAP, ImageNet top-1, VBench overall score — all of them are integrals. All of them move in the +0.3 range when a model gets 5 percentage points *better* on the head and 20 percentage points *worse* on the tail. The eval you ship against production has to be sliced along every axis the product cares about: class, geography, time-of-day, weather, subject demographics, hardware, deployment surface. Chapter 04 (uncertainty + slices) pins this discipline; it is the thing that distinguishes an audit-ready eval from a leaderboard eval.

The evidence for aggregate-collapse: [Rolnick, Veit, Belongie, Shavit, "Deep Learning is Robust to Massive Label Noise" (arXiv:1705.10694)](https://arxiv.org/abs/1705.10694) showed that big models absorb label noise on the head while silently failing on the tail. [Northcutt, Athalye, Mueller, "Pervasive Label Errors in Test Sets" (NeurIPS 2021, arXiv:2103.14749)](https://arxiv.org/abs/2103.14749) measured that 3-6% of test-set labels are wrong on ImageNet / COCO / IMDB — mean accuracy is bounded by the label noise long before the model is. Per-slice metrics catch both failure modes; aggregates do not.

### 2. In-distribution accuracy ≠ out-of-distribution accuracy, and the gap is measurable

The in-distribution test set is the model's familiar territory. The deployment distribution is almost never that. [Hendrycks & Dietterich (ICLR 2019, arXiv:1903.12261)](https://arxiv.org/abs/1903.12261) made the gap measurable with ImageNet-C: fifteen corruption types × five severities, with a normalised mean corruption error (mCE). [Taori, Dave, Shankar, Carlini, Recht, Schmidt, "Measuring Robustness to Natural Distribution Shifts" (NeurIPS 2020, arXiv:2007.00644)](https://arxiv.org/abs/2007.00644) showed that accuracy on real-world shifts (ImageNet-V2, ObjectNet, ImageNet-A) correlates linearly with in-distribution accuracy *below* the diagonal — in other words, every ID-accuracy point you buy gets less than a point of OOD accuracy, and the gap stays essentially constant. The practical consequence: **you must measure OOD separately**, because no amount of ID improvement closes the gap. Chapter 05 is this story in depth.

### 3. Adversarial robustness and demographic fairness are first-class gates — not appendices

Every production CV system that a user can see, touch, or be classified by is a potential attack target and a potential fairness incident. [NIST AI 100-2 (2024)](https://doi.org/10.6028/NIST.AI.100-2e2023) gives you the adversarial taxonomy (evasion / poisoning / privacy / abuse × white-box / black-box × goal × knowledge). [MITRE ATLAS](https://atlas.mitre.org/) gives you the tactical / technique catalogue. [NIST FRVT Part 3 (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280) gives you the fairness methodology — per-demographic error-rate reporting at operating points. The right time to run these evaluations is **before** you ship, not after a press-cycle incident. Chapters 06 and 07 are the methodology; the exercises are the practice.

## The shipping artefacts the module produces

By the end of the module you will have authored (or sketched the contracts for) these artefacts:

- An **evaluation plan** — the metric per task, the slice set, the uncertainty-reporting discipline, the significance thresholds.
- A **corruption + distribution-shift report** — ImageNet-C mCE, ImageNet-A / ImageNet-R numbers, WILDS slices for applicable tasks, OOD flag thresholds.
- An **adversarial-robustness report** — RobustBench-style number against the attacks relevant to your threat model (Foolbox + ART run of PGD / AutoAttack / FGSM at defined ε), threat-model doc grounded in NIST AI 100-2 and MITRE ATLAS.
- A **demographic / fairness audit** — per-demographic FMR / FNMR (for face recognition) or per-demographic task-metric (for other CV tasks) at operating points, with the NIST-FRVT-style methodology.
- A **model card** and a **dataset card** — Mitchell et al. + Gebru et al., with CV-specific slice tables, failure-mode gallery, intended-use scope, and an OOD flag.
- A **risk-register packet** — the one-page summary that `ai-risk-engineer` consumes to add the model's residual-risk entry.

These are the governance surface that keeps the CV portfolio launch-safe when models ship on a weekly cadence.

## How this module sits in the track

- **Upstream**: [mod-103](../mod-103-detection-segmentation-tracking-production/) supplies the detection / segmentation / tracking models; [mod-105](../mod-105-vision-language-and-multimodal-models/) supplies the VLMs; [mod-106](../mod-106-generative-vision-and-diffusion/) supplies the generative models; [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) supplies the slice definitions and Datasheets.
- **Downstream**: [mod-109](../mod-109-cv-model-compression-and-edge-deployment/) consumes the eval-under-compression discipline; [mod-110 (perception)](../mod-110-perception-for-autonomous-systems/) and [mod-111 (CV verticals)](../mod-111-cv-verticals-medical-geospatial-industrial/) consume the robustness + fairness methodology at vertical depth; [mod-112 (staff scope)](../mod-112-staff-scope-cv-program-leadership/) consumes the model-card / risk-register surface.
- **Peer handoffs**: benchmark / statistical / calibration depth → `model-evaluation-engineer`; risk register → `ai-risk-engineer`; app-layer VLM harness → `ai-eval-engineer`.

## Recommended reading before chapter 02

| Reference | Read for | Time |
|---|---|---|
| [NIST AI Risk Management Framework 1.0 (2023)](https://www.nist.gov/itl/ai-risk-management-framework) | The governance framing the module fits inside | 90 min |
| [NIST AI 600-1 — Generative AI Profile (2024)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) | The AI RMF profile for generative CV | 60 min |
| Mitchell et al. — [Model Cards (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) | The model-card governance artefact | 60 min |
| Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) | The dataset-card governance artefact | 60 min |
| Hendrycks & Dietterich — [ImageNet-C (ICLR 2019, arXiv:1903.12261)](https://arxiv.org/abs/1903.12261) | The canonical common-corruption benchmark | 45 min |
| Taori et al. — [Measuring Robustness to Natural Distribution Shifts (NeurIPS 2020, arXiv:2007.00644)](https://arxiv.org/abs/2007.00644) | Why OOD must be measured separately | 60 min |
| [NIST FRVT Part 3 — Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280) | The demographic-differential methodology | 90 min |

## Summary

- The CV engineer owns the **evaluation, robustness, fairness, and safety gate**: the plan, the slices, the corruption / distribution-shift / adversarial sweeps, the demographic audit, the model card, and the risk-register handoff.
- The role **does not** own benchmark methodology depth (`model-evaluation-engineer`'s workstream), the risk-register operation (`ai-risk-engineer`'s workstream), the app-layer VLM harness (`ai-eval-engineer`'s workstream), or the MLOps gate infrastructure (`ai-infra-mlops`'s workstream).
- The module is structured around eight workstreams: core metrics, generative / VLM metrics, uncertainty / slices, corruption / shift, adversarial, fairness, cards, and the risk-register / app-eval handoff.
- Three load-bearing ideas: **aggregates hide long-tail collapse**, **ID accuracy does not predict OOD**, and **adversarial + fairness are first-class gates**.
- Deliverables by module end: evaluation plan, robustness report, adversarial report, fairness audit, model + dataset cards, and the risk-register packet.
- Next chapter: the detection / segmentation / tracking metric set — mAP, PQ, MOTA / IDF1 / HOTA.
