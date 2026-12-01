# The Staff-Scope CV Program Leadership Mandate

## Why this matters

Modules 101–111 of this track built the deep-CV technical craft: the perception-stack architecture (mod-101), the backbone + task-head choices (mod-102–106), the data + evaluation + compression discipline (mod-107–109), the autonomy and vertical slices (mod-110–111). All of them answered the question *"what does a staff CV engineer do inside one model, one project, one product?"*

This module answers the different question: *"what does a staff CV engineer do across the CV organisation — across teams, across platforms, across quarters, across a portfolio of production models, across the audiences that read and sign the work?"*

The gap between the two questions is the gap between **doing the staff-altitude work on one project** and **owning the staff-altitude program across many**. At level 40 the organisation is paying for the second. The first is necessary; the second is what justifies the title.

Five load-bearing pieces of work define the role at this altitude:

1. **Own the CV roadmap at multi-team scope.** Pick what the organisation **builds vs. adopts** across CV platforms (labelling, synthetic data, experiment tracking, model registry, inference serving, monitoring) and defend the call for 12–18 months forward. Chapter 02.
2. **Keep research currency as a staff obligation.** Run a monthly paper-reading cadence for the CV org across [CVPR](https://cvpr.thecvf.com/) / [ICCV](https://iccv.thecvf.com/) / [ECCV](https://eccv.ecva.net/) / [NeurIPS](https://neurips.cc/) / [ICLR](https://iclr.cc/); maintain a *"what moved this quarter"* changelog; translate selections into roadmap moves. Chapter 03.
3. **Brief across audiences.** Product (what the model can and cannot do), infra (capacity / latency / cost), safety / risk (model-card + residual-risk), regulator (vertical evidence packages from mod-110 / mod-111), executive (quarterly rollup). The templates must survive audit. Chapter 04.
4. **Own the portfolio-scope CV model-risk register.** Which production CV models are live, what their inherent / residual risk is, when they are next reviewed — operated on top of [Weights & Biases](https://wandb.ai/) / [MLflow](https://mlflow.org/) / [Arize Phoenix](https://phoenix.arize.com/) / [Fiddler](https://www.fiddler.ai/) / [Evidently](https://www.evidentlyai.com/) as the working toolset, with the risk contract to [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (peer, level 25) and [`ai-infra-security`](../../../ai-infra-security-learning/) (level 35). Chapter 05.
5. **Mentor the L25–L30 CV engineers in the organisation.** Set the technical bar, run design reviews, author the CV-engineer promotion rubric the org uses to level and promote. Chapter 06.

Each is a chapter in this module. Each produces a durable artefact — a roadmap document, a cadence template, a briefing pack, a risk register with named owners, a promotion rubric — that the organisation keeps using after the module ends.

## Where this role sits on the ladder

The level ladder relevant to this module:

- **Level 50** — [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) (org- and industry-wide ML technical direction, board-level framing).
- **Level 40 (this role)** — Computer Vision Engineer at staff altitude, CV-deep-specialist arm of the ML Engineering family.
- **Level 40 (peers)**:
  - [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) (generalist ladder counterpart — domain-agnostic staff-ML program).
  - [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/) (engineering-manager path — people-leadership counterpart).
  - [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (agentic systems counterpart).
  - [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/) (infra-architecture counterpart).
- **Level 35** — [`ai-infra-security`](../../../ai-infra-security-learning/) (deep ML / AI security at platform scale).
- **Level 30** — [`senior-ml-engineer`](../../../senior-ml-engineer-learning/), [`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/), [`ai-eval-engineer`](../../../ai-eval-engineer-learning/), [`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/), [`ai-infra-performance`](../../../ai-infra-performance-learning/), [`nlp-engineer`](../../../nlp-engineer-learning/).
- **Level 25** — [`ai-risk-engineer`](../../../ai-risk-engineer-learning/), [`training-pipeline-engineer`](../../../training-pipeline-engineer-learning/), [`ai-infra-mlops`](../../../ai-infra-mlops-learning/).
- **Level 20** — [`ml-engineer`](../../../ml-engineer-learning/).
- **Level 15** — [`ai-governance-analyst`](../../../ai-governance-analyst-learning/).
- **Level 10** — [`ai-infra-junior-engineer`](../../../ai-infra-junior-engineer-learning/).

Staff CV engineers typically have a direct-report-shaped working relationship with L25–L30 CV engineers (even in a flat team they are the technical-bar-raiser) and a peer-shaped working relationship with their engineering manager (typically `ai-infra-team-lead` at level 40 or a product-engineering manager). The dividing line with `ai-infra-team-lead`:

| Dimension | Staff CV engineer (this role) | `ai-infra-team-lead` (peer, L40) |
|---|---|---|
| Hiring loop | Technical interviewer, writes hiring-bar notes | Hiring-manager, owns the loop |
| Performance review | Technical-bar input + calibration | Owns review, owns the delivery narrative, signs |
| 1:1s with ICs | Technical mentorship, design review | Career growth, performance, interpersonal |
| Roadmap | Owns the technical content (what to build; build-vs-adopt) | Owns the delivery plan (who, when, dependencies) |
| Cross-team alignment | Technical architecture; peer-engineer boundary | People coordination; manager-to-manager boundary |
| Promotion packet | Author / co-author technical portion | Owner of packet, submits + defends |

A healthy CV organisation has one of each. The staff CV engineer never owns performance reviews or firing decisions; the engineering manager never signs the architecture.

The dividing line with `staff-ml-engineer`:

- The generalist staff-ML engineer owns the **domain-agnostic staff-ML program** (training infrastructure, platform choices, cross-domain ML standards, the ML culture of the engineering org at large).
- This role owns the **CV-specific staff program** (CV roadmap, CV platform build-vs-adopt, CV paper currency, CV risk register, CV promotion rubric).

Many organisations only have one of the two seats filled; the one who is in the seat owns both agendas until the second is staffed. In an org where both exist, the two meet regularly to prevent drift — the CV side adopts the generalist platform wherever it serves CV; the generalist side carves out CV-specific exceptions where the generic platform does not fit (3D data, synthetic data, labelling for medical / geospatial, edge-deploy stack from mod-109).

The dividing line with `principal-ml-engineer` (above):

- Principal owns **industry-wide direction** — where the field is going at a multi-year horizon, the board narrative, the strategic bets.
- Staff CV owns **the 12–18-month multi-team CV roadmap at the organisation**, the artefacts, and the mentorship.

A good staff CV engineer cites up to principal on direction and brings well-defended options; a principal cites down to staff on whose roadmap + risk register they are relying on for the CV estate.

## What "program leadership" actually covers in this module

Six chapters, one per load-bearing responsibility:

1. **This chapter — the mandate.** The role at staff altitude, the level-ladder boundaries up (principal, level 50), sideways (staff-ml-engineer, ai-infra-team-lead, both level 40), and down (senior-ml-engineer, ai-risk-engineer, ai-governance-analyst). What the chapter deliverables are.
2. **The CV roadmap at multi-team scope + build-vs-adopt across CV platforms** (chapter 02). The six platform layers (labelling / synthetic data / experiment tracking / model registry / inference serving / monitoring); the build-vs-adopt decision frame; the defensible 12–18-month horizon.
3. **Research currency — CVPR / ICCV / ECCV / NeurIPS / ICLR as a monthly cadence** (chapter 03). Reading-group operation; the "what moved this quarter" changelog; the roadmap-input loop; how to read papers at staff altitude without drowning.
4. **Cross-audience briefing** (chapter 04). Product, infra, safety / risk, regulator, executive templates — each with the audience's standard-of-evidence, the typical reader + reader context, the artefact shape, and the failure modes.
5. **Portfolio-scope CV model-risk register** (chapter 05). The register's schema; the inherent / residual-risk pattern; the working toolset (W&B / MLflow / Arize Phoenix / Fiddler / Evidently) and what each supplies; the risk contract with `ai-risk-engineer` (peer, level 25) and `ai-infra-security` (level 35).
6. **Mentorship + the CV-engineer promotion rubric** (chapter 06). Design-review discipline; the per-level rubric columns; calibration; the handoff of people-management work to `ai-infra-team-lead`.

Each chapter produces one durable artefact. The module's five exercises walk them out in practice — a roadmap document, a cadence operating template, a cross-audience briefing pack, a portfolio risk register, a promotion rubric — any of which can plug into a real organisation without further authoring.

## What this role does NOT do

The staff CV engineer's job is **leverage per-roadmap-slot**, not raw technical throughput. The failure modes at this altitude are almost always **doing someone else's job**:

- **Author the full board-level AI-strategy memo.** That is `principal-ml-engineer`'s job. The staff CV engineer **supplies** the CV slice of the strategy — the roadmap, the risk register, the capacity projection, the paper-currency rollup — and cites the boundary clearly. The failure pattern is to let the executive slide into the CV engineer's calendar because the principal seat is unfilled; the correct response is to flag the gap to the VP, offer to co-author the CV-specific portion of a principal-authored memo, and refuse to be the sole signer on an industry-wide direction piece.
- **Run engineering-manager work.** Performance reviews, hiring-loop ownership, headcount planning, team-splits, interpersonal mediation, time-off coordination, delivery-escalation management — these sit with `ai-infra-team-lead` (peer, level 40) or the product-engineering manager. The staff CV engineer **inputs to** reviews on technical bar, **interviews on** hiring loops as technical interviewer, **advises on** team-splits from a technical-architecture angle; the manager owns the decision. The failure pattern is the quiet drift where the staff engineer ends up doing calibration, delivery escalation, and 1:1 career-growth work because "the team needs it" — if that is the real need, the org needs a manager, not a staff IC doing manager-shaped work in disguise.
- **Author the full org-wide ML / AI risk register.** That is `ai-risk-engineer`'s portfolio — they aggregate across every production ML system in the organisation (CV, NLP, agentic, recommender, etc.). The staff CV engineer **owns the CV slice of the register** at portfolio depth (chapter 05) and hands it up with the fields the risk engineer's schema expects. The failure pattern is to design a CV-only register that doesn't compose with the org-wide one; the correct response is to adopt the risk-engineer's schema and augment with CV-specific fields where needed.
- **Author the full compliance program** for regulated vertical CV. That is `ai-governance-analyst` (peer, level 15) for AI-Act work and the regulatory-affairs lead (not an aicg track) for medical-device / AV-safety work. The staff CV engineer **authors the ML-engineering evidence slice** these peers consume (mod-110 chapter 08 for AV, mod-111 chapters 03 and 07 for medical + biometric). The failure pattern mod-111 names: the CV engineer writes the full Annex IV dossier; it is poorly-served because the ML engineer is not the governance expert.
- **Ship model code themselves at the rate of an IC.** The staff CV engineer **can ship code and should keep shipping enough to retain technical credibility** — but the leverage is in setting the standard, raising the bar on others' PRs, writing the architecture that unblocks three teams, not in beating the throughput of a senior engineer at an individual workstream. The failure pattern is the staff engineer who owns a hot training-script because they can tune it 5% better than anyone else; the opportunity cost of the code they should be writing (the standard, the rubric, the risk register, the build-vs-adopt call) is invisible but large.
- **Fight platform choices on personal taste.** Chapter 02 codifies this: when a build-vs-adopt call is close, the deciding factors are organisational fit, migration cost, maintenance burden, lock-in risk — not which tool the staff engineer personally prefers. The failure pattern is to burn roadmap time on a platform migration (W&B → MLflow, or vice versa) that saves nobody time; the correct response is to adopt the one already in use unless there is a specific, quantifiable, defended reason to switch.

The leverage of a staff CV engineer is in **the five artefacts** this module produces. Everything else is either shipping (level 30 craft) or management (level 40 engineering-manager craft).

## Four load-bearing ideas that run through the module

### 1. Artefacts, not meetings, are the shipping medium at this altitude

An L20 engineer's shipping unit is a PR. An L30 engineer's is a feature. An L40 CV engineer's is a **durable document that the organisation uses without the author in the room**:

- The roadmap defends a 12–18-month build-vs-adopt call that survives staff changes.
- The paper-reading cadence runs when the staff engineer is on PTO.
- The briefing pack is readable by a new PM, a new infra lead, a new auditor, a new VP who onboards after the author left.
- The risk register is audit-ready without the author re-authoring every line under audit.
- The promotion rubric calibrates when a new manager runs their first review cycle.

The test for whether an artefact is at staff altitude is **"can a competent peer pick this up, use it, and defend it without the author?"** If the answer is no, the document is a personal note dressed up as a program.

Chapter 04 is the specific chapter where this becomes visible — a briefing pack that only works when the author is present is not a briefing pack, it is a speaking engagement.

### 2. The staff CV engineer is a translator across five audiences, not an engineer with five modes

The five audiences from chapter 04 (product, infra, safety / risk, regulator, executive) read differently and sign on different terms:

- **Product** wants to know what the model **can and cannot do** at a feature level and what the capability roadmap unlocks.
- **Infra** wants latency / throughput / memory / cost projections and dependency on compute capacity decisions already in flight.
- **Safety / risk** wants residual-risk, failure-mode catalogue, mitigations, next-review date.
- **Regulator** wants the evidence package in the audit-standard template (FDA 510(k) / EU AI Act Annex IV / ISO 26262 / etc.) with provenance for every claim.
- **Executive** wants a one-page rollup that connects the quarter's work to the company's business bets, with go / no-go asks named.

The failure mode is to have one voice and change the slide-count. The successful mode is to internalise all five standards-of-evidence and ship the right artefact to the right audience, cross-linked for anyone who wants to drill down. Chapter 04 gives a template per audience; the exercise walks them end-to-end on one worked program.

### 3. The CV platform stack is a build-vs-adopt call, not a build-everything or adopt-everything decision

Six load-bearing CV platform layers come up in every CV organisation over 20 engineers:

1. **Labelling** — [Label Studio](https://labelstud.io/), [CVAT](https://www.cvat.ai/), [Scale Nucleus](https://scale.com/nucleus), [Roboflow](https://roboflow.com/), [SuperAnnotate](https://www.superannotate.com/), [Encord](https://encord.com/), [Supervisely](https://supervisely.com/), plus per-vertical specialists ([MONAI Label](https://github.com/Project-MONAI/MONAILabel), [3D Slicer](https://www.slicer.org/), [QGIS](https://qgis.org/)).
2. **Synthetic data** — [NVIDIA Isaac Sim / Omniverse](https://developer.nvidia.com/isaac-sim), [CARLA](https://carla.org/), [Applied Intuition](https://www.appliedintuition.com/), diffusion-based synthetic generation (per mod-106 and mod-107).
3. **Experiment tracking** — [Weights & Biases](https://wandb.ai/), [MLflow](https://mlflow.org/), [Neptune](https://neptune.ai/), [Comet](https://www.comet.com/), [TensorBoard](https://www.tensorflow.org/tensorboard), [Aim](https://aimstack.io/).
4. **Model registry** — [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html), [W&B Artifacts / Model Registry](https://docs.wandb.ai/guides/models/), [Hugging Face Hub](https://huggingface.co/docs/hub/index) private, [SageMaker Model Registry](https://docs.aws.amazon.com/sagemaker/latest/dg/model-registry.html), [Vertex AI Model Registry](https://cloud.google.com/vertex-ai/docs/model-registry/introduction).
5. **Inference serving** — [NVIDIA Triton](https://github.com/triton-inference-server/server), [Ray Serve](https://docs.ray.io/en/latest/serve/index.html), [TorchServe](https://pytorch.org/serve/), [KServe](https://kserve.github.io/website/), [BentoML](https://www.bentoml.com/), [NVIDIA Dynamo](https://github.com/ai-dynamo/dynamo), [Modal](https://modal.com/), [Replicate](https://replicate.com/) + the edge stack from mod-109 (ONNX Runtime, TensorRT, Core ML, OpenVINO, LiteRT).
6. **Monitoring** — [Arize Phoenix](https://phoenix.arize.com/) / [Arize AI](https://arize.com/), [Fiddler](https://www.fiddler.ai/), [Evidently](https://www.evidentlyai.com/), [WhyLabs](https://whylabs.ai/), [Datadog LLM Observability](https://www.datadoghq.com/product/llm-observability/), [Prometheus + Grafana](https://prometheus.io/) rolling your own.

Each layer has a build-vs-adopt question and each has a per-layer answer that is a function of the organisation's constraints — compute budget, data sensitivity, vendor-lock-in tolerance, team scale, vertical regulatory requirements. Chapter 02 is the decision frame; the chapter-02 exercise is a defended build-vs-adopt call across all six for one organisation.

### 4. Risk is cumulative at the portfolio, not the model

Each production CV model carries risk that is tracked on its individual Model Card ([mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md)). But the **organisation's risk is not the sum of per-model risks** — it is dominated by correlated failure modes, shared data provenance, shared backbone pretraining, shared inference infrastructure. A single pretrained backbone used across 15 production models in a portfolio is a single-point-of-failure if its training data is discovered to have a problem (consent, bias, poisoning, licensing).

The portfolio-scope risk register surfaces these correlations in a way per-model Model Cards do not. Chapter 05 is the register design; chapter 05 also names the dividing line to `ai-risk-engineer` — the CV-engineer register is the CV slice of the org-wide register, with CV-specific fields (ODD, sensor-mix, latency class, edge-deploy target) and a schema the risk engineer's aggregation can consume. The failure pattern is the staff CV engineer who keeps a private spreadsheet; the correct answer is the register exists as a first-class artefact and the risk engineer and the staff CV engineer meet quarterly to reconcile their rows.

## The shipping artefacts the module produces

By the end of the module you will have authored:

- A **12–18-month CV roadmap for one hypothetical CV organisation** with a defended build-vs-adopt call across all six platform layers (exercise-01).
- A **monthly CV paper-reading cadence operating template** with the read list, the triage rubric, the changelog format, and the roadmap-input loop (exercise-02).
- A **cross-audience briefing pack** for one in-flight CV program — product memo, infra capacity projection, safety / residual-risk memo, regulator evidence pack, executive one-pager — all five, cross-linked (exercise-03).
- A **portfolio-scope CV model-risk register** (initial state + schema + operating cadence) wired to one of W&B / MLflow / Arize Phoenix / Fiddler / Evidently with the handoff contract to `ai-risk-engineer` drawn (exercise-04).
- A **CV-engineer promotion rubric for the organisation** spanning L20 → L40 with defended per-level column criteria, plus a design-review template and a mentorship-cadence template (exercise-05).

The five artefacts compose into the shipping shape of a CV-staff seat.

## How this module sits in the track

- **Upstream**: every module 101–111 supplies the technical craft the program-leadership artefacts sit on top of. In particular:
  - [mod-101](../mod-101-cv-role-and-perception-stack-architecture/) sets the paper-reading cadence that chapter 03 operationalises.
  - [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/) + [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/) supply the Model Card + Dataset Card + risk-register entry format the portfolio-scope register (chapter 05) composes.
  - [mod-110 chapter 08](../mod-110-perception-for-autonomous-systems/) + [mod-111 chapter 03](../mod-111-cv-verticals-medical-geospatial-industrial/) + [mod-111 chapter 07](../mod-111-cv-verticals-medical-geospatial-industrial/) supply the regulator-facing evidence packages chapter 04 inherits from.
- **Downstream**: [project-103](../../projects/project-103-end-to-end-vertical-perception-system/) composes this module's artefacts (roadmap framing, briefing pack, portfolio risk-register entry, mentorship note) with a vertical-specific perception system end-to-end.
- **Peer handoffs**:
  - Board-level + industry-wide direction → [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) (level 50).
  - Engineering-manager work (hiring, performance, headcount) → [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/) (peer, level 40).
  - Generalist domain-agnostic staff-ML program → [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) (peer, level 40).
  - Org-wide AI risk register → [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (peer, level 25).
  - Platform-scale ML / AI security → [`ai-infra-security`](../../../ai-infra-security-learning/) (level 35).
  - Governance / compliance program at the organisation → [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) (peer, level 15).

## Recommended reading before chapter 02

| Reference | Read for | Time |
|---|---|---|
| Will Larson — [*Staff Engineer: Leadership beyond the management track* (2021)](https://staffeng.com/book/) | The canonical reference for the staff-IC role shape | 3 hours |
| Tanya Reilly — [*The Staff Engineer's Path* (O'Reilly 2022)](https://www.oreilly.com/library/view/the-staff-engineers/9781098118723/) | Operationalises the staff-IC role (big-picture / execution / level-up) | 4 hours |
| Camille Fournier — [*The Manager's Path* (O'Reilly 2017)](https://www.oreilly.com/library/view/the-managers-path/9781491973882/) | Boundary to the engineering-manager counterpart (chapter 06 cites) | 3 hours (chapters 3–7) |
| Google — [*Testing on the Toilet* / *Engineering Practices* (open)](https://google.github.io/eng-practices/) | Cross-industry calibration on what "staff-quality" code review looks like | 1 hour |
| [FDA — AI/ML-Enabled Medical Devices list](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices) | What a CV portfolio-under-regulation actually looks like in practice | 30 min |
| [EU AI Act — final text (OJ 2024/1689)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj) | The regulation the regulator-audience column in chapter 04 is written against | 2 hours (skim) |
| [NIST AI Risk Management Framework (AI RMF 1.0)](https://www.nist.gov/itl/ai-risk-management-framework) + [AI RMF Generative AI Profile (NIST AI 600-1, July 2024)](https://nvlpubs.nist.gov/nistpubs/ai/NIST.AI.600-1.pdf) | The common reference the chapter-05 risk register schema composes with | 2 hours |
| [ISO/IEC 42001:2023 — AI management systems](https://www.iso.org/standard/81230.html) | The AI-MS standard many organisations align their AI-governance program to | 1 hour (skim) |

## Summary

- The staff CV engineer at level 40 owns a **program**, not a project: a 12–18-month CV roadmap, a research-currency cadence, cross-audience briefings, a portfolio risk register, and the CV-engineer promotion rubric.
- The role sits with boundaries up to [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) (level 50) on industry-wide direction and sideways to [`staff-ml-engineer`](../../../staff-ml-engineer-learning/) (generalist staff-ML) and [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/) (engineering-manager path), both at level 40.
- Four load-bearing ideas run through the module: **durable artefacts are the shipping medium**; **the role translates across five audiences**; **the CV platform stack is a build-vs-adopt call per layer**; **risk is cumulative at the portfolio, not the model**.
- Deliverables: CV roadmap, paper-reading cadence, cross-audience briefing pack, portfolio-scope risk register, promotion rubric.
- Next chapter: the CV roadmap at multi-team scope and the build-vs-adopt call across the six CV platform layers.
