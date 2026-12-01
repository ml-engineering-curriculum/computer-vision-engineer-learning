# The Portfolio-Scope CV Model-Risk Register

## Why this matters

[mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) covered the **per-model** Model Card + Dataset Card + risk-register entry. Every production CV model has one. The staff-altitude question is the one level up: **across the portfolio of production CV models, what is the organisation's current state, where is the risk concentrated, and what happens next?**

Per-model artefacts alone don't answer this. A 15-model portfolio might have 15 "all green" Model Cards and still be in an organisation-level unsafe state because:

- **Thirteen of the fifteen share the same pretrained backbone** (ConvNeXt-L, or [DINOv2](https://arxiv.org/abs/2304.07193), or [SigLIP](https://arxiv.org/abs/2303.15343)) — a backbone-level data issue (licensing dispute, discovered training-data leakage, adversarial-robustness finding) takes out 13 production surfaces.
- **Eight of the fifteen depend on the same labelling vendor** whose adjudication protocol just changed.
- **Three face-recognition and biometric-adjacent systems** are deployed in jurisdictions where [EU AI Act Article 5](https://artificialintelligenceact.eu/article/5/) prohibitions or [BIPA (Illinois)](https://www.ilga.gov/legislation/ilcs/ilcs3.asp?ActID=3004) consent requirements apply, and no single legal reviewer is tracking the aggregate exposure.
- **Six models' retraining cadences are coming due the same week**, and the single [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) peer cannot service the review queue.
- **Five of the fifteen have next-review dates that have silently passed** because the `TBD` in the register was never updated.

These are **portfolio-scope** facts. No per-model card surfaces them. The staff CV engineer's job is to **own the register that does**, operate it on a cadence, and run the contract with the peers who aggregate across the whole organisation ([`ai-risk-engineer`](../../../ai-risk-engineer-learning/) at level 25) and the ones who own the platform-scale security posture ([`ai-infra-security`](../../../ai-infra-security-learning/) at level 35).

This chapter walks the register's schema, its working toolset ([Weights & Biases](https://wandb.ai/), [MLflow](https://mlflow.org/), [Arize Phoenix](https://phoenix.arize.com/), [Fiddler](https://www.fiddler.ai/), [Evidently](https://www.evidentlyai.com/)), and the handoff contracts. The exercise (exercise-04) is to author the register itself for a hypothetical CV portfolio with ~10 production models.

## The schema — what a register row contains

A portfolio-scope CV risk-register row has this shape, extending the per-model [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) entry:

### Identity fields

- **Row ID**. Stable identifier (`RR-2026-01-liverseg`).
- **System name + version**. Current deployed version (`LiverSegAI v1.2`).
- **Model Card URL**. Link into the model registry (per chapter 02).
- **Dataset Card URL**. Link into the dataset-versioning system (per [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)).
- **Business owner**. The product owner on the business side.
- **Technical owner**. The L25–L30 CV engineer responsible for the model's day-to-day care.
- **Risk-register reviewer**. The staff CV engineer (this role) or delegate.
- **Governance / RA liaison**. The governance analyst or regulatory-affairs lead for this product (per [mod-111 chapter 07](../mod-111-cv-verticals-medical-geospatial-industrial/)).

### Deployment fields

- **Vertical / domain**. Medical / autonomy / retail / industrial / geospatial / etc. (Drives which regulatory regime applies.)
- **Jurisdictions deployed**. US / EU / UK / Canada / Japan / Brazil / etc. Each carries a different regulatory overlay.
- **Deployment target**. Server-side (cloud GPU / cloud CPU); edge (Jetson / Core ML / OpenVINO / mobile); on-prem clinical workstation; embedded.
- **Deployed-model lineage pointer**. The specific registered model version currently serving — a single-click trace to the training run and the eval report.

### Risk fields

- **Intended use + ODD**. One-paragraph statement of what the model is for and what population / operating-conditions it covers — matches the Model Card's intended-use section verbatim.
- **Inherent risk rating**. The risk assuming no mitigations — a per-organisation rubric (chapter-05 exercise asks you to author one if your org does not have one). Common framings:
  - FDA / IMDRF SaMD category I–IV (medical).
  - EU AI Act unacceptable / high-risk / limited-risk / minimal-risk.
  - [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework) MAP function's risk-characterisation output.
  - An internal RAG (red-amber-green) rating on likelihood × impact.
- **Known failure modes**. Three-to-five failure modes with observable descriptions, matched to the Model Card's failure-mode catalogue.
- **Mitigations in place**. Confidence thresholding; human-in-the-loop review; audit-logging; staged rollout; etc. Each mitigation with a measurement that shows it is live.
- **Residual risk rating**. The risk after mitigations — same scale as inherent risk.
- **Residual-risk acceptance**. Who signed off that the residual risk is acceptable (business owner + governance liaison + risk engineer); when.

### Monitoring fields

- **Monitoring stack**. Which of [Arize Phoenix](https://phoenix.arize.com/) / [Fiddler](https://www.fiddler.ai/) / [Evidently](https://www.evidentlyai.com/) / internal is watching this model.
- **Drift signals + thresholds**. The specific drift signals being tracked (input-distribution, output-distribution, label-delayed accuracy, fairness-slice drift, latency / throughput) and the alert thresholds.
- **Last-observed drift state**. Green / yellow / red as of last review.
- **Alert channel + on-call owner**. Where the alert fires + who responds.

### Cadence fields

- **Last review date**. When this row was last reviewed by the register-review cadence.
- **Next review date**. When it will next be reviewed. Never `TBD`.
- **Review type**. Routine (cadence-driven) / incident-triggered / drift-triggered / regulatory-driven.
- **Retraining cadence**. Scheduled retraining frequency + the PCCP scope (per [mod-111 chapter 03](../mod-111-cv-verticals-medical-geospatial-industrial/03-fda-samd-gmlp-pccp-ml-engineering-slice.md)) if applicable.

### Portfolio-correlation fields

**These are the fields that make this a portfolio-scope register, not a per-model one.**

- **Backbone / foundation-model dependency**. The pretrained backbone + weights version. If 13 rows share a backbone, a backbone-level event affects 13 rows.
- **Labelling-source dependency**. The labelling tool + vendor. If multiple rows share a labelling-vendor and the vendor's adjudication protocol changes, the dependency surfaces.
- **Serving-infrastructure dependency**. The inference server + version. Shared-serving outages are portfolio-scope events.
- **Compute-pool dependency**. The compute pool (training + serving). Capacity exhaustion is a portfolio-scope event.
- **Data-provenance clusters**. Multiple models trained on overlapping dataset shards share any dataset-level risk (licensing dispute, provenance concern, consent revocation).

### Audit-trail fields

- **Change log**. Every change to the row (new mitigation added, residual risk re-rated, next-review date advanced) with date + author.
- **Incident log**. Production incidents (model failure, drift detection firing, user complaint, regulator interaction) with RCA pointer.

## The working toolset — what each tool supplies

The register is a **document plus a data pipeline**. The document is the audit-visible artefact; the data pipeline is the live feeds that keep the register's fields current. Five tools are the working set.

### Weights & Biases

[W&B](https://wandb.ai/) supplies:
- The **training-run provenance** (hyperparameters, code hash, data hash, metrics). The register's deployed-model lineage pointer resolves into the W&B run that produced the artifact.
- The **model registry** (versions, stages, aliases).
- The **artifact graph** that lets a reviewer trace a deployed model back through its training data and up to its pretraining backbone — the portfolio-correlation fields are queryable here when the artifact graph is well-maintained.
- **Reports** as the shareable, dated snapshots of a model's eval state.

The register queries W&B for: the lineage pointer, the current-stage version, the training-run date, the artifact-dependency graph.

### MLflow

[MLflow](https://mlflow.org/) supplies the same shape as W&B — tracking, model registry, lineage — with the specific property of being **fully open-source and self-hostable**, which is often the deciding factor for organisations with strict data-residency requirements (medical-imaging under HIPAA / PHI constraints; AV organisations under customer-data agreements; defence-adjacent organisations under export controls).

The register's choice between W&B and MLflow follows chapter 02's build-vs-adopt call; the register schema is **tool-agnostic** and composes with either.

### Arize Phoenix (and Arize AI)

[Arize Phoenix](https://phoenix.arize.com/) is the OSS tracing + evaluations tool; [Arize AI](https://arize.com/) is the hosted enterprise monitoring platform. For the register:

- **Phoenix** supplies the per-request trace capture, the eval-run tracking, the embeddings-drift visualisation. Strong fit for CV × VLM hybrid pipelines where the trace (image → embedding → VLM → structured output) needs tracking.
- **Arize AI** supplies the production monitoring dashboards + alerts for drift in embeddings space + per-slice performance drift + fairness-slice tracking. The register's **"last-observed drift state"** field pulls from Arize.

### Fiddler

[Fiddler](https://www.fiddler.ai/) specialises in monitoring + explainability + per-slice performance. For CV specifically, Fiddler's embeddings-drift and per-slice-fairness monitoring compose well with the fields the register tracks.

### Evidently

[Evidently](https://www.evidentlyai.com/) is the OSS Python library for in-pipeline drift + data-quality reports. The register's live drift feeds often come from Evidently reports running in the inference pipeline and emitting metrics to Prometheus / Grafana / Datadog / the organisation's observability stack. Evidently is lighter than Arize / Fiddler and composes with the organisation's existing observability — a common pattern for organisations that don't want a second observability stack.

### The decision pattern — which tool for which field

A pragmatic combination:

| Register field | Tool that supplies it |
|---|---|
| Training-run provenance; artifact graph; backbone-dependency | [MLflow](https://mlflow.org/) or [W&B](https://wandb.ai/) (whichever the org chose in chapter 02) |
| Model lineage + stage + current version | Model registry (part of the above) |
| Per-request inference trace | [Arize Phoenix](https://phoenix.arize.com/) (if OSS-first) or Datadog / internal (if existing observability dominates) |
| Production drift signals | [Evidently](https://www.evidentlyai.com/) in-pipeline → Prometheus / Datadog, or [Arize AI](https://arize.com/) / [Fiddler](https://www.fiddler.ai/) hosted |
| Per-slice fairness tracking | [Fiddler](https://www.fiddler.ai/) or [Arize AI](https://arize.com/), or [Evidently](https://www.evidentlyai.com/) + custom plots |
| Business-owner / RA liaison / cadence | The register itself (document in version control) |

**The register is not a product bought from a vendor.** It is a **document plus the glue code that queries the tools above**. The vendor products supply the feeds. The schema + the cadence + the handoff contract are the staff engineer's artefacts.

## The handoff contract with `ai-risk-engineer`

The portfolio-scope CV register is **the CV slice of the organisation-wide AI risk register**. The organisation-wide register is owned by [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (peer, level 25). The contract:

### What the staff CV engineer owns

- The **CV register's content**: every production CV model represented; every field current; every next-review date respected.
- The **CV-specific fields** that the generic schema may not have: ODD, sensor-mix, latency class, edge-deploy target, backbone lineage, vertical regulatory overlay.
- The **quarterly review cadence** (below) — the schedule under which rows are reviewed, residual risk re-rated, next-review dates advanced.
- The **CV incident triage** — when a drift signal fires or a production incident is reported, the staff CV engineer triages and either (a) handles it as a routine model-management issue or (b) escalates to the risk engineer and / or `ai-infra-security` and / or governance.

### What the risk engineer owns

- The **organisation-wide register schema**. The CV register extends this schema with CV-specific fields but does not conflict with it.
- The **aggregation + portfolio-view across tracks**. Correlated risk across CV + NLP + agentic + recommender is the risk engineer's view; the CV staff engineer supplies the CV rows in a schema the aggregation can consume.
- The **sign-off authority on residual-risk acceptance** above an organisation-level threshold. Below the threshold, the CV staff engineer's sign-off is sufficient; above, escalate.
- The **external-auditor handoff**. When an external auditor (regulator, insurance, board-audit-committee) wants a risk-register view, the risk engineer is the point-of-contact; the CV engineer is the subject-matter escalation.

### The interface document

A one-page **CV-register handoff contract**:

- Named CV-register owner (staff CV engineer).
- Named risk-engineer peer counterpart.
- Named governance analyst for compliance-track interactions.
- Schema version + extension fields the CV register adds.
- Quarterly review cadence dates (the CV engineer closes; the risk engineer reviews the rollup).
- Escalation thresholds (which residual-risk level escalates to the risk engineer by default; which escalates to `ai-infra-security` for platform-security implications; which escalates to governance for regulatory implications).
- Incident-response contract (who is paged when, in what order, with what information).

Chapter 05 exercise authors this document end-to-end.

## The handoff contract with `ai-infra-security`

[`ai-infra-security`](../../../ai-infra-security-learning/) (level 35) owns deep ML / AI security at platform scale. The CV register's intersection with their work:

- **Adversarial robustness posture** of each production CV model (per [mod-108 chapter 05](../mod-108-cv-evaluation-robustness-and-safety/)). The register carries a field for the current adversarial-robustness testing state — when it was last run, what thresholds it holds against. `ai-infra-security` reviews the aggregate and surfaces portfolio-scope adversarial findings.
- **Model-supply-chain integrity**. Pretrained-backbone provenance (where the weights came from, who signed them, whether they match a published hash, whether any supply-chain compromise has been reported against the source). `ai-infra-security` owns the platform-scale supply-chain hygiene; the register carries the per-model attestation ("backbone = DINOv2 ViT-L/14; weights hash = sha256:...; source = facebookresearch/dinov2 release v1.0").
- **Data-poisoning + model-poisoning posture**. Where CV models are retrained on user-generated data, the poisoning-attack surface ([NIST AI 100-2 (2023)](https://doi.org/10.6028/NIST.AI.100-2e2023), [MITRE ATLAS](https://atlas.mitre.org/)) is non-trivial. `ai-infra-security` owns the platform-level detection + response; the register carries the per-model posture.
- **Privacy / PII exposure posture**. For CV systems that process human imagery (biometric, medical, retail), the PII-exposure posture is a security concern. `ai-infra-security` owns the platform-level DLP; the register carries the per-model contract (what PII the model sees, what it logs, how long, with what access control).

### The interface document

A matching one-page **CV-register × security contract**:

- Named CV-register owner + named `ai-infra-security` counterpart.
- The set of per-model security attestations the register carries.
- The platform-scale security review cadence (typically semi-annual portfolio sweep).
- Incident-escalation path for security-specific events (model-poisoning indicator, adversarial-sample campaign detected, PII-exposure incident, upstream backbone CVE).

## The operating cadence

The register is an **operated** artefact, not a one-time write-up. A production cadence:

### Weekly (owner: technical owner of each row)

Light-weight: check the monitoring dashboard; triage any drift signals; log any incidents. 10 minutes per model per week. The register's "last-observed drift state" field updates from monitoring, not from manual entry.

### Monthly (owner: staff CV engineer)

Scan the register for:
- Rows whose next-review date is coming due in the next 60 days — schedule the review slot.
- Rows whose drift state has deteriorated — trigger an interim review.
- Rows whose technical owner has rotated — reassign.
- Rows whose backbone / data / infrastructure dependency has changed — re-evaluate.

30–45 minutes per month.

### Quarterly (owner: staff CV engineer + ai-risk-engineer joint)

The full portfolio review:
- Walk every row.
- Confirm residual-risk rating + next-review date for each.
- Review portfolio-correlation fields — are backbone / labelling / infra dependencies concentrated beyond the organisation's tolerance?
- Review incident log for the quarter.
- Produce the quarterly rollup for the safety / risk briefing (chapter 04 audience 3) and the executive briefing (chapter 04 audience 5).
- Co-author the register's quarterly diff with the risk engineer.

2–4 hours per quarter.

### Annual (owner: staff CV engineer + risk engineer + governance analyst joint)

- Full schema review — do the fields still match what the organisation needs?
- Full external-audit prep — is the register audit-ready?
- Full tooling review — is the working toolset (W&B / MLflow / Arize / Fiddler / Evidently) still the right fit?

Half a day per year.

## Portfolio-correlation analysis — the view that only this register supplies

The portfolio-correlation fields deserve a per-quarter explicit view:

### Backbone-concentration view

A matrix: pretrained-backbone × production-model-count. The top-concentration backbones are the organisation's highest-blast-radius single points of failure. Example framing:

| Backbone | Models | Portfolio-impact if backbone needs replacement |
|---|---|---|
| [DINOv2 ViT-L/14](https://arxiv.org/abs/2304.07193) | 8 | 8 retrainings × ~60 GPU-days each = 480 GPU-days + 8 Model Card refreshes + 8 risk-register row re-reviews |
| [SigLIP SO400M](https://arxiv.org/abs/2303.15343) | 4 | Smaller, but includes the production VLM + 3 downstream consumers |
| [ConvNeXt-L](https://arxiv.org/abs/2201.03545) | 2 | Isolated; retrainable in ~2 weeks |
| [SAM 2 (Hiera-L)](https://ai.meta.com/sam2/) | 3 | Segmentation stack; retrainable in ~3 weeks |

**The staff engineer's question**: is the concentration deliberate (yes — DINOv2 is the current best open-weight self-supervised backbone, we chose it, we accept the concentration) or accidental (no — three teams independently reached for the same backbone because it was easy)? The former is defensible; the latter is a tech-debt row.

### Labelling-source concentration view

Same matrix for labelling tools + vendors. A vendor-level dispute (vendor shutdown, SLA breach, pricing shift) across 8 labelling pipelines is a portfolio event.

### Jurisdiction-concentration view

A matrix: jurisdiction × model-count × highest-risk-tier-in-that-jurisdiction. The EU column lights up if any biometric-adjacent model is deployed there; the US-medical column lights up if any SaMD row is live. This is the view [`ai-governance-analyst`](../../../ai-governance-analyst-learning/) consumes to size the org-wide compliance program.

### Compute-dependency view

Which inference compute pool each production model depends on. A pool-exhaustion event (H100 capacity crunch, cloud region outage) hits the models in that pool simultaneously. Latency SLOs stated per-model miss the shared-infrastructure correlation.

## Common failure modes to prevent

1. **The "spreadsheet of truth" failure.** The register is a spreadsheet nobody can meaningfully query; the portfolio-correlation views are impossible to generate; the cadence dies. Prevention: **store the register in version control as structured data** (YAML / TOML per row, or a single registry database); build the derived views as queries / reports.
2. **The "fields update themselves silently" failure.** Monitoring tool updates the drift state; the staff engineer never notices; the row is green on the dashboard and amber in reality. Prevention: **the monthly scan explicitly reads the register's fields**; dashboards are not the register, they are inputs to the register's review.
3. **The "next review = TBD" failure.** A row goes to `TBD` and drifts forever. Prevention: **no row ships with `TBD`**; the register-schema validator rejects rows with a missing or past next-review date without a documented reason.
4. **The "risk engineer has their own register" failure.** The CV engineer maintains their register; the risk engineer maintains theirs; the two drift. Prevention: **the handoff contract is explicit** (section above); the CV register IS a schema-compatible slice of the org-wide one.
5. **The "security peer is surprised by the inventory" failure.** The CV engineer runs the register; `ai-infra-security` has never seen it; a backbone-CVE lands and the inventory of affected systems takes a week to pull. Prevention: **the security-handoff contract names the semi-annual sweep** and the `ai-infra-security` peer has read-access to the register.

## The shipping artefact — the register + the two handoff contracts

The exercise (exercise-04) produces three artefacts:

1. **The register** — populated for a hypothetical CV portfolio (~10 production models), with every schema field filled, the portfolio-correlation views generated, the quarterly rollup authored.
2. **The CV-register × ai-risk-engineer handoff contract** — the one-pager above.
3. **The CV-register × ai-infra-security handoff contract** — the matching one-pager.

The register is the deliverable; the handoff contracts are what make it compose with the organisation.

## Summary

- The portfolio-scope CV model-risk register is **the CV slice of the organisation's AI risk register**, extended with CV-specific fields (ODD, sensor-mix, latency class, edge-deploy target, backbone lineage) that the generic schema doesn't carry.
- Each row carries identity / deployment / risk / monitoring / cadence / portfolio-correlation / audit-trail fields; the portfolio-correlation fields are the ones that make this register qualitatively different from per-model Model Cards.
- The working toolset — [Weights & Biases](https://wandb.ai/), [MLflow](https://mlflow.org/), [Arize Phoenix](https://phoenix.arize.com/), [Fiddler](https://www.fiddler.ai/), [Evidently](https://www.evidentlyai.com/) — supplies the live feeds; the register is a document + the glue code that queries them.
- Two handoff contracts: with [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (peer, level 25) on the org-wide aggregation + sign-off; with [`ai-infra-security`](../../../ai-infra-security-learning/) (level 35) on adversarial-robustness + supply-chain + poisoning + PII postures.
- Operating cadence: weekly technical-owner scan; monthly staff-engineer scan; quarterly joint portfolio review; annual schema + tooling + audit review.
- Portfolio-correlation views (backbone / labelling / jurisdiction / compute concentration) are the deliverable only this register produces — per-model cards cannot surface them.
- Next chapter: mentorship of L25–L30 CV engineers and the CV-engineer promotion rubric the staff engineer authors for the organisation.
