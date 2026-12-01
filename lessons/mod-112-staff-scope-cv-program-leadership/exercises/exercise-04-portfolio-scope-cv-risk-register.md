# exercise-04: Portfolio-Scope CV Risk Register

**Estimated effort:** 3 hours.

## Objective

Author the **portfolio-scope CV model-risk register** for the hypothetical CV organisation from exercise-01 (or a fresh pin), populate it for a ~10-model portfolio, generate the portfolio-correlation views that per-model Model Cards cannot surface, and author the two handoff contracts (with [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) and [`ai-infra-security`](../../../ai-infra-security-learning/)) that make the register compose with the organisation's broader risk work. This exercises chapter 05 end-to-end and composes with [mod-108 chapter 08](../../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) + [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).

## Prerequisites

- Chapters 01 + 05 of this module.
- Exercise-01 (the roadmap context and the organisation pin).
- [mod-108 chapter 08](../../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) (per-model Model Card + risk-register-entry format).
- [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md) (Datasheet-for-Datasets format).
- Awareness of [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework), [NIST AI 100-2 (2023)](https://doi.org/10.6028/NIST.AI.100-2e2023), [MITRE ATLAS](https://atlas.mitre.org/), [ISO/IEC 42001:2023](https://www.iso.org/standard/81230.html).

## Problem statement

### Part 1 — pin the portfolio

Pin at the top of your register document, extending the organisation from exercise-01:

- The portfolio of **~10 production CV models** (hypothetical is fine; shape them around the organisation you pinned). Each needs:
  - Name + version.
  - Modality (2D / 3D / video / VLM / diffusion / etc.).
  - Deployment target (server-side cloud GPU; edge Jetson / Core ML / OpenVINO / LiteRT / etc.).
  - Vertical (medical / autonomy / retail / industrial / geospatial / generative / etc.) and the jurisdictions it is deployed in.
  - Approximate age (which matters for cadence state).
  - 1-sentence intended use.

Make the portfolio heterogeneous enough that the portfolio-correlation views surface real concentrations:
- At least 3 models share one pretrained backbone (e.g., [DINOv2](https://arxiv.org/abs/2304.07193) ViT-L/14 or [SigLIP](https://arxiv.org/abs/2303.15343) SO400M).
- At least 2 models share one labelling vendor.
- At least 3 models share one inference-serving stack.
- At least 2 models are deployed in the EU and touch biometric-adjacent surfaces (so the AI-Act overlay surfaces).

### Part 2 — register schema

Author `01_schema.md`:

- The full schema from chapter 05 — identity fields, deployment fields, risk fields, monitoring fields, cadence fields, portfolio-correlation fields, audit-trail fields.
- Explicit choice of risk framings: IMDRF SaMD I–IV for medical rows; EU AI Act tier for biometric / human-centric rows; NIST AI RMF risk-characterisation for non-vertical rows; an internal RAG rating for everything.
- A structured machine-readable form (YAML / TOML / JSON schema is fine) so the register can live in version control and be queried.

### Part 3 — populate the register

Author `02_register/`:

- One row per model (`row_01.yaml` through `row_10.yaml` or similar), all schema fields populated.
- Where a field is genuinely uncertain for the hypothetical, write `<!-- needs-research: ... -->` instead of inventing (e.g., the backbone-source weights hash of a real pretrained backbone — cite the real release, not a fabricated hash).
- A `00_index.md` navigator naming every row + its risk tier + next-review date.

Be honest about failure modes: include at least one row that is **amber or red** at residual risk (e.g., a face-recognition system with documented per-demographic FMR disparity per [mod-108 chapter 07](../../mod-108-cv-evaluation-robustness-and-safety/) + [mod-111 chapter 06](../../mod-111-cv-verticals-medical-geospatial-industrial/)); one row whose next-review date has silently lapsed (as a worked example of the chapter-05 failure mode); and one row whose monitoring state is yellow and open-for-triage.

### Part 4 — portfolio-correlation views

Author `03_correlation_views/`:

- `backbone_concentration.md` — the matrix of pretrained-backbone × production-model-count + the blast-radius note per concentration. Call out whether the top concentration is deliberate or accidental and what the exposure is if the backbone needs replacement.
- `labelling_source_concentration.md` — the labelling-tool-and-vendor concentration + vendor-SLA-breach exposure.
- `jurisdiction_concentration.md` — the jurisdiction × model × highest-risk-tier matrix. The EU column lights up for biometric; the US-medical column for SaMD; etc. Cite the regulatory overlay(s) that apply.
- `compute_dependency_concentration.md` — the inference-pool × model matrix + the shared-infrastructure-outage exposure.
- `data_provenance_clusters.md` — the overlapping dataset-shards analysis + the licensing / consent / provenance exposure.

Each view's output is the specific portfolio-scope fact that the next quarterly review should discuss. The views are what makes this register **portfolio-scope** rather than a collection of per-model cards.

### Part 5 — the handoff contract with `ai-risk-engineer`

Author `04_handoff_ai_risk_engineer.md`:

- Named CV-register owner (hypothetical names are fine; or your own name if you are role-playing the seat).
- Named risk-engineer peer counterpart.
- Named governance analyst for compliance-track interactions.
- Schema version + the CV-specific extension fields on top of the org-wide schema.
- Quarterly review cadence dates — pin a specific date pattern (e.g., second Tuesday of the quarter-end month).
- Escalation thresholds — which residual-risk level escalates to the risk engineer by default; which to [`ai-infra-security`](../../../ai-infra-security-learning/); which to [`ai-governance-analyst`](../../../ai-governance-analyst-learning/).
- Incident-response contract — the paging order; the informational handshake.

The contract is a one-page document. It is **the thing the CV engineer and the risk engineer co-sign and keep in version control**; it is the dividing line that prevents the two registers from drifting.

### Part 6 — the handoff contract with `ai-infra-security`

Author `05_handoff_ai_infra_security.md`:

- Named CV-register owner + named `ai-infra-security` counterpart.
- The set of per-model security attestations the register carries:
  - Adversarial-robustness testing state + last-run date + thresholds (per [mod-108 chapter 05](../../mod-108-cv-evaluation-robustness-and-safety/) + [Foolbox](https://github.com/bethgelab/foolbox) / [ART](https://github.com/Trusted-AI/adversarial-robustness-toolbox) tooling).
  - Backbone-weights provenance (source, hash, release version) — cite real releases, not fabricated hashes.
  - Data-poisoning / model-poisoning posture (if the model retrains on user-generated data).
  - PII-exposure posture (if the model processes human imagery).
- Platform-scale security review cadence (semi-annual sweep).
- Security-incident escalation path (model-poisoning indicator; adversarial-sample campaign detected; PII-exposure incident; upstream backbone CVE).

### Part 7 — the operating cadence

Author `06_operating_cadence.md`:

- Weekly (technical owner): monitoring triage + incident log.
- Monthly (staff CV engineer, this role): schema scan for coming-due reviews + drift state + owner-rotation + dependency changes.
- Quarterly (joint with [`ai-risk-engineer`](../../../ai-risk-engineer-learning/)): full portfolio walk + correlation-view refresh + quarterly rollup (feeding chapter 04 audience 3 + 5).
- Annual (joint with risk engineer + [`ai-governance-analyst`](../../../ai-governance-analyst-learning/)): schema review + external-audit prep + tooling review.

For each cadence step, name the artefact produced (e.g., the quarterly rollup is a 2-page document; the annual review is a longer memo).

### Part 8 — one quarterly rollup, worked

Author `07_quarterly_rollup_YYYY_Q#.md` — a worked quarterly rollup as the output of running the operating cadence once on your populated register:

- Register state snapshot (how many models green / yellow / red).
- Portfolio-correlation highlights (the one or two concentrations the quarter surfaces).
- Incident summary.
- Open items + mitigation dates.
- Items escalated to peer tracks.

This rollup is the input to chapter 04 audience 3 (safety / risk briefing) and audience 5 (executive briefing). Make sure the voice + content align with the chapter-04 shapes.

## Requirements

1. **A pinned ~10-model CV portfolio** (Part 1) with intentional heterogeneity (shared backbone / labelling / serving / jurisdiction concentrations).
2. **A complete register schema** (Part 2) in machine-readable form + markdown doc.
3. **A populated register** (Part 3) with 10 rows, each with every schema field populated or marked `<!-- needs-research: ... -->`. At least one amber / red residual-risk row; at least one lapsed-next-review row; at least one yellow-drift row.
4. **Five portfolio-correlation views** (Part 4) each with its blast-radius note.
5. **Two handoff contracts** (Parts 5 + 6) co-signed (hypothetically) with the correct peer counterparts.
6. **An operating cadence** (Part 7) naming the artefacts each cadence step produces.
7. **One worked quarterly rollup** (Part 8) that would feed chapter 04 audience 3 + 5 directly.

## Starter guidance

- **Make the portfolio heterogeneous on purpose.** A register where every row is a different modality in a different vertical with a different backbone has nothing to say at portfolio scope. Design concentrations in so the correlation views surface them.
- **Honesty about risk is the exercise.** The worst anti-pattern is a register where every row is "all green." A real portfolio has amber + red rows; the exercise is to name them in a form the risk engineer can aggregate, not to hide them.
- **Backbone-weights provenance matters.** Cite real pretrained-backbone releases ([facebookresearch/dinov2](https://github.com/facebookresearch/dinov2), [google-research/big_vision](https://github.com/google-research/big_vision) for SigLIP, [facebookresearch/segment-anything](https://github.com/facebookresearch/segment-anything), etc.) by name + release version. A hash you cannot defend to `ai-infra-security` is worse than `<!-- needs-research: ... -->`.
- **Next-review dates are never `TBD`.** Chapter 05 is explicit. The schema validator rejects rows with `TBD` without a documented reason. Honour this.
- **Portfolio-correlation views are the thing only this register produces.** Per-model Model Cards cannot. The views are the lesson of the exercise; spend proportional effort on them.
- **The handoff contracts are one page each.** Do not balloon them. A one-page contract gets read; a 10-page contract gets filed.
- **The operating cadence is operable.** For each step, "who looks at what, with what tool, with what output, on what schedule." A step that cannot be run by a competent peer in your absence is not a cadence step; it's a personal note.

## Acceptance criteria

A reviewer can:

1. Open `00_index.md` and get the portfolio in one glance.
2. Pick any row and trace the full schema (identity / deployment / risk / monitoring / cadence / correlation / audit-trail).
3. Open any correlation view and name the top portfolio-scope concentration + its blast-radius + whether it is deliberate or accidental.
4. Read the two handoff contracts and know exactly where the dividing line is between the CV register and the org-wide register + the security-posture layer.
5. Read the quarterly rollup and confirm it would compose into chapter 04 audience 3 + 5 briefings without further editing.
6. Confirm that at least one row is honestly amber / red and that the mitigation is dated + owned.

Self-check: imagine a backbone-level CVE is published for the pretrained backbone your portfolio concentrates on. How many register rows are affected? How quickly can you answer? If the answer takes more than 5 minutes, the backbone-concentration view (Part 4) is not doing its job.

## Stretch goals

- **Tooling implementation**: turn the register schema into a tiny Python tool (`register.py query --filter "residual_risk == red"`) that queries the YAML files. This is the integration layer that makes the register queryable against the monitoring tools (W&B / MLflow / Arize Phoenix / Fiddler / Evidently) in practice.
- **Correlation-view delta**: author a second snapshot of the register six months later (with hypothetical changes: two new models shipped, one retired, one backbone migration). Produce the correlation-view delta — what concentrations grew, what shrank.
- **Adversarial correlation view**: author a dedicated correlation view for the adversarial-robustness posture (which attack-class each row is tested against; where testing is stale; where testing has never been run). Hand this specifically to `ai-infra-security`.
- **Jurisdiction stress test**: imagine the organisation enters one new jurisdiction (e.g., Brazil, or California only, or Japan). What rows need re-review and in what order? How does the jurisdiction correlation view update?
- **External-auditor simulation**: a sceptical peer plays an external auditor; walks the register with questions like "show me the Model Card version that corresponds to the deployed model on row 5", "show me the inter-rater agreement for the labelling behind row 7", "show me the per-demographic FMR for row 9 as of the last review." Any chain-break is a finding; tighten.
