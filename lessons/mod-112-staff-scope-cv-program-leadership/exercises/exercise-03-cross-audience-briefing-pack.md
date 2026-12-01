# exercise-03: Cross-Audience Briefing Pack

**Estimated effort:** 3 hours.

## Objective

Compose the **full cross-audience briefing pack** — product, infra, safety / risk, regulator, executive — for one in-flight CV program, with a shared source-of-truth hub and five derived briefings cross-linked back to it. The deliverable is a folder another staff engineer, a VP, an auditor, or a sibling-track staff engineer can land on at any of the five briefings and navigate the rest from there. This exercises chapter 04 end-to-end and composes with exercise-01 (the roadmap context) + exercise-04 (the register the safety / risk briefing filters).

## Prerequisites

- Chapters 01 + 04 of this module.
- Exercise-01 (the roadmap — the hub pulls from the roadmap row the in-flight program corresponds to).
- Familiarity with at least one vertical evidence package ([mod-110 chapter 08](../../mod-110-perception-for-autonomous-systems/) for AV, [mod-111 chapters 03 + 07](../../mod-111-cv-verticals-medical-geospatial-industrial/) for medical + biometric).
- [mod-108 chapter 08](../../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) + [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md) for the Model Card + Dataset Card patterns.

## Problem statement

### Part 1 — pick the in-flight CV program

Pick one concrete CV program from the roadmap of the organisation you pinned in exercise-01 (or a fresh pin if you're doing this exercise standalone). The program must be specific enough that all five audiences have real content to consume. Suggested shapes:

- The medical-imaging segmentation device from [mod-111 chapter 03 exercise-02](../../mod-111-cv-verticals-medical-geospatial-industrial/)'s LiverSegAI / KidneyQuant.
- A production AV perception stack upgrade (e.g., swapping in a new BEV backbone per [mod-110 chapter 03](../../mod-110-perception-for-autonomous-systems/)).
- An industrial-inspection production deployment (per [mod-111 chapter 06](../../mod-111-cv-verticals-medical-geospatial-industrial/)'s anomaly-detection recipe).
- A VLM-powered product feature (per [mod-105](../../mod-105-vision-language-and-multimodal-models/) + [mod-106](../../mod-106-generative-vision-and-diffusion/) composition).
- A face-recognition deployment with the NIST FRVT reporting discipline per [mod-108 chapter 07](../../mod-108-cv-evaluation-robustness-and-safety/) + biometric regulation per [mod-111 chapter 07](../../mod-111-cv-verticals-medical-geospatial-industrial/).

Pin at the top of your hub document:

- Program name + 1-paragraph intent + target quarter for shipping.
- Which roadmap row (from exercise-01) this belongs to.
- Which production model(s) are in scope.
- The relevant regulatory overlay (if any).
- Currently open major questions / asks.

### Part 2 — author the source-of-truth hub

Author `00_hub.md`:

- **Program overview** — 2 paragraphs. Written neutrally; both the PM and the auditor should be able to read it without wincing.
- **Pointers to canonical artefacts**:
  - Roadmap row link (exercise-01).
  - Model Card(s) link (would be stored in the org's model registry per chapter 02; link + version for the exercise).
  - Dataset Card(s) link ([mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)).
  - Risk-register row(s) link (from exercise-04 or placeholder).
  - Vertical evidence package link (if applicable — [mod-111 chapter 03](../../mod-111-cv-verticals-medical-geospatial-industrial/) or [mod-111 chapter 07](../../mod-111-cv-verticals-medical-geospatial-industrial/) style).
  - The paper-reading changelog entries that motivate the program (exercise-02).
- **Decision log (ADR-style)** — a short record of the top 3–5 technical decisions this program has made, with date + alternatives considered + reasoning.
- **Reconciled numbers** — the one authoritative table of "what is true about this program's performance / cost / risk" that every briefing cites. If the five briefings disagree numerically, this is the source of truth.
- **Change log** — a dated record of every change to the hub since it was authored.

The hub is **the artefact**; the five briefings are **views**.

### Part 3 — author `01_product.md`

The product-brief memo per chapter 04 audience 1. 2–3 pages, with:

- **Capability inventory** (table of models with: what they do in one sentence, what they do NOT do with named failure modes, the user-facing-quotable number with the operating-point caveat, next-quarter expected delta).
- **Roadmap moves affecting the product surface** — the chapter-04 "framed in user-facing terms" voice, not platform-layer voice.
- **Risk + regulatory gates** that affect what product can commit externally.
- **Boundary statement** — "this is the ML side; UX / copy / pricing goes to the product owner."

The audience is a PM reading this before a sprint review with a 15-minute window. Translate every mAP / IoU / FID number into a user-visible-outcome frame.

### Part 4 — author `02_infra.md`

The capacity-and-dependency brief per chapter 04 audience 2. 3–4 pages, with:

- **Training-compute projection** (per workload × per quarter; GPU-type + GPU-hours + storage + confidence interval).
- **Serving-compute projection** (per model × per deployment target; QPS + latency SLO + per-request compute budget + edge-fleet size).
- **Cost projection** (per quarter; the top 3 drivers; the step-changes).
- **Dependencies on infra decisions in flight** (explicit list with dates; who needs to decide what by when).
- **Escalation notes** for items outside the joint authority of this role + [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/).

Audience: an infra-platform lead, [`ai-infra-mlops`](../../../ai-infra-mlops-learning/), [`ai-infra-performance`](../../../ai-infra-performance-learning/). Precision matters here — the audience needs numbers they can plan against.

### Part 5 — author `03_safety_and_risk.md`

The safety / residual-risk memo per chapter 04 audience 3:

- **Register snapshot** — a filtered view of the register rows that touch this program (if you've completed exercise-04, link to its rows; otherwise, create a placeholder with the same schema).
- **Model-card deltas since last review** — per model; what changed, why, new residual-risk level, whether re-approval is triggered.
- **Incident log** since last review (hypothetical production incidents + RCA pointers — use real-world failure modes relevant to the modality: a face-recognition per-demographic FMR drift, a medical-imaging per-vendor performance regression, an AV perception corner-case detection miss).
- **Adversarial / security posture** — current state of adversarial-robustness testing ([NIST AI 100-2 (2023)](https://doi.org/10.6028/NIST.AI.100-2e2023), [MITRE ATLAS](https://atlas.mitre.org/)) + handoff to [`ai-infra-security`](../../../ai-infra-security-learning/).
- **Open risk items + mitigation plan** with named dates + owners.

Audience: [`ai-risk-engineer`](../../../ai-risk-engineer-learning/), [`ai-infra-security`](../../../ai-infra-security-learning/), [`ai-governance-analyst`](../../../ai-governance-analyst-learning/), legal. The required discipline is honest residual risk — the risk peer's aggregation needs the per-model inputs unshaded.

### Part 6 — author `04_regulator.md`

The regulator evidence-package index per chapter 04 audience 4:

- **Package index** — the one-page navigator (in the shape of [mod-111 chapter 03 exercise-02](../../mod-111-cv-verticals-medical-geospatial-industrial/)'s `00_index.md`) pointing into the vertical evidence package authored in mod-110 or mod-111.
- **Explicit boundary statement** — "this package covers the ML-engineering slice; the full submission narrative / clinical equivalence / risk analysis / software lifecycle / QMS integration / labelling + IFU are the regulatory-affairs lead's (named)." Per [mod-111 chapter 03](../../mod-111-cv-verticals-medical-geospatial-industrial/)'s attestations pattern.
- **Signature line** — this role signs for ML-correctness only; submission sign-off and clinical sign-off are the respective peers'.
- **Chain-of-provenance integrity note** — a one-paragraph statement of how each claim in the index traces to its source artefact in the hub.

Audience: an external auditor or regulator. The discipline is **provenance for every claim** — this document is the one that gets bounced the hardest if the chain breaks.

If your in-flight program is in a non-regulated vertical (generative-vision consumer product), still author this file: name the applicable overlays ([EU AI Act Article 50](https://artificialintelligenceact.eu/article/50/) transparency obligations for AI-generated content, [EU DSA](https://eur-lex.europa.eu/eli/reg/2022/2065/oj) obligations if applicable) and the voluntary-standards posture (e.g., alignment to [NIST AI RMF](https://www.nist.gov/itl/ai-risk-management-framework), [ISO/IEC 42001](https://www.iso.org/standard/81230.html)).

### Part 7 — author `05_executive.md`

The one-page quarterly rollup per chapter 04 audience 5. **One page. Not two.** With:

- **Headline (3 bullets)** — what the quarter did for the business.
- **Capability ledger (1 small table)** — maturity level per capability.
- **Risk + spend posture (3 bullets)** — register state; spend vs budget; capacity vs plan.
- **Go / no-go asks (1–3 items, explicit)** — what needs executive decision this quarter.

Audience: VP / CTO / CFO / CEO / board. The constraint is the page. The rest lives in the hub.

### Part 8 — compose the pack

Produce `06_pack_overview.md`:

- A single-paragraph "what this pack is" + "how to read it" note.
- A **cross-reference matrix** — for a sample of ~5 load-bearing claims (e.g., "the model's top-line recall", "the EU-market timeline", "the H100 capacity ask"), show where each claim appears in each of the 5 briefings + its source in the hub. Verify numerical consistency.
- A **changelog page** — one bullet per briefing: "what changed since last version."
- A **boundary-statement rollup** — the 5 one-sentence boundary statements in one place so a reviewer can see the deferrals cleanly.

## Requirements

1. **One pinned in-flight CV program** (Part 1) with the roadmap-row + regulatory-overlay context.
2. **A populated hub document** (Part 2) with reconciled numbers that every briefing cites.
3. **Five derived briefings** (Parts 3–7), each using its chapter-04 template, with named audiences + standards-of-evidence.
4. **A pack overview** (Part 8) with the cross-reference matrix showing numerical consistency across the five briefings.
5. **Cross-links working** — every claim in a briefing traces to the hub in one click.
6. **The executive page is one page**, not two.

## Starter guidance

- **The reconciled numbers table is the single most important artefact.** If the product memo says "92% recall" and the regulator package says "89.4% recall (95% CI 86–92%)", the product memo is wrong. The hub is where you reconcile; propagate out. Do this before authoring the five briefings.
- **Write each briefing for its specific audience.** Resist the temptation to copy-paste. The PM memo and the safety / risk memo may discuss the same model with the same numbers, but the voice + structure + emphasis are different. If they look the same, you have not translated.
- **The executive page is a different writing exercise.** It is the hardest to author. One page forces you to decide what the actual quarter-was about; if you cannot decide, the executive will not know either. Accept at least one brutal rewrite.
- **The regulator package is not freshly authored** here — it is the **shipping shape** on top of mod-110 / mod-111 evidence. Chapter 04 is explicit: this file is the index + boundary + signatures layer on top of the vertical artefacts the technical modules teach.
- **Treat the boundary statements as first-class.** Each of the five briefings has one. The pattern across the pack (chapter 01 + chapter 04 + chapter 06) is that the staff CV engineer owns the ML slice and defers cleanly to peer tracks. Practising the deferrals is a first-class part of the exercise.
- **Precision ≠ completeness.** An executive who wants more detail follows the links into the hub. The one-pager must be readable in 60 seconds — tighten until it is.

## Acceptance criteria

A reviewer can:

1. Land on any of the five briefings and navigate to the hub + the other four briefings via cross-links.
2. Pick any single load-bearing claim (e.g., "the top-line recall number") and find the same number in every briefing that cites it + the source artefact in the hub.
3. Read `05_executive.md` in 60 seconds and name the quarter's three bullets + the go / no-go asks.
4. Read `04_regulator.md` and confirm the explicit boundary + signature lines are in place.
5. Read `03_safety_and_risk.md` and understand the current residual-risk posture + the open items + the mitigation dates.
6. Read `06_pack_overview.md` and see the cross-reference matrix showing numerical consistency.

Self-check: hand the pack to a colleague who has not seen the module and ask them which of the five audiences they think they are. If from the voice + structure + emphasis of each briefing they cannot tell within 30 seconds, the translation discipline has not transferred.

## Stretch goals

- **Second program**: author the same pack for a second in-flight program and compose them into a two-program rollup — the executive page now covers both; the capability ledger expands; the cross-reference matrix now spans both. The cadence of running this quarterly is the shape at which chapter 04 actually lives.
- **Audit-simulation**: run a mock external audit against `04_regulator.md`. A sceptical peer plays the auditor; asks "how do you know X", "where is the provenance for Y", "what happens if the retraining changes Z." Log what the audit finds; tighten the chain-of-provenance.
- **Cross-track composition**: pair the pack with a parallel pack from [`ai-risk-engineer`](../../../ai-risk-engineer-learning/) (if their track is available) and see how the two compose at the risk-register layer. Find the one disagreement; reconcile.
- **Revision discipline**: author `v2` of the pack after a hypothetical month's elapse (new model version, new incident, new regulatory signal). Record what changed where; practise the hub-first update discipline.
- **Boundary stress test**: for each of the five briefings, imagine an audience reader who tries to push the staff engineer into the peer's lane (PM asks the CV engineer to make a UX call; executive asks for a strategic-direction call; auditor asks for a compliance-sign-off call). Author the one-sentence response that cites the boundary. Practise this voice.
