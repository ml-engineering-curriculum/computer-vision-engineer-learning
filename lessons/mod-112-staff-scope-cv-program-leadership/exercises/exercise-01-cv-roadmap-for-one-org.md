# exercise-01: CV Roadmap for One Organisation

**Estimated effort:** 3 hours.

## Objective

Author the **12–18-month CV roadmap** for one hypothetical CV organisation, with a defended build-vs-adopt call across all six CV platform layers (labelling, synthetic data, experiment tracking, model registry, inference serving, monitoring). The deliverable is a single roadmap document another staff engineer can pick up, read in 30 minutes, and defend to a VP in a 60-minute review.

## Prerequisites

- Chapters 01 + 02 of this module.
- Familiarity with the chapter-02 decision frame (the two-by-two: core × table-stakes) and the six platform layers' option landscapes.
- Mental access to at least one of [mod-110](../../mod-110-perception-for-autonomous-systems/) or [mod-111](../../mod-111-cv-verticals-medical-geospatial-industrial/) for the vertical-regulatory overlay.

No real organisation / NDA is required; pin a hypothetical organisation at the top of your document.

## Problem statement

### Part 1 — pin the organisation

Pick a concrete, hypothetical CV organisation. The call is yours; the discipline is to make it specific enough that the build-vs-adopt decisions are non-trivial. Suggested archetypes (pick one or compose your own):

- **AV perception organisation** — 30 CV engineers across 4 teams; shipping camera + LiDAR perception into a L4 robo-taxi platform; EU + US markets; running on NVIDIA Drive + Jetson Orin fleet; under ISO 26262 + ISO 21448 + UNECE WP.29 R157 ([mod-110](../../mod-110-perception-for-autonomous-systems/) context).
- **Medical-imaging AI organisation** — 20 CV engineers across 3 teams; shipping FDA SaMD + EU MDR / AI Act medical devices; US + EU + Canada markets; running on on-prem clinical compute + AWS; under FDA + EU MDR + Health Canada regulation ([mod-111](../../mod-111-cv-verticals-medical-geospatial-industrial/) context).
- **Industrial / retail CV platform** — 25 CV engineers across 4 teams; shipping in-store cameras + factory-floor defect-detection + supply-chain CV; global markets; biometric-adjacent surfaces trigger EU AI Act high-risk work ([mod-111 chapter 06](../../mod-111-cv-verticals-medical-geospatial-industrial/) + [chapter 07](../../mod-111-cv-verticals-medical-geospatial-industrial/)).
- **Generative-vision product organisation** — 15 CV engineers; shipping a VLM + diffusion-based image-editing product with ~1M MAU; global market; VLM + diffusion stack per [mod-105](../../mod-105-vision-language-and-multimodal-models/) + [mod-106](../../mod-106-generative-vision-and-diffusion/).

Pin at the top of your document:
- Organisation name (hypothetical) + 1-paragraph mission + 1-paragraph market.
- Current size + team split + regulatory overlay.
- 3–5 production CV models the organisation already runs (at least a rough name + modality + deployment target).
- The 12–18-month business north-star (what the business is trying to accomplish in this window — concrete enough to constrain the roadmap).

### Part 2 — the current-state audit

Author `01_current_state.md` — a two-page audit of what exists today:

- **Labelling** — which tool(s) each team uses; adjudication protocol state; Datasheet-template state.
- **Synthetic data** — what, if any, sim or diffusion-based synthesis the organisation uses; the mix policy state.
- **Experiment tracking** — which tool(s) each team uses; consistency of logged metadata; gaps.
- **Model registry** — does one exist? Is it the only path to prod? Or is production deployment a shell script that bypasses it?
- **Inference serving** — server-side + edge; one stack or many; API-contract consistency.
- **Monitoring** — per-model monitoring state; portfolio-view state; incident response path.

For each layer: a single-paragraph "what is the current state" + "what are the known pain points." Be honest about the hypothetical mess.

### Part 3 — the six platform-layer roadmap rows

Author `02_roadmap_rows.md` — one row per platform layer, in the chapter-02 roadmap-row shape:

```
Row ID:                       R-YYYY-NN-<layer>
Platform layer:               <layer name>
Current state:                <one or two sentences>
End-state (12–18 months out): <concrete, dated, named-owner>
Build vs adopt call:          <call + the 2-by-2 quadrant + why not the other call>
Named owner:                  <role>
First-quarter signal:         <what will be observable at Q1>
Kill-switch:                  <what would cause this row to be abandoned>
Cross-links:                  <relevant module chapters; related register rows>
```

Each row carries:
1. The call in one line (e.g., "Adopt Label Studio + build the Datasheet-aware label-ingestion adapter; retire Roboflow for team B by 2027-03").
2. The quadrant in the 2-by-2 (core vs non-core × table-stakes vs differentiator) with the reasoning.
3. The alternative explicitly considered + why not.
4. The TCO sketch (not a full spreadsheet; a "~6 engineer-weeks migration + ~$30k/yr licence vs. ~20 engineer-weeks build + $0 licence + ongoing maintenance").
5. The exit-cost note — what happens if the chosen option becomes untenable.

### Part 4 — the capacity-and-cost section

Author `03_capacity_and_cost.md` — projected compute / storage / licence spend over the roadmap horizon:

- **Training compute** per quarter, split by workload class.
- **Serving compute** per quarter (cloud GPU-hours + edge-fleet-equivalent-units).
- **Storage** (dataset + checkpoint + label + telemetry).
- **Licence costs** for adopted tools (labelling vendor, monitoring vendor, hosted-ML-platform if applicable).
- **Infra dependencies** — what you are asking the infra team to land, with dates (e.g., "we need 128 H100-equivalents by 2027-Q2 for the generative-vision training").

Precision here is less important than the **shape**. A VP reading this must be able to see the top 3 cost drivers in 30 seconds.

### Part 5 — the risk-register tie-in

Author `04_risk_register_tie_in.md` — 3–5 lines explicitly naming:

- Which roadmap moves **reduce** which portfolio-scope risk (per [chapter 05](../05-portfolio-cv-risk-register.md)) — e.g., "adopting [MLflow](https://mlflow.org/) self-hosted retires the data-residency risk currently on RR-2026-tracking-vendor-exfiltration."
- Which roadmap moves **introduce or increase** some risk — e.g., "retiring team B's Roboflow pipeline temporarily concentrates labelling throughput on Label Studio self-host; the kill-switch is operational burden exceeding X engineer-days."
- Which moves are **gated on risk-register state** — e.g., "the edge-deploy row can only land after the monitoring row because the register requires the new drift signals before any new deployment target."

### Part 6 — the escalation + boundary section

Author `05_escalation_and_boundary.md` — one page naming:

- What decisions in the roadmap you (hypothetically, as the staff CV engineer) are making vs. what decisions are deferred.
- What is deferred **up** to [`principal-ml-engineer`](../../../principal-ml-engineer-learning/) (level 50) — the industry-direction bets, the multi-year architectural calls.
- What is deferred **sideways** to peer staff engineers — platform-architecture fit with [`ai-infra-senior-architect`](../../../ai-infra-senior-architect-learning/); delivery + headcount with [`ai-infra-team-lead`](../../../ai-infra-team-lead-learning/); generalist staff-ML with [`staff-ml-engineer`](../../../staff-ml-engineer-learning/).
- What is deferred **to peer tracks** — governance / compliance program to [`ai-governance-analyst`](../../../ai-governance-analyst-learning/); fleet-side MLOps to [`ai-infra-mlops`](../../../ai-infra-mlops-learning/); risk-register aggregation to [`ai-risk-engineer`](../../../ai-risk-engineer-learning/); deep performance work to [`ai-infra-performance`](../../../ai-infra-performance-learning/).
- What is **out of scope entirely** (e.g., full regulatory-submission authorship for the medical variant).

### Part 7 — the signatures / acknowledgement list

Author `06_signatures.md` — the list of named signers (hypothetical names are fine):

- Staff CV engineer — authors the roadmap (you).
- Engineering manager (`ai-infra-team-lead` peer) — signs on delivery feasibility.
- Product lead — acknowledges.
- VP Engineering — acknowledges.
- Governance analyst (if a regulated-vertical variant) — acknowledges the regulatory-overlay sections.
- Infra senior architect — signs on platform-dependency items.

Missing signatures are a tell that the roadmap is not real; the exercise forces you to think about who signs each piece.

## Requirements

1. **A pinned hypothetical organisation** (Part 1) — concrete enough to constrain decisions.
2. **A two-page honest current-state audit** (Part 2).
3. **Six roadmap rows in the chapter-02 shape** (Part 3) — one per platform layer; each with the 2-by-2 quadrant, the alternative considered, the TCO sketch, the exit-cost note.
4. **A capacity-and-cost section** (Part 4) naming at least 3 cost drivers + at least 3 named infra dependencies with dates.
5. **A risk-register tie-in** (Part 5) with at least 2 risk-reducing + 1 risk-introducing + 1 register-gated roadmap move.
6. **An escalation + boundary section** (Part 6) that explicitly defers at least 3 decisions up / sideways / out.
7. **A signatures list** (Part 7) naming at least 5 signers / acknowledgers.

## Starter guidance

- **Pin the organisation hard.** A roadmap for "a CV org" is ungradeable; a roadmap for "an AV perception org of 30 engineers across 4 teams, shipping to the EU market under WP.29 R157, with a Q3 2027 production milestone for highway-ODD" is one that forces real decisions.
- **Don't just write six "adopt X" rows.** A roadmap where every layer is "adopt the dominant thing" is probably correct but has no defence against the alternative. Pick the one or two layers where your organisation genuinely has the "build the integration" or "build the differentiator" quadrant and defend it specifically.
- **Pay attention to the exit cost.** The 2026-era CV industry has seen multiple [vendor pivots / licence changes](https://www.elastic.co/blog/why-license-change-aws). "What happens if $VENDOR raises prices 5× or re-licenses" is a live question. Address it per row.
- **Be honest about the vertical overlay.** A medical-vertical variant has specific labelling-tool constraints ([MONAI Label](https://github.com/Project-MONAI/MONAILabel) + [3D Slicer](https://www.slicer.org/) for the radiologist-UX side), specific registry constraints (self-hosted-only for HIPAA), specific monitoring constraints (no-cloud feeds for PHI). An AV variant has specific sim constraints ([CARLA](https://carla.org/) + commercial sim), specific serving constraints (TensorRT on NVIDIA Drive). Pick the vertical and honour its constraints.
- **Don't fabricate numbers.** For capacity + cost, approximate ranges are fine ("on the order of 40–60 H100-equivalents for Q2 training"). Precision is unnecessary and dishonest; a VP reads the shape, not the decimals.
- **Write for the next staff engineer**, not for yourself. The test is "can a different staff engineer pick this up in 6 months and defend it?" If the document assumes your context, rewrite.

## Acceptance criteria

A reviewer can:

1. Read the pinned organisation + the current-state audit and understand the constraints inside 10 minutes.
2. Open any of the six roadmap rows and trace **call → quadrant → alternative → TCO → exit-cost → kill-switch** without further questions.
3. Read the capacity-and-cost section and name the top 3 cost drivers in 30 seconds.
4. Find the risk-register ties and confirm each named move is tagged to a (hypothetical) register row.
5. Read the boundary section and find at least 3 decisions explicitly deferred to the correct peer / principal / out-of-scope owner.
6. Confirm the signatures list names the signers whose authority each roadmap move depends on.

Self-check: hand `02_roadmap_rows.md` to a colleague who has not seen the module and ask *"which layer is the organisation's actual differentiator, and why?"* If they can't answer in 60 seconds, the row for that layer needs rewriting.

## Stretch goals

- **Author a second roadmap** for the same organisation at a different planning horizon (24 months or 6 months) and compare — what changes, what stays the same.
- **Trade-off tree**: pick one of the six layers and expand it into a decision-tree diagram with alternative-vs-chosen leaves; defend the full path.
- **Red-team your own roadmap**: author a one-page critique in the voice of a sceptical principal engineer — where does the roadmap bet on the wrong thing, where is the risk-register tie-in weak, where is the boundary ambiguous. Then revise.
- **Peer compare**: take another student's roadmap (if the cohort allows) for a different organisation and write a one-page "what I would steal, what I would reject."
- **Composition with exercise-02**: show the row IDs on your roadmap that would feed into the paper-reading cadence's roadmap-input ticket flow (chapter 03) — essentially pre-wire the reading-group → roadmap mechanism.
