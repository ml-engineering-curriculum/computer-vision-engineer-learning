# exercise-05: ISO 26262 + SOTIF + R157 ML-Engineering Evidence Slice

**Estimated effort:** 4 hours.

## Objective

Author the **ML-engineering evidence slice** of a hypothetical AV L3 lane-keeping feature's safety case. The exercise does not produce a safety case — that is the functional-safety engineer / safety-case author's role — but it produces the **CV-engineer sub-folder** that would plug into that safety case, with traceable requirements, per-slice evidence, model cards, dataset-sheets, robustness tables, monitoring plan, and change-control policy. The exercise exercises chapter 06 and composes with [mod-108](../../mod-108-cv-evaluation-robustness-and-safety/) (eval + robustness + model cards), [mod-107](../../mod-107-cv-data-engineering-and-synthetic-data/) (Datasheets), and [mod-109](../../mod-109-cv-model-compression-and-edge-deployment/) (compressed-model delta).

## Prerequisites

- Chapters 01 + 06 of this module.
- Mod-107 chapter 06 (datasheets + dataset versioning).
- Mod-108 chapters 01, 04, 05, 07, 08 (eval plan, uncertainty, robustness, fairness, model cards).
- Mod-109 chapter 02 (quantisation + accuracy-delta reporting).
- Access to a trained detector from exercise-01 OR an open-source baseline you can defend as "our hypothetical production detector."

No real regulator engagement is required; the document is authored for a hypothetical internal safety case.

## Problem statement

### Part 1 — the hypothetical feature

Pin at the top of your document:

- **Feature**: "L3 highway lane-keeping with automated speed control (ALKS-class)."
- **ODD**: Motorway + divided roads, dry weather, daytime, speed ≤ 60 km/h, lane markings present. (You can choose a different ODD; state it explicitly.)
- **Perception components** in scope for this slice:
  1. Front-camera lane-marking detector.
  2. BEV detector for traffic actors (vehicles, pedestrians, cyclists, motorcycles).
  3. (Optional) occupancy prediction for drivable-surface.
- **J3016 level**: L3.
- **Applicable standards invoked**: [ISO 26262](https://www.iso.org/standard/68383.html), [ISO 21448 SOTIF](https://www.iso.org/standard/77490.html), [ISO/PAS 8800](https://www.iso.org/standard/83303.html), [UN R157 ALKS](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks).

### Part 2 — the traceability index

Define **at least 6 ML-engineering requirements** that discharge safety requirements, each identifiable by a code. Example format:

```
ML-REQ-PRCP-001 — Vehicle detection recall at 50 m, daylight-dry, ego-lane + adjacent-lane:
    discharges SR-PRCP-042 (ALKS-class pedestrian + vehicle detection in forward ODD).
    Pass bar: recall ≥ 0.99, bootstrap 95% CI lower bound ≥ 0.985.
    Evidence: eval_report.md Table 2 row A.

ML-REQ-PRCP-002 — Compressed-model (INT8) accuracy delta vs FP32 baseline:
    discharges SR-DEPLOY-003 (deployment-platform parity).
    Pass bar: ΔmAP ≤ 0.005 and no slice-class with Δ ≥ 0.02.
    Evidence: compressed_model_card.md Table 4.

...
```

Author at least 6 such requirements spanning: detection recall on a critical class, false-positive rate bound, calibration (ECE), compressed-model delta, robustness under one named corruption, fairness slice (pedestrian detection across visibility conditions), and output-contract conformance.

### Part 3 — the Datasheet(s)

For your training dataset (even if it's nuScenes `v1.0-mini` for this exercise), author a **Datasheet-for-Datasets** per [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md). Include:

- Dataset provenance + capture conditions + version + hash.
- Distribution over the deployment ODD (per-class, per-weather, per-time-of-day, per-region).
- Known gaps vs the deployment ODD (what's missing, e.g., "no heavy fog samples in v0.4").
- Labelling process + inter-rater agreement.
- Licensing + consent status for any biometric content.

### Part 4 — the Model Card(s)

For your detector, author a **Model Card** per [mod-108 chapter 08](../../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md). Include:

- Intended use + ODD.
- Performance headline + per-slice decomposition (per-class, per-distance, per-weather) with CIs.
- Known failure modes.
- Calibration status (ECE on held-out).
- Compressed-model delta (INT8 vs FP32).
- Version + training-run hash.

If you also train an occupancy head or a lane detector, author a Model Card per component.

### Part 5 — the eval + robustness + fairness package

Produce `eval_evidence.md` containing:

- **Primary metric table**: overall mAP + NDS (or your metric) with bootstrap 95% CIs.
- **Per-slice table**: per-class × per-distance × per-weather.
- **Corruption-robustness table**: pick 5 corruptions from nuScenes-C-style or your own (Rain-light / Rain-heavy / Night / Snow / LowLight) and report metric drop per corruption.
- **Fairness slice** (if your detector has human detection): per visibility condition (daylight / dim / night / with umbrella / in rain), and at least one skin-tone-adjacent slice where data allows. If data is too limited, document the limitation.
- **Pass / fail cells** per `ML-REQ-PRCP-*` requirement traceable to the metric.

### Part 6 — the compressed-model evidence

From mod-109's quantisation discipline, produce `compressed_model_card.md` containing:

- Quantisation recipe (INT8 PTQ static: toolkit, calibration-set hash, Q/DQ node coverage).
- Accuracy table: FP32 baseline vs INT8 across the same per-slice decomposition as Part 5.
- Latency + power on the target compute (Jetson AGX Orin, Snapdragon Ride, or named substitute).
- Pass / fail verdict against `ML-REQ-PRCP-002`.

### Part 7 — the monitoring + change-control plan

Produce `monitoring_and_change_control.md` containing:

- **Online monitoring signals** — input distribution, output distribution, redundancy-disagreement rate, calibration drift, sensor-health flags.
- **Trigger thresholds** — which signal, at which level, over which window triggers a retraining.
- **Retraining gate** — the pre-release eval suite that a retrained model must pass before fleet rollout.
- **Rollback plan** — how fast, what triggers, who makes the call, planner behaviour during rollback.
- **Change-control traceability** — a pseudo-model-registry entry with the model version, the training-run SHA, the dataset version, the compressed-engine hash, and the regulatory change-log line.
- **Reference to UN R156** — software update regulation; how your plan aligns.

### Part 8 — the hand-off package

Produce `handoff_index.md` at the root of the evidence slice. It is the single page the FS-engineer / safety-case author reads to find each piece:

```
# Perception ML-Engineering Evidence Slice — v1.0
# Covers: ALKS-class L3 lane-keeping feature
# Owner: CV engineering, <name>, <date>
# Signed: <name>, <date>  (ML-correctness attestation only; safety-case sign-off by FS)

Requirements index:         requirements_index.md
Training datasheet:         datasheets/nuscenes_mini.md
Model cards:                model_cards/bevfusion_prod_v1.md, ...
Eval + robustness + slice:  eval_evidence.md
Compressed-model package:   compressed_model_card.md
Monitoring + change control:monitoring_and_change_control.md

Mapping to safety reqs:     safety_req_mapping.csv    # SR-* <-> ML-REQ-* <-> evidence row
Conformance test suite:     tests/conformance/          # stubs are fine for exercise
```

## Requirements

1. **Pinned hypothetical feature** (ODD + level + perception components + applicable standards).
2. **At least 6 `ML-REQ-PRCP-*` requirements** with pass bars traceable to evidence.
3. **At least one full Datasheet** and **at least one full Model Card**, both with real numbers (not placeholders).
4. **Eval evidence** with per-slice decomposition, bootstrap CIs, and corruption table (≥5 corruptions).
5. **Compressed-model evidence** with FP32-vs-INT8 per-slice table + pass/fail.
6. **Monitoring + change-control plan** with concrete trigger thresholds.
7. **Hand-off index** page that a hypothetical FS engineer could navigate without re-reading the body.
8. **A declared signature line** — the ML engineer attests to technical correctness; the safety-case sign-off is explicitly deferred.

## Starter guidance

- **This is a documentation exercise.** Don't over-invest in new modeling; reuse exercise-01's detector + exercise-02's occupancy + the mod-109 compression recipe.
- **Pass bars** come first, metrics second. Set the bar before measuring; if the measured number falls short, that is an honest failed requirement, not a reason to move the bar.
- **Honesty about data limitations** is more valuable than fake-SOTA numbers. "Our fairness slice is limited because our dataset has no night-pedestrian samples with umbrellas; this gap is known and tracked in ML-REQ-PRCP-006" reads better than fabricating a fairness number.
- **The traceability table is the backbone.** Every piece of evidence has an ID; every pass bar maps to a safety requirement; everything cross-references.
- **Do not claim ASIL**. The evidence slice reports **measured ML numbers**; the FS engineer maps them to ASIL + decides sufficiency.
- **Use real regulatory references**: ISO 26262 Part 6 (software), ISO 21448 Part 7 (verification + validation), R157 Annex 4 (DSSAD). The exercise is about the shape of the evidence, but using the right section references is part of the discipline.
- **UNECE R157's text is dense**; skim rather than read front-to-back. The relevant sections are the ODD definition, driver-availability monitoring, minimum-safe-stop, DSSAD, and type-approval assessment.

## Acceptance criteria

A reviewer can:

1. Open `handoff_index.md` and navigate to any piece of evidence in one click.
2. Pick any `ML-REQ-PRCP-*` and trace it to the specific table / row in the evidence.
3. Find the Datasheet, verify it addresses provenance + labelling + licensing + gaps.
4. Find the Model Card, verify it addresses intended use + ODD + per-slice + known failure modes + compressed-model delta + version.
5. Read the monitoring plan and understand which signal at which threshold would trigger a retraining.
6. Confirm the ML-engineer's attestation + the explicit deferral to FS for the safety-case sign-off.

Self-check: hand `handoff_index.md` to a colleague who has never seen the module and ask them to find "the number that proves our pedestrian detection is good enough at 50 m." If they can't find it in 60 seconds, the index needs work.

## Stretch goals

- **Full safety-case mock**: author a 1-page safety-concept narrative (clearly labelled as a mock, not FS-engineer work) that composes the ML evidence into a claim. Compare against what a dedicated FS engineer would produce.
- **Add [SOTIF zone mapping](https://www.iso.org/standard/77490.html)**: pick 20 scenarios from your corruption + per-slice tables and classify each as zone 1 (known-safe), zone 2 (known-unsafe), zone 3 (unknown-unsafe), or zone 4 (unknown-safe).
- **Scenario catalogue**: pick the [OpenSCENARIO 2.0](https://www.asam.net/standards/detail/openscenario/) + [NHTSA Pre-Crash Scenario Typology](https://www.nhtsa.gov/) catalogues; pick 10 relevant scenarios; sketch the test matrix (not actual CARLA runs — just the matrix).
- **Add a UN R155 cybersecurity annex** — what are the three biggest attack surfaces on your ML pipeline and what mitigations would you propose? Half a page.
- **Hand-review by an adversarial peer** — pass the evidence slice to a colleague who is told "find the weakest requirement + the weakest piece of evidence and tell us why." Log findings; tighten.
