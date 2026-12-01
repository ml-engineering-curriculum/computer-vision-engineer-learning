# exercise-02: FDA SaMD + GMLP + PCCP ML-Engineering Evidence Slice

**Estimated effort:** 4 hours.

## Objective

Author the **ML-engineering evidence slice** of a hypothetical Class II SaMD submission for a medical-imaging segmentation device. The exercise does not produce an FDA submission — that is the regulatory-affairs lead's role — but it produces the **CV-engineer sub-folder** that would plug into the submission, with SaMD risk categorisation, GMLP principle mapping, a Predetermined Change Control Plan, Datasheets, Model Cards, per-slice eval evidence, compressed-model evidence, monitoring + change-control plan, and a hand-off index a regulatory-affairs lead could pick up and consume. The exercise exercises chapter 03 and composes with exercise-01 (the trained model), [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md) (Datasheets), [mod-108 chapters 04–08](../../mod-108-cv-evaluation-robustness-and-safety/) (eval + robustness + fairness + model cards), and [mod-109 chapter 02](../../mod-109-cv-model-compression-and-edge-deployment/02-quantization-fp16-int8-int4.md) (compressed-model delta).

## Prerequisites

- Chapters 01 + 02 + 03 of this module.
- Exercise-01 complete (or a defensible open-source medical-imaging model you can claim as "our hypothetical production model").
- Mod-107 chapter 06 (Datasheets + dataset versioning).
- Mod-108 chapters 01, 04, 05, 07, 08 (eval plan, uncertainty, robustness, fairness, model cards).
- Mod-109 chapter 02 (quantisation + accuracy-delta reporting).
- Familiarity with the [FDA GMLP guiding principles](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles) and the [PCCP final guidance](https://www.fda.gov/media/173244/download).

No real FDA engagement is required; the document is authored for a hypothetical internal regulatory consumption.

## Problem statement

### Part 1 — the hypothetical device

Pin at the top of your evidence slice:

- **Device name**: your choice (e.g., "LiverSegAI v1.0", "KidneyQuant v1.0").
- **Intended use**: a one-paragraph description, e.g. "LiverSegAI is a software-only medical device intended to provide automatic segmentation of the liver on contrast-enhanced abdominal CT scans in adult patients, as an aid to radiologist review. It does not provide a diagnosis; its output is reviewed by a radiologist before any clinical decision."
- **ODD**: patient cohort, scanner vendors, scanner models, protocols, body-area, exclusion criteria.
- **IMDRF SaMD risk category**: your defended choice (II typical for a workflow aid; III if you want to make the exercise harder).
- **FDA submission pathway**: 510(k), De Novo, or PMA. For a Class II segmentation aid, 510(k) is typical. If 510(k), **pick two predicate devices** from the [FDA AI/ML-enabled devices list](https://www.fda.gov/medical-devices/software-medical-device-samd/artificial-intelligence-and-machine-learning-aiml-enabled-medical-devices) and state the substantial-equivalence basis in one paragraph.
- **Applicable standards invoked**: [IEC 62304](https://www.iso.org/standard/38421.html), [ISO 14971](https://www.iso.org/standard/72704.html), [ISO 13485](https://www.iso.org/standard/59752.html), [AAMI CR34971](https://webstore.ansi.org/preview-pages/AAMI/preview_AAMI+CR34971-2023.pdf) — cite them with a one-line scope statement each.

### Part 2 — the GMLP ten-principle mapping

Author `02_gmlp_mapping.md` with a **table of ten rows**, one per GMLP guiding principle, each with:

- Column 1: the principle (verbatim text or a faithful summary).
- Column 2: the evidence artefact in your folder that discharges it (filename + section).
- Column 3: a one-sentence note on how the artefact discharges the principle.
- Column 4: residual gaps (if any) that the full submission would need (e.g., "Principle 7 reader-plus-AI study — out of scope for this exercise; clinical team's deliverable").

### Part 3 — the Predetermined Change Control Plan

Author `03_pccp/` with three files:

- `modifications.md` — **at least 3 pre-specified modifications**, each with:
  - Specific parameter(s) that may change (e.g., "retrain on up to 500 additional CT studies from new sites meeting the ODD").
  - Bounded scope (what cannot change: intended use, output class list, deployment target).
  - Verifiable completion criterion.
- `modification_protocol.md` — the retraining + eval + rollout + rollback protocol:
  - Data ingestion filter (what new data enters; de-identification check; Datasheet update).
  - Retraining hyperparameters (frozen vs variable).
  - **Pre-release eval suite** — concrete list of tests + thresholds (e.g., overall-Dice delta ≤ 0.02 on the original test set; per-class delta ≤ 0.03; per-vendor delta ≤ 0.03; no new failure modes in a declared adversarial set).
  - Rollout: fleet-wide or staged? Operator notification?
  - Rollback: trigger + authority + previous-last-known-good version + planner behaviour during rollback.
- `impact_assessment.md` — one page per modification: what could go wrong; mitigation; why the original intended-use + risk-benefit remain valid.

### Part 4 — the Datasheet(s)

Author at least **one Datasheet** per [mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md):

- `04_datasets/datasheet_training.md`.
- (Recommended) `04_datasets/datasheet_internal_validation.md` and `04_datasets/datasheet_external_validation.md`.

The training Datasheet must include:
- Provenance (open benchmark name + version + download date + hash).
- Patient demographics breakdown (age, sex, race / ethnicity, scanner vendor, site, protocol) — honestly noting what the open dataset provides and what it doesn't.
- Known gaps vs the stated ODD.
- Labelling process (cite the benchmark's labelling protocol).
- Licensing + consent note.
- Version + hash.

### Part 5 — the Model Card

Author `06_model/model_card.md` per [mod-108 chapter 08](../../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md):

- Intended use + ODD + exclusions.
- Overall + per-class Dice with bootstrap CIs.
- Per-slice performance (per-vendor / per-site / per-age-band to the extent your data supports).
- Known failure modes (at least 3, grounded in observations from exercise-01).
- Calibration status (if you have a classification subhead; segmentation-specific calibration reporting if applicable — overconfidence of soft output, etc.).
- Compressed-model delta (from Part 7).
- Version + training-run SHA.

### Part 6 — the eval + robustness + fairness package

Produce `07_eval/` with:

- `primary_metric_report.md` — overall Dice + Hausdorff, bootstrap 95% CIs on top-line numbers.
- `per_slice_report.md` — per-vendor × per-site × per-age (to the extent available).
- `robustness_report.md` — pick 3 medical-relevant corruptions ([MedMNIST-C](https://github.com/Hoangson1402/MedMNIST-C)-style or your own: Gaussian noise simulating low-dose CT; Motion blur; Intensity shift from scanner-dependent reconstruction kernels; MR bias field if MR); report Dice drop per corruption.
- `fairness_report.md` — per-sex + per-age-band + per-ethnicity (if your dataset supports it). If your dataset does not support a demographic breakdown, document the limitation honestly and flag it as a known gap in the GMLP mapping.
- `external_site_report.md` — ideally a per-site hold-out (e.g., for BraTS, train on 2–3 institutions, evaluate on a 4th). If your dataset does not support this, use a different-benchmark or near-benchmark evaluation (train on MSD-Spleen, evaluate on AMOS22 spleen class; this is a real distribution-shift test).

### Part 7 — the compressed-model evidence

Produce `08_deployment/compressed_model_card.md`:

- Quantisation recipe (FP32 → FP16 is an easier start for 3D UNet; INT8 PTQ is harder because 3D UNet has transposed convs that quantise poorly; document this honestly).
- Toolkit (ONNX Runtime quantisation + static calibration, TensorRT, MONAI integration).
- Accuracy table: FP32 vs FP16 (or INT8 if you attempted it) across the same per-class × per-vendor decomposition as Part 6.
- Latency on your target compute (even a notebook GPU is fine for an exercise; document what it is).

### Part 8 — the monitoring + change-control plan

Author `09_monitoring/monitoring_plan.md` + `09_monitoring/drift_response_plan.md` + `09_monitoring/rollback_plan.md`:

- Input-distribution monitoring: HU distribution drift, slice-count drift, vendor-mix drift, acquisition-protocol drift.
- Output-distribution monitoring: Dice-vs-radiologist on sampled flagged cases, segmentation-volume-per-class distribution, confidence-distribution drift.
- Trigger thresholds: which signal at which level over which window triggers an investigation / retraining.
- Retraining gate = reference to the Part 3 pre-release eval suite.
- Rollback plan: trigger, authority, time-to-rollback, previous-last-known-good.

### Part 9 — the handoff index + attestations

Produce `00_index.md` + `10_handoff/attestations.md`.

`00_index.md` must be a single-page navigator for the regulatory-affairs lead:

```
# ML-Engineering Evidence Slice — LiverSegAI v1.0
# Target submission: 510(k), hypothetical FDA Radiology Review Division
# Owner: CV engineering, <name>, <date>
# Signed: <name>, <date>  (ML-correctness attestation only; submission sign-off by RA)

SaMD categorisation:        01_samd_categorisation.md
GMLP mapping:                02_gmlp_mapping.md
PCCP:                        03_pccp/
Training datasheet:          04_datasets/datasheet_training.md
Reader-adjudication:         05_labelling_and_adjudication/
Model card + architecture:   06_model/
Eval + robustness + fairness: 07_eval/
Compressed-model package:    08_deployment/
Monitoring + change control: 09_monitoring/
Handoff + attestations:      10_handoff/
```

`10_handoff/attestations.md` carries the ML engineer's signature + the explicit deferrals (clinical equivalence to predicate, risk-analysis completeness per ISO 14971, IEC 62304 lifecycle conformance, labelling / IFU, QMS integration — all deferred to the respective owners).

## Requirements

1. **Pinned hypothetical device** (intended use + ODD + risk category + pathway + predicate).
2. **GMLP ten-principle mapping** with a defended artefact per principle + honest flagging of gaps.
3. **A PCCP with ≥3 pre-specified modifications**, a modification protocol with concrete pre-release eval thresholds, and an impact assessment per modification.
4. **At least one full Datasheet** with per-demographic breakdown + gap analysis.
5. **A Model Card** with per-class + per-slice performance, known failure modes, compressed-model delta.
6. **Eval evidence** with bootstrap CIs, per-slice tables, ≥3 corruption rows, a fairness slice honestly characterised, and an external-site (or near-equivalent) hold-out result.
7. **Compressed-model evidence** with FP32 → FP16 (and optionally INT8) delta.
8. **Monitoring + change-control plan** with concrete trigger thresholds.
9. **Hand-off index** that a reviewer can navigate in <5 minutes + a signed attestations file.

## Starter guidance

- **This is a documentation exercise.** Reuse exercise-01's model + numbers; don't train a new model for this.
- **Pass bars before metrics.** Set the pass bar in the PCCP modification protocol **before** measuring your current model against it. If the measured number falls short, that is an honest failed requirement, not a reason to move the bar.
- **Honesty about dataset limitations.** Open benchmarks do not cover a representative patient demographics in general. "Our fairness slice is limited because the training set has no documented race / ethnicity labels" reads better than fabricating a fairness number. Flag it in the GMLP mapping as a residual gap.
- **Pick real predicates.** For a 510(k), read two real cleared-device 510(k) summaries in your task area and reference them. The exercise is about the shape of the evidence, but using real predicate references is part of the discipline.
- **Do not claim regulatory status.** The evidence slice reports **measured ML numbers**; the RA lead decides whether the evidence is sufficient. Avoid "our device is FDA-cleared" phrasing; use "our evidence slice supports a 510(k) with this predicate + these claims; the RA lead will file the submission."
- **AAMI CR34971** is the ML-specific application of ISO 14971. Even a one-paragraph read of its structure helps the GMLP mapping.
- **Pay attention to the PCCP's realism.** A PCCP that says "we may change anything" is worthless; a PCCP that says "we may retrain quarterly on up to 500 new ODD-matched cases with the following protocol..." is defensible. Be specific.

## Acceptance criteria

A reviewer can:

1. Open `00_index.md` and navigate to any piece of evidence in one click.
2. Pick any GMLP principle and trace it to the specific section of the folder.
3. Pick any PCCP modification and trace it through the protocol → pre-release eval → rollback.
4. Find the Datasheet, verify it addresses provenance + labelling + licensing + gaps.
5. Find the Model Card, verify it addresses intended use + ODD + per-slice + known failure modes + compressed-model delta.
6. Read the monitoring plan and understand which signal at which threshold triggers investigation.
7. Confirm the ML-engineer's attestation + the explicit deferral to RA / clinical / QMS.

Self-check: hand `00_index.md` to a colleague who has never seen the module and ask them to find "the number that proves our liver segmentation works well on a scanner vendor we did not train on". If they can't find it in 60 seconds, the index needs work.

## Stretch goals

- **Full submission-shape mock**: author a 2-page submission-intent narrative (clearly labelled as a mock, not RA work) that composes the ML evidence into a substantial-equivalence argument against your chosen predicates.
- **Mock Q-Sub package**: a list of 5–10 questions you would want FDA feedback on at a Q-Submission pre-sub meeting, each phrased per the [Q-Sub guidance](https://www.fda.gov/regulatory-information/search-fda-guidance-documents/requests-feedback-and-meetings-medical-device-submissions-q-submission-program).
- **AAMI CR34971 risk-table fill-in**: pick 10 ML-specific hazards from CR34971's taxonomy; for each state the mitigation + residual risk from your evidence.
- **Add an EU MDR + AI Act layer**: how would the same evidence slice adapt to an EU MDR notified-body submission + AI Act Annex IV? One-page comparison.
- **Hand-review by an adversarial peer** — pass the evidence slice to a colleague and ask: "find the weakest GMLP principle + the weakest PCCP modification and tell me why." Log findings; tighten.
