# exercise-06: CV Model Card and Dataset Card Template

**Estimated effort:** 2 hours.

## Objective

Author a **CV-specific model card and dataset card** for one shipping CV model, grounded in Mitchell et al. (Model Cards) and Gebru et al. (Datasheets), plus the **one-page risk-register packet** that hands the audit evidence to `ai-risk-engineer`. The exercise targets chapter 08 end-to-end.

The deliverable is three markdown documents (`model_card.md`, `dataset_card.md`, `risk_register_packet.md`), one failure-mode gallery (folder of 10-30 example images), and a two-sentence self-review that identifies the single biggest gap a reviewer would flag. A reviewer reads all three documents in 15 minutes and knows whether the model is launch-safe.

## Prerequisites

- Chapter 08 of this module.
- Exercises 01-05 of this module (the eval plan, robustness sweep, adversarial eval, WILDS walkthrough, fairness audit) OR an equivalent dataset / model pair from your own work. The strong preference is to roll up the earlier exercises — the model card is the artefact they all feed into.
- [mod-107 exercise-06 datasheet](../../mod-107-cv-data-engineering-and-synthetic-data/exercises/exercise-06-datasheets-for-one-production-dataset.md) completed (or in progress) is a useful companion.
- Familiarity with [Mitchell et al. 2019 (Model Cards, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) and [Gebru et al. 2021 (Datasheets, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010).

## Problem statement

### Part 1 — `model_card.md`

Author the full 12-section model card per the chapter 08 template:

1. Model details (name, SHA, architecture, training recipe, dataset version, compute, dates, owners, licence).
2. Intended use (primary use, primary users, out-of-scope — explicit list).
3. Factors (demographic, environmental, sensor, pipeline).
4. Metrics and evaluation (primary, secondary, statistical discipline, aggregate + per-slice tables with CIs).
5. Robustness section (ImageNet-C protocol, natural shifts, OOD-flag performance — from exercise-02 and exercise-04).
6. Fairness section (from exercise-05).
7. Adversarial section (from exercise-03; threat model + attack table).
8. Training data (reference to the datasheet).
9. Evaluation data (slice definitions version, suite versions).
10. Ethical considerations (honest statement of potential harms, mitigations).
11. Caveats and recommendations (pairing with downstream tracker; re-evaluation triggers; known gaps).
12. Appendices (per-slice full table, robustness full table, adversarial full table, fairness full table, failure-mode gallery, changelog).

The model card is the roll-up of exercises 01-05. If a section does not have real data from your exercise runs, mark it `TBD — blocker for v1.0` rather than fabricating.

### Part 2 — `dataset_card.md`

Author the Gebru-style datasheet for the dataset your model trained on, with the chapter-08 CV-specific extensions:

- All seven Gebru sections (motivation, composition, collection process, preprocessing / labelling, uses, distribution, maintenance).
- **Slice-definitions version** and summary.
- **Per-slice sample counts** (class, condition, demographic).
- **Per-demographic coverage table**.
- **Synthetic / real / augmented mix** per split.
- **Label-noise estimate** (even if just "to be measured").
- **Annotation IAA** (Cohen's κ, Krippendorff's α, boundary-IoU).
- **Known biases / gaps** — honest list of three or more.
- **Out-of-scope use cases** — explicit list that the model card inherits.

If you already wrote this dataset card for [mod-107 exercise-06](../../mod-107-cv-data-engineering-and-synthetic-data/exercises/exercise-06-datasheets-for-one-production-dataset.md), reference it here rather than duplicating. Add any CV-specific sections from chapter 08 that your [mod-107](../../mod-107-cv-data-engineering-and-synthetic-data/) datasheet did not cover.

### Part 3 — `risk_register_packet.md`

Author the one-page packet per the chapter 08 template:

- Scope.
- Known residual risks (one entry per risk from the audit evidence; likelihood + impact qualitative; mitigation; acceptance path).
- Red-team summary (reference to adversarial audit from exercise-03).
- Monitoring plan.
- Next review.

Three risks is a reasonable floor. Each entry's qualitative likelihood / impact must cite the specific audit finding (e.g., "likelihood: likely — product has >1M daily API queries; evidence: adversarial audit `adv_report.md` section 5").

### Part 4 — the failure-mode gallery

Export 10-30 example images. The chapter-08 template specifies:

- Worst false-positives.
- Worst false-negatives.
- Highest-loss example per named slice.
- Highest-loss example per demographic group.
- One or two hallucination / confabulation examples (for generative / VLM; skip for classifier / detector).

Automate via FiftyOne ([mod-107 chapter 06](../../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)) or a simple matplotlib-grid script. Save to `failure_gallery/<category>/<id>.png`. Attach a `failure_gallery/README.md` noting what each image is and why it was selected.

### Part 5 — the two-sentence self-review

At the top of `model_card.md` (above the title), write a two-sentence self-review:

> **Self-review.** The biggest reviewer-facing gap in this model card is `<X>`. The specific next step to close it is `<Y>`.

This is the discipline of showing you can read your own work adversarially. If you cannot identify a biggest gap, the model card is missing a self-criticism — go re-read chapter 08.

## Requirements

1. **`model_card.md`** — all 12 sections, explicit version pins, honest limitations, attached appendices.
2. **`dataset_card.md`** — all seven Gebru sections plus CV-specific extensions.
3. **`risk_register_packet.md`** — one page; qualitative likelihood / impact only.
4. **`failure_gallery/`** — 10-30 images with README.
5. **Changelog section** on the model card (initially one entry: v1.0, today's date, you as author).
6. **Two-sentence self-review** at the top.
7. **Boundary citation** — a one-paragraph section noting what belongs to `ai-eval-engineer` (app-layer VLM eval) vs this model card. Chapter 08 details the handoff.
8. **No fabricated numbers**. Every number traces to an exercise output. `TBD — blocker for v1.0` is strictly preferred to a made-up plausible value.

## Starter guidance

- **Start from a template.** The [HuggingFace Model Card template](https://github.com/huggingface/hub-docs/blob/main/modelcard.md), the [Google Model Card Toolkit](https://github.com/tensorflow/model-card-toolkit), the [HELM Model Cards](https://crfm.stanford.edu/helm/latest/) — any of them give you a scaffold. Adapt to the chapter 08 structure.
- **Pull directly from the earlier exercises.** The per-slice table is from exercise-01's eval plan; the ImageNet-C numbers are from exercise-02; the adversarial table is from exercise-03; the WILDS gap is from exercise-04; the fairness table is from exercise-05. The model card is the *report*; the exercises produced the *evidence*.
- **The failure gallery is the most-read section.** Make the images legible — annotate with ground-truth vs prediction, mark the slice membership, label with a short caption. A grid of 10 well-captioned images beats 100 unlabeled thumbnails.
- **For the risk-register packet, do not score numerically.** The chapter 08 example scores `likelihood: likely / impact: severe`. The scoring schema lives with `ai-risk-engineer`; your job is to supply the qualitative inputs plus the evidence pointer.
- **The licence section is non-trivial.** If the dataset is CC-BY-NC-SA, the model inherits the non-commercial restriction. If the data has GDPR / Right-to-be-Forgotten obligations, say so. When unsure, write "pending legal review" rather than guessing.
- **Keep the model card living.** Changelog every edit. "Model card updated 2026-12-05 — added adversarial results from exercise-03" is a real entry.

## Acceptance criteria

A reviewer can:

1. Read `model_card.md` in 15 minutes and know (a) what the model is, (b) when to use it, (c) when not to use it, (d) what the per-slice performance looks like, (e) what the residual risks are.
2. Read `dataset_card.md` and know the provenance, composition, and limitations of the training data.
3. Read `risk_register_packet.md` and copy it into the enterprise risk register with minimal editing.
4. Open any image in `failure_gallery/` and understand what it illustrates from the attached caption.
5. Find the two-sentence self-review at the top and agree it identifies a real gap.
6. Find the `ai-eval-engineer` boundary section and know what is in scope for the app-layer harness vs this model card.

Self-check: if a reviewer skims only the top of your model card and the headline per-slice table, can they make a reasonable "ship / don't ship" call? If not, you have buried the lead — push the headline number and the critical limitation higher.

## Stretch goals

- **Publish to Hugging Face Hub.** If the model is shareable, push it + the model card. The HF card renderer will visibly expose gaps (empty sections look empty).
- **Generate the model card from JSON.** Use the [Model Card Toolkit](https://github.com/tensorflow/model-card-toolkit) to author the card from a structured JSON — a `model_card.json` the CI pipeline can produce from the eval runs. The markdown becomes a view of the JSON.
- **Croissant metadata export.** Emit a [Croissant JSON-LD](https://github.com/mlcommons/croissant) file for the dataset; emit a machine-readable summary for the model. [ML Commons Croissant](https://mlcommons.org/working-groups/data/datasets/) is the emerging standard.
- **Pair with an `ai-eval-engineer` hand-off doc.** Write the one-page app-layer-eval-contract that a peer would use to wrap your model in DeepEval / Promptfoo / ragas / LangSmith / TruLens. What model-level numbers do they need from you to run their app-level audit?
- **Red-team review the model card.** Give the three documents to a colleague playing the role of a skeptical reviewer (or `ai-risk-engineer`); ask them to list ten questions the documents leave unanswered. Fold the answers back into v1.1. Revise the self-review.
- **Multi-model portfolio variant.** If you have two models (e.g., detector + tracker, or two generations of the same model), author two model cards and a portfolio-level summary that cross-references both. The portfolio view is where staff-altitude tension lives.
- **ISO/IEC 42001 + EU AI Act cross-walk.** Map each section of the model card to the corresponding requirement in [ISO/IEC 42001 AI Management Systems](https://www.iso.org/standard/81230.html) and the [EU AI Act Annex II traceability requirements](https://artificialintelligenceact.eu/). Attach as an appendix. This is the artefact that will go in front of a regulator.
- **Deprecation plan.** Write the explicit deprecation plan for v1.0: when does it retire, what supersedes it, how long are deployed instances supported, when are the weights purged. Deprecation is maintenance; without it the maintenance section is incomplete.
