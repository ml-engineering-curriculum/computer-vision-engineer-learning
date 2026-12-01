# exercise-05: Face-Recognition NIST-FRVT Reporting Recipe

**Estimated effort:** 4 hours.

## Objective

Produce an **auditable per-demographic face-recognition performance report** using the NIST FRVT methodology on an open face-recognition dataset, with FMR / FNMR / FTE at one or more specified operating points, intersectional breakdowns, and a written note on which EU AI Act article(s) the system would fall under and why. The deliverable is the kind of report the chapter-07 `ai-governance-analyst` consumption contract expects to receive. The exercise exercises chapter 06 + chapter 07 and composes with [mod-108 chapter 07](../../mod-108-cv-evaluation-robustness-and-safety/07-demographic-fairness-and-nist-frvt.md).

This exercise uses **only openly-licensed face datasets with demographic labels**; do not use any dataset of real individuals who have not consented to research use, and verify licensing of whatever dataset you pick. Do **not** train or retrain a face-recognition model for this exercise — the exercise is about **auditing a pretrained model**, not producing one.

## Prerequisites

- Chapters 01 + 06 + 07 of this module.
- [Mod-108 chapter 07](../../mod-108-cv-evaluation-robustness-and-safety/07-demographic-fairness-and-nist-frvt.md).
- An open pretrained face-recognition model — the [InsightFace model zoo](https://github.com/deepinsight/insightface/tree/master/model_zoo) is the recommended source (ArcFace / AdaFace / CosFace variants). Install [`insightface`](https://github.com/deepinsight/insightface) + [`onnxruntime`](https://onnxruntime.ai/) for inference.
- An open face dataset with demographic labels. Recommendations:
  - **[FairFace](https://github.com/joojs/fairface)** ([Karkkainen & Joo, WACV 2021](https://arxiv.org/abs/1908.04913)) — balanced across 7 racial groups, 2 genders, 9 age bins. Research licence.
  - **[BUPT-Balancedface](https://arxiv.org/abs/1812.00194)** / **[RFW (Racial Faces in the Wild)](https://arxiv.org/abs/1812.00194)** — balanced identities across 4 racial groups.
  - **[BFW (Balanced Faces in the Wild)](https://arxiv.org/abs/2002.06483)** — balanced across gender + ethnicity.
- No GPU required for ArcFace / AdaFace inference on a few thousand images; a laptop CPU suffices.

## Problem statement

### Part 1 — pin the operating context

Before measurement, pin at the top of your report:

- **Hypothetical application**: your choice. Examples: "1:1 verification for corporate access control", "1:N identification against a 1,000-identity watchlist for a private-facility perimeter", "1:1 verification for KYC in a financial-services onboarding flow."
- **Operating point requirement**: the FMR at which the system is specified. Examples: `FMR = 10^-4` for access control; `FMR = 10^-6` for financial-services KYC.
- **Jurisdiction + regulatory classification**: where is the system deployed (EU / US-state-specific / UK / other), what Article 5 / 6 / Annex III analysis applies, what US state biometric laws might apply (BIPA / CUBI / Washington MyHealth).
- **Demographic axes you will report**: at minimum sex and race (or ethnicity, honestly named per the dataset's labelling). Add age-band + skin-tone (Monk Skin Tone preferred) if the dataset supports them.

Produce `01_context.md` with the above.

### Part 2 — build the mated and non-mated pair set

Using your chosen dataset:

1. **Enrol a template per subject** from one image per subject (if the dataset has multiple images per subject) or use the dataset's canonical identity-grouping.
2. **Build mated pairs**: within the dataset, pairs of images of the same subject.
3. **Build non-mated pairs**:
   - **Within-group non-mated**: both images from the same demographic group, different subjects.
   - **Across-group non-mated**: images from different demographic groups, different subjects.
4. Record per-demographic group counts; identify and flag **sparse groups** (e.g., "Southeast Asian female over 60" may have very few subjects).

Produce `02_pairs.md` with:

- Per-group subject / image / pair counts.
- Pair construction protocol (what counts as mated; what counts as non-mated).
- Any dataset-imposed constraints you had to work around.

### Part 3 — run inference + compute per-group FMR / FNMR

Using your chosen pretrained model:

1. Extract embeddings for every image (noting any image for which the model fails to enrol — that is the FTE event).
2. Compute cosine similarity for each mated and non-mated pair.
3. At your chosen operating-point FMR threshold:
   - For each demographic group (sex, race, intersections), report:
     - **FMR** (within-group and across-group).
     - **FNMR**.
     - **FTE** (fraction of images the model failed to enrol — if applicable to your pipeline).
     - **N_mated** and **N_non-mated** underlying each cell with a wide-CI note.
4. Report **demographic differentials**: max/min ratio and absolute difference in FNMR across groups at the fixed FMR.
5. Produce bootstrap 95% CIs on every top-line number per [mod-108 chapter 04](../../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md).

Produce `03_frvt_tables.md` with:

- The **main grid**: rows = demographic group (per sex × race / ethnicity cell), columns = FMR / FNMR / FTE at the operating point, with CIs.
- The **differential summary**: max-over-min FNMR ratio + absolute difference + the two groups driving the extreme.
- A **plot**: ROC per group (or DET per group) at a suitable scale.

### Part 4 — the intersectional analysis

Produce `04_intersectional.md`:

- The sex × race intersection grid (which is where Buolamwini & Gebru's "Gender Shades" effect typically appears most strongly).
- Where available, sex × skin-tone intersections (Monk Skin Tone preferred; report the mapping from dataset labels if MST isn't directly available).
- Comment on whether the intersectional differential is **larger than** either marginal differential (it usually is).

### Part 5 — the 1:N analysis (if applicable)

If your pinned application is 1:N identification:

- Build a gallery of, say, 1,000 random identities from your dataset.
- For each probe (each remaining image) report whether the top-1 match is correct + at what similarity.
- Report **FPIR (False-Positive Identification Rate)** and **FNIR (False-Negative Identification Rate)** per demographic group at a defined threshold.
- Note the N-dependency: FMR × N ≈ FPIR scaling at low FMR.

If your pinned application is 1:1 only, document in `05_1toN_scope.md` that 1:N is out of scope + under what conditions it would be in scope.

### Part 6 — the operating-point policy

Produce `06_operating_point.md`:

- The specified FMR operating point.
- The corresponding threshold (computed from your test set's non-mated similarity distribution).
- A statement on whether the **threshold is group-dependent** (some systems apply a per-group threshold to equalise FNMR at a fixed FMR; this is a policy choice with trade-offs). Discuss whether your system uses a group-dependent threshold and why/why not.
- The fairness metric you are prioritising — equal FMR, equal FNMR, equalised odds, or none — with a one-paragraph defence.

### Part 7 — the AI-Act + biometric-law classification note

Produce `07_regulatory_classification.md`:

- Whether the pinned system would be a **prohibited practice** under EU AI Act Article 5 (most will not; 1:1 verification at a corporate door is not prohibited; watchlist identification in a publicly accessible space is likely prohibited).
- Whether it would be **high-risk** under Annex III(1)(a) (most non-prohibited biometric identification systems are) — and a brief mapping to the Article 9 / 10 / 13 / 14 / 15 obligations the system would carry.
- Whether Article 14(5)'s **two-person rule** applies and how the system's UX would implement it.
- Whether Article 50 transparency obligations (signage / notification) apply.
- Any US state biometric laws (BIPA, CUBI, etc.) that would apply given the pinned jurisdiction.
- The **handoff** to `ai-governance-analyst`: what you have authored + what you are leaving for them to author.

### Part 8 — the hand-off package

Produce `00_index.md` at the root:

```
# Face Recognition Audit — <Model> on <Dataset>
# Hypothetical application: <pinned>
# Operating point: FMR = 10^-4
# Jurisdiction: <pinned>
# Authored by: CV engineering, <name>, <date>

01_context.md                  Pinned application + operating context
02_pairs.md                    Pair construction + per-group counts
03_frvt_tables.md              Per-group FMR / FNMR / FTE at operating point
04_intersectional.md           Sex × race × skin-tone intersections
05_1toN_scope.md               1:N analysis or scope note
06_operating_point.md          Threshold choice + fairness-metric policy
07_regulatory_classification.md Article 5 / 6 / Annex III analysis + handoff
```

## Requirements

1. **Pinned operating context** (application, operating point, jurisdiction, demographic axes).
2. **Pair construction** with per-group counts + protocol documentation.
3. **Per-group FMR / FNMR / FTE table** at the specified operating point, with bootstrap CIs on every number.
4. **Intersectional breakdown** at minimum sex × race.
5. **1:N analysis** or an explicit scope note.
6. **Operating-point policy** with a defended fairness-metric choice.
7. **Regulatory classification note** mapping to Article 5 / 6 / Annex III + applicable US state law.
8. **Handoff index** that a hypothetical `ai-governance-analyst` could consume.
9. **Reproducibility**: dataset version, model version, inference script, commit SHA.

## Starter guidance

- **This is a measurement exercise, not a modelling exercise.** Do **not** train or retrain the face-recognition model. Use a pretrained InsightFace model (ArcFace-r100 or AdaFace are fine); audit it.
- **FairFace is the recommended dataset** if you want balanced demographic labels. BUPT-Balancedface / RFW are stronger for 1:1 benchmarking because they are built as benchmarks with constructed mated/non-mated pairs.
- **Use open datasets only** — do not use scraped web faces; do not use the retracted MS-Celeb-1M. Any product that uses non-consented faces for training or evaluation is professionally indefensible today.
- **Pair-construction is where exercises go wrong** — be careful that mated pairs are same-subject across images, not same-image-with-different-augmentation.
- **Cosine-similarity threshold** is computed from the non-mated similarity distribution: threshold at the Xth-percentile such that `1 - percentile/100 = FMR`. A typical FMR=10^-4 threshold for an ArcFace-r100 is around cosine ≈ 0.2–0.3 on web faces; it is dataset-dependent.
- **Confidence intervals widen fast for rare cells.** A sex × race × age cell with 20 subjects produces very wide CIs; report them wide and honestly, don't trim.
- **Monk Skin Tone (MST) vs Fitzpatrick**: if your dataset uses Fitzpatrick I-VI, consider a published MST mapping (several exist in the literature) or use Fitzpatrick directly and explain. MST is the newer, preferred scale for ML fairness work.
- **Face-image-dataset licensing**: FairFace is research-licensed; BUPT-Balancedface is research-licensed; RFW requires an application. Check your institution's licensing of any dataset you touch before running.
- **Honesty about scope**: this is an audit of a pretrained model on an open dataset. The product-specific audit would require the product's actual deployment images + the product's actual threshold + the product's actual watchlist. Flag this in `01_context.md`.

## Acceptance criteria

A reviewer can:

1. Reproduce the embedding extraction + similarity computation in <15 minutes from your `README.md`.
2. Pick any demographic group and read its FMR / FNMR / FTE from `03_frvt_tables.md`.
3. Confirm that bootstrap CIs are reported on every top-line number.
4. Read `07_regulatory_classification.md` and understand which article(s) apply + what remains the governance analyst's job.
5. Read `06_operating_point.md` and understand whether the system uses a group-dependent threshold + why.

Self-check: hand `03_frvt_tables.md` to a colleague and ask: "which demographic group would be most likely to experience false rejections at the deployed operating point, and by how much more than the best group?" They should be able to answer from the table in 60 seconds.

## Stretch goals

- **Audit a second model** — rerun the audit with a different pretrained face-recognition model (AdaFace vs ArcFace vs CosFace); report whether the differential ranking across groups changes (often it does — this is why NISTIR 8280 produces per-algorithm reports).
- **Compare 1:1 vs 1:N** on the same dataset — document that 1:N FPIR is strictly higher than 1:1 FMR at the same operating point.
- **Add a group-dependent threshold experiment** — compute what per-group threshold would equalise FNMR at a fixed FMR; report the thresholds + the fairness-metric trade-off.
- **Full AI-Act Annex IV mapping** — not just the biometric-specific articles but the full Annex IV structure for your hypothetical system.
- **Hand-review by an adversarial peer** — "find the demographic group for which this report's claim is most under-supported by the evidence." Log; tighten.
- **Spoofing / liveness note** — add a one-paragraph section on what anti-spoofing the production system would need; cite the [ISO/IEC 30107-3](https://www.iso.org/standard/79520.html) presentation-attack-detection standard.
