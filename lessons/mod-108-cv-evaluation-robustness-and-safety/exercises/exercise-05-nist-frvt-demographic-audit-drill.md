# exercise-05: NIST FRVT Demographic Audit Drill

**Estimated effort:** 3 hours.

## Objective

Run a **NIST FRVT-style demographic audit** against a CV model that affects humans — a face-verification model, a pedestrian detector, an attribute classifier, or an age / emotion recogniser — produce the per-demographic error-rate table at a defined operating point, and ship the fairness-audit section that goes into appendix D of the model card. The exercise targets chapter 07 end-to-end.

The deliverable is a Python script, a results CSV, a half-page fairness-audit markdown section, and — critically — a one-paragraph discussion of **which fairness criterion matches the product's failure mode** and why. A reviewer should read the audit section and know **(a)** which demographic group the model fails most on, **(b)** whether the gap is statistically significant, and **(c)** the mitigation plan.

## Prerequisites

- Chapter 07 of this module.
- A **model to evaluate**. Options:
  - **Face verification** — any pretrained face recogniser (`insightface`, `face_recognition`, [`facenet-pytorch`](https://github.com/timesler/facenet-pytorch)). Verification is the NIST FRVT 1:1 setting.
  - **Pedestrian detector** — any YOLOv8 / Faster R-CNN; run inference on a demographic-labelled dataset.
  - **Attribute classifier** — a FairFace-trained age / sex / race classifier; audit it on a held-out demographic-balanced test set.
  - **Smile / emotion recogniser** — similar shape.
- A **demographic-labelled test set**. Options:
  - **FairFace** ([Karkkainen & Joo, WACV 2021, arXiv:1908.04913](https://arxiv.org/abs/1908.04913); [GitHub](https://github.com/joojs/fairface)) — balanced across 7 racial groups, 2 genders, 9 age groups. Public.
  - **Casual Conversations v1 / v2** ([Hazirbas et al., arXiv:2104.02821](https://arxiv.org/abs/2104.02821); [Casual Conversations v2, arXiv:2303.04838](https://arxiv.org/abs/2303.04838)) — self-identified demographics. Requires an application; use v1 if you can.
  - **Demogpairs / BUPT-Balancedface** — face-recognition demographic-balanced sets.
  - A dataset from [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) exercises if it has demographic labels.
- Standard Python stack (pandas, numpy, scipy, matplotlib / seaborn, scikit-learn).

## Problem statement

### Part 1 — the audit script (`audit.py`)

Run the audit. Required steps:

1. **Load the model** at a pinned SHA.
2. **Load the demographic-labelled test set** at a pinned version.
3. **Choose an operating point.** For face verification, a threshold that corresponds to `FMR = 10^-3` on the full set is a sensible default; for detection, the product's shipping confidence threshold; for classification, the default softmax-argmax.
4. **Enumerate demographic axes.** Sex (or self-identified gender), skin tone (Monk Skin Tone preferred; Fitzpatrick acceptable with a note), age-band, race (if the dataset supplies it; note that race is a social construct and a label of convenience in FairFace).
5. **Compute per-group metrics** at the chosen operating point:
   - For face verification: FMR and FNMR per group. Also FTE / FTA if the pipeline can refuse to produce a template.
   - For detection: recall, precision, F1 per group (equal-opportunity-flavoured — chapter 07 argues recall is the right CV detection fairness criterion in safety-critical cases).
   - For classification: accuracy, per-class precision / recall, confusion-matrix-row-ratios.
6. **Compute intersectional breakdowns.** Sex × age-band, sex × skin-tone, age × skin-tone. These are where the biggest gaps often hide.
7. **Compute bootstrap CIs per group.** At least 1000 resamples; resample at the image or pair level.
8. **Compute the differentials.** For each metric, `(max_group_metric − min_group_metric)` and `max / min` ratio.

Emit `audit_results.csv` with rows `(group, n_samples, metric_name, metric_value, ci_lo, ci_hi)` and a section of intersectional rows.

### Part 2 — the fairness-audit section (`fairness_section.md`, half page)

Author a half-page markdown section intended for appendix D of the model card. Structure:

1. **Product context** — what is the model, who are the users, what is the safety / fairness-critical failure mode.
2. **Fairness criterion chosen** — demographic parity / equal opportunity / equalised odds / predictive parity / calibration-by-group. Justify with one sentence tied to the failure mode.
3. **Operating point** — the threshold or score cut-point.
4. **Demographic labels source** — self-ID / expert-annotated / classifier-estimated. Cite the source.
5. **Per-group table** — the FRVT-style grid (chapter 07 template).
6. **Intersectional table** — at least two axes.
7. **Differentials** — max-min and max/min ratio; note whether CIs cross zero.
8. **Interpretation** — one paragraph. Which group fails most? Is it statistically significant? Is it practically significant (given the product's cost structure)?
9. **Mitigation plan** — concrete. "Direct active-learning labelling budget toward MST 7-10 × age-band child", "re-balance training data", "adopt per-group calibration", "defer deployment". Not optional.
10. **Known limitations** — demographic coverage gaps, label-source weaknesses, operating-point sensitivity.

### Part 3 — threshold sensitivity

Chapter 07: fairness is operating-point-dependent. Sweep the threshold (for verification, 3-5 FMR targets; for detection, 3-5 confidence thresholds) and plot per-group recall / FNMR / accuracy as a function of threshold.

Save as `fairness_vs_threshold.png`. One line per demographic group. The plot shows whether the gap is stable across operating points or shifts with the threshold.

### Part 4 — the risk-register packet contribution (`risk_register_bit.md`, ≤ ½ page)

Chapter 08's handoff: the one-paragraph summary of the audit findings in a format `ai-risk-engineer` can copy into the risk register. Include:

- The finding (one sentence).
- The evidence pointer (link to `fairness_section.md`).
- A qualitative likelihood (unlikely / possible / likely / very likely).
- A qualitative impact (negligible / moderate / severe / critical).
- The proposed mitigation.
- The escalation path.

Do not score likelihood × impact numerically — the enterprise scoring schema lives with `ai-risk-engineer`; you supply the qualitative inputs.

## Requirements

1. **`audit.py`** — runs the audit end-to-end; reproducible with pinned seed + library SHAs.
2. **`audit_results.csv`** — per-group and intersectional metrics with bootstrap CIs.
3. **`fairness_section.md`** — half page per Part 2.
4. **`fairness_vs_threshold.png`** — threshold-sensitivity plot per Part 3.
5. **`risk_register_bit.md`** — half-page handoff per Part 4.
6. **Explicit demographic-label source citation.** No "well, we used the model to label demographics" without noting the inherited bias.
7. **No fabricated numbers.** Every number in the fairness section traces to a CSV row.
8. **Explicit fairness-criterion choice.** "Equal opportunity because under-detection in safety-critical pedestrian detection costs more than over-detection" is sharp; "fairness" alone is not.

## Starter guidance

- **Start with FairFace.** It is public, demographic-balanced, and designed for fairness research. Runs in minutes on a CPU for the eval layer.
- **If you audit a face verifier**, generate pairs: within each (sex × race × age-band) group, sample N mated pairs (same identity, two photos) and N non-mated pairs (two identities, same group). Compute cosine similarity, threshold, count FM / FNM.
- **If you audit a pedestrian detector**, FairFace will not work — you need a detection dataset. Options: use [Casual Conversations v2](https://arxiv.org/abs/2303.04838) if you can, or a dataset from your work. Alternatively, run the audit on a dataset like [COCO person-category images] joined with [FairFace labels] via face-detection + attribute-classification (clearly document the inherited bias of that pipeline).
- **For Monk Skin Tone**, FairFace ships with Fitzpatrick-style race labels, not MST. Note that in your demographic-labels-source section and use the FairFace categories; for a more rigorous audit, apply MST-10 labels manually to a subset.
- **For bootstrap CIs on verification**, resample at the **pair** level, not the image level — pairs are the evaluation unit.
- **For detection**, resample at the **image** level; per-group recall is a sum over images.
- **Keep the fairness-criterion justification tight.** A one-sentence argument is the deliverable; a five-paragraph discourse is not. Chapter 07 has the mapping — pedestrian / safety-critical = equal opportunity; verification / biometric = per-group FMR / FNMR; retrieval = per-group FAR / recall@K; generative = representation / stereotype.

## Acceptance criteria

A reviewer can:

1. Run `python audit.py` and reproduce `audit_results.csv`.
2. Read `fairness_section.md` and identify the worst-affected demographic group, the differential magnitude, and the fairness-criterion choice within 60 seconds.
3. See the `fairness_vs_threshold.png` plot and spot whether the gap is stable across operating points.
4. Read `risk_register_bit.md` and copy it verbatim into a risk-register entry without needing to ask clarifying questions.
5. Trace every number in `fairness_section.md` to a specific CSV row.

Self-check: if you wrote "no bias found", re-read the audit. On any realistic dataset with a realistic model, there is a gap somewhere. Either you have not sliced finely enough, or you have missed the intersectional view.

## Stretch goals

- **Post-hoc calibration by group.** Apply temperature scaling per demographic group (chapter 04). Report the ECE delta and whether the per-group gap closed.
- **Threshold-per-group.** Pick a different threshold per group to equalise FNMR; report the resulting per-group FMR. This is the [Hardt et al. 2016](https://arxiv.org/abs/1610.02413) equal-opportunity-at-the-expense-of-FMR trade-off. Report how `ai-risk-engineer` would score the trade.
- **Second fairness criterion**. Run the audit under both equal opportunity and predictive parity (precision). Chapter 07: the two are mutually inconsistent when base rates differ (Chouldechova impossibility); demonstrate empirically.
- **Comparison to a published-model baseline.** FRVT publishes per-algorithm numbers; find a RobustBench / HuggingFace model with published FRVT-style results and report the delta.
- **Monk Skin Tone re-labelling.** For 100 images in your test set, re-label with MST-10 manually (a second rater is nice). Measure the Fitzpatrick → MST mapping and report the drift. Fitzpatrick's "Type VI" collapses several MST categories; the drift matters.
- **Generative fairness audit variant.** If you work with a T2I model, run the Luccioni-style representation audit ([Stable Bias, arXiv:2303.11408](https://arxiv.org/abs/2303.11408)) on 100 neutral occupation prompts. The methodology is different; the deliverable shape (per-group counts + interpretation + mitigation) is the same.
- **Legal mapping**. For your product's deployment geography, cite the specific regulation (EU AI Act Annex III, NYC LL 144, CA AB 2930, etc.) and map each section of the audit to the regulatory requirement. Attach as an appendix.
- **Pair with exercise-06.** Fold the fairness section into a full model card; the fit-for-purpose test is whether appendix D can stand alone or if it has to lean on earlier sections.
