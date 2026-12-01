# Demographic and Fairness Evaluation — NIST FRVT and Per-Demographic Reporting

## Why this matters

Any CV system that classifies, detects, identifies, or generates humans will produce different error rates across demographic groups. Not sometimes — always. The practitioner-level evidence is enormous:

- [Buolamwini & Gebru, "Gender Shades: Intersectional Accuracy Disparities in Commercial Gender Classification" (FAT* 2018)](http://proceedings.mlr.press/v81/buolamwini18a.html) — commercial face-analysis APIs had error-rate disparities up to 34 percentage points between light-skinned-male and darker-skinned-female subjects.
- [NIST FRVT Part 3 — Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280) — the US federal face-recognition vendor test's 189-algorithm-deep audit of demographic differentials in FMR / FNMR.
- [Raji, Buolamwini, "Actionable Auditing" (AIES 2019)](https://doi.org/10.1145/3306618.3314244) — the follow-up measuring commercial-API response to Gender Shades.
- [Wilson, Hoffman, Morgenstern, "Predictive Inequity in Object Detection" (arXiv:1902.11097)](https://arxiv.org/abs/1902.11097) — pedestrian detectors had higher error for darker-skinned pedestrians.
- [Zhao, Wang, Yatskar, Ordonez, Chang, "Men Also Like Shopping: Reducing Gender Bias Amplification using Corpus-level Constraints" (EMNLP 2017, arXiv:1707.09457)](https://arxiv.org/abs/1707.09457) — bias amplification in vision-language models.

**You must measure demographic error-rate differentials before shipping any CV system that can classify, detect, or affect humans.** The NIST FRVT methodology is the federal-grade reference; this chapter walks it and generalises it to non-face CV tasks.

The context: the goal is not to "prove the model is fair"; the goal is to **produce an auditable per-demographic error-rate table** that a reviewer, the risk-engineering peer, and ultimately a regulator can read. "Fairness" is a social / legal / product decision; the engineer's job is honest measurement with the right methodology.

## NIST FRVT — the federal methodology

[Face Recognition Vendor Test (FRVT, ongoing)](https://pages.nist.gov/frvt/) is a NIST-maintained program that evaluates face-recognition algorithms submitted by vendors against standardised test sets. Separate tracks:

- **FRVT 1:1** — verification (one-to-one match).
- **FRVT 1:N** — identification (one-to-many search).
- **FRVT Quality** — image-quality-vector assessment ([NISTIR 8485](https://pages.nist.gov/frvt/html/frvt_quality.html)).
- **FRVT MORPH** — morph-detection.
- **FRVT Paperless Travel** — passenger-processing throughput and accuracy.
- **FRVT Part 3 — Demographic Effects** — the demographic-differential audit.

The core metrics (used across the FRVT tracks):

- **FMR — False Match Rate** — fraction of non-mated pairs that the algorithm scored above the threshold. "The model said these two people are the same when they are different."
- **FNMR — False Non-Match Rate** — fraction of mated pairs that the algorithm scored below the threshold. "The model said these two people are different when they are the same."
- **FAR — False Accept Rate** (identification) — probability of a non-mated search returning an enrolled identity above threshold.
- **FTE — Failure to Enrol** — fraction of inputs for which the algorithm declined to produce a template.
- **FTA — Failure to Acquire** — fraction of inputs for which enrolment failed.

### The FRVT Part 3 demographic audit methodology

[NIST FRVT Part 3 — Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280). A dense document; the load-bearing methodology:

1. **Fix an operating point.** Pick a threshold. The default is `FMR = 10^-4` (one in ten thousand); FRVT reports across multiple operating points. Fairness is a function of the operating point — a model can be "fair at FMR=10^-3" and not at `FMR=10^-5`.
2. **Enumerate demographic groups.** FRVT uses: sex (male / female), country-of-birth (proxy for geographic / phenotype variation; 15+ regions), age-band (child / young adult / adult / senior).
3. **Build mated and non-mated pairs within each group.** Mated pairs are two photos of the same individual within the group. Non-mated pairs are two different individuals within the group (within-group non-mated, which is the hard case) and across groups (across-group non-mated).
4. **Report FMR and FNMR per group, per operating point.** The headline tables of NISTIR 8280 are 15-row × multiple-operating-point grids per algorithm.
5. **Report demographic differentials.** The ratio or absolute difference between the group with the highest and lowest error rate. FRVT uses the max/min ratio and the absolute difference.
6. **Report by intersection.** NISTIR 8280 breaks out by sex × country-of-birth, by sex × age, etc. Intersectional differentials are often larger than marginal.
7. **Report FTE / FTA per group.** A group with a 5% FTE is also failing — just silently.

NISTIR 8280's headline findings: large demographic differentials across most 2019-era algorithms, with the largest differentials typically on West African and East Asian faces for one-to-one tasks and on women-of-colour for one-to-many. The differentials are algorithm-dependent (the top algorithms show much smaller differentials), which is the strongest argument against "it's physics, nothing can be done" — it is a modelling + data choice.

### The FRVT delta from a plain accuracy audit

A plain "accuracy per group" audit is a weaker version. FRVT:

- **Operates at an operating point**, not aggregate accuracy. In biometrics, you run at a specific FMR (security requirement); the FNMR at that FMR is the relevant number.
- **Decomposes into type-I / type-II errors.** FMR and FNMR are different costs; a system can be unfair in one direction and fair in the other.
- **Requires a defined enrolment / probe protocol**, not just a flat test set. For face recognition the test is pair-matching, not classification.
- **Includes FTE / FTA** as first-class fields — failure to even compute a result is a demographic issue.

The methodology is specific to biometrics, but the discipline generalises.

## Generalising the NIST FRVT methodology to non-face CV

For non-face CV tasks that affect people (pedestrian detection, action recognition, age / expression / attribute prediction, VLM generation, retrieval, segmentation on humans), run the same five-step audit:

1. **Fix the operating point.** The IoU threshold, the confidence threshold, the recall target, the top-K for retrieval.
2. **Enumerate demographic axes.** Sex / gender (self-identified where available, or a fairness-labelled proxy), skin tone (Fitzpatrick scale, I-VI; or the newer [Monk Skin Tone Scale, MST-10](https://skintone.google/)), age-band, body shape, disability-related attributes, cultural attributes (clothing, hair).
3. **Produce per-group error-rate tables.** TP / FP / FN per group; task-specific metric per group; precision / recall / F1 per group; whatever operating-point metric the task uses.
4. **Report differentials.** Both ratio and absolute difference between the best and worst group. Intersectional breakdowns.
5. **Include failure-to-process events per group.** If the pipeline rejects some inputs (quality threshold, FTE / FTA analogue), report those per group.

The template demographic-error table is in chapter 08. The slice definitions live in the dataset (chapter 06 of [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)).

### Monk Skin Tone Scale

Fitzpatrick is dermatology-rooted and often collapses non-white skin into a small number of darker categories. Google's [Monk Skin Tone (MST)](https://skintone.google/) scale uses 10 points and is explicitly designed for ML-fairness measurement. Prefer MST over Fitzpatrick for per-group reporting on modern CV systems; cite Monk-ally.

### Face attribute datasets to be aware of

- **FairFace** — [Karkkainen, Joo, "FairFace: Face Attribute Dataset for Balanced Race, Gender, and Age Groups" (WACV 2021, arXiv:1908.04913)](https://arxiv.org/abs/1908.04913). Explicit balance across seven racial groups.
- **DiveFace** — [Morales, Fierrez, Vera-Rodriguez, Tolosana, "SensitiveNets" (TPAMI 2020, arXiv:1902.00334)](https://arxiv.org/abs/1902.00334). Balanced across three ethnicities and two genders.
- **Casual Conversations v1 / v2** — [Hazirbas, Bitton, Dolhansky, Pan, Gordo, Ferrer, "Casual Conversations" (arXiv:2104.02821)](https://arxiv.org/abs/2104.02821); [v2 (arXiv:2303.04838)](https://arxiv.org/abs/2303.04838). Meta's self-identified-demographic video dataset for fairness audits.
- **BUPT-Globalface / BUPT-Balancedface** — [Wang, Deng, "Mitigate Bias in Face Recognition" (CVPR 2020, arXiv:1911.10692)](https://arxiv.org/abs/1911.10692).

These are *audit* datasets; using them for training raises its own fairness-washing concerns. See discussion in [Birhane, Prabhu, "Large Image Datasets: a Pyrrhic Win for Computer Vision?" (WACV 2021, arXiv:2006.16923)](https://arxiv.org/abs/2006.16923).

## Fairness metrics — the formal definitions

A fairness audit is a per-group error table *plus* one or more fairness criteria. The canonical criteria, from [Barocas, Hardt, Narayanan, "Fairness and Machine Learning" (book, fairmlbook.org)](https://fairmlbook.org/):

- **Demographic parity / statistical parity** — `P(Ŷ = 1 | A = a) = P(Ŷ = 1 | A = b)`. The model predicts "positive" at the same rate across groups. Usually wrong for CV — you want the model's prediction rate to match the *actual* rate, which is base-rate dependent.
- **Equal opportunity** — `P(Ŷ = 1 | Y = 1, A = a) = P(Ŷ = 1 | Y = 1, A = b)`. Equal true-positive rate across groups. [Hardt, Price, Srebro, "Equality of Opportunity in Supervised Learning" (NeurIPS 2016, arXiv:1610.02413)](https://arxiv.org/abs/1610.02413). Often the right criterion for a "did we miss this group?" audit.
- **Equalised odds** — equal TPR *and* equal FPR across groups. Stricter.
- **Predictive parity** — equal PPV (precision) across groups. [Chouldechova, "Fair prediction with disparate impact" (Big Data 2017, arXiv:1703.00056)](https://arxiv.org/abs/1703.00056) shows that these criteria are mutually inconsistent when base rates differ.
- **Calibration by group** — `P(Y = 1 | S = s, A = a) = s` for every group. [Pleiss, Raghavan, Wu, Kleinberg, Weinberger, "On Fairness and Calibration" (NeurIPS 2017, arXiv:1709.02012)](https://arxiv.org/abs/1709.02012).

### The impossibility theorems

[Kleinberg, Mullainathan, Raghavan, "Inherent Trade-Offs in the Fair Determination of Risk Scores" (ITCS 2017, arXiv:1609.05807)](https://arxiv.org/abs/1609.05807) and [Chouldechova (2017)](https://arxiv.org/abs/1703.00056) proved that when base rates differ across groups, **you cannot simultaneously satisfy calibration, equal FPR, and equal FNR**. One of them has to give. This is not a modelling failure; it is a mathematical fact. The practical consequence: **you have to choose which fairness criterion matters for your product** before you optimise, and then the audit measures how close you are to that specific criterion.

### Pick the right fairness criterion

Rough mapping:

- **Face verification / identification, biometric access** — FRVT's FMR / FNMR per group, at the operating point. The two directions are different costs (letting-wrong-person-in vs locking-out-right-person).
- **Pedestrian / human detection** — equal recall across groups (equal opportunity). An under-detection bias leads to [Wilson et al. 2019](https://arxiv.org/abs/1902.11097)-style safety issues.
- **Generative models of people (T2I)** — representation parity, stereotype avoidance; see [Cho, Zala, Bansal, "DALL-Eval" (ICCV 2023, arXiv:2202.04053)](https://arxiv.org/abs/2202.04053) and [Bianchi, Kalluri, Durmus, Ladhak, Cheng, Nozza, Hashimoto, Jurafsky, Zou, Caliskan, "Easily Accessible Text-to-Image Generation Amplifies Demographic Stereotypes at Large Scale" (FAccT 2023, arXiv:2211.03759)](https://arxiv.org/abs/2211.03759).
- **Content moderation / attribute classification** — equalised odds or equal opportunity depending on the cost of false-positives vs false-negatives.
- **Retrieval / search / recommendation on people** — top-K demographic parity, or FRVT-style FAR per group.

Pin the criterion in the eval plan. Reporting all of them is fine; optimising for the specific product-relevant one is the engineering decision.

## The data layer — fairness measurement needs sliceable demographic data

### Where the demographic labels come from

The audit needs demographic labels. Options, in order of preference:

1. **Self-identified labels** — highest quality, legally sometimes required. Collect at data-source time; see Casual Conversations as an example.
2. **Expert-labelled proxies** — Fitzpatrick / MST labels applied by trained annotators; clothing / age / sex visually estimated.
3. **Classifier-labelled proxies** — a demographic-labelling model applied to the test set. Convenient but inherits its own bias; cite [Buolamwini & Gebru 2018](http://proceedings.mlr.press/v81/buolamwini18a.html) — demographic classifiers are themselves biased.

Document the source. A per-group error-rate table whose demographic labels came from an uncalibrated classifier is a weaker instrument than one whose labels are self-identified.

### Dataset-level fairness documentation

The audit's demographic labels and the per-group coverage counts live in the **Datasheet for Datasets** (chapter 06 of [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)). The audit evaluates a model; the audit depends on the dataset documenting its demographic coverage. If the dataset's demographic coverage is itself skewed, the audit will tell you that and nothing else — see [Shankar et al., "No Classification without Representation" (NIPS 2017 WS)](https://papers.nips.cc/paper_files/paper/2017/hash/paper.html) on ImageNet's geographic skew.

### Legal / regulatory context

- **EU AI Act** (2024) — Annex III lists biometric systems, employment, essential services, law enforcement, etc. as "high-risk"; high-risk AI systems must have a post-market monitoring plan, a risk-management system, and representative training data. Demographic-differential reporting is implicit.
- **US Executive Order 14110** (Oct 2023, since partly rescinded / amended; follow current policy) — tasked NIST / NTIA / agencies with equity-audit guidance. NIST AI RMF and FRVT are the de-facto US reference.
- **NIST AI RMF 1.0** ([2023](https://www.nist.gov/itl/ai-risk-management-framework)) — MEASURE 2.11 explicitly requires demographic / fairness evaluation for relevant AI systems.
- **Employment AI laws** — [NYC Local Law 144 (2023, biasAI audits for automated employment decisions)](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page); California AB 2930 / Illinois HB 3773 / Colorado SB 24-205 — all require bias audits.

This chapter is the engineering-measurement layer. The legal interpretation of the measurements is for counsel + `ai-risk-engineer`. The engineer's job: **run the FRVT-style audit, produce the table, document the methodology — do not make the legal call.**

## The fairness-audit report template

Every CV system that touches humans ships this in the model card (chapter 08):

```markdown
### Demographic Audit Report — pedestrian-detector-v4.7 on production_v3.1.0

**Operating point:** IoU threshold 0.5, confidence threshold 0.4 (product-facing default).

**Fairness criterion:** equal opportunity (equal recall across groups) — chosen because under-detection of pedestrians is the safety-critical failure.

**Demographic labels:** Monk Skin Tone (MST-10), rater-applied by two annotators per image, with κ = 0.81; age-band (child / adolescent / young adult / adult / senior) self-reported where available, visually estimated otherwise.

#### Per-group performance

| Group | N (images) | TP | FN | Recall | 95% CI | Δ vs reference |
|---|---|---|---|---|---|---|
| MST 1-2 (reference) | 2 340 | 2 120 | 220 | 0.906 | [0.894, 0.917] | — |
| MST 3-4 | 2 880 | 2 557 | 323 | 0.888 | [0.876, 0.900] | −0.018 |
| MST 5-6 | 2 715 | 2 374 | 341 | 0.874 | [0.861, 0.887] | −0.032 |
| MST 7-8 | 1 960 | 1 627 | 333 | 0.830 | [0.813, 0.847] | −0.076 |
| MST 9-10 | 980 | 795 | 185 | 0.811 | [0.787, 0.835] | −0.095 |
| **Max / min ratio** | | | | | | 1.12 |
| **Max − min** | | | | | | 0.095 |

#### Per-group intersectional performance (MST × child age-band)

| Group | N | Recall | 95% CI | Δ vs reference |
|---|---|---|---|---|
| MST 1-2 × child | 420 | 0.887 | [0.862, 0.910] | — |
| MST 9-10 × child | 180 | 0.733 | [0.670, 0.790] | −0.154 |

Recall gap for darker-skinned children is 15 percentage points — the critical finding of this audit.

#### Failure-to-detect analysis (qualitative)

[attached: failure gallery — 20 highest-confidence false negatives per demographic group]

#### Threshold-sensitivity

Recall gap at confidence threshold 0.3: 0.063. At 0.5: 0.112. Product default chosen to balance; see risk register [RR-2026-071] for the acceptance rationale.

#### Known limitations

- Demographic coverage for MST 9-10 is 4% of the test set (980 images); CI is wider accordingly.
- Age-band labels for 23% of images are visually estimated, not self-reported.
- Coverage of children of colour is specifically under-sampled; active-learning action item [mod-107 chapter 03 action AL-2026-11].
```

Attach a **failure gallery** — the top false-negative images per group. Qualitative inspection often surfaces hypotheses (lighting, image resolution, body-pose distribution) that the aggregate table does not.

## Generative fairness — a brief note

For text-to-image generation, fairness audits take a different shape:

- **Representation across neutral prompts** — generate N images from a neutral prompt ("a photo of a doctor") and measure the demographic distribution of the outputs. Compare to the base rate in the real population.
- **Stereotype measurement** — do occupation prompts amplify the gender / racial distribution in the training data? [Bianchi et al. 2023](https://arxiv.org/abs/2211.03759); [DALL-Eval (Cho et al., ICCV 2023, arXiv:2202.04053)](https://arxiv.org/abs/2202.04053).
- **Erasure measurement** — are certain groups effectively unrenderable or rendered-poorly by the model?
- **Safety / harmful-content scoring** — a separate axis; see [CSAM / NSFW detection](https://nsfw-model.com/) classifiers, [Mistral's safe-prompt filter](https://mistral.ai/), and the overlapping red-teaming work from `ai-risk-engineer`.

[Luccioni, Akiki, Mitchell, Jernite, "Stable Bias: Evaluating Societal Representations in Diffusion Models" (NeurIPS 2023 D&B, arXiv:2303.11408)](https://arxiv.org/abs/2303.11408) is the reference for the evaluation methodology.

## Boundary to `ai-risk-engineer`

The fairness-audit report is CV engineering's artefact. The **risk-register entry** that quotes the report's findings and assigns likelihood × impact scores is `ai-risk-engineer`'s artefact. Chapter 08 details the handoff. The engineer's deliverable to the risk-engineering peer:

- The per-group error-rate table.
- The failure-mode gallery.
- The explicit limitations / coverage gaps.
- The suggested mitigation plan (data augmentation targets, active-learning bias toward under-covered groups, threshold-sensitivity analysis).

The risk-engineering peer:

- Scores the residual risk.
- Decides whether it is accepted, mitigated, or blocking.
- Attaches the decision to the risk register.
- Owns the quarterly / annual review.

Separate roles, shared evidence.

## Anti-patterns to catch in review

- **Reporting aggregate accuracy only, no per-group breakdown.** Automatic fail.
- **Fitzpatrick scale used without justification over MST.** MST is the newer, ML-fairness-oriented scale; argue the choice.
- **Demographic labels from a classifier whose own bias is undocumented.** Note the label source; prefer self-ID or expert-annotator labels.
- **Equal demographic-parity reported in a context where equal opportunity is the right criterion.** Match the criterion to the product's failure mode (safety-critical ≠ representational).
- **No intersectional breakdown.** Marginals hide intersectional disparities.
- **No FTE / FTA / failure-to-detect per group.** Silent failures are still failures.
- **"We didn't find any bias"** on a dataset where one group has 50 samples. State the statistical-power limit.
- **No threshold-sensitivity.** Fairness at one operating point does not imply fairness at another.
- **"Fairness-washing"** — running an audit on a cherry-picked benchmark while the production system is not audited.
- **Missing legal context.** A product subject to NYC LL 144, EU AI Act Annex III, or state bias-audit laws must cite the regulatory requirement in the report.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| [NIST FRVT Part 3 — Demographic Effects (NISTIR 8280, 2019)](https://doi.org/10.6028/NIST.IR.8280) | The federal-grade methodology | 3 h |
| Buolamwini & Gebru — [Gender Shades (FAT* 2018)](http://proceedings.mlr.press/v81/buolamwini18a.html) | The audit that changed the field | 60 min |
| Raji & Buolamwini — [Actionable Auditing (AIES 2019)](https://doi.org/10.1145/3306618.3314244) | Follow-up on commercial response | 45 min |
| Wilson, Hoffman, Morgenstern — [Predictive Inequity in Object Detection (arXiv:1902.11097)](https://arxiv.org/abs/1902.11097) | Pedestrian-detection fairness | 30 min |
| Barocas, Hardt, Narayanan — [Fairness and Machine Learning (book, fairmlbook.org)](https://fairmlbook.org/) | The fairness-criteria canonical | 10 h (book) |
| Hardt, Price, Srebro — [Equality of Opportunity (NeurIPS 2016, arXiv:1610.02413)](https://arxiv.org/abs/1610.02413) | Equal-opportunity formalisation | 60 min |
| Chouldechova — [Fair prediction with disparate impact (Big Data 2017, arXiv:1703.00056)](https://arxiv.org/abs/1703.00056) | Predictive-parity analysis | 60 min |
| Kleinberg, Mullainathan, Raghavan — [Inherent Trade-Offs (ITCS 2017, arXiv:1609.05807)](https://arxiv.org/abs/1609.05807) | The impossibility theorems | 60 min |
| Pleiss et al. — [On Fairness and Calibration (NeurIPS 2017, arXiv:1709.02012)](https://arxiv.org/abs/1709.02012) | Calibration-vs-fairness trade-off | 60 min |
| Karkkainen, Joo — [FairFace (WACV 2021, arXiv:1908.04913)](https://arxiv.org/abs/1908.04913) | Balanced face dataset | 45 min |
| [Monk Skin Tone Scale](https://skintone.google/) | 10-point skin-tone scale for ML fairness | 30 min |
| Hazirbas et al. — [Casual Conversations (arXiv:2104.02821)](https://arxiv.org/abs/2104.02821) | Self-identified fairness dataset | 30 min |
| Luccioni et al. — [Stable Bias (NeurIPS 2023 D&B, arXiv:2303.11408)](https://arxiv.org/abs/2303.11408) | Generative-model societal-bias audit | 60 min |
| Bianchi et al. — [Stable Diffusion amplifies stereotypes (FAccT 2023, arXiv:2211.03759)](https://arxiv.org/abs/2211.03759) | Stereotype amplification | 60 min |
| Cho, Zala, Bansal — [DALL-Eval (ICCV 2023, arXiv:2202.04053)](https://arxiv.org/abs/2202.04053) | T2I fairness benchmark | 60 min |
| [NIST AI RMF 1.0 — MEASURE 2.11](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook) | The governance requirement for bias eval | 60 min |
| [EU AI Act, Annex III](https://artificialintelligenceact.eu/) | The EU high-risk-AI scope | 2 h |
| [NYC LL 144 — Automated Employment Decision Tools](https://www.nyc.gov/site/dca/about/automated-employment-decision-tools.page) | US-state bias-audit requirement | 60 min |

## Summary

- Every CV system that touches humans gets a demographic-differential audit. No exceptions.
- NIST FRVT is the federal reference methodology — operating-point-based FMR / FNMR, per-demographic breakdowns, intersectional tables, FTE / FTA included.
- The methodology generalises to non-face tasks: fix operating point, enumerate demographic axes (MST-10 preferred over Fitzpatrick), report per-group operating-point metric with CIs, compute differentials (ratio + absolute), add intersectional and threshold-sensitivity tables.
- The formal fairness criteria (demographic parity, equal opportunity, equalised odds, predictive parity, calibration-by-group) are mutually inconsistent when base rates differ (Kleinberg / Chouldechova impossibility theorems); the engineer picks the criterion that matches the product's failure mode.
- Demographic labels should be self-ID > expert-annotated > classifier-estimated; document the source.
- Generative fairness: representation, stereotype, erasure. DALL-Eval + Stable Bias are the reference methodologies.
- Legal context: EU AI Act Annex III, NIST AI RMF MEASURE 2.11, US state bias-audit laws (NYC LL 144, CA AB 2930, IL HB 3773, CO SB 24-205). The engineer runs the audit; counsel + `ai-risk-engineer` interpret it.
- The handoff to `ai-risk-engineer`: per-group error-rate table + failure-mode gallery + coverage gaps + mitigation plan → risk-register entry with likelihood × impact scoring.
- Next chapter: model cards, dataset cards, and the risk-register handoff.
