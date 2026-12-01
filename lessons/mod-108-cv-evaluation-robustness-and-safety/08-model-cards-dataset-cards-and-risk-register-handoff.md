# Model Cards, Dataset Cards, and the Risk-Register Handoff

## Why this matters

Chapters 02-07 produced a pile of numbers: per-class mAP, PQ, HOTA, FID, HPSv2, MMMU, mCE, OOD-flag TPR, AutoAttack robustness, per-demographic recall. The pile is useful to the engineer who ran it; it is not useful to the next team, the reviewer, the risk-engineering peer, the counsel, or the auditor two years from now. The **model card** and the **dataset card** are the shipping documents that turn the pile into a readable, auditable artefact. The **risk register** is the enterprise-governance artefact that `ai-risk-engineer` (peer, level 25) consumes to decide whether the residual risk is acceptable.

This chapter is the authoring template for all three. The context: you already know the content from chapters 02-07; what you need now is the **structure, the specific fields CV-specific audiences demand, and the handoff interface** to the risk-engineering peer.

## Model cards — the CV-specific template

### The reference

[Mitchell, Wu, Zaldivar, Barnes, Vasserman, Hutchinson, Spitzer, Raji, Gebru, "Model Cards for Model Reporting" (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993). Nine sections: model details, intended use, factors, metrics, evaluation data, training data, quantitative analyses, ethical considerations, caveats and recommendations. The paper is short, concrete, and an hour's read.

The practical instantiation on the Hugging Face Hub: [HF Model Cards guide](https://huggingface.co/docs/hub/model-cards) and the [`model-cards` template](https://github.com/huggingface/hub-docs/blob/main/modelcard.md). The [Google Model Card Toolkit](https://github.com/tensorflow/model-card-toolkit) is the companion tooling.

The 2019 Mitchell schema is the foundation; the CV-specific extensions below fold the module's robustness / fairness evidence into it.

### The CV-specific model card

A reviewer should be able to read this in 15 minutes and know whether the model is safe to ship:

```markdown
# Model Card — detector-v4.7 (production pedestrian detector)

## Model details

- **Architecture:** YOLOv8-m backbone + customised detection head.
- **Model version:** v4.7 (semver pinned). SHA: `a7f2b1c...`.
- **Training recipe:** recipe-v3.2 (see `recipes/detector_v3_2.yaml`). Dataset: production_v3.1.0 ([datasheet](./datasheet_production_v3_1_0.md)).
- **Training compute:** 8 × H100 for 48 h; 6.5k H100-hours.
- **Date trained:** 2026-11-15; evaluated 2026-11-20.
- **Owners / contacts:** CV Perception team (@cv-perception on Slack); on-call rotation `cv-perception-oncall`.
- **License:** internal only; do not distribute externally. Weight-leak protocol in [IR-2026-14](./incident-response-template.md).

## Intended use

- **Primary use case:** forward-camera pedestrian detection for ADAS Level 2+ on vehicle class X, in operational design domain (ODD) documented in [odd-X-v4.pdf](./odd-X-v4.pdf).
- **Primary users:** the perception pipeline on vehicle class X, consuming detections at 20 Hz.
- **Out-of-scope use cases:**
  - Rear-camera / fisheye sensor: optics mismatch, not evaluated.
  - Low-light conditions below 10 lux: slice coverage < 2%, degraded performance.
  - Off-road scenes: ODD-excluded.
  - Any non-automotive use (surveillance, retail, etc.): not evaluated; use is explicitly forbidden by licence.
  - Any face-identification / biometric use: forbidden by licence and by data-source consent.

## Factors

- **Relevant demographic factors:** pedestrian skin tone (MST-10), age-band, body size. See fairness-audit section.
- **Relevant environmental factors:** time-of-day, weather (rain / snow / fog), geographic region.
- **Relevant sensor factors:** camera model (Samsung-A / Samsung-B / Sony-X), resolution, dynamic range.
- **Relevant pipeline factors:** upstream image-pipeline version, downstream tracker configuration (mod-103 chapter 05 interface).

## Metrics and evaluation

- **Primary metric:** mAP@0.5 on production_v3.1.0 test split.
- **Secondary metrics:** AP_50, AP_75, AP_s, recall@FPPI=0.1 (product operating point).
- **Statistical discipline:** bootstrap CI at 95%, N_boot = 1000, resampled per image.

### Aggregate

| Metric | Value | 95% CI | Δ vs v4.6 |
|---|---|---|---|
| mAP | 0.457 | [0.449, 0.464] | +0.012 |
| AP_50 | 0.721 | [0.712, 0.729] | +0.019 |
| recall @ FPPI=0.1 | 0.683 | [0.672, 0.694] | +0.015 |

### Per-slice (full table in appendix)

[see Per-slice Report in model-card appendix A]

### Robustness

- **Clean vs corrupted (ImageNet-C protocol applied to production_v3.1.0):** mCE = 1.07, relative mCE = 1.09. Full table in appendix B.
- **Natural shifts:** AP on different-sensor = 0.398 (Δ −0.059); on night = 0.287 (Δ −0.170). Full table in appendix B.
- **OOD-flag performance:** energy-score threshold at FPR=1% on ID; TPR 92% on fog-sev-5, 61% on different-sensor. Fallback action: conservative-detection recipe.
- **Adversarial:** AutoAttack at L∞=4/255 — robust AP = 0.172 (Δ −0.285). Threat model: NIST AI 100-2 §5 (evasion), motivated individual with API access only; physical-patch attack out of scope. Risk register [RR-2026-071]. Full table in appendix C.

### Fairness

- **Fairness criterion chosen:** equal opportunity (equal recall) across MST-10 bands. Rationale: safety-critical under-detection is the dominant failure cost.
- **Per-group recall (MST-10 bands):** 0.906 / 0.888 / 0.874 / 0.830 / 0.811 (MST 1-2 / 3-4 / 5-6 / 7-8 / 9-10). Max-min gap = 0.095.
- **Intersectional gap (child × MST 9-10):** 0.154 — the audit's critical finding.
- **Mitigation plan:** AL action [AL-2026-11] directs labelling budget toward under-covered groups; expected v4.8 to close gap.
- Full fairness audit in appendix D.

## Training data

- **Dataset:** production_v3.1.0; [datasheet](./datasheet_production_v3_1_0.md).
- **Augmentation:** augmentation policy v2.3 ([policy YAML](./aug_v2_3.yaml)).
- **Synthetic-data mix:** 15% SDXL-inpaint-v1.4 (long-tail only; see dataset card).
- **Split protocol:** image-level split by capture-session ID to avoid near-duplicate leakage; train / val / test = 70 / 15 / 15.

## Evaluation data

- **Test slice:** production_v3.1.0 `test.txt` (held out from active-learning loop).
- **Slice definitions version:** slices_v1.2.0 ([YAML](./slices_v1_2.yaml)).
- **Robustness suite version:** rb_v0.4 (ImageNet-C protocol on `test.txt`).
- **Adversarial suite version:** AutoAttack v0.1 at L∞ = {2/255, 4/255}.
- **Fairness audit set:** production_v3.1.0 `test.txt` filtered to demographic-labelled subset (N = 10 875).

## Ethical considerations

- Pedestrian detection failures can cause physical harm; this is a safety-critical application.
- The model is not fit for use outside the ODD; licence explicitly forbids.
- Under-detection bias on darker-skinned children of concern. Residual risk documented in [RR-2026-071]; mitigation in flight.
- Data collected under fleet-vehicle driver contract with face-blur pre-processing; no biometric use.

## Caveats and recommendations

- Downstream consumers should couple the model with the tracker configuration specified in [mod-103 chapter 05](../mod-103-detection-segmentation-tracking-production/05-multi-object-tracking-sort-family-and-end-to-end.md); detection-only AP ≠ tracked-detection AP.
- The OOD flag must be read by the downstream fallback policy; the model does not fail gracefully on its own.
- Re-evaluation triggered by: dataset version bump, recipe version bump, fairness-audit triennial, risk-register quarterly review.
- **Known gaps:** no adversarial-patch testing; no adversarial training applied (compute-cost / clean-accuracy trade-off accepted per RR-2026-071).

## Appendices

- Appendix A — Per-slice report (full table, bootstrap CIs, p-values).
- Appendix B — Robustness report (ImageNet-C full table, natural-shift full table, OOD-flag ROC).
- Appendix C — Adversarial-robustness report (full attack table, threat-model doc).
- Appendix D — Fairness-audit report (per-group tables, intersectional tables, failure gallery).
- Appendix E — Failure-mode gallery (top 20 worst failures by class × slice).
- Appendix F — Model-card changelog.
```

Twelve sections. The first three establish the model and the use. The next two give the numbers, pre- and post-slicing. Robustness and fairness are their own sub-sections; they cite risk-register entries. The last two sections are the ethical / limitations layer — the honest statement of what the model can and cannot do.

## The failure-mode gallery

A CV model card without a failure-mode gallery is incomplete. The gallery is 10-50 example images showing:

- **The worst false-positives** (model said "yes" where the ground truth was "no", high confidence).
- **The worst false-negatives** (model said "no" where the ground truth was "yes", high ground-truth salience).
- **The highest-loss slice examples** — one per named slice.
- **The highest-loss demographic-group examples** — honest view of where the fairness gap is.
- **One or two "hallucination" examples** for generative / VLM models — the output where the model confabulated.

The gallery is the thing the next engineer looks at before using the model. It is the qualitative companion to the quantitative tables and the most-read section of the model card.

Automate its generation. [FiftyOne](https://docs.voxel51.com/) (chapter 06 of [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)) makes failure-gallery export a one-liner:

```python
import fiftyone as fo
from fiftyone import ViewField as F

worst_fp_view = (
    dataset
    .filter_labels("predictions_v4_7", F("eval_v4_7") == "fp")
    .sort_by("predictions_v4_7.detections.confidence", reverse=True)
    .limit(20)
)
worst_fp_view.export(
    export_dir="model_card/appendix_e_failure_gallery/worst_fp/",
    dataset_type=fo.types.ImageDirectory,
)
```

Attach the gallery folder alongside the model-card markdown.

## Dataset cards — the CV-specific template

The dataset card is covered in depth in [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md); this chapter adds the CV-specific sections an evaluation-focused reviewer needs.

### The reference

[Gebru, Morgenstern, Vecchione, Vaughan, Wallach, Daumé III, Crawford, "Datasheets for Datasets" (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010). Seven sections: motivation, composition, collection process, preprocessing / labelling, uses, distribution, maintenance. See also [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) for the practical template.

### CV-specific sections to add

A CV dataset card, in addition to the Gebru et al. schema, needs:

- **Slice-definitions version** — the `slice_definitions.yaml` file version and its contents summary. See [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).
- **Per-slice sample counts** — class-level counts, condition-level counts, demographic-level counts. Tells a reviewer which slices have statistical power and which do not.
- **Per-demographic coverage table** — MST × age × sex counts; per-geography counts; per-condition counts.
- **Synthetic / real / augmented mix** — explicit, per-split. "Where did the images come from?"
- **Label-noise estimate** — per class, if available, from `cleanlab`-style analysis or manual spot-check.
- **Annotation IAA** — inter-rater agreement (Cohen's κ, Krippendorff's α, boundary-IoU) per class.
- **Known biases / gaps** — honest list. Every CV dataset has some.

### CV-specific out-of-scope flagging

The dataset card is where you document what the dataset **cannot** be used to train / evaluate. Strict:

- **Not for biometric / face-identification use** — common for driving / surveillance / retail datasets.
- **Not for cross-sensor generalisation** — if all data is one camera model.
- **Not for night / rain / snow** — if coverage is below a documented threshold.
- **Not for export outside the enterprise** — licence restriction.

The **model card inherits the dataset card's out-of-scope flags**. A model trained on a "not for face-identification use" dataset cannot be shipped as a face-identification model, even if someone claims it works.

## The risk-register handoff

### What a risk register is

A risk register is the enterprise-governance artefact: a list of identified risks, each with:

- **Risk ID** — `RR-2026-071`.
- **Risk description** — one paragraph.
- **Likelihood** — a scored 1-5 or qualitative.
- **Impact** — a scored 1-5 or qualitative.
- **Residual risk** — likelihood × impact, after mitigations.
- **Mitigation plan** — in flight, planned, or none.
- **Risk acceptance / escalation path** — who signed off.
- **Review cadence** — when is the next review.
- **Evidence** — pointers to the model card, audit reports, red-team findings.

Owned by `ai-risk-engineer` (peer, level 25). CV engineering supplies the evidence; `ai-risk-engineer` owns the scoring, the acceptance conversations, and the enterprise-wide roll-up.

### The CV engineer's packet to the risk-engineering peer

For every model that goes through the risk-register process, CV engineering hands over:

1. **The model card** — the full document above.
2. **The datasheet** — the full document from [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).
3. **The adversarial-robustness report** — chapter 06's template.
4. **The fairness audit** — chapter 07's template.
5. **The failure-mode gallery**.
6. **A one-page risk-register packet** — the condensed summary that goes into the register entry.

### The one-page risk-register packet template

```markdown
# Risk Register Packet — pedestrian-detector-v4.7

## Scope
[one paragraph — what the model is, what the context is, where it is deployed]

## Known residual risks

### 1. Under-detection bias on darker-skinned children
- **Evidence:** fairness audit, MST 9-10 × child intersectional gap 15.4 pp vs MST 1-2 reference.
- **Likelihood:** likely (high-exposure product).
- **Impact:** severe (safety-critical misdetection).
- **Mitigation:** active-learning action AL-2026-11 (labelling budget directed at under-covered groups); expected v4.8.
- **Acceptance:** interim-acceptance pending v4.8; signed by [product director], [safety lead], [CV lead].

### 2. Adversarial robustness gap at L∞ = 4/255
- **Evidence:** adversarial-robustness report, AutoAttack robust AP −28.5 pp.
- **Likelihood:** low (requires API access; input-rate-limited; adversary must know model).
- **Impact:** moderate (per-frame failure; tracker + sensor fusion recover).
- **Mitigation:** input rate limiting; model not adversarially trained (compute-cost acceptance).
- **Acceptance:** accepted; signed by [safety lead], [CV lead].

### 3. OOD gap on different-sensor slice
- **Evidence:** robustness report, −5.9 pp AP vs training sensor.
- **Likelihood:** likely (new sensor rollout planned 2027-Q2).
- **Impact:** moderate (slice-level regression).
- **Mitigation:** sensor-specific fine-tuning recipe in-flight ([dir-2026-104]).
- **Acceptance:** interim, pending sensor rollout.

[... remaining risks ...]

## Red-team summary
[reference to quarterly red-team report]

## Monitoring plan
- Serving-time slice-accuracy proxies monitored on `cv-perception-oncall`.
- Monthly sampled-human-review on 100 inputs per slice for the four highest-risk slices.
- Quarterly re-run of the full eval suite against the current production dataset version.

## Next review
Quarterly; next on 2027-02-15. Risk owners: [names].
```

This is the artefact `ai-risk-engineer` reads and copies into the enterprise risk register. Three pages at most. The engineer's job is to produce the evidence tersely; the peer's job is to score it.

## Boundary to `ai-eval-engineer`

**Model-level** evaluation (what chapters 02-07 covered): CV engineering's territory. Benchmarks (COCO, LVIS, MMMU, POPE), robustness suites, adversarial suites, fairness audits. The model card captures it.

**App-level** evaluation: `ai-eval-engineer` (peer, level 30)'s territory. For a VLM-powered app, examples:

- **Does the VLM's response to "describe this chart" meet the product's specific tone / format / safety rubric?** App-level.
- **Does the end-to-end agentic flow (retrieve image → call VLM → format response → act) have a regression on the frozen golden set?** App-level.
- **When the app is wrapped in a RAG harness, does the retrieval quality × VLM quality interact?** App-level.
- **Does LLM-as-judge rubric X correlate with human preference on the app's golden set?** App-level.

The app-level harness lives in tools like [DeepEval](https://github.com/confident-ai/deepeval), [Promptfoo](https://www.promptfoo.dev/), [ragas](https://github.com/explodinggradients/ragas), [LangSmith](https://docs.smith.langchain.com/), [TruLens](https://www.trulens.org/), and the [`lm-eval-harness` family](https://github.com/EleutherAI/lm-evaluation-harness). It is **not** the CV engineer's job to build or operate.

### The handoff interface

- **CV engineering delivers:** the model-level benchmark numbers (MMMU / MMBench / POPE from chapter 03), the model card, the robustness and fairness audits.
- **`ai-eval-engineer` delivers back:** the app-level pass/fail on the frozen golden set, with per-prompt breakdowns if relevant.
- **Both pass to `ai-risk-engineer`:** the risk-register packet.

The handoff is a one-page protocol:

1. CV engineering runs model-level evaluation on the model SHA to ship.
2. CV engineering writes the model card and ships it to `ai-eval-engineer` + `ai-risk-engineer`.
3. `ai-eval-engineer` runs the app-level harness on the model SHA.
4. `ai-eval-engineer` writes the app-level gate result and ships it to the deployment pipeline + `ai-risk-engineer`.
5. `ai-risk-engineer` composes the risk-register entry from both.
6. The deployment pipeline (chapter 05 of [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)'s handoff contract 5) consumes the gate decision.

## The model-card lifecycle

- **At v1.0 (launch)**: full model card published. Peer-reviewed by CV lead + safety lead + risk-engineering peer.
- **At minor version bump (recipe update, dataset refresh)**: diff the model card. Update the metrics, the per-slice tables, the risk-register references. Re-review.
- **At major version bump (architecture change, ODD change)**: full re-authoring of the model card. Re-run all audits.
- **At incident (slice regression caught in production, fairness incident, security incident)**: model-card amendment with incident reference. The risk register adds the new residual risk.
- **At deprecation**: model card updated with deprecation notice, supersession reference, and sunset date.

The model card is a **living document**. The git log of the model card IS the model's history.

## Anti-patterns to catch in review

- **Model card without a failure-mode gallery.** Automatic re-work.
- **Model card without per-slice metrics.** Automatic re-work.
- **"No known biases" in the ethical-considerations section.** Automatic re-work; every CV dataset has some.
- **Model card with no risk-register references.** Means CV engineering did not loop in `ai-risk-engineer`.
- **Model card with aggregate robustness number only** (e.g., "mAP on ImageNet-C: 0.325") — no per-corruption, no per-severity breakdown.
- **Model card that re-states the dataset card.** Reference the datasheet; do not duplicate.
- **Model card without a changelog.** Model-card changes are themselves the audit trail.
- **"Intended use" section that does not include an "out-of-scope use" list.** Without the out-of-scope list, product misuse is implicitly authorised.
- **CV engineering writing the risk-register entry without the risk-engineering peer.** The format is enterprise-specific; CV engineering supplies evidence, the peer scores.
- **App-level eval built by CV engineering.** Boundary violation; use the `ai-eval-engineer` harness.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Mitchell et al. — [Model Cards (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) | The canonical model-card schema | 60 min |
| Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) | The canonical dataset-card schema | 60 min |
| [Hugging Face Model Cards guide](https://huggingface.co/docs/hub/model-cards) | The practical rendering | 30 min |
| [Hugging Face Dataset Cards guide](https://huggingface.co/docs/hub/datasets-cards) | The practical rendering | 30 min |
| Bender, Friedman — [Data Statements for NLP (TACL 2018)](https://aclanthology.org/Q18-1041/) | Related framework | 30 min |
| Mitchell, Luccioni, Lambert, Gerchick, McMillan-Major, Ozoani, Rajani, Thrush, Jernite, Kiela — [Measuring Data (arXiv:2212.05129)](https://arxiv.org/abs/2212.05129) | Dataset-measurement companion | 60 min |
| McMillan-Major, Osei, Rodriguez, Ammanamanchi, Gehrmann, Jernite — [Reusable Templates and Guides for Documenting Datasets and Models (ACL 2021 WS, arXiv:2108.07374)](https://arxiv.org/abs/2108.07374) | Template-authoring methodology | 45 min |
| [NIST AI Risk Management Framework 1.0 (2023)](https://www.nist.gov/itl/ai-risk-management-framework) | The GOVERN / MAP / MEASURE / MANAGE loop | 90 min |
| [NIST AI RMF Playbook](https://airc.nist.gov/AI_RMF_Knowledge_Base/Playbook) | The risk-management operational detail | 2 h |
| [ISO/IEC 42001 — AI Management Systems (2023)](https://www.iso.org/standard/81230.html) | The ISO-track AI-governance standard | 2 h |
| [EU AI Act, 2024](https://artificialintelligenceact.eu/) | The EU regulatory framework | 3-4 h |
| [Model Card Toolkit (Google / TensorFlow)](https://github.com/tensorflow/model-card-toolkit) | Tooling for authoring | 2 h hands-on |
| [HELM Model Cards](https://crfm.stanford.edu/helm/latest/) | Example model-card ecosystem at scale | 60 min |
| [`ai-eval-engineer` tooling](https://github.com/confident-ai/deepeval) + [promptfoo](https://www.promptfoo.dev/) + [ragas](https://github.com/explodinggradients/ragas) | The app-layer harness boundary | 2 h hands-on |

## Summary

- The model card is the shipping document: 12 sections, every subsection tied to the audit evidence from chapters 02-07, with a failure-mode gallery, per-slice tables, robustness tables, fairness tables, and risk-register references.
- The dataset card (from [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md)) grounds the model card; CV-specific extensions are slice counts, demographic coverage, synthetic mix, label-noise, IAA.
- Every model gets a failure-mode gallery; automate the generation with FiftyOne or equivalent.
- The risk-register packet is the one-page summary CV engineering hands to `ai-risk-engineer`; three pages at most, scored by the peer not by CV.
- The handoff to `ai-eval-engineer` separates model-level eval (CV-owned, chapters 02-07) from app-level eval (peer-owned, DeepEval / Promptfoo / ragas / LangSmith / TruLens).
- The model card is a living document; versioned per model, diffed on bumps, amended on incidents, archived on deprecation. The git log of model cards is the model portfolio's audit trail.
- Module close: with a shipping evaluation plan, a robustness suite, an adversarial suite, a fairness audit, model + dataset cards, and the risk-register handoff, the CV portfolio has a launch-safety operating system. The next module ([mod-109](../mod-109-cv-model-compression-and-edge-deployment/)) takes a launch-safe model and compresses it for edge; it re-runs this entire evaluation stack at compressed-model fidelity.
