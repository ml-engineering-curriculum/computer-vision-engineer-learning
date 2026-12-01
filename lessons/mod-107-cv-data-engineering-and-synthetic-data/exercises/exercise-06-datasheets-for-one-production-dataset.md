# exercise-06: Datasheet for One Production Dataset

**Estimated effort:** 1 hour.

## Objective

Author a **complete Datasheet for Datasets** ([Gebru et al., CACM 2021, arXiv:1803.09010](https://arxiv.org/abs/1803.09010)) for one specific CV dataset. The datasheet is the governance artefact chapter 06 defines; without it a dataset has no provenance, no documented bias profile, no maintenance contract, and no legal hygiene. Every production CV dataset you own as a staff engineer ships with one of these — it is the single-document counterpart to the dataset binary.

The deliverable is a single markdown file (`datasheet.md`) and a short companion `model_card.md` for the model you'd train on the dataset. A reviewer should read both and feel that the dataset-and-model pair has clear provenance, documented limitations, and a clear maintenance plan.

## Prerequisites

- Chapter 06 of this module (dataset versioning, analysis, and governance).
- The Gebru et al. paper and the [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) template.
- The companion [Model Cards (Mitchell et al., FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) paper is worth skimming.
- A dataset to describe. **Strong preference**: the dataset you built in exercise-05. **Acceptable alternatives**: a well-known public dataset (COCO / BDD100K / nuScenes / Open Images) treated as if you were publishing its datasheet retroactively, or a dataset from your own work.

## Problem statement

Produce two documents.

### Part 1 — `datasheet.md`

Follow the Gebru et al. structure. Every section must be present even if some answers are "n/a" — the structure itself is the artefact, and "n/a" with a reason is more useful than a missing section. Each answer should be a sentence or short paragraph; the goal is *completeness*, not verbosity.

#### Motivation

- For what purpose was the dataset created? (What is the specific gap / task?)
- Who created the dataset and on behalf of what entity?
- Who funded the creation of the dataset?

#### Composition

- What do the instances represent? (images / videos / point clouds / mixed?)
- How many instances are there in total?
- Is the dataset a sample from a larger set? If yes, what was the sampling strategy, and is it representative of the full population?
- What data does each instance consist of? (image pixels, annotations, EXIF metadata, sensor-fusion channels)
- Is there a label or target associated with each instance?
- Is any information missing from individual instances?
- Are relationships between instances made explicit? (image sequences, tracked IDs, related scenes)
- Are there recommended data splits? (train / val / test / calibration)
- Are there any errors, sources of noise, or redundancies in the dataset?
- Is the dataset self-contained, or does it rely on external resources?
- Does the dataset contain data that might be confidential?
- Does the dataset contain data that could be considered offensive / insulting / threatening? (Be honest — it probably does if it contains in-the-wild images.)
- Does the dataset identify any subpopulations? If so, how, and what is their distribution?
- Is it possible to identify individuals (either directly or indirectly) from the dataset?
- Does the dataset contain data that might be considered sensitive in any way? (health, financial, religious, political, biometric)

#### Collection Process

- How was the data associated with each instance acquired?
- What mechanisms or procedures were used to collect the data? (hardware specs, sensor configurations, protocol)
- If the dataset is a sample from a larger set, what was the sampling strategy?
- Who was involved in the data collection process and how were they compensated?
- Over what timeframe was the data collected?
- Were any ethical review processes conducted? (IRB, legal review, privacy impact assessment)
- Did you collect the data from individuals directly, or obtain it via third parties?
- Were the individuals notified about the data collection?
- Did the individuals consent to the collection and use of their data?
- If consent was obtained, were consenting individuals provided with a mechanism to revoke consent?

#### Preprocessing / Cleaning / Labelling

- Was any preprocessing / cleaning / labelling of the data done?
- Was the "raw" data saved in addition to the preprocessed data?
- Is the software used to preprocess / clean / label the data available?
- Who labelled the data? (in-house, vendor, which vendor, how trained, how compensated)
- What is the labelling ontology? Reference the `ontology.yaml` / `ontology.md` by version.
- What is the inter-rater agreement? Reference the IAA report by date.

#### Uses

- Has the dataset been used for any tasks already? (list)
- Is there a repository that links to all published papers / systems that use this dataset?
- What other tasks could the dataset be used for?
- Is there anything about the composition of the dataset or the way it was collected / preprocessed / cleaned / labelled that might impact future uses?
- Are there tasks for which the dataset should **not** be used?

#### Distribution

- Will the dataset be distributed to third parties outside of the entity on whose behalf the dataset was created?
- How will the dataset be distributed? (internal only, public URL, API, physical media)
- When will the dataset be distributed?
- Will the dataset be distributed under a copyright or other IP licence, and / or under applicable terms of use? If so, name the licence.
- Have any third parties imposed IP-based or other restrictions on the data associated with the instances?
- Do any export controls or other regulatory restrictions apply?

#### Maintenance

- Who will be supporting / hosting / maintaining the dataset?
- How can the owner / curator of the dataset be contacted?
- Is there an erratum?
- Will the dataset be updated? On what cadence?
- If the dataset relates to people, are there applicable limits on the retention of the data?
- Will older versions of the dataset continue to be supported?
- If others want to extend / augment / build on / contribute to the dataset, is there a mechanism?

### Part 2 — `model_card.md` (companion, ≤ 1 page)

For the model you would train on this dataset, author a [Model Card (Mitchell et al. 2019)](https://arxiv.org/abs/1810.03993) covering:

- **Model details**: architecture, training recipe, dataset versions used, training compute, authors / owner, licence.
- **Intended use**: primary use case, primary users, out-of-scope use cases.
- **Factors**: relevant demographic / geographic / environmental factors. Reference the slice definitions from exercise-05.
- **Metrics**: which metric at which slice.
- **Evaluation data**: test slice specifications and dataset version.
- **Training data**: a reference back to the Datasheet.
- **Quantitative analyses**: per-slice performance table (at least a stub; link to the eval report from exercise-05).
- **Ethical considerations**: who could be harmed by this model's failures, how, and what mitigations exist.
- **Caveats and recommendations**: any known weaknesses the user should know.

## Requirements

1. **`datasheet.md`** with every Gebru et al. section present. "n/a (reason)" is acceptable for inapplicable questions.
2. **`model_card.md`** with every Mitchell et al. section present.
3. **Explicit version pins**: the datasheet references a specific `dataset_version` (e.g., `v0.2.0` from exercise-05) and the model card references a specific model-training recipe version.
4. **No fabricated numbers**. If you don't have a measured IAA / FID / mAP, write "to be measured; blocker for v1.0" rather than inventing a plausible-looking number.
5. **An honest limitations section** in both documents. If you catch yourself writing "no known biases", you have not looked hard enough. Every in-the-wild CV dataset has demographic / geographic / weather coverage gaps.

## Starter guidance

- Start from the [Hugging Face Dataset Card template](https://github.com/huggingface/datasets/blob/main/templates/README_guide.md) — it's close enough to the Gebru schema and renders cleanly on the HF Hub if you ever publish.
- For the licensing question, if you don't know, read the licence of the underlying data sources. COCO is CC-BY-4.0. ImageNet is custom (non-commercial for most of it). KITTI is non-commercial. BDD100K is BSD-3-Clause. nuScenes is CC-BY-NC-SA-4.0. If any of these are in your mix, you are bound by the most restrictive one in the chain.
- For the maintenance section, name a human (or a role, "CV Perception Lead"), a contact mechanism, and a cadence. Vague "we'll maintain it" fails this section.
- For Model Card `factors`, cross-reference your `slice_definitions.yaml` from exercise-05. Each slice should correspond to at least one documented factor.
- Write the datasheet with a reader in mind: a reviewer two years from now, trying to figure out whether this dataset can be reused for a new task. Would they have enough to decide? If not, add.
- Honest-limitations prompt: for the dataset you chose, what classes / slices / demographics / conditions are under-represented? At least three concrete examples. If you really believe nothing is under-represented, your dataset is small enough that *everything* is.

## Acceptance criteria

A reviewer can:

1. Open `datasheet.md` and jump to any Gebru section by heading, find a concrete answer.
2. Open `model_card.md` and see a one-page summary that is self-consistent with the datasheet.
3. Find the explicit version pin in both documents.
4. Read the limitations sections and come away with at least three concrete, non-generic limitations.
5. Identify the maintainer / contact point in one line.

Self-check: in two sentences, explain *why* a datasheet without a maintenance cadence is strictly worse than no datasheet at all. If you cannot, re-read chapter 06's Datasheet section.

## Stretch goals

- **Publish to Hugging Face Hub** (if the dataset is shareable — permissions and licences allow). The HF dataset-card renderer will show you where your datasheet is weak.
- **A Croissant JSON-LD export** of the datasheet metadata. [`mlcommons/croissant` reference](https://github.com/mlcommons/croissant) has schema + examples.
- **Nutrition-label companion.** Write a [Dataset Nutrition Label](https://datanutrition.org/) summary — the quick-read version of the datasheet.
- **Bias / fairness audit stub.** Add an appendix to the datasheet: per-demographic / per-geography counts, where estimable. Even a one-table partial audit is better than silence.
- **Legal review pass.** Walk the datasheet through the licence section with a colleague acting as reviewer. Were any third-party IP considerations missed? Trademark issues? Right-of-publicity for identifiable people?
- **Deprecation timeline.** For the current dataset version, write the explicit deprecation plan — when does this version retire, what supersedes it, how long are old models trained on it supported, when are the blobs purged.
- **Round-trip with the Datasheets-for-ML-Teams ([Martin & Waldman, 2023, arXiv:2303.17128](https://arxiv.org/abs/2303.17128)) template.** Compare what each framework asks about that the other does not. Pick the one that fits your team better.
