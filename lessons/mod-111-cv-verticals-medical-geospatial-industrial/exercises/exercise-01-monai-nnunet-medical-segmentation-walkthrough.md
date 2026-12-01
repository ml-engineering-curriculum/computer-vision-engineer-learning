# exercise-01: MONAI + nnU-Net Medical Segmentation Walkthrough

**Estimated effort:** 4 hours.

## Objective

Stand up a **working 3D medical-image segmentation pipeline** using [MONAI](https://monai.io/) for the data + inference layer and [nnU-Net v2](https://github.com/MIC-DKFZ/nnUNet) for the training baseline, on one of the open medical-imaging benchmarks ([BraTS 2024](https://www.synapse.org/Synapse:syn51156910), [KiTS23](https://kits-challenge.org/kits23/), [BTCV](https://www.synapse.org/#!Synapse:syn3193805/wiki/217789), one task from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/), or [AMOS22](https://amos22.grand-challenge.org/)). The deliverable is not a leaderboard submission — it is the DICOM / NIfTI I/O layer, the reproducible training recipe, an eval report with per-subgroup slicing + reader-adjudication context, and a short written defence of the one chapter-02 design choice you felt most pressure on. This exercise sets up exercise-02 (the FDA SaMD evidence slice composed on top).

## Prerequisites

- Chapter 02 of this module.
- [MONAI](https://monai.io/) installed (`pip install "monai[all]"`) and [nnUNetv2](https://github.com/MIC-DKFZ/nnUNet) installed.
- A GPU with ≥16 GB VRAM for the 3D training; CPU-only is impractical for a 3D UNet.
- Chapter 04 of [mod-108](../../mod-108-cv-evaluation-robustness-and-safety/) — the uncertainty + slicing discipline the final report sits inside.
- Chapter 06 of [mod-107](../../mod-107-cv-data-engineering-and-synthetic-data/) — the Datasheet-for-Datasets format.
- Optional (for the DICOM-specific part): [`pydicom`](https://pydicom.github.io/), [`SimpleITK`](https://simpleitk.readthedocs.io/), [`dcm2niix`](https://github.com/rordenlab/dcm2niix).

No clinical / IRB engagement is required; the exercise lives inside an open benchmark.

## Problem statement

### Part 1 — the data layer

Pick a dataset. The recommendation for a first run is **one task from the [Medical Segmentation Decathlon](http://medicaldecathlon.com/)** (Task01_BrainTumour, Task02_Heart, Task03_Liver, Task09_Spleen are good starting points — smallest is Spleen with 41 training cases) because the dataset is small, well-documented, and specifically designed for nnU-Net validation. Alternatives: BTCV (30 abdominal CT cases) or BraTS 2024 (if you have the storage).

Produce `data_layer.md` with:

1. **DICOM → NIfTI conversion audit**. Even if your chosen dataset ships as NIfTI (most do), include a one-shot demonstration of DICOM → NIfTI conversion on **at least one case** (using any public DICOM sample — the [`pydicom` sample data](https://pydicom.github.io/pydicom/stable/old/sample_images.html), the [TCIA public datasets](https://www.cancerimagingarchive.net/collections/), or similar). Verify:
   - The affine transform is preserved (orientation + spacing + origin).
   - Hounsfield rescale is applied (for CT).
   - PHI tags are not carried into the NIfTI output.
2. **Dataset tour**. For the chosen task, report:
   - Number of cases + train / val / test partition.
   - Voxel-spacing distribution (per-case; min, max, median).
   - Intensity distribution (per-modality; histogram; CT HU range if applicable).
   - Class distribution (per-class voxel count across the training set).
   - Any known provenance / labelling notes from the dataset's publication.
3. **Leakage audit**. Confirm split-by-patient (not slice, not series). Document how you verified.

### Part 2 — the MONAI training recipe

Author a reproducible MONAI script that:

1. **Loads** the chosen task with `LoadImaged`, `EnsureChannelFirstd`, `Orientationd(axcodes="RAS")`, `Spacingd(pixdim=<choice>)`, `ScaleIntensityRanged(<your parameters>)` or `NormalizeIntensityd` for MR.
2. **Trains** a 3D model — either `DynUNet` with the nnU-Net-style configuration or `SwinUNETR` — with `DiceCELoss`, AdamW, cosine schedule.
3. **Validates** with `sliding_window_inference` on **whole volumes**, using `DiceMetric` with `include_background=False`.
4. **Saves** a MONAI Bundle-shaped output directory with the model + config.

For the Spleen task, 50–100 epochs is enough; for BraTS / BTCV, budget 2–4 hours of training. Do not try to hit SOTA; aim for "plausibly working" numbers.

### Part 3 — the nnU-Net baseline

In parallel (or serial), run `nnUNetv2` on the **same task**:

1. Convert the data to the nnU-Net format (`imagesTr/`, `labelsTr/`, `dataset.json`).
2. Run `nnUNetv2_plan_and_preprocess -d <id> --verify_dataset_integrity` and save the generated **plans JSON**.
3. Train at least one fold (`nnUNetv2_train <id> 3d_fullres 0` for the Spleen task; this is ~2–4 hours on an A10G). If compute allows, train all 5 folds.
4. Run `nnUNetv2_find_best_configuration <id> -c 3d_fullres`.

Produce `nnunet_run.md` describing:

- Which configuration nnU-Net's fingerprinting selected (2D / 3D_fullres / 3D_lowres_cascade) + why.
- The chosen patch size, batch size, pooling kernel sequence.
- The epoch count + the final per-fold Dice.
- The plans JSON attached or quoted.

### Part 4 — the eval report

Produce `eval_report.md` with:

- **Primary metric table**: overall mean Dice + bootstrap 95% CIs ([mod-108 chapter 04](../../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md)) per class, for MONAI model and nnU-Net.
- **Hausdorff distance** (`HausdorffDistanceMetric` with 95th-percentile reduction) per class.
- **Per-slice decomposition**: as much as the dataset metadata supports — per-site if the dataset has multiple sites (BTCV has this; MSD-Spleen does not), per scanner-vendor (BraTS has this as "institution" effectively), per-sex / per-age-band if available.
- **Per-volume distribution plot or table**: distribution of per-case Dice — are there failure cases where Dice < 0.3? Investigate.
- **Confidence interval honesty**: with 41 training cases and ~10 validation cases, CIs are wide. Report them wide.

### Part 5 — the reader-adjudication note

In most open benchmarks the ground truth is **already adjudicated** by the benchmark organisers and your own re-adjudication is not required. Instead:

1. Find and cite the dataset's labelling protocol (BraTS publishes one; MSD publishes per-task; KiTS has a detailed annotator-training protocol). Summarise the adjudication rule + reader counts in one paragraph.
2. If an inter-rater agreement number is published for the dataset, cite it; if not, flag it as a gap.
3. Note the implication for your Model Card: "our Dice of X should be read against the published inter-rater Dice of Y" — if both are available.

### Part 6 — the Model Card and the one-decision defence

Produce:

- A **Model Card** per [mod-108 chapter 08](../../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) covering intended-use (the open benchmark, not a clinical deployment), per-class performance with CIs, Hausdorff, known failure modes (from Part 4's per-case investigation), training-run SHAs.
- A **one-page defence** of the single design choice you felt most pressure on — e.g., "I chose axial-coded RAS orientation vs LPS; here's why"; "I chose this HU window; here's why on this task"; "I chose SwinUNETR over DynUNet because X"; "I chose to disable deep supervision because Y." One defended choice; one alternative; one measured number per side.

## Requirements

1. **Data layer document** (`data_layer.md`) with DICOM → NIfTI audit + dataset tour + leakage audit.
2. **Reproducible MONAI training script** that runs end-to-end with a documented `README.md`.
3. **nnU-Net run artefacts** including plans JSON + at least one-fold Dice + `nnunet_run.md`.
4. **Eval report** (`eval_report.md`) with bootstrap CIs on top-line numbers and per-slice tables where the data supports it.
5. **Reader-adjudication note** citing the dataset's own labelling protocol.
6. **Model Card** per the mod-108 template.
7. **One-decision defence** page.
8. **Reproducibility**: configs committed, dependency pins committed, commit SHA documented, GPU + driver versions recorded.

## Starter guidance

- **Spleen first.** If this is your first MONAI / nnU-Net exercise, Task09_Spleen is specifically designed to be the smallest-friction entry point. Expand to BraTS or BTCV only after Spleen works end-to-end.
- **Trust nnU-Net.** The point of running nnU-Net alongside is **not** to beat it; it is to produce the stronger baseline. If your MONAI model is > 5 Dice points worse than nnU-Net, that is normal — nnU-Net is tuned for this.
- **Whole-volume validation.** The single biggest reason a reported Dice is inflated is validation on patches instead of whole volumes. Use `sliding_window_inference` and validate on full NIfTI volumes, always.
- **MONAI's `MetaTensor`** is new in MONAI 1.x and is the modern way the affine flows through the pipeline. Prefer it over passing meta dicts manually.
- **nnU-Net training is slow.** Even one fold of 3d_fullres is hours on a single GPU. Budget this; don't plan to run it twice.
- **PHI in open datasets.** Even open benchmarks occasionally ship with residual PHI in a header tag. A one-liner scan (`pydicom` + grep for `(0010,`) is cheap insurance.
- **For BraTS specifically**: the task is multi-sequence MR; the input tensor is 4-channel (T1 / T1c / T2 / FLAIR); the output is multi-class.
- **For KiTS**: the task is 2-class (kidney + tumour); z-score per-case normalisation works well; the tumour class is small and rare.

## Acceptance criteria

A reviewer can:

1. Clone the repo, follow `README.md`, and reproduce the DICOM → NIfTI audit + the `nnUNetv2_plan_and_preprocess` step in <15 minutes.
2. Read `data_layer.md` and confirm the data tour + leakage audit are complete.
3. Read `eval_report.md` and recover the top-line Dice + CIs by running the eval script.
4. Open the Model Card and understand the task's intended-use boundaries + known failure modes.
5. Read the one-decision defence and understand what was weighed + why.

Self-check: hand the Model Card to a colleague who has never seen MSD / BraTS / BTCV and ask them, "what does this model do, how well, and where would it fail". If they can't answer from the card in 60 seconds, revise.

## Stretch goals

- **External-site validation** — if your dataset has multiple institutions (BraTS does), train on a subset and evaluate on a held-out institution. Report the per-institution Dice drop.
- **Compressed-model delta** — apply [mod-109 chapter 02](../../mod-109-cv-model-compression-and-edge-deployment/02-quantization-fp16-int8-int4.md)'s INT8 PTQ to the MONAI model + report the Dice delta. This directly feeds exercise-02.
- **Replace the MONAI model with a MedSAM fine-tune** — compare against the nnU-Net baseline on your task.
- **Add a per-voxel uncertainty map** — Monte-Carlo dropout or deep-ensembles; verify the uncertainty correlates with error on a held-out set.
- **MONAI Bundle** — export your trained model as a MONAI Bundle with metadata + inference config + deploy app spec, and verify it loads in MONAI Deploy.
- **TotalSegmentator comparison** — if your task overlaps with one of TotalSegmentator's 104 structures, run TotalSegmentator on your test set and compare.
- **Adversarial peer read** — hand the eval report to a colleague and ask: "what claim in this report could be wrong?" Record what they find; tighten.
