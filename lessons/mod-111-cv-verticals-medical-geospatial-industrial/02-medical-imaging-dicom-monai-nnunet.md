# Medical Imaging — DICOM, 3D Volumes, MONAI, nnU-Net, Radiologist Adjudication

## Why this matters

Medical-imaging CV is an unusual deployment surface. Unlike general CV — where the input is a photograph with pixel values on `[0, 255]`, the ground truth is crowd-labelled, and the model ships into a demo app — a clinical imaging product consumes **scanner-native volumetric data** whose geometry is physical, carries patient metadata that is protected by law, is interpreted by a radiologist whose attention budget is minutes per case, and is graded against adjudicated multi-reader ground truth. Mis-using the data layer at any one of those points is enough to disqualify the device.

A production medical-imaging ML slice at staff altitude is therefore a stack with real primitives at every layer:

1. **I/O and canonicalisation** — [DICOM](https://www.dicomstandard.org/) → working tensor in a known coordinate frame, Hounsfield / intensity normalisation, consistent voxel spacing, preserved patient / study / series metadata; [NIfTI](https://nifti.nimh.nih.gov/) as the research exchange format.
2. **A reproducible training stack** — [MONAI](https://monai.io/) for the PyTorch-native medical primitives (3D transforms, patch-based samplers, sliding-window inference, Dice / Hausdorff losses, deterministic validation); [nnU-Net](https://github.com/MIC-DKFZ/nnUNet) as the self-configuring baseline that in most tasks is the best starting point before any architecture research.
3. **Reader-adjudicated labelling and inter-rater agreement** — multi-reader labelling, adjudication of disagreements, inter-rater reliability computed and reported.
4. **Validation on held-out sites / scanner-vendors / cohorts** — not just held-out patients; the generalisation failure mode in medical imaging is distribution shift across scanner vendors, sites, and protocols, not sampling noise.

This chapter walks each layer at working depth and prepares the FDA SaMD + GMLP + PCCP evidence slice in chapter 03.

## The DICOM data layer

[DICOM](https://www.dicomstandard.org/) (Digital Imaging and Communications in Medicine) is the hospital-standard image + metadata format and the network protocol for communication between imaging devices and PACS (Picture Archiving and Communication Systems). Every production device must be **DICOM-conformant**; a DICOM Conformance Statement is part of the device dossier.

DICOM organises imaging data as:

- **Patient** (one person).
- **Study** (one imaging encounter — e.g., "head CT 2024-04-12").
- **Series** (one acquisition — e.g., the axial images of the non-contrast phase).
- **Instance** (one image / slice / frame).

A single CT exam is often one study × many series × hundreds-to-thousands of instances; a single MR exam the same; a single mammography study a few series of a few instances each; a single pathology whole-slide-image (WSI) via [DICOM WSI](https://dicom.nema.org/medical/dicom/current/output/pdf/part03.pdf) a huge multi-resolution pyramid.

### The metadata is load-bearing

Every DICOM instance has hundreds of header tags; the ones the ML engineer must internalise:

| Tag | Name | Why it matters |
|---|---|---|
| `(0020,000D)` | `StudyInstanceUID` | Patient-visit key. Join across series. |
| `(0020,000E)` | `SeriesInstanceUID` | Acquisition key. Group slices into volumes. |
| `(0020,0032)` | `ImagePositionPatient` | World-frame origin of the slice (mm). |
| `(0020,0037)` | `ImageOrientationPatient` | Row + column direction cosines (unitless). |
| `(0028,0030)` | `PixelSpacing` | In-plane voxel size (mm). |
| `(0018,0050)` | `SliceThickness` | Out-of-plane voxel extent (mm). |
| `(0028,1052)` + `(0028,1053)` | `RescaleIntercept` + `RescaleSlope` | Linear map from stored pixel → physical units (HU for CT). |
| `(0028,1050)` + `(0028,1051)` | `WindowCenter` + `WindowWidth` | Display window — not training data, but a UI contract. |
| `(0008,0060)` | `Modality` | `CT`, `MR`, `MG`, `US`, `XR`, `PT`, `SM` (slide microscopy), etc. |
| `(0018,1030)` | `ProtocolName` | Acquisition protocol — often a distribution-shift axis. |
| `(0008,0070)` | `Manufacturer` | Scanner vendor — the single strongest cross-site distribution-shift axis. |
| `(0010,0010)` + `(0010,0020)` + `(0010,0040)` + `(0010,1010)` | `PatientName`, `PatientID`, `PatientSex`, `PatientAge` | PHI; de-identify before training. |

The patient tags are **Protected Health Information** under [HIPAA](https://www.hhs.gov/hipaa/index.html) (US) and personal data under GDPR (EU). Before a dataset leaves clinical infrastructure it is **de-identified** per the [DICOM Supplement 142 de-identification profile](https://dicom.nema.org/medical/dicom/current/output/chtml/part15/chapter_E.html) or [HIPAA Safe Harbor](https://www.hhs.gov/hipaa/for-professionals/privacy/special-topics/de-identification/index.html). The CV engineer is expected to understand this, verify on data ingress, and refuse to train on anything that is not provably de-identified.

### Geometry — the gotcha that eats time

CT and MR data are **3D volumes**, not image stacks. A `(H, W, D)` numpy array is not a volume — it is a volume plus a world-frame transform defined by the DICOM tags. Three recurring bugs:

1. **Slices in wrong order.** Instances in a series are not guaranteed to be in physical-order on disk. Sort by projecting `ImagePositionPatient` onto the slice normal (the cross product of the two `ImageOrientationPatient` vectors), not by `InstanceNumber` or filename.
2. **Flipped axes.** `ImageOrientationPatient` can point in any direction. Canonicalise to a consistent frame — the [`LPS`](https://nipy.org/nibabel/dicom/dicom_orientation.html) (Left-Posterior-Superior) frame is the DICOM native; [`RAS`](https://nipy.org/nibabel/dicom/dicom_orientation.html) is the NIfTI / neuroimaging native. Pick one, convert all inputs, document it in the Model Card.
3. **Voxel spacing anisotropy.** `PixelSpacing = [0.7, 0.7]`, `SliceThickness = 5.0` is a normal CT acquisition — very anisotropic. Models that resample to isotropic spacing need an inverse-resample at inference to put predictions back on the input grid.

Open-source I/O libraries that handle the geometry correctly: [pydicom](https://pydicom.github.io/) for raw tag access; [SimpleITK](https://simpleitk.readthedocs.io/) for geometry-aware I/O; [ITK](https://itk.org/) for the underlying C++; [nibabel](https://nipy.org/nibabel/) for NIfTI; MONAI's [`LoadImage`](https://docs.monai.io/en/latest/transforms.html#loadimage) wraps SimpleITK + nibabel with a `meta_dict` carrying the transform.

### Intensity normalisation per modality

- **CT**: data are in [Hounsfield Units](https://radiopaedia.org/articles/hounsfield-unit) (HU) after applying `RescaleSlope * stored + RescaleIntercept`. HU is **physical** — air = -1000, water = 0, cortical bone ≈ +1000 — so normalisation is **clip-to-window + linear rescale**, with the window chosen for the anatomy (lung window, soft-tissue window, bone window).
- **MR**: there is no physical absolute. Normalisation is per-scan (z-score) or per-cohort percentile-clip. Multi-sequence MR (T1 / T1c / T2 / FLAIR) are different channels, each normalised independently.
- **X-ray / mammography**: `MONOCHROME2` (bright = high intensity) vs `MONOCHROME1` (inverted) — check `PhotometricInterpretation` or inversions will train in silently.
- **Pathology WSI**: stain normalisation is its own research area; [Macenko](https://ieeexplore.ieee.org/document/5193250), [Reinhard](https://www.cs.tau.ac.il/~turkel/imagepapers/ColorTransfer.pdf), [Vahadane](https://ieeexplore.ieee.org/document/7460968) are the classical references; recent deep-learning variants exist.

In code, intensity normalisation is a MONAI transform (see below). In the Model Card the choice is documented explicitly with the window / percentile parameters — compressed-model accuracy delta ([mod-109 chapter 02](../mod-109-cv-model-compression-and-edge-deployment/02-quantization-fp16-int8-int4.md)) depends on the dynamic range the quantiser sees.

### NIfTI as the research exchange format

[NIfTI-1](https://nifti.nimh.nih.gov/nifti-1/) / NIfTI-2 is the file format most research datasets ship in — [BraTS](http://braintumorsegmentation.org/), [Medical Segmentation Decathlon](http://medicaldecathlon.com/), [KiTS23](https://kits-challenge.org/kits23/), [AMOS22](https://amos22.grand-challenge.org/), [BTCV](https://www.synapse.org/#!Synapse:syn3193805/wiki/217789) all use NIfTI. NIfTI stores one volume per file (`.nii` / `.nii.gz`), with an affine 4×4 transform matrix in the header that encodes orientation, spacing, and origin. The relationship:

- DICOM → scanner / hospital-native, per-slice, full metadata, PHI-bearing.
- NIfTI → research-native, per-volume, affine transform, PHI-stripped.

A medical-imaging ML pipeline typically has a one-time **DICOM → NIfTI conversion** step at ingress (using [`dcm2niix`](https://github.com/rordenlab/dcm2niix) or MONAI's [`LoadImage`](https://docs.monai.io/en/latest/transforms.html#loadimage)) and operates in NIfTI space thereafter; at inference it may read DICOM directly and write results back as DICOM SEG ([DICOM Segmentation IOD](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_a.51.html)) for PACS round-trip.

## MONAI — the PyTorch-native medical-imaging framework

[MONAI](https://monai.io/) (Medical Open Network for AI) is the Apache-2.0 PyTorch ecosystem for medical imaging, maintained jointly by NVIDIA, KCL, and the broader open-source community. It is the default framework for new medical-imaging ML work. At staff altitude the pieces to know:

### Core — `monai` Python library

- **I/O**: [`LoadImage`](https://docs.monai.io/en/latest/transforms.html#loadimage), [`SaveImage`](https://docs.monai.io/en/latest/transforms.html#saveimage), [`NibabelReader`](https://docs.monai.io/en/latest/data.html#nibabelreader), [`PydicomReader`](https://docs.monai.io/en/latest/data.html#pydicomreader), [`WSIReader`](https://docs.monai.io/en/latest/data.html#wsireader).
- **Transforms — 3D-aware and metadata-preserving**. `ScaleIntensityRange` for CT HU windowing; `Orientation` + `Spacing` for canonicalisation; `CropForeground`, `RandCropByPosNegLabel`, `RandSpatialCrop`, `RandRotate`, `RandGaussianNoise`, `RandBiasField` (MR-specific). The MONAI transforms dictionary-ise: a sample is a `dict` with `{image, label, image_meta_dict, label_meta_dict}` and the transforms operate on dictionary keys, which preserves the affine through the pipeline.
- **Networks**: [`UNet`](https://docs.monai.io/en/latest/networks.html#unet), [`DynUNet`](https://docs.monai.io/en/latest/networks.html#dynunet) (the architecture nnU-Net uses), [`SwinUNETR`](https://docs.monai.io/en/latest/networks.html#swinunetr), [`SegResNet`](https://docs.monai.io/en/latest/networks.html#segresnet), [`UNETR`](https://docs.monai.io/en/latest/networks.html#unetr).
- **Losses**: [`DiceLoss`](https://docs.monai.io/en/latest/losses.html#diceloss), [`DiceCELoss`](https://docs.monai.io/en/latest/losses.html#diceceloss), [`FocalLoss`](https://docs.monai.io/en/latest/losses.html#focalloss), [`DiceFocalLoss`](https://docs.monai.io/en/latest/losses.html#dicefocalloss), [`HausdorffDTLoss`](https://docs.monai.io/en/latest/losses.html#hausdorffdtloss).
- **Metrics**: [`DiceMetric`](https://docs.monai.io/en/latest/metrics.html#dicemetric), [`HausdorffDistanceMetric`](https://docs.monai.io/en/latest/metrics.html#hausdorffdistancemetric), [`SurfaceDistanceMetric`](https://docs.monai.io/en/latest/metrics.html#surfacedistancemetric), [`ConfusionMatrixMetric`](https://docs.monai.io/en/latest/metrics.html#confusionmatrixmetric).
- **Inference**: [`sliding_window_inference`](https://docs.monai.io/en/latest/inferers.html#monai.inferers.sliding_window_inference) for whole-volume prediction with patch-based models (the near-universal pattern in 3D medical segmentation).

### MONAI Bundle — the shipping artefact format

A [MONAI Bundle](https://docs.monai.io/en/latest/mb_specification.html) is a self-contained package containing metadata, model weights, inference config, training config, and (optionally) a Docker reference. It is the artefact format for the [MONAI Model Zoo](https://monai.io/model-zoo.html) and the practical unit of deployment in a hospital environment where **the artefact ships to the hospital's compute**, not to a cloud. For the FDA SaMD slice (chapter 03), the Bundle is the natural object the device-software release corresponds to.

### MONAI Label — the labelling loop

[MONAI Label](https://github.com/Project-MONAI/MONAILabel) is an active-learning labelling server that integrates with 3D Slicer, OHIF, and QuPath. The CV engineer ships a baseline model; radiologists correct its predictions through the viewer; the corrections feed back into incremental training. This is the practical labelling loop for medical segmentation at staff scale — reader time is the scarce resource and the pipeline minimises it.

### MONAI Deploy — the clinical-deployment side

[MONAI Deploy](https://monai.io/deploy.html) packages a model + an inference app into a MONAI Application Package (MAP) with DICOM I/O, scheduler integration, and PACS interop. For the mod-109 side it is a deployment target; chapter 03 cites it as the SaMD-software-architecture reference.

### Minimal MONAI segmentation pipeline

A production-shaped training pipeline looks like this:

```python
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Orientationd, Spacingd,
    ScaleIntensityRanged, CropForegroundd, RandCropByPosNegLabeld,
    RandFlipd, RandRotate90d, RandShiftIntensityd, ToTensord,
)
from monai.networks.nets import DynUNet
from monai.losses import DiceCELoss
from monai.metrics import DiceMetric
from monai.inferers import sliding_window_inference

keys = ["image", "label"]

train_transforms = Compose([
    LoadImaged(keys=keys),
    EnsureChannelFirstd(keys=keys),
    Orientationd(keys=keys, axcodes="RAS"),
    Spacingd(keys=keys, pixdim=(1.5, 1.5, 2.0), mode=("bilinear", "nearest")),
    ScaleIntensityRanged(keys="image", a_min=-57, a_max=164, b_min=0.0, b_max=1.0, clip=True),  # abdomen CT window
    CropForegroundd(keys=keys, source_key="image"),
    RandCropByPosNegLabeld(keys=keys, label_key="label", spatial_size=(96, 96, 96),
                           pos=1, neg=1, num_samples=4),
    RandFlipd(keys=keys, prob=0.5, spatial_axis=0),
    RandRotate90d(keys=keys, prob=0.5),
    RandShiftIntensityd(keys="image", offsets=0.1, prob=0.5),
    ToTensord(keys=keys),
])

model = DynUNet(
    spatial_dims=3, in_channels=1, out_channels=14,
    kernel_size=[3, 3, 3, 3, 3, 3], strides=[1, 2, 2, 2, 2, 2],
    upsample_kernel_size=[2, 2, 2, 2, 2], norm_name="instance",
    deep_supervision=True, deep_supr_num=3,
)
loss_fn = DiceCELoss(to_onehot_y=True, softmax=True)
dice = DiceMetric(include_background=False, reduction="mean_batch")

# validation (whole-volume) uses sliding-window inference
def infer(x):
    return sliding_window_inference(x, roi_size=(96, 96, 96), sw_batch_size=4, predictor=model, overlap=0.5)
```

This is five pieces of load-bearing structure crammed into thirty lines:

1. **Canonical orientation + spacing** on load — downstream transforms assume a consistent frame.
2. **Modality-specific intensity windowing** — abdomen-CT window here; brain-MR would use z-score, pathology WSI would use stain normalisation.
3. **Patch-based sampling with pos / neg balance** — segmentation targets are small; naive crops miss every label.
4. **Deep-supervision DynUNet** — nnU-Net's architecture, available as a MONAI primitive.
5. **Sliding-window inference at validation** — the model trains on 96³ patches and validates on full volumes, ensuring the reported metric is the end-to-end number a clinician would see.

### The data pipeline — patch sampling is the inference pattern

Medical volumes are too large for whole-volume forward passes on realistic GPUs (a liver CT is ~512×512×400 voxels at full resolution). Training is **patch-based**: the model learns on crops; inference uses sliding-window with overlap + averaging. The relevant MONAI primitives are `RandCropByPosNegLabel` (training) and `sliding_window_inference` (inference). A common bug is to train on patches and evaluate on patches — the reported Dice is inflated because the evaluation crop was balanced. **Evaluate on whole volumes**, always.

## nnU-Net — the self-configuring segmentation baseline

[nnU-Net](https://github.com/MIC-DKFZ/nnUNet) ([Isensee et al., Nature Methods 2021](https://www.nature.com/articles/s41592-020-01008-z)) is a self-configuring U-Net pipeline for biomedical image segmentation. Given a dataset in a specified JSON format, nnU-Net:

1. **Fingerprints the dataset** — voxel spacing distribution, intensity distribution, number of classes, data imbalance, size distribution.
2. **Automatically selects** patch size, batch size, network topology (2D / 3D full-res / 3D low-res-cascade), pooling / convolutional kernel sequence, data augmentation, loss, optimiser, learning-rate schedule, number of epochs.
3. **Trains** with 5-fold cross-validation.
4. **Ensembles** the best configurations and produces inference-time post-processing (connected-component filtering, small-component suppression).

It is a baseline, not a novelty. **In most medical-imaging segmentation tasks, nnU-Net remains the strongest pipeline, and papers claiming to beat it often lose when nnU-Net's recipe is re-tuned on the paper's data.** The staff-altitude practice is to run nnU-Net first, measure, and only then consider architecture research.

### nnU-Net v2 workflow

The [`nnunetv2`](https://github.com/MIC-DKFZ/nnUNet) package shipped in 2023 and is the current reference. The workflow:

```bash
# 1. Convert dataset to nnU-Net format (Dataset001_BraTS/)
#    imagesTr/ imagesTs/ labelsTr/ dataset.json
nnUNetv2_convert_old_nnUNet_dataset ...   # or hand-build dataset.json

# 2. Fingerprinting + preprocessing
nnUNetv2_plan_and_preprocess -d 001 --verify_dataset_integrity

# 3. Train 5-fold CV for one configuration
nnUNetv2_train 001 3d_fullres 0
nnUNetv2_train 001 3d_fullres 1
nnUNetv2_train 001 3d_fullres 2
nnUNetv2_train 001 3d_fullres 3
nnUNetv2_train 001 3d_fullres 4

# 4. Find the best model + post-processing
nnUNetv2_find_best_configuration 001 -c 3d_fullres

# 5. Predict
nnUNetv2_predict -d 001 -i imagesTs/ -o preds/ -c 3d_fullres -f all
```

For the FDA SaMD slice (chapter 03) the nnU-Net choice carries practical consequences:

- **Reproducibility**: nnU-Net's fingerprint + plans JSON is deterministic for a fixed dataset — a regulator asking "how did you choose the architecture" has a one-sentence answer with a config file.
- **Hyperparameter-search provenance**: because the configuration is data-dependent and committed, the exercise of "defend your hyperparameters" collapses to "defend the dataset fingerprint."
- **Weakness**: nnU-Net is slow (~1000 epochs across 5 folds is the default; on a modern GPU a volume-level task is multiple days). Plan accordingly.

### When nnU-Net is not enough

- **Very large volumes** (full-body WSI pathology, cryo-ET tomograms) — tile-level methods specific to the modality.
- **Multi-modal fusion** that is not a trivial channel-concat — custom networks.
- **Instance segmentation + tracking across time** (dynamic contrast MR) — not nnU-Net's domain.
- **Real-time deployment** — nnU-Net's default is heavy; a lighter student model distilled from the nnU-Net teacher is the usual deployment path ([mod-109 chapter 03](../mod-109-cv-model-compression-and-edge-deployment/03-pruning-and-distillation.md)).

Even in these cases, nnU-Net on a down-scoped version of the task is a legitimate baseline before the custom architecture.

## Reader-adjudicated labelling and inter-rater reliability

A high-risk SaMD evidence package stands or falls on the ground-truth labelling. The generic labelling-program discipline from [mod-107 chapter 03](../mod-107-cv-data-engineering-and-synthetic-data/03-labelling-program-and-ontology-governance.md) applies, but with medical-specific amplifications:

### Multi-reader labelling + adjudication

For a high-risk segmentation task:

- **At least two independent board-certified readers** per case (typically radiologists for radiology, pathologists for pathology).
- **Pre-defined adjudication protocol**: cases where the two readers disagree beyond a defined threshold are read by a third senior reader (or re-read by consensus); the adjudicated result is the ground truth.
- **Reader-blinding to each other** during initial read.
- **Blinding to the algorithm** during read — reader studies on model outputs come later (see below).

For a lower-risk task (e.g., a triage tool that does not change a diagnostic decision) single-reader labels with periodic quality checks may suffice. The risk-classification decision determines the labelling budget; chapter 03 ties this to SaMD risk categorisation.

### Inter-rater reliability metrics

- **Dice** between two readers' segmentations — the de facto IRR metric for segmentation, interpretable, direct comparison to model-vs-reader Dice.
- **Cohen's κ** for binary / categorical classification labels (image-level) — standard in the medical literature.
- **Fleiss' κ** when there are more than two readers.
- **Intraclass correlation coefficient (ICC)** for continuous measurements (e.g., ejection fraction).

The practical rule: **model performance must be reported against the inter-rater baseline.** A model Dice of 0.85 is excellent if two radiologists agree at 0.78; it is barely acceptable if two agree at 0.95. The Model Card ([mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md)) carries both numbers; the regulator reads both numbers.

### Reader studies — standalone vs reader-plus-AI

The clinical team (not the CV engineer) designs the reader study. Two shapes:

- **Standalone performance**: the algorithm's output is graded against adjudicated ground truth on a prospective or retrospective cohort. This is the shape of most FDA submissions for Class II SaMD — "our device's standalone performance meets the pre-specified bar."
- **Reader-plus-AI performance** ("Multi-Reader Multi-Case", MRMC): multiple readers each read all cases both with and without the algorithm; compare reader diagnostic accuracy with and without AI assist, per the [Dorfman-Berbaum-Metz methodology](https://pubmed.ncbi.nlm.nih.gov/18562060/). This is the shape when the claim is "our AI makes radiologists more accurate" — the submission needs the reader-plus-AI uplift, not just standalone numbers.

The CV engineer's role: supply the model + the standalone performance + the known-failure-mode catalogue; the clinical team designs the study, the biostatistician specifies the analysis plan, the IRB clears the study, the readers participate under blinding.

## Validation — the generalisation unit is scanner + site + cohort

The dominant failure mode of a medical-imaging model is **distribution shift across scanner vendors and sites**, not sampling variability on a single site's test set. A model trained on Siemens CT at Site A can lose 10+ Dice points on GE CT at Site B with no technical change — scanner-specific noise profile, reconstruction kernel, protocol differences, patient-population differences.

Validation at staff altitude:

1. **Held-out patient split** — never split by slice (slices from the same patient leak); always by `PatientID` first, then `StudyInstanceUID`.
2. **Held-out site / scanner-vendor split** — at least one external validation set from a site + scanner combination not in training. This is the single highest-value piece of evidence for a cross-site claim.
3. **Per-subgroup slice reporting** — per age-band, per sex, per clinical subgroup, per scanner vendor, per acquisition protocol. The template is the mod-108 chapter 04 per-slice table; the medical subgroups are specified by the clinical-domain lead.
4. **External-validation cohort** — ideally from a geographically / demographically distinct population from the training set, to surface the kind of shift a commercial deployment will see.
5. **Fairness slice** — the FDA increasingly expects per-demographic reporting ([2021 FDA AI/ML Action Plan](https://www.fda.gov/media/145022/download) + [2022 Guidance on Clinical Study Diversity Plans](https://www.fda.gov/media/157635/download)). Author it; cite it in the submission.

The failure pattern in validation: a 5-fold cross-validated model on a single site's dataset reports 0.90 Dice, enters a prospective-real-world study, and shows 0.72 on a different site. Chapter 03 wires this into the GMLP principles.

## The clinical-adjacent toolchain

Not strictly ML, but the staff CV engineer must be fluent enough to debug alongside radiologists + clinical engineers:

- **[3D Slicer](https://www.slicer.org/)** — the dominant open-source medical-imaging viewer + segmentation editor; the labelling + QA environment most radiologists know.
- **[ITK-SNAP](http://www.itksnap.org/)** — lightweight segmentation + visualisation.
- **[MITK](https://www.mitk.org/)** — the research-grade framework behind 3D Slicer's Segment Editor.
- **[OHIF Viewer](https://ohif.org/)** — web-native DICOM viewer; the typical PACS review UI target.
- **[QuPath](https://qupath.github.io/)** — pathology WSI viewer + annotation tool.
- **[Horos](https://horosproject.org/)** / **[OsiriX](https://www.osirix-viewer.com/)** — macOS DICOM viewers common in clinical research.
- **[dcm4che](https://www.dcm4che.org/)** — the reference open-source DICOM toolkit (Java) used in many PACS.

For the segmentation + labelling side specifically, the bundle is `3D Slicer + MONAI Label` for the radiologist UX, with MONAI Bundle as the ML artefact that moves between the two.

## Open datasets the module uses

| Dataset | Modality | Task | Size | Why it matters |
|---|---|---|---|---|
| [BraTS 2024](https://www.synapse.org/Synapse:syn51156910/wiki/622351) | Multi-modal MR (T1 / T1c / T2 / FLAIR) | Brain tumour segmentation | ~1500 cases | Longest-running medical segmentation challenge |
| [KiTS23](https://kits-challenge.org/kits23/) | CT | Kidney + tumour segmentation | 489 train + 110 test | Multi-institutional, well-adjudicated |
| [BTCV](https://www.synapse.org/#!Synapse:syn3193805/wiki/217789) | CT | Multi-organ abdominal segmentation | 30 train + 20 test | Small; the lightest-weight 3D-CT benchmark |
| [Medical Segmentation Decathlon](http://medicaldecathlon.com/) | Various | 10 tasks across modalities | ~10×100 cases | The nnU-Net paper's reference benchmark |
| [AMOS22](https://amos22.grand-challenge.org/) | CT + MR | 15-organ abdominal | 200 train + 100 val | Multi-modal reference |
| [TotalSegmentator](https://github.com/wasserth/TotalSegmentator) | CT | 104 structures | ~1200 cases | Open-source whole-body atlas model |
| [MIMIC-CXR](https://physionet.org/content/mimic-cxr/) | Chest X-ray | Classification | ~377K studies | Large-scale chest X-ray with reports |
| [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) | Chest X-ray | Classification | ~224K | The reference chest-X-ray benchmark |
| [PadChest](https://bimcv.cipf.es/bimcv-projects/padchest/) | Chest X-ray | Classification | ~160K | European CXR dataset |

Use these as ground truth for exercises. For a real product the dataset is proprietary; the discipline is the same.

## Summary

- Medical-imaging CV starts with DICOM I/O: patient / study / series / instance structure, header metadata (orientation, spacing, intensity rescale, scanner vendor), patient de-identification before training. NIfTI is the research-exchange format; the pipeline converts at ingress.
- Intensity normalisation is modality-specific: HU-windowing for CT, z-score / percentile for MR, stain normalisation for pathology.
- MONAI is the PyTorch-native medical-imaging framework — 3D transforms, patch samplers, sliding-window inference, Dice / Hausdorff losses, MONAI Bundle for shipping, MONAI Label for radiologist-in-the-loop labelling, MONAI Deploy for clinical packaging.
- nnU-Net is the self-configuring segmentation baseline — run it first; its auto-chosen configuration is usually the strongest starting point and its deterministic plans JSON simplifies the regulatory "how did you choose hyperparameters" question.
- Ground truth is multi-reader-adjudicated; the model's Dice is read against the inter-rater Dice; the Model Card carries both numbers.
- Validation generalises against scanner + site + cohort shift, not just held-out patients; external-site evaluation is the single highest-value evidence for cross-site claims.
- Next chapter: the FDA SaMD + GMLP + PCCP ML-engineering evidence slice that packages everything in this chapter for regulatory consumption.
