# Dataset Versioning, Analysis, and Governance — DVC, FiftyOne, Datasheets

## Why this matters

If you cannot answer "what exact dataset produced this model?" within five minutes and a `git log`, you do not have a production CV programme — you have a research notebook at scale. Every retrained model, every eval result, every slice regression ticket lives on a specific dataset version. Dataset version pinning is not a nice-to-have; it is the prerequisite for reproducibility, debugging, audit, and compliance.

This chapter builds the shipping surface: **DVC** for versioning, **FiftyOne** for dataset / model-prediction analysis, and **Datasheets for Datasets** for governance documentation. Each tool does one thing; the three together are the dataset-as-product surface.

## DVC — version control for data

[DVC (Data Version Control)](https://dvc.org/) is the dominant open-source tool for git-style versioning of large data artefacts. It solves the thing git does badly: tracking files that are too big to live in git. The model is clean:

- DVC tracks **small metadata files** (`.dvc` pointers or `dvc.lock`) in git.
- The large blobs (images, annotation files, model checkpoints) live in a **remote storage** backend — S3, GCS, Azure Blob, HDFS, SSH, local filesystem, HTTP, WebDAV. DVC resolves `.dvc` pointers to blobs on demand.
- The **DAG of data transformations** is expressed in `dvc.yaml` stages. Each stage is a command + inputs + outputs; DVC runs only the stages whose inputs changed. `dvc repro` is the "re-run everything that needs re-running" command.
- **`dvc exp`** adds lightweight experiment branching on top; useful for sweeps but not load-bearing for versioning.

### The core workflow

```bash
# One-time: configure a remote
dvc init
dvc remote add -d s3remote s3://my-cv-datasets/

# Add a dataset
dvc add data/raw/images/     # creates data/raw/images.dvc
git add data/raw/images.dvc .gitignore
git commit -m "Add raw image dataset v1"
dvc push                      # uploads blobs to s3remote

# Later, check out a historical version
git checkout <sha>
dvc pull                      # fetches the blobs that match that sha
```

### DVC pipelines (`dvc.yaml`)

```yaml
stages:
  prepare:
    cmd: python scripts/prepare.py --raw data/raw --out data/prepared
    deps:
      - scripts/prepare.py
      - data/raw
    outs:
      - data/prepared

  augment:
    cmd: python scripts/augment.py --in data/prepared --synth data/synth --out data/augmented
    deps:
      - scripts/augment.py
      - data/prepared
      - data/synth
      - aug_policy/detection_v2.yaml
    outs:
      - data/augmented

  train:
    cmd: python train.py --data data/augmented --epochs 300
    deps:
      - train.py
      - data/augmented
      - configs/detector.yaml
    outs:
      - artifacts/model.pt
    metrics:
      - artifacts/metrics.json:
          cache: false
```

Each stage's **hash** is a function of its command, dependencies, and outputs. `dvc repro` walks the DAG; only stages whose hash changed re-run. This is enough to make "re-run the training with v2.1 dataset and recipe r3.4" a one-command operation that is reproducible across engineers.

### Alternatives worth naming

- **[Git LFS](https://git-lfs.com/)** — the GitHub-native large-file-storage protocol. Fine for storing a few model checkpoints alongside code; **not** suitable for millions of image files (file-count overhead, cost, performance). Use DVC for datasets.
- **[Pachyderm](https://www.pachyderm.com/)** — Kubernetes-native data-versioning and pipelining. Strong at the enterprise / MLOps scale; heavier operational footprint than DVC.
- **[Delta Lake](https://delta.io/) / [Apache Iceberg](https://iceberg.apache.org/) / [Apache Hudi](https://hudi.apache.org/)** — table-format versioning for data-warehouse-style use. Great for tabular data, not image-dataset-shaped.
- **[LakeFS](https://lakefs.io/)** — git-style versioning over object-store data; strong at the data-lake scale.
- **[Weights & Biases Artifacts](https://docs.wandb.ai/guides/artifacts)** — the WandB-native artifact store; typically used alongside DVC or in place of it for teams already standardised on WandB.
- **[ClearML Data](https://clear.ml/docs/latest/docs/clearml_data)** — ClearML's dataset-versioning layer.
- **[MLflow](https://mlflow.org/) / [Comet](https://www.comet.com/)** — primarily experiment-tracking; artifact storage is adjacent, not the core offering.
- **[LanceDB](https://lancedb.com/) / [DeepLake / ActiveLoop](https://www.deeplake.ai/)** — modern vector-first dataset stores with versioning semantics; strong for embedding-heavy pipelines.
- **[Hugging Face Datasets + Hub](https://huggingface.co/docs/datasets/)** — public-facing, simple, excellent for research datasets. Private repos exist but are cost-sensitive at scale.

For most CV programmes, DVC is the right default for **training-dataset versioning**; W&B / MLflow handle **experiment tracking**; the two are complementary, not substitutes.

### What the DVC metadata should capture

Every production dataset version carries:

```
data/production/v3.1.0/
├── images.dvc              # DVC pointer to blobs
├── annotations/            # JSON / Parquet / COCO files
│   └── annotations.dvc
├── splits/
│   ├── train.txt
│   ├── val.txt
│   ├── test.txt
│   └── calibration.txt
├── slice_definitions.yaml   # see "Slice definitions" below
├── ontology.yaml            # ontology version the labels were authored against
├── datasheet.md             # Gebru-style datasheet; see below
├── stats.json               # class counts, image resolutions, metadata summary
├── changelog.md             # what changed since the previous version
└── CHECKSUM.txt
```

The `.dvc` pointer + the flat files above are in git; the blobs live in the remote. Reviewers can `git diff` a dataset version PR and see exactly what changed.

## FiftyOne — the dataset-and-model analysis plane

[Voxel51 FiftyOne](https://docs.voxel51.com/) is the open-source library + web-UI for exploring, analysing, and comparing image / video datasets with model predictions attached. The industry's answer to "I need to look at 10k images with their predictions and slice them six ways."

### What FiftyOne is good at

- Loading datasets from COCO / Open Images / VOC / Cityscapes / KITTI / BDD100K and many more via [`fiftyone.zoo`](https://docs.voxel51.com/user_guide/dataset_zoo/index.html).
- Attaching model predictions as fields on samples; comparing predictions across models; computing evaluation metrics ([`dataset.evaluate_detections`](https://docs.voxel51.com/user_guide/evaluation.html#detections), `evaluate_classifications`, `evaluate_segmentations`).
- **Views** — SQL-like queries over datasets. "Give me all images where YOLO predicted `car` with confidence > 0.9 but the ground truth has no `car`" is one `.match()` call.
- **Embeddings-based analysis** via [FiftyOne Brain](https://docs.voxel51.com/user_guide/brain.html) — CLIP / DINOv2 / your-own-embeddings, with UMAP / t-SNE visualisation, similarity search, uniqueness / mistakenness scoring, duplicate detection.
- **Active learning integration** — `fiftyone-brain`'s uniqueness and hardness scores plug into AL loops (chapter 03). [docs](https://docs.voxel51.com/user_guide/brain.html#sample-hardness).
- **Annotation-tool integration** — [Label Studio](https://docs.voxel51.com/integrations/labelstudio.html), [CVAT](https://docs.voxel51.com/integrations/cvat.html), [V7](https://docs.voxel51.com/integrations/v7.html), [LabelBox](https://docs.voxel51.com/integrations/labelbox.html) — launch an annotation session directly from a FiftyOne view.
- **A locally-run web UI** (`session.show()`) that is actually usable for inspecting images at scale.

### The core idiom

```python
import fiftyone as fo
from fiftyone import ViewField as F

dataset = fo.Dataset.from_dir(
    dataset_type=fo.types.COCODetectionDataset,
    data_path="data/production/v3.1.0/images",
    labels_path="data/production/v3.1.0/annotations/instances.json",
    name="production_v3_1_0",
)

# Attach model predictions
for sample in dataset.iter_samples(progress=True, autosave=True):
    sample["predictions_v4_7"] = run_model(sample.filepath)

# Evaluate
results = dataset.evaluate_detections(
    "predictions_v4_7",
    gt_field="ground_truth",
    eval_key="eval_v4_7",
    compute_mAP=True,
)
print(results.mAP())

# Slice: find false positives in night scenes
fp_night_view = (
    dataset
    .match(F("metadata.time_of_day") == "night")
    .filter_labels("predictions_v4_7", F("eval_v4_7") == "fp")
)
session = fo.launch_app(fp_night_view)
```

### Slices as a first-class concept

Slices are the **named subsets of a dataset on which you measure model performance**. They are the connective tissue between dataset governance and model eval. Store them as a declarative definition in the dataset version:

```yaml
# slice_definitions.yaml
version: 1.2.0
slices:
  all:
    description: "The full test set."
    filter: ""
  night_scenes:
    description: "Images captured between 20:00 and 06:00 local time."
    filter: "metadata.time_of_day == 'night'"
  rain:
    description: "Images where the labelled weather field is 'rain' or 'heavy_rain'."
    filter: "metadata.weather in ['rain', 'heavy_rain']"
  small_objects:
    description: "Objects with bbox area < 32² px (COCO 'small' definition)."
    filter: "ground_truth.detections[area] < 1024"
  pedestrians_occluded:
    description: "Pedestrians with occlusion level 2 or 3."
    filter: "ground_truth.detections[class='pedestrian' and occluded in [2,3]]"
```

The filter language is up to you — FiftyOne's ViewField, a SQL expression, or a small DSL. The important engineering decision: **slices are versioned with the dataset, not with the model**. The same slice definition applied across dataset versions and model versions produces comparable metrics. This is the eval contract that [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) builds on.

### FiftyOne Brain — the "what does my dataset look like" surface

`fiftyone-brain` ships several analyses worth knowing:

- **`compute_embeddings`** — compute CLIP / DINOv2 / your-own embeddings per sample; attach as a field.
- **`compute_visualization`** — UMAP / t-SNE over embeddings; the 2D scatter is the "what does my dataset look like" map.
- **`compute_similarity`** — build a FAISS-backed index for nearest-neighbour search. Essential for finding near-duplicate images, finding other examples of a hard case, finding the real images closest to a synthetic one (chapter 05 sim-to-real audit).
- **`compute_uniqueness`** — per-sample uniqueness score (how different is this from its nearest neighbours). High-uniqueness samples are often informative for AL (chapter 03) or indicative of rare conditions.
- **`compute_mistakenness`** — given predictions + GT, score each sample by how likely the GT is wrong. Powerful for finding label errors on existing datasets.
- **`compute_hardness`** — per-sample hardness; feeds AL loops.

These are "run this once per dataset version, store the results, query via the UI" operations. The stored embeddings become a dataset-level artefact in their own right.

### Alternatives worth naming

- **[Scale Nucleus](https://scale.com/nucleus)** — commercial, strong at the enterprise scale; tightly integrated with Scale's labelling service.
- **[Aquarium Learning (now acquired by Spot AI)](https://www.aquariumlearning.com/)** — commercial, strong at ML-data-driven iteration.
- **[Encord Active](https://encord.com/active/)** — commercial, pairs with Encord labelling.
- **[CleanLab Studio](https://cleanlab.ai/)** — commercial, focused on label-error detection (uses [`cleanlab`](https://github.com/cleanlab/cleanlab) underneath; Northcutt et al.'s open-source library).
- **[Lightly](https://www.lightly.ai/)** — commercial + open-source, focused on self-supervised + AL + data curation.
- **[`cleanlab`](https://github.com/cleanlab/cleanlab)** (OSS) — statistical label-error detection; the `confident_learning` methodology ([Northcutt, Jiang, Chuang, "Confident Learning", JAIR 2021, arXiv:1911.00068](https://arxiv.org/abs/1911.00068)).

FiftyOne is the open-source default; the commercial tools layer on more enterprise workflow and managed-service features.

## Datasheets for Datasets — the governance artefact

[Gebru et al., "Datasheets for Datasets" (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) proposed that every dataset ship with a datasheet — a structured document answering a canonical set of questions about **motivation**, **composition**, **collection process**, **preprocessing / labelling**, **uses**, **distribution**, **maintenance**. Adopted widely (Hugging Face Hub, PapersWithCode, many large-model repos). [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) is the practical implementation of the Gebru schema.

### The question set

The full question list from Gebru et al. is on the order of 50 questions; the essentials:

- **Motivation** — Why does this dataset exist? Who created it, for what purpose, funded by whom?
- **Composition** — What instances does the dataset contain? What do they represent? How many? What's the sampling procedure? What labels / fields? Any missing data? Known biases? PII?
- **Collection process** — How was the data acquired? Over what timeframe? By whom? Under what consent? Was the collection reviewed by an ethics board?
- **Preprocessing / labelling** — What cleaning / labelling / filtering was applied? Is raw data saved? Who labelled it? What ontology?
- **Uses** — What tasks is the dataset intended for? What tasks should it NOT be used for? What known downstream applications exist?
- **Distribution** — Will the dataset be distributed externally? Under what licence? Any IP / trademark / third-party considerations?
- **Maintenance** — Who maintains it? When will it be updated? How are errata reported? When will it be deprecated?

### Sister artefacts worth knowing

- **[Model Cards](https://arxiv.org/abs/1810.03993)** (Mitchell et al., FAT* 2019) — the companion artefact for the *model* trained on the dataset. Pair every Datasheet with a Model Card.
- **[Data Statements for NLP](https://aclanthology.org/Q18-1041/)** (Bender, Friedman, TACL 2018) — NLP-specific precursor; similar philosophy.
- **[Dataset Nutrition Labels](https://datanutrition.org/)** — a complementary standard focused on quick-read summary labels.
- **[The Croissant metadata format](https://github.com/mlcommons/croissant)** (MLCommons, 2023) — a machine-readable JSON-LD vocabulary for ML datasets. Gaining adoption at Hugging Face / Kaggle; not yet universal.

### A minimal Datasheet skeleton to commit alongside every dataset

```markdown
# Datasheet — production_v3_1_0 (Vehicle Detection, Interior Camera)

## Motivation
- Purpose: training and evaluating a vehicle detector for the forward-camera stack on ego-vehicle class X.
- Created by: Vision Engineering team, in collaboration with [vendor].
- Funded by: [internal cost center].

## Composition
- 220 000 annotated images.
- 7 classes: car, truck, bus, motorcycle, bicycle, pedestrian, traffic_sign.
- 1.9M bounding boxes.
- Known imbalances: 68% car; 1.1% motorcycle; 0.4% bicycle. Slice-level metrics required.
- Image sources: 60% real captured by fleet (dates <range>); 25% simulator (Isaac Sim v2.3); 15% diffusion-augmented background resynthesis (SDXL-inpaint operator v1.4).

## Collection process
- Fleet capture: <geographic coverage>; <weather / time distribution>; vehicle configurations <...>.
- Simulator: scenarios drawn from ODD <path/to/odd-doc>.
- Consent: fleet-vehicle data covered by driver contract <ref>; faces blurred via <pipeline>.

## Preprocessing / labelling
- Ontology version: 2.4.0; definitions at <path/to/ontology.md>.
- Platform: Label Studio self-hosted + Scale AI on managed-workforce batches.
- IAA (Krippendorff's α, last audit): overall 0.82; worst class (pedestrian_occluded) 0.69.
- Review: 20% double-labelled, Tier 3 adjudication on disputes.

## Uses
- Intended: train / eval of forward-camera vehicle detector for ADAS at level 2/2+.
- Not intended: rear-camera tasks; low-light conditions (slice coverage < 2%); off-road scenes.

## Distribution
- Internal only. Governed by <data-governance-doc>.
- Not to be distributed externally per privacy policy.

## Maintenance
- Owner: <team / person>. Updated monthly on active-learning cadence.
- Errata: <jira project> / <issue tracker>.
- Deprecation: superseded by v3.2.0 (expected <date>).

## Known limitations / biases
- Geographic coverage biased to <region>; sparse coverage of <other regions>.
- Night slice: real-only < 2k images; synthetic over-represented (3:1 synth:real).
- Weather: rain and snow slices need expansion; see active-learning plan <link>.
```

The datasheet lives in the dataset-version directory, in git, reviewed by the CV lead and the data-governance owner.

## Putting it together — the dataset artefact

A production CV dataset is a tuple of:

1. **A DVC-tracked content** — images, annotations, splits, slice definitions.
2. **An ontology version** the content was labelled against.
3. **A FiftyOne analysis** — embeddings, UMAP, similarity index, duplicate / mistakenness audit results, stored as a reusable FiftyOne dataset snapshot.
4. **A Datasheet** — the governance document.
5. **A changelog** — plain-text rationale for every version bump.
6. **A test-time eval configuration** — which slices, which metrics, which thresholds.

All six are committed (or DVC-tracked) in one directory per version. The dataset version is a **semver-style string** (`v3.1.0`). Breaking changes (ontology rev, incompatible splits) bump major; additive changes (more images, same ontology) bump minor; fix-only changes (relabel of error examples, no schema change) bump patch.

### The check-in review you should expect

Every dataset version PR should answer:

- What changed since the previous version? (changelog)
- Are the splits stable? (i.e., no test-set leakage from the new data)
- Did slice coverage improve or regress? (counts per slice)
- Did any class's IAA change? (link to the IAA report)
- Are there new synthetic samples? From which operator? How are they tagged?
- Did any items in the previous version get **relabelled** or **removed**? List them.
- Does the Datasheet reflect the new state?
- Is the DVC remote reachable? Does `dvc pull` succeed on a clean clone?

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) | The governance artefact | 60 min |
| Mitchell et al. — [Model Cards (FAT* 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) | The companion artefact | 45 min |
| Bender, Friedman — [Data Statements for NLP (TACL 2018)](https://aclanthology.org/Q18-1041/) | Sister concept, NLP flavour | 30 min |
| Northcutt et al. — [Confident Learning (JAIR 2021, arXiv:1911.00068)](https://arxiv.org/abs/1911.00068) | The label-error-detection method behind `cleanlab` | 60 min |
| [DVC documentation](https://dvc.org/doc) | The shipping dataset-version tool | 2 h hands-on |
| [FiftyOne documentation](https://docs.voxel51.com/) | The shipping dataset-analysis tool | 2 h hands-on |
| [Hugging Face Dataset Cards](https://huggingface.co/docs/hub/datasets-cards) | Datasheet-in-practice | 30 min |
| [Croissant (MLCommons)](https://github.com/mlcommons/croissant) | Emerging machine-readable datasheet format | 30 min |
| Paullada, Raji, Bender, Denton, Hanna — [Data and its (Dis)contents (Patterns 2021, arXiv:2012.05345)](https://arxiv.org/abs/2012.05345) | Critical-perspective on dataset practice | 45 min |

## Summary

- **DVC** is the dominant open-source dataset-version tool. Git-style pointers + remote blob storage + a DAG of transformations in `dvc.yaml`. Alternatives (W&B Artifacts, LakeFS, Pachyderm, etc.) exist; DVC is the default.
- **FiftyOne** is the dataset-and-model analysis plane. Views, slice filters, embeddings-based similarity / uniqueness / mistakenness / duplicates, annotation-platform integrations. Plug it into chapter 03's AL loop and chapter 05's sim-to-real audit.
- **Datasheets for Datasets** (Gebru et al.) is the governance artefact every production dataset ships with. Motivation / composition / collection / labelling / uses / distribution / maintenance. Pair with a Model Card downstream.
- **A dataset version** is a tuple of content (DVC), ontology, FiftyOne analysis, datasheet, changelog, and eval config — all in one versioned directory.
- **Slices** are first-class, versioned-with-the-dataset definitions. They are the contract to [mod-108](../mod-108-cv-evaluation-robustness-and-safety/).
- Dataset-version PRs have a review checklist: changelog, split stability, slice coverage, IAA deltas, synthetic tagging, relabel diffs, datasheet freshness, DVC-remote reachability.
- Next chapter: the handoff contract — what CV engineering authors versus what `ai-infra-ml-platform` and `ai-infra-mlops` build.
