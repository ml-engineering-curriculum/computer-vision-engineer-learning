# exercise-05: DVC and FiftyOne — Dataset Version and Analysis

**Estimated effort:** 2 hours.

## Objective

Produce a **versioned, slice-defined, FiftyOne-analysed** production dataset artefact for a small CV dataset. Stand up DVC to track the dataset content; use FiftyOne for exploration, embedding-based similarity, duplicate / mistakenness detection, and a per-slice evaluation against a model. The exercise targets the chapter-06 competencies: DVC workflow, FiftyOne views + Brain, slice definitions as a versioned artefact.

A reviewer should be able to `git clone`, `dvc pull`, and `python explore.py` and reproduce every analysis you report.

## Prerequisites

- Chapter 06 of this module (dataset versioning, analysis, and governance).
- `dvc[s3]` (or any remote: `dvc[gs]`, `dvc[azure]`, `dvc[ssh]`, or local filesystem).
- `fiftyone`, `fiftyone-brain`, `torch`, `torchvision`, `open_clip_torch`, `faiss-cpu`.
- A small image dataset. Options: a 1000-image slice of COCO, a 500-image slice from exercise-01's labelling, a public dataset from [`fiftyone.zoo`](https://docs.voxel51.com/user_guide/dataset_zoo/index.html) (Quickstart, COCO-2017-validation, KITTI-tiny).
- A trained or pretrained model whose predictions you'll attach — a stock `yolov8n` or `fasterrcnn_resnet50_fpn` from torchvision is enough.

## Problem statement

### Part 1 — Initialise DVC and version the dataset

Create a repo structure:

```
cv-dataset-exercise/
├── .dvc/
├── .gitignore
├── data/
│   └── raw/             # tracked by DVC
├── scripts/
├── ontology.yaml
├── slice_definitions.yaml
├── datasheet.md         # starter — exercise-06 builds this out
├── dvc.yaml
├── params.yaml
└── README.md
```

- `dvc init`.
- Configure a remote. For local testing, `dvc remote add -d local /tmp/dvc-remote`; for cloud use S3 / GCS / Azure.
- Copy your sample dataset into `data/raw/` (images + annotations). `dvc add data/raw`. Commit the `.dvc` pointer file and `.gitignore` entry.
- `dvc push` to upload blobs.
- `git tag v0.1.0` and write a brief `changelog.md`.

### Part 2 — Define a DVC pipeline for the analysis

Author `dvc.yaml` with these stages:

1. **`ingest`** — convert / normalise raw annotations to COCO format if needed. Output: `data/prepared/`.
2. **`embed`** — compute CLIP (or DINOv2) embeddings for all images via FiftyOne Brain. Output: `artifacts/embeddings.pt`.
3. **`infer`** — run your model over the dataset and store predictions. Output: `artifacts/predictions.json`.
4. **`eval`** — run FiftyOne's per-slice evaluation (needs slice definitions from Part 3). Output: `artifacts/eval_results.json`.

`dvc repro` should run only stages whose inputs changed.

### Part 3 — Slice definitions (`slice_definitions.yaml`)

Author at least **5 slices**. Examples depending on the dataset:

- `all` — the full set.
- `small_objects` — bounding boxes with area < 32² px.
- `large_objects` — bounding boxes with area ≥ 96² px.
- `crowded_scenes` — images with ≥ 10 instances.
- `rare_class` — images containing at least one instance of your least-frequent class.

Each slice has: `description`, `filter` (ViewField-style or your own DSL), `metric` (which metric is tracked), and a `baseline_threshold`.

Example:

```yaml
version: 0.1.0
slices:
  all:
    description: "Full test slice."
    filter: ""
    metric: "mAP@0.5"
    baseline_threshold: 0.45
  small_objects:
    description: "Bounding boxes with area < 1024 px (COCO 'small')."
    filter: "ground_truth.detections[area] < 1024"
    metric: "recall@IoU=0.5"
    baseline_threshold: 0.30
  # ...
```

### Part 4 — FiftyOne exploration (`explore.py`)

Write a script that:

1. Loads the DVC-tracked dataset and the model predictions into a FiftyOne `Dataset`.
2. Attaches the embeddings as a sample field.
3. Runs `compute_visualization` (UMAP) on the embeddings.
4. Runs `compute_similarity` (FAISS index) so the UI supports "find similar".
5. Runs `compute_uniqueness` and `compute_mistakenness`.
6. Runs `dataset.evaluate_detections` with `eval_key="eval_v0_1_0"`.
7. For each slice in `slice_definitions.yaml`, prints the slice's mAP / recall / count.
8. Launches the FiftyOne app with the "high-mistakenness" view as the opening screen (`session.view = dataset.sort_by("mistakenness", reverse=True)`).

### Part 5 — Writeup (`report.md`, ≤ 2 pages)

Include:

1. A per-slice metric table (from Part 4 step 7).
2. Three screenshots:
   - The UMAP of the dataset, colour-coded by class.
   - The top-10 images by `mistakenness` — annotate which (if any) you suspect are mislabelled.
   - The top-10 duplicates / near-duplicates found via `compute_similarity` (query one image, find its K nearest).
3. **A ship / no-ship recommendation** on this dataset version — would you promote `v0.1.0` to production? Which slices are below their baseline threshold?
4. A paragraph on what you would do before `v0.2.0`: more labelling? delete near-duplicates? re-label the high-mistakenness items?

### Part 6 — Version a second time

Make a concrete change — delete 20 near-duplicates (or re-label 10 high-mistakenness items; both are fine) — then:

- Bump to `v0.2.0`.
- Update `changelog.md` with what changed.
- `dvc commit` (or re-`dvc add`), `dvc push`, `git tag v0.2.0`.
- Verify that `git checkout v0.1.0 && dvc pull` recovers the original blobs.

## Requirements

1. **A git repo** with DVC-tracked dataset, slice definitions, ontology (can be a stub), datasheet (stub for now; exercise-06 builds it out), and the four `dvc.yaml` stages.
2. **At least two DVC-tagged versions** (`v0.1.0` → `v0.2.0`) with a clear diff.
3. **`slice_definitions.yaml`** with ≥ 5 slices, each with description / filter / metric / threshold.
4. **`explore.py`** that produces the full FiftyOne analysis.
5. **`report.md`** with the per-slice table + three screenshots + ship recommendation.
6. **Reproducibility**: a fresh clone + `dvc pull` + `python explore.py` must reproduce everything.

## Starter guidance

- For the easiest path, start with `fo.zoo.load_zoo_dataset("quickstart")` and rebuild the directory layout from there. This gives you ~200 images with detections out of the box.
- The FiftyOne quickstart app walkthrough is [here](https://docs.voxel51.com/getting_started/install.html#quickstart). Essential 20 minutes of reading.
- DVC's [tutorial](https://dvc.org/doc/start) is the shortest path through the git-style workflow.
- Slice filter DSL is your choice: if you use ViewField expressions, document them in the file so a reader doesn't need to know FiftyOne to understand what the slice is.
- The "mistakenness" score is a proxy — it's high when predictions and labels disagree in the model-confident regime. Interpret the top items; don't take mistakenness as ground truth.
- For `compute_similarity`, FAISS CPU is fine at 1k scale. GPU matters at 100k+.
- Don't forget to `dvc remote modify` to pin a local path if you don't have cloud credentials — the exercise doesn't require cloud storage, just storage-backed DVC.

## Acceptance criteria

A reviewer can:

1. `git clone`, `dvc pull`, and see your data.
2. `python explore.py`, see the printed per-slice metrics match the report table.
3. Launch the FiftyOne app, navigate to the top-mistakenness view, and inspect the images.
4. See two DVC-tagged versions and read `changelog.md` for what changed.
5. Read the ship recommendation and understand what would need to change before promoting.

Self-check: in two sentences, explain *why* slice definitions are versioned with the dataset (not with the model) and *why* evaluating a new model against old slice definitions is the correct comparability move. If you cannot, re-read chapter 06's "Slices as a first-class concept" section.

## Stretch goals

- **cleanlab integration.** Use [`cleanlab`](https://github.com/cleanlab/cleanlab) alongside or instead of FiftyOne's `compute_mistakenness`. The confident-learning methodology ([Northcutt et al. 2021, arXiv:1911.00068](https://arxiv.org/abs/1911.00068)) is the research backbone. Compare the two mistakenness rankings; where they disagree is interesting.
- **Hugging Face Dataset Card.** Export your dataset to the [HF Hub schema](https://huggingface.co/docs/hub/datasets-cards) via a `README.md` with a dataset-card header. Easier to syndicate externally.
- **Croissant metadata.** Author a [Croissant JSON-LD](https://github.com/mlcommons/croissant) metadata file for the dataset. This is the emerging machine-readable datasheet.
- **Cross-version diff view.** Write a script that compares `v0.1.0` and `v0.2.0` — which images were added / removed, which labels changed. FiftyOne supports this via two side-by-side `Dataset` objects and set operations on filepath.
- **Per-slice embedding-space view.** For each slice, project only the slice's embeddings and look for sub-clusters. Rare-class slices often reveal multi-modality (e.g., "bicycle" splits into road-bike / mountain-bike / cargo-bike sub-modes).
- **Hook into the AL loop.** Pipe exercise-02's BALD / CORESET scores as sample fields into FiftyOne and open a "top-100 by acquisition score" view. The dataset-analysis plane and the AL loop are the same object.
- **Pluggable remote.** Configure DVC with two remotes (local + an S3-compatible like MinIO running locally via Docker). Test fallback.
