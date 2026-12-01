# exercise-02: ImageNet-C Corruption Robustness Sweep

**Estimated effort:** 2.5 hours.

## Objective

Run the **ImageNet-C protocol** against a classifier or detector, compute the normalised mean Corruption Error (mCE) and relative mCE, and ship a one-page corruption-robustness report. The exercise targets chapter 05: common-corruption robustness as a first-class ship-gate. By the end you should have intuition for how each corruption type punishes each model and should have the per-corruption × severity table that goes into appendix B of the model card (chapter 08).

The deliverable is a Python script that runs the sweep, a CSV of per-corruption × severity results, and a one-page markdown report. A reviewer should read the report and know **(a)** which corruption type most degrades the model, **(b)** whether the degradation exceeds the project's robustness bar, and **(c)** what action the OOD flag would take in the worst-corruption regime.

## Prerequisites

- Chapter 05 of this module.
- A **model to evaluate** — options:
  - Classifier: a timm model (`timm.create_model("resnet50.a1_in1k", pretrained=True)` is a one-liner); any of the RobustBench model zoo entries works too.
  - Detector: a YOLOv8 / Ultralytics pretrained checkpoint or a Faster R-CNN from torchvision.
- A **test set** — options:
  - For classifier: ImageNet-val (requires ImageNet access); CIFAR-100 if ImageNet is not accessible.
  - For detector: COCO val2017 (or a subset — 500 images is enough for a classroom sweep).
- `imagecorruptions` or `robustbench` installed.
- GPU strongly recommended (CPU-only is possible but ~10× slower; budget accordingly).

## Problem statement

### Part 1 — the sweep script (`sweep.py`)

Author a Python script that:

1. **Loads the model** at a pinned SHA.
2. **Loads the clean test set** and computes the clean metric (top-1 top-5 for classification, mAP for detection).
3. **For each corruption** in the 15-corruption set (`gaussian_noise`, `shot_noise`, `impulse_noise`, `defocus_blur`, `glass_blur`, `motion_blur`, `zoom_blur`, `snow`, `frost`, `fog`, `brightness`, `contrast`, `elastic_transform`, `pixelate`, `jpeg_compression`) × 5 severities, apply the corruption to the test images, re-evaluate, and record the metric.
4. **Normalise to AlexNet CE** using the published baseline table (see [`robustbench` source](https://github.com/RobustBench/robustbench/blob/master/robustbench/model_zoo/) or the [Hendrycks ImageNet-C repo](https://github.com/hendrycks/robustness)).
5. **Compute mCE and relative mCE** per the Hendrycks & Dietterich (2019) formulas (chapter 05).
6. **Emit a CSV** with rows `(corruption, severity, metric_clean, metric_corrupted, CE, relative_CE)` and one summary-row `(all, mCE, relative_mCE)`.

A minimal invocation pattern (for a classifier):

```python
from imagecorruptions import corrupt, get_corruption_names
# apply corruption to image, re-run model, collect top-1
```

For a detector, apply the corruption to the test-set images while keeping the annotations unchanged, then run the COCO evaluator.

### Part 2 — the report (`robustness_report.md`)

Author a one-page report:

1. **Portfolio summary** — model name + SHA, test set + version, clean metric with CI, library versions (`imagecorruptions`, `pycocotools`, `timm`).
2. **mCE headline** — overall mCE and relative mCE, with baseline context.
3. **Per-corruption table** — the 15-row table from the sweep.
4. **Worst-corruption analysis** — which corruption is worst at severity 5? One paragraph of qualitative discussion. If it is `motion_blur`, your product sees motion blur in the field; if it is `fog`, your product sees fog in the field. Tie to deployment-distribution expectations.
5. **Suggested action** — one of:
   - "Within robustness bar; ship."
   - "Above bar on `<corruption>` at severity ≥ 4; recommend augmentation-policy update."
   - "Fails on `<corruption>` at severity ≥ 2; recommend adversarial training / recipe change."
6. **OOD-flag crosscheck** — if your model has an OOD head (or you can bolt on a simple energy-score detector), report the TPR on severity-5 corrupted inputs at the 1% FPR threshold. Do the corrupted inputs flag at a useful rate?

### Part 3 — the visual

A single figure: **metric vs severity**, one line per corruption. A glance at this plot shows which corruptions degrade gracefully and which cliff-drop.

Save as `metric_vs_severity.png`, reference in the report.

## Requirements

1. **`sweep.py`** that runs the sweep end-to-end; idempotent; writes to `results.csv`.
2. **`results.csv`** with 15 × 5 rows + summary row.
3. **`robustness_report.md`** per Part 2.
4. **`metric_vs_severity.png`** per Part 3.
5. **Explicit AlexNet-normalisation**. Use the published baseline from the Hendrycks repo or `robustbench`; cite the SHA.
6. **Reproducibility hooks**: pinned seeds, pinned library SHAs, pinned model weights URI. If a reviewer re-runs the script, they should get the same numbers.
7. **Latency note**: time per corruption × severity, and total wall-clock. Robustness sweeps are expensive; knowing the budget matters.

## Starter guidance

- **If using a classifier + timm**, the inner loop is:
  ```python
  for corruption in get_corruption_names():
      for severity in range(1, 6):
          preds = []
          for img, label in val_loader:
              corrupted = corrupt(img.numpy(), corruption_name=corruption, severity=severity)
              # convert to tensor, normalise, model.forward, argmax
              preds.append(...)
          err = 1 - (np.array(preds) == labels).mean()
  ```
- **If using a detector**, the extra step is to re-run `pycocotools.COCOeval` after corrupting the images and keep the annotations fixed.
- For **ImageNet access**, you can also use the [`imagenet-c` distribution on Zenodo](https://zenodo.org/records/2235448) directly; for ImageNet-val you can substitute [`ImageNet-Sketch`](https://github.com/HaohanWang/ImageNet-Sketch), [`ImageNet-A`](https://github.com/hendrycks/natural-adv-examples), or [`ImageNette`](https://github.com/fastai/imagenette) if you only need the methodology.
- The AlexNet baseline table for CE normalisation is small; copy it from the Hendrycks repo and version it in your script. Do not compute AlexNet CE yourself.
- Keep the first run cheap. 100 images × 15 corruptions × 5 severities = 7500 evaluations; with a small model that's a few minutes on a modern GPU. Scale up once the loop is correct.
- Document any deviations from the canonical protocol (e.g., smaller test set, different backbone) in the report's "known limitations" section.

## Acceptance criteria

A reviewer can:

1. Clone the repo, pip-install, and run `python sweep.py` to reproduce `results.csv`.
2. Read `robustness_report.md` and identify the worst-corruption-at-severity-5 within 30 seconds.
3. Verify from the report that the mCE is computed with AlexNet normalisation (not raw error).
4. See the `metric_vs_severity.png` plot and spot which corruption family (noise / blur / weather / digital) is most damaging.
5. Find the OOD-flag crosscheck and know whether the fallback would trigger on severity-5 inputs.

Self-check: pick one corruption at severity 5 and open 3 of its corrupted images. If a human can still classify them easily and your model cannot, write that down — it is a model-generalisation gap, not an ambiguous-input gap, and that gap is exactly what the report exists to flag.

## Stretch goals

- **Extend to ImageNet-A and ImageNet-R**. Add two rows to the report for natural-adversarial and rendition-style robustness. Natural shifts punish differently than synthetic corruptions.
- **Extend to a detection-specific corruption set** — the COCO-C convention from [Michaelis et al. 2019](https://arxiv.org/abs/1907.07484). Apply the 15 corruptions to COCO val2017 images; compute `mAP-C` and relative `mAP-C`.
- **Cross-model comparison** — run the sweep against three models (e.g., `resnet50.a1_in1k`, `convnext_tiny.fb_in22k_ft_in1k_384`, `vit_small_patch14_dinov2.lvd142m`). Report the mCE / relative-mCE ladder. DINOv2 is well-known to be more robust than vanilla ResNet; measure it.
- **Train a lightweight OOD detector** — energy-score on the logits is a one-liner. Compute the ROC between clean and sev-5-corrupted inputs; report AUROC.
- **Robustness-under-compression preview** — int8-quantise the model (via `torchao` / `onnxruntime` / `openvino`), re-run the sweep, compare mCE. This is the hook into [mod-109](../mod-109-cv-model-compression-and-edge-deployment/).
- **Benjamini-Hochberg correction** on the per-corruption significance tests. Which corruptions' clean-vs-corrupted gaps are significant after FDR control?
- **Automate the report** — write a template that reads `results.csv` and produces `robustness_report.md` with no manual steps.
