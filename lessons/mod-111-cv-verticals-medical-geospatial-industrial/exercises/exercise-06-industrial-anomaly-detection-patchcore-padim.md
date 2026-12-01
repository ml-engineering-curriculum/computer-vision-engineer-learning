# exercise-06: Industrial Anomaly Detection — PatchCore / PaDiM / Reverse Distillation

**Estimated effort:** 3 hours.

## Objective

Stand up a **working industrial anomaly-detection pipeline** on [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) using the [Anomalib](https://github.com/openvinotoolkit/anomalib) library, train and compare at least three methods ([PaDiM](https://arxiv.org/abs/2011.08785), [PatchCore](https://arxiv.org/abs/2106.08265), [Reverse Distillation](https://arxiv.org/abs/2201.10703)), report per-category + per-anomaly-type numbers with CIs, sketch the operator-in-the-loop UX, and defend a choice of method + operating point for a hypothetical production line. The deliverable is a working Anomalib configuration + an eval report + an operator-loop design note. The exercise exercises chapter 06.

## Prerequisites

- Chapters 01 + 06 of this module.
- [Anomalib](https://github.com/openvinotoolkit/anomalib) installed (`pip install anomalib`), with PyTorch Lightning + a GPU (≥8 GB VRAM is sufficient for MVTec AD).
- [MVTec AD dataset](https://www.mvtec.com/company/research/datasets/mvtec-ad) downloaded; licence is non-commercial research only (acceptable for this exercise). ~5 GB.
- Mod-108 chapter 04 (uncertainty + CIs) and chapter 05 (corruption robustness).
- Optional: [MVTec LOCO AD](https://www.mvtec.com/company/research/datasets/mvtec-loco) + [VisA](https://github.com/amazon-science/spot-diff) for stretch goals.

## Problem statement

### Part 1 — pin the production scenario

Before training, pin the scenario:

- **Product**: pick one MVTec AD category that corresponds to a plausible production line (e.g., "bottle" for a bottling line, "metal_nut" for a hardware line, "transistor" for electronics, "cable" for a wiring line, "capsule" for pharma).
- **Line speed**: parts per minute at the inspection station (make up a plausible number: 60 parts/min for a bottle line, 300 parts/min for electronics).
- **Operator attention budget**: alerts per hour per operator (e.g., 10 alerts/hour) — a direct function of how many operators will review the line's outputs.
- **Cost of false positive**: a stopped line + wasted part, in rough dollars.
- **Cost of false negative**: a shipped defect, in rough dollars + reputation / recall cost.
- **Deployment compute**: edge (Jetson / Industrial PC / OpenVINO on a CPU) vs cloud batch.

Produce `01_scenario.md` with the above. This frames every operating-point decision downstream.

### Part 2 — train three methods

Using Anomalib's standard configs, train **three methods** on your chosen category:

- **PaDiM** with `wide_resnet50_2` or `resnet18` backbone.
- **PatchCore** with `wide_resnet50_2` backbone, default coreset ratio.
- **Reverse Distillation** or **EfficientAD** (either qualifies for the third slot).

Each model trains in minutes on MVTec AD (no gradient-based SGD for PaDiM / PatchCore; RD trains with SGD but on a tiny dataset).

Produce `02_training.md` describing:

- Backbone + layer selection per method.
- Training time + VRAM.
- Any hyperparameter choices you made + why.

### Part 3 — eval report

Produce `03_eval_report.md` with:

- **Image-level AUROC** per method with bootstrap 95% CIs ([mod-108 chapter 04](../../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md)).
- **Pixel-level AUROC** per method.
- **PRO (Per-Region Overlap)** per method.
- **F1max** per method + the threshold that achieves it.
- **FPR @ TPR=0.95** per method — the operationally-meaningful "how many false alerts to catch 95% of defects".
- **Per-anomaly-type breakdown** — MVTec AD annotates per-defect-type in some categories (scratches, cracks, contamination, etc.); report per-type where supported.
- **Precision-recall curves** per method (plot).
- **Anomaly heatmap visualisation** — 3-5 example images per method with the anomaly heatmap overlay.

### Part 4 — operating-point choice

Produce `04_operating_point.md`:

- The per-model precision-recall curve.
- Map the operator attention budget from Part 1 into an operating point: at what per-image anomaly-score threshold does the system emit alerts at a rate matching the operator's budget? What recall does that produce?
- The **cost-weighted decision**: given your Part-1 costs, which operating point minimises expected cost?
- Which method you would ship, at which operating point, and why.

### Part 5 — robustness check

Pre-register at least 3 corruption modes relevant to a factory floor:

- Lighting change (daylight shift through a skylight — simulate with brightness ±20%).
- Dust / smudge on the camera lens — simulate with Gaussian blur or a semi-transparent overlay.
- Camera-position drift — simulate with a small translation + rotation.

For your chosen method, report:

- Image-level AUROC per corruption.
- Pixel-level AUROC per corruption.
- Visual examples of failure.

Produce `05_robustness.md`.

### Part 6 — operator-in-the-loop UX sketch

Produce `06_operator_loop.md`:

- Alert payload design: what fields does an alert carry? (Image URL, heatmap URL, anomaly score, timestamp, line position, previous-N-parts context, model version, confidence.)
- Operator UI sketch (a drawing or wireframe is fine): layout, decision affordances (accept / reject / escalate + reason code), context display.
- Feedback loop design: how do confirmed / rejected alerts flow back into the training set? What de-identification / retention policy applies?
- Alert-fatigue mitigation: how is the operator's attention budget monitored + the threshold auto-adjusted if alert rate drifts above the SLO?
- Human-oversight note: for a safety-critical defect (e.g., pharma capsule defect), should action be auto-executed (part rejected) or require operator confirmation?

### Part 7 — deployment artefact

Export your chosen model to ONNX (Anomalib supports this directly) + verify it runs through [ONNX Runtime](https://onnxruntime.ai/) and (if applicable) [OpenVINO](https://docs.openvino.ai/) or [TensorRT](https://developer.nvidia.com/tensorrt). Produce `07_deployment.md`:

- Export command + the ONNX graph summary.
- Inference latency on your target compute (notebook GPU or CPU is fine for the exercise; document it).
- Accuracy delta vs the PyTorch model — PaDiM / PatchCore are mostly non-trainable, so the delta should be zero or near-zero; RD may have a small delta.
- SBOM: model artefact + Anomalib version + PyTorch version + ONNX Runtime version.

### Part 8 — the hand-off

Produce `00_index.md` at the root:

```
# MVTec AD Anomaly Detection — <Category>
# Scenario: <pinned production line>
# Chosen method: <method>
# Operating point: <score threshold> → <recall> at <FPR>
# Authored by: CV engineering, <name>, <date>

01_scenario.md                 Line speed + attention budget + costs
02_training.md                 Three methods trained
03_eval_report.md              Per-method + per-defect-type numbers
04_operating_point.md          Threshold + cost-weighted decision
05_robustness.md               Corruption tests
06_operator_loop.md            Operator UX + feedback loop
07_deployment.md               ONNX export + target-compute latency
```

## Requirements

1. **Pinned production scenario** with line speed + attention budget + costs.
2. **Three methods trained** on the same MVTec AD category with Anomalib configs committed.
3. **Full eval report** with image + pixel AUROC + PRO + F1max + FPR@TPR=0.95 + per-defect-type breakdown + bootstrap CIs.
4. **Operating-point decision** derived from the operator attention budget + cost structure.
5. **Robustness report** with ≥3 corruption modes + per-mode AUROC.
6. **Operator-loop UX sketch** covering alert payload + UI + feedback + fatigue-mitigation + oversight.
7. **Deployment artefact** exported to ONNX + latency on target compute.
8. **Hand-off index**.
9. **Reproducibility**: Anomalib version, MVTec AD version, commit SHA, configs committed.

## Starter guidance

- **Anomalib's standard configs just work**. Start with the stock `padim`, `patchcore`, and `reverse_distillation` configs; only tune after the baseline runs.
- **MVTec AD is small**. A category is ~200–400 training images, hundreds of test images. Runs are minutes, not hours.
- **PatchCore usually wins on MVTec AD**. If your PaDiM beats PatchCore, something is off; investigate.
- **FPR@TPR=0.95 is the number that matters** for a production operator-loop scenario — it tells you "to catch 95% of defects, how many false alerts will the operator wade through". The headline AUROC is a partial view.
- **Per-defect-type matters**: a method with 0.99 image AUROC that fails on one specific defect type can be worse operationally than a 0.95 method that is uniform.
- **MVTec AD does not represent all real-world factory conditions**. The dataset is clean + well-lit + well-framed. Real production data has camera drift, lighting change, dust, misalignment. The Part-5 robustness check is a cheap proxy for this; the production reality is harder.
- **Operator attention budget drives threshold, not AUROC**. The AUROC is the capability; the operating point is the deployment decision; the operator-loop UX is the shipping artefact.
- **Anomalib exports to OpenVINO natively** — if your target is a CPU on an industrial PC, OpenVINO is the deployment format, and the mod-109 chapter 06 workflow applies.

## Acceptance criteria

A reviewer can:

1. Clone the repo, follow `README.md`, train PatchCore on your chosen category in <15 minutes.
2. Read `03_eval_report.md` and recover the per-method top-line AUROC + CIs.
3. Read `04_operating_point.md` and understand which operating point ships + why, grounded in the Part-1 scenario.
4. Read `06_operator_loop.md` and understand how an operator would use this system day-to-day.
5. Load the ONNX model + run inference with ONNX Runtime using the commands in `07_deployment.md`.

Self-check: hand `04_operating_point.md` to a colleague and ask: "if 1% of parts are defective and the line runs at 60 ppm, how many false alerts will the operator see per hour at the chosen operating point?" They should be able to compute from your document.

## Stretch goals

- **MVTec LOCO AD** — add one LOCO category; LOCO adds **logical anomalies** that PatchCore struggles with more than the standard "sensorial" anomalies. Report the gap.
- **VisA** — run the same recipe on VisA; is your chosen method robust across datasets?
- **Combine with SAM / SAMGEO patterns** for the alert UI — SAM-refined masks on the anomaly region are a nice UX upgrade.
- **Multi-camera setup** — if you have a second category that could be a different angle on the same part, demonstrate the ensemble.
- **Cross-category generalisation** — train on category A, evaluate on category B; how bad is it? (It's bad; MVTec AD anomaly models are category-specific by design.)
- **Full EU AI Act mapping** for the hypothetical product: is "industrial defect detection" high-risk? Which article applies? (Usually not Annex III — but trace the analysis.)
- **Hand-review by an adversarial peer** — "find the operating point that would be most dangerous to actually deploy." Log; tighten.
