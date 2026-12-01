# exercise-01: Ship an INT8-and-INT4 Quantization Recipe for a CV Portfolio

**Estimated effort:** 3 hours.

## Objective

Author a **quantization recipe** for a three-model CV portfolio: a detector (YOLOv8-m or RT-DETR), a classifier backbone (ResNet-50 or ViT-B/16), and a VLM (LLaVA-1.6 or Qwen2-VL-2B). Run the quantization ladder from [chapter 02](../02-quantization-fp16-int8-int4.md) — FP16 → int8 PTQ (dynamic + static) → int8 QAT (sketch; do not execute a full QAT run) → int4 (VLM only, GPTQ or AWQ). Report accuracy / latency / memory per rung with bootstrap CIs and per-slice tables, and defend the recipe choice per model.

This exercise exercises chapter 02 (the quantization ladder) and chapter 04 (the ONNX export contract that carries the Q/DQ nodes).

## Prerequisites

- Chapter 02 (quantization) and chapter 04 (ONNX) of this module.
- The [mod-108 exercise-01](../../mod-108-cv-evaluation-robustness-and-safety/exercises/exercise-01-cv-eval-plan-mAP-hota-fid-mmmu.md) evaluation plan or a reasonable equivalent — the quantization report sits inside that plan's uncertainty / slice discipline.
- `torchao` or `torch.ao.quantization` installed; [`nvidia-modelopt`](https://github.com/NVIDIA/TensorRT-Model-Optimizer) *or* [Intel NNCF](https://github.com/openvinotoolkit/nncf) installed (pick one as your reference toolkit).
- [`AutoAWQ`](https://github.com/casper-hansen/AutoAWQ) *or* [`AutoGPTQ`](https://github.com/AutoGPTQ/AutoGPTQ) for the VLM path.
- A GPU for calibration (A10G / A100 / 4090-class is enough for int8 PTQ; AWQ / GPTQ on a 2B-parameter VLM also fits).
- A calibration dataset and an evaluation dataset — COCO val2017 for detection, ImageNet val for classification, MMMU-val + POPE for the VLM. Pin the versions.

## Problem statement

### Part 1 — pick the portfolio

Pin, as a YAML, the three models + three evaluation datasets + three toolkit versions:

```yaml
# portfolio.yaml
detector:
  model: yolov8m
  framework: ultralytics
  weights_uri: <pin SHA>
  eval_dataset: coco_val2017
classifier:
  model: resnet50_v1_5
  framework: torchvision
  weights_uri: <pin SHA>
  eval_dataset: imagenet_val
vlm:
  model: llava-v1.6-mistral-7b
  framework: hf_transformers
  weights_uri: <pin SHA>
  eval_dataset: mmmu_val + pope_random
toolkits:
  quantization: torchao==0.5 + nvidia-modelopt==0.19   # pick your versions
  awq: autoawq==0.2.6
tooling_gpu: a10g / a100 / 4090
calibration_datasets:
  detector: 1024 images stratified across coco val slices (day/night/crowded/isolated)
  classifier: 1024 images stratified across imagenet val
  vlm: 256 multimodal sequences from MMMU-train (disjoint from val)
```

### Part 2 — run the ladder, three models deep

For each model, run **as many rungs as the model needs** until the accuracy budget is met OR exhausted:

1. **FP32 baseline.** Export to ONNX. Run eval. This is the number every downstream number is referenced against.
2. **FP16.** Cast the model; re-eval. For most CV backbones, expect <0.3 point loss on the primary metric.
3. **INT8 PTQ dynamic** (where the toolkit supports it — classifier and detector; typically not the standard path for VLM). Re-eval.
4. **INT8 PTQ static** using the calibration-set discipline from chapter 02. Re-eval.
5. **INT8 QAT (sketch)**. Write the QAT training recipe (loss weights, number of epochs ≤ 5% of pretraining budget, data mix, calibration — see [chapter 02](../02-quantization-fp16-int8-int4.md)). You are **not** executing the full QAT run — that is a multi-GPU multi-day job on the training-pipeline peer's platform. Sketch what you *would* file to that peer: config YAML, data pointer, target metric.
6. **INT4 (VLM only).** Run AWQ **or** GPTQ (not both; pick one per-model). Re-eval on MMMU-val + POPE.
7. **Mixed precision (classifier or detector, if int8 was out of budget).** Keep stem + head in FP16; int8 the rest. Re-eval.

### Part 3 — authoring the report

The deliverable is a single `quantization_report.md` with:

#### Section 1 — portfolio summary

Reproduce `portfolio.yaml` and version-pin table.

#### Section 2 — per-model table

For each model, a table like:

```markdown
| Rung | Precision | Memory (MB) | Latency p50 / p95 (ms) | Primary metric | Delta vs FP32 | Bootstrap 95% CI |
|---|---|---|---|---|---|---|
| 0 | FP32 | 98 | 12.1 / 14.0 | COCO mAP = 0.432 | 0.000 | [0.427, 0.437] |
| 1 | FP16 | 49 | 8.5 / 9.8 | 0.430 | -0.002 | [0.425, 0.435] |
| 2 | INT8 PTQ dyn | 25 | 7.8 / 9.0 | 0.421 | -0.011 | [0.416, 0.426] |
| 2' | INT8 PTQ static | 25 | 7.4 / 8.6 | 0.427 | -0.005 | [0.422, 0.432] |
| 2'' | INT8 mixed | 30 | 7.6 / 8.8 | 0.429 | -0.003 | [0.424, 0.434] |
| 3 | INT8 QAT (sketch) | 25 | 7.4 / 8.6 | TBD | TBD | TBD |
```

Latency reported on one named SKU (your dev GPU is fine) at one named batch size and resolution — with warm-up discipline from chapter 04.

#### Section 3 — per-slice table (required for the detector; expected for the classifier where slices are defined)

For the detector, the per-slice decomposition at the chosen final rung:

```markdown
| Slice | FP32 mAP | INT8-PTQ-static mAP | Delta |
|---|---|---|---|
| all | 0.432 | 0.427 | -0.005 |
| small_objects (area < 1024) | 0.189 | 0.172 | -0.017 |
| night | 0.388 | 0.381 | -0.007 |
| crowded (density > 10 per image) | 0.401 | 0.390 | -0.011 |
```

Catching "small_objects / crowded / long-tail" collapse hidden by stable aggregate is the discipline the per-slice table enforces.

#### Section 4 — defended recipe, per model

For each model, one page:

- The chosen rung ("we ship at INT8 PTQ static mixed-precision" or "we ship at INT4 AWQ").
- Why: accuracy within budget, latency meets SLA, memory meets deployment constraint.
- What was tried and rejected, with the numbers that justified the rejection.
- Failure cases observed and addressed (a slice that collapsed; a class that regressed).
- Explicit pointer to the calibration-set version + Datasheet.

#### Section 5 — the shipping recipe YAML, per model

Produce the `recipes/<model>-int8.yaml` (or `-int4.yaml`) shown in [chapter 02](../02-quantization-fp16-int8-int4.md) and [chapter 04](../04-onnx-and-onnxruntime.md). Pin everything: checkpoint SHA, toolkit version, calibration-set hash, target hardware. These YAMLs are what a deployment gate reads.

## Requirements

1. **Three models** at a minimum: detector, classifier, VLM.
2. **At least four rungs** traversed per model (classifier: FP32 → FP16 → INT8-dyn → INT8-static; detector: same + mixed-precision; VLM: FP16 → INT8 or INT4 PTQ → INT4 AWQ/GPTQ).
3. **Latency numbers** with explicit SKU, batch size, resolution, p50/p95/p99 after warm-up.
4. **Bootstrap CIs** on every accuracy number — reuse `scipy.stats.bootstrap` via the [mod-108](../../mod-108-cv-evaluation-robustness-and-safety/) discipline.
5. **Per-slice table** on the detector at the chosen final rung; per-class on the classifier for the top-5 worst-regressing classes.
6. **Calibration-set discipline**: the calibration set is stratified across deployment slices, disjoint from eval, versioned, and hashed. The report cites the hash.
7. **Recipe YAML per model**, pinned.
8. **Honest rejects**: at least one rung must be reported as "rejected because <measured reason>". A report with everything green is a report with a hidden bug.
9. **Explicit pass / fail bar** per model, applied to the chosen rung; the bar comes from [mod-108 exercise-01](../../mod-108-cv-evaluation-robustness-and-safety/exercises/exercise-01-cv-eval-plan-mAP-hota-fid-mmmu.md) style numbers you set in advance.

## Starter guidance

- **Start with the detector**: it is the richest model to analyse and the one where slice tables matter most. The ~1000-image calibration-set discipline is well-tested here.
- **For the VLM**, the memory numbers are the headline — AWQ-4bit on LLaVA-1.6-7B drops the weights from ~14 GB (FP16) to ~4 GB. POPE and MMMU are the accuracy arbiters; ignore MMMU-Pro for this exercise unless your compute budget allows.
- **For the sketched QAT recipe**, read [chapter 02](../02-quantization-fp16-int8-int4.md) section "Dynamic vs static vs QAT" carefully. The sketch is a YAML + a 1-paragraph justification; you are not training.
- **The latency protocol** is in [chapter 04](../04-onnx-and-onnxruntime.md). Warm-up for 50 calls; measure for 1000; lock threads and precision; report at a named batch size.
- **Your eval set is your eval set**. If the detector is YOLOv8-m on COCO val, the slice tables need meaningful slices (small / crowded / day / night) that your eval tooling computes. If your eval tooling does not have those slices, author them before running the sweep — a report without slices is not launch-ready.
- **For the VLM**, use the [`lmms-eval`](https://github.com/EvolvingLMMs-Lab/lmms-eval) or [`VLMEvalKit`](https://github.com/open-compass/VLMEvalKit) harness from [mod-108 exercise-01](../../mod-108-cv-evaluation-robustness-and-safety/exercises/exercise-01-cv-eval-plan-mAP-hota-fid-mmmu.md). Do not roll your own.
- **Do not transport scales across toolkits.** A `torchao`-calibrated model does not have the same scales as an NNCF-calibrated one; if you want to serve on OpenVINO later (exercise-06), re-calibrate.

## Acceptance criteria

A reviewer can:

1. Read section 2 and find, per model, the latency / accuracy / memory table with at least four rungs and bootstrap CIs on every accuracy number.
2. Read section 3 (per-slice) and spot any long-tail collapse — or confirm its absence against the pass / fail bar.
3. Read section 4 and understand the chosen rung and *why* each rejected rung was rejected, with cited numbers.
4. Open `recipes/yolov8m-int8.yaml` and trace every quantity to a version-pinned source.
5. Find the rejected-rung entries and verify they are real rejections, not performative ones.

Self-check: hand `recipes/yolov8m-int8.yaml` and the calibration-set pointer to a colleague and ask them to reproduce the compressed model. If they come back with questions about calibration-set sampling or scales, revise.

## Stretch goals

- **Run the full QAT** for the detector (not the sketch). Requires the training-pipeline-engineer peer's platform; coordinate.
- **Cross-toolkit calibration delta** for one model: run int8 PTQ static with `torchao` and with NNCF (same calibration set, same model) and document the per-slice delta between them. It is usually non-zero and the explanation is instructive.
- **SmoothQuant W8A8** on the VLM instead of weight-only AWQ. Report how the chart-QA / document-QA slices from MMMU behave under full activation quantization.
- **Add FP8** for the detector on an H100 if you have one, via TensorRT Model Optimizer. Compare to INT8 PTQ static.
- **Add energy numbers** on a Jetson Orin Nano (if accessible) at the detector's chosen rung — mJ per inference under thermal steady state.
- **Red-team review**: hand the report to a colleague playing an adversarial reviewer. Ask them to find a pass / fail entry they could meet while shipping a worse model. Document the exploits; tighten the bars.
