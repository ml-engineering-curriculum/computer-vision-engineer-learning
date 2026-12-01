# Quantization — FP16 / BF16 / int8 / int4 with torchao, NNCF, and TensorRT

## Why this matters

Quantization is the single largest compression lever in CV. Dropping from FP32 to FP16 halves the memory footprint and the memory bandwidth — and on any GPU with tensor cores, it also changes the compute path to the one the chip was designed for. Dropping to BF16 keeps the FP32 exponent range and buys the same bandwidth win. Dropping to int8 PTQ typically gets another 2× on memory and 2–4× on throughput on CPUs with VNNI / AMX, on NPUs, and on NVIDIA Ampere+ tensor cores. Dropping to int4 (with GPTQ / AWQ / SmoothQuant) is the only way a 30B-parameter VLM fits in on-device VRAM on a Jetson AGX Orin or a Snapdragon XR headset. These are not marginal wins; they are the difference between "model ships" and "model does not ship."

The craft is that every quantization step costs some accuracy, and the amount it costs is **model-specific**, **task-specific**, and **calibration-set-specific**. A YOLO detector may lose 0.5 mAP to int8 PTQ; a Swin-based segmenter may lose 2.0 mIoU; a VLM's chart-QA head may collapse entirely while the rest survives. The staff-altitude practice is to run the ladder (FP32 → FP16/BF16 → int8 PTQ → int8 QAT → int4 with the LLM-grade techniques for VLMs) with a measured accuracy–latency–memory curve at every step, and to stop at the shallowest point on the ladder that meets the product's bar.

## The quantization ladder

For every CV model this role ships, the ladder is run in order and stops at the first rung that meets the SLA:

| Rung | Precision | Where it wins | Where it fails |
|---|---|---|---|
| 0 | FP32 | Always correct; baseline for every compression | Twice the memory, half the bandwidth of FP16 |
| 1 | FP16 | Tensor-core GPUs (Volta+), Jetson, Core ML / MLX | Overflow risk in training; range narrower than FP32 (±65 504) |
| 1' | BF16 | Hopper / Ampere+ with BF16 units; keeps FP32 exponent range | Not supported on pre-Ampere NVIDIA; ONNX Runtime support varies by EP |
| 2 | int8 PTQ dynamic | CPUs; MatMul-dominated models; easiest to ship | Activations quantized at runtime — some latency cost; less accurate than static |
| 2' | int8 PTQ static | CPU / NPU / Tensor-core; cheaper inference than dynamic | Requires calibration dataset; can tank accuracy on outlier-heavy tensors |
| 3 | int8 QAT | Models where PTQ accuracy cliff is unacceptable | Requires training infra + data + compute |
| 4 | int4 (GPTQ / AWQ) | LLM/VLM weights that would otherwise exceed VRAM | Weight-only (activations stay higher-precision); kernel support uneven |
| 4' | SmoothQuant W8A8 | VLM where int4 is too aggressive but int8 activations have bad outliers | Still quantizes activations; needs scale-migration calibration |

Rules of thumb for which rung a CV model lands on:

- **Classification backbones (ResNet-50, EfficientNet, ViT-B/16, Swin-T)**: FP16 is free; int8 PTQ static with 500–1000 calibration images is almost always within 0.5 top-1 of baseline. Rung 2'.
- **Detection / instance seg (YOLOv8-m, RT-DETR, Mask R-CNN)**: FP16 is free. INT8 PTQ static often costs 0.5–1.5 mAP on COCO val; QAT recovers most of it. [NVIDIA has published consistent results at this rung.](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html) Rung 2' → 3.
- **Panoptic / dense segmentation (Mask2Former, SAM)**: more sensitive — small-region and boundary metrics suffer first. Often requires QAT or partial-precision (keep attention MHA in FP16, int8 the FFN). Rung 3.
- **Diffusion UNet / DiT**: FP16 / BF16 is standard. int8 PTQ is active research ([SmoothQuant](https://arxiv.org/abs/2211.10438) adapted, [Q-Diffusion (Li et al., ICCV 2023, arXiv:2302.04304)](https://arxiv.org/abs/2302.04304), [PTQ4DM](https://arxiv.org/abs/2211.02048)). Few-step distillation from chapter 03 usually gets you more than quantization at this rung.
- **VLMs (LLaVA, Qwen2-VL, InternVL)**: the LLM side is int4 weight-only (GPTQ / AWQ) in practice. The vision tower is often FP16. SmoothQuant unlocks W8A8 for the full model when activations have outliers. Rung 4 / 4'.

The whole ladder is run on the eval set from [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) with bootstrap CIs, per-slice tables, and the pass / fail rubric from [mod-108 exercise-01](../mod-108-cv-evaluation-robustness-and-safety/exercises/exercise-01-cv-eval-plan-mAP-hota-fid-mmmu.md) applied to the compressed model — not the uncompressed one.

## The toolkits and what each is for

### torchao — PyTorch-native quantization and sparsity

[`torchao`](https://github.com/pytorch/ao) is the PyTorch-foundation-blessed compression stack: int8 / int4 / float8 weight-only and dynamic quantization, QAT, sparsity, and low-bit optimizers, delivered as PyTorch module transforms (`quantize_(model, config)`). The win over the older `torch.ao.quantization` path is that `torchao` composes with `torch.compile` and ships integrations for common CV models.

For a classification backbone, the standard shape is:

```python
# Illustrative — consult torchao's current API in the repo.
import torch
from torchao.quantization import quantize_, Int8WeightOnlyConfig, Int8DynamicActivationInt8WeightConfig

model = load_resnet50_fp32()
model = model.cuda().eval()

# int8 weight-only — cheapest; good first try
quantize_(model, Int8WeightOnlyConfig())

# int8 dynamic activations + int8 weights — closer to full int8 PTQ
# (use static calibration-based paths when your target hardware prefers static)
quantize_(model, Int8DynamicActivationInt8WeightConfig())

compiled = torch.compile(model, mode="max-autotune")
```

For QAT, `torchao` provides `Int8DynActInt4WeightQATQuantizer` and companion APIs that insert fake-quant nodes during training and then convert on export. The training loop is otherwise unchanged; the pipeline-engineering peer operates the FSDP / mixed-precision machinery that wraps it.

Use `torchao` when:
- You stay in PyTorch all the way to export (export to ONNX or ExecuTorch after).
- You want a single code path across int8 / int4 / FP8 that composes with `torch.compile`.
- You are willing to adopt a library under active development (API surfaces move faster than `torch.ao.quantization` did).

### Intel NNCF — OpenVINO-aligned compression

[Intel NNCF](https://github.com/openvinotoolkit/nncf) is the Neural Network Compression Framework that targets the OpenVINO IR / runtime path. It implements PTQ (including a `fast_bias_correction` method that is the OpenVINO default), QAT, structured and unstructured pruning, and filter pruning via gradient estimators — all behind a PyTorch / TensorFlow / ONNX-input facade. Its calibration flow for int8 is `quantize(model, calibration_dataset, preset=QuantizationPreset.PERFORMANCE)`.

Use NNCF when:
- The deployment target is Intel CPU / iGPU / NPU with OpenVINO.
- You want the OpenVINO team's calibration recipe out of the box.
- You want a single tool that also handles filter pruning for the same target.

The NNCF-to-OpenVINO loop is: train in PyTorch → NNCF PTQ / QAT → export IR → benchmark in `benchmark_app`. Chapter 06 walks the deployment side.

### TensorRT quantization toolkits — NVIDIA-native

TensorRT has three ingress paths for quantized models:

1. **ONNX with Q / DQ nodes already baked in.** The standard way to carry a PTQ or QAT result from PyTorch (via `torch.onnx.export` with `torch.ao.quantization` or `torchao`) to TensorRT. TensorRT consumes the Q / DQ nodes and runs int8 kernels on them. See the [TensorRT Quantized Types developer guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-quantized-types.html).
2. **TensorRT's own `IInt8Calibrator`.** Give TensorRT a calibration dataset at engine-build time and it computes scales itself ("implicit quantization", the pre-QDQ path). Still supported; deprecated for new work.
3. **[TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) (`nvidia-modelopt`).** The newer NVIDIA toolkit that unifies PTQ, QAT, sparsity (2:4 structured), and (for LLMs/VLMs) INT4 AWQ / GPTQ / SmoothQuant into a single library targeting TensorRT and TensorRT-LLM. This is the path of least resistance for VLMs where you want to end up on an H100 / L40S / Jetson Orin.

Chapter 05 covers the TensorRT build and deployment; this chapter covers the calibration contract.

### Comparing the three toolkits

A simple decision table — pick by target, not by dogma:

| If you ship to… | Use primarily | Why |
|---|---|---|
| NVIDIA datacenter (TensorRT, Triton) | TensorRT Model Optimizer; or `torchao` → ONNX → TensorRT | Native to the compiler; best kernels |
| NVIDIA Jetson (TensorRT on device) | Same as above; validate on-device, not on H100 | Jetson kernels are a subset of H100; some ops fallback |
| Intel CPU / iGPU / NPU (OpenVINO) | NNCF | OpenVINO-calibrated by construction |
| Apple Core ML / MLX | `coremltools` native quantization + palettization (see chapter 06) | Core ML's palettization and `linear` quant modes don't round-trip through other libraries |
| LiteRT (Android, cross-mobile) | LiteRT's `optimization.DEFAULT` + representative-dataset PTQ | Toolchain-aligned with the runtime |
| Qualcomm (QNN / Hexagon) | QNN's own quantization in AI Hub (chapter 07) | Hexagon NPU requires QNN-compiled quantized graphs |
| Cross-platform baseline | `torchao` or `torch.ao.quantization` → ONNX | Most portable |

The failure pattern: calibrating a model once in `torchao` and then shipping the same quantized ONNX to OpenVINO, Core ML, LiteRT, and QNN. Each runtime has its own quantization semantics (per-tensor vs per-channel, symmetric vs asymmetric, zero-point representation, fake-quant placement); the number that is "within 0.5 mAP" on one may be "2 mAP off" on another. Re-calibrate per target; re-evaluate per target; do not transitively trust a number.

## Dynamic vs static vs QAT — picking the int8 recipe

**Dynamic PTQ** quantizes weights offline and activations at inference time (per-batch scales). Zero calibration data required. Lowest-effort rung on the ladder. Works well on CPUs with VNNI for MatMul-heavy models (ViT, CLIP vision tower). Acceptable on GPU when you need a quick win and can accept some runtime overhead.

**Static PTQ** quantizes both weights and activations offline, using a calibration dataset to collect activation histograms and compute per-tensor or per-channel scales. Requires 500–2000 representative images (the calibration set should match the deployment distribution — a thing [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/) is specific about). Preferred on NPUs, Hexagon, Apple Neural Engine, and most edge accelerators because they only run static-int8 kernels.

**QAT** inserts fake-quant nodes into the model and fine-tunes for a modest number of steps. Recovers most or all of the accuracy lost to PTQ on sensitive models (small-object detection, dense segmentation, pose). Requires training data + compute + the pipeline-engineering peer's platform. Budget: typically 5–10% of the original pre-training cost is enough; QAT is a fine-tune, not a re-train.

The decision rule a staff-altitude engineer defends:

1. Try FP16 / BF16 first. If the SLA is met and memory is not the constraint, stop.
2. Try static int8 PTQ with a well-chosen calibration set from the deployment slices. If accuracy is within budget and latency meets SLA, stop.
3. If accuracy is out of budget, check whether a **mixed-precision** policy works — keep the first / last layers and the attention softmax in FP16, int8 everything else. (TensorRT lets you set per-layer precision; `torchao` lets you exclude modules; NNCF lets you annotate "keep in FP16".)
4. If mixed-precision is insufficient, do QAT.
5. For VLMs, go straight to AWQ / GPTQ for weights and SmoothQuant for activations; chapter 08 covers the MLPerf-anchored comparison.

## Int4 for VLMs — GPTQ, AWQ, SmoothQuant

A 7B-parameter VLM is 28 GB at FP32 and 14 GB at FP16 — already too much for a Jetson AGX Orin's 32 GB when you also have the activation working set, the vision tower, the Triton reservation, and the application code. INT4 weight-only quantization is the standard answer; the three canonical techniques are:

- **GPTQ** ([Frantar, Ashkboos, Hoefler, Alistarh, ICLR 2023, arXiv:2210.17323](https://arxiv.org/abs/2210.17323)). Layer-wise reconstruction using the inverse-Hessian-informed update. For each linear layer, GPTQ solves a least-squares problem that quantizes weights column-by-column while compensating remaining columns for the accumulated error. Requires a calibration dataset (128–256 sequences is typical for an LLM; the VLM equivalent uses the full multi-modal input). The reference implementation is in [AutoGPTQ](https://github.com/AutoGPTQ/AutoGPTQ) and increasingly in `torchao` / TensorRT Model Optimizer.
- **AWQ** ([Lin, Tang, Tang, Yang, Chen, Wang, Dang, Han, MLSys 2024, arXiv:2306.00978](https://arxiv.org/abs/2306.00978)). Activation-aware weight quantization — identifies the ~1% of weight channels that matter most based on activation magnitude, protects them, and quantizes the rest more aggressively. Reference implementation in [`llm-awq`](https://github.com/mit-han-lab/llm-awq); production implementations in `vllm`, `AutoAWQ`, and TensorRT Model Optimizer.
- **SmoothQuant** ([Xiao, Lin, Seznec, Wu, Demouth, Han, ICML 2023, arXiv:2211.10438](https://arxiv.org/abs/2211.10438)). A pre-processing step that migrates activation outliers into the weights, so that both activations and weights can be int8-quantized ("W8A8") without accuracy collapse. Useful when you want *activations* quantized (int4 weight-only still has FP16 activations) — for example on hardware that only runs int-8 × int-8 matmuls.

A VLM deployment is often **int4 weights (AWQ) on the LLM + FP16 on the vision tower + SmoothQuant-anchored int8 on specific MHA blocks**. The right split is measured, not assumed; the MMMU / POPE / MMBench numbers from [mod-108 chapter 03](../mod-108-cv-evaluation-robustness-and-safety/03-generative-and-vlm-eval-metrics.md) are the arbiter.

## Calibration-set discipline

The quantization result is only as good as the calibration set. The staff-altitude contract:

- **Size**: 500–2000 images for int8 PTQ static (classification / detection); 128–512 sequences for int4 LLM/VLM (where each sequence may be many tokens).
- **Distribution**: representative of the deployment slices from [mod-107 exercise-05](../mod-107-cv-data-engineering-and-synthetic-data/exercises/exercise-05-dvc-and-fiftyone-dataset-version-and-analysis.md). If deployment is 60% day / 30% night / 10% dusk, the calibration set is approximately that split. A "dog pictures" calibration set for a night-pedestrian-detection deployment is malpractice.
- **No test-set leakage**: calibration set disjoint from eval set, and ideally sampled from the same pool as the training set.
- **Versioned**: `calibration_v1.2.0.parquet` with a manifest, hash, and `datasheet.md` (per the [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) Datasheets discipline). The quantized-model artefact carries a pointer to its calibration-set version.
- **Reusable across targets**: the same calibration set drives NNCF, TensorRT, QNN. The scales differ per target; the data does not.

A quantization-recipe YAML (per model, per target) captures this contract:

```yaml
# recipes/yolov8m-int8-tensorrt.yaml
model:
  name: yolov8m
  framework: ultralytics
  checkpoint_sha: <pin>
target:
  runtime: tensorrt
  version: "10.4"
  hardware: jetson_orin_nx_16gb
  precision: int8
quantization:
  method: ptq_static
  toolkit: tensorrt_model_optimizer
  toolkit_version: "0.19"
  calibration:
    dataset_uri: s3://cv-calibration/yolo-coco-mix-v1.2.0.parquet
    dataset_sha: <pin>
    n_images: 1024
    sampling: "stratified by slice: day/night/dusk/rain"
mixed_precision:
  keep_fp16_layers:
    - "model.model.0.conv"  # stem
    - "model.model.22.cv3"  # detection head
accuracy_budget:
  primary_metric: COCO_mAP
  baseline_fp32: 0.432
  pass_threshold: 0.422   # within 1.0 mAP
  per_slice:
    small_objects: ">= 0.175"  # tighter on hard slice
    night: ">= 0.380"
eval_plan: ../../mod-108-cv-evaluation-robustness-and-safety/exercises/exercise-01-cv-eval-plan-mAP-hota-fid-mmmu.md
```

That YAML is what the deployment gate reads; the artefacts it references are what the gate validates.

## Where quantization fails silently

Three failure modes to watch:

1. **Per-class / per-slice collapse hidden by a stable aggregate.** int8 PTQ on a long-tail LVIS detector may hold the overall AP while the `AP_r` (rare classes) number drops by 5 points. The [mod-108 chapter 04](../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md) per-slice discipline is the mitigator.
2. **Accuracy that is fine on-device but broken off-device, or vice versa.** A `torchao`-quantized model evaluated on H100 may be within 0.3 mAP; the same ONNX served on CPU with ONNX Runtime may be 2 mAP off because of a different rounding mode. Re-evaluate on every target.
3. **Thermal-throttled latency on sustained-load.** INT8 kernels pack more work per cycle; the chip gets hotter faster. A Jetson that runs 30 FPS at 120 s of INT8 inference may be running at 15 FPS at minute 20 because the governor dropped the SM clock. Benchmark at sustained thermal state, not cold start.

These are the three questions a reviewer will ask, every time. Have the numbers ready.

## Summary

- The quantization ladder is FP16 / BF16 → int8 PTQ dynamic → int8 PTQ static → int8 QAT → int4 (GPTQ / AWQ / SmoothQuant). Stop at the shallowest rung that meets the SLA.
- `torchao` is the PyTorch-native stack; NNCF is the OpenVINO-aligned stack; TensorRT Model Optimizer is the NVIDIA-aligned stack. Pick by target, not by preference.
- Dynamic PTQ is the lowest-effort rung; static PTQ requires calibration; QAT requires training infrastructure. VLMs land at int4 weight-only almost always.
- The calibration set is versioned, slice-balanced, and disjoint from the eval set. It is the artefact that determines whether the quantized model generalises.
- Three recurring failure modes: per-slice collapse hidden by aggregate; target-specific rounding differences; thermal-throttled sustained-load latency.
- Next chapter: pruning and distillation — the other two compression levers, including MobileSAM / FastSAM, DeiT distillation-token, and LCM for few-step diffusion.
