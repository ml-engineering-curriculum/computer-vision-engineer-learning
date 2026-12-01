# Backbone Choice Per Deployment Surface — The Staff-Level Defence

## Why this matters

Chapters 01 and 02 gave you the vocabulary. This chapter is the one you will actually be asked to defend: **for this surface, with this budget, on this data, which backbone do we ship, and why?**

A level-30 answer is a benchmark number. A staff-altitude answer is a defence: it names the surface, the latency / memory / power budget, the inference stack, the quantization target, the data regime, the fine-tune cost, the peer-coordination cost, and the known failure modes. It cites a specific paper, a specific `timm` / torchvision weight tag, and a specific MLPerf or on-device benchmark reference. And it says out loud which choices it considered and discarded, so the reviewer can push back on the right dimension.

This chapter walks four surfaces — **datacenter GPU**, **Jetson / edge GPU**, **Snapdragon / Apple NPU**, **browser** — and shows what a defended choice looks like per surface.

## The variables a staff-level defence names

Every defence of a backbone choice should cover these seven axes explicitly. Missing one is how reviews go sideways.

1. **Deployment surface** — the exact hardware + runtime (e.g., "Jetson Orin NX 16 GB, TensorRT 10, JetPack 6").
2. **Latency / throughput / memory budget** — the number, not "fast." (E.g., "p99 ≤ 25 ms per frame at 1080p, ≤ 2 GB resident.")
3. **Precision envelope** — FP32 / FP16 / BF16 / int8 / int4, PTQ vs QAT. Covered deeply in [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment/).
4. **Export + runtime support** — "does ONNX + TensorRT + the specific ops exist, is there CI for it, has the inference team shipped one before."
5. **Downstream task + data regime** — classification vs detection vs segmentation vs feature extraction; size of the fine-tune corpus.
6. **Fine-tune cost + reproducibility** — GPU-hours; whether the team can rerun it in a quarter.
7. **Peer coordination cost** — what `training-pipeline-engineer` has to schedule, what `ai-infra-performance` has to tune.

A one-pager defence template appears at the end of this chapter. Exercise 01 asks you to write one.

## Datacenter GPU (A100 / H100 / L40S / L4)

**Characteristics.** Essentially unbounded compute per request; large batch; FP16 / BF16 is standard, int8 common, int4 emerging via TensorRT and vLLM-adjacent stacks; large memory; full ONNX / TensorRT / Triton support; typical budget per request is tens of milliseconds, latency dominated by model + batching.

**Task → default backbone.**

| Task shape | Default | When to escalate |
|---|---|---|
| Classification, strong priors available | ResNet-50 or ConvNeXt-Base | ViT-L/14 DINOv2 if feature-reuse across many downstream tasks matters |
| Detection / segmentation, 2D | Swin-B / ConvNeXt-B backbone + task head | Swin-L / ConvNeXt-L when the accuracy ceiling justifies +40% FLOPs |
| Dense feature extraction for many downstream tasks | DINOv2 ViT-L/14 (frozen) | ViT-g/14 if latency budget allows; see chapter 04 |
| Open-vocabulary features (image/text alignment) | SigLIP ViT-B/16 (see [`mod-105`](../mod-105-vision-language-and-multimodal-models/)) | SigLIP-SO400M for ceiling |

**What to avoid.** Mobile-first backbones (EfficientNet, MobileNetV3, MobileViT) at this surface — they under-utilise the GPU. Use them only when the goal is parity with a mobile deployment you also ship.

**Benchmarks to cite.** [MLPerf Inference Datacenter CV workloads](https://mlcommons.org/benchmarks/inference-datacenter/) — ResNet-50 is the reference; publish your number relative to it. [`timm` results tables](https://github.com/huggingface/pytorch-image-models/tree/main/results) for per-architecture ImageNet and throughput.

## Jetson / Edge GPU (Jetson Orin Nano / NX / AGX, L4)

**Characteristics.** 10-40 W SoCs with integrated GPU + optional DLA cores. 16-64 GB LPDDR5. First-class TensorRT support; int8 PTQ well-trodden; FP16 default; single-digit-W DLA offload for a specific op subset (conv, matmul, relu). Latency budgets drop into single-digit or low-double-digit milliseconds.

**Task → default backbone.**

| Task shape | Default | Why |
|---|---|---|
| Classification | ResNet-50 int8 | TensorRT reference; deterministic quantization |
| Detection (per-frame) | YOLOv8 / v11 (CSP backbone) or ResNet-50 + anchor-free head | Production parity, Ultralytics has Jetson references |
| Detection (quality-first) | Swin-T backbone + DETR-family head | Swin-T is the smallest hierarchical transformer with Jetson track record |
| Segmentation | ConvNeXt-T + UperNet or Swin-T + Mask2Former | Hierarchical features, FP16/int8 feasible |
| Feature extraction | DINOv2 ViT-S/14 or ViT-B/14 (frozen) | Smaller DINOv2 variants are the edge-friendly feature extractor; see chapter 04 |

**What to confirm before committing.**

- The exact model + input resolution runs within latency budget on the exact Jetson SKU. "Jetson Orin" is not a single part number.
- TensorRT engine builds reproducibly across JetPack versions. Pin the version in the handoff contract to `senior-ml-engineer` (L30, consumer of the training-job contract — see chapter 07).
- DLA op coverage is what you expect. Transformer attention does not currently run on DLA; the GPU carries it.

**What to avoid.** Backbones whose ops force custom TensorRT plugins — that commits `ai-infra-performance` (peer, L30) to the work. Confirm with them before adopting.

## Mobile NPU — Snapdragon Hexagon, Apple Neural Engine

**Characteristics.** Power budgets in single-digit watts. Memory bandwidth is the constraint, not compute. Int8 is default, int4 emerging for specific ops. Op coverage is NPU-specific: Snapdragon's QNN + Hexagon has one list, Apple's ANE via Core ML has a different one, Android's LiteRT NNAPI / GPU delegate has a third. Fixed input shapes often required. Ahead-of-time compilation (AOT) is standard.

**Task → default backbone.**

| Task shape | Snapdragon / Hexagon | Apple ANE (Core ML) |
|---|---|---|
| Classification | EfficientNet-B0 / EfficientNetV2-S (QAT'd int8) | EfficientNet-B0 or MobileNetV3; Apple ships [these as Core ML samples](https://developer.apple.com/machine-learning/models/) |
| Detection | MobileNetV3 or EfficientNetV2-S backbone + anchor-free head; Grounding DINO variants only if a tiny distilled version exists | Same, via Core ML converter |
| Segmentation | MobileNetV3 + DeepLabV3; MobileSAM for interactive seg | Same |
| Dense features | MobileViT-S / MobileViTv2 | FastViT (Apple), MobileViTv2 |

**Known failure modes.**

- Depthwise convolution utilisation varies. Validate per-op, not per-architecture.
- Non-standard activations (hardswish, SiLU) need explicit op support; some NPUs lower them to a less-efficient path.
- Dynamic input shape is often not supported. Fix input resolution early and version it.
- Op support changes with NPU firmware. Pin the firmware version in the deploy contract.

**Benchmark references.** [MLPerf Mobile](https://mlcommons.org/benchmarks/inference-mobile/) covers a cross-device suite; [Qualcomm AI Hub](https://aihub.qualcomm.com/) publishes per-model on-device numbers; [Apple's Core ML performance report](https://developer.apple.com/documentation/coreml/getting-the-ultimate-performance-from-your-core-ml-model) is the vendor baseline. Cite these, not ImageNet FLOPs, in a mobile-surface defence.

**What to avoid.** Plain ViT backbones at non-trivial size (ViT-B and above) — attention memory + lack of hierarchy + no NPU-native attention kernel makes them the wrong shape. Use a mobile-oriented transformer (MobileViT, EfficientFormer, FastViT) or stay with a mobile CNN.

## Browser — WebGPU, ONNX Runtime Web, TF.js, Transformers.js

**Characteristics.** The hardest target. FP16 if WebGPU; otherwise FP32. No TensorRT, no vendor-NPU access, model size is user-visible download cost. Latency depends on the user's device, which you do not control. First-load UX matters as much as inference latency.

**Task → default backbone.**

| Task shape | Default | Why |
|---|---|---|
| Classification | ResNet-18 / ResNet-50 (ONNX Runtime Web has tested paths) | Smallest total-download-plus-latency curve |
| Detection | MobileNetV3 + SSDLite or YOLOv8n | Ultralytics ships ONNX Web exports |
| Feature extraction / embedding | MobileNetV3, CLIP ViT-B/16 via [Transformers.js](https://huggingface.co/docs/transformers.js/) | Transformers.js covers the VLM side |

**What to validate.** ONNX Runtime Web op coverage; WebGPU availability on the user's browser matrix (still partial coverage in 2025+); model size vs first-paint budget; quantization to int8 for size.

## A one-pager defence template

Every backbone choice the team ships should carry a short defence. The template:

```
Surface:         Jetson Orin NX 16 GB, JetPack 6.0, TensorRT 10
Task:            Multi-class object detection, 1080p input, 30 fps camera
Budget:          p99 ≤ 25 ms, ≤ 2 GB resident, ≤ 15 W SoC power
Precision:       FP16 default, int8 PTQ with 1k calibration images, fallback FP16
Export path:     PyTorch → ONNX (opset 17) → TensorRT engine; no custom plugins
Data regime:     14 k labelled training frames, 4 k validation, 2 k test slices
Chosen:          ConvNeXt-T backbone (ImageNet-22k fine-tuned to 1k) +
                 anchor-free head (FCOS-style); fine-tuned end-to-end for 60
                 epochs, cosine LR, EMA. timm weight tag: convnext_tiny.fb_in22k_ft_in1k
Rejected:        Swin-T (windowed attention adds ~15% latency via a plugin path;
                 equivalent accuracy in our data regime)
                 EfficientNetV2-S (depthwise-conv utilisation on Orin GPU
                 ~40%; higher latency at this surface despite fewer FLOPs)
                 YOLOv8m (vendor dependency on Ultralytics release cadence;
                 fine-tune reproducibility harder to pin)
Peer costs:      training-pipeline-engineer: 32-GPU multi-node fine-tune job,
                 standard FSDP recipe, no new infrastructure
                 ai-infra-performance: none — all ops on standard TensorRT path
Known risks:     Fine-tune resolution (640²) differs from deploy resolution
                 (1080p padded). Validated on held-out slice; delta < 0.6 mAP.
                 Re-validate quarterly in mod-108 robustness audit.
Benchmarks:      In-house harness (exercise 02 sweep); COCO val2017 for cross-reference
```

That is roughly 200 words and answers every architecture-review question in advance. Exercise 01 asks you to produce this for a scenario.

## The anti-patterns to kill in review

- **"We use Swin because it's SOTA."** Swin SOTA'd in 2021–2023. Say SOTA on what — the benchmark, the subset, the pretraining regime. Say why your task reproduces that.
- **"We'll use ViT and figure out the mobile deploy later."** ViT-B on a Snapdragon without a custom path is not viable at product-grade latency. Pick the surface first; the backbone second.
- **"Let's try all of them."** Legitimate at exploration. Not legitimate at production commit. Chapter 05's fine-tune recipes are about *the one you pin*, not the one you sweep across every quarter.
- **"The paper says X% better."** Paper deltas are measured at paper-regime data scales and paper-regime input resolutions, not yours. Reproduce or cite a reproduction.

## Summary

- A defended backbone choice names the surface, the budget, the precision, the data regime, the export path, the peer costs, and the known risks.
- Datacenter GPU → ResNet-50 / ConvNeXt / Swin / DINOv2 ViT depending on task; the whole menu is open.
- Edge GPU (Jetson) → ResNet-50 / ConvNeXt-T / Swin-T / Mobile* depending on task + budget.
- Mobile NPU → EfficientNet / MobileNetV3 / MobileViT; validate op support per firmware.
- Browser → ResNet / MobileNet / Transformers.js; first-load cost is part of the latency budget.
- The one-pager defence template is the artefact the team ships. Exercise 01 produces one.
