# The Compression and Edge-Deployment Mandate

## Why this matters

Every production CV system you ship eventually lands on a device that is not the training rig. The training rig is an 80-GB H100 node with a datacenter network, PCIe Gen5, and essentially unlimited power. The deployment target is almost never that. It is a Jetson Orin NX on a drone pulling 20 W; an iPhone running the camera-roll classifier at 30 FPS without draining the battery; a Snapdragon XR headset on a user's head rendering foveated passthrough at 90 Hz; an industrial-camera NUC running OpenVINO; a `g5.xlarge` with a single A10G where the economics only work if you serve 50 streams concurrently. The model that won the leaderboard on the H100 does not fit, does not meet the latency budget, and does not hit the power envelope on any of these.

A staff-altitude CV engineer owns the gap between "trained model" and "device-resident model". That gap has a name — **compression + edge deployment** — and it has a predictable set of knobs: quantization, pruning, distillation, graph optimisation, kernel selection per vendor, and a deliberate choice of serving runtime per surface. This module is the craft of turning those knobs with the eval discipline from [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) wrapped around every change, so that the compressed model remains launch-safe.

The industry evidence for this framing is well-documented. [`torchao`](https://github.com/pytorch/ao) is the PyTorch-native compression stack that absorbed quantization, sparsity, and low-bit training into a single toolkit. [Intel NNCF](https://github.com/openvinotoolkit/nncf) is the OpenVINO-aligned compression toolkit for CPU / iGPU / NPU targets. [NVIDIA's TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/) is the reference optimiser-plus-runtime for NVIDIA silicon; [Triton Inference Server](https://github.com/triton-inference-server/server) is the serving plane around it; [DeepStream](https://developer.nvidia.com/deepstream-sdk) is the multi-stream video analytics SDK. [ONNX](https://onnx.ai/) + [ONNX Runtime](https://onnxruntime.ai/) is the cross-platform baseline supported by every serious vendor. [Apple Core ML](https://developer.apple.com/documentation/coreml) + [MLX](https://github.com/ml-explore/mlx) is the on-device Apple surface. [LiteRT](https://ai.google.dev/edge/litert) (formerly TensorFlow Lite) + [MediaPipe](https://ai.google.dev/edge/mediapipe) is the cross-mobile reference Google maintains. [Qualcomm AI Hub](https://aihub.qualcomm.com/) + the [QNN SDK](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) + the [Hexagon NPU](https://developer.qualcomm.com/software/hexagon-dsp-sdk) is the Snapdragon path. [MLCommons MLPerf Inference](https://mlcommons.org/benchmarks/) is the cross-vendor benchmark. These are not optional reading; they are the shipping references the role is measured against.

This chapter names the scope, the peer handoffs, and the shipping artefacts.

## What "compression + edge deployment" actually covers

Eight workstreams, each with a chapter in this module:

1. **Quantization** (chapter 02). FP16 / BF16 for the lazy win; int8 PTQ (dynamic and static) for the serious CPU / edge-NPU win; int8 QAT for the stubborn-accuracy-cliff case; int4 with GPTQ / AWQ / SmoothQuant for VLMs that would otherwise exceed on-device RAM. Delivered with `torchao`, NNCF, and TensorRT's quantization toolkits.
2. **Pruning and distillation** (chapter 03). Structured channel / head / block pruning and unstructured magnitude pruning; classical teacher–student knowledge distillation ([Hinton et al., arXiv:1503.02531](https://arxiv.org/abs/1503.02531)); segmentation distillation with [MobileSAM](https://arxiv.org/abs/2306.14289) and [FastSAM](https://arxiv.org/abs/2306.12156); classification distillation with the [DeiT](https://arxiv.org/abs/2012.12877) distillation-token recipe; few-step diffusion distillation with [LCM](https://arxiv.org/abs/2310.04378) + [LCM-LoRA](https://arxiv.org/abs/2311.05556).
3. **ONNX + ONNX Runtime** (chapter 04). The cross-platform baseline: one export, N execution providers, a known opset, and a known-good set of CV ops. The target you fall back to when the vendor-specific path is not ready.
4. **NVIDIA — TensorRT + Triton + DeepStream + Jetson** (chapter 05). The dominant datacenter + edge path. TensorRT for the engine; [Torch-TensorRT](https://pytorch.org/TensorRT/) for the in-PyTorch path; Triton for multi-model, multi-framework serving; DeepStream for RTSP / multi-stream pipelines; Jetson [Orin](https://developer.nvidia.com/embedded/jetson-orin) / [Thor](https://developer.nvidia.com/embedded/jetson-thor) for the edge.
5. **Intel, Apple, and cross-mobile** (chapter 06). OpenVINO for Intel CPU / iGPU / NPU (including the Meteor Lake / Lunar Lake NPU); Core ML + MLX for Apple silicon on-device; LiteRT + MediaPipe for cross-mobile with GPU / NNAPI / Metal delegates.
6. **Qualcomm Snapdragon** (chapter 07). AI Hub as the compile-and-profile service; QNN SDK as the native runtime; Hexagon NPU as the accelerator; the automotive / XR / smartphone surfaces where Qualcomm is the deployment target.
7. **MLPerf Inference** (chapter 08, part 1). The cross-vendor benchmark — Datacenter and Edge divisions — that lets a staff-altitude engineer compare an A10G to a Jetson Orin to a Snapdragon 8 Gen 3 on the same workload under the same rules.
8. **Build-vs-adopt matrix + the `ai-infra-performance` boundary** (chapter 08, part 2). The staff-altitude decision: which runtime do we adopt per surface, which do we vendor, which do we skip, and where does the CV team stop and the kernel / plugin team begin.

Each workstream produces a shipping artefact. The role is successful when those artefacts exist, are current, and are referenced by the deployment gate. The role is failing when "we shipped it to edge" means "we exported an ONNX file and threw it over the wall" with no quantization report, no latency table per target, no accuracy-delta sweep, no energy number, and no runtime choice defended against alternatives.

## What this role does NOT do

The peer map is tight; the failure mode of a staff CV engineer is to accidentally own the whole deployment stack.

- **[`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30)** owns the depth that lives **inside** the kernel: hand-written CUDA, Triton (the OpenAI kernel-DSL), [CUTLASS](https://github.com/NVIDIA/cutlass), fused-op authoring, TensorRT custom plugins, FP8 and MXFP4 kernel craft, memory-bound-vs-compute-bound roofline analysis, warp-level primitives, async copies, tensor-core utilisation at the SASS level. CV engineering **consumes that depth** — it adopts the fused attention kernel, it adopts the fused-NMS plugin, it adopts the custom RoIAlign — and spends its time on the model-level decisions those kernels unlock. The failure pattern: the CV engineer authoring a from-scratch CUDA kernel for a custom detection op when the perf-engineering peer already ships the primitive. Hand the kernel ask over; use the output.
- **[`training-pipeline-engineer`](../../../training-pipeline-engineer-learning/) (peer, level 25)** owns the distributed-training platform the QAT / distillation runs sit on top of. The CV engineer specifies the recipe (teacher checkpoint, loss weights, student arch, data mix, calibration dataset); the pipeline-engineering peer operates the FSDP / DeepSpeed / ZeRO / mixed-precision machinery. The failure pattern: CV engineering writing a torchrun launcher for every QAT sweep instead of reusing the platform.
- **[`ai-infra-mlops`](../../../ai-infra-mlops-learning/) (peer, level 25)** operates the serving plane: Triton deployments, OpenVINO Model Server, auto-scaling, canary rollout, GPU scheduling, cost attribution. CV engineering **supplies the artefact** (the compiled engine, the Model Analyzer config, the metadata) and the latency / accuracy SLOs. The peer runs the fleet. The failure pattern: CV engineering owning the Kubernetes CRD for a Triton deployment.
- **[`model-evaluation-engineer`](../../../model-evaluation-engineer-learning/) (peer, level 30)** owns benchmark / statistical / calibration methodology depth. Every "the quantized model is within 0.3 mAP of the baseline" number in this module gets reported with the uncertainty discipline [mod-108 chapter 04](../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md) + the peer's statistical library specify. The failure pattern: declaring a quantization win from a point estimate without a CI, a per-slice breakdown, or a significance test.
- **[`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/) (peer, level 30)** owns the deep post-training stack for generative / VLM models — RLHF, DPO, continued pre-training. QAT and distillation of **generated / VLM** models live on the boundary; the CV engineer authors the student architecture, the distillation loss, and the eval, while the fine-tune-engineering peer is the deeper reviewer on reward-model / preference-aligned distillation.

The leverage of a staff-altitude CV engineer in compression is in **picking the right knob per model per target** and defending the choice against alternatives — not in owning every optimised op.

## Three load-bearing ideas that run through the module

### 1. The numerator-denominator trap: latency per batch size is not throughput per dollar

A common failure mode in edge-deploy work is optimising a single number — "we got the YOLO forward pass down to 8 ms on the Jetson" — without the context that makes it a shipping decision: what batch size, what input resolution, what preprocessing, what postprocessing, what concurrent streams, what thermal state, what power, what cost. The number on the datasheet is almost never the number on the drone; the gap is systematic and it is measurable. Every latency number in this module gets reported as a **(p50, p95, p99) at a stated batch size, resolution, hardware SKU, thermal state, and concurrent-stream count**. The energy number gets reported alongside — mJ per inference, or W-average at a stated FPS — because the drone cares about joules, not milliseconds.

The evidence for the latency-trap framing is operational: [MLPerf Inference](https://mlcommons.org/benchmarks/) explicitly defines **Single-Stream, Multi-Stream, Server, and Offline** scenarios because a single "latency" number is not well-defined; each scenario has a different SLA and a different submission rule. The scenarios exist precisely because "latency" without a scenario is marketing.

### 2. Quantization is not free, but the alternative — "FP32 at the edge" — is worse

Every aggressive-quantization story has a counter-story where someone shoots themselves in the foot. INT8 PTQ with a bad calibration set tanks the small-object AP on a detector that looked fine at FP32. GPTQ-4bit on a VLM collapses the chart-QA head while the common-object classification head is untouched. QAT regains the lost accuracy — but only if you have the training data, the training compute, and the training infrastructure the peer pipeline-engineering team operates. The staff-altitude call is **which models get which recipe**, grounded in a measured accuracy–latency–memory curve, not a dogma.

The evidence for "quantization is a gradient of trade-offs, not a free lunch" is in the primary papers: [Jacob et al., CVPR 2018 (int8 QAT)](https://arxiv.org/abs/1712.05877) made the case for QAT when PTQ was insufficient; [Nagel et al., 2021 ("A White Paper on Neural Network Quantization", arXiv:2106.08295)](https://arxiv.org/abs/2106.08295) is the definitive reference for the trade-off space; [Frantar et al., ICLR 2023 (GPTQ, arXiv:2210.17323)](https://arxiv.org/abs/2210.17323), [Lin et al., MLSys 2024 (AWQ, arXiv:2306.00978)](https://arxiv.org/abs/2306.00978), and [Xiao et al., ICML 2023 (SmoothQuant, arXiv:2211.10438)](https://arxiv.org/abs/2211.10438) are the LLM-scale evidence that int4 / int8 at scale requires per-channel + per-group + outlier-aware techniques. Chapter 02 is the depth; this chapter sets the framing.

### 3. The cross-vendor matrix beats the single-vendor bet

A production CV portfolio spans more than one device category: datacenter inference for SaaS, Jetson for edge-robot, Snapdragon for Android handset, Core ML for iPhone, OpenVINO for industrial-camera NUC. The temptation at an early-stage team is to pick one vendor and go deep. The failure mode of the all-in bet is a product-strategy pivot ("we need to ship to iOS too") that costs a quarter of re-plumbing because the entire compression and serving stack was NVIDIA-only. The staff-altitude practice is to **keep the ONNX export as the baseline and the vendor-specific path as the optimisation**, and to maintain the build-vs-adopt matrix (chapter 08) that says, per surface, which runtime and which model get shipped. That matrix is the artefact that a VP of engineering signs; it is the deliverable this module produces.

The cross-vendor evidence is in the MLPerf Inference Edge division's submissions: [MLCommons publishes results across NVIDIA, Qualcomm, Intel, and others](https://mlcommons.org/benchmarks/inference-edge/), on the same workloads, under the same rules — the only honest apples-to-apples comparison available. Chapter 08 is the depth; this chapter sets the framing.

## The shipping artefacts the module produces

By the end of the module you will have authored (or sketched the contracts for) these artefacts:

- A **quantization recipe document** — per model, per target, with PTQ / QAT / GPTQ / AWQ / SmoothQuant decisions, calibration-set spec, accuracy-delta budget, and the eval-under-compression report ([mod-108](../mod-108-cv-evaluation-robustness-and-safety/) discipline carried through).
- A **pruning + distillation plan** — where the structured / unstructured pruning lives in the pipeline, which models get a distilled student, which diffusion models get LCM / LCM-LoRA.
- An **ONNX export contract** — opset version, operator-allowlist, dynamic-axis convention, preprocessing / postprocessing boundary, metadata schema.
- A **TensorRT + Triton deployment recipe** — engine-build flags, precision, Triton `config.pbtxt` conventions, `model_analyzer` loop, Jetson / datacenter split.
- A **DeepStream pipeline spec** — for the multi-stream video analytics case; GStreamer graph, primary + secondary GIE, tracker, broker.
- An **OpenVINO + Core ML / MLX + LiteRT + MediaPipe port plan** — one model, four non-NVIDIA targets, latency / accuracy / energy per target.
- A **Qualcomm AI Hub + QNN deployment recipe** — upload → compile → profile → deploy loop, Hexagon NPU constraints, model-zoo adoption decisions.
- An **MLPerf-anchored latency / accuracy / energy report** — the compressed model benchmarked against the MLPerf CV workloads (ResNet-50, RetinaNet, MaskRCNN, 3D-UNet) at your target SKU.
- An **edge-deploy build-vs-adopt matrix** — the staff-altitude decision document: per surface, which runtime, which model, which hand-off, which peer owns which part.

These artefacts are the governance surface that keeps the CV portfolio deployable across the device fleet the organisation serves.

## How this module sits in the track

- **Upstream**: [mod-102](../mod-102-deep-cv-architectures-and-pretraining/), [mod-103](../mod-103-detection-segmentation-tracking-production/), [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/), [mod-105](../mod-105-vision-language-and-multimodal-models/), and [mod-106](../mod-106-generative-vision-and-diffusion/) supply the models to compress. [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) supplies the calibration datasets and the slice definitions. [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) supplies the eval-under-compression discipline that gates every number.
- **Downstream**: [mod-110 (perception for autonomous systems)](../mod-110-perception-for-autonomous-systems/) consumes Jetson / QNN edge-deploy craft at AV / robotics / XR budgets; [mod-111 (CV verticals)](../mod-111-cv-verticals-medical-geospatial-industrial/) consumes the vertical-specific edge surfaces (medical appliance, industrial smart camera, retail checkout camera); [mod-112 (staff scope)](../mod-112-staff-scope-cv-program-leadership/) consumes the build-vs-adopt matrix as the portfolio-level decision artefact.
- **Peer handoffs**: deep CUDA / TensorRT-plugin / fused-op depth → `ai-infra-performance`; QAT / distillation training-pipeline infrastructure → `training-pipeline-engineer`; Triton / Model Server operation → `ai-infra-mlops`; eval-methodology depth under compression → `model-evaluation-engineer`; generative post-training depth → `fine-tuning-engineer`.

## Recommended reading before chapter 02

| Reference | Read for | Time |
|---|---|---|
| [Nagel et al. — A White Paper on Neural Network Quantization (arXiv:2106.08295, 2021)](https://arxiv.org/abs/2106.08295) | The canonical quantization trade-off reference | 90 min |
| [`torchao` README + the "low-bit optimizers" tutorial](https://github.com/pytorch/ao) | The PyTorch-native compression stack | 45 min |
| [NVIDIA TensorRT Developer Guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/) (skim) | The reference optimiser-plus-runtime for NVIDIA | 90 min |
| [NVIDIA Triton Inference Server architecture](https://docs.nvidia.com/deeplearning/triton-inference-server/latest/user_guide/architecture.html) | The serving plane around TensorRT | 45 min |
| [ONNX Runtime architecture + Execution Providers](https://onnxruntime.ai/docs/execution-providers/) | The cross-platform baseline model | 30 min |
| [OpenVINO documentation entry point](https://docs.openvino.ai/) | The Intel CPU / iGPU / NPU path | 45 min |
| [Qualcomm AI Hub getting-started](https://app.aihub.qualcomm.com/docs/) | The Snapdragon deployment workflow | 30 min |
| [MLPerf Inference benchmark overview + rules](https://mlcommons.org/benchmarks/inference-edge/) | The cross-vendor measurement discipline | 45 min |

## Summary

- The CV engineer owns the **compression and edge-deployment gate**: quantization, pruning, distillation, cross-vendor runtime choice, and the build-vs-adopt matrix.
- The role **does not** own kernel / fused-op / plugin authoring (`ai-infra-performance`'s workstream), the training platform (`training-pipeline-engineer`'s workstream), the serving fleet (`ai-infra-mlops`'s workstream), or the deep statistical / eval methodology (`model-evaluation-engineer`'s workstream).
- The module is structured around eight workstreams: quantization, pruning + distillation, ONNX baseline, NVIDIA stack, Intel / Apple / cross-mobile, Qualcomm, MLPerf, and the build-vs-adopt matrix + peer boundary.
- Three load-bearing ideas: **a latency number without a scenario is marketing**, **quantization is a measured trade-off, not a free lunch**, and **the cross-vendor matrix beats the single-vendor bet**.
- Deliverables by module end: quantization recipe, pruning + distillation plan, ONNX contract, TensorRT + Triton + DeepStream recipes, OpenVINO / Core ML / MLX / LiteRT port plan, Qualcomm AI Hub recipe, MLPerf-anchored benchmark report, and the build-vs-adopt matrix.
- Next chapter: quantization — FP16 / BF16 / int8 / int4 with `torchao`, NNCF, and TensorRT quantization toolkits.
