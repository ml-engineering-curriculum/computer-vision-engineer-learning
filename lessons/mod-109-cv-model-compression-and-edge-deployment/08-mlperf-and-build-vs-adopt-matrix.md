# MLPerf Inference Benchmarking and the Edge-Deploy Build-vs-Adopt Matrix

## Why this matters

Chapters 02–07 produced deployment artefacts per vendor. Chapter 08 produces the two staff-altitude decision artefacts that sit on top of them:

1. **MLPerf Inference benchmarks** — the cross-vendor comparison under rules that let an A10G number be put next to a Jetson Orin number, next to a Snapdragon 8 Gen 3 number. Without MLPerf, every vendor's datasheet is a different sport. With MLPerf, you can defend a choice.
2. **The edge-deploy build-vs-adopt matrix** — the per-surface decision document: which runtime, which model, which optimisation level, which peer owns what, where the `ai-infra-performance` boundary sits. This is the artefact a VP of engineering signs; it is the deliverable this module produces.

A staff-altitude CV engineer who ships across surfaces owns both. Chapter 08 is the one chapter where the code gets less important and the decision-writing gets more important.

## MLPerf Inference — what it is and what it covers

[MLPerf Inference](https://mlcommons.org/benchmarks/) is the industry-standard inference benchmark, maintained by [MLCommons](https://mlcommons.org/). It is split into:

- **MLPerf Inference Datacenter** — server / offline scenarios on datacenter-class hardware.
- **MLPerf Inference Edge** — single-stream / multi-stream / offline scenarios on edge-class hardware (Jetson, Snapdragon, Intel NUC, Apple, Arm, etc.).
- **MLPerf Tiny** — microcontroller-class inference (not usually relevant to this role).
- **MLPerf Mobile** — handset-focused benchmark; relevant for the Snapdragon / MediaTek / Google Tensor comparison.
- **MLPerf Training** — the training-side benchmark (out of scope for this module).

The CV benchmarks across the Datacenter and Edge divisions historically include:

- **ResNet-50 v1.5** (ImageNet classification) — the classic classification baseline.
- **RetinaNet** (OpenImages / COCO-derived detection) — the detection baseline.
- **Mask R-CNN** was present in earlier rounds; coverage shifts round to round.
- **3D U-Net** (medical imaging, KiTS19) — the 3D CV baseline.
- **SSD-MobileNet** / **MobileNetEdgeTPU** on the Tiny/Mobile sides.
- **Stable Diffusion** (in more recent rounds) — the generative baseline.
- **GPT-J / Llama / Mixtral** on the LLM side; some rounds include **Llama 3.1** and recently **Mixtral 8x7B**. Multimodal benchmarks (LLaVA-style) are being added as of the recent rounds — check the current round's rules.

Each round publishes a results CSV / spreadsheet and a submission-rules PDF. The single most useful property: submissions are **under identical rules per scenario**, so a Jetson AGX Orin result and an Intel Xeon result and an NVIDIA H100 result are on the same axes. [The results portal](https://mlcommons.org/benchmarks/inference-edge/) is public.

## The four scenarios

MLPerf Inference defines four **scenarios**, each with different load generation and SLA rules:

| Scenario | Load pattern | SLA | Typical system |
|---|---|---|---|
| **Single-Stream** | One query at a time, next query starts after prior completes | 90th-percentile latency bound | Smartphone, XR headset, drone pilot |
| **Multi-Stream** | N queries arrive simultaneously at an interval | 99th-percentile latency bound across the N streams | AV with N cameras; multi-stream camera analytics |
| **Server** | Poisson arrivals at a target QPS | Latency bound on each query | Datacenter serving |
| **Offline** | Submit all queries; process as fast as possible | No latency bound; maximise throughput | Batch processing, benchmarking pipeline |

These are the same scenarios introduced in [chapter 01](./01-the-compression-and-edge-deployment-mandate.md) as the counter to "a latency number without a scenario is marketing". When you report latency in a module artefact, you report it under one of these scenarios, with the SLA explicit.

## Running an MLPerf-anchored benchmark internally

You rarely produce a *submitted* MLPerf result — that is a lot of effort for a public leaderboard. You do produce an *internally comparable* MLPerf-shaped benchmark, which uses the same workloads under the same scenario rules to compare your deployment against the vendor numbers.

The pattern:

1. **Pick the MLPerf workload closest to your model.** Shipping a YOLO variant for detection? RetinaNet is the MLPerf baseline. Shipping a classification backbone? ResNet-50 v1.5. Shipping a medical 3D segmentor? 3D U-Net.
2. **Pick the scenario.** A smart camera is single-stream; a multi-camera appliance is multi-stream; a datacenter batch job is offline.
3. **Build the benchmark around LoadGen.** [`mlperf/inference/loadgen`](https://github.com/mlcommons/inference/tree/master/loadgen) is the MLPerf reference load generator — a C++ library with Python bindings that produces the arrival pattern per scenario and reports the compliance-checked latency statistics.
4. **Run on multiple targets**: your Jetson, your NUC, your Snapdragon handset. Report the same workload on the same scenario with the same SLA.
5. **Cross-reference** against the public MLPerf results for the same hardware — if your Jetson Orin NX result is 3× worse than the public submission on ResNet-50, something in your pipeline is broken (preprocessing on CPU? Not using DLA? Suboptimal TRT flags?).

This is not a replacement for your product-model latency benchmark — your real YOLO on your real deployment pipeline is still the gating number. It is a sanity-check layer that catches "the whole system is misconfigured" before you optimise individual ops.

## The MLPerf Inference compliance rules that matter

Even for internal use, these rules make the numbers meaningful:

- **Accuracy target**. Each workload has a minimum accuracy threshold; submissions below the threshold are invalid. This is why "faster but less accurate" is not an escape hatch; you must still clear the accuracy bar.
- **Calibration dataset**. The rules specify what data may be used to calibrate PTQ. Using in-eval-set images for calibration is disallowed.
- **Weight constraints**. Weight-only modifications (quantization, pruning, distillation) are permitted within specified rules; architectural changes are not — "I re-architected RetinaNet" voids the comparability.
- **Model weights source**. For the "Closed" division, you use the reference model weights from MLCommons. For the "Open" division, you may bring your own.
- **Sustained-load reporting**. The Edge single-stream benchmark requires enough queries to ensure the thermal / power steady state is reached — you cannot cold-start.

## MLPerf-anchored report — what to put in it

A module-level MLPerf-anchored benchmark artefact has four sections:

1. **Workloads selected** — which MLPerf benchmarks are the proxies for your production models, and why.
2. **Devices under test** — SKU, OS, driver versions, thermal envelope (`nvpmodel`, cooling, enclosure).
3. **Scenarios and SLAs** — single-stream / multi-stream / offline, per workload per device, with the SLA stated.
4. **Results table** — latency / throughput / accuracy per (device × workload × scenario), with a column that references the public MLPerf submission number for the same device + workload, and a delta.

The delta column is the useful bit: "we are at 0.9× the public ResNet-50 number on Jetson Orin NX" is a signal that you have headroom; "we are at 0.3× the public number" is a signal to debug before optimising further.

## The edge-deploy build-vs-adopt matrix

### Why the matrix exists

A CV portfolio spans device surfaces (datacenter, Jetson, iPhone, Android, Intel appliance, Snapdragon XR), model families (detection, segmentation, VLM, diffusion), and runtime stacks (TensorRT, OpenVINO, Core ML, LiteRT, QNN, ONNX Runtime). The combinatorial space is large; the organisation cannot afford to own every path at engineering depth. The matrix is the artefact that says, per cell:

- **Build**: we invest in engineering depth here; our models and our optimisations.
- **Adopt**: we use the vendor's or community's pre-optimised asset (AI Hub Models, MediaPipe Tasks, `timm` pretrained weights, an OpenVINO Model Zoo entry).
- **Skip**: we do not ship to this cell in the planning horizon.

The matrix is the artefact a VP of engineering signs. It is the thing that lets the team say "no, we are not shipping Snapdragon this quarter" with a defensible rationale, not an accidental omission.

### The matrix shape

A plausible layout for a mid-sized CV org:

| Surface | Detection | Segmentation | Classification | VLM | Diffusion |
|---|---|---|---|---|---|
| **Datacenter (H100 / A100 / L40S)** | Build (custom YOLO; TensorRT) | Build (Mask2Former; TensorRT) | Adopt (`timm`; TensorRT) | Adopt (LLaVA-Next + TRT-LLM) | Build (SDXL + LCM-LoRA; TensorRT) |
| **Jetson Orin NX** | Build (YOLOv8-s int8 QAT; TRT) | Adopt (MobileSAM via TRT) | Adopt (EfficientFormer; TRT) | Skip (not enough VRAM for the VLM we care about) | Skip (too slow for product) |
| **Intel NUC / OpenVINO** | Build (Int8 via NNCF; OV) | Build (SAM-Lite; OV NPU) | Adopt (OV Model Zoo ResNet) | Skip | Skip |
| **iPhone (Apple ANE)** | Build (Core ML palettized YOLO) | Adopt (MediaPipe-like via Core ML conv) | Build (palettized ViT-tiny) | Skip | Build (SD 1.5 ANE-optimized; experimental) |
| **Android (LiteRT + QNN delegate)** | Build (same int8 model, QNN delegate) | Adopt (MediaPipe Image Segmenter) | Adopt (MobileNetV3 via LiteRT) | Skip | Skip |
| **Snapdragon XR2 (QNN native)** | Build (student from chapter 03) | Build (EdgeSAM via AI Hub) | Build (hand-pose, body-pose) | Skip | Skip |

Each cell has a one-sentence rationale, a pointer to the shipping artefact (a model-card URL, an engine binary pointer, a `config.pbtxt` path), and a pointer to the peer who owns the serving operation.

### The template per cell

```yaml
cell:
  surface: jetson_orin_nx_16gb
  task: object_detection
decision: build
rationale: >
  Custom pedestrian detector for drone deployment; AI Hub Models' YOLO variant
  is tuned for handset, not for Jetson; latency bar is 25 ms p99 at 640x640;
  we need the int8 QAT recipe from exercise-01.
shipping_artefact:
  model_card: cv-registry.example.com/peddet-v4.6-jetson-orin-nx
  engine: s3://cv-engines/peddet-v4.6-orin-nx-trt10.4.engine
  config: deployment/triton/peddet/config.pbtxt
peers:
  serving_owner: ai-infra-mlops
  perf_owner_if_plugin_needed: ai-infra-performance
accuracy_baseline:
  coco_val_mAP: 0.521 (fp32 baseline)
  coco_val_mAP_compressed: 0.512 (int8 QAT + structured prune)
  per_slice: see eval_report_v4.6.md
latency_baseline:
  p50_ms: 14
  p95_ms: 22
  p99_ms: 24
  sustained_thermal_state: jetson_orin_nx_20W_mode_after_120s_warmup
mlperf_reference:
  benchmark: retinanet (closest proxy)
  our_number: 180 FPS
  public_number: 220 FPS (nearest MLPerf Edge submission)
  delta: -18%
  investigation_notes: "15% of the gap is our custom NMS plugin overhead; rest is tracker warmup."
```

That block, per cell, times the matrix, is the module's capstone artefact.

## How to decide per cell — build, adopt, or skip

Three questions, asked in order:

### 1. Does our product differentiate on this surface and task?

If the product's reason to exist on this surface is the *specific* detection / segmentation / VLM behaviour (industrial defect model, proprietary medical-imaging model, bespoke VLM on your document corpus), you **build**. The model is competitive advantage; adopting a generic version gives the generic version's quality.

If the task is generic (hand tracking, body pose, scene segmentation, text detection), you **adopt**. The vendor-provided model is likely as good or better than your in-house one, and its engineering cost is zero.

### 2. Is there a vendor-shipped asset that meets the bar?

If **build**, you still check whether a pre-optimised vendor asset (AI Hub Models, MediaPipe Tasks, OpenVINO Model Zoo, Core ML public models) can be the *starting point* that you fine-tune — "adopt the architecture + export path; swap the weights for ours". This is a middle ground between build and adopt; it is the most common honest answer.

If **adopt**, you are done; run the eval from [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) against your deployment slices to confirm. If the adopted model misses the bar, you demote to build.

### 3. Does the surface earn a planning slot this cycle?

Even if the task is build and the vendor asset is insufficient, the organisation may not have the engineering capacity to ship this cell. The honest answer is **skip for this cycle** with a planned date and an owning stakeholder. The failure mode is leaving the cell blank — the status is implicit and the team drifts into half-shipping it.

## Boundary table — peer handoffs the matrix enumerates

For every "build" cell, the matrix names the peers:

| Role | What they do for this cell |
|---|---|
| CV engineer (this role) | Compression recipe, runtime choice, accuracy / latency / energy report, model card |
| `ai-infra-performance` (peer, level 30) | Custom TensorRT plugins, custom HTP / HVX / Metal kernels, fused-op authoring |
| `training-pipeline-engineer` (peer, level 25) | QAT / distillation training-run infrastructure, FSDP / DeepSpeed / mixed-precision |
| `ai-infra-mlops` (peer, level 25) | Serving fleet operation (Triton, OVMS), canary rollout, SLO monitoring |
| `model-evaluation-engineer` (peer, level 30) | Statistical rigour under compression; benchmark methodology library |
| `fine-tuning-engineer` (peer, level 30) | Generative-model post-training depth; reward-model-aware distillation |
| `ai-eval-engineer` (peer, level 30) | App-layer VLM eval downstream of the model |
| `ai-risk-engineer` (peer, level 25) | Risk-register entry for the deployed compressed model |

The matrix carries these handoffs explicitly per cell. The failure pattern is a cell where the handoff is implicit — the compressed VLM for the datacenter is nominally this role's artefact, but the int4 kernels are actually `ai-infra-performance`'s and the quantization methodology is actually `model-evaluation-engineer`'s, and nobody wrote that down.

## The `ai-infra-performance` boundary — one more time

Across chapters 05, 07, and this one, the same line recurs: the CV engineer **adopts** vendor stacks (TensorRT, OpenVINO, Core ML, LiteRT, QNN) and **does not author** low-level kernels (CUDA, Metal, HVX, HTP intrinsics) or framework plugins (TensorRT `IPluginV2DynamicExt`, QNN custom ops, Core ML custom layers). Those are [`ai-infra-performance`](../../../ai-infra-performance-learning/)'s workstream. The CV-side artefact is a **contract**: inputs, outputs, numerical spec, test set, SLA. The peer delivers; the CV engineer integrates.

The failure pattern is the CV engineer who, under schedule pressure, hand-rolls a CUDA kernel in their spare cycles. The staff-altitude practice is to file the plugin request as the first thing in week one; the peer delivers in week three with proper testing; the model ships in week four at the original quality. The alternative — a bespoke kernel with a hidden numerical bug — is the thing that fails at a customer site six months later and burns a quarter of trust.

## What the role ships from this chapter

- `mlperf_anchored_report.md` — the cross-vendor benchmark report, per device per workload per scenario, with the delta vs the public MLPerf submission.
- `build_vs_adopt_matrix.md` — the full matrix with per-cell YAML blocks.
- `edge_deploy_decision_memo.md` — a 2–3 page executive summary the sponsoring VP of engineering signs: what we ship, what we skip, who owns what, what the risks are.

Together with chapters 02–07's per-vendor artefacts, those three documents are the module's governance surface. They are what makes the CV portfolio deployable across the device fleet and defensible to a sponsoring executive.

## Summary

- MLPerf Inference is the cross-vendor comparison framework; its four scenarios (single-stream / multi-stream / server / offline) define what a "latency number" means.
- Run MLPerf-shaped workloads internally to sanity-check your deployment against public submissions, even without submitting to the leaderboard.
- The build-vs-adopt matrix is the staff-altitude capstone: per surface × per task, decide build / adopt / skip, with explicit rationale, shipping artefact, peer owners, and accuracy / latency baseline.
- Decision rule: build if differentiating, adopt if generic, skip if not in scope. Each cell has a one-sentence why.
- The `ai-infra-performance` boundary applies across every vendor: adopt the stack, hand off the kernels.
- Shipping artefacts from this chapter: the MLPerf-anchored report, the matrix, and the executive memo that packages the module's conclusions for the VP signature.
- Module deliverables, all together: quantization recipe (chapter 02), pruning + distillation plan (chapter 03), ONNX export contract (chapter 04), TensorRT + Triton + DeepStream recipes (chapter 05), OpenVINO + Core ML + MLX + LiteRT + MediaPipe port plan (chapter 06), Qualcomm AI Hub + QNN recipe (chapter 07), MLPerf-anchored benchmark + build-vs-adopt matrix (chapter 08). That is what makes a CV portfolio shippable across the edge fleet.
