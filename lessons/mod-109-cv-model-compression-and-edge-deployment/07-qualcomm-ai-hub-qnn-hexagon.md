# Qualcomm AI Hub, QNN SDK, and Hexagon NPU — Snapdragon Deployment

## Why this matters

Snapdragon is the single most common Android-side SoC family, the dominant Windows-on-ARM CPU (Snapdragon X Elite), and the leading on-device AI accelerator in a large slice of XR headsets (Meta Quest 3, Snapdragon XR2 Gen 2), automotive compute (Snapdragon Ride), and IoT. A CV portfolio that ships to any of those surfaces touches Qualcomm silicon; the relevant stack is [Qualcomm AI Hub](https://aihub.qualcomm.com/) as the online compile-and-profile service, the [Qualcomm AI Engine Direct SDK ("QNN SDK")](https://www.qualcomm.com/developer/software/qualcomm-ai-engine-direct-sdk) as the native runtime, and the [Hexagon NPU](https://developer.qualcomm.com/software/hexagon-dsp-sdk) as the on-die accelerator that actually runs the model.

Separating Qualcomm into its own chapter — distinct from chapter 06's LiteRT+MediaPipe coverage — is deliberate: the LiteRT path with the QNN delegate is the *portable* path, but the *performant* path on Snapdragon is native QNN, and the staff-altitude practice is to know when to go native. AI Hub shortens the dev loop to the point where "compile a model for a Snapdragon device I don't own and profile it on a real device" is a 10-minute operation.

## The three artefacts to know

- **Qualcomm AI Hub**. A hosted service where you upload a model (PyTorch / ONNX / TFLite / native formats), pick a target device from Qualcomm's lab (Snapdragon 8 Gen 2 / 3, Snapdragon 8 Elite, 8cx Gen 3, X Elite, QRB5165, SA8295P, XR2 Gen 2, and so on), and get back a compiled model, a profile report, and (optionally) a validation report on real on-device numerical output. [`qai-hub` is the Python SDK](https://app.aihub.qualcomm.com/docs/).
- **QNN SDK (Qualcomm AI Engine Direct)**. The on-device runtime. The model is compiled offline (via AI Hub or the `qnn-*` CLI tools) into a format for a specific Hexagon version, then executed through QNN at runtime. The Python binding (`qnn-pytorch`) and C++ API are the production path.
- **Hexagon NPU**. The accelerator on the SoC. Different Snapdragon generations have different Hexagon versions (Hexagon v73 on 8 Gen 2, v75 on 8 Gen 3, v79 on 8 Elite — nomenclature varies by generation). Models compiled for one Hexagon version are not necessarily deployable on another; the AI Hub compile step is per-target.

## The AI Hub workflow

The typical path from a PyTorch model to a Snapdragon deployment:

```python
# Illustrative — qai-hub Python API.
import qai_hub as hub
import torch

model = load_model().eval()
example = torch.randn(1, 3, 224, 224)

# 1. Trace / export the model (PyTorch -> TorchScript or ONNX).
traced = torch.jit.trace(model, example)

# 2. Pick a target device from AI Hub's device lab.
device = hub.Device("Samsung Galaxy S24 (Snapdragon 8 Gen 3)")

# 3. Submit a compile job.
compile_job = hub.submit_compile_job(
    model=traced,
    device=device,
    input_specs={"image": (1, 3, 224, 224)},
    options="--target_runtime qnn_context_binary --quantize_full_type int8",
)
compiled_model = compile_job.get_target_model()

# 4. Submit a profile job on the same real device.
profile_job = hub.submit_profile_job(
    model=compiled_model,
    device=device,
)
print(profile_job.download_profile())  # execution profile (per-op latencies, NPU/CPU/GPU dispatch, memory)

# 5. Submit an inference job for numerical validation.
inference_job = hub.submit_inference_job(
    model=compiled_model,
    device=device,
    inputs={"image": [example.numpy()]},
)
outputs = inference_job.download_output_data()
```

The output of this loop is a `.bin` / `.so` / `.dlc` (depending on target runtime) ready for deployment, plus a profile report that tells you per-op where the time went — NPU, GPU, CPU, or (worst case) fallback.

Four target-runtime options worth knowing:

- `qnn_context_binary` — a binary for the QNN runtime on-device. Fastest inference; HTP (Hexagon Tensor Processor) native.
- `qnn_lib_aarch64_android` — a shared library you link into an Android app.
- `tflite` — a `.tflite` model compiled through the AI Hub pipeline; consumed by the LiteRT runtime with the QNN delegate.
- `onnx` — an ONNX model optimized for QNN via the ONNX Runtime QNN EP.

The staff-altitude choice is usually "QNN context binary for the Android SDK" or "LiteRT + QNN delegate" — the former gives better Hexagon utilisation; the latter reuses the LiteRT runtime (one SDK across more devices). Both are legitimate; the build-vs-adopt matrix in chapter 08 resolves the choice per product.

## The Qualcomm AI Hub Models zoo

[Qualcomm AI Hub Models](https://github.com/quic/ai-hub-models) is a maintained catalogue of pre-optimised models targeted at Snapdragon, with numbers on specific devices. Classification backbones (ResNet, EfficientNet, MobileNet), detectors (YOLO variants, DETR), segmentation (FastSAM, Segformer, DeepLabV3), pose, VLMs, LLMs, diffusion UNets — and each has a compile-ready recipe and published latency / energy numbers per supported device.

The adoption decision:

- **Adopt** when the AI Hub Model matches your deployment: same architecture, same input shape, same accuracy bar. Hours of work vs weeks.
- **Fork and fine-tune** when the AI Hub Model matches architecturally but needs to be fine-tuned on your data. The export + compile path is reused; only the weights are new.
- **Build** when the architecture is custom (the compressed-and-distilled student from chapter 03) or the task is bespoke.

This is the same build-vs-adopt framing the rest of the module uses; AI Hub Models is the Qualcomm-side catalogue it reads from.

## The Hexagon NPU — what it likes and what it hates

The Hexagon Tensor Processor (HTP) is the NPU part of the Hexagon DSP architecture. Characteristics that shape the model design:

- **Int8 and int16 kernels** dominate. FP16 support exists but int8 is where the HTP throughput wins live.
- **Static shapes strongly preferred**. Dynamic shapes may trigger CPU fallback or re-compilation per shape.
- **Op coverage is finite**. The [HTP supported-ops list](https://docs.qualcomm.com/bundle/publicresource/topics/80-63442-50/supported_onnx_ops.html) is explicit; ops outside it fall back to CPU and kill latency.
- **Memory is tight**. The on-chip tightly-coupled memory (TCM) is on the order of a few MB; activations that spill to DDR are slow. Smaller models with fewer activations win disproportionately.
- **Depthwise-separable convolutions are fast**. MobileNet-family primitives are native-friendly; large-kernel convs and attention require more care.
- **Attention kernels** are supported on newer HTP generations but may require specific layer shapes.

The practical consequence: a model designed for datacenter inference (ViT-L/14 at 384×384) ported naively to the Hexagon NPU will likely spend most of its time on CPU fallback. The design discipline — especially for a bespoke student from chapter 03 — is to target an architecture the HTP likes: mobile-friendly backbones (MobileNet, MobileViT, LeViT, EfficientFormer), static shapes, int8 quantization from day one, op list aligned to HTP's supported set.

## Quantization on QNN

QNN's quantization is **PTQ with per-tensor or per-channel scales**, with int8 weights and int8 / int16 activations. The AI Hub compile step accepts a quantization specification:

```python
compile_job = hub.submit_compile_job(
    model=traced,
    device=device,
    input_specs={"image": (1, 3, 224, 224)},
    options=" ".join([
        "--target_runtime qnn_context_binary",
        "--quantize_full_type int8",
        "--quantize_io int8",          # also quantize the graph I/O
        "--num_calibration_samples 500",
    ]),
    calibration_data={"image": calibration_tensors},   # 100-1000 samples from the calibration-set
)
```

The calibration data follows the same discipline as chapter 02: 500–2000 representative samples, slice-balanced, disjoint from eval. If the model was pre-quantized in `torchao` or NNCF, the Q/DQ-decorated ONNX also round-trips through AI Hub (the compile step preserves the quantization scales).

QAT on QNN targets is possible but infrastructural — the training-time fake-quant has to simulate the target's rounding mode, zero-point placement, and activation precision. Vendor-specific QAT paths exist in the Qualcomm AIMET toolkit (see below); the common practice is PTQ with a good calibration set, and QAT only when PTQ accuracy is unacceptable.

## AIMET — the Qualcomm compression toolkit

[AI Model Efficiency Toolkit (AIMET)](https://github.com/quic/aimet) is Qualcomm's open-source compression library (PTQ, QAT, pruning, cross-layer equalisation, bias correction, adaptive rounding). It is the Qualcomm-side counterpart to NNCF and TensorRT Model Optimizer; its outputs target the QNN compile path.

Notable features for CV:

- **[CLE — Cross-Layer Equalization](https://arxiv.org/abs/1906.04721)** ([Nagel et al., ICCV 2019](https://arxiv.org/abs/1906.04721)). Pre-quantization transform that redistributes weight ranges across adjacent layers to make quantization tighter.
- **[Bias Correction](https://arxiv.org/abs/1906.04721)**. Companion technique; absorbs quantization-induced bias into the next layer's bias term.
- **[AdaRound](https://arxiv.org/abs/2004.10568)** (Nagel et al., ICML 2020). A learned-rounding scheme that beats nearest-rounding at int8 PTQ.
- **QAT with range-learning**. Learns the quantization ranges jointly with the model weights.

For a CV model with stubborn PTQ accuracy loss on Hexagon, the AIMET recipe is: CLE → Bias Correction → AdaRound → (if still off) short QAT. This is a well-worn path and often recovers the accuracy without going full QAT.

## Snapdragon-specific deployment surfaces

### Android handsets (smartphone)

The common case. Target device = Snapdragon 8 Gen 2 / 3 / Elite / Gen 4. SDKs: QNN via the Qualcomm AI Engine Direct SDK, or LiteRT with the QNN delegate. MediaPipe Tasks that target Hexagon are a legitimate adopt path when they exist. Reporting: per-device latency (not just "on Snapdragon 8 Gen 3"), thermal state after 60–120 s sustained, battery draw if long-running.

### Snapdragon XR2 Gen 2 (Meta Quest 3 / 3S, other XR headsets)

The target is the on-device perception pipeline — hand tracking, eye tracking, body pose, environmental understanding, passthrough enhancement. Latency budgets are XR-strict (model + overhead within the per-frame budget to hit 72 / 90 / 120 Hz). The Qualcomm AI Hub supports XR2 as a device; the compile + profile loop is the same. Important extras: energy is a per-frame concern (the headset has a small battery); thermal-dissipation is strict (the SoC is near the user's forehead).

### Snapdragon Ride (automotive)

The automotive stack targets SA8295P, SA8540P, SA8650P. The deployment story carries additional constraints from ISO 26262 functional safety, ASIL grading, and the automotive-certified Linux / QNX layer under the model — most of which is handed off to [mod-110 (perception for autonomous systems)](../mod-110-perception-for-autonomous-systems/) and the safety-certification team. The CV-engineering slice: the quantized int8 model that compiles against the automotive QNN build, the latency / energy / accuracy report, and the documentation hook into the ISO 26262 evidence slice.

### Snapdragon X Elite (Windows on ARM)

The newer Snapdragon laptop SoC. Target via QNN or via ONNX Runtime with the QNN EP. The deployment surface is Windows apps using ORT; LiteRT is less common here. The AI Hub supports the X Elite as a device for compile and profile.

### IoT / robotics — QCS and RB5 families

Snapdragon QCS6490, QCS8550, RB5 / RB3 Gen 2 platforms for smart cameras, drones, delivery robots. Targeted directly via QNN; AI Hub supports the common SKUs. The CV engineering is the same; the deployment envelope (fanless, often embedded Linux, often field-updated) shapes the artefact.

## What the role ships for Qualcomm

- `qnn_model.bin` (or `.dlc` / `.so`) — the compiled, target-specific artefact per device.
- `aihub_compile.py` — the parametrised compile-and-profile script with per-device run configs.
- `aihub_profile_report.pdf` — the downloaded per-device profile: per-op latency, HTP / CPU / GPU dispatch, memory, energy.
- `aimet_recipe.yaml` (if used) — the CLE / Bias Correction / AdaRound / QAT recipe.
- `representative_dataset.yaml` — the calibration-set contract.
- Android `app` or C++ integration snippet showing model load and inference through QNN.
- Accuracy delta per [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) sliced per deployment distribution.
- Energy report — mJ per inference or W-average at a stated FPS, under thermal steady state.

## Where Qualcomm paths fail silently

- **The AI Hub profile looks clean on Snapdragon 8 Gen 3 but ships on a Snapdragon 7 Gen 1 handset at 3× the latency.** Different Hexagon generations; benchmark on the *actual* device, not the flagship.
- **PTQ accuracy is fine on the dev model but off on the compiled binary.** The target's rounding or zero-point representation differs from the PTQ tool's. Run numerical-validation inference jobs on-device via AI Hub, not just the host-side `np.allclose` check.
- **Thermal throttling on handsets is more aggressive than on Jetson.** A phone running a model for 30 seconds ramps into throttling and drops clocks. If the model is always-on, benchmark at the thermal state after 10+ minutes of load, not 30 seconds.
- **Falling off the HTP onto CPU is latency-fatal.** A single unsupported op can quadruple end-to-end latency. The profile report shows per-op dispatch; a row of CPU ops in the middle of an otherwise-HTP graph is the smoking gun.
- **QNN delegate under LiteRT can fall back differently than native QNN.** Numbers from LiteRT-with-QNN-delegate are not the same as QNN native; do not conflate them in a comparison table.

## Where the role draws the `ai-infra-performance` line on Qualcomm

Analogous to the NVIDIA boundary (chapter 05):

- The CV engineer **adopts** AI Hub, QNN SDK, AIMET recipes.
- The CV engineer **does not author** Hexagon DSP intrinsics, HVX / HTP native kernels, or QNN custom op plugins in C++ against the HTP's internal ABI.

Those live with `ai-infra-performance` (peer, level 30) — on a Qualcomm-heavy deployment, that peer may have deeper Hexagon familiarity than TensorRT-plugin familiarity, and that's the right division. The CV-side request is still a contract: "I need an HVX kernel for this op, with these inputs, this signature, this numerical spec."

## Summary

- Snapdragon deployment is a first-class CV engineering target: smartphones, XR headsets, automotive compute, Windows laptops, IoT / robotics.
- **AI Hub** is the hosted compile-and-profile service — PyTorch / ONNX / TFLite in, QNN binary / LiteRT / ONNX out, with real-device profiles.
- **QNN SDK** is the on-device native runtime targeting the Hexagon NPU; **AIMET** is Qualcomm's compression toolkit (PTQ + CLE + Bias Correction + AdaRound + QAT).
- The Hexagon NPU prefers int8, static shapes, mobile-friendly architectures, and a restricted op set; designing against its constraints up-front saves days of debugging.
- **AI Hub Models** is Qualcomm's pre-optimised catalogue — the Qualcomm-side build-vs-adopt input.
- Benchmark on the actual target device, under sustained thermal state, with per-op dispatch visible — not on the flagship SKU at cold start.
- The `ai-infra-performance` boundary: the CV engineer adopts the stack; the peer authors native HTP / HVX kernels when needed.
- Next chapter: MLPerf Inference for cross-vendor comparison and the edge-deploy build-vs-adopt matrix.
