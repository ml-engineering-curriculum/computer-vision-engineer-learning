# Intel, Apple, and Cross-Mobile Stacks — OpenVINO, Core ML + MLX, LiteRT + MediaPipe

## Why this matters

NVIDIA is not the only place CV runs. Industrial-camera NUCs, factory-floor Intel-based appliances, kiosks, and most laptops ship Intel CPU + iGPU + (recently) NPU — the OpenVINO target. Every iPhone, iPad, and Mac in the field runs CV against the Apple Neural Engine via Core ML, and researchers / app builders now run on-Mac generative models through [MLX](https://github.com/ml-explore/mlx). Android handsets across Snapdragon / MediaTek / Exynos / Google Tensor are cross-vendor; the Google-maintained bridge is [LiteRT](https://ai.google.dev/edge/litert) (formerly TensorFlow Lite) with hardware delegates, and [MediaPipe](https://ai.google.dev/edge/mediapipe) is Google's higher-level CV / ML Solutions layer on top of it.

A staff-altitude CV engineer who ships beyond NVIDIA owns these three stacks at engineering depth. This chapter is the depth; chapter 07 covers Qualcomm's own stack (QNN / Hexagon / AI Hub) in detail because Snapdragon is enough of the market to deserve its own chapter.

## OpenVINO — the Intel path

### What OpenVINO is

[OpenVINO](https://docs.openvino.ai/) (Open Visual Inference and Neural network Optimization) is Intel's inference stack targeting x86 CPU, Intel integrated GPU (Iris / Arc), and the newer Intel NPU (Meteor Lake, Lunar Lake, Arrow Lake). It has a model format (OpenVINO IR: a `.xml` graph + `.bin` weights) and a runtime that dispatches across those devices via the `AUTO` or explicit device plugin.

The flow:

```
PyTorch / ONNX / TF / PaddlePaddle → OpenVINO Model Converter (OVC)
   → OpenVINO IR (.xml + .bin)
   → openvino.runtime.Core().compile_model(..., device_name="CPU"|"GPU"|"NPU"|"AUTO")
   → infer()
```

The `AUTO` device plugin is Intel's version of "pick the fastest target available"; `MULTI` runs on more than one device concurrently; `HETERO` splits a model across devices by op.

### Compiling and benchmarking

```python
# Illustrative — API is OpenVINO 2024.x
import openvino as ov

core = ov.Core()
model = core.read_model("model.xml")  # or directly from ONNX
compiled = core.compile_model(model, device_name="GPU", config={
    "PERFORMANCE_HINT": "THROUGHPUT",  # or "LATENCY"
    "CACHE_DIR": "./ov_cache",
})

infer_req = compiled.create_infer_request()
infer_req.infer({0: input_tensor})
output = infer_req.get_output_tensor(0).data
```

The CLI `benchmark_app` is the standard latency / throughput harness; it reports both throughput and latency across varying streams:

```bash
benchmark_app -m model.xml -d GPU -hint latency -niter 1000
```

For throughput, `-hint throughput` lets OpenVINO pick its own stream count; for latency, it pins to a single-stream single-infer-request.

### NNCF — the quantization bridge

Chapter 02 introduced [NNCF](https://github.com/openvinotoolkit/nncf); on the deploy side, the NNCF-quantized model is consumed by OpenVINO directly. The common path:

```python
import nncf
import openvino as ov

model = ov.Core().read_model("model.xml")

def transform_fn(data_item):
    return data_item[0]   # map DataLoader -> model input

calibration_dataset = nncf.Dataset(my_dataloader, transform_fn)
quantized_model = nncf.quantize(model, calibration_dataset,
                                preset=nncf.QuantizationPreset.PERFORMANCE)
ov.save_model(quantized_model, "model_int8.xml")
```

The two important NNCF presets:

- `PERFORMANCE` — symmetric int8 everywhere; best latency; works on most CV backbones.
- `MIXED` — asymmetric activations, symmetric weights; more robust on activation-outlier-heavy models (transformers).

### Intel NPU — the Meteor Lake-era target

The Intel NPU (also referred to as AI Boost / Intel AI Engine depending on marketing generation) is the dedicated neural accelerator in Meteor Lake (Core Ultra 1st gen), Lunar Lake, and Arrow Lake processors. Characteristics worth knowing:

- Low-power on-die accelerator, not a dGPU replacement.
- OpenVINO targets it as `device_name="NPU"`.
- Prefers static shapes and int8 weights; dynamic shapes may trigger CPU fallback.
- Op coverage is improving but narrower than CPU / GPU — always validate the "model compiles" step on NPU first, before trusting latency numbers.

The NPU is the right target for sustained-load, low-power on-device CV (always-on gaze detection, background body-pose, ambient segmentation) on modern Intel laptops. For a batch inference workload, CPU + GPU may still win.

### OpenVINO Model Server

For server-side deployment of OpenVINO models (industrial NUCs, kiosks, Xeon servers), [OpenVINO Model Server (OVMS)](https://github.com/openvinotoolkit/model_server) is the OpenVINO counterpart to Triton. It speaks the KFServing-style REST API and the gRPC API that Triton clients use (with some config adjustments). Useful when Triton is not the right fit and you want the same deployment pattern on an Intel-only fleet.

### What the role ships for Intel

- `model.xml` / `model.bin` — the IR, versioned.
- `nncf_calibration.yaml` — the calibration-set pointer (same discipline as [chapter 02](./02-quantization-fp16-int8-int4.md)).
- `benchmark_app` report per device (CPU / GPU / NPU / AUTO) with latency + throughput.
- `ovms_config.json` if the target is OVMS.
- Latency and accuracy delta vs the FP32 PyTorch baseline, slice-decomposed per [mod-108](../mod-108-cv-evaluation-robustness-and-safety/).

## Apple — Core ML + MLX

### Core ML — the on-device path

[Core ML](https://developer.apple.com/documentation/coreml) is Apple's on-device inference framework. The model format is `.mlmodel` (older) or `.mlpackage` (current, since Core ML 5), and the runtime dispatches across CPU, GPU, and the Apple Neural Engine (ANE) automatically. The model is consumed by Core ML in Swift / Objective-C from an iOS / iPadOS / macOS / watchOS / visionOS app.

The conversion tool is [`coremltools`](https://apple.github.io/coremltools/) — a Python library that converts from PyTorch (via `torch.jit.trace` or `torch.export`), ONNX, or TensorFlow / Keras. The shape:

```python
# Illustrative — coremltools 8.x.
import coremltools as ct
import torch

model = load_model().eval()
example = torch.randn(1, 3, 224, 224)
traced = torch.jit.trace(model, example)

mlmodel = ct.convert(
    traced,
    inputs=[ct.ImageType(name="image", shape=(1, 3, 224, 224),
                         scale=1/255., bias=[-0.485, -0.456, -0.406])],
    minimum_deployment_target=ct.target.iOS17,
    compute_units=ct.ComputeUnit.ALL,  # CPU + GPU + ANE
    convert_to="mlprogram",
)
mlmodel.save("Model.mlpackage")
```

Key properties:

- **`ImageType` input** bakes the image-pre-processing into the graph. The app passes a `CVPixelBuffer`; the Core ML pipeline does the normalise step. This avoids a CPU-side preprocessing step in the Swift code.
- **`compute_units`** — `ALL` lets Core ML choose per op; `CPU_AND_NE` restricts to CPU + ANE (useful for predictable latency); `CPU_ONLY` for debug.
- **`minimum_deployment_target`** — sets the opset. Newer targets (iOS 18) support newer ops (stateful models, int4 quantization, palettization).
- **`convert_to="mlprogram"`** — the modern format. The older `neuralnetwork` format is legacy.

### Core ML quantization and palettization

Core ML's quantization story is unique and worth understanding:

- **`linear_quantize_weights`** — int8 / int4 symmetric / asymmetric weight-only quantization, per-tensor or per-channel.
- **`palettize_weights`** — vector quantization: cluster weights into K centroids (K = 16, 32, ..., 64) and store weights as indices into a lookup table. Produces much smaller models at modest accuracy cost; Core ML 7+ supports **palettization** as a native inference path on the ANE.
- **`quantize_activations`** — activation quantization requires calibration data and iOS 17+.
- **Joint compression** — `linear_quantize_weights(palettize_weights(model))` lets you palettize *then* quantize per-cluster.

The right path for a shipping iOS CV app in 2024-2026 is typically "palettize + linear-quantize weights, FP16 activations, ANE target." The palettization step is the one most teams miss; it is the single biggest model-size win for iOS without an accuracy cliff.

The [`coremltools` optimize.torch` API](https://apple.github.io/coremltools/docs-guides/source/opt-whats-new.html) handles the quantization + palettization pipeline; model authors run it before conversion.

### ANE — the Apple Neural Engine

The [Apple Neural Engine](https://developer.apple.com/documentation/accelerate/ane) is the matrix-math accelerator in every A- / M-series SoC since A11 / M1. Characteristics worth knowing:

- Not programmable directly; Core ML is the only entry.
- FP16 and int8 kernels (int4 on newer silicon).
- Static-shape bias; dynamic shapes may fall back to CPU / GPU.
- Not benchmarkable in isolation — the Xcode "Performance" report in the ML Package editor is the primary tool; it shows per-op ANE / GPU / CPU dispatch.

A model that is "slow on iPhone" is often a model where most ops fall back off the ANE. The fix is usually architectural: stick to the op list the ANE supports, use static shapes, use FP16 activations.

### MLX — the on-Mac generative path

[MLX](https://github.com/ml-explore/mlx) is Apple's array framework for on-Mac training and inference, designed around the unified memory of M-series chips. It is not a Core ML replacement — Core ML is for shipping apps; MLX is for research, exploration, and running generative models on Mac workstations. For CV, MLX matters because:

- `mlx-vlm`, `mlx-lm`, and community libraries let you run VLMs and diffusion models on M-series silicon without the Core ML conversion step, at usable speed.
- MLX models can be prototyped on Mac and then converted to Core ML for shipping.
- For teams doing on-device generative CV (an iPhone app that runs SD 1.5 on the ANE), the dev loop is: research in MLX → compress + convert in `coremltools` → ship in the app.

The [Hugging Face `mlx-community`](https://huggingface.co/mlx-community) hosts the ported checkpoints. [`diffusers`](https://huggingface.co/docs/diffusers/) has MLX / Core ML backends for SD-family diffusion.

### What the role ships for Apple

- `Model.mlpackage` — the Core ML artefact, versioned.
- `coreml_benchmark.md` — Xcode's performance report, per-op dispatch table, p50 / p95 latency on a named device (A17 Pro / M3 / M4).
- `palettization_recipe.yaml` — the compression recipe used: palettization clusters, linear-quantize bits, activation precision, calibration set (if any).
- `ios_app_demo.swift` — a stub app or a `Playground` showing how the model is loaded and called.
- Accuracy delta per the [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) plan.

## Cross-mobile — LiteRT + MediaPipe

### LiteRT — the format and runtime

[LiteRT](https://ai.google.dev/edge/litert) is the rebranded name (since mid-2024) for what was TensorFlow Lite. The on-disk format is `.tflite` (FlatBuffers); the runtime is the LiteRT interpreter, which ships C++ / Java / Swift / Python / JavaScript bindings.

The input to LiteRT conversion is TensorFlow / Keras (native), JAX (via `jax2tf` → TFLiteConverter), or PyTorch (via the [AI Edge Torch](https://github.com/google-ai-edge/ai-edge-torch) converter). The AI Edge Torch path is now first-class: it compiles PyTorch models (with `torch.export`) to LiteRT, including quantization recipes.

```python
# Illustrative — AI Edge Torch converter.
import ai_edge_torch
import torch

model = load_model().eval()
sample = (torch.randn(1, 3, 224, 224),)
edge_model = ai_edge_torch.convert(model, sample)
edge_model.export("model.tflite")
```

For TensorFlow / Keras native:

```python
import tensorflow as tf

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_dataset_fn
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.int8
converter.inference_output_type = tf.int8
tflite_model = converter.convert()
open("model.tflite", "wb").write(tflite_model)
```

### Delegates — the hardware routing

The LiteRT interpreter runs ops on CPU by default; **delegates** route ops to hardware accelerators:

| Delegate | Hardware target | Notes |
|---|---|---|
| **GPU delegate** | Mobile GPU (Mali, Adreno, PowerVR, Apple) | OpenCL / Metal / OpenGL ES backend |
| **NNAPI delegate** | Android Neural Networks API — vendor NPU under NNAPI | Being deprecated in favor of LiteRT Next / direct delegates |
| **Hexagon delegate** | Qualcomm Hexagon DSP | QNN delegate is the newer path (chapter 07) |
| **Core ML delegate** | Apple ANE (iOS) | Lets LiteRT models run through Core ML |
| **XNNPACK delegate** | Optimised CPU inference (default) | FP32 and quantized paths; best CPU option on ARM |
| **Edge TPU delegate** | Google Coral Edge TPU | Niche; declining |

The deployment choice: one `.tflite` file; different delegates picked at runtime per device. The staff-altitude practice is to validate the model on the three delegates the product will use (XNNPACK on CPU as fallback, GPU delegate on common GPUs, device-specific delegate on NPU) and report latency per delegate.

### LiteRT quantization

LiteRT's quantization story is straightforward and well-documented:

- **Dynamic range quantization** — weights int8, activations FP32 at rest and quantized at inference. Lowest-effort rung.
- **Full int8 quantization with representative dataset** — the standard. 100–500 images to collect activation ranges.
- **int8 QAT** — via the TensorFlow Model Optimization Toolkit or AI Edge Torch's QAT API.
- **int16 activations + int8 weights** — the compromise rung for models where int8 activations lose accuracy.
- **float16 quantization** — half-size weights, FP32 activations; the "lazy" win for GPU delegate.

### MediaPipe — the solutions layer

[MediaPipe](https://ai.google.dev/edge/mediapipe) is the higher-level CV / audio / multimodal solutions stack on top of LiteRT. The current form is [MediaPipe Tasks API](https://ai.google.dev/edge/mediapipe/solutions/tasks) which ships ready-made solutions:

- Object Detection, Image Segmentation, Image Classification
- Pose Landmarker, Hand Landmarker, Face Landmarker, Face Detector
- Image Embedder, Image Generator (with Diffusers-backed solutions)
- Gesture Recognizer, Interactive Segmenter
- LLM Inference API (for on-device LLMs) and LLM-Based Vision tasks

Each solution bundles a `.task` file (a packaged LiteRT model plus metadata) and a client-side API in C++ / Java / Swift / Python / JavaScript. The CV-engineering move with MediaPipe:

- **For standard CV tasks on mobile**, prefer adopting a MediaPipe solution to building your own. Hand / face / pose landmarker is a solved problem; MediaPipe's models are well-optimized and hardware-aware.
- **For custom models**, use MediaPipe's [Model Maker](https://ai.google.dev/edge/mediapipe/solutions/model_maker) to produce a `.task` bundle, or ship a raw `.tflite` via LiteRT.

The build-vs-adopt framing of chapter 08 applies cleanly here: MediaPipe pose landmarker is "adopt"; custom "count-product-on-shelf" detector is "build".

### What the role ships for cross-mobile

- `model.tflite` — the LiteRT artefact.
- `delegate_benchmark.md` — p50 / p95 latency on XNNPACK / GPU delegate / vendor NPU delegate per device SKU.
- `representative_dataset.yaml` — the calibration-set contract (same as chapter 02).
- Android `app` / iOS `app` demo stubs or snippets.
- For MediaPipe: `custom_task.task` or an adopted solution name + version pin.
- Accuracy delta per [mod-108](../mod-108-cv-evaluation-robustness-and-safety/).

## When to use which — a pocket decision table

| Target | Primary stack | Secondary stack | When to use secondary |
|---|---|---|---|
| Intel laptop / NUC / industrial camera | OpenVINO + NNCF | ONNX Runtime + OpenVINO EP | When the app already uses ORT |
| Intel server / Xeon | OpenVINO Model Server | Triton with OpenVINO backend | When the fleet is mixed Intel / NVIDIA |
| iPhone / iPad / Apple Vision Pro | Core ML + `coremltools` | ONNX Runtime + CoreML EP | When reusing a Swift app that already uses ORT |
| Mac workstation (research / power user) | MLX | Core ML | Shipping to a Mac app ⇒ Core ML |
| Android handset (any vendor) | LiteRT with delegate | MediaPipe (if a solution fits) | Standard CV tasks (pose / hand / face) |
| Android handset (Qualcomm) | QNN (chapter 07) | LiteRT with QNN delegate | When the app otherwise uses LiteRT |
| Android automotive (Qualcomm-dominant) | QNN (chapter 07) | LiteRT | QNN gives better Hexagon utilisation |
| Browser / WebGPU | ONNX Runtime (WebGPU / WebNN) | LiteRT.js | Most tooling is ORT-side today |

## Where these stacks fail silently

- **Core ML models that silently fall off the ANE.** The model loads, inference runs, latency is 4× the Xcode predicted number. The fix is to check the Xcode performance report, identify the ops routed to CPU / GPU, and either rework the model or set `computeUnits = .cpuAndNeuralEngine`.
- **LiteRT int8 models that round differently per delegate.** A model that passes correctness-vs-float on XNNPACK may produce different outputs under the GPU delegate. The fix is per-delegate correctness tests, not just per-model.
- **OpenVINO NPU models that work on CPU and fail on NPU.** The NPU op coverage is narrower; dynamic shapes or unusual ops trigger fallback. `AUTO` hides this behind device-selection logic; explicit `device_name="NPU"` surfaces the failure.
- **Palettized Core ML models with regression on certain classes.** Palettization quantizes weights to a lookup table; some classes depend on fine-grained weight magnitudes and lose accuracy. Per-class accuracy tables (from [mod-108 chapter 04](../mod-108-cv-evaluation-robustness-and-safety/04-uncertainty-slices-and-significance.md)) catch this.
- **MediaPipe Tasks that drift from your eval set.** The adopted Tasks model is defined by its training distribution; if your product's images diverge (lighting, demographics, resolution), the task-provided model may underperform despite MediaPipe's benchmark numbers. The pass / fail bar is measured on **your** eval set, not the Tasks page.

## Summary

- Non-NVIDIA CV deployment runs on three stacks: OpenVINO (Intel CPU / iGPU / NPU), Core ML + MLX (Apple on-device + on-Mac), and LiteRT + MediaPipe (cross-mobile).
- OpenVINO is the Intel path; NNCF is its compression bridge; Model Server is its serving counterpart to Triton.
- Core ML with `coremltools` is the only on-device Apple path; palettization + linear quantization is the dominant model-size-reduction trick; the ANE is the target to stay on.
- MLX is Apple's on-Mac research path for generative CV; it typically precedes a Core ML conversion for shipping.
- LiteRT is the cross-mobile format; delegates route ops to hardware; MediaPipe Tasks lets you adopt common CV solutions rather than build.
- The staff-altitude practice is to pick one stack per target, validate on the real device, and report latency + accuracy per delegate / compute unit.
- Next chapter: Qualcomm — AI Hub + QNN SDK + Hexagon NPU for Snapdragon.
