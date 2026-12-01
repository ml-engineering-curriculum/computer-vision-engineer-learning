# NVIDIA Stack — TensorRT, Torch-TensorRT, Triton, DeepStream, Jetson Orin / Thor

## Why this matters

NVIDIA is the dominant deployment surface for CV in both datacenter and edge: the same company that ships the GPUs the models train on ships the compiler ([TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/latest/)), the in-PyTorch bridge ([Torch-TensorRT](https://pytorch.org/TensorRT/)), the serving plane ([Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/latest/)), the video-analytics SDK ([DeepStream](https://developer.nvidia.com/deepstream-sdk)), and the edge modules ([Jetson Orin](https://developer.nvidia.com/embedded/jetson-orin) family, and the robotics-focused [Jetson Thor](https://developer.nvidia.com/embedded/jetson-thor) line). Shipping a CV portfolio inside this stack is an expected baseline competency for the role.

The staff-altitude practice is to pick the depth per model, per target, per peer-boundary:

- **TensorRT** builds optimised inference engines from ONNX. The engine is per-SKU — an engine built on H100 does not necessarily run on A10G, let alone Jetson. The CV engineer picks the build flags and the precision; the `ai-infra-performance` peer owns plugin / fused-op authoring when a custom op is needed.
- **Torch-TensorRT** stays in the PyTorch API and compiles subgraphs to TensorRT under the hood. Right choice when you want one codebase from training to serving.
- **Triton** serves the engines (and other framework artefacts) with a stable API, dynamic batching, concurrent model execution, and ensembles. The `ai-infra-mlops` peer operates Triton; the CV engineer authors the `config.pbtxt`.
- **DeepStream** is the video-analytics pipeline — GStreamer-based, built around a primary inference engine (GIE), optional secondary GIE classifiers, trackers, and tiler / overlay / broker sinks. The right tool when the shape of the problem is "N RTSP cameras in, M events out".
- **Jetson** is where the same stack goes on-device. The engine compile and benchmark loop is nearly identical; the available compute, memory, and power envelope are not.

## TensorRT — the engine

### What TensorRT actually does

TensorRT consumes an ONNX graph (or a native API-built graph) and produces a serialised **engine** for a specific SKU and precision. The optimisations include:

- **Layer and tensor fusion** — a fuser merges Conv + Bias + ReLU into a single kernel, concats into nothing, elementwise ops into the preceding compute op.
- **Precision selection** — per-layer precision: FP32 / FP16 / BF16 / int8 / FP8 (on Hopper+). You can request a mixed-precision policy.
- **Kernel auto-tuning** — picks the fastest kernel per op per shape per SKU from the TensorRT kernel library (CUTLASS-derived and hand-tuned).
- **Memory re-use** — a static memory planner for the graph; the engine has a known working-set size.

The build cycle:

```bash
# Using trtexec, the reference CLI.
trtexec \
    --onnx=model.onnx \
    --saveEngine=model.engine \
    --fp16 \
    --builderOptimizationLevel=5 \
    --minShapes=images:1x3x640x640 \
    --optShapes=images:8x3x640x640 \
    --maxShapes=images:16x3x640x640 \
    --calib=calib.cache  # if int8 via implicit path
```

For int8 PTQ via the recommended Q/DQ path, the model.onnx already contains `QuantizeLinear` / `DequantizeLinear` nodes from `torchao` / TensorRT Model Optimizer, and the build command adds `--int8 --fp16` (both flags — TRT uses FP16 for the ops it cannot int8ify).

For int8 via the older implicit path, TensorRT runs its own calibrator over your dataset at build time and caches the per-tensor scales in `calib.cache`. New builds should prefer Q/DQ.

### Shape profiles — the engine is per-shape too

TensorRT engines have **optimization profiles** that describe the (min, opt, max) shape ranges the engine is built for. You get the best kernel selection at the `opt` shape; the `min` and `max` are fallback kernels. Three practical consequences:

- Build with the **production** shape as the `opt` shape, not with `(1, 3, 224, 224)` out of habit.
- The profile determines whether the engine can handle dynamic batch at all. No profile ⇒ the engine is single-shape.
- If you serve many resolutions, you may need multiple profiles or multiple engines. Triton's dynamic batching + preferred batch sizes interact with this choice.

### Precision — what to request

- `--fp16` — safe on Volta+. Usually free accuracy win on Ampere / Hopper; sometimes requires a few layers kept in FP32 to prevent overflow (TensorRT lets you set `layerPrecision`).
- `--bf16` — Hopper+. Preserves FP32 exponent range.
- `--int8` — requires Q/DQ nodes (preferred) or an `IInt8Calibrator` (legacy). Pair with `--fp16` to keep non-quantized layers fast.
- `--fp8` — Hopper+ only. Via TensorRT-LLM / Model Optimizer; primarily useful for transformer-heavy CV models and VLMs.
- `--best` — tells TensorRT to pick the fastest precision per-layer under a given numerical-tolerance policy. Useful for quick exploration; not a substitute for a defended per-layer precision policy.

### TensorRT Model Optimizer

[NVIDIA TensorRT Model Optimizer](https://github.com/NVIDIA/TensorRT-Model-Optimizer) is the newer unified toolkit for quantization (INT8, INT4, FP8), sparsity (2:4 structured), and distillation targeted at TensorRT / TensorRT-LLM. For a VLM going to a Jetson AGX Orin or an H100, this is usually the lowest-friction entry to the ladder: `mto.quantize(...)` → ONNX export → `trtexec`.

### When TensorRT needs a custom plugin

TensorRT has broad op coverage, but production CV ends up with custom ops: detection NMS variants, fused post-processing, custom attention. When a model has an op TensorRT does not support out of the box, the fix is a **custom plugin** written in CUDA against the TensorRT plugin API. **This is the `ai-infra-performance` peer's workstream**. The CV engineer's job is to:

1. Identify the missing op (TRT build log will say `ERROR: UNSUPPORTED_NODE: Assertion failed: ...`).
2. Decide whether to rework the model (replace the op with a supported composition) or ask for a plugin.
3. Hand off the plugin request with a contract: input / output signatures, expected numerical behaviour, test set that the plugin must pass.

Do not author custom CUDA plugins in the CV track unless you have explicit peer coverage. The role pays for the peer's expertise here.

## Torch-TensorRT — staying in PyTorch

[Torch-TensorRT](https://pytorch.org/TensorRT/) is the in-PyTorch compile path: `torch_tensorrt.compile(model, inputs=..., enabled_precisions={torch.float16, torch.int8}, ...)`. Under the hood, it partitions the module into TRT-supported subgraphs (which it compiles to TRT engines) and PyTorch-native fallback subgraphs (which stay in eager / `torch.compile`). The returned module is a PyTorch module; your training-eval-deploy code is one file.

Use Torch-TensorRT when:

- You want a single artefact for dev / eval / prod.
- The deployment surface is NVIDIA-only and you do not need the full Triton feature set.
- You are iterating fast and don't want to maintain an ONNX intermediate.

Prefer the explicit `trtexec` + Triton path when:

- You have non-PyTorch consumers.
- You need engines portable across minor TRT upgrades.
- You need the `config.pbtxt` features Triton provides (dynamic batching, ensembles, instance groups).

Both paths are legitimate; the decision is about surface area, not performance.

## Triton Inference Server — the serving plane

[Triton Inference Server](https://docs.nvidia.com/deeplearning/triton-inference-server/latest/) is NVIDIA's open-source, framework-agnostic serving plane. It consumes TensorRT engines, ONNX, TorchScript, TensorFlow SavedModel, Python models, and others, and serves them via gRPC / HTTP / REST with a stable API. Features worth naming:

- **Dynamic batching** — Triton accumulates concurrent single-request inferences up to a `preferred_batch_size` and dispatches as a batch. This is often the single largest throughput win.
- **Instance groups** — multiple copies of a model served concurrently per device; lets you saturate a GPU.
- **Model ensembles** — a graph of Triton models: preprocess → detect → NMS → track, composed server-side without round-trips.
- **Business Logic Scripting (BLS)** — Python-model backends that call other Triton models; useful for the control-flow glue in a detection pipeline.
- **Model Analyzer** — a sweep tool ([`triton-model-analyzer`](https://github.com/triton-inference-server/model_analyzer)) that automatically profiles (batch size × instance count × dynamic-batching delay) and tells you the Pareto-optimal setting for your SLA.

### `config.pbtxt` — the deployment contract per model

```protobuf
# yolov8m-int8/config.pbtxt
name: "yolov8m_int8"
platform: "tensorrt_plan"
max_batch_size: 16

input [{
  name: "images"
  data_type: TYPE_FP16
  dims: [3, 640, 640]
}]

output [{
  name: "detections"
  data_type: TYPE_FP16
  dims: [8400, 85]
}]

instance_group [{
  count: 2
  kind: KIND_GPU
}]

dynamic_batching {
  preferred_batch_size: [4, 8]
  max_queue_delay_microseconds: 2000
}

model_warmup [{
  name: "warmup_batch_8"
  batch_size: 8
  inputs { key: "images" value { data_type: TYPE_FP16 dims: [3, 640, 640] zero_data: true } }
}]
```

That `config.pbtxt` is the CV engineer's deliverable to the `ai-infra-mlops` peer. The peer operates the Triton deployment; the engineer owns the config.

### Ensembles — composing a CV pipeline server-side

A detection pipeline is rarely one model. The `ensemble_scheduling` config composes:

```protobuf
name: "detect_track_pipeline"
platform: "ensemble"
max_batch_size: 8
input [{ name: "image" data_type: TYPE_UINT8 dims: [-1, -1, 3] }]
output [{ name: "tracks" data_type: TYPE_FP32 dims: [-1, 7] }]
ensemble_scheduling {
  step [
    { model_name: "preproc"   input_map { key: "raw" value: "image" }
                              output_map { key: "nchw" value: "nchw" } }
    { model_name: "yolov8m_int8"  input_map { key: "images" value: "nchw" }
                                  output_map { key: "detections" value: "raw_det" } }
    { model_name: "nms_py"     input_map { key: "raw_det" value: "raw_det" }
                               output_map { key: "boxes" value: "boxes" } }
    { model_name: "tracker_py"   input_map { key: "boxes" value: "boxes" }
                                 output_map { key: "tracks" value: "tracks" } }
  ]
}
```

The ensemble avoids one network round-trip per sub-model and makes the pipeline atomic from the client's point of view. For latency-sensitive video inference it is a large win.

### Model Analyzer — don't hand-tune this

[Model Analyzer](https://github.com/triton-inference-server/model_analyzer) sweeps the deployment-config space and reports the Pareto frontier. The typical flow:

```bash
model-analyzer profile \
    --model-repository=./models \
    --profile-models=yolov8m_int8 \
    --run-config-search-mode=quick \
    --output-model-repository-path=./tuned
```

The output is a report with p50/p90/p99 vs throughput for each candidate `(instance_count, max_batch_size, max_queue_delay)`. Pick the one that sits on the frontier closest to your SLA; attach the report to the model card.

## DeepStream — multi-stream video analytics

[DeepStream](https://developer.nvidia.com/deepstream-sdk) is NVIDIA's GStreamer-based SDK for scalable multi-stream video analytics. The shape of the problem it solves: N RTSP cameras in, hardware-decode in nvcodec, batch-across-streams, inference with a TensorRT engine, track, overlay, send events to Kafka / message broker. On a single Jetson AGX Orin or server GPU, DeepStream can run many 1080p30 streams concurrently.

### The pipeline shape

```
nvstreammux (batch N streams)
  → nvinfer (primary GIE: detection)
  → nvtracker (NvDCF / IOU / DeepSORT)
  → nvinfer (secondary GIE: classification per detection, optional)
  → nvdsanalytics (line-crossing, ROI, zone counts)
  → nvmsgconv → nvmsgbroker (Kafka / MQTT / Azure IoT Hub)
  + nvdsosd (on-screen display) → encoder → RTSP out (optional)
```

The YAML / INI configuration (DeepStream's `deepstream-app` reference) declares the pipeline declaratively; a custom pipeline is Python / C++ via `pyds` / GStreamer bindings.

### What DeepStream wins you

- **Hardware video decode / encode** via NVDEC / NVENC. The video path never leaves GPU memory.
- **Multi-stream batching across sources** — N cameras are batched into a single inference call.
- **Low-latency tracker** written against the DS ABI (`nvtracker` plugin API).
- **Composable analytics plugins** — line-crossing, zone-counting, ANPR via NVIDIA Metropolis reference apps.

### Where the role draws the line

The CV engineer:

- Picks the detector (YOLOv8-m int8, DINO-DETR, etc.) and compiles the TensorRT engine for the GIE.
- Writes the `config_infer_primary.txt` (the GIE's TensorRT + preprocessing config).
- Picks the tracker and its config.
- Defines the event schema (what nvmsgconv emits).

The `ai-infra-mlops` peer / platform team operates the GStreamer pipeline and the broker infrastructure. The `ai-infra-performance` peer writes any custom GIE plugins (e.g., a custom NMS plugin for a non-standard detector).

## Jetson — the edge path

The [Jetson Orin family](https://developer.nvidia.com/embedded/jetson-orin) spans the Nano 4GB / 8GB, NX 8GB / 16GB, and AGX 32GB / 64GB — enough SKU spread to cover sub-$1K smart cameras up to AGX-class robotics compute. [Jetson Thor](https://developer.nvidia.com/embedded/jetson-thor) is the newer robotics-focused generation on the Blackwell architecture. The shipping story on all of them is the same: TensorRT engines compiled for the target device.

### The JetPack dependency chain

JetPack is the bundled software stack: L4T (Ubuntu-based OS), CUDA, cuDNN, TensorRT, DeepStream, Multimedia API. Every CV deployment pins:

- JetPack version (e.g., JetPack 6.0).
- TensorRT version (ships with JetPack; also installable standalone).
- CUDA + cuDNN version.
- DeepStream version if used.

Engines must be built **on the same TensorRT version** as the deployment target. A TRT 10.4 engine will not load on a TRT 9.x device.

### The build-vs-cross-compile question

Two viable approaches:

1. **Build on-device**: `trtexec` runs on the Jetson, builds the engine for the Jetson's specific GPU compute capability. Easy; slow; no CI integration.
2. **Cross-compile on a host**: build the engine in a container matching the Jetson's TRT / compute capability. Fast; requires infrastructure (the right container, the right GPU on CI); the standard path for production.

NVIDIA ships [L4T containers on NGC](https://catalog.ngc.nvidia.com/containers) that match the Jetson's version chain; CI engines are built in those containers and copied to the device.

### The thermal / power reality

Jetsons have **nvpmodel** (power modes) and **jetson_clocks** (lock to max). A production deployment picks a `nvpmodel` that meets the thermal envelope of the enclosure (15W / 20W / 40W for Orin NX; higher for AGX) and reports latency under the sustained thermal state at that mode. Reporting a cold-start, max-clock number on a model that will deploy at 15W is misleading.

### `jetson-stats`, `tegrastats`, `trtexec --dumpProfile`

The deployment toolkit for Jetson:

- [`jtop` / `jetson-stats`](https://github.com/rbonghi/jetson_stats) — a user-space profiler for GPU, CPU, EMC, PVA, DLA utilisation.
- `tegrastats` — the NVIDIA-supplied CLI with the same data.
- `trtexec --dumpProfile --dumpLayerInfo` — per-layer timing for the engine.

A deployment report on Jetson includes a 60-second `jtop` capture at steady state: GPU%, EMC%, power, SM clock, temperature. If the SM clock dropped, the model was thermal-throttled.

## Summary — what the role ships

For each NVIDIA-targeted CV model, the shipping artefact is:

- `model.onnx` with the opset / operator-allowlist contract from chapter 04.
- `build_engine.sh` — the `trtexec` invocation with pinned flags, shape profiles, precision.
- `model.engine` — the compiled, versioned engine (or a pointer to the built artefact per SKU: `model.a10g.engine`, `model.orin_nx.engine`).
- `config.pbtxt` — the Triton deployment spec.
- `model_analyzer_report.pdf` — the Pareto-frontier output for the Triton config.
- `deepstream_config.txt` (if DeepStream) — the GIE + tracker + analytics config.
- `jetson_benchmark.md` (if Jetson) — p50/p95/p99 latency, GPU%, power, temperature at sustained state.
- `card.yaml` — the compressed-model card: precision, calibration-set pointer, accuracy baseline, latency table, build-vs-adopt decision notes.

That stack is the NVIDIA-side of the build-vs-adopt matrix in chapter 08. Non-NVIDIA targets — Intel, Apple, cross-mobile, Qualcomm — are the next two chapters.

## Where the role draws the `ai-infra-performance` line

The CV engineer **adopts** TensorRT, Torch-TensorRT, Triton, and DeepStream. The CV engineer **does not author**:

- Custom CUDA kernels against raw CUDA / CUTLASS.
- Custom TensorRT plugins against the `IPluginV2DynamicExt` API.
- Fused-op authoring for a new detection head.
- SASS-level analysis of tensor-core utilisation.

Those live with the `ai-infra-performance` peer. The CV-side request is a **contract**: "I need a TensorRT plugin that implements `custom_rotated_nms` with these inputs, these outputs, this numerical spec, this test set, this SLA." The peer delivers the plugin; the CV engineer integrates it into the engine build.

The failure pattern on this boundary is the CV engineer authoring a half-working CUDA kernel under schedule pressure. The staff-altitude practice is to escalate early; a plugin request filed in week 1 is a plugin delivered in week 3 at proper quality, versus a hand-rolled kernel that ships with a hidden numerical bug in week 4.

## Summary

- NVIDIA's stack covers training through serving through edge: TensorRT compiles engines, Triton serves them, DeepStream wraps them into video-analytics pipelines, Jetson deploys them to the device.
- The engine is per-SKU and per-TRT-version; shape profiles pin the deployment shape. Int8 ships via Q/DQ nodes from `torchao` or TensorRT Model Optimizer.
- Triton's `config.pbtxt` is the deployment contract; Model Analyzer sweeps the config space; ensembles compose CV pipelines server-side.
- DeepStream is the right tool when the shape of the problem is multi-stream video with hardware decode and a broker output.
- Jetson deployment is the same TensorRT story with pinned JetPack / power-mode / thermal-envelope reporting.
- The `ai-infra-performance` boundary: the CV engineer adopts; the peer authors kernels and plugins.
- Next chapter: the non-NVIDIA surfaces — OpenVINO (Intel), Core ML + MLX (Apple), LiteRT + MediaPipe (cross-mobile).
