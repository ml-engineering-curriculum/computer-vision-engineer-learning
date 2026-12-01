# ONNX and ONNX Runtime — the Cross-Platform Baseline

## Why this matters

Every vendor stack in this module — TensorRT, OpenVINO, Core ML, LiteRT, QNN — can consume ONNX in some form. Shipping a model to a new target starts almost every time with "does the ONNX export load?" and "do all the ops have a native kernel on the Execution Provider we need?". When the vendor-specific path is not ready, when the target is too niche to justify a port, or when you need a sanity-check number against an optimised engine, **ONNX + ONNX Runtime** is the fallback. It is slower than the vendor-native path on every surface, but it is the only path that is portable in a legitimate sense.

The staff-altitude practice is to maintain the ONNX export as the **always-current** baseline and the vendor-specific engines as derived artefacts. If the ONNX export is broken, every downstream engine is at best stale and at worst wrong.

## What ONNX actually is

[ONNX (Open Neural Network Exchange)](https://onnx.ai/) is a graph format: a protobuf schema for a computational graph with named inputs, named outputs, named intermediate tensors, a list of operator nodes drawn from a versioned operator set ("opset"), and the weights as `initializer` tensors. The spec is at [`onnx/onnx` on GitHub](https://github.com/onnx/onnx) with the [opset-release notes](https://github.com/onnx/onnx/blob/main/docs/Changelog.md) documenting what each opset version adds.

The governing contracts for a shipping ONNX file:

- **Opset version**: the operator set the graph is written against (e.g., opset 17). Lower opsets are more portable; higher opsets have more ops. You pick the lowest opset that supports every op your model uses.
- **IR version**: the ONNX IR version (less commonly a concern; the exporter sets it).
- **Op list**: the specific ops the graph uses. Common CV concerns: `NonMaxSuppression`, `RoiAlign`, `GridSample`, `Resize` (with specific `mode`), `ScatterND`, `Einsum`, and anything in the `com.microsoft` domain (not portable to non-ORT consumers).
- **Shape inference**: whether every tensor has a known shape (or symbolic dim). Most consumers want full shape info.
- **External data**: for models over 2 GB, weights are stored in a separate file (protobuf has a 2 GB limit). Mind the export format.

[ONNX Runtime (ORT)](https://onnxruntime.ai/) is Microsoft's reference inference engine that consumes ONNX. It is a graph-optimiser + a scheduler that dispatches ops to **Execution Providers** (EPs). Each EP is a backend for one kind of hardware: CPU (default), CUDA, TensorRT, OpenVINO, DirectML, CoreMLExecutionProvider, NNAPI, QNN, ROCm, WebGPU, and so on. [The ORT EP list is here](https://onnxruntime.ai/docs/execution-providers/).

The important property: ORT falls back to the CPU EP for any op the target EP does not support. So "running on CUDA" does not mean "running every op on CUDA" — it means "running every supported op on CUDA, and silently copying tensors back and forth for the unsupported ones". That silent fallback is the most common source of surprise latency.

## The export path

The standard path for CV models in PyTorch:

```python
# Illustrative — API moves; check current PyTorch docs.
import torch

model = load_model_fp32().eval()
dummy = torch.randn(1, 3, 640, 640)

# Classical path (torch.jit.trace-based)
torch.onnx.export(
    model,
    dummy,
    "model.onnx",
    input_names=["images"],
    output_names=["detections"],
    dynamic_axes={
        "images": {0: "batch", 2: "height", 3: "width"},
        "detections": {0: "batch"},
    },
    opset_version=17,
    do_constant_folding=True,
)

# Dynamo-based path (newer; better coverage on some models)
torch.onnx.export(
    model, (dummy,),
    "model.onnx",
    dynamo=True,
    external_data=True,  # for >2GB models
)
```

The pragmatic tips:

- **Export from an evaluation-mode module**. Batch-norm / dropout in training mode will export the wrong graph.
- **Make the batch dimension dynamic**; often make spatial dims dynamic too. The target can always set them back; the reverse is harder.
- **Be explicit about input / output names**. Downstream consumers (Triton, Model Analyzer, TensorRT) use them.
- **Keep preprocessing and postprocessing outside the graph** unless there is a real reason to bake it in. If you do bake it in, use ops in the standard domain (no `com.microsoft.*`), and verify the ONNX-level reproduction against the PyTorch reference on a held-out set.
- **Use the newer Dynamo exporter for VLMs / dynamic-control-flow models**; use the classical tracing exporter for conv-net / transformer backbones with static control flow — it is more battle-tested for CV.
- **Validate** with [`onnx.checker.check_model`](https://onnx.ai/onnx/api/checker.html#onnx.checker.check_model) and [`onnx.shape_inference.infer_shapes`](https://onnx.ai/onnx/api/shape_inference.html). Then run the model through ONNX Runtime's CPU EP and compare output tensors against PyTorch on 100+ samples (`np.allclose` with a reasonable tolerance). This is the "does the export match" gate.

## The operator-allowlist contract

An ONNX export is a contract between the CV team (producer) and every target (consumer). The producer pins the opset and the operator set; the consumer validates it against the target's supported-op list. The contract is explicit:

```yaml
# contracts/onnx-export-v2.yaml
export:
  opset: 17
  ir_version: 10
  producer_pytorch: "2.4.0"
  dynamic_axes:
    images: [batch, height, width]
operators_allowed:
  - Conv
  - Gemm
  - MatMul
  - Softmax
  - LayerNormalization  # opset 17+
  - Resize              # mode: linear|nearest; coordinate_transformation_mode: pytorch_half_pixel
  - NonMaxSuppression   # center_point_box: 0
  - Gather
  - GatherND
  - Concat
  - Slice
  # ... exhaustive list
operators_forbidden:
  - com.microsoft.*     # not portable
  - Einsum              # not supported on many EPs
  - GridSample          # supported at opset 20; older EPs fallback to CPU
targets_validated_against:
  - ONNX Runtime 1.19 (CPU, CUDA, TensorRT EPs)
  - OpenVINO 2024.4
  - TensorRT 10.4
preprocessing_boundary: "input is NCHW float32 in [0, 1], ImageNet-normalized; colorspace RGB"
postprocessing_boundary: "output is raw detections before NMS-threshold-tune"
```

Every target in chapters 05–07 either validates against this contract or triggers a conversation. "The model does not work on OpenVINO" usually resolves to "the model uses an op forbidden by the contract" or "the target doesn't speak opset 17".

## The Execution Provider decision

For a shipping ONNX model, the EP choice depends on what you are doing:

| EP | Use when | Caveats |
|---|---|---|
| `CPUExecutionProvider` | Developer machine; CI; cross-platform fallback; ARM / x86 small-batch inference | Baseline; no accelerator; threading via `intra_op_num_threads` |
| `CUDAExecutionProvider` | Any NVIDIA GPU; development and CI on GPU | Decent kernels; not the fastest on NVIDIA — TensorRT is |
| `TensorRTExecutionProvider` | NVIDIA production via ONNX Runtime API | Lets you keep the ORT API and get TRT speed; chapter 05 covers the native TRT path |
| `OpenVINOExecutionProvider` | Intel CPU / iGPU / NPU via ORT API | Lets you keep the ORT API and get OpenVINO speed; chapter 06 covers native OpenVINO |
| `CoreMLExecutionProvider` | Apple on-device from a Swift / Obj-C process that already uses ORT | Chapter 06 prefers native Core ML; this EP for cross-project reuse |
| `NNAPIExecutionProvider` | Android pre-tiramisu; cross-mobile baseline | LiteRT path (chapter 06) is usually preferred for Android |
| `QNNExecutionProvider` | Snapdragon Hexagon NPU via ORT API | Chapter 07 prefers native QNN; this EP for cross-project reuse |
| `DmlExecutionProvider` (DirectML) | Windows / Xbox GPU — any vendor | Common for Windows-shipping desktop ML apps |
| `MIGraphXExecutionProvider` / `ROCmExecutionProvider` | AMD GPU | Useful when the fleet includes AMD silicon |
| `WebGPUExecutionProvider`, `WebNNExecutionProvider`, `WASM` | Browser deployment | Good for web demo; constrained on model size |

For a CV deployment with mixed NVIDIA / Intel / Apple targets, the decision is not "ORT or not" — it is "how deep does ORT let me go before I need to adopt the native vendor runtime?". ORT with the vendor EP is the **portable-API-plus-native-performance** compromise; the native runtime (TensorRT / OpenVINO / Core ML / QNN) is the **best-performance-per-vendor** option. The build-vs-adopt matrix in chapter 08 forces this choice explicitly.

## Session options worth setting

A production ORT session for a CV model typically sets:

```python
import onnxruntime as ort
import numpy as np

session_options = ort.SessionOptions()
session_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
session_options.intra_op_num_threads = 4         # CPU workers per inference
session_options.inter_op_num_threads = 1         # parallel ops; usually 1 is right
session_options.enable_cpu_mem_arena = True

providers = [
    ("CUDAExecutionProvider", {"device_id": 0, "arena_extend_strategy": "kNextPowerOfTwo"}),
    "CPUExecutionProvider",  # fallback for unsupported ops
]

session = ort.InferenceSession("model.onnx", session_options, providers=providers)
io_binding = session.io_binding()
```

Two things to notice:

1. **Provider fallback is explicit**: the second element of the `providers` list is the fallback. ORT will use it for any op the first EP cannot execute. Monitoring the number of ops that fell back is part of the deployment sanity check — see `session.get_providers()` and the [profiling API](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html).
2. **I/O binding** avoids a host-device copy per inference. For CUDA / TensorRT EPs this is the difference between "optimised engine" and "optimised engine, half-wasted".

## Benchmarking ORT the right way

The latency number from `time.perf_counter()` wrapped around `session.run(...)` is the *first-call* number, not the steady-state number. The real latency protocol:

1. **Warm up**: 50+ forward passes with the deployment input shapes to stabilise allocation, JIT, and tensor-core pathway selection.
2. **Measure p50 / p95 / p99** over 1000+ calls with the production batch size, input resolution, and (when possible) under the real preprocessor.
3. **Lock the thread count**. `intra_op_num_threads` set to the real deployment value (1 on single-stream edge; the physical-core count on server).
4. **Warm-state benchmark**. On edge (Jetson, laptop), the thermal state after 60–120 s of sustained load matters more than the cold-start number. Report sustained-load numbers alongside cold-start.
5. **Include I/O**. "The model takes 8 ms" without preprocessing and postprocessing is a lie your product team will catch; report end-to-end numbers.

ORT ships [`onnxruntime_perf_test`](https://onnxruntime.ai/docs/performance/tune-performance/) and the [Python profiling API](https://onnxruntime.ai/docs/performance/tune-performance/profiling-tools.html) for this.

## Checking the export is faithful — not just valid

A common failure: the ONNX passes `check_model`, loads in ORT, runs end-to-end, and gives *different numbers* than the PyTorch reference. Common culprits:

- **`Resize` ops** — `coordinate_transformation_mode` and `mode` default differently per exporter. PyTorch's `F.interpolate(mode='bilinear', align_corners=False)` maps to `pytorch_half_pixel`; many other exporters emit `half_pixel` and the one-pixel shift matters for detection / segmentation on small objects.
- **`NMS` placement** — if NMS is outside the graph on one target and inside on another, the top-K selection is different and the mAP will shift. Pin NMS placement explicitly in the export contract.
- **`Reshape` with `allowzero`** — zero-dim semantics differ between PyTorch and ONNX; bite-sized bug.
- **Data-type promotion in `Gemm` / `MatMul`** — FP16 exported models may promote internally to FP32 on some EPs and not others.
- **BatchNorm folded vs not folded** — `torch.onnx.export` with `do_constant_folding=True` folds BN; without it, the exported graph is slower and (on some quantizers) less accurate.

The remedy is the same every time: a per-model **correctness-vs-PyTorch** test that runs on a held-out set of 100+ images and asserts `np.allclose` (or an op-specific equivalence) within a stated tolerance. This test runs in CI on every export.

## Where ONNX is not the right answer

ONNX + ORT is not the right first choice when:

- **The model has heavy dynamic control flow that the graph export cannot represent cleanly.** This was true of many LLM / VLM decoders a few years ago; the Dynamo exporter has largely closed the gap, but check case by case.
- **The deployment target has a native model-format that is faster to produce and higher-performance.** Core ML on Apple is the clearest example — a `coremltools` direct export is the shorter, faster path (chapter 06). LiteRT for Android has similar economics; the LiteRT converter from Keras / JAX / PyTorch is first-class.
- **The model is a VLM and the LLM half is already integrated with a framework (`vllm`, TensorRT-LLM) that has native checkpoint loaders.** You still export the vision tower via ONNX, but the LLM half is handled natively.

## The ONNX-file artefact contract

The shipping artefact per CV model:

- `model.onnx` — the graph + (for < 2 GB) the weights, or `model.onnx` + `model.onnx_data` for larger models.
- `model.card.yaml` — metadata: pytorch SHA, export script version, opset, operator list, allowed EPs, input / output schema, preprocessing / postprocessing boundary, calibration-set pointer (if quantized), accuracy baseline (from [mod-108](../mod-108-cv-evaluation-robustness-and-safety/)).
- `correctness_test.py` — the 100-image PyTorch-vs-ORT equivalence test with its fixture data.
- `benchmark.py` — the 1000-call ORT benchmark with the deployment shape.
- `export_hash.txt` — the output of `sha256sum model.onnx`, pinned.

That contract is what every downstream chapter's recipe starts from. If the `model.onnx` is not reproducible from the pinned PyTorch checkpoint, the engine built on top of it is not reproducible either, and the deployment gate cannot sign it.

## Summary

- ONNX is the cross-platform graph format; ONNX Runtime is the engine that consumes it with pluggable **Execution Providers** per hardware target.
- The ORT CPU EP is the universal fallback; vendor EPs (TensorRT, OpenVINO, Core ML, NNAPI, QNN) let you keep the ORT API while getting native-ish performance. Native runtimes beat ORT-with-EP on their own hardware; the native path is what chapters 05–07 cover.
- Three contract knobs: **opset version** (lowest that works), **operator allowlist** (what the targets can consume), **dynamic axes** (batch / spatial as needed). Pin all three in a YAML.
- Validate every export with `onnx.checker`, `shape_inference`, and a PyTorch-vs-ORT correctness test on 100+ images. Benchmark with warm-up, p50/p95/p99, locked thread counts, and sustained-load thermal state.
- Watch for `Resize`-mode mismatches, NMS placement, and silent EP fallback — the three most common export-day bugs in CV.
- Next chapter: the NVIDIA stack — TensorRT, Torch-TensorRT, Triton Inference Server, DeepStream, Jetson Orin / Thor.
