# exercise-06: Cross-Platform Port — One Model to OpenVINO, Core ML, and LiteRT

**Estimated effort:** 3 hours.

## Objective

Take **one** CV model (the classifier or detector from exercise-01 is ideal) and produce **three** deployment artefacts: an OpenVINO IR with NNCF int8 quantization, a Core ML `.mlpackage` with palettization + linear quantization, and a LiteRT `.tflite` with int8 PTQ. Benchmark each on its native runtime, author a cross-platform comparison memo, and defend what you ship on each target.

Chapter 06 is the primary reference. This exercise exists to exercise the "the cross-vendor matrix beats the single-vendor bet" discipline from chapter 01.

## Prerequisites

- Chapters 04 (ONNX) and 06 of this module.
- Exercise-01 complete, or a PyTorch model + ONNX ready at hand.
- [OpenVINO](https://docs.openvino.ai/) + [NNCF](https://github.com/openvinotoolkit/nncf) installed (native or container).
- [`coremltools`](https://apple.github.io/coremltools/) 8.x installed on a Mac (or a Mac is accessible). If you have no Mac access at all, you can author the Core ML recipe + conversion script and note the "needs-mac" gap explicitly.
- [AI Edge Torch](https://github.com/google-ai-edge/ai-edge-torch) or TensorFlow 2.x for the LiteRT conversion.
- One eval dataset slice from exercise-01 (~500 images).
- Target devices to benchmark on. The honest-and-affordable matrix:
  - OpenVINO: your laptop CPU + the laptop iGPU (if Intel) + the NPU (if Meteor Lake / Lunar Lake / Arrow Lake).
  - Core ML: an M1/M2/M3/M4 Mac via `coremltools` `MLComputePlan`, or an actual iPhone.
  - LiteRT: your laptop CPU via XNNPACK + any Android device you can wire up.
  - If a target is unavailable, report "not benchmarked — reason" rather than fabricating numbers.

## Problem statement

### Part 1 — pick the model and ONNX

Pin:

- Model + framework (e.g., `yolov8m`, PyTorch 2.4, Ultralytics export 8.2).
- ONNX export per chapter 04's contract: opset 17, operator allowlist, dynamic batch, preprocessing boundary.
- Accuracy baseline on the eval sample.

### Part 2 — OpenVINO path

Produce:

```
openvino/
  convert.sh                 # ONNX -> IR via OVC / openvino.convert_model
  nncf_quantize.py            # IR + calibration -> int8 IR
  model.xml + model.bin       # final artefacts
  benchmark.sh                # benchmark_app invocations per device
  benchmark_report.md         # latency / throughput table per device, slice-accuracy
```

Benchmark on at minimum CPU and iGPU (if Intel); NPU if hardware available. Latency per `-hint latency`; throughput per `-hint throughput`.

### Part 3 — Core ML + MLX path

Produce:

```
coreml/
  convert.py                 # PyTorch/ONNX -> MLPackage with palettize + linear quantize
  Model.mlpackage            # final artefact
  xcode_performance_report.pdf (if you have an actual device)
  benchmark.py / notebook     # coremltools performance measurement
  benchmark_report.md         # per-compute-unit table (ALL / CPU_AND_NE / CPU_ONLY)
```

Explicitly set `minimum_deployment_target` to a current iOS / macOS. Use 6-bit or 8-bit palettization on weights; FP16 activations. Verify in the Xcode performance report (or via `coremltools`) which ops land on ANE vs GPU vs CPU.

### Part 4 — LiteRT path

Produce:

```
litert/
  convert.py                 # AI Edge Torch or tf.lite.TFLiteConverter
  model.tflite               # final artefact
  benchmark_cli.sh            # benchmark_model CLI invocation
  benchmark_report.md         # per-delegate table (XNNPACK, GPU, NNAPI, QNN delegate if applicable)
```

Benchmark on CPU (XNNPACK) at minimum. If you have an Android device, run via the LiteRT benchmark app. If you have a Snapdragon device, include the QNN delegate path (bridge to exercise-07).

### Part 5 — the cross-platform memo

A `cross_platform_memo.md`:

| Target | Precision | Model size | p99 latency | Primary metric | Delta vs FP32 | Benchmarked? |
|---|---|---|---|---|---|---|
| OpenVINO CPU (Intel i7-13700H) | int8 | 24 MB | 18 ms | mAP 0.421 | -0.011 | yes |
| OpenVINO iGPU (Iris Xe) | int8 | 24 MB | 22 ms | mAP 0.421 | -0.011 | yes |
| OpenVINO NPU (Meteor Lake) | int8 | 24 MB | 15 ms | mAP 0.418 | -0.014 | yes |
| Core ML ANE (M2 Pro) | fp16 + palette6 | 22 MB | 9 ms | mAP 0.419 | -0.013 | yes |
| LiteRT XNNPACK CPU (Pixel 8) | int8 | 24 MB | 42 ms | mAP 0.415 | -0.017 | yes |
| LiteRT QNN delegate (Pixel 8) | int8 | 24 MB | 12 ms | mAP 0.417 | -0.015 | yes |
| LiteRT CoreML delegate (iPhone 15) | fp16 | 30 MB | 14 ms | mAP 0.420 | -0.012 | yes |

Sections:

1. Model selection + accuracy baseline.
2. Per-target quantization recipe (summary; details in the sub-dirs).
3. The cross-platform table above.
4. **Per-target pass / fail** — did each target meet its latency SLA + accuracy bar?
5. **Portability notes** — ops that were problematic, ops that forced a rework, EP fallbacks observed.
6. **Shipping decision** — which runtime do you ship on each surface? Why not an alternative (e.g., ORT with the OpenVINO EP instead of native OpenVINO)?
7. **Handoff enumeration** — MLOps peer for server-side deployments (OpenVINO Model Server); app-engineering peers for the client-side integrations.

### Part 6 — the operator-allowlist regression test

Produce `test_operator_contract.py`: runs the 500-image correctness-vs-PyTorch test on each of the three converted models, asserts the mAP-delta vs ONNX baseline is within budget, and asserts the model's op set matches the exported contract (via `onnx` for ONNX, via `coremltools` for Core ML, via the LiteRT inspector for TFLite). If a converter silently rewrote an op (e.g., `GridSample` → a CPU fallback), the test fails.

## Requirements

1. **Three complete artefacts** — OpenVINO IR, Core ML MLPackage, LiteRT model.
2. **At least four benchmarked target cells** — CPU is fine for OpenVINO + LiteRT if hardware is limited; Core ML can be benchmarked on `coremltools`' own `MLModel.predict` with `MLComputePlan` on a Mac.
3. **Accuracy numbers per target** — sliced per exercise-01's slices on at least one target; summary on others.
4. **Model-size numbers** per target.
5. **Operator-contract test** — passes on at least two of three targets; documents the failure on the third if any.
6. **Cross-platform memo** with the table, the per-target pass / fail, and the shipping decision.
7. **Honest "not benchmarked" rows** when hardware is unavailable.

## Starter guidance

- **The hardest surface is Core ML.** Start there. The `coremltools.optimize.torch` and `coremltools.optimize.coreml` modules cover palettization + linear quantize; the Hugging Face / Apple reference recipes are available for common architectures. Convert, run on Mac, iterate.
- **OpenVINO's `benchmark_app`** has sensible defaults. `-hint latency` for user-facing; `-hint throughput` for batch jobs.
- **LiteRT's XNNPACK** is fast on modern laptop ARM / x86 CPUs — don't be surprised if XNNPACK beats a mid-range GPU delegate on a classification model.
- **For the Android device path**, the [LiteRT Benchmark app for Android](https://ai.google.dev/edge/litert/performance/measurement#benchmark_tools) is the easiest way to get real numbers.
- **The operator contract from chapter 04** is the crux of this exercise. Models that ship cross-platform are the ones that stayed inside the common op subset. Models that die on Core ML with "unsupported op X" are the ones that used something exotic.
- **Do not transport quantization scales across stacks**. Re-calibrate with NNCF, with `coremltools.optimize`, and with LiteRT's `representative_dataset_fn` separately. Chapter 02's warning applies here.
- **Preprocessing lives at the target boundary**. OpenVINO preserves PyTorch preprocessing straightforwardly; Core ML `ImageType` bakes preprocessing in; LiteRT often expects pre-normalised inputs. Note each per-target preprocessing contract.

## Acceptance criteria

A reviewer can:

1. Clone each sub-directory, run `convert.sh` / `convert.py`, and reproduce the deployment artefact bit-for-bit (or with a documented hash variation).
2. Read the cross-platform table and see four or more cells with real numbers + explicit "not benchmarked" for the rest.
3. Run `test_operator_contract.py` and see the pass / fail per target.
4. Read the memo and understand the shipping decision per surface — or push back with a specific counter.
5. Match each per-target recipe to [chapter 06](../06-openvino-coreml-litert.md)'s decision table.

## Stretch goals

- **ONNX Runtime with vendor EPs** as a baseline on the same model (CPU EP, OpenVINO EP, CoreML EP, QNN EP). Compare to the native runtime per target.
- **Energy per inference** on a laptop (via `powermetrics` on Mac, `intel-gpu-top` or RAPL on Linux, Android's batterystats on phone).
- **Palettization sweep** on Core ML: 4-bit, 6-bit, 8-bit palette; show the model-size / accuracy curve.
- **Bidirectional validation**: generate a 100-image hash set on the FP32 reference; assert each of the three compressed artefacts produces the same top-1 (classification) or same box-at-IoU-0.9 (detection) rate.
- **OpenVINO Model Server** on an Intel NUC: author the `OVMS config.json` and serve the OpenVINO IR with the KFServing API; compare to Triton with the OpenVINO backend.
- **MediaPipe adopt test**: for the same task (e.g., object detection), swap in the equivalent MediaPipe Task and measure its latency / accuracy on your eval slice. Decide whether the adopt path is viable per the build-vs-adopt framing.
