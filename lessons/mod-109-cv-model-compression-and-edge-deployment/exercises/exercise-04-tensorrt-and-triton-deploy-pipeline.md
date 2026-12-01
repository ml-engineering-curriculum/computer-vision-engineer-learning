# exercise-04: TensorRT + Triton Deploy Pipeline

**Estimated effort:** 3 hours.

## Objective

Build a **TensorRT + Triton Inference Server deployment pipeline** for one CV model from exercise-01 (the quantized detector). Compile the TensorRT engine with Q/DQ nodes, author the Triton `config.pbtxt`, assemble a Triton ensemble that runs preprocessing + detection + NMS server-side, and sweep the deployment configuration with [Triton Model Analyzer](https://github.com/triton-inference-server/model_analyzer) to find the Pareto-optimal `(batch_size, instance_count, dynamic_batching)` for a stated SLA.

Chapter 05 is the primary reference.

## Prerequisites

- Chapter 02 (quantization), chapter 04 (ONNX), and chapter 05 (NVIDIA stack) of this module.
- Exercise-01 complete, or a starter detector ONNX with Q/DQ nodes.
- A workstation or cloud node with an NVIDIA GPU + driver matching your target TensorRT version. T4 / A10G / L4 / A100 class all work.
- Docker; the [Triton Inference Server container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver) matching your TensorRT version; the [Model Analyzer container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/tritonserver_model_analyzer) at the same version.
- [`trtexec`](https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/tools/trtexec.html) available (ships with the TRT container).
- An eval sample of ~500 images for the correctness-vs-baseline test.

## Problem statement

### Part 1 — compile the engine

Produce `build_engine.sh` and a resulting `yolov8m_int8.engine` (name your file appropriately):

```bash
trtexec \
    --onnx=yolov8m_int8_qdq.onnx \
    --saveEngine=yolov8m_int8.engine \
    --fp16 --int8 \
    --builderOptimizationLevel=5 \
    --minShapes=images:1x3x640x640 \
    --optShapes=images:8x3x640x640 \
    --maxShapes=images:16x3x640x640 \
    --useCudaGraph \
    --profilingVerbosity=detailed \
    --dumpLayerInfo \
    --exportLayerInfo=yolov8m_int8.layerinfo.json
```

Record from `trtexec` output:

- Build time.
- Engine size on disk.
- Reported throughput at `optShapes`.
- Per-layer timing (from `--dumpProfile`).

### Part 2 — correctness vs baseline

Produce `test_correctness.py`:

- Load the TRT engine (via `polygraphy` or the TRT Python API).
- Load the same model in PyTorch FP32 as the reference.
- For 500 held-out images, run both; compare `detections` with an IoU-aware match (PyTorch bbox at IoU ≥ 0.9 against TRT bbox) and report:
  - % of boxes matched.
  - Mean class-confidence delta on matched boxes.
  - COCO mAP delta over the eval sample.
- Fail the test if mAP delta exceeds the budget set in exercise-01.

### Part 3 — Triton model repository

Produce `model_repository/yolov8m_int8/`:

```
model_repository/
  yolov8m_int8/
    1/
      model.plan            # the engine, renamed
    config.pbtxt
    yolov8m_int8.layerinfo.json  (ancillary)
  preproc/
    1/model.py              # Python backend: image bytes -> 1x3x640x640 fp16
    config.pbtxt
  nms/
    1/model.py              # Python backend: raw detections -> filtered boxes
    config.pbtxt
  detect_pipeline/
    config.pbtxt            # ensemble: preproc -> yolov8m_int8 -> nms
```

Each `config.pbtxt` names inputs, outputs, dynamic batching, instance group. The ensemble ties them together. [Chapter 05 shows the shape.](../05-nvidia-tensorrt-triton-deepstream-jetson.md#ensembles--composing-a-cv-pipeline-server-side)

### Part 4 — serve + smoke test

Launch Triton:

```bash
docker run --gpus all --rm -p 8000:8000 -p 8001:8001 -p 8002:8002 \
    -v $PWD/model_repository:/models \
    nvcr.io/nvidia/tritonserver:<matching-version> \
    tritonserver --model-repository=/models --log-verbose=1
```

Hit the ensemble with 10 images via `tritonclient.grpc` and confirm the full pipeline returns filtered boxes in a reasonable time.

### Part 5 — Model Analyzer sweep

Produce `model_analyzer.yaml`:

```yaml
model_repository: ./model_repository
profile_models:
  - detect_pipeline
run_config_search_mode: quick
run_config_search_max_instance_count: 4
run_config_search_max_concurrency: 32
latency_budget: 50   # ms, p99
```

Run:

```bash
docker run --rm --gpus all -v $PWD:/work \
    nvcr.io/nvidia/tritonserver:<version>-py3-sdk \
    model-analyzer profile -f /work/model_analyzer.yaml
```

Inspect the PDF / CSV report. Pick the Pareto-optimal config for a stated SLA (e.g., "p99 ≤ 20 ms at ≥ 200 FPS"). Attach the chosen config as `deployment/triton/detect_pipeline/config.pbtxt`.

### Part 6 — the deployment memo

A `deployment_memo.md` containing:

- The model artefact: ONNX pin, engine pin, repo pin for the server.
- The latency / throughput Pareto frontier (a chart or a 10-row table).
- The chosen deployment config, with rationale (which SLA it meets, what headroom).
- The accuracy delta vs FP32 baseline, sliced per exercise-01's slices.
- The handoff to `ai-infra-mlops`: what the MLOps peer needs to operate the deployment (metrics, probes, canary plan).
- The `ai-infra-performance` boundary: if any `trtexec` build failed with an unsupported op, that is a plugin ask.

## Requirements

1. **Engine built reproducibly** from a version-pinned ONNX; `build_engine.sh` committed.
2. **Correctness test** against PyTorch FP32 on ≥ 500 images with the mAP-delta budget enforced.
3. **Working Triton model repository** with ≥ 3 models (preproc, model, nms) and an ensemble that ties them.
4. **Dynamic batching** configured; **instance group** sized against the Model Analyzer sweep.
5. **Model Analyzer report** attached; the Pareto frontier shown in the memo.
6. **End-to-end latency** reported at the chosen batch size + instance count, with p50 / p95 / p99.
7. **Handoff enumerated** — MLOps peer for operation; `ai-infra-performance` peer if a plugin is required.
8. **No cold-start numbers**. All latency is post-warm-up with ≥ 100 priming requests.

## Starter guidance

- The hardest part is not the TRT compile — it is making preproc and NMS Python-backend models that match the PyTorch reference byte-for-byte. Start with the simplest preproc (resize + normalise + cast), confirm the correctness test passes, then layer in letterboxing / etc.
- Keep NMS in a Python-backend model for debuggability; a "better" deployment would push NMS into a TRT custom plugin (that is the `ai-infra-performance` ask, not your ask).
- Use `polygraphy inspect` to debug engine inputs / outputs when `config.pbtxt` says one thing and the engine expects another.
- The Model Analyzer sweep can be slow (tens of minutes) — run overnight if you are impatient.
- For the correctness test, remember detection outputs are unordered; use IoU-based matching, not index-based.
- Keep the engine SKU-pinned — a `yolov8m_int8.a10g.engine` is a different artefact from `yolov8m_int8.l4.engine`.
- The Triton `instance_group { kind: KIND_GPU count: 2 }` option often delivers the largest single throughput win after dynamic batching is on.

## Acceptance criteria

A reviewer can:

1. Run `build_engine.sh` and produce the same engine from the same ONNX.
2. Run `test_correctness.py` and see the mAP-delta number vs FP32.
3. `docker run` the Triton container with the `model_repository/` directory and hit the ensemble endpoint; see sensible outputs.
4. Open the Model Analyzer report and see the Pareto frontier along with the chosen config.
5. Read `deployment_memo.md` and understand what the MLOps peer has to do to operate the deployment, and what the `ai-infra-performance` peer would be asked for if a custom op is needed.

## Stretch goals

- **DLA offload** on a Jetson Orin: compile a second engine with `--useDLACore=0` and compare the latency / accuracy / power. Report what op fell off DLA to GPU.
- **Torch-TensorRT path**: produce a Torch-TensorRT-compiled version of the same model as an alternative to the ONNX+trtexec path; compare the two on latency, codebase complexity, and ease of maintenance.
- **Cross-SKU engine**: build the engine on A10G, build again on L4; report the compatibility matrix (what versions of TRT allow cross-SKU, what don't).
- **BLS (Business Logic Scripting)**: rewrite the ensemble as a BLS model that calls the detector multiple times for a single incoming image (e.g., multi-scale inference). Measure the latency cost.
- **DeepStream compatibility**: produce a `config_infer_primary.txt` for the same engine; sketch (do not fully build) the DeepStream pipeline (see exercise-05).
- **Canary plan with the MLOps peer**: write (jointly) a one-page canary rollout: % traffic, success-rate monitor, auto-rollback trigger. Deliver as a handoff artefact, not as owned operation.
