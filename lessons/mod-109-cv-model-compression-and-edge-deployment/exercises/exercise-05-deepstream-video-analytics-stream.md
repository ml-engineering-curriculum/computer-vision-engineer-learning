# exercise-05: DeepStream Multi-Stream Video Analytics Pipeline

**Estimated effort:** 3 hours.

## Objective

Build a **DeepStream** multi-stream video analytics pipeline that ingests RTSP (or file-based) video, runs detection with a TensorRT engine on one or more concurrent streams, runs a tracker, computes a line-crossing / zone count, and emits structured events to a broker (Kafka / MQTT / a filesystem stub for the exercise). The exercise exercises [chapter 05](../05-nvidia-tensorrt-triton-deepstream-jetson.md)'s DeepStream section.

You do **not** have to ship this to production hardware — a workstation GPU with a DeepStream container is enough. The deliverable is the pipeline, its config, and the event-schema contract.

## Prerequisites

- Chapter 05 of this module.
- Exercise-04 complete, or a TensorRT engine for a detector ready at hand (the pipeline's "primary GIE").
- A workstation GPU + driver + CUDA stack matching one of the [DeepStream container releases](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/deepstream).
- The DeepStream SDK installed (via container or native). The [`deepstream_python_apps` repo](https://github.com/NVIDIA-AI-IOT/deepstream_python_apps) for the Python-binding reference apps.
- One or more test video files (public dashcam / retail / surveillance footage with permissive licensing). At least 3 streams' worth; you can loop a single file 3 times to simulate multi-stream.

## Problem statement

### Part 1 — pick the use case

Pick, concretely:

- **Retail**: 4 overhead-camera streams; count shoppers crossing an aisle entry line.
- **Traffic / transit**: 4 road-camera streams; count vehicles by class crossing a counting line.
- **Industrial**: 4 line-camera streams; count parts entering a QC bin; raise an event when a defect class is detected.
- **Wildlife**: 4 trail-camera streams; emit a species-detected event.

Pin the event schema — what each emitted event looks like (JSON), with sample payload.

### Part 2 — engine + config_infer_primary

Produce the primary GIE's TensorRT engine (reuse exercise-04's `yolov8m_int8.engine` or similar) and the DeepStream config file that loads it:

```ini
# config_infer_primary.txt
[property]
gpu-id=0
net-scale-factor=0.0039215697906911373   # 1/255
model-color-format=0                     # RGB
model-engine-file=./yolov8m_int8.engine
labelfile-path=./labels_coco.txt
batch-size=4
network-mode=1                           # INT8
num-detected-classes=80
cluster-mode=2                           # NMS in-GIE
maintain-aspect-ratio=1
process-mode=1                           # primary
network-type=0                           # detector
```

### Part 3 — the pipeline

Author `pipeline.py` (Python bindings via `pyds`) or the equivalent `.yml` with DeepStream 7+ Service Maker. Shape:

```
file source(s) / rtsp source(s)  x N
    nvstreammux (batch N; max-batch = N)
    nvinfer (primary GIE: load config_infer_primary.txt)
    nvtracker (NvDCF or IOU — pick one; config its YAML)
    nvdsanalytics (line-crossing / zone-counting)
    nvmsgconv (metadata -> protobuf / JSON)
    nvmsgbroker (sink: kafka|azure_iot_hub|file for the exercise)
    + nvdsosd -> nvvideoconvert -> rtph264pay -> udpsink (optional overlay stream)
```

### Part 4 — event schema contract

In `events/schema.json` (or `.proto`), define the event:

```json
{
  "event_id": "uuid",
  "source_stream": "camera_03",
  "timestamp_ms": 1_732_000_000_000,
  "detections": [
    {"class": "person", "bbox": [x, y, w, h], "confidence": 0.87, "track_id": 142}
  ],
  "analytics": {
    "line_crossing": {"line_id": "aisle_entry", "direction": "in", "object_count": 1}
  },
  "model": {
    "name": "yolov8m_int8",
    "sha": "<engine hash>"
  }
}
```

Pin the schema; it is the contract the downstream consumer (whoever writes to the Kafka topic) relies on.

### Part 5 — run + measure

Run the pipeline on your N-stream dataset. Record:

- **FPS per stream** at steady state (not cold start).
- **GPU utilisation, memory, power** — via `nvidia-smi dmon` or `jtop` on Jetson.
- **End-to-end latency** from decode to event emission (approximated via timestamps in the pipeline).
- **Correctness**: a 60-second run with ground-truth counts (manually labeled, from one stream) — compare the pipeline's counted events to the ground truth.
- **Scaling behaviour**: run again with N=1, N=2, N=4 streams; report the throughput scaling.

### Part 6 — the deployment memo

A `deepstream_memo.md`:

- Use case + stream count + hardware target (your dev GPU / Jetson AGX Orin / etc.).
- Pipeline diagram + config pointers.
- Event schema contract.
- Measured FPS / utilisation / scaling table.
- Correctness number against hand-counted ground truth (acknowledge sampling error).
- Handoffs: `ai-infra-mlops` operates the broker + downstream consumer; `ai-infra-performance` writes any custom GIE plugin or tracker extension (not expected in this exercise).
- Deployment considerations: licensing of DeepStream (check NVIDIA's current license terms for your intended production use).

## Requirements

1. **At least 2 concurrent streams** running end-to-end (3–4 preferred).
2. **Primary GIE** running a TRT engine from exercise-01 / 04 or a public engine (YOLOv8 int8 from the Ultralytics export).
3. **Tracker** configured — NvDCF or IOU, with its YAML pinned.
4. **Analytics plugin** running at least one of line-crossing or zone-counting.
5. **Broker sink** — Kafka / MQTT / Azure IoT Hub / file for the exercise. The schema must match `events/schema.json`.
6. **Measured FPS + utilisation** at N streams with the latency protocol from chapter 04 (warm-up required).
7. **Correctness check** against hand-labeled ground truth for at least one stream.
8. **Pipeline reproducible** from a committed `pipeline.py` / `.yml` + `config_infer_primary.txt` + tracker config + analytics config.

## Starter guidance

- The `deepstream_python_apps` reference repo has multi-stream + analytics samples — `deepstream-nvdsanalytics` is the closest match. Adapt it; do not write from scratch.
- The RTSP sources are optional — looping local video files via `filesrc ! qtdemux ! h264parse ! nvv4l2decoder` works for development.
- NvDCF is more accurate but heavier; IOU tracker is cheaper. Start with IOU; move to NvDCF if accuracy demands it.
- The analytics plugin's zone / line config is a separate `nvdsanalytics_config.txt` with explicit coordinate definitions. Be deliberate about the coordinate system (frame-relative vs stream-relative).
- For the broker, `nvmsgbroker` has an "adapters" model — kafka adapter, mqtt adapter, `redis` adapter. For this exercise, the "file" / "custom" adapter is fine for proving the schema.
- If you have a Jetson available, prefer running on-device; the FPS × stream-count scaling is where the DeepStream value shows most clearly. Otherwise, your workstation GPU with a GPU-video decode (NVDEC) path is still a legitimate demo.
- Watch for "my pipeline's FPS is unchanged with N streams" — that usually means the batcher isn't batching. Check `batch-size` in `nvstreammux` and `nvinfer`; they must match.

## Acceptance criteria

A reviewer can:

1. Clone the pipeline repo and run `pipeline.py` with N streams; see events flow to the broker / file sink.
2. Open `events/schema.json` and understand exactly what the downstream consumer receives.
3. Read `deepstream_memo.md` and see FPS / utilisation / scaling numbers vs stream count.
4. Trace the hand-counted ground-truth sample vs the pipeline's emitted count and understand the correctness gap.
5. Locate the `ai-infra-mlops` and `ai-infra-performance` handoff points — what the MLOps peer would operate; what the perf-engineering peer would write a plugin for.

## Stretch goals

- **Secondary GIE**: add a classification model that runs per-detection (e.g., vehicle-make / shopper-attribute). Measure the latency cost.
- **Hardware decode path verification**: confirm via `nvidia-smi` that NVDEC is actively used and the CPU H.264 decoder is not. This is the flag that distinguishes an efficient DeepStream pipeline from a wasteful one.
- **Scaling to Jetson**: deploy the same pipeline on a Jetson AGX Orin. Report the N-stream scaling at a stated `nvpmodel`.
- **Model swap under load**: swap the primary GIE engine without stopping the pipeline (DeepStream's `on-the-fly model update` option). Measure the handoff gap.
- **Tracker evaluation**: add a `trackeval`-style IDF1 / HOTA evaluation for the tracker on a labeled video; compare NvDCF to IOU.
- **Schema versioning**: evolve `events/schema.json` to v2 (add a new field) and author the migration contract downstream consumers follow.
