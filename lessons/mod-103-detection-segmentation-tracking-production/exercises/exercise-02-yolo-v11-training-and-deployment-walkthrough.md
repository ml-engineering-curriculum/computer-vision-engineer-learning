# exercise-02: YOLOv11 Training and Deployment Walkthrough

**Estimated effort:** 4 hours.

## Objective

Train a YOLOv11 detector end-to-end on a non-COCO dataset via the Ultralytics API, export it through the full production path (ONNX → TensorRT and / or ONNX → CoreML / LiteRT), and ship a short deployment report. By the end you should understand the Ultralytics training-loop defaults, the export knobs that matter, and the gotchas you will hit when you deploy a real YOLO in a real product.

## Prerequisites

- Chapters 01 (detector families) and 02 (detector choice per surface) of this module.
- Chapter 07 (shipping frameworks) — especially the Ultralytics section.
- A PyTorch environment with CUDA and one GPU; `pip install ultralytics onnx onnxruntime onnxslim`.
- For the TensorRT target: access to a GPU with TensorRT installed (Jetson Orin, L4, or any A/L/H-series). If no TensorRT, substitute an [ONNX Runtime GPU](https://onnxruntime.ai/) export.
- For the CoreML target: macOS with `pip install coremltools`. For LiteRT: `pip install ai-edge-litert` or the equivalent current TensorFlow Lite tooling.
- The [Ultralytics docs — YOLO11](https://docs.ultralytics.com/models/yolo11/) and [export docs](https://docs.ultralytics.com/modes/export/).

## Problem statement

Pick **one** dataset and train a YOLOv11-m (or -s if GPU is constrained) detector, then export + benchmark on at least **two** deployment targets.

**Dataset options:**

- [VisDrone 2019](http://aiskyeye.com/) — drone-view small-object detection; 10 classes; a well-trodden Ultralytics tutorial dataset.
- [Pascal VOC 2007+2012](http://host.robots.ox.ac.uk/pascal/VOC/) — small, fast to iterate; 20 classes.
- [BDD100K](https://bdd-data.berkeley.edu/) 10-class detection split — autonomous-driving flavour.
- [Global Wheat Head Detection](https://www.kaggle.com/competitions/global-wheat-detection) — a single-class, dense-small-object task.
- Any in-domain dataset you have access to — label it in YOLO format (one `.txt` per image).

**Export targets** (pick two):

- PyTorch → ONNX → TensorRT (FP16) on an NVIDIA GPU.
- PyTorch → ONNX → ONNX Runtime (CPU or CUDAExecutionProvider).
- PyTorch → CoreML (`.mlpackage`) via `yolo export format=coreml`.
- PyTorch → LiteRT (`.tflite`) via `yolo export format=tflite`.
- PyTorch → OpenVINO via `yolo export format=openvino`.

## Requirements

Your walkthrough must include:

1. **Dataset conversion / verification.** Convert the chosen dataset to YOLO format if not already there. Produce a 5-class-balanced summary table (class / count / avg area). If any class has fewer than 100 instances, either combine classes or pick a different dataset.
2. **Training run.** `yolo detect train data=<dataset.yaml> model=yolo11m.pt epochs=<N> imgsz=<N> batch=<N>` or the equivalent Python API. Log to Weights & Biases, MLflow, or TensorBoard. Save training config + the exact Ultralytics version.
3. **Validation + per-class AP.** `yolo detect val model=runs/detect/train/weights/best.pt` plus a per-class `AP_50 / AP_75 / AP_s / AP_m / AP_l` breakdown — not just an aggregate.
4. **Export + benchmark.** For each of your two export targets:
    - Export with `yolo export model=best.pt format=<target> half=<T/F> int8=<T/F>` as appropriate.
    - Verify parity — load the exported model, run inference on the val set, and compare AP against the PyTorch baseline. Document any delta; a 1-2 point drop is normal for FP16, more for int8 without QAT.
    - Benchmark latency: ms per image at batch 1 and batch 8 on the target runtime.
    - Measure peak memory, model-file size, and cold-start load time.
5. **Deployment report (one Markdown page)** including:
    - Dataset summary, training configuration, hyperparameters, Ultralytics version, pinned weights SHA.
    - Train / val / test AP breakdown (per-class table, not just the aggregate).
    - Export-parity deltas for each of the two targets.
    - A latency + size table (PyTorch baseline / target 1 / target 2).
    - A failure gallery — top 10 false positives + top 10 missed detections — with one-sentence hypotheses.
    - A one-paragraph "would I ship this" verdict: which target, which precision, and what work is left (QAT? data? re-annotation?).

## Starter guidance

- Start with **a short training budget** (10-30 epochs) to validate the whole pipeline end-to-end. Only once the export + parity loop is green should you spend compute on a longer run.
- **Pin the Ultralytics version** in your report (`pip show ultralytics`). Behaviour changes release-to-release; a reproducible report names the version.
- **Image size matters.** `imgsz=640` is the default; if your dataset has tiny objects (VisDrone, satellite), bump to 960 or 1280 and measure. Chapter 02's "small objects dominate" case.
- **Beware anchor-free + rectangular training.** YOLOv11 is anchor-free; Ultralytics defaults to letterbox resize with `rect=False`. For VisDrone-style datasets with wide aspect ratios, test `rect=True` and `imgsz=1280`.
- **Augmentation defaults are strong.** `mosaic`, `mixup`, `copy_paste` are on. If your dataset is small (<5k images), consider `mosaic=0.5` or `mosaic=0.0` in the last few epochs — Ultralytics uses `close_mosaic=10` for this.
- **Export parity is not automatic.** FP16 ONNX usually loses ~0.5 AP. INT8 without QAT usually loses 1-3 AP — this is the gap you cross at QAT time. Do not report a non-matched post-export AP as a regression; document it as expected behaviour.
- **TensorRT engine builds are hardware-specific.** An engine built on an L4 will not run on an A100 (different compute capabilities). Document the build hardware.
- **Per-class AP > mean AP.** The leaderboard-style aggregate hides class collapse — chapter 08.

## Acceptance criteria

The walkthrough is complete when:

- `runs/detect/train/weights/best.pt` exists and reproduces from the pinned config + dataset + Ultralytics version.
- Two export targets exist and run inference on at least one val image; the parity deltas are documented.
- The deployment report is in your repo and includes every artefact listed in requirement 5.
- A peer can run `./reproduce.sh` (or a documented recipe) to re-train, re-export, and re-measure within 10 minutes on the same GPU.
- The "would I ship this" paragraph is specific — it names the surface, the target precision, and at least one item of outstanding work. Generic "the model is good" is a fail.

## Stretch goals

- Add a **third export target** (OpenVINO, NCNN, MNN) and include it in the latency table.
- Run **INT8 PTQ** on the chosen target with a 100-200 image calibration set from your train split. Report the accuracy drop — this is the gap QAT would close (mod-109).
- Run **`yolo detect val` with TTA** (`augment=True`) and report the delta. Document that you would not ship with TTA on; chapter 08's anti-pattern list.
- Add a **tracking run** — `yolo track source=<video> model=best.pt tracker=bytetrack.yaml` — and produce 10 seconds of tracked video. Previews exercise 06.
- **Compare YOLOv11-m against RT-DETR-m** on the same dataset. One page in the report; chapter 01 is the context.
- **Fine-tune from a non-COCO backbone.** If an Open Images V7-pretrained or in-domain Ultralytics checkpoint is available, replace the default COCO-pretrained weights; measure the data-efficiency delta.
