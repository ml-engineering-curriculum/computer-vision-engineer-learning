# exercise-01: CNN vs ViT Backbone Choice Drill

**Estimated effort:** 2 hours.

## Objective

Produce a written, defended backbone choice — a one-pager — for a concrete deployment scenario of your choice. The artefact you ship is the same one-pager template shown in chapter 03 of this module. This is the artefact you will be asked to produce at every architecture review and every launch review for the rest of this role.

## Prerequisites

- Chapters 01 (CNN families), 02 (transformer families), 03 (backbone choice per deployment surface) of this module.
- The `timm` and `torchvision` results tables for cross-reference.
- [`JOB_REQUIREMENTS.md`](../../../JOB_REQUIREMENTS.md) for context on the organisational framing.

## Problem statement

Pick **one** scenario below. Write a one-page (200-400 word) defended backbone choice.

- **A.** A warehouse-robotics startup ships ground-truthed shelf-picking perception on Jetson Orin NX 16 GB. Task: 2D object detection, 25 classes, 1080p camera, 15 fps minimum. Current baseline is YOLOv8m at 26 ms per frame but mAP has plateaued; fine-tune data is 42k labelled frames + 180k unlabelled. Latency ceiling: 35 ms per frame on-device at FP16/int8.
- **B.** A radiology-triage SaaS runs chest X-ray classification in the cloud. Task: 14-class multi-label classification at 1024×1024 input; FDA-cleared SaMD path. Data: 320k labelled studies; must support per-site fine-tuning from a shared base. Latency budget: ≤ 400 ms per request on an L4 GPU.
- **C.** A consumer mobile app does on-device scene understanding for a photo-organising feature. Target: Snapdragon 8 Gen 3 (Hexagon NPU). Task: multi-label scene classification, 300 classes + an embedding head for retrieval. Data: 1.2M labelled images from internal upload corpus. Latency budget: ≤ 25 ms per image; model size ≤ 25 MB.
- **D.** A browser-side annotation tool runs feature extraction in-browser for interactive similarity search. Target: WebGPU on Chrome. Task: embedding head only (no classification). Data: 180k labelled images for metric-learning training. Latency budget: ≤ 150 ms per image; first-load ≤ 50 MB total model weights.

## Requirements

Your one-pager must fill every field in the chapter 03 defence template:

1. **Surface** — specific hardware + inference runtime + version.
2. **Task + budget** — latency, throughput, memory, power.
3. **Precision envelope** — FP32 / FP16 / BF16 / int8 / int4; PTQ or QAT.
4. **Export path** — the exact chain (PyTorch → ONNX opset → runtime) and whether it needs a custom op.
5. **Data regime** — sizes of train / val / test and any slicing.
6. **Chosen backbone + weights tag + head** — name the `timm` tag or `torchvision` enum or HF checkpoint exactly.
7. **Rejected alternatives** — at least two, each with a concrete reason (not "slower"; a measured or cited reason).
8. **Peer costs** — what `training-pipeline-engineer` has to schedule, what `ai-infra-performance` has to tune (even if the answer is "nothing").
9. **Known risks** — two to three risks of the choice, each with a mitigation.
10. **Benchmarks cited** — at least one external benchmark (MLPerf, timm results, vendor on-device number) you are benchmarking relative to.

Length: one page. Do not pad.

## Starter guidance

- Start by picking the **surface first**, not the backbone first. Chapter 03's surface-specific decision tree narrows the backbone short-list before you look at any accuracy number.
- Use `timm`'s [results tables](https://github.com/huggingface/pytorch-image-models/tree/main/results) and `torchvision`'s [weights documentation](https://pytorch.org/vision/stable/models.html) to anchor your weights tag. If the tag does not exist in a library, you are proposing something your team will have to produce themselves — justify it.
- For mobile scenarios: cite the vendor's on-device reference ([Qualcomm AI Hub](https://aihub.qualcomm.com/) or [Apple Core ML](https://developer.apple.com/machine-learning/models/)). ImageNet FLOPs are not a mobile latency number.
- For the cloud / edge GPU scenarios: cite [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) numbers and the TensorRT model-zoo entry if applicable.
- "Why not a ViT?" and "Why not ResNet-50?" should both be answered explicitly in the rejected-alternatives section — at least one of each should appear.
- Resist the urge to pick the most complex backbone. The right answer is often the boring one.

## Acceptance criteria

The one-pager is complete when a reviewer can:

- Identify the scenario and the chosen backbone in under 60 seconds.
- Trace every field of the chapter 03 template to a concrete value (no "TBD", no "it depends").
- Challenge the choice on at least one dimension (data regime / latency / peer cost) and see that your document pre-emptively answers them in the "rejected alternatives" or "known risks" sections.
- Identify the exact `timm` / `torchvision` / HF checkpoint the work would start from, and the exact starting weights sha256 (or at least a pointer to how it would be pinned in the registry).
- Agree that another CV Engineer could reproduce the training job with this document plus the `training-job-contract.yaml` from chapter 07 (exercise 06 produces that one).

A useful self-check: re-read your one-pager pretending you are the `training-pipeline-engineer` (peer, L25) who has to submit this as a training job. What question would you ask? If there is one, the one-pager is not done.

## Stretch goals

- Write the same one-pager for a **second** scenario from the list — in practice the staff-level muscle is answering this across surfaces, not deeply in one.
- Add a 50-word "what changes in year 2" paragraph that references the paper-reading cadence and the quarterly standard-refresh (chapter 06).
- For scenario C (mobile) or scenario D (browser): attach a sketch of the compression-and-export plan you would hand to `ai-infra-performance` — this previews the mod-109 handoff contract.
