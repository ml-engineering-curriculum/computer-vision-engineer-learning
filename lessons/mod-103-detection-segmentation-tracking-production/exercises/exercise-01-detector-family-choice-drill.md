# exercise-01: Detector Family Choice Drill

**Estimated effort:** 2 hours.

## Objective

Produce a written, defended detector-family choice — a one-page one-pager — for a concrete deployment scenario of your choice. The artefact you ship is the chapter 02 defence template filled in end-to-end. This is the artefact every architecture review and every launch review will ask for throughout this role.

## Prerequisites

- Chapters 01 (one-stage / two-stage / set-prediction detector families) and 02 (detector choice per deployment surface) of this module.
- Chapter 08 (evaluation and when the public benchmark is a proxy).
- The `pycocotools` COCO eval protocol at an engineer-level reading depth.
- Access to the paper references in `resources.md` for citing benchmarks and numbers.

## Problem statement

Pick **one** scenario. Write a one-page (300-500 word) defended detector-family + model choice using the chapter 02 template verbatim.

- **A. Warehouse robot shelf perception.** Jetson Orin NX 16 GB, TensorRT 10.x. 2D detection, 25 known classes, 1080p camera, 15 fps minimum, 35 ms per frame ceiling. Fine-tune data: 42k labelled frames + 180k unlabelled. Current baseline is YOLOv8m at 26 ms per frame — mAP has plateaued and the product-management ask is "beat it without violating licence." Licence stance: AGPL is blocking, commercial Ultralytics licence not purchased.
- **B. Radiology triage SaaS.** L4 GPU + TensorRT FP16, 1024×1024 chest X-rays, ≤ 400 ms per request, 14 multi-label pathologies with heavy class imbalance. Data: 320k labelled studies licence-cleared per site; FDA-SaMD path. Must support per-site fine-tune from a shared base.
- **C. Retail shelf audit (dense small objects).** Datacenter GPU batch inference. Input: 4000×3000 phone photos of retail shelves. ~200-500 SKUs per image; ~800 total classes with long tail. Primary metric: per-SKU recall at a fixed precision; latency relaxed (batch inference overnight).
- **D. Consumer AR product.** Snapdragon 8 Gen 3 (Hexagon via QNN), real-time detection, ≤ 20 ms per frame, ≤ 20 MB model, ≤ 1.5 W. 80 known classes close to COCO. Must support on-device fine-tune from user corrections.
- **E. Satellite / aerial defect inspection.** On-premises A100, batch inference. Input: 20000×20000 orthoimage tiles. ~15 defect classes; objects are tiny (`AP_s`); dataset has ~8k expert-labelled tiles. Latency relaxed but accuracy is contractual.
- **F. Open-vocabulary content moderation.** Datacenter GPU, 5 fps realtime moderation of streamed video thumbnails at 640×360. Classes are a growing list (currently ~300 phrases, updated weekly) with new categories added via text. Must handle novel phrases without retraining.

## Requirements

Fill every field in the chapter 02 template with a concrete value (no `TBD`, no "it depends"):

1. **Surface** — hardware + inference runtime + version.
2. **Task + budget** — latency, throughput, memory, power, class geometry, input.
3. **Precision envelope** — FP32 / FP16 / BF16 / int8 / int4; PTQ or QAT; calibration dataset.
4. **Export path** — the exact chain (PyTorch → ONNX opset → runtime) including any custom op.
5. **Data regime** — train / val / test sizes; licence; sampling.
6. **Chosen detector** — family + model + backbone + head + starting checkpoint sha.
7. **Rejected alternatives (at least two)** — one from a different family than the chosen one, each with a concrete reason citing a benchmark number or a known failure mode.
8. **Peer costs** — what `training-pipeline-engineer` schedules, what `ai-infra-performance` tunes, what `cv-data-engineer` annotates.
9. **Known risks** — two to three risks, each with a mitigation.
10. **Benchmarks cited** — at least one public benchmark (COCO, LVIS, DanceTrack, DOTA, vendor zoo) you are benchmarking against.
11. **Licence** — model + weights + any commercial-use clearance notes.

## Starter guidance

- Pick the **surface first**. The surface-to-family decision tree in chapter 02 narrows the short-list before you look at any benchmark number.
- Use the `pycocotools` / `cocoapi` README to double-check how AP is computed — many exercise reviewers trip on a mismatch between their reported metric and the actual COCO protocol.
- For mobile surfaces, cite [Qualcomm AI Hub](https://aihub.qualcomm.com/) or [Apple Core ML Models](https://developer.apple.com/machine-learning/models/) — not arXiv FLOPs. Mobile latency is not a FLOP count.
- For edge-GPU surfaces, cite the vendor's TensorRT model zoo entry if the backbone you chose has one.
- "Why not YOLOv11?" and "Why not Mask R-CNN?" and "Why not RT-DETR / Grounding DINO?" should **all** appear somewhere — either as the chosen detector or in rejected alternatives.
- Licence is a first-class axis: Ultralytics's AGPL is a legal blocker for many products. If your scenario rejects an AGPL model, name it; if it accepts, name the clearance.
- A long-tail class geometry (scenario C) or an open-vocabulary one (scenario F) will push you out of one-stage detectors; defend that in the rejected-alternatives section.

## Acceptance criteria

The one-pager is complete when a reviewer can:

- Identify the scenario and the chosen detector in under 60 seconds.
- Trace every field of the chapter 02 template to a concrete value (no `TBD`, no "depends").
- Challenge the choice on at least one dimension (data regime, latency, licence, peer cost) and see that your document pre-emptively addresses it in rejected alternatives or known risks.
- Identify the exact starting checkpoint — `timm` tag, Ultralytics `.pt`, HF repo id, or MMDet config path — and the pinned SHA / commit for the model code.
- Agree that another CV engineer could reproduce the training job with this document plus a `training-job-contract.yaml` (chapter 07 of `mod-102` set the template; this exercise does not require you to produce it, but your one-pager must be compatible with it).

Self-check: pretend you are the `training-pipeline-engineer` (peer, L25) who has to submit this as a training job. What clarifying question would you ask? If there is one, the one-pager is not done.

## Stretch goals

- Write the same one-pager for a **second** scenario — the staff-level muscle is across surfaces, not deep in one.
- Add a 50-word "what changes in year 2" paragraph referencing the quarterly standard-refresh cadence from `mod-102`.
- For scenario D (mobile) or scenario F (open-vocab): attach a one-paragraph sketch of the compression + export plan you would hand to `ai-infra-performance` — a preview of the mod-109 handoff contract.
- Draft the three-slide version of your one-pager (title / choice / defence) — the format that actually survives contact with a product review.
