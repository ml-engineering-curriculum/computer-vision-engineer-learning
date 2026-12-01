# Detector Choice per Deployment Surface — the Defence Template

## Why this matters

A staff-altitude CV engineer is asked, at every architecture review and every launch review, to defend the detector choice. "We used YOLOv11 because it is the newest" is not a defence. The defence has to name the deployment surface, the latency / accuracy / memory envelope, the data regime, and the peer costs — and reject the obvious alternatives explicitly.

This chapter is the decision tree and the one-pager template that goes with it. Exercise 01 of this module asks you to produce this one-pager for a concrete scenario.

## The seven axes of the detector choice

Every detector-family choice in production comes down to a trade-off across these seven axes. Enumerate them before you look at a leaderboard.

1. **Deployment surface.** Datacenter GPU, edge GPU (Jetson Orin / L4), mobile NPU (Snapdragon Hexagon / Apple ANE), browser (WebGPU / ONNX Runtime Web), or microcontroller (TinyML)?
2. **Latency / throughput envelope.** The product's hard ceiling on end-to-end inference, including pre- and post-processing. "30 fps at 1080p" is not a model-only budget; subtract decoder, resize, NMS, and tracker-association time first.
3. **Class geometry.** How many classes, how balanced, how similar to COCO or ImageNet or LVIS? A head with 80 balanced classes behaves very differently from a head with 1203 long-tailed ones.
4. **Data regime.** How many labelled images per class; how many unlabelled images for pretraining; what is the licence of the pretrained weights the team starts from.
5. **Precision envelope.** FP32 / FP16 / BF16 / int8 / int4. Post-training quantization (PTQ) vs quantization-aware training (QAT). Mod-109 owns this handoff; name it here.
6. **Export path.** PyTorch → ONNX opset → runtime, including any custom op (deformable conv, NMS variant, decoder attention) the detector family drags in.
7. **Licence envelope.** Ultralytics YOLOv8 / v11 is AGPL-3.0; YOLOX / Faster R-CNN / RetinaNet / Mask R-CNN / DINO / RT-DETR are Apache-2.0 or MIT. If the product ships proprietary code that links to AGPL weights, the legal team needs to sign off.

The seven axes decide the detector family **before** you look at any benchmark number. Chapter 01 covered the families; this chapter maps surface to family.

## The surface-to-family decision tree

```
Deployment surface = ?
│
├── Datacenter GPU (A100 / H100 / L40S / L4; batch > 1)
│   │
│   ├── Latency-insensitive batch inference, highest accuracy
│   │     → DINO-DETR / Co-DETR with Swin-L or ConvNeXt-L backbone
│   │     → Cascade Mask R-CNN with Swin-L (when instance seg is bundled)
│   │
│   ├── Interactive-latency, balanced accuracy
│   │     → RT-DETR-L / X with HGNetV2 or ResNet-101 backbone
│   │     → YOLOv11m / l with FP16
│   │
│   └── Long-tail (LVIS-like) classes
│         → Cascade R-CNN with class-balanced sampling + repeat factor
│         → Open-vocab (chapter 06) when the class list is dynamic
│
├── Edge GPU (Jetson Orin NX / AGX; TensorRT int8/FP16)
│   │
│   ├── Hard real-time, well-known class list
│   │     → YOLOv8s / m or YOLOv11s / m (TensorRT path well-trodden)
│   │
│   ├── Need NMS-free + calibrated scores
│   │     → RT-DETR-M with TensorRT FP16
│   │
│   └── Instance-seg bundled
│         → YOLOv11-seg or Mask R-CNN at smaller input resolution
│
├── Mobile NPU (Snapdragon Hexagon, Apple ANE, LiteRT)
│   │
│   ├── Model size ≤ 25 MB, int8
│   │     → YOLOv8n / YOLOv11n with QAT via Ultralytics or torchao
│   │     → NanoDet-Plus for even tighter envelopes
│   │
│   └── When YOLO licence is blocking
│         → YOLOX-Nano (Apache-2.0) or a custom FCOS variant
│
├── Browser (WebGPU, ONNX Runtime Web)
│   │     → YOLOv8n ONNX (well-trodden, official Ultralytics example)
│   │     → RetinaNet / FCOS with ResNet-18 backbone (fallback when YOLO licence is blocked)
│   │
│   └── First-load ≤ 50 MB, model size dominates
│         → YOLOv8n-pico or distilled RetinaNet
│
└── Microcontroller (Cortex-M + TFLM)
      → MobileNetV2-SSD-Lite, YOLOv5n with int8 PTQ, or a bespoke ultra-small detector
```

None of these is a hard rule. Each can be defeated by a specific product constraint — a known-good TensorRT path for a particular backbone, a licence restriction on the weights, a vendor model zoo entry on the target NPU. A staff-level reviewer should recognise which branch the team is on and defend any deviation.

## The one-pager defence template

Every detector-choice review produces one page. Reuse this template verbatim.

```
# Detector choice — <project / surface>

**Surface.** <hardware> + <inference runtime + version> (e.g., Jetson Orin NX + TensorRT 10.x).

**Task + budget.**
- Task:           <2D detection | instance seg | panoptic seg | detection+tracking>
- Classes:        <N classes, long-tail? balanced? known in advance?>
- Input:          <resolution, FPS, source>
- Latency:        <ms per frame, including pre/post>
- Throughput:     <frames per second>
- Memory:         <peak device memory, model + activations>
- Power:          <watts, if applicable>

**Precision envelope.**
- Training:       <FP32 | BF16 mixed-precision>
- Serving:        <FP16 | int8 | int4>
- Quantization:   <PTQ | QAT, calibration dataset description>

**Export path.**
- Pipeline:       PyTorch → ONNX opset N → <runtime>
- Custom ops:     <none | deformable conv | <op name>, with workaround>

**Data regime.**
- Labelled:       <N images, slicing by domain / time>
- Unlabelled:     <N images for SSL pretraining, if any>
- Licence:        <internal | COCO + internal | purchased | synthetic>

**Chosen detector.**
- Family:         <one-stage | two-stage | set-prediction>
- Model:          <exact model + variant, e.g., YOLOv11m-det>
- Backbone:       <backbone + weights tag>
- Head:           <standard | modified, with reason>
- Starting ckpt:  <HF / Ultralytics / torchvision reference + commit sha>

**Rejected alternatives (at least two).**
- <Family A, model A>: rejected because <concrete reason, not "slower">.
- <Family B, model B>: rejected because <concrete reason>.

**Peer costs.**
- training-pipeline-engineer (L25): <schedule, GPU-hours, failure modes>.
- ai-infra-performance (L30): <kernel asks, int8 calibration, custom op>.
- cv-data-engineer (L20): <annotation ask, data-curation ask>.

**Known risks.** (two to three)
- <risk>: <mitigation>.
- <risk>: <mitigation>.

**Benchmarks cited.**
- Public:         <COCO AP, LVIS AP, DOTA AP — whichever>.
- Vendor:         <TensorRT / Qualcomm AI Hub / MLPerf Inference entry>.
- Internal:       <domain-specific eval, if applicable — handoff to mod-108>.

**Licence.**
- Model:          <AGPL / Apache-2.0 / MIT / proprietary>.
- Weights:        <same | different, with reason>.
- Clearance:      <legal signoff reference, if required>.
```

The template is one page. It is not a design doc; it is a defence. If any field reads "TBD" or "it depends," the choice is not defensible.

## Three worked defences

These are sketches, not full defences. Each is an example of what survives a review.

### A. Warehouse robot — Jetson Orin NX + TensorRT

- Surface: Jetson Orin NX 16 GB + TensorRT 10.x FP16, 1080p input, 15 fps minimum, 35 ms per frame ceiling.
- Classes: 25 known in advance, roughly balanced after under-sampling the "box" class.
- Data: 42k labelled frames + 180k unlabelled.
- Choice: **YOLOv11m-det** with a COCO-pretrained starting checkpoint, fine-tuned in Ultralytics, exported via its [TensorRT export path](https://docs.ultralytics.com/integrations/tensorrt/).
- Rejected: RT-DETR-M — ~1.4× slower at this input on Orin NX TensorRT FP16 per the [RT-DETR paper's Table 5](https://arxiv.org/abs/2304.08069) and the Ultralytics docs. Cascade Mask R-CNN — 2× slower; no need for instance masks on this task.
- Peer: training-pipeline-engineer owns the 8-GPU fine-tune; ai-infra-performance owns the TensorRT engine build + INT8 QAT pass.
- Licence: AGPL — commercial Ultralytics licence purchased, filed with legal.

### B. Radiology triage SaaS — L4 GPU

- Surface: L4 GPU + TensorRT FP16, 1024×1024 input, ≤ 400 ms per request.
- Classes: 14 multi-label, heavy class imbalance.
- Data: 320k labelled studies, licence-cleared per site.
- Choice: **Cascade Mask R-CNN** (MMDetection config, [`cascade_mask_rcnn_r50_fpn_1x_coco`](https://github.com/open-mmlab/mmdetection/tree/main/configs/cascade_rcnn)) on top of a Swin-B backbone, fine-tuned on in-house X-rays.
- Rejected: YOLOv11 — AGPL licence is a FDA-SaMD blocker. RT-DETR — not yet validated by the compliance team on medical imaging.
- Peer: training-pipeline-engineer owns the fine-tune. ai-infra-performance has no asks; MMDetection ships Mask R-CNN TensorRT plugins.
- Licence: Apache-2.0 end-to-end.

### C. Consumer mobile app — Snapdragon 8 Gen 3

- Surface: Snapdragon Hexagon via Qualcomm QNN or LiteRT, ≤ 25 ms per image, ≤ 25 MB model.
- Classes: 300 scene classes.
- Data: 1.2M labelled images from internal corpus.
- Choice: **YOLOv8n-cls** backbone + a classification + retrieval head; **not a detector** — the product is scene classification. If detection becomes a product requirement, swap to YOLOv8n-det via Ultralytics + the [Qualcomm AI Hub YOLOv8 reference](https://aihub.qualcomm.com/).
- Rejected: Any ViT-based detector. Decoder-based attention int8 on Hexagon is immature; verified via Qualcomm AI Hub's lack of a published number.
- Peer: ai-infra-performance owns the QAT + QNN export; training-pipeline-engineer owns the fine-tune only.

The point of these three sketches: the choice is driven by the surface, the licence, and the export path — not by the latest COCO AP.

## When to trust the public benchmark and when not to

COCO AP is a proxy. It is a well-curated proxy, but it is one dataset collected under one distribution. The mapping from COCO AP to your domain is not linear.

- **COCO AP is load-bearing when:** classes overlap with COCO (person, vehicle, animal, household objects); input distribution is street-level / indoor RGB; evaluation is already AP-at-IoU-thresholds in your domain; backbone transfer is standard.
- **COCO AP is a weak proxy when:** input is satellite / medical / microscopy / infrared (chapter 08); classes are long-tail (switch to LVIS); the operating-point (precision at fixed recall, F1 at a threshold) matters more than the integral under the PR curve; small objects dominate (use `AP_s` or COCO + SODA-D).
- **COCO AP is actively misleading when:** your domain has domain-specific failure modes (occlusion, motion blur, specular highlights, text + icons) that COCO does not stress.

Mod-108 owns the formal "when to switch to a domain-specific eval" handoff; chapter 08 of this module previews the question.

## Summary

- The deployment surface, not the paper's COCO number, picks the detector family.
- Enumerate the seven axes (surface, latency, class geometry, data regime, precision, export, licence) **before** you look at a leaderboard.
- Ship a one-pager defence per detector choice — this is the artefact at every architecture review and every launch review.
- Rejected alternatives must be named with concrete reasons; "slower" is not one of them.
- COCO AP is a proxy; chapter 08 and mod-108 define when to switch to domain-specific evaluation.
