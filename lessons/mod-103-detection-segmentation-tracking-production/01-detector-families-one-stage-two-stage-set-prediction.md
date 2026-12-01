# Detector Families — One-Stage, Two-Stage, Set-Prediction

## Why this matters

Detection is the oldest and still the most-contested task in production CV. Three families — one-stage, two-stage, and set-prediction — have occupied the frontier for more than a decade and none of them has retired. A staff-altitude CV engineer picks between them on the basis of deployment surface, data regime, and class geometry, not on the latest paper's COCO number.

This chapter names what each family is, what its training recipe assumes, and where it breaks. Chapter 02 pins the choice down per deployment surface.

## The reference task

Throughout this chapter, assume the target task is **2D bounding-box detection** on an input image (or a video frame treated independently). Every family predicts the same output shape — a set of `(class_id, score, x1, y1, x2, y2)` tuples — and is evaluated on the same metric (COCO-style AP over IoU thresholds, from [`pycocotools`](https://github.com/cocodataset/cocoapi)). What differs is the architectural path from pixels to that set.

Panoptic / instance segmentation are covered in chapters 03 / 04. Tracking is chapter 05.

## One-stage detectors — dense prediction on the feature map

One-stage detectors emit `(class, box)` directly from every location on a dense feature grid, with no explicit proposal step. They have dominated edge and real-time deployments since YOLOv3.

### YOLO lineage

The YOLO family is the one every production team has shipped at some point. The current public releases:

- [**YOLOv8** (Ultralytics, 2023)](https://github.com/ultralytics/ultralytics) — anchor-free, decoupled head, distribution focal loss, task-aligned assignment (TAL). Ships detection + segmentation + pose + classification + oriented bounding-box variants in one repo.
- [**YOLOv9** (Wang et al., 2024, [arXiv:2402.13616](https://arxiv.org/abs/2402.13616))](https://github.com/WongKinYiu/yolov9) — Programmable Gradient Information (PGI) + Generalized ELAN; the independent research continuation of the original YOLOv7 authors.
- [**YOLOv10** (Wang et al., 2024, [arXiv:2405.14458](https://arxiv.org/abs/2405.14458))](https://github.com/THU-MIG/yolov10) — removes NMS via consistent dual assignments; "end-to-end real-time detection."
- [**YOLOv11** (Ultralytics, 2024)](https://docs.ultralytics.com/models/yolo11/) — refined C3k2 block, SPPF, C2PSA attention; the current default in the Ultralytics shipping path.

What makes the YOLO family the production default for real-time detection:

- **Anchor-free head.** YOLOv8+ drops anchor boxes; every grid location predicts one box with a learned distribution of offsets. One hyperparameter fewer to tune and one fewer thing to cross-validate per domain.
- **Export-stack coverage.** Ultralytics exports to [ONNX, TensorRT, OpenVINO, CoreML, LiteRT, PaddlePaddle, NCNN, and MNN](https://docs.ultralytics.com/modes/export/) from one CLI. This is more than any other open-source detection codebase.
- **Task-aligned assignment.** Modern YOLOs use TAL (from TOOD) or SimOTA (YOLOX) to assign a label to the highest-scoring aligned prediction, not a fixed-IoU rule. This is why they transfer to new domains with fewer hyperparameter edits.
- **License friction.** Ultralytics's codebase is AGPL-3.0; the weights pretrained on COCO are also AGPL. Commercial use requires an [enterprise license](https://ultralytics.com/license). YOLOv9 / YOLOv10 ship under GPL-3.0; YOLOX is Apache-2.0. **The license question is a staff-level decision** — address it at review time, not at ship time.

### RetinaNet — the one-stage baseline worth remembering

[**RetinaNet** (Lin et al., ICCV 2017, [arXiv:1708.02002](https://arxiv.org/abs/1708.02002))](https://arxiv.org/abs/1708.02002) introduced [focal loss](https://arxiv.org/abs/1708.02002) to close the accuracy gap between one-stage and two-stage detectors by down-weighting easy negatives. RetinaNet is still the default one-stage baseline in `torchvision` and MMDetection because it is boringly stable across domains, easy to debug, and the first detector most teams reach for when they want a clean reference.

- [`torchvision.models.detection.retinanet_resnet50_fpn_v2`](https://pytorch.org/vision/stable/models/retinanet.html) ships pretrained COCO weights.
- MMDetection ships 30+ RetinaNet configs covering ResNet / Swin / ConvNeXt backbones.

Why RetinaNet still earns its slot: when a team's YOLO fine-tune collapses on a new domain and nobody can tell whether it's a data bug or a loss-landscape bug, drop a RetinaNet into the same training loop; if RetinaNet trains cleanly and YOLO does not, the problem is in the YOLO assignment / augmentation path, not the data.

### FCOS and the one-stage family without anchors

[**FCOS** (Tian et al., ICCV 2019, [arXiv:1904.01355](https://arxiv.org/abs/1904.01355))](https://arxiv.org/abs/1904.01355) was the first fully-convolutional anchor-free detector; it influences every modern YOLO head. Ship when the research team needs a transparent, minimal anchor-free baseline to ablate against. `torchvision` ships `fcos_resnet50_fpn`.

## Two-stage detectors — propose-then-classify

Two-stage detectors first generate class-agnostic region proposals, then classify / refine each one. The canonical example is Faster R-CNN; the modern production incarnation is Cascade R-CNN.

### Faster R-CNN (Ren et al., NeurIPS 2015)

[**Faster R-CNN** ([arXiv:1506.01497](https://arxiv.org/abs/1506.01497))](https://arxiv.org/abs/1506.01497) introduced the Region Proposal Network (RPN) — a tiny conv head that scores anchors as object vs background and regresses coarse boxes. The second stage (Fast R-CNN head) classifies each proposal and refines its box. Key production facts:

- Still the default two-stage reference in `torchvision` ([`fasterrcnn_resnet50_fpn_v2`](https://pytorch.org/vision/stable/models/faster_rcnn.html)) and in Detectron2 / MMDetection model zoos.
- Benefits from **more capacity at the head** — more parameters in the second stage translate to better accuracy more reliably than for one-stage detectors, where head capacity is dominated by neck / backbone.
- [**Cascade R-CNN** (Cai & Vasconcelos, CVPR 2018, [arXiv:1712.00726](https://arxiv.org/abs/1712.00726))](https://arxiv.org/abs/1712.00726) chains three heads at increasing IoU thresholds — a cheap +2-4 AP on COCO for a ~10% inference overhead. Default to Cascade R-CNN over vanilla Faster R-CNN when accuracy matters more than inference cost.

### Where two-stage wins

- **Long-tail class geometry.** The proposal stage decouples "is there an object" from "what class." On LVIS (1203 classes with a heavy tail, [`arXiv:1908.03195`](https://arxiv.org/abs/1908.03195)), two-stage detectors with class-balanced sampling consistently beat one-stage detectors at the same backbone scale. One-stage + focal loss is not enough.
- **Dense, small objects on high-resolution input.** With a sensible FPN and a proposal-count budget, Cascade R-CNN at 1280×1280 outperforms a similarly-sized one-stage on small-object AP.
- **Research + ablation.** The staged architecture is easier to isolate: you can freeze the RPN and ablate the head, or freeze the backbone and ablate the RPN, without a ground-up retrain.

### Where two-stage breaks

- **Real-time latency budgets.** Two-stage inference is ~2× slower than one-stage at the same backbone + input size. Do not ship Faster R-CNN at 30 fps on an edge accelerator unless the input is small.
- **Hyperparameter surface.** Anchor scales / ratios, NMS thresholds per stage, proposal counts per stage, sampling fractions — each needs a cross-validation pass when transferring to a new domain. More knobs, more drift.

## Set-prediction detectors — DETR and successors

The set-prediction family treats detection as **direct set prediction**: a fixed-size set of object queries attends over the feature map, and bipartite matching assigns each ground-truth box to one query at training time. No anchors, no NMS, no proposals.

### DETR (Carion et al., ECCV 2020)

[**DETR** ([arXiv:2005.12872](https://arxiv.org/abs/2005.12872))](https://arxiv.org/abs/2005.12872) replaced the detection pipeline with a transformer encoder-decoder and a Hungarian-matcher loss. The original paper's contribution is architectural, not SOTA — vanilla DETR takes **500 epochs** on COCO to converge and misses small objects.

Vanilla DETR is a teaching reference, not a production target. The production successors are:

### Deformable DETR (Zhu et al., ICLR 2021)

[**Deformable DETR** ([arXiv:2010.04159](https://arxiv.org/abs/2010.04159))](https://arxiv.org/abs/2010.04159) replaces full attention with deformable attention that samples a small number of points around each reference location. This fixes the two central problems of the original DETR:

- Convergence: ~10× faster (50 epochs on COCO instead of 500).
- Small-object AP: multi-scale deformable attention lets the decoder attend across feature levels.

### DINO-DETR and friends — the current frontier

[**DINO** (Zhang et al., ICLR 2023, [arXiv:2203.03605](https://arxiv.org/abs/2203.03605))](https://arxiv.org/abs/2203.03605) (not to be confused with the DINO self-supervised method) — "DETR with Improved deNoising anchOr boxes." Combines Deformable DETR with:

- **Contrastive denoising (CDN)** — positive / negative noised ground-truth queries help the decoder disambiguate.
- **Mixed query selection** — encoder features initialise object queries.
- **Look-forward-twice** — decoder refines boxes across layers.

DINO was the first DETR variant to top the COCO leaderboard (63.3 AP with Swin-L). The lineage continues through [**DINOv (for segmentation)**](https://arxiv.org/abs/2211.11324), [**Co-DETR** (Zong et al., ICCV 2023, [arXiv:2211.12860](https://arxiv.org/abs/2211.12860))](https://arxiv.org/abs/2211.12860), and open-vocabulary successors covered in chapter 06.

### RT-DETR — real-time DETR for production edge

[**RT-DETR** (Lv et al., CVPR 2024, [arXiv:2304.08069](https://arxiv.org/abs/2304.08069))](https://arxiv.org/abs/2304.08069) is a Baidu / PaddlePaddle contribution that matches YOLO-family latency on T4 / A100 while dropping NMS entirely. This is the first DETR-family model that is a serious alternative to YOLO on a real-time deployment surface. Ultralytics ships [RT-DETR via its own repo](https://docs.ultralytics.com/models/rtdetr/); the reference code is in [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection).

### Where set-prediction wins

- **Pipelines without NMS.** Removing NMS removes a fragile, domain-dependent, non-differentiable postprocess. For downstream tasks that expect calibrated per-object scores (tracking associations, evaluation under diverse crowd densities), this matters.
- **End-to-end differentiability.** Open-vocabulary extensions (Grounding DINO, chapter 06) and segmentation successors (Mask2Former, chapter 03) build on DETR's set-prediction decoder because it composes cleanly with text queries and mask prediction.
- **Crowded scenes.** No NMS means no duplicate-box arbitration under heavy overlap. On CrowdHuman and similar benchmarks, set-prediction detectors beat NMS-based detectors.

### Where set-prediction breaks

- **Export.** Decoder-based detectors with cross-attention are noticeably harder to export to constrained runtimes than conv-only detectors. Check your target runtime — LiteRT / Core ML / TensorRT all support transformer decoders, but int8 quantization of attention is where most teams discover their export path is not production-ready.
- **Small training sets.** Set-prediction detectors are more data-hungry than YOLO. Under ~5k labelled images per class, a YOLO baseline often beats DINO.
- **Query count as a hard ceiling.** DETR-family models predict a fixed number of objects per image (typically 300-900). Scenes with more ground-truth instances than queries cannot be fully detected — a silent failure mode in dense imagery (satellite, retail shelves, cell microscopy).

## The three families on one page

```
                 One-stage               Two-stage               Set-prediction
                 ─────────               ─────────               ──────────────
Reference        YOLOv8/v11,             Faster R-CNN,           DETR,
model            RetinaNet, FCOS         Cascade R-CNN,          Deformable DETR,
                                         Mask R-CNN              DINO, RT-DETR

Latency          Fastest                 Slowest                 Fast (RT-DETR),
                                                                 slow (vanilla DETR)

NMS              Required (unless        Required                Not required
                 YOLOv10 / NMS-free)

Hyperparameters  Medium                  High (anchors +         Lowest
                                         proposal + sampling)

Long-tail        Weak (focal loss        Strong (RPN decouples   Growing — open-vocab
behaviour        helps but not enough)   objectness)             extensions chapter 06

Small-set        Strong (YOLO            Strong                  Weak under 5k
data regime      transfers quickly)                              images

Export maturity  Strongest               Strong                  Growing

Default for      Real-time edge /        LVIS / long-tail /      Open-vocab / crowded
                 mobile                  dense small objects     scenes / downstream
                                                                 tracking + VLM
```

## Recommended reading at engineer depth

| Paper | Read for | Time |
|---|---|---|
| [Ren et al. — Faster R-CNN (NeurIPS 2015)](https://arxiv.org/abs/1506.01497) | RPN formulation; anchor sampling; the two-stage template every modern detector assumes as the baseline | 60-90 min |
| [Lin et al. — RetinaNet / Focal Loss (ICCV 2017)](https://arxiv.org/abs/1708.02002) | Focal loss derivation; one-stage vs two-stage AP gap; FPN as the neck everyone now uses | 60-90 min |
| [Carion et al. — DETR (ECCV 2020)](https://arxiv.org/abs/2005.12872) | Set-prediction formulation; Hungarian matching; why vanilla DETR converges slowly | 60-90 min |
| [Zhu et al. — Deformable DETR (ICLR 2021)](https://arxiv.org/abs/2010.04159) | Deformable attention; multi-scale sampling; the convergence fix | 45-60 min |
| [Zhang et al. — DINO-DETR (ICLR 2023)](https://arxiv.org/abs/2203.03605) | Contrastive denoising; the recipe that made DETR competitive on COCO | 45-60 min |
| [Lv et al. — RT-DETR (CVPR 2024)](https://arxiv.org/abs/2304.08069) | Hybrid encoder; IoU-aware query selection; the first real-time DETR | 45 min |
| [Ultralytics YOLOv8 docs](https://docs.ultralytics.com/models/yolov8/) + [YOLOv11 docs](https://docs.ultralytics.com/models/yolo11/) | Task-aligned assignment; DFL; decoupled head; anchor-free predictions | 60 min |

Papers to track but not re-read every quarter: YOLOv7, YOLOX, YOLOv9, YOLOv10. The conceptual deltas are incremental once you understand YOLOv8 and RT-DETR.

## Summary

- One-stage (YOLO family, RetinaNet, FCOS) wins on real-time edge deployment and transfers quickly to new domains.
- Two-stage (Faster R-CNN, Cascade R-CNN) wins on long-tail class geometry and small-object accuracy in high-resolution imagery.
- Set-prediction (DETR → Deformable DETR → DINO → RT-DETR) wins when NMS is a liability, when the downstream pipeline is a tracker or a VLM, and when open-vocabulary extensions matter.
- The right answer depends on the deployment surface — chapter 02 pins it down.
- Read the five papers above once each at engineer depth; the YOLO family deltas can be tracked via the Ultralytics docs.
