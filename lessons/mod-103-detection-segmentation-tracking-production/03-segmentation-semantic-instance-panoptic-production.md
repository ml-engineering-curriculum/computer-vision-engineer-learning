# Segmentation in Production — Semantic, Instance, Panoptic

## Why this matters

Segmentation is the task where "what pixels belong to this object" starts to drive downstream behaviour: a robot's grasp plan, a car's driveable-area mask, a photo app's background-replace, a radiologist's contour overlay. The three formulations — semantic, instance, panoptic — are not interchangeable. Picking the wrong one leaks into product behaviour.

This chapter names what each formulation predicts, the modern model that ships against each (and the universal architecture that ships against all three), and the production-shaped trade-offs. Chapter 04 covers the promptable formulation (SAM / SAM 2) separately because it is a production *operator*, not a trained-per-class model.

## The three formulations on one page

- **Semantic segmentation.** Every pixel gets a class label. Classes are predefined and known at training time. Two cars touching at the bumper collapse into one `"car"` region — there is no notion of instance.
- **Instance segmentation.** Each predicted object is a `(class_id, score, mask)` tuple. The same two cars are two separate masks. Only *thing* classes (countable objects: person, car, dog) are predicted; *stuff* classes (road, sky, grass) are typically ignored or handled by a separate head.
- **Panoptic segmentation** (Kirillov et al., CVPR 2019, [`arXiv:1801.00868`](https://arxiv.org/abs/1801.00868)). The unified formulation: every pixel gets a class label *and* an instance ID. Stuff classes have a single implicit instance; thing classes are per-object. The two touching cars get two instance IDs; the road underneath gets one `"road"` stuff label.

Pick the formulation from the product behaviour, not from the paper. If downstream code needs "which specific object is this pixel part of," you need instance or panoptic. If downstream code only needs "is this pixel background or foreground," semantic is enough.

## Semantic segmentation — the DeepLab / UperNet lineage, now Mask2Former

### Historical baselines worth knowing

- [**FCN** (Long et al., CVPR 2015, [arXiv:1411.4038](https://arxiv.org/abs/1411.4038))](https://arxiv.org/abs/1411.4038) — the first fully-convolutional semantic segmenter. Historical, but the pattern of "backbone → decoder → per-pixel classifier" was set here.
- [**U-Net** (Ronneberger et al., MICCAI 2015, [arXiv:1505.04597](https://arxiv.org/abs/1505.04597))](https://arxiv.org/abs/1505.04597) — the encoder-decoder with skip connections that still dominates medical / microscopy segmentation. If you are working in a domain where labelled data is scarce and the segmentation task is fairly constrained (one or two classes, high-resolution input), U-Net variants beat transformer-based models more often than the literature suggests.
- [**DeepLabV3+** (Chen et al., ECCV 2018, [arXiv:1802.02611](https://arxiv.org/abs/1802.02611))](https://arxiv.org/abs/1802.02611) — atrous convolutions + ASPP + encoder-decoder. For a decade, the datacenter semantic-segmentation default. Still a reasonable baseline.
- [**UperNet** (Xiao et al., ECCV 2018, [arXiv:1807.10221](https://arxiv.org/abs/1807.10221))](https://arxiv.org/abs/1807.10221) — the default decoder MMSegmentation pairs with a Swin / ConvNeXt backbone for ADE20K.

### The transformer wave

- [**SETR** (Zheng et al., CVPR 2021, [arXiv:2012.15840](https://arxiv.org/abs/2012.15840))](https://arxiv.org/abs/2012.15840) — ViT as backbone with a transformer-style decoder.
- [**Segmenter** (Strudel et al., ICCV 2021, [arXiv:2105.05633](https://arxiv.org/abs/2105.05633))](https://arxiv.org/abs/2105.05633) — class-query tokens.
- [**SegFormer** (Xie et al., NeurIPS 2021, [arXiv:2105.15203](https://arxiv.org/abs/2105.15203))](https://arxiv.org/abs/2105.15203) — hierarchical transformer backbone (Mix-Transformer) + a 4-layer MLP decoder. The best-known transformer baseline for real-time semantic segmentation. [Hugging Face Transformers ships `SegformerForSemanticSegmentation`](https://huggingface.co/docs/transformers/model_doc/segformer) with ADE20K + Cityscapes weights.

### Where to land today

For most production semantic-segmentation tasks on a GPU, default to one of:

1. **Mask2Former** (section below) — unifies all three formulations.
2. **UperNet + Swin / ConvNeXt** — stable, well-documented in MMSegmentation.
3. **SegFormer** — when real-time latency on edge GPU is the driver.
4. **U-Net** — when the domain is medical / microscopy / aerial and labelled data is scarce.
5. **DeepLabV3+ with MobileNetV3** — when the target is a mobile NPU with a mature export path.

## Instance segmentation — Mask R-CNN and its successors

### Mask R-CNN (He et al., ICCV 2017)

[**Mask R-CNN** ([arXiv:1703.06870](https://arxiv.org/abs/1703.06870))](https://arxiv.org/abs/1703.06870) extends Faster R-CNN with a per-RoI mask head. Three things make it the production default for instance segmentation whenever accuracy is prioritised over latency:

- **RoIAlign** — the correction to RoIPool that aligns features sub-pixel-accurately with the proposal. This is the one implementation detail that matters most for small-object mask AP.
- **Mask head is a small FCN.** The mask head is a tiny 4-layer conv net, per class, producing a 28×28 mask that is resized to the original box. Cheap, compositional, and the same head slots onto Faster R-CNN, Cascade R-CNN, or any two-stage detector.
- **Reference implementations everywhere.** [Detectron2](https://github.com/facebookresearch/detectron2), [MMDetection](https://github.com/open-mmlab/mmdetection), [`torchvision.models.detection.maskrcnn_resnet50_fpn_v2`](https://pytorch.org/vision/stable/models/mask_rcnn.html) all ship Mask R-CNN as the first-class instance-seg path.

### Cascade Mask R-CNN

[Cai & Vasconcelos's Cascade R-CNN](https://arxiv.org/abs/1712.00726) + a mask head at each stage is the current accuracy-first default for instance segmentation in Detectron2 / MMDetection. A ~10% latency cost for +2-4 AP on COCO. Ship when accuracy matters more than inference cost.

### YOLACT and the one-stage instance line

[**YOLACT** (Bolya et al., ICCV 2019, [arXiv:1904.02689](https://arxiv.org/abs/1904.02689))](https://arxiv.org/abs/1904.02689) and [**SOLO / SOLOv2** (Wang et al., NeurIPS 2020, [arXiv:2003.10152](https://arxiv.org/abs/2003.10152))](https://arxiv.org/abs/2003.10152) were the first real-time instance-segmentation lines. Mostly superseded by:

- [**YOLOv8-seg** and **YOLOv11-seg**](https://docs.ultralytics.com/tasks/segment/) — the Ultralytics instance-segmentation task. The default real-time instance-seg path; prototype-mask-based (YOLACT descendant).
- **RT-DETR-seg** variants — emerging; worth tracking but not yet first-class in the shipping repos.

For edge / real-time instance segmentation the default is YOLOv8/v11-seg; for the cloud the default is Mask2Former or Cascade Mask R-CNN.

## Panoptic segmentation and the universal architecture — Mask2Former

### Panoptic FPN (Kirillov et al., CVPR 2019)

[**Panoptic FPN** ([arXiv:1901.02446](https://arxiv.org/abs/1901.02446))](https://arxiv.org/abs/1901.02446) — the first widely used panoptic baseline, with an instance branch (Mask R-CNN) and a semantic branch sharing an FPN. Historical; use for conceptual grounding. Detectron2 ships it as a baseline.

### MaskFormer → Mask2Former

Both papers come from the Meta FAIR line.

- [**MaskFormer** (Cheng et al., NeurIPS 2021, [arXiv:2107.06278](https://arxiv.org/abs/2107.06278))](https://arxiv.org/abs/2107.06278) reframed segmentation as **mask classification** rather than per-pixel classification: a transformer decoder predicts a set of `(class, binary mask)` tuples, exactly like DETR but with masks instead of boxes. One architecture, three tasks (semantic, instance, panoptic) depending only on how ground truth is matched.
- [**Mask2Former** (Cheng et al., CVPR 2022, [arXiv:2112.01527](https://arxiv.org/abs/2112.01527))](https://arxiv.org/abs/2112.01527) — "Masked-attention Mask Transformer." Replaces full cross-attention with masked attention that only attends inside the predicted mask region. Three wins:
    - **State-of-the-art on all three tasks.** At release: 57.8 PQ on COCO panoptic, 50.1 AP on COCO instance, 57.7 mIoU on ADE20K semantic — all from the *same* architecture with only training-time matching differences.
    - **Multi-scale deformable attention + masked attention** — the convergence fix DETR needed.
    - **Reference code:** [`facebookresearch/Mask2Former`](https://github.com/facebookresearch/Mask2Former), [`detrex`](https://github.com/IDEA-Research/detrex), and `MaskFormer`-style configs in Detectron2 and MMSegmentation.

Mask2Former is now the universal production default when the surface is datacenter GPU. If you are shipping panoptic segmentation, ship Mask2Former with a Swin-L or ConvNeXt-L backbone and call it done — the model still leads the ADE20K and COCO panoptic benchmarks.

### Why "mask classification" matters beyond leaderboard numbers

- One model, all three formulations — you train the same architecture differently rather than owning three model families.
- Composes with text queries (chapter 06's Grounding DINO + SAM 2 and OWLv2 are set-prediction descendants).
- Removes the per-pixel-softmax formulation that makes semantic models struggle with instances.

### OneFormer and successors

[**OneFormer** (Jain et al., CVPR 2023, [arXiv:2211.06220](https://arxiv.org/abs/2211.06220))](https://arxiv.org/abs/2211.06220) — one trained model that at inference time switches between semantic / instance / panoptic via a task token. Useful when the product ships multiple tasks on the same input stream; evaluate when a Mask2Former per task is too expensive.

## Shipping-framework summary (expanded in chapter 07)

| Framework | Semantic | Instance | Panoptic | Export | Licence |
|---|---|---|---|---|---|
| [Detectron2](https://github.com/facebookresearch/detectron2) | OK (DeepLab, Mask2Former via projects/) | Excellent (Mask R-CNN, Cascade, Mask2Former) | Excellent | Decent (torchscript / ONNX) | Apache-2.0 |
| [MMDetection](https://github.com/open-mmlab/mmdetection) | N/A — see MMSegmentation | Excellent (every family) | Good | Decent (via MMDeploy) | Apache-2.0 |
| [MMSegmentation](https://github.com/open-mmlab/mmsegmentation) | Excellent | N/A | Via Mask2Former configs | Decent (via MMDeploy) | Apache-2.0 |
| [Ultralytics](https://github.com/ultralytics/ultralytics) | Limited | Excellent (YOLOv8/v11-seg) | None | Best (ONNX, TRT, CoreML, LiteRT, NCNN, ...) | AGPL-3.0 |
| [HF Transformers](https://huggingface.co/docs/transformers/) | SegFormer, Mask2Former, OneFormer | Mask2Former, OneFormer | Mask2Former, OneFormer | OK (ONNX via Optimum) | Apache-2.0 |

Default stance:

- **Semantic** → MMSegmentation or HF Transformers (SegFormer).
- **Instance real-time** → Ultralytics YOLOv8/v11-seg.
- **Instance accuracy-first** → Detectron2 Mask R-CNN / Cascade Mask R-CNN.
- **Panoptic or unified** → Mask2Former via `detrex` or `facebookresearch/Mask2Former`.

## Boundaries to other modules

Segmentation is a crossroads. Name the boundaries in design docs:

- **Pretrained encoders** come from mod-102. Swin / ConvNeXt / DINOv2 as encoders for segmentation heads.
- **Promptable segmentation (SAM / SAM 2)** is chapter 04 of this module. Promptable segmentation is a *data-production and interactive-tool* operator; trained segmentation models (this chapter) are *inference-time* operators.
- **Open-vocabulary segmentation** is chapter 06 of this module. Grounded-SAM, OpenSeg, ODISE.
- **Masks as a generative conditioning signal** is [`mod-106`](../mod-106-generative-vision-and-diffusion). ControlNet and inpainting consume segmentation masks; segmentation quality feeds directly into generative quality.
- **Masks on a 3D scene** is [`mod-104`](../mod-104-3d-vision-nerf-and-gaussian-splatting) and [`mod-110`](../mod-110-perception-for-autonomous-systems). Lifting 2D instance masks into a BEV / Gaussian / NeRF representation is where segmentation meets 3D perception.
- **Domain-specific eval** is [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety). mIoU on ADE20K / COCO panoptic is a proxy; chapter 08 names when the proxy is misleading.

## Metrics that matter

Know these cold.

- **mIoU** (mean Intersection-over-Union) — the semantic-segmentation standard. Averaged across classes; the "mean" hides long-tail collapse — always publish per-class IoU alongside.
- **AP (mask AP)** — instance-segmentation AP. Same COCO integral-under-PR formulation as detection, but IoU is between masks instead of boxes.
- **PQ (Panoptic Quality)** — from [Kirillov et al., CVPR 2019](https://arxiv.org/abs/1801.00868). `PQ = SQ × RQ`, where SQ is segmentation quality (average IoU of matched segments) and RQ is recognition quality (F1 over segments). The canonical panoptic metric; split into `PQ_thing` and `PQ_stuff`.
- **Boundary F-score** / **BoundaryIoU** — for applications that care about the mask edge (ControlNet, inpainting, medical contouring), mIoU is not enough; see [`arXiv:2103.16562`](https://arxiv.org/abs/2103.16562).

Mod-108 covers robustness evaluation; this chapter expects you can quote these four cold.

## Recommended reading at engineer depth

| Paper | Read for | Time |
|---|---|---|
| [He et al. — Mask R-CNN (ICCV 2017)](https://arxiv.org/abs/1703.06870) | RoIAlign; mask-head design; the production baseline for instance seg | 60-90 min |
| [Kirillov et al. — Panoptic Segmentation (CVPR 2019)](https://arxiv.org/abs/1801.00868) | The panoptic formulation + PQ metric derivation | 45 min |
| [Chen et al. — DeepLabV3+ (ECCV 2018)](https://arxiv.org/abs/1802.02611) | Atrous conv + ASPP; the semantic baseline | 45 min |
| [Cheng et al. — MaskFormer (NeurIPS 2021)](https://arxiv.org/abs/2107.06278) | Mask-classification reformulation | 60 min |
| [Cheng et al. — Mask2Former (CVPR 2022)](https://arxiv.org/abs/2112.01527) | Masked attention; one architecture for three tasks; the current production default | 60-90 min |
| [Xie et al. — SegFormer (NeurIPS 2021)](https://arxiv.org/abs/2105.15203) | MiT backbone + lightweight MLP decoder; real-time semantic | 45 min |
| [Ronneberger et al. — U-Net (MICCAI 2015)](https://arxiv.org/abs/1505.04597) | Why skip-connected encoder-decoder still dominates small-data medical / microscopy | 30-45 min |

## Summary

- Pick the formulation (semantic / instance / panoptic) from the product behaviour, not from the paper.
- For most datacenter segmentation tasks in 2026, Mask2Former is the universal default across all three formulations.
- For real-time instance segmentation on edge, YOLOv8/v11-seg is the default.
- Semantic-only, real-time → SegFormer or MMSegmentation + UperNet; small-data medical → U-Net.
- Metrics: mIoU (semantic), mask AP (instance), PQ (panoptic), BoundaryIoU (edge-sensitive apps).
- Segmentation sits at the crossroads of mod-102 (encoders), mod-106 (generative conditioning), mod-104/110 (3D), and mod-108 (eval).
