# mod-103 — Detection, Segmentation, and Multi-Object Tracking at Production Scale

**Estimated effort:** 20 hours.

**Scope.** Builds the production detection / segmentation / tracking column of the perception stack. Compares one-stage (YOLO v8-v11, RetinaNet, FCOS), two-stage (Faster R-CNN, Cascade R-CNN, Mask R-CNN), and set-prediction (DETR, Deformable DETR, DINO-DETR, RT-DETR) detectors — and defends the staff-level choice per deployment surface. Ships semantic / instance / panoptic segmentation with Mask R-CNN, Mask2Former, and SAM / SAM 2 (promptable segmentation as a production operator). Ships multi-object tracking with the SORT family (SORT / DeepSORT / ByteTrack / OC-SORT / BoT-SORT) and names where end-to-end trackers (MOTR / MOTRv2 / MeMOTR) are and are not shipping. Ships open-vocabulary detection and segmentation with Grounding DINO, OWL-ViT / OWLv2, and SAM 2 — bridging VLM output (`mod-105`) into the detection / segmentation layer for long-tail and novel classes. Uses Detectron2, MMDetection, MMSegmentation, Ultralytics, and MMTracking as the shipping frameworks. Evaluates against COCO, ADE20K, LVIS, Open Images V7 — and names when the public benchmark is a proxy and when a domain-specific evaluation is required (handoff to `mod-108`).

## Peer / dependent modules

- [`mod-101`](../mod-101-cv-role-and-perception-stack-architecture) — perception-stack overview; this module fills block [5] (detection / segmentation / tracking heads) of the staff-level stack map.
- [`mod-102`](../mod-102-deep-cv-architectures-and-pretraining) — the backbones (CNN + transformer + DINOv2) these detection / segmentation heads attach to.
- [`mod-104`](../mod-104-3d-vision-nerf-and-gaussian-splatting) — 3D detection / BEV. 2D detection in this module; 3D lives in mod-104 and mod-110.
- [`mod-105`](../mod-105-vision-language-and-multimodal-models) — VLMs are the upstream of open-vocabulary detection + segmentation (chapter 06).
- [`mod-106`](../mod-106-generative-vision-and-diffusion) — ControlNet + inpainting consume segmentation masks produced here.
- [`mod-107`](../mod-107-cv-data-engineering-and-synthetic-data) — the data pipelines that feed detector / segmenter training and the SAM-assisted annotation tooling.
- [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety) — robustness / domain-shift evaluation that chapter 08 hands off into.
- [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment) — compression + export of detectors / segmenters / trackers for edge deployment.
- [`mod-110`](../mod-110-perception-for-autonomous-systems) — 3D detection / BEV / autonomous-driving perception that consumes trackers.

## Learning objectives

- Compare one-stage (YOLO v8-v11, RetinaNet, FCOS), two-stage (Faster R-CNN, Cascade R-CNN), and set-prediction (DETR, Deformable DETR, DINO-DETR, RT-DETR) detectors and defend the detector-family choice per deployment surface.
- Ship semantic / instance / panoptic segmentation with Mask R-CNN, Cascade Mask R-CNN, Mask2Former, and SAM / SAM 2 as the promptable-segmentation operator. Use Detectron2, MMDetection, MMSegmentation, and Ultralytics as the shipping frameworks.
- Ship multi-object tracking with the SORT family (SORT / DeepSORT / ByteTrack / OC-SORT / BoT-SORT) using MMTracking / Ultralytics / Supervision as reference implementations; evaluate end-to-end trackers (MOTR, MOTRv2, MeMOTR) as R&D.
- Ship open-vocabulary detection and segmentation with Grounding DINO, OWL-ViT / OWLv2, YOLO-World, and SAM 2 — bridging VLM output into the detection / segmentation layer for long-tail classes.
- Evaluate against COCO, ADE20K, LVIS, Open Images V7, MOT17 / MOT20 / DanceTrack — and know when the public benchmark is load-bearing and when a domain-specific evaluation is required (handoff to `mod-108`).
- Cite the boundaries to the generative side (ControlNet / inpainting consume segmentation masks — `mod-106`) and to 3D (3D detection / BEV lives in `mod-104` and `mod-110`).

## Chapters

1. [`01-detector-families-one-stage-two-stage-set-prediction.md`](01-detector-families-one-stage-two-stage-set-prediction.md) — the three detector families, what each assumes, and where each breaks.
2. [`02-detector-choice-per-deployment-surface.md`](02-detector-choice-per-deployment-surface.md) — the surface-to-family decision tree + the one-pager defence template.
3. [`03-segmentation-semantic-instance-panoptic-production.md`](03-segmentation-semantic-instance-panoptic-production.md) — semantic / instance / panoptic segmentation; Mask R-CNN, Mask2Former, SegFormer, U-Net.
4. [`04-promptable-segmentation-sam-and-sam2.md`](04-promptable-segmentation-sam-and-sam2.md) — SAM and SAM 2 as production operators; deployment patterns.
5. [`05-multi-object-tracking-sort-family-and-end-to-end.md`](05-multi-object-tracking-sort-family-and-end-to-end.md) — SORT family + end-to-end trackers; MMTracking as the reference.
6. [`06-open-vocabulary-detection-and-segmentation.md`](06-open-vocabulary-detection-and-segmentation.md) — OWLv2, Grounding DINO, YOLO-World, Grounded-SAM.
7. [`07-shipping-frameworks-detectron2-mmdetection-mmsegmentation-ultralytics-mmtracking.md`](07-shipping-frameworks-detectron2-mmdetection-mmsegmentation-ultralytics-mmtracking.md) — the five shipping frameworks + the two-framework rule.
8. [`08-evaluation-coco-ade20k-lvis-open-images-and-when-to-switch.md`](08-evaluation-coco-ade20k-lvis-open-images-and-when-to-switch.md) — benchmarks + when the public proxy stops being load-bearing; mod-108 handoff.

## Exercises

Prompts in [`exercises/`](exercises/). Solutions are not in this repo — they live in the paired [`computer-vision-engineer-solutions`](https://github.com/ml-engineering-curriculum/computer-vision-engineer-solutions) repo, generated separately.

- [`exercise-01-detector-family-choice-drill.md`](exercises/exercise-01-detector-family-choice-drill.md) — defended detector-family + model choice one-pager for a concrete scenario.
- [`exercise-02-yolo-v11-training-and-deployment-walkthrough.md`](exercises/exercise-02-yolo-v11-training-and-deployment-walkthrough.md) — train YOLOv11 via Ultralytics; export to two deployment targets; parity report.
- [`exercise-03-detectron2-mmdetection-cross-framework-port.md`](exercises/exercise-03-detectron2-mmdetection-cross-framework-port.md) — same Cascade Mask R-CNN in Detectron2 and MMDetection; port weights both directions; parity report.
- [`exercise-04-mask2former-panoptic-segmentation-production-recipe.md`](exercises/exercise-04-mask2former-panoptic-segmentation-production-recipe.md) — Mask2Former panoptic fine-tune + PQ evaluation + production readiness report.
- [`exercise-05-sam-and-sam2-promptable-segmentation-pipeline.md`](exercises/exercise-05-sam-and-sam2-promptable-segmentation-pipeline.md) — SAM click-to-mask tool + SAM 2 video mask-propagation tool.
- [`exercise-06-bytetrack-and-oc-sort-multi-object-tracking.md`](exercises/exercise-06-bytetrack-and-oc-sort-multi-object-tracking.md) — ByteTrack vs OC-SORT bake-off with HOTA / MOTA / IDF1.
- [`exercise-07-open-vocab-detection-with-grounding-dino-owlvit.md`](exercises/exercise-07-open-vocab-detection-with-grounding-dino-owlvit.md) — Grounding DINO vs OWLv2 vs YOLO-World bake-off + Grounded-SAM wiring.

## Labs and quizzes

- [`labs/`](labs/) — long-form hands-on labs (none yet scoped; the module's hands-on work is covered by the exercises).
- [`quizzes/`](quizzes/) — knowledge checks (none yet; follow-up autonomous cycle).

## External references

See [`resources.md`](resources.md) for the curated papers, codebases, benchmarks, frameworks, and vendor references this module ships against.
