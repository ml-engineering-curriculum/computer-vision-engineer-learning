# Detection, Segmentation, and Tracking Metrics

## Why this matters

The classic CV tasks — detection, segmentation, tracking — have well-defined, canonical metrics. You do not invent them. You pick the right one, decompose it the right way, and report it with uncertainty. The failure modes are mostly "wrong metric for the operating point" or "right metric, hidden by aggregation". This chapter walks the metric set an evaluation plan must cover end-to-end and names the pycocotools / panopticapi / TrackEval libraries that are the reference implementations.

The context is: a model from [mod-103](../mod-103-detection-segmentation-tracking-production/) arrives at the eval gate with a number on a public benchmark. Your job is to produce the per-slice, per-task, uncertainty-quantified table that the gate can sign off on.

## Detection — AP, mAP, and AR

### The definition, concretely

Average Precision (AP) at a given IoU threshold is the area under the precision-recall curve for one class at that threshold. Mean Average Precision (mAP) averages AP across classes — and, under the COCO convention, also across IoU thresholds. The reference specification is [Lin et al., "Microsoft COCO: Common Objects in Context" (ECCV 2014, arXiv:1405.0312)](https://arxiv.org/abs/1405.0312) and the reference implementation is [`pycocotools`](https://github.com/cocodataset/cocoapi).

The COCO decomposition a review needs to see:

| Field | Definition | Why you report it |
|---|---|---|
| `AP` (aka `mAP`) | Mean over classes and IoU ∈ {0.5, 0.55, ..., 0.95} | The headline COCO number |
| `AP_50` | Mean over classes at IoU=0.5 (Pascal-VOC style) | The forgiving-localisation number; often the product-relevant one |
| `AP_75` | Mean over classes at IoU=0.75 | The tight-localisation number |
| `AP_s / AP_m / AP_l` | AP for objects with area < 32² / in [32², 96²] / > 96² px | Scale-decomposition — the small-object story is often the regression story |
| `AR_1 / AR_10 / AR_100` | Average recall at max 1 / 10 / 100 detections per image | Recall ceiling at common operating points |
| Per-class AP | AP for each class | The thing that catches long-tail collapse |

Report all of these. "mAP went up" is not a shippable statement; "mAP went up 0.8 driven by `AP_m` on head classes, with `AP_s` on `pedestrian_occluded` down 1.2" is.

### LVIS extensions

[LVIS (Gupta, Dollár, Girshick, CVPR 2019, arXiv:1908.03195)](https://arxiv.org/abs/1908.03195) adds the long-tail decomposition:

- `AP_r` — AP on rare classes (1-10 train images per class).
- `AP_c` — AP on common classes (11-100 train images).
- `AP_f` — AP on frequent classes (> 100 train images).

Adopt these splits whenever your class distribution is long-tailed, not just on LVIS. The three-way decomposition tells you whether a model is learning the tail or chasing head-class AP.

### Open Images conventions

[Open Images V7 (Kuznetsova et al., IJCV 2020, arXiv:1811.00982)](https://arxiv.org/abs/1811.00982) uses a modified AP with:

- A **class hierarchy** — each box is scored against its labelled class and against each ancestor; a detector that predicts "fruit" when GT is "apple" gets credit at the ancestor level.
- **Group-of boxes** — one ground-truth box represents a dense cluster; the evaluator treats any matching detection inside it as correct.
- **Verified-negative labels** — classes known-absent are scored as true negatives, which eliminates the "no-annotation ≠ absent" problem.

Do not blindly compare Open Images AP against COCO AP; they are different numerators.

### Operating-point metrics beyond AP

AP integrates across the precision-recall curve. Most products do not care about the integral; they care about a specific operating point. Report the operating-point metric alongside AP:

- **Precision at a fixed recall level** — "95% recall, what is my precision?" The surveillance / safety-critical default.
- **Recall at a fixed false-positives-per-image (FPPI)** — the pedestrian-detection convention; see [Dollár, Wojek, Schiele, Perona, "Pedestrian Detection: A Benchmark" (CVPR 2009)](https://doi.org/10.1109/CVPR.2009.5206631) and [KITTI's pedestrian benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php).
- **F1 at a chosen score threshold** — the balanced-precision-recall number.
- **mAP@0.5 only** — Pascal-VOC style; when your product tolerates loose boxes.
- **Latency-weighted AP** — accuracy per inference millisecond; essential on edge.

Pin the operating point in the evaluation plan, not after seeing the curve. Choosing the threshold after seeing the data is a form of test-set tuning.

### The reference implementation idiom

```python
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

coco_gt = COCO("annotations/instances_val2017.json")
coco_dt = coco_gt.loadRes("predictions.json")       # YOUR predictions in COCO results format

coco_eval = COCOeval(coco_gt, coco_dt, iouType="bbox")
coco_eval.evaluate()
coco_eval.accumulate()
coco_eval.summarize()                                # prints the 12-line COCO table

# Per-class AP (not printed by summarize)
per_class_ap = coco_eval.eval["precision"][:, :, :, 0, -1].mean(axis=(0, 1))
```

For LVIS use [`lvis-api`](https://github.com/lvis-dataset/lvis-api); for Open Images use the [Open Images evaluation protocol code](https://github.com/tensorflow/models/tree/master/research/object_detection/metrics). For COCO-style implementations outside `pycocotools`, [`torchmetrics.detection.MeanAveragePrecision`](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html) and [`mmdet.evaluation.CocoMetric`](https://mmdetection.readthedocs.io/en/latest/api.html#mmdet-evaluation) are the common alternatives.

## Semantic segmentation — mIoU, pixel accuracy, and friends

### The metric set

- **Pixel accuracy** — fraction of correctly classified pixels. Dominated by frequent classes; almost always misleading alone.
- **mean IoU (mIoU)** — mean over classes of `TP / (TP + FP + FN)` pixel-wise. The canonical semantic-seg number. Reference: [Everingham et al., "The Pascal Visual Object Classes (VOC) Challenge" (IJCV 2010)](https://link.springer.com/article/10.1007/s11263-009-0275-4).
- **Frequency-weighted IoU (fwIoU)** — mIoU weighted by class frequency. Useful when the class distribution is wildly uneven and the aggregate is still informative.
- **Boundary IoU (bIoU)** — IoU evaluated on a boundary band around the mask. Reference: [Cheng, Girshick, Dollár, Berg, Kirillov, "Boundary IoU" (CVPR 2021, arXiv:2103.16562)](https://arxiv.org/abs/2103.16562). Catches models that get the interior right and the boundary wrong (a common segmenter failure mode).
- **Per-class IoU table** — always report; mIoU hides class-specific collapse.

The reference benchmarks to know: [ADE20K (Zhou et al., CVPR 2017, arXiv:1608.05442)](https://arxiv.org/abs/1608.05442), [Cityscapes (Cordts et al., CVPR 2016, arXiv:1604.01685)](https://arxiv.org/abs/1604.01685), [Pascal VOC](http://host.robots.ox.ac.uk/pascal/VOC/). Implementation: [`mmsegmentation.evaluation.IoUMetric`](https://mmsegmentation.readthedocs.io/en/latest/api.html), or the [`torchmetrics.classification.MulticlassJaccardIndex`](https://lightning.ai/docs/torchmetrics/stable/classification/jaccard_index.html) wrapped for images.

## Instance segmentation — mask AP

COCO-style mask AP uses the same AP machinery as box AP but with IoU computed over masks rather than boxes. `pycocotools` supports it with `iouType="segm"`. Report the same 12-row table: `AP / AP_50 / AP_75 / AP_s / AP_m / AP_l / AR_1 / AR_10 / AR_100 / AR_s / AR_m / AR_l`.

## Panoptic segmentation — Panoptic Quality

### The definition

Panoptic Quality (PQ) unifies semantic and instance segmentation into one number. Introduced in [Kirillov, He, Girshick, Rother, Dollár, "Panoptic Segmentation" (CVPR 2019, arXiv:1801.00868)](https://arxiv.org/abs/1801.00868):

$$
\mathrm{PQ} = \underbrace{\frac{\sum_{(p,g) \in TP} \mathrm{IoU}(p,g)}{|TP|}}_{\text{Segmentation Quality (SQ)}} \times \underbrace{\frac{|TP|}{|TP| + \tfrac{1}{2}|FP| + \tfrac{1}{2}|FN|}}_{\text{Recognition Quality (RQ)}}
$$

Reported as `PQ`, decomposed into `SQ` (how good are the matched masks) and `RQ` (F1 over matched segments). A model that gets every instance right but the mask boundaries wrong moves `SQ` without `RQ`; a model that mis-counts instances moves `RQ` without `SQ`. Report both.

Also report `PQ^Th` and `PQ^St` — PQ on `things` vs `stuff` classes separately. Many panoptic models trade stuff quality for thing quality under the hood.

### Reference implementation

[`panopticapi`](https://github.com/cocodataset/panopticapi) is the reference COCO Panoptic evaluator. [`mmdet.evaluation.CocoPanopticMetric`](https://mmdetection.readthedocs.io/en/latest/api.html) wraps it. The format is: a single PNG per image where pixel value `= class_id * 1000 + instance_id` (COCO-Panoptic convention).

## Multi-object tracking — MOTA, IDF1, HOTA

### MOTA

[Multi-Object Tracking Accuracy (MOTA)](https://doi.org/10.1155/2008/246309) (Bernardin & Stiefelhagen, 2008; formalised at the [CLEAR MOT metrics](https://link.springer.com/article/10.1155/2008/246309)) sums frame-level errors:

$$
\mathrm{MOTA} = 1 - \frac{\sum_t (FN_t + FP_t + IDSW_t)}{\sum_t g_t}
$$

where `IDSW` is ID switches and `g_t` is the number of ground-truth tracks at frame `t`. Dominated by detection failures (`FN`, `FP`) at low IoU; identity failures (`IDSW`) are a rare event even in bad trackers. Hence MOTA under-weights association quality.

### IDF1

[IDF1 (Ristani, Solera, Zou, Cucchiara, Tomasi, "Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking" (ECCV 2016 Workshops, arXiv:1609.01775))](https://arxiv.org/abs/1609.01775) is the F1 over identity-mapped frames — it solves a bipartite matching between predicted and ground-truth trajectories and then computes F1 at the frame level. IDF1 over-weights long trajectories; a one-frame ID switch on a 1000-frame track barely moves it.

### HOTA — the modern choice

[Higher Order Tracking Accuracy (HOTA)](https://link.springer.com/article/10.1007/s11263-020-01375-2) (Luiten, Osep, Dendorfer, Torr, Geiger, Leal-Taixé, Leibe, "HOTA: A Higher Order Metric for Evaluating Multi-object Tracking" (IJCV 2020, arXiv:2009.07736)) decomposes tracking quality into:

$$
\mathrm{HOTA}_\alpha = \sqrt{\mathrm{DetA}_\alpha \cdot \mathrm{AssA}_\alpha}
$$

- `DetA` (Detection Accuracy) — Jaccard index of detections at IoU threshold `α`.
- `AssA` (Association Accuracy) — Jaccard of correctly associated detection pairs.
- `HOTA` is then averaged over `α ∈ [0.05, 0.1, ..., 0.95]`.

HOTA balances detection and association quality in a way MOTA and IDF1 do not. Use it as the headline tracking metric; report MOTA and IDF1 alongside for backwards comparability. Reference implementation: [`TrackEval`](https://github.com/JonathonLuiten/TrackEval). It is the canonical MOT evaluation library, used by MOTChallenge and most follow-on benchmarks.

### Which to report

For a shipping report:

- **HOTA / DetA / AssA** as the headline.
- **MOTA / IDF1 / IDSW** for continuity with prior literature.
- **Per-class HOTA** if the tracker is multi-class.
- **Track-length histogram** — the per-GT-track completion distribution. One number hides fragmentation.
- **Latency / throughput** on the target surface. A tracker only runs at product speed; evaluate at that speed.

## Pose estimation — OKS AP

For human pose: [COCO Keypoints (Lin et al., ECCV 2014)](https://arxiv.org/abs/1405.0312) introduced Object Keypoint Similarity (OKS), which replaces the IoU in the AP machinery with a Gaussian-distance measure between predicted and ground-truth keypoints, normalised by the per-keypoint variance. `pycocotools.cocoeval.COCOeval` with `iouType="keypoints"` is the reference. Report OKS-AP at [0.5, 0.75, 0.5-0.95] and per-keypoint PCK ([Percentage of Correct Keypoints](https://arxiv.org/abs/1312.4659)) alongside — individual keypoint failures (e.g., occluded wrists) are hidden by the integrated score.

## 3D detection / segmentation (brief, deferred to [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/))

- **KITTI 3D AP** — 11-point (old) or 40-point (new, use this) interpolation over precision-recall; IoU is BEV or 3D box IoU. Reference: [Simonelli et al., "Disentangling Monocular 3D Object Detection" (ICCV 2019, arXiv:1905.12365)](https://arxiv.org/abs/1905.12365) for the 40-point protocol.
- **nuScenes NDS** — the [nuScenes detection score](https://www.nuscenes.org/object-detection) combines mAP with five True Positive metrics (ATE / ASE / AOE / AVE / AAE); the [nuscenes-devkit](https://github.com/nutonomy/nuscenes-devkit) is the reference.
- **Waymo APH** — Average Precision weighted by Heading accuracy, [Waymo Open Dataset challenge metric](https://waymo.com/open/challenges/).

[mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) covers the depth; this chapter just names the surfaces.

## The per-slice × per-class × per-IoU reporting idiom

The three-dimensional reporting cube that an eval review needs to see:

```python
# Pseudocode for a slice-aware evaluation run
results = {}
for slice_name, slice_filter in slice_definitions.items():
    gt_subset = coco_gt.filter(slice_filter)
    dt_subset = coco_dt.filter(slice_filter)
    coco_eval = COCOeval(gt_subset, dt_subset, iouType="bbox")
    coco_eval.evaluate(); coco_eval.accumulate(); coco_eval.summarize()
    results[slice_name] = {
        "AP": coco_eval.stats[0],
        "AP_50": coco_eval.stats[1],
        "AP_75": coco_eval.stats[2],
        "AP_s": coco_eval.stats[3],
        "AP_m": coco_eval.stats[4],
        "AP_l": coco_eval.stats[5],
        "per_class_AP": per_class_ap_from_coco_eval(coco_eval),
        "n_images": len(gt_subset.imgs),
        "n_boxes": len(gt_subset.anns),
    }
```

The output is a table: slices on rows, metric columns, per-class columns where relevant. Attach the sample counts (`n_images`, `n_boxes`) alongside the metric — a 0.1-point mAP movement on a 10-image slice is noise; on a 10k-image slice it's a story. Chapter 04 covers the formal uncertainty treatment.

## Picking the right metric — a short decision tree

1. **Task is detection?** AP + AP_50 + AP_75 + AP_s/m/l + per-class AP + AR. LVIS-split (AP_r/c/f) if long-tailed. Operating-point metric (`precision@recall`, `recall@FPPI`, or `F1@threshold`) if the product has one. For long-tail / open-vocab, follow LVIS conventions.
2. **Task is semantic seg?** mIoU + per-class IoU + boundary IoU. Pixel accuracy only if the class distribution is uniform.
3. **Task is instance seg?** Mask AP (COCO `iouType=segm`), same decomposition as detection.
4. **Task is panoptic?** PQ / SQ / RQ, with PQ^Th / PQ^St decomposition.
5. **Task is multi-object tracking?** HOTA (DetA + AssA) as headline; MOTA / IDF1 / IDSW for continuity; per-class HOTA + track-length histogram.
6. **Task is pose?** OKS-AP + per-keypoint PCK.
7. **Task is 3D detection?** KITTI / nuScenes / Waymo per the dataset convention; see [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) + [mod-110](../mod-110-perception-for-autonomous-systems/).

Chapter 03 covers generative-image / VLM metrics (FID / CLIPScore / MMMU / POPE); chapter 04 covers the uncertainty / significance / calibration layer this chapter has been deferring.

## Anti-patterns to catch in review

- **Reporting only mAP.** Decompose: AP_50 / AP_75 / AP_s / AP_m / AP_l / AP_r.
- **Reporting pixel accuracy on a long-tailed seg task.** Report mIoU + per-class IoU.
- **Reporting MOTA without HOTA on a tracker.** HOTA is the modern choice; MOTA alone under-weights association.
- **Changing IoU thresholds between eval runs.** Pin the thresholds in the eval plan.
- **Using one evaluation library across runs without freezing the version.** `pycocotools` 2.0 vs 2.0.7 have changed; pin SHAs.
- **"Average over classes" that is a weighted average without saying so.** State the averaging explicitly.
- **No per-slice decomposition.** Aggregate numbers hide long-tail collapse — see [mod-103 chapter 08](../mod-103-detection-segmentation-tracking-production/08-evaluation-coco-ade20k-lvis-open-images-and-when-to-switch.md).
- **Comparing numbers across different library implementations.** `pycocotools` vs `torchmetrics` vs `mmdet`: numbers can differ by 0.2-0.5 on the same predictions. Pick one and stick with it.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Lin et al. — [COCO (ECCV 2014, arXiv:1405.0312)](https://arxiv.org/abs/1405.0312) | AP protocol and `pycocotools` behaviour | 60 min |
| Gupta et al. — [LVIS (CVPR 2019, arXiv:1908.03195)](https://arxiv.org/abs/1908.03195) | Rare / common / frequent decomposition | 45 min |
| Kuznetsova et al. — [Open Images (IJCV 2020, arXiv:1811.00982)](https://arxiv.org/abs/1811.00982) | Hierarchy + group-of + verified negatives | 60 min |
| Kirillov et al. — [Panoptic Segmentation (CVPR 2019, arXiv:1801.00868)](https://arxiv.org/abs/1801.00868) | PQ derivation and SQ / RQ decomposition | 45 min |
| Cheng et al. — [Boundary IoU (CVPR 2021, arXiv:2103.16562)](https://arxiv.org/abs/2103.16562) | Boundary-aware segmentation metric | 30 min |
| Luiten et al. — [HOTA (IJCV 2020, arXiv:2009.07736)](https://arxiv.org/abs/2009.07736) | DetA + AssA tracking decomposition | 60 min |
| Bernardin & Stiefelhagen — [CLEAR MOT metrics (EURASIP 2008)](https://link.springer.com/article/10.1155/2008/246309) | MOTA / MOTP origin | 30 min |
| Ristani et al. — [IDF1 (ECCV 2016 Workshops, arXiv:1609.01775)](https://arxiv.org/abs/1609.01775) | Identity-mapped F1 | 30 min |
| [`TrackEval` (JonathonLuiten)](https://github.com/JonathonLuiten/TrackEval) | Reference MOT evaluator | 60 min hands-on |
| [`pycocotools`](https://github.com/cocodataset/cocoapi) | Reference detection / seg evaluator | 60 min hands-on |
| [`panopticapi`](https://github.com/cocodataset/panopticapi) | Reference panoptic evaluator | 30 min hands-on |

## Summary

- Detection: AP (COCO 12-row), with AP_50 / AP_75 / AP_s/m/l / per-class / LVIS AP_r/c/f when long-tailed. Add an operating-point metric (`precision@recall`, `recall@FPPI`, `F1@threshold`) pinned in the eval plan.
- Semantic / instance / panoptic segmentation: mIoU + boundary IoU + per-class IoU for semantic; mask AP for instance; PQ / SQ / RQ (thing + stuff split) for panoptic.
- Tracking: HOTA (DetA + AssA) as headline; MOTA / IDF1 / IDSW for continuity; per-class HOTA + track-length histogram on top.
- Pose: OKS-AP + per-keypoint PCK.
- 3D / autonomous-systems detection: KITTI / nuScenes / Waymo per the dataset convention; deferred to [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) + [mod-110](../mod-110-perception-for-autonomous-systems/).
- Reference implementations: `pycocotools`, `panopticapi`, `TrackEval`, `lvis-api`, `torchmetrics.detection` / `torchmetrics.segmentation`, `mmdet` / `mmsegmentation` evaluators. Pin SHAs.
- The reporting cube is slice × class × IoU — single numbers are never shippable.
- Next chapter: generative and vision-language metrics (FID / KID / CLIPScore / HPSv2 / VBench + MMMU / MMBench / POPE).
