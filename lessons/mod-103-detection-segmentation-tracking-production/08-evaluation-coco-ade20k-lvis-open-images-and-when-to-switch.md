# Evaluation — COCO, ADE20K, LVIS, Open Images, and When the Public Benchmark Stops Being Load-Bearing

## Why this matters

Every detector and segmenter in chapters 01-06 reports numbers on a public benchmark. The benchmark is a proxy. A staff-altitude CV engineer knows **when the proxy is load-bearing** (useful for picking a baseline, useful for catching regressions) **and when it is actively misleading** (your deployment surface differs enough that the benchmark correlation breaks down).

This chapter names the five public benchmarks the detection / segmentation / tracking world runs on, what each is good for, and the three signals that tell you the public benchmark has stopped being a proxy for your product. Mod-108 owns the formal robustness-evaluation framework; chapter 08 is the detection-/-segmentation-/-tracking-specific preview.

## The five benchmarks you need to know cold

### COCO (Lin et al., ECCV 2014, [arXiv:1405.0312](https://arxiv.org/abs/1405.0312))

[COCO](https://cocodataset.org/) — Common Objects in Context. The dominant detection + instance-segmentation benchmark for a decade.

- ~118k train images, 5k val, 20k test-dev (held out, leaderboard-only).
- 80 object categories (`things`); 91 stuff categories for panoptic.
- Metric: AP averaged over IoU thresholds `[0.5, 0.55, ..., 0.95]`, per class and averaged. Also `AP_s / AP_m / AP_l` for small / medium / large objects.
- Evaluation: [`pycocotools`](https://github.com/cocodataset/cocoapi), the reference implementation.

What COCO is good for:

- Cross-architecture comparison on urban / street-level / household / animal RGB imagery.
- Catching regression after a backbone or framework change.
- Benchmarking export paths — "did int8 drop AP by more than 1 point?" is a COCO question.

What COCO is **not** good for:

- Long-tail class distributions (use LVIS).
- Dense, small-object scenes at high resolution (use DOTA, SODA-D).
- Panoptic across stuff + thing with high-quality stuff (use COCO-Panoptic alongside, or Cityscapes for driving).
- Any domain that is not street / indoor / household RGB (aerial, medical, microscopy, infrared, synthetic).

### LVIS (Gupta et al., CVPR 2019, [arXiv:1908.03195](https://arxiv.org/abs/1908.03195))

[LVIS](https://www.lvisdataset.org/) — Large Vocabulary Instance Segmentation. The long-tail benchmark.

- 100k train images, 20k val (same imagery as COCO, re-annotated).
- 1203 categories spanning a long tail — some have thousands of instances, some have fewer than 10.
- Metric: COCO-style AP, with `AP_r / AP_c / AP_f` splits (rare / common / frequent) — the decomposition that matters.

What LVIS is good for:

- Testing whether a detector generalises to rare categories, or whether it just chases head-class AP.
- Benchmarking open-vocabulary detectors (chapter 06) — LVIS-rare is the standard split.
- Deciding whether to use class-balanced sampling or repeat factors in training.

What LVIS is **not** good for:

- Any task that is not instance segmentation or detection on COCO-style imagery.
- As a fine-tune target for products with a non-LVIS class list — the imagery is still urban / household.

### Open Images V7 (Kuznetsova et al., IJCV 2020, [arXiv:1811.00982](https://arxiv.org/abs/1811.00982))

[Open Images V7](https://storage.googleapis.com/openimages/web/index.html) — the largest publicly labelled detection + segmentation + relationship + classification dataset.

- 9M images, 1.9M with 16M bounding boxes across 600 categories, plus 2.7M instance segmentations and 3M+ visual relationship annotations, point-level annotations in V7, and image-level labels on the full 9M.
- Hierarchy of classes — "apple" is a child of "fruit" is a child of "food" — a structure COCO lacks.
- Metric: a modified AP with specific rules for group-of boxes and for the class hierarchy.

What Open Images is good for:

- Pretraining a detector on a huge open-licence dataset before fine-tuning to a domain.
- Evaluating hierarchical class behaviour — does the model confuse "apple" with "fruit" at the right granularity?
- Visual relationship / point-level evaluations added in V7.

What Open Images is **not** good for:

- Direct COCO-style AP comparison — the group-of and hierarchical rules change the numerator.
- Instance segmentation across all 600 classes — segmentation annotations cover only a subset.

### ADE20K (Zhou et al., CVPR 2017, [arXiv:1608.05442](https://arxiv.org/abs/1608.05442))

[ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/) — the primary semantic-segmentation benchmark.

- 20k train images, 2k val, 3k test. 150 classes for the common `150` benchmark; the full set covers 3000+ categories.
- Scene parsing — mostly indoor and urban scenes.
- Metric: mIoU over 150 classes.

What ADE20K is good for:

- Comparing semantic-segmentation architectures head-to-head.
- Testing transfer behaviour of pretrained backbones to dense prediction.
- Benchmarking against the SegFormer / UperNet / Mask2Former leaderboard numbers.

What ADE20K is **not** good for:

- Panoptic (use COCO-Panoptic or Cityscapes).
- Any domain outside common indoor / urban scenes.
- Fine-grained class evaluation where the 150-class mIoU hides per-class behaviour.

### Cityscapes (Cordts et al., CVPR 2016, [arXiv:1604.01685](https://arxiv.org/abs/1604.01685))

[Cityscapes](https://www.cityscapes-dataset.com/) — semantic + instance + panoptic segmentation of urban street scenes.

- 2975 train, 500 val, 1525 test (fine annotations); 20k coarse.
- 19 evaluation classes.
- The de-facto urban-driving perception benchmark. Also used widely in autonomous-driving research — mod-110 revisits.

### Tracking benchmarks

- [**MOT17 / MOT20**](https://motchallenge.net/) — the primary pedestrian MOT benchmarks. Metrics: MOTA, IDF1, HOTA. MOT20 is high-density pedestrian; MOT17 is mixed.
- [**DanceTrack** ([arXiv:2111.14690](https://arxiv.org/abs/2111.14690))](https://arxiv.org/abs/2111.14690) — the non-linear-motion MOT stress test. The benchmark where end-to-end trackers beat SORT-family.
- [**BDD100K** ([arXiv:1805.04687](https://arxiv.org/abs/1805.04687))](https://arxiv.org/abs/1805.04687) — 100k driving videos with detection + tracking + segmentation annotations.
- [**SportsMOT** ([arXiv:2304.05170](https://arxiv.org/abs/2304.05170))](https://arxiv.org/abs/2304.05170) — sports-specific MOT, benchmark for motion-complex tracking.
- [**TAO** ([arXiv:2005.10356](https://arxiv.org/abs/2005.10356))](https://arxiv.org/abs/2005.10356) — Tracking Any Object; long-tail MOT (833 classes).

For video object segmentation: [**DAVIS**](https://davischallenge.org/), [**YouTube-VOS**](https://youtube-vos.org/).

## The three signals that the public benchmark has stopped being load-bearing

A benchmark is load-bearing when **improvements on it track improvements in your product**. The correlation breaks when any of three things is true.

### Signal 1 — your input distribution differs enough

If any of these is true, assume COCO AP is a weak proxy for your deployment:

- **Sensor geometry mismatch.** Satellite / aerial / fisheye / depth / infrared / microscopy — COCO's optics and perspective are street-level RGB.
- **Lighting distribution.** Night / low-light / HDR scenes where COCO's daylight distribution does not reach.
- **Class geometry mismatch.** Your classes are visually different from COCO's — a surgical tool is not a knife, a battery defect is not an object.
- **Object scale distribution.** Your objects are predominantly `AP_s` (satellite imagery of cars) or predominantly huge (medical organ segmentation).
- **Object density mismatch.** Retail shelves with 200 items per frame; crowded surveillance; cell microscopy.

### Signal 2 — your operating point is not AP

COCO AP integrates over a precision-recall curve across IoU thresholds. Many products do not care about the integral; they care about a specific operating point:

- **Precision at fixed recall** — "what fraction of my reported detections are correct when I require 95% recall?" This is the most common product-facing metric and is not COCO AP.
- **F1 at a chosen threshold** — balanced precision / recall at a specific confidence.
- **Recall at fixed false-positives-per-image** — surveillance / safety-critical.
- **mAP at IoU=0.5 only** (Pascal-VOC style) — many products do not need pixel-tight boxes.
- **Latency-weighted AP** — accuracy per inference millisecond, for edge deployments.

If your product's operating point is not "average AP across IoU=0.5-0.95," COCO AP will mis-rank model candidates.

### Signal 3 — the benchmark has saturated or has been overfit

Public benchmarks, once saturated, correlate less with real-world generalisation because the research community has co-selected for them. Signs the benchmark is saturated for your purposes:

- SOTA deltas between top-5 models are under one point.
- The leaderboard is dominated by one lab's follow-up papers.
- The gap between val and test AP is widening (hallmark of leaderboard overfitting).

At this point, the right action is to spin a domain-specific eval, not chase the next 0.3 AP.

## Shipping-time evaluation checklist

For every detector / segmenter / tracker you ship, publish:

1. **Public-benchmark number** (COCO AP, LVIS AP, ADE20K mIoU, MOT17 HOTA, as applicable) — for cross-architecture comparison.
2. **Domain-specific eval** — a held-out slice drawn from your product's deployment distribution, with the metric that matches your operating point. Mod-108 pins the methodology; this chapter asserts that it is required.
3. **Per-slice breakdown** — not just an aggregate number. Per-class, per-scene-type, per-sensor, per-time-of-day, per-geography — whichever slices the product cares about. Aggregate numbers hide long-tail collapse.
4. **Latency on the target surface** — ms per image at batch 1 and the batch size the serving stack actually uses, in the target precision (FP16 / int8). Published alongside the accuracy number, not separately.
5. **A regression test** — a small, hand-curated, deliberately-hard "golden set" of ~100-500 examples that reviewers can look at. When the aggregate number improves and the golden set degrades, the model is memorising the train set, not generalising.
6. **Failure gallery** — the top 20 failures by score × IoU miss. The engineer who shipped the model should recognise every failure type.

The six-item checklist is non-negotiable for any shipped model. If a review does not include all six, send it back.

## Evaluation anti-patterns to name in reviews

- **Reporting only mAP.** Decompose: `AP_50 / AP_75 / AP_s / AP_m / AP_l / AP_r (LVIS)`.
- **Val = test.** A separate test split, drawn from a different distribution than val (different day, different camera, different site), is required.
- **Average over a biased sample.** If one class has 90% of instances, the per-class-averaged AP is dominated by one class. Report per-class and the aggregate.
- **No confidence intervals.** For small test sets (under ~5k images), publish a bootstrap CI alongside the mean.
- **Using training-time augmentations at test time.** TTA inflates eval numbers; ship the model you train, measure the model you ship.
- **Measuring on cleaned data.** Deployment sees uncleaned data. If your eval set is cleaned (deduped, re-labelled, re-annotated), you are measuring a best case.
- **Ignoring the tracker in a detection + tracking product.** A detector with +2 AP that produces +15 ID switches is a net product loss. The eval should score the full pipeline, not the detector in isolation.

## Boundaries

- **The formal robustness + eval methodology** → [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety). Distribution-shift evaluation, counterfactual testing, adversarial robustness, safety audit — mod-108 owns it.
- **Domain-specific eval authoring** → part of the handoff from this module to mod-108.
- **Evaluation-under-compression** → [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment). The int8 / pruning / distillation eval rules live there.

## Recommended reading at engineer depth

| Paper / spec | Read for | Time |
|---|---|---|
| [Lin et al. — COCO (ECCV 2014)](https://arxiv.org/abs/1405.0312) | The evaluation protocol; how `pycocotools` computes AP | 45-60 min |
| [Gupta et al. — LVIS (CVPR 2019)](https://arxiv.org/abs/1908.03195) | Long-tail + rare/common/frequent decomposition | 45 min |
| [Kirillov et al. — Panoptic Segmentation (CVPR 2019)](https://arxiv.org/abs/1801.00868) | PQ metric derivation | 30-45 min |
| [Luiten et al. — HOTA ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736))](https://arxiv.org/abs/2009.07736) | Modern MOT metric — DetA + AssA decomposition | 45 min |
| [Hendrycks & Dietterich — ImageNet-C ([arXiv:1903.12261](https://arxiv.org/abs/1903.12261))](https://arxiv.org/abs/1903.12261) | The canonical distribution-shift stress test (mod-108 handoff reference) | 30 min |
| [MLCommons Dataset Cards](https://github.com/mlcommons/datacards) | Required-for-release dataset documentation; publish one per dataset you ship against | 20 min |

## Summary

- COCO / LVIS / Open Images V7 for detection + instance seg; ADE20K / Cityscapes for segmentation; MOT17/MOT20/DanceTrack/BDD100K/TAO for MOT.
- Public benchmarks are proxies; they stop being load-bearing when (1) your input distribution diverges, (2) your operating point is not AP, or (3) the benchmark is saturated.
- Every shipped model gets six evaluation artefacts: public-benchmark number, domain-specific eval, per-slice breakdown, target-surface latency, regression / golden set, failure gallery.
- Avoid the reporting anti-patterns: mAP-only, val=test, biased averaging, no CIs, TTA at test time, cleaned-data eval, ignoring the tracker in a detection pipeline.
- Mod-108 owns the formal robustness framework; this chapter hands off into it.
