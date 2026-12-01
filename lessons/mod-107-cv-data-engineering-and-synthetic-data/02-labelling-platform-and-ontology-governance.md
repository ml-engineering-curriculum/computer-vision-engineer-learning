# The Labelling Programme — Platform Choice, Ontology Governance, Inter-Rater Agreement, Adjudication

## Why this matters

Labelling is the single largest discretionary budget line in most CV programmes. For a detection model with 40 classes and a 200k-image production dataset, labelling spend at even conservative per-box rates easily measures in six figures per annual refresh. The quality of those labels sets the ceiling on model performance — [Northcutt, Athalye, Mueller, "Pervasive Label Errors in Test Sets Destabilize Machine Learning Benchmarks" (NeurIPS 2021, arXiv:2103.14749)](https://arxiv.org/abs/2103.14749) identified average label-error rates of ~3.3% across ten common benchmark datasets (ImageNet, COCO, CIFAR, Amazon Reviews, and others), with ImageNet validation at ~5.8% and QuickDraw at ~10%.

A labelling programme that is not measured is a labelling programme that is broken. This chapter builds the shipping surface: platform choice, ontology governance, inter-rater agreement (IAA) measurement, and the review / adjudication loop that keeps the ontology alive.

## Picking the platform — Label Studio vs. CVAT vs. Scale Nucleus vs. Roboflow

Four real options in the 2025 ecosystem, each with a real product-fit zone.

### Label Studio — the open-source generalist

[Label Studio](https://labelstud.io/) (originally Heartex, now [HumanSignal](https://humansignal.com/)) is the dominant open-source labelling platform. Covers image classification, bounding boxes, polygons, keypoints, segmentation masks, video, audio, text — a single config file describes the task. [GitHub repo](https://github.com/HumanSignal/label-studio). Deployable via Docker / Helm; enterprise edition adds SSO, workflows, assignments.

Pick Label Studio when:

- You need a fully self-hosted labelling stack (regulated data, on-prem air-gap, custom cloud).
- You label across modalities (image + text + audio) and want one platform.
- You need to ship a custom labelling UI (Label Studio's template config is actual XML, and you can register your own React widgets).
- The scale is ≤ 1M items per project; the UI is decent but not world-class at very high scales.

Skip Label Studio when:

- You need enterprise-grade quality-management workflows (gold-set injection, consensus logic, cascading escalation) out of the box — Scale Nucleus / Encord / V7 are stronger here.
- You need deep video / lidar / sensor-fusion support — CVAT and the autonomous-stack vendors are stronger here.

### CVAT — the autonomous-systems default

[Computer Vision Annotation Tool (CVAT)](https://www.cvat.ai/) is the Intel-originated, now open-source-plus-managed-cloud labelling platform best known for strong video, 3D-point-cloud, and interpolation support. [GitHub repo](https://github.com/cvat-ai/cvat). The managed service [app.cvat.ai](https://app.cvat.ai/) is Jetson-and-autonomous-friendly out of the box.

Pick CVAT when:

- You label **video** and need frame-interpolation / tracklet editing (CVAT's interpolation + propagation is the best in the open-source world).
- You label **point clouds / lidar** (CVAT supports 3D cuboids and projected 2D-from-3D).
- You need semi-automatic annotation with model-in-the-loop (CVAT has first-class integration for Segment-Anything, YOLO, and custom-serving backends).
- The team is small-to-medium; CVAT scales but the admin / assignment story is less mature than paid enterprise platforms.

### Scale Nucleus (and Scale AI's labelling service) — the "managed service + dataset-management plane"

[Scale AI](https://scale.com/) is the largest managed-labelling-service vendor; [Scale Nucleus](https://scale.com/nucleus) is their dataset-management and model-prediction-analysis plane on top of the labelling service. The distinction matters: the labelling comes from Scale's internal workforce; Nucleus is where you slice, review, and compare models.

Pick Scale (+ Nucleus) when:

- You need **managed-workforce labelling at serious scale** (10M+ items per year across multiple projects) with a vendor contract and QA guarantees.
- You need deep automotive / AV expertise — Scale has domain-specific workforces for AV, geospatial, and medical.
- You want **dataset-management features bundled** — slice-based review, confusion-matrix exploration against an uploaded model.

Skip Scale when:

- You cannot send data off-premise (regulated data, customer PII, on-device-only datasets).
- Your budget is sub-$100k / year on labelling — the enterprise pricing assumes a floor.

### Roboflow — the "fast-iteration small-to-medium team" default

[Roboflow](https://roboflow.com/) is the fastest-to-production platform for small-to-medium CV teams. Strong on dataset management, annotation, augmentation, train / deploy flywheel; an in-browser UI for labelling, an API + hosted model training, an inference server. [Roboflow docs](https://docs.roboflow.com/). Pricing is per-seat / credits; free tier for public datasets.

Pick Roboflow when:

- The team is 1-5 people, product-focused, and needs to ship a detector-grade CV model in weeks not months.
- You want the dataset / augmentation / training / inference flywheel as one managed experience.
- You are okay with public dataset visibility on the free tier (private tier is paid).

Skip Roboflow when:

- You need deep workflow / QA / enterprise RBAC — Scale / Encord / V7 are stronger.
- You want full source-code control over your labelling stack — Label Studio / CVAT are open source, Roboflow is a hosted product.

### Decision rubric

```
Start here:
  -> Data cannot leave your network / regulated data?           YES -> Label Studio self-hosted
                                                                 NO  -> continue
  -> Primary modality is video or 3D point cloud?               YES -> CVAT (self-hosted or managed)
                                                                 NO  -> continue
  -> Volume > ~1M items / year AND you want managed workforce?  YES -> Scale AI + Nucleus
                                                                 NO  -> continue
  -> Small team (1-5), need a train/deploy flywheel this month? YES -> Roboflow
                                                                 NO  -> Label Studio self-hosted (default)
```

Reality check: large organisations usually run a **mix**. Label Studio for internal iteration + custom UIs, CVAT for video / lidar, Scale for managed-workforce bulk labelling of calibrated tasks. The CV engineer owns the ontology and QA process; the platform is an implementation detail per project.

Other vendors worth naming (not covered in depth; evaluate on their current website): [V7 Labs](https://www.v7labs.com/), [Encord](https://encord.com/), [SuperAnnotate](https://www.superannotate.com/), [Supervise.ly](https://supervisely.com/), [Hasty.ai (now CloudFactory)](https://hasty.ai/), [Playment (now Telus)](https://www.telusinternational.com/), [LabelBox](https://labelbox.com/). The field moves; the rubric survives.

## Ontology governance — the document the labelling programme runs on

Platform choice is secondary. The **ontology document** is what the labelling programme actually runs on. It is the ground truth for what each label means. A well-written ontology document has:

1. **A hierarchical class list** with unambiguous names. `vehicle.four_wheel.car.sedan` is better than `sedan` because it makes the parent classes explicit.
2. **A definition per class**. Two or three sentences max. "A four-wheeled passenger vehicle with a sedan-style body, defined as having a clearly-separated trunk compartment visible from the exterior. SUVs, hatchbacks, and wagons are NOT sedans."
3. **At least three positive examples and three negative examples per class**, as images. Edge cases get their own gallery.
4. **Attribute definitions** for each annotation type. For a bounding box: should the box be tight (hair-pixel) or loose (include shadows)? Should occluded portions be included? What about partially visible edges?
5. **A truncation / occlusion / visibility schema**. KITTI's `truncated ∈ [0, 1]`, `occluded ∈ {0, 1, 2, 3}` ([KITTI object-detection benchmark](https://www.cvlibs.net/datasets/kitti/eval_object.php)) is the canonical reference; nuScenes uses a similar schema ([nuScenes dev-kit](https://github.com/nutonomy/nuscenes-devkit)).
6. **A "do-not-label" rule set**. What should be skipped? Reflections in mirrors? Things in paintings on the wall? Image artefacts? If you do not write these down, each rater will invent their own policy.
7. **A versioning header**. `ontology_version: 1.3.0; effective_from: 2025-11-01; prior: 1.2.4; breaking: yes/no`. The ontology changes; the dataset version must pin which ontology version it was labelled against.

Treat the ontology as code. Store it in git, review PRs against it, run a CI check that validates every production dataset carries an `ontology_version` field. [Label Studio's "Labelling Interface" XML](https://labelstud.io/tags/) is the canonical way to express a labelling config as a reviewable artefact; CVAT has a similar label-schema export; Scale projects have an uploadable taxonomy JSON.

### Taxonomy warnings from the research

Two papers to read before you draft:

- [Yang, Qinami, Fei-Fei, Deng, Russakovsky, "Towards Fairer Datasets: Filtering and Balancing the Distribution of the People Subtree in the ImageNet Hierarchy" (FAccT 2020, arXiv:1912.07726)](https://arxiv.org/abs/1912.07726). The original ImageNet "Person" subtree had unsafe, demeaning categories inherited from WordNet. Your ontology inherits whatever structure you borrow from; check it.
- [Prabhu, Birhane, "Large image datasets: A pyrrhic win for computer vision?" (WACV 2021, arXiv:2006.16923)](https://arxiv.org/abs/2006.16923). Audits of ImageNet / 80M Tiny Images / Open Images with failure-mode lessons applicable to any ontology design.

### Hierarchical vs. flat ontologies

Hierarchical ontologies make slice-definition easy (`vehicle.*` rolls up cleanly) and let you train hierarchical softmax / HXE losses ([Bertinetto et al., "Making Better Mistakes", CVPR 2020, arXiv:1912.09393](https://arxiv.org/abs/1912.09393)). The cost: every annotator needs to understand the hierarchy. For taxonomies > ~50 classes, pick hierarchical. For taxonomies ≤ 20 classes with clear boundaries, flat is simpler and labels faster.

## Inter-rater agreement — the single most important labelling metric

**You do not have a labelling programme until you measure inter-rater agreement.** IAA quantifies whether the ontology is understood consistently across raters. Low IAA ≠ "annotators are lazy"; low IAA = "the ontology does not give raters enough information to agree."

### The three metrics you need to know

**Cohen's κ (Cohen, 1960)** — agreement between **two raters** on categorical labels, correcting for chance agreement. Formula:

```
κ = (p_observed − p_chance) / (1 − p_chance)
```

Where `p_observed` is the raw agreement rate and `p_chance` is the agreement you'd expect from each rater drawing from the empirical class marginals. `κ = 0` is chance-level; `κ = 1` is perfect agreement. Landis & Koch (1977) rules of thumb: `< 0.21` poor; `0.21–0.40` fair; `0.41–0.60` moderate; `0.61–0.80` substantial; `> 0.81` almost perfect. Scikit-learn: [`sklearn.metrics.cohen_kappa_score`](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.cohen_kappa_score.html).

**Krippendorff's α (Krippendorff, 2004)** — the **multi-rater** generalisation. Handles missing annotations, nominal / ordinal / interval / ratio data types, and >2 raters. The production default when raters form a rotating pool. Reference: [Krippendorff, "Content Analysis: An Introduction to its Methodology"](https://us.sagepub.com/en-us/nam/content-analysis/book258450). Python implementation: [`krippendorff`](https://github.com/pln-fing-udelar/fast-krippendorff).

**Fleiss' κ** — the older multi-rater generalisation. Krippendorff's α is strictly more general; prefer α unless integrating with an existing Fleiss-based pipeline. Scikit doesn't ship it; [`statsmodels.stats.inter_rater.fleiss_kappa`](https://www.statsmodels.org/stable/generated/statsmodels.stats.inter_rater.fleiss_kappa.html) does.

### IAA for bounding boxes and segmentation masks

Classification labels are easy — the above metrics work on class IDs. For localisation tasks the agreement signal is geometric:

- **Bounding-box IAA.** Treat as a matching problem: match each rater's boxes to the other rater's boxes greedily by IoU; report mean IoU of matched pairs plus the unmatched-rate. A common threshold: boxes with IoU ≥ 0.5 count as agreeing on **existence**; mean IoU of matched boxes measures agreement on **localisation**. Report both numbers.
- **Segmentation-mask IAA.** Mean IoU per class between pairs of raters; the [COCO Panoptic-Quality (PQ)](https://cocodataset.org/#panoptic-eval) definition ([Kirillov et al., "Panoptic Segmentation", CVPR 2019, arXiv:1801.00868](https://arxiv.org/abs/1801.00868)) is a reasonable agreement proxy when you have both instance IDs and class labels.
- **Keypoint IAA.** The [COCO Object Keypoint Similarity (OKS)](https://cocodataset.org/#keypoints-eval) metric was designed for this.

Rule of thumb for staff-level CV programmes:

- **IAA κ ≥ 0.7 or mean matched-box IoU ≥ 0.75** before scaling labelling spend. Below that, fix the ontology.
- **Monthly IAA tracking** on a rotating 100-image double-labelled hold-out. Trends matter as much as the number.
- **Per-class IAA**, not just overall. One ambiguous class can tank overall κ and no one knows which class is the problem.

### The IAA → ontology-fix loop

When IAA is low for a class, three diagnostic questions:

1. **Is the class definition itself ambiguous?** Fix the ontology, add examples, re-brief raters, re-measure.
2. **Is one rater consistently out of line?** Pairwise κ matrix reveals the outlier. Re-calibrate or reassign.
3. **Is the class fundamentally ambiguous from the available signal?** E.g., "pedestrian intent to cross the street" from a single image. Either add more signal (temporal context, additional modality) or drop the class.

This loop — measure → diagnose → fix → re-measure — is the labelling programme. Without it, you have a labelling vendor relationship, not a labelling programme.

## The review and adjudication loop

The standard three-tier workflow for a labelled dataset at scale:

```
Tier 1 — Labeller:          First-pass annotation by trained annotator.
Tier 2 — Reviewer:          QC sample (typically 10-30%) + all low-confidence items.
Tier 3 — Senior adjudicator: Disputes from Tier 2, plus a monthly audit sample.
```

The specific percentages vary by vendor and task. [Scale AI's QA documentation](https://scale.com/blog/quality-management) and [Label Studio's QA workflow docs](https://labelstud.io/guide/quality) describe their built-in flows. The important engineering decisions:

1. **Double-blind labelling sample.** A fixed hold-out (100-500 images) labelled independently by every rater. The source of ongoing IAA metrics. Never show raters each other's answers.
2. **Gold-set injection.** 1-5% of every labeller's queue is a gold-standard task with known-correct answers. If a labeller's accuracy on gold drops below threshold (e.g., 95%), auto-pause and re-calibrate. Scale / Encord / V7 all support this as a first-class feature; Label Studio supports it via project templates.
3. **Disagreement routing.** When Tier 2 disagrees with Tier 1 by more than a threshold (e.g., class-change or IoU < 0.5), route to Tier 3 for adjudication. Track per-reviewer disagreement rates — they're a quality signal both directions.
4. **Adjudication feedback loop.** Every adjudicated item generates a decision that feeds back to the ontology document as a new example. The ontology grows with its edge cases.
5. **Weekly cadence.** The review + adjudication loop runs on a weekly cycle in a healthy programme. Monthly is too slow; daily overloads the senior adjudicator.

## Labelling ergonomics — the quiet wins

Label quality is partially a function of rater ergonomics. Real moves:

- **Pre-label with a model-in-the-loop.** Even a mediocre model correction task is 3-5× faster than from-scratch annotation. All four platforms support model-in-the-loop uploads (Label Studio has the [ML backend API](https://labelstud.io/guide/ml.html); CVAT has [automatic annotation integrations](https://docs.cvat.ai/docs/manual/advanced/ai-tools/); Scale has model-assisted labelling; Roboflow has [Autodistill](https://autodistill.github.io/autodistill/) and [SAM](https://github.com/facebookresearch/segment-anything) integrations).
- **Segment-Anything (SAM) as a universal pre-label.** [Kirillov et al., "Segment Anything", ICCV 2023](https://arxiv.org/abs/2304.02643). For segmentation tasks, SAM-prelabel-and-correct is now standard. [SAM 2](https://arxiv.org/abs/2408.00714) extends this to video. Both CVAT and Label Studio ship SAM integrations.
- **Short, focused shifts.** Labeller accuracy declines sharply after 2-3 hours of continuous work. Build the queue to encourage short bursts.
- **A "flag for review" button** that costs the labeller nothing. Raters are the best detector of bad data; let them raise flags cheaply.

## The handoff with the vendor

If you use a managed-workforce vendor (Scale AI, iMerit, Appen, TaskUs, Playment / Telus), the engineering contract has three required sections:

1. **The ontology + calibration pack.** You supply; they are trained on it.
2. **The per-item spec sheet.** Rows per annotation type, per-attribute instructions, acceptance criteria, example gallery.
3. **The QA metrics and bars.** Required IAA threshold; expected per-class accuracy; adjudication SLA; re-work policy.

Treat this as a service-level contract. If the vendor misses a QA bar, it should trigger a re-label at the vendor's cost, not yours. This is standard in enterprise contracts; smaller teams should still capture the expectation in writing.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) | The dataset-governance frame | 60 min |
| Northcutt, Athalye, Mueller — [Pervasive Label Errors in Test Sets (NeurIPS 2021, arXiv:2103.14749)](https://arxiv.org/abs/2103.14749) | The current rate of label errors on benchmarks | 30 min |
| Yang et al. — [Towards Fairer Datasets (FAccT 2020, arXiv:1912.07726)](https://arxiv.org/abs/1912.07726) | Ontology-level fairness failures | 45 min |
| Krippendorff — ["Computing Krippendorff's Alpha-Reliability" (tech report)](https://repository.upenn.edu/asc_papers/43/) | The IAA metric you will actually use | 45 min |
| Bertinetto et al. — [Making Better Mistakes (CVPR 2020, arXiv:1912.09393)](https://arxiv.org/abs/1912.09393) | Hierarchical ontology as a model-training signal | 45 min |
| [Scale AI engineering blog](https://scale.com/blog) | Current managed-labelling practice | 60 min browsing |
| [Label Studio docs — Labelling interface + QA](https://labelstud.io/guide/) | The platform you will most likely ship on | 90 min hands-on |

## Summary

- **Platform choice** follows the data residency, modality, volume, and team-size axes. Label Studio default; CVAT for video / lidar; Scale + Nucleus for managed-workforce scale; Roboflow for small fast-iteration teams.
- **Ontology governance** is the labelling programme's primary artefact: hierarchical class list, per-class definitions and examples, attribute schema, do-not-label rules, versioning header, code-reviewed in git.
- **Inter-rater agreement** is non-optional. Cohen's κ for two raters; Krippendorff's α for the multi-rater case; matched-box IoU for detection; mean-IoU / PQ for segmentation. Monthly tracking on a double-blind hold-out, per-class not just overall. Threshold κ ≥ 0.7 before scaling spend.
- **The review-and-adjudication loop** has three tiers, with gold-set injection, disagreement routing, and a feedback loop that evolves the ontology weekly.
- **Model-in-the-loop pre-labelling (SAM / detector)** is a 3-5× productivity move that is now standard.
- **The vendor contract** names ontology, per-item spec, and QA metrics. QA misses trigger vendor-side re-work.
- Next chapter: active learning — the acquisition function that decides which items flow into this labelling pipeline.
