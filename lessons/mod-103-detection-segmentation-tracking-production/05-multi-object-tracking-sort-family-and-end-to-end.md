# Multi-Object Tracking — the SORT Family and the End-to-End Trackers

## Why this matters

Tracking is where detection becomes behaviour. A detector gives you boxes per frame; a tracker gives you *the same box across frames* — an ID that persists. Every product that counts objects, measures dwell time, re-identifies people across cameras, or feeds a behaviour-prediction model needs tracking.

Trackers are deceptively easy to prototype and painful to productionise. The SORT family (SORT, DeepSORT, ByteTrack, OC-SORT) is the production default because it is **decoupled from the detector** — you swap detectors without rewriting the tracker. The end-to-end family (MOTR, MOTRv2, MeMOTR, TrackFormer) is a growing alternative but has not displaced SORT-family trackers in production.

This chapter names the two families, what each assumes about the detector, and when to ship each.

## The tracking-by-detection paradigm

Every SORT-family tracker is **tracking-by-detection**: a detector produces `(class, box, score)` per frame; the tracker associates boxes across frames into tracks, each with a stable ID.

The association step has three ingredients:

1. **Motion model.** How does the tracker predict where a track will be in the next frame? SORT and family use a constant-velocity Kalman filter.
2. **Appearance model.** Does the tracker use what the object *looks like* to disambiguate? SORT: no. DeepSORT / StrongSORT / BoT-SORT: yes (a Re-ID embedding). ByteTrack / OC-SORT: no.
3. **Association rule.** Given predicted positions and detections, how are they matched? Usually the Hungarian algorithm over a cost matrix combining IoU, appearance distance, and gating.

All four decisions are per-dataset tunable; the tracker's shipping default is the *mix* of these choices, not any single breakthrough.

## The SORT family in detail

### SORT (Bewley et al., ICIP 2016)

[**SORT** ([arXiv:1602.00763](https://arxiv.org/abs/1602.00763))](https://arxiv.org/abs/1602.00763) — Simple Online and Realtime Tracking. 100 lines of Python. A Kalman filter per track + Hungarian matching by IoU. No appearance model. It is the baseline every successor compares against.

Where SORT still earns its slot: when the detector is strong, the scene is simple (few occlusions), and you need to ship a tracker in a day. [`abewley/sort`](https://github.com/abewley/sort) is the canonical reference.

### DeepSORT (Wojke et al., ICIP 2017)

[**DeepSORT** ([arXiv:1703.07402](https://arxiv.org/abs/1703.07402))](https://arxiv.org/abs/1703.07402) — SORT + an appearance embedding from a small Re-ID network (originally a person-Re-ID CNN). The embedding is used as an additional term in the matching cost, helping maintain IDs across short occlusions.

DeepSORT was the production default for ~5 years and is still shipped widely because the embedding model is small and swappable. Modern replacements (StrongSORT, BoT-SORT) are DeepSORT with better embeddings and small refinements.

### ByteTrack (Zhang et al., ECCV 2022)

[**ByteTrack** ([arXiv:2110.06864](https://arxiv.org/abs/2110.06864))](https://arxiv.org/abs/2110.06864) made one observation that matters: **do not throw away low-confidence detections**. Traditional trackers discard detections below a threshold (e.g., 0.5). ByteTrack keeps them and runs a **second matching step** against unmatched tracks, recovering objects during partial occlusions that produce low-confidence detections.

The result: ByteTrack holds the MOT17 / MOT20 leaderboards at the time of release with **no appearance model** — just the two-stage cascade on IoU-gated matching. This is the current default production tracker when the detector is a modern one-stage (YOLOv8, YOLOv11) or two-stage detector.

Reference code: [`ifzhang/ByteTrack`](https://github.com/ifzhang/ByteTrack). Ultralytics ships ByteTrack as a built-in in the Ultralytics CLI, invoked by `model.track(..., tracker="bytetrack.yaml")`.

### OC-SORT (Cao et al., CVPR 2023)

[**OC-SORT** ([arXiv:2203.14360](https://arxiv.org/abs/2203.14360))](https://arxiv.org/abs/2203.14360) — Observation-Centric SORT. Addresses Kalman-filter failure modes on non-linear motion by introducing:

- **Observation-centric re-update (ORU)** — re-evaluate past Kalman states when a track returns after occlusion.
- **Observation-centric momentum (OCM)** — add a direction-consistency term to the matching cost.
- **Observation-centric recovery (OCR)** — recover tracks on short-term misses.

OC-SORT is the default when motion is non-linear or the scene contains frequent short occlusions (sports, crowded surveillance, drone footage with camera motion). Reference code: [`noahcao/OC_SORT`](https://github.com/noahcao/OC_SORT). MMTracking ships OC-SORT configs.

### StrongSORT and BoT-SORT

- [**StrongSORT** (Du et al., [arXiv:2202.13514](https://arxiv.org/abs/2202.13514))](https://arxiv.org/abs/2202.13514) — DeepSORT with modernised components (stronger embedding, NSA Kalman, ECC camera-motion compensation).
- [**BoT-SORT** (Aharon et al., [arXiv:2206.14651](https://arxiv.org/abs/2206.14651))](https://arxiv.org/abs/2206.14651) — ByteTrack + Re-ID embedding + camera-motion compensation. Ships via Ultralytics as the default-plus-appearance tracker; invoked via `tracker="botsort.yaml"`.

Both are "DeepSORT++, with appearance" and are the right reach when you need ID stability across long occlusions.

### The SORT-family decision tree

```
Scene looks like what?
│
├── Strong detector + few occlusions + fast ship
│     → SORT
│
├── Modern one-stage detector + general scenes
│     → ByteTrack                (default starting point; no ReID)
│
├── Non-linear motion + short occlusions (sports, drones)
│     → OC-SORT
│
├── Long occlusions + ID stability critical + cross-camera
│     → BoT-SORT / StrongSORT    (adds a ReID embedding)
│
└── Multi-camera Re-ID required
      → BoT-SORT + a strong person-Re-ID model
      → Or a specialised cross-camera tracker outside SORT family
```

## The end-to-end trackers

The end-to-end family treats tracking as a single learned problem: a transformer decoder predicts tracks directly from a video stream, with track queries that persist across frames.

- [**TrackFormer** (Meinhardt et al., CVPR 2022, [arXiv:2101.02702](https://arxiv.org/abs/2101.02702))](https://arxiv.org/abs/2101.02702) — the first DETR-style tracker; track queries propagate frame-to-frame.
- [**MOTR** (Zeng et al., ECCV 2022, [arXiv:2105.03247](https://arxiv.org/abs/2105.03247))](https://arxiv.org/abs/2105.03247) — "Multiple Object Tracking with TRansformer." Introduced track queries explicitly; one query per track.
- [**MOTRv2** (Zhang et al., CVPR 2023, [arXiv:2211.09791](https://arxiv.org/abs/2211.09791))](https://arxiv.org/abs/2211.09791) — MOTR bootstrapped from YOLOX proposals, outperforming SORT-family on DanceTrack and BDD100K.
- [**MeMOTR** (Gao et al., ICCV 2023, [arXiv:2307.15700](https://arxiv.org/abs/2307.15700))](https://arxiv.org/abs/2307.15700) — long-term memory for persistent tracks.
- [**Co-MOT** / **MO-YOLO**](https://arxiv.org/abs/2404.17979) — emerging; worth tracking but not yet shipping-defaults.

### Where end-to-end wins (and does not)

Where it wins:

- **Dance / highly non-rigid motion** (DanceTrack, [arXiv:2111.14690](https://arxiv.org/abs/2111.14690)) — SORT's constant-velocity Kalman struggles; MOTRv2 and MeMOTR beat it.
- **Pipelines where the detector and tracker share a backbone** — joint fine-tuning is unlocked.
- **Downstream multi-object reasoning** — the model has consistent per-object features over time, useful for behaviour prediction and video QA.

Where it loses:

- **Export + edge deployment.** End-to-end trackers with recurrent track queries are much harder to export than detector + SORT-tracker. No mature TensorRT paths.
- **Data regime.** Training end-to-end trackers needs full-video annotations. Most teams have detection-only annotations; SORT-family needs nothing beyond that.
- **Operational observability.** Decoupled detector + tracker is easier to debug — swap one detector, measure, ship. End-to-end models hide the failure mode.

Default production stance in 2026: **ship a SORT-family tracker**; **evaluate end-to-end trackers as an R&D line**. The end-to-end family is worth re-evaluating every six months — MOTRv2 and successors are closing the ergonomics gap.

## Where SAM 2 fits in the tracking landscape

[SAM 2](https://arxiv.org/abs/2408.00714) is a promptable video-segmentation model, not an MOT tracker — but it is a tracker-shaped object in two scenarios:

1. **Single-object tracking from a prompt.** Click once; SAM 2 propagates a mask across the clip. For single-object visual-object tracking tasks (VOT), SAM 2 is competitive with the modern VOT field.
2. **Mask-based MOT bootstrapping.** Use a detector to seed one prompt per object in the first frame; propagate with SAM 2's memory bank; recover IDs with occlusion re-prompts.

SAM 2 is not yet the shipping default for MOT — a per-object memory bank for hundreds of tracks is expensive — but it is the most interesting alternative to the SORT family for products where masks are the output anyway.

## Tracking frameworks

| Framework | SORT family | End-to-end | Export | Notes |
|---|---|---|---|---|
| [MMTracking](https://github.com/open-mmlab/mmtracking) | SORT, DeepSORT, ByteTrack, OC-SORT, StrongSORT, QDTrack | TrackFormer, DeepMOT | Via MMDeploy | The reference MOT codebase; covers SOT (single-object tracking), VIS (video instance segmentation) and VOS (video object segmentation) |
| [Ultralytics](https://docs.ultralytics.com/modes/track/) | ByteTrack, BoT-SORT | None | Excellent (via detector) | The easiest production tracker — one CLI; tracker baked into `model.track()` |
| [Supervision](https://github.com/roboflow/supervision) | ByteTrack | None | N/A (library; relies on detector export) | Clean Python API; composable annotator/counter/detector/tracker stack |
| [`ifzhang/ByteTrack`](https://github.com/ifzhang/ByteTrack) | ByteTrack | None | Via its YOLOX detector | Reference ByteTrack |
| [`noahcao/OC_SORT`](https://github.com/noahcao/OC_SORT) | OC-SORT | None | Minimal | Reference OC-SORT |
| [`megvii-research/MOTRv2`](https://github.com/megvii-research/MOTRv2) | None | MOTRv2 | Minimal | Reference MOTRv2 |

Default stance:

- Prototype with **Ultralytics tracking** or **Supervision + ByteTrack** — fastest path.
- Ship production MOT with **MMTracking** or a directly-vendored ByteTrack / OC-SORT if you want full control.
- Evaluate end-to-end trackers via **MOTRv2** / **MeMOTR** reference repos — do not ship them yet.

## Metrics that matter

Know these cold.

- **MOTA** — Multiple Object Tracking Accuracy. Combines false negatives + false positives + ID switches. Penalises identity-switching lightly compared to raw detection errors.
- **IDF1** — F1 on identity-preserving associations. Captures the "is the same object the same track across time" question MOTA misses.
- **HOTA** — [Higher Order Tracking Accuracy ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736))](https://arxiv.org/abs/2009.07736). Combines DetA (detection) and AssA (association) explicitly. The current MOT metric; BDD100K / MOT20 / DanceTrack use it.
- **AssA, DetA** — HOTA's sub-metrics. Useful to split "the detector got worse" from "the tracker got worse."
- **MT / ML** — Mostly Tracked / Mostly Lost fractions. Easier to intuit than MOTA.

For video instance segmentation: **mIoU over tracks** or **J&F** (region similarity + contour accuracy, from [DAVIS](https://davischallenge.org/)).

## Design patterns in production

### Pattern 1: Counting across a line

```
Detector → ByteTrack → per-track center → line-crossing event
```

This is the most common production tracking task. Ultralytics + Supervision ship first-class line-crossing utilities. The only subtlety: debounce ID flicker — a track that crosses the line, then gets a new ID on the next frame, then crosses again, is counted twice.

### Pattern 2: Dwell time in a zone

```
Detector → ByteTrack / BoT-SORT → per-track mask over polygon → timer per track
```

Needs appearance Re-ID (BoT-SORT / StrongSORT) because people occluding each other and re-emerging get new IDs under plain ByteTrack. Dwell times become biased.

### Pattern 3: Cross-camera Re-ID

```
Per-camera: Detector → BoT-SORT
Cross-camera: a separate Re-ID model matches track embeddings across cameras
```

This is the hard case. BoT-SORT alone is not enough across non-overlapping cameras; you need an explicit cross-camera Re-ID stage (TorchReID, FastReID). Note the licence + privacy implications — cross-camera Re-ID in public spaces is a regulated activity in the EU (GDPR) and may be in your jurisdiction.

### Pattern 4: Detection + mask tracking with SAM 2

```
Detector → one seed prompt per object (box from the detector)
  ↓
SAM 2 propagates masks across the clip; occlusion triggers a re-prompt from the detector
```

Useful in editing / robotics / medical where you need masks over time, not just boxes.

## Boundaries to other modules

- **3D tracking and BEV** → [`mod-110`](../mod-110-perception-for-autonomous-systems). 2D MOT is this chapter's scope; 3D-BEV-tracking (for autonomous driving) is a different beast.
- **Action recognition / behaviour prediction** → [`mod-105`](../mod-105-vision-language-and-multimodal-models) and downstream VLMs consume tracker output.
- **Evaluation and robustness of trackers under domain shift** → [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety). MOT17 is a proxy; your deployment's metric is almost certainly not MOT17's.

## Recommended reading at engineer depth

| Paper | Read for | Time |
|---|---|---|
| [Bewley et al. — SORT (ICIP 2016)](https://arxiv.org/abs/1602.00763) | Kalman filter per track; Hungarian matching; the baseline | 30-45 min |
| [Wojke et al. — DeepSORT (ICIP 2017)](https://arxiv.org/abs/1703.07402) | Appearance embedding in the matching cost | 30-45 min |
| [Zhang et al. — ByteTrack (ECCV 2022)](https://arxiv.org/abs/2110.06864) | Two-step cascade using low-confidence detections | 45-60 min |
| [Cao et al. — OC-SORT (CVPR 2023)](https://arxiv.org/abs/2203.14360) | ORU / OCM / OCR fixes to non-linear motion | 45-60 min |
| [Luiten et al. — HOTA ([arXiv:2009.07736](https://arxiv.org/abs/2009.07736))](https://arxiv.org/abs/2009.07736) | The current MOT metric; DetA + AssA decomposition | 30-45 min |
| [Zeng et al. — MOTR (ECCV 2022)](https://arxiv.org/abs/2105.03247) | Track queries in a DETR-style decoder; the end-to-end formulation | 60 min |
| [Zhang et al. — MOTRv2 (CVPR 2023)](https://arxiv.org/abs/2211.09791) | The production-shaped end-to-end tracker; YOLOX-seeded queries | 45-60 min |

## Summary

- Tracking-by-detection with a SORT-family tracker is the production default; detector + tracker decoupling is the ergonomic win.
- ByteTrack is the current no-appearance default; OC-SORT for non-linear motion; BoT-SORT / StrongSORT when ID stability across occlusions matters.
- End-to-end trackers (MOTR, MOTRv2, MeMOTR) are the research frontier — evaluate, do not ship, until export and training-data ergonomics mature.
- SAM 2 is a mask-tracking operator, useful when masks (not boxes) are the required output over time.
- Ship with MMTracking or Ultralytics/Supervision; metrics to publish are MOTA, IDF1, HOTA — HOTA is the modern standard.
- 3D / BEV tracking lives in mod-110; action recognition and behaviour in mod-105; tracker eval / robustness in mod-108.
