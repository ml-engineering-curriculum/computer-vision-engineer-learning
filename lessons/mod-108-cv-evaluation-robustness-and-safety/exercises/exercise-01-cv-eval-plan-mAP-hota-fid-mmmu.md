# exercise-01: Author a CV Evaluation Plan Spanning mAP, HOTA, FID, and MMMU

**Estimated effort:** 2 hours.

## Objective

Author the **CV evaluation plan** — the pre-merge document that pins the metric per task, the slice set, the uncertainty-reporting discipline, and the pass / fail bar — for a CV portfolio that spans **four task families**: detection, multi-object tracking, generative image, and vision-language. The exercise targets chapters 02-04 — picking the right metric (chapter 02 for classic CV, chapter 03 for generative / VLM), and wrapping it in the uncertainty / slice / significance discipline (chapter 04).

The deliverable is a single evaluation-plan markdown document (`eval_plan.md`) plus a filled-in metric-config YAML per task. A reviewer should read both and be able to tell a junior engineer **"run this plan and send me the artefact when done"** — no further specification needed.

## Prerequisites

- Chapters 01-04 of this module.
- The `pycocotools`, `TrackEval`, `clean-fid`, and `lmms-eval` (or `VLMEvalKit`) libraries installed, or at least read far enough to know their config shape.
- Access to a dataset version + slice definitions (from [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) exercise-05 / -06) or a known public dataset you will test against (COCO / MOT17 / a CC-licensed T2I prompt set / MMMU-val).

## Problem statement

### Pick a portfolio

Choose one model per task family. Examples:

| Task | Example model | Example test set |
|---|---|---|
| Detection | YOLOv8-m, RT-DETR, DINO-DETR, Faster R-CNN | COCO val2017 or a custom slice set |
| Multi-object tracking | ByteTrack / OC-SORT / BoT-SORT over a YOLOv8 detector | MOT17-val |
| Generative image (T2I) | SDXL / SD3 / Flux via Diffusers; 30 generations per prompt | 200-prompt frozen subset of DrawBench / PartiPrompts / MS-COCO captions |
| Vision-language | LLaVA-1.6 / InternVL-2 / Qwen2-VL via lmms-eval | MMMU-val (devbench) + POPE |

Pin the model SHAs. Pin the dataset versions. Pin the library SHAs.

### Part 1 — the eval plan document (`eval_plan.md`)

Author a five-section document:

#### 1. Portfolio summary

- The four models under evaluation, SHAs, framework.
- The four datasets / prompt-sets, versions, splits.
- The four evaluation libraries, SHAs.

#### 2. Metric per task

For each of the four tasks, specify:

- **Primary metric** (COCO AP, HOTA, FID, MMMU accuracy).
- **Secondary metrics** (AP_50 / AP_75 / AP_s/m/l for detection; DetA / AssA / MOTA / IDF1 for MOT; CLIPScore / HPSv2 / GenEval for T2I; POPE / MMBench for VLM).
- **Operating point** — the IoU threshold, confidence threshold, NMS, matching protocol, score-aggregation.
- **Slice decomposition** — what slices (per-class, per-condition, per-demographic, per-scale, per-prompt-category) will the metric be reported on.
- **Statistical discipline** — N bootstrap resamples, BCa or percentile, significance test (McNemar / Wilcoxon / bootstrap-delta), multiple-testing correction.
- **Pass / fail bar** — explicit. "mAP delta ≥ −1.0 vs baseline v4.6 on the `night` slice, with bootstrap CI not crossing −2.0."

Each task gets ~1 page.

#### 3. Uncertainty reporting discipline

A half-page section on:

- The bootstrap resample unit per task (image / track / prompt / question).
- The bootstrap count `N_boot` (≥ 1000).
- CI method (BCa / percentile) and rationale.
- Reporting format: `metric ± CI_lower / CI_upper` or `metric [ci_lo, ci_hi]`.
- Multiple-testing correction when ≥ 10 slices reported: Benjamini-Hochberg at FDR 0.05 or 0.1.
- Seed protocol — N ≥ 3 seeds per model where feasible; explicit note where not.

#### 4. Calibration audit (where applicable)

For classification / detection, include an ECE audit:

- Binning strategy (equal-width / adaptive, `n_bins`).
- Top-label vs class-wise ECE.
- Pre- and post-temperature-scaling numbers.
- Reliability-diagram attached in appendix.

For generative and MOT tasks, calibration is not standard; note that explicitly.

#### 5. Pass / fail rubric

A compact table that a deployment-gate automation can read:

```markdown
| Task | Metric | Baseline | Pass bar | Block bar |
|---|---|---|---|---|
| Detection (YOLOv8-m) | mAP | 0.432 (v4.6) | ≥ 0.430 (CI not crossing 0.420) | < 0.420 |
| Detection (YOLOv8-m) | small_objects AP | 0.189 (v4.6) | ≥ 0.185 (CI not crossing 0.170) | < 0.170 |
| MOT (ByteTrack) | HOTA | 0.582 (v4.6) | ≥ 0.580 | < 0.570 |
| T2I (SDXL) | HPSv2 | 0.289 (v4.6) | ≥ 0.285 | < 0.275 |
| T2I (SDXL) | GenEval overall | 0.541 (v4.6) | ≥ 0.535 | < 0.520 |
| VLM (LLaVA) | MMMU-val accuracy | 0.371 (v4.6) | ≥ 0.365 | < 0.355 |
| VLM (LLaVA) | POPE F1 (random) | 0.864 (v4.6) | ≥ 0.860 | < 0.845 |
```

### Part 2 — metric-config YAMLs (one per task)

Convert each task's plan into a runnable config. Example skeleton for detection:

```yaml
# eval_configs/detection.yaml
task: detection
model:
  name: yolov8m
  sha: <pin>
  weights_uri: <pin>
dataset:
  name: production_v3_1_0
  split: test
  sha: <pin>
evaluator:
  library: pycocotools
  library_sha: 2.0.7
  iou_type: bbox
  iou_thresholds: [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
slices:
  - name: all
    filter: ""
  - name: small_objects
    filter: "detections.area < 1024"
  - name: night
    filter: "metadata.time_of_day == 'night'"
  # ... from slice_definitions.yaml v1.2.0
bootstrap:
  n_boot: 1000
  method: percentile
  resample_unit: image
significance:
  compare_to_baseline: v4.6
  test: paired_bootstrap
  multiple_testing_correction: benjamini_hochberg
  fdr: 0.05
pass_fail:
  - metric: mAP
    baseline: 0.432
    pass_bar: 0.430
    block_bar: 0.420
    ci_requirement: "CI_lower >= 0.420"
```

Repeat for MOT (HOTA via TrackEval), T2I (clean-fid + HPSv2 + GenEval), and VLM (lmms-eval or VLMEvalKit).

### Part 3 — a one-page executive summary

The TL;DR a product manager / safety lead can read in 2 minutes:

- Portfolio scope.
- Headline-metric targets.
- Timeline + compute budget estimate for running the full plan.
- Peer dependencies: `model-evaluation-engineer` for the statistical library; `ai-infra-mlops` for the eval runner (see [mod-107 chapter 07](../mod-107-cv-data-engineering-and-synthetic-data/07-handoff-contract-with-ml-platform-and-mlops.md) contract 4).

## Requirements

1. **`eval_plan.md`** — 5 sections above. Explicit version pins throughout.
2. **`eval_configs/*.yaml`** — one YAML per task; at minimum, detection, MOT, T2I, VLM.
3. **`exec_summary.md`** — one-page executive summary.
4. **Explicit multi-vendor cross-check** on at least one task — e.g., for detection, specify that `pycocotools` and `torchmetrics` will both be run and the delta reported. For T2I, cite that FID will be computed with `clean-fid` (not a hand-rolled implementation).
5. **No fabricated baseline numbers.** If you do not have a measured v4.6 number, write `TBD — blocker for v1.0 of plan` rather than inventing.
6. **A boundary section** in the plan that explicitly cites what belongs to `ai-eval-engineer` (app-layer VLM eval) and what is out of scope.

## Starter guidance

- Start from a known public config. The [`lmms-eval/tasks/mmmu`](https://github.com/EvolvingLMMs-Lab/lmms-eval/tree/main/lmms_eval/tasks) task YAMLs, the [`TrackEval/scripts`](https://github.com/JonathonLuiten/TrackEval/tree/master/scripts) config, the [`pycocotools` eval invocation](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocoEvalDemo.ipynb), and [`clean-fid`'s README](https://github.com/GaParmar/clean-fid) each show you the shape. Adapt.
- For slices, reference `slice_definitions.yaml` from [mod-107 exercise-05](../../mod-107-cv-data-engineering-and-synthetic-data/exercises/exercise-05-dvc-and-fiftyone-dataset-version-and-analysis.md) (or an equivalent you authored elsewhere). A slice list built fresh for this exercise is also fine; 5-10 named slices per task is enough.
- For statistical discipline, assume `scipy.stats.bootstrap` is the backbone. `statsmodels.stats.contingency_tables.mcnemar` for paired binary significance. Reference `model-evaluation-engineer`'s library once you know it; cite the methodology, not the function names.
- For the pass / fail rubric, pin numbers only on metrics where you have a real baseline. Use `TBD` liberally — the discipline of pass / fail rubrics breaks when they bake in fake numbers.
- Do not implement any of the evaluation code. The deliverable is the plan; running the plan is a follow-on exercise ([exercise-02](./exercise-02-imagenet-c-corruption-robustness-sweep.md) and onward do the hands-on work).

## Acceptance criteria

A reviewer can:

1. Read `eval_plan.md` section 2 and find, for every task: primary metric, secondary metrics, operating point, slice set, statistical discipline, pass / fail bar.
2. Read `eval_configs/detection.yaml` and run the detection eval without asking for clarifications.
3. Read `exec_summary.md` and present it to a product reviewer in 2 minutes.
4. Trace every "0.432" / "0.189" in the pass / fail rubric to a real measurement or an explicit `TBD`.
5. Find the explicit app-layer-vs-model-layer boundary section citing `ai-eval-engineer`.

Self-check: hand `eval_configs/detection.yaml` to a colleague and ask them to run the eval. If they come back with questions about matching strategy, score threshold, or slice filters, revise the YAML.

## Stretch goals

- **Author the 4th task from this module's less-covered territory** — pose (OKS-AP + PCK), 3D (nuScenes NDS), or VLM-grounded detection (RefCOCO).
- **Add a CI job** — a `.github/workflows/eval.yml` (or GitLab CI equivalent) that runs the four eval configs when a model-training job finishes. The CI job does not have to actually execute — the YAML scaffold is the deliverable.
- **Compute-budget model** — estimate wall-clock + GPU-hours for running the plan end-to-end. For detection on COCO val, one pass is ~2 minutes on an A100; bootstrap × 1000 at `pycocotools` speed is multi-hour. For FID-50k it is ~30 min of generation. Make the budget explicit; the plan is useless if it is unaffordable.
- **Cross-library calibration** — for one task, run the eval with two libraries (`pycocotools` + `torchmetrics` for detection, or `clean-fid` + `torch-fidelity` for FID) and document the delta. It is almost never zero; attach the explanation.
- **Statistical-discipline deep-dive appendix** — add an appendix that walks a reviewer through the paired bootstrap on detection, including why resampling images (not detections) is the only valid unit.
- **Red-team review** — hand the plan to a colleague playing the role of an adversarial reviewer. Ask them to find three ways to "pass" the gate while shipping a worse model. Document the exploits; tighten the plan.
