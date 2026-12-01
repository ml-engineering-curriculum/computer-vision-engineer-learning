# exercise-03: Detectron2 ↔ MMDetection Cross-Framework Port

**Estimated effort:** 4 hours.

## Objective

Take the same architecture — Cascade Mask R-CNN with a ResNet-50-FPN backbone on the COCO 2017 train split — and train it to the same accuracy from **both** Detectron2 and MMDetection. Then port the trained weights in both directions (Detectron2 → MMDetection and MMDetection → Detectron2) and verify that evaluation parity holds within 0.3 AP. Produce a short cross-framework parity report.

The point of this exercise is not "which framework is better." It is to build the muscle of **reading two config systems against each other** and recognising where identical-architecture training can diverge (data pipeline, augmentation, LR schedule, BN behaviour, NMS thresholds).

## Prerequisites

- Chapter 07 (shipping frameworks) of this module.
- Chapter 03 (segmentation in production) — Cascade Mask R-CNN is the reference model.
- Working PyTorch + CUDA environment; two single-GPU or one multi-GPU machine with ≥ 16 GB VRAM.
- `pip install detectron2` (or install from source — [Detectron2 install docs](https://detectron2.readthedocs.io/en/latest/tutorials/install.html)).
- `pip install -U openmim && mim install mmengine mmcv mmdet` ([MMDetection install docs](https://mmdetection.readthedocs.io/en/latest/get_started.html)).
- COCO 2017 dataset mounted at a known path. If COCO is out of reach, substitute [LVIS v1](https://www.lvisdataset.org/) or the Pascal VOC 2007 detection subset as a smaller surrogate; the parity check still applies.
- A W&B / MLflow / CSV logging surface for both runs.

## Problem statement

You will produce three artefacts:

- **Artefact A — the Detectron2 run.** Train Cascade Mask R-CNN with the Detectron2 built-in config [`Cascade-Mask-RCNN/mask_rcnn_R_50_FPN_3x.yaml`](https://github.com/facebookresearch/detectron2/blob/main/configs/) for a **short budget** (e.g., 6 epochs / `1x` schedule) on COCO train, log the AP on COCO val, save the final checkpoint.
- **Artefact B — the MMDetection run.** Train the same architecture using the closest matching MMDet config — [`configs/cascade_rcnn/cascade-mask-rcnn_r50_fpn_1x_coco.py`](https://github.com/open-mmlab/mmdetection/tree/main/configs/cascade_rcnn) — for the same budget. Log the AP on COCO val.
- **Artefact C — the parity analysis.** A one-to-two-page Markdown report comparing the two runs and documenting the port in both directions.

Both runs must share:

- The same iteration count (or epoch count, if you prefer epoch semantics).
- The same effective batch size.
- The same input resolution (1333 × 800 with the standard aspect-ratio-preserving resize).
- The same optimiser (SGD + momentum=0.9, weight_decay=1e-4 — the MMDet / Detectron2 default for the `1x` schedule).
- The same LR schedule shape (step decay at the same iteration fractions).

Where the two frameworks diverge in their defaults, **document the divergence in Artefact C and pick the Detectron2 side** as the authoritative value (then make the MMDet config match it).

## Requirements

1. **Exact config-flattening.** For both frameworks, print the fully-expanded config (Detectron2: `cfg.dump()`; MMDet: `python tools/misc/print_config.py <config>`), check into the repo under `artefacts/configs/`.
2. **Dataset contract.** Both frameworks must read the exact same COCO JSON files (`instances_train2017.json`, `instances_val2017.json`). Document the paths.
3. **Logging.** Both runs must log at least: iter count, total loss, per-head loss, LR, epoch AP on val, GPU seconds per iteration.
4. **Weight port both directions.**
    - Detectron2 → MMDet: write a short `port_d2_to_mmdet.py` that maps Detectron2 state-dict keys to MMDet keys, loads the mapped weights into an MMDet model, and runs eval. Expected parity: ≤ 0.3 AP delta on COCO val.
    - MMDet → Detectron2: write the reverse `port_mmdet_to_d2.py`. Same parity target.
    - If parity does not hold, explain why. Common culprits: BN buffers (eps / affine / SyncBN), neck-conv initialisation, RoIAlign version mismatch, class-index offsets (MMDet is 0-indexed, Detectron2 is 0-indexed too but both have historical traps), softmax vs sigmoid classifier ordering.
5. **Parity report (Artefact C)** including:
    - A table of the final AP, AP_50, AP_75, AP_s/m/l, mask AP on val — Detectron2 run, MMDet run, D2-ported-to-MMDet, MMDet-ported-to-D2.
    - A diff list of config divergences that mattered (and the fix).
    - A one-paragraph conclusion: which framework would you pin for this architecture at your organisation, and why.

## Starter guidance

- **Expect ~0.5-1 AP drift between the two training runs**, even with aligned configs. This is normal — data loader worker order, GPU nondeterminism, framework-specific augmentation (RandomCrop subtleties, flip order) all contribute.
- **The port problem is about state-dict keys, not just values.** Detectron2 names the stem `backbone.bottom_up.stem`; MMDet names it `backbone.conv1 + bn1`. Dump both state dicts and build a manual mapping; do not try to automate across frameworks.
- **The RoIAlign sampling ratio is a classic divergence.** Detectron2 defaults to `sampling_ratio=0` (adaptive); MMDet defaults to `sampling_ratio=2`. Pick one and align.
- **BatchNorm momentum.** `torch.nn.BatchNorm2d` default is `momentum=0.1`; Detectron2 FrozenBN uses no running stats; MMDet SyncBN is the OpenMMLab default for multi-GPU. For single-GPU training, freeze BN in both.
- **Shorten the schedule.** A full `1x` on COCO is ~90k iterations. For a learning exercise, run 10-20k iterations and compare the learning curves rather than the final AP.
- **Do not fight MMEngine's config inheritance** — flatten it with `print_config.py` once and work from the flat file.
- **MMCV's custom ops (DeformConv, modulated DCN) are not the issue here** — Cascade Mask R-CNN with ResNet-50-FPN uses only standard ops in both frameworks.

## Acceptance criteria

The exercise is complete when:

- Both frameworks trained to a reasonable AP on COCO val with the same budget (AP within ~1 point of each other).
- Both weight ports run end-to-end and achieve ≤ 0.3 AP drift from the native-framework eval of the same checkpoint.
- The parity report is in the repo with a config-divergence table that another CV engineer could use to port any Cascade Mask R-CNN checkpoint between the two frameworks.
- The "which framework would you pin" conclusion is specific — citing export path (chapter 07), config ergonomics, and model-zoo breadth, not opinion.
- `./reproduce.sh` (or equivalent) kicks off both runs + both ports on fresh hardware.

## Stretch goals

- **Port in a third framework.** Convert the same checkpoint to Hugging Face Transformers via the [transformers CascadeMaskRCNN or Mask R-CNN wrapper](https://huggingface.co/docs/transformers/) and verify eval parity.
- **Port a non-trivial head.** Instead of Cascade Mask R-CNN, port **Mask2Former** or **DINO-DETR** between Detectron2 (via the [`detrex` project](https://github.com/IDEA-Research/detrex)) and MMDetection. The state-dict mismatch surface is larger; the exercise generalises.
- **Document the "Ultralytics bridge"** — the YOLOv11 checkpoint saves in a different format than either; a one-page memo on how to cross-port between Ultralytics and MMDet (if at all) is a useful artefact.
- **Measure throughput delta** — at the same architecture + config, inference throughput on one GPU can differ by 10-30% between the two frameworks. Document why.
- **Add a Hugging Face Optimum ONNX export** of both checkpoints and measure ONNX-level parity — the point where "it's the same architecture" survives export or does not.
