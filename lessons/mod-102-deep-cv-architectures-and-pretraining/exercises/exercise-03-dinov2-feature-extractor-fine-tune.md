# exercise-03: DINOv2 Feature-Extractor Fine-Tune

**Estimated effort:** 3 hours.

## Objective

Take a pretrained DINOv2 ViT, use it as a frozen feature extractor, and fine-tune a task head on a downstream dataset — two heads minimum, one classification and one dense (segmentation / linear probe + kNN retrieval). Compare the frozen-feature result to an end-to-end fine-tune of the same backbone on a slice of the same dataset. Produce a short report arguing for or against pinning DINOv2 as the default feature extractor for your scenario.

This exercise is the hands-on version of chapter 04's central claim: "DINOv2 frozen features are the current default for most downstream CV tasks." You should finish it knowing whether that claim holds up on your data.

## Prerequisites

- Chapter 04 (self-supervised pretraining) of this module.
- Chapter 05 (fine-tune recipes) for the LLRD and linear-probe templates.
- `pip install timm torch torchvision torchmetrics` (and `pip install git+https://github.com/facebookresearch/dinov2` if you want the reference code path rather than `timm`).
- Dataset with both classification labels **and** per-pixel labels (segmentation) — any of:
    - [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) (classification + trimap segmentation).
    - [Cityscapes fine](https://www.cityscapes-dataset.com/) (if you have access).
    - [ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/) scene parsing (large; use a subset).
    - An in-domain dataset you have both label types for.

## Problem statement

Pick a DINOv2 checkpoint sized for your compute budget (ViT-S/14, ViT-B/14, or ViT-L/14 — chapter 04's default is `vit_large_patch14_dinov2.lvd142m`). On your dataset, produce three runs:

1. **Frozen features + linear classification probe.** Backbone frozen, single linear layer trained on the CLS token. Classification task only.
2. **Frozen features + DPT-style segmentation head.** Backbone frozen, a lightweight segmentation head trained on the dense patch-token features. Use [`timm`'s DPT decoder](https://github.com/huggingface/pytorch-image-models) or the [reference DPT](https://github.com/isl-org/DPT) adapted to the DINOv2 feature grid (14×14 patches at 518² input → 37×37 feature map).
3. **Full end-to-end fine-tune.** Same backbone, same heads, backbone trainable. Apply layer-wise LR decay (LLRD γ ≈ 0.75) per chapter 05's ViT template.

Compare the three on classification top-1, segmentation mIoU, trainable-parameter count, and wall-clock training time.

## Requirements

Your deliverable is a short, self-contained repo + report.

**Code / runs:**

1. Three reproducible training runs (frozen-probe, frozen-DPT, full-fine-tune). Shared data pipeline, shared augmentation stack, shared seed.
2. LLRD implementation for the full-fine-tune run. `timm` provides `param_groups_layer_decay`; either use it or re-implement in 20 lines.
3. Validation loop logs both task metrics every epoch.
4. A final eval run on the held-out test slice for all three runs.

**Report (1-2 pages):**

1. Table with 3 rows × (top-1, mIoU, trainable params, wall-clock) columns.
2. One paragraph per row explaining what you observed vs what chapter 04 predicted.
3. Two plots:
    - Learning curves overlaid for all three runs on the classification metric.
    - A qualitative strip of 6 segmentation predictions from the frozen-DPT run and the full-fine-tune run, side by side, with the ground truth. Note any obvious wins / losses.
4. A one-paragraph recommendation: for your dataset / surface, which configuration would you ship? If DINOv2 frozen wins, pin it; if full fine-tune wins by enough to justify the training cost, note the threshold where the trade-off flips.

## Starter guidance

- Default to `timm`'s DINOv2 tag (`vit_*_patch14_dinov2.lvd142m`). It handles the position-embedding resize for non-518² inputs via `img_size=`.
- For the segmentation head on frozen features: do not use a Mask2Former-sized head — that defeats the point. A 3-4 layer MLP decoder with bilinear upsampling, or a lightweight DPT decoder, is appropriate. [DINOv2's reference repo includes a segmentation head example](https://github.com/facebookresearch/dinov2/tree/main/dinov2/eval/segmentation).
- Normalisation: DINOv2 uses standard ImageNet mean/std. Confirm by reading the published preprocessing transforms; do not assume.
- For the linear probe, use a very small LR (1e-3 → 1e-4) on only the linear layer, with weight decay 0. A linear probe should converge in 20-30 epochs.
- For full fine-tune, use `AdamW`, lr 1e-4, layer decay 0.75, drop_path 0.1, 50 epochs, cosine schedule, EMA, label smoothing 0.1, Mixup off (keeps the segmentation branch's labels intact). Chapter 05's ViT template is the canonical reference.
- Watch for **collapse**: if the frozen-DPT segmentation mIoU is below baseline, you have a bug in the patch-token reshape or the bilinear upsample — not a problem with DINOv2. Add a sanity-check visualisation that overlays the feature-map PCA on the input image before blaming the head.
- If compute is tight, use ViT-S/14 — the comparison holds.

## Acceptance criteria

The exercise is complete when:

- Three runs are logged and reproducible (same seed, same data loader, same augmentation).
- The results table is populated with real numbers for all nine cells.
- The report calls out at least one specific place where your observation did or did not match chapter 04's prediction.
- The segmentation qualitative strip shows six images; you cannot ship this exercise without visualising the predictions. A table of numbers without a visualisation misses the point.
- The one-paragraph recommendation names which configuration you would **pin** for this dataset (if DINOv2-frozen wins, the recommendation points at chapter 06's transfer-learning standard; if full fine-tune wins, the recommendation includes the training-cost threshold where the trade-off flips).

## Stretch goals

- Repeat the sweep at **two input resolutions** (e.g., 224² and 518² for DINOv2). The resolution-sensitivity curve is instructive; DINOv2 was pretrained at 518².
- Add a **k-NN retrieval** evaluation on the frozen features — report top-5 retrieval accuracy on a held-out slice. Retrieval is where frozen DINOv2 pulls further ahead of supervised-pretraining baselines.
- Add a **ConvNeXt V2 FCMAE** row as a CNN counterpart (`timm` `convnextv2_base.fcmae_ft_in22k_in1k`), full fine-tune. Compare directly to the DINOv2 full-fine-tune. Is the CNN story still alive on your data?
- Report a **per-class / per-slice** classification table (chapter 06 of mod-101 refreshes slice-aware reporting). DINOv2 features tend to help most on tail classes; see if you can measure that.
