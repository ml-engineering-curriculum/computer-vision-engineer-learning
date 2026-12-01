# exercise-04: MAE Pretraining on a Small Domain Corpus

**Estimated effort:** 3 hours (plus GPU wall-clock; budget 4-12 GPU-hours for a credible small run).

## Objective

Walk a masked-autoencoder (MAE) pretraining through from scratch on a small, clearly-out-of-distribution domain corpus, then fine-tune on a downstream task on the same domain. Compare the resulting backbone to (a) ImageNet-supervised pretraining and (b) off-the-shelf DINOv2 initialisation. By the end you should know when to recommend "pretrain your own" to the training-pipeline-engineer and when to recommend "pin the open DINOv2 checkpoint."

This exercise is the hands-on version of chapter 04's **three-condition test** for custom pretraining (domain gap, 1M+ images, compute budget). It is tractable at tiny scale precisely to show you the shape of a decision you may never run at full scale yourself.

## Prerequisites

- Chapters 04 (SSL / MAE) and 05 (fine-tune recipes) of this module.
- `pip install timm torch torchvision`; optionally the reference MAE implementation ([`facebookresearch/mae`](https://github.com/facebookresearch/mae)) or the `timm` MAE recipe.
- Access to a small domain-specific image corpus that is *not* close to ImageNet. Any one of:
    - [EuroSAT](https://github.com/phelber/EuroSAT) (27k satellite tiles across 10 classes) — fast, clear domain gap.
    - [RESISC45](https://arxiv.org/abs/1703.00121) (31.5k remote-sensing scene tiles, 45 classes).
    - [BreakHis](https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) (histopathology patches — license-attention needed).
    - [PlantVillage](https://data.mendeley.com/datasets/tywbtsjrjv/1) (plant leaf imagery).
    - An in-house corpus of 20-100k images in a domain you care about.

Size the corpus to the budget: if you have one 24 GB GPU, use 20-100k images at 224² for pretraining; if you have 8 GPUs or a cloud TPU slice, go up to 200k and 512². A credible comparison does not require millions of images.

## Problem statement

Produce three fine-tuned classification models on the **same downstream labelled split** (e.g., EuroSAT val), each starting from a different backbone initialisation:

1. **MAE-from-scratch-on-domain-corpus.** Pretrain a small ViT (ViT-S/16 or ViT-B/16) via MAE on the unlabelled domain corpus for a modest budget (50-200 epochs on the corpus). Then fine-tune the encoder on the labelled split.
2. **ImageNet-supervised init.** Fine-tune the same ViT-S/16 or ViT-B/16 on the labelled split starting from `timm`'s ImageNet-1k weights (e.g., `deit_small_patch16_224.fb_in1k`).
3. **DINOv2 init.** Fine-tune `timm`'s `vit_small_patch14_dinov2.lvd142m` (or `vit_base_patch14_dinov2.lvd142m`) on the same labelled split.

Compare top-1, trainable params, pretraining wall-clock cost, fine-tune wall-clock cost.

## Requirements

1. **Pretraining pipeline (MAE):**
    - Mask ratio 0.75, decoder depth 8, decoder width 512 (the MAE paper's reference values).
    - Random-resized-crop + horizontal flip augmentation only — MAE does not need strong augmentation.
    - AdamW, LR scaled with batch size (chapter 04's reference recipe), weight decay 0.05.
    - Log reconstruction loss every epoch; visualise reconstructions at epochs 0, mid, end.
2. **Fine-tune pipeline (shared across all three runs):**
    - Same augmentation stack (chapter 05's ViT template without mixup for the segmentation case; keep mixup for classification).
    - Same epoch budget; same base LR with LLRD γ ≈ 0.75.
    - Same train / val / test split, same seed.
3. **Reproducibility artefacts:**
    - A `configs/` folder with one YAML per run.
    - A `results.md` file with the comparison table and a one-paragraph interpretation.
    - Pretraining visualisations (mask + reconstruction + ground-truth triplets).
4. **Report (1-2 pages):**
    - Table: init strategy / pretraining epochs / pretraining GPU-hours / fine-tune top-1 / fine-tune GPU-hours.
    - Plot: pretraining reconstruction loss over epochs.
    - Qualitative strip: 6 masked images + MAE reconstructions.
    - Interpretation paragraph: did the MAE-on-domain run beat the ImageNet-supervised init? Did it match DINOv2? Which three-condition-test boxes does your corpus tick?

## Starter guidance

- **Keep the ViT small.** ViT-S/16 (22M params) trains visibly on a single 24 GB GPU in hours. ViT-B is only tractable if you have multi-GPU. The pedagogical content is not resolution-dependent.
- The reference MAE recipe from the paper — mask ratio 0.75, lr 1.5e-4 × (batch/256), cosine warmup 40 epochs, 800 total epochs — is a ceiling. Your cut-down version (50-200 epochs on a tiny corpus) will not beat ImageNet init at saturation; the goal is to produce a credible comparison, not SOTA.
- For the MAE reference code path: `timm` ships `mae` building blocks but a standalone pretraining script is cleanest. The [reference `facebookresearch/mae`](https://github.com/facebookresearch/mae) repo's `main_pretrain.py` is a working starting point.
- Reconstructions should start looking sensible (not noise) by epoch 20 at tiny scale. If they do not, inspect the mask-token positional embedding and the normalisation (MAE normalises per-patch for the reconstruction loss; `pixel_mean` vs `patch_mean` matters).
- For the DINOv2 comparison: DINOv2's resolution is 518² (patch-14 grid of 37×37). Passing a 224² input works but underutilises the model; pass 518² inputs if you can afford the batch-size hit.
- For fine-tune schedules, your shortest-credible schedule is 20-30 epochs on a small labelled split. Longer is fine; shorter risks the three runs ending at different stages of their curve.

## Acceptance criteria

The exercise is complete when:

- The MAE pretraining pipeline converges (reconstruction loss plateaus, qualitative reconstructions look plausible) and you have logged the epoch at which it did.
- All three downstream fine-tunes ran on the same split with the same seed and the same labelled data loader.
- The results table has real numbers in all five columns for all three rows.
- The qualitative strip of 6 masked / reconstructed / ground-truth images is included (pretraining is not worth doing if you cannot look at it).
- The interpretation paragraph answers the chapter 04 three-condition-test for this specific corpus: would you recommend the organisation pretrain its own backbone here, or pin the open DINOv2 weights?
- A reviewer could re-run the full sequence (pretraining + 3 fine-tunes) with your `configs/` and a single `./run.sh`.

## Stretch goals

- Swap the MAE recipe for **ConvNeXt V2 FCMAE** (chapter 01 / chapter 04) on the same corpus and compare. The CNN version of this exercise tells you whether the MIM-on-ConvNet story travels to your domain.
- Scale the MAE run from a single-GPU reference to **multi-GPU with FSDP** and write the training-job contract to hand to `training-pipeline-engineer` — this stretches into exercise 06. Keep the numbers small but prove the handoff path is real.
- Add a **DINOv2-style distillation stub**: after MAE pretraining, run a small round of self-distillation on top. Does this close any of the gap to the pinned DINOv2 checkpoint? This is a cheap sanity check on the "DINOv2 as a recipe" vs "DINOv2 as a checkpoint" conversation.
- Evaluate **frozen-feature** performance (linear probe) for all three inits as a side-by-side with the fine-tune. Frozen-feature quality is where open DINOv2 earns its default slot.
