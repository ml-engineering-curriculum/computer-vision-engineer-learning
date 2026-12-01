# Fine-Tune Recipes — From Pretrained Backbone to a Downstream Task

## Why this matters

The cheapest and most consequential piece of work this role authors is the fine-tune recipe. Every downstream team — detection, segmentation, depth, classification, VLM alignment — consumes a template that pins the learning rate schedule, the weight decay, the head freezing strategy, the augmentation stack, the regularisers, the evaluation hooks, and the early-stopping rule. A good template saves the team weeks per model; a bad template is how mAP drops silently across a release.

This chapter writes the templates. Four regimes, four templates, each one a checklist the team can lift into their training job.

## Decision 1 — frozen features, linear probe, full fine-tune

Before touching hyperparameters, decide which part of the network updates. The three standard moves:

| Mode | What updates | When this is the right default |
|---|---|---|
| **Frozen backbone + linear head** | Only the final linear layer | Tiny labelled dataset (< 2k images); DINOv2 feature reuse across many downstream tasks; latency-constrained updates |
| **Frozen backbone + MLP or task head** | A small head (2-4 layer MLP, DPT, FPN) | Medium dataset (2k-20k); dense tasks on top of DINOv2 features; many-task shared backbone |
| **Partial unfreeze** (progressive) | Last N stages + head; optionally unfreeze more as training proceeds | Medium dataset (10k-100k); when backbone pretraining is close to but not aligned with the downstream domain |
| **Full fine-tune** | Everything | Large labelled dataset (> 100k); domain shift from pretraining is large; classification / detection / segmentation at production quality |

A small productive heuristic: run the first fine-tune of a new task with the backbone **frozen**. The number you get is the floor. Every subsequent unfreeze decision justifies itself against that floor.

## Decision 2 — the learning-rate recipe

The recipes below come from a handful of canonical sources that `timm`, `torchvision`, DeiT, Swin, MAE, and DINOv2 all share with minor variations. Internalise the shape; vary the numbers by task.

### ImageNet-style fine-tune of a supervised-pretrained ConvNet (ResNet / ConvNeXt)

Reference recipe: [`timm` A1 / A2 / A3 recipes](https://arxiv.org/abs/2110.00476) (Wightman, Touvron, Jégou), [`torchvision` reference training](https://github.com/pytorch/vision/tree/main/references/classification).

```yaml
# ResNet / ConvNeXt full fine-tune, ImageNet-1k scale
optimizer: AdamW                       # SGD w/ momentum also valid; AdamW simpler
lr: 1.0e-3                             # base LR for batch 1024
lr_schedule: cosine                    # linear warmup 5 epochs → cosine to 0
warmup_epochs: 5
epochs: 90-300                         # 300 for scratch; 90 for fine-tune from strong init
weight_decay: 0.05
batch_size: 1024                       # scale LR linearly from 1024 baseline
label_smoothing: 0.1
ema: true                              # 0.9999 decay
mixup: 0.8                             # Mixup alpha
cutmix: 1.0                            # CutMix alpha; alternate per batch
random_erasing: 0.25
rand_augment: rand-m9-mstd0.5-inc1
drop_path: 0.1                         # stochastic depth; 0.4 for ConvNeXt-B+
clip_grad: 1.0
```

### ViT fine-tune (DeiT / ViT / DINOv2 / MAE-pretrained)

Reference recipes: [DeiT](https://arxiv.org/abs/2012.12877), [MAE fine-tuning table 9](https://arxiv.org/abs/2111.06377), [DINOv2 appendix](https://arxiv.org/abs/2304.07193).

```yaml
optimizer: AdamW
lr: 1.0e-4                             # ViTs: lower than CNNs at fine-tune
layer_decay: 0.75                      # layer-wise LR decay — critical for MAE/DINOv2 fine-tune
lr_schedule: cosine
warmup_epochs: 5
epochs: 50-100
weight_decay: 0.05
batch_size: 1024
drop_path: 0.1-0.4
mixup: 0.8
cutmix: 1.0
random_erasing: 0.25
rand_augment: rand-m9-mstd0.5-inc1
label_smoothing: 0.1
ema: true
clip_grad: 1.0
```

The non-obvious knob is **layer-wise LR decay (LLRD)**. Deep ViTs fine-tune badly if every layer sees the same LR; LLRD multiplies each layer's LR by `γ^(L-i)` with γ ≈ 0.65-0.9, so early (lower-feature) layers barely move and late (task-specific) layers adapt. The MAE paper documents this in appendix A.2; `timm` implements it via `param_group_layer_decay`.

### Detection / segmentation fine-tune (dense tasks)

Reference recipes: [Mask R-CNN R-50-FPN 3× in Detectron2](https://detectron2.readthedocs.io/en/latest/tutorials/models.html), [MMDetection recipe zoo](https://mmdetection.readthedocs.io/en/latest/model_zoo.html), [DINO-DETR](https://arxiv.org/abs/2203.03605).

Shape differences from classification:

- Longer schedules (12-50 COCO epochs → "1×", "3×" conventions).
- Multi-scale training on longer side 1024-1333.
- No mixup / cutmix (destructive for dense labels); use flip + photometric + multi-scale instead.
- Backbone LR often 10× lower than head LR.
- Weight decay for detection heads typically lower than classification (0.0001 for anchor-based; 0.05 for DETR-family).

### Low-data fine-tune (hundreds of images)

- Freeze the backbone entirely; train only a linear or 2-layer MLP head.
- Use a smaller LR (1e-4 → 1e-5) and a shorter schedule.
- Validate with cross-validation; a single val split lies at this scale.
- Prefer DINOv2 features (chapter 04); the backbone that is most data-efficient under freeze is DINOv2 L/14 or SigLIP (for VLM tasks).

## Decision 3 — the augmentation stack

Separate "always-on" from "task-dependent" augmentations.

**Always-on for classification / dense RGB tasks:**

- `RandomResizedCrop` (train resolution), `RandomHorizontalFlip` (if the task is flip-invariant — not for text-recognition).
- `RandAugment` or `AutoAugment` with magnitude tuned to dataset size.
- `ColorJitter` (mild) and normalisation to ImageNet statistics.

**Task-dependent:**

- **Classification only**: Mixup, CutMix, Random Erasing, Label Smoothing.
- **Detection / segmentation**: Mosaic / Copy-Paste (for crowded scenes); geometric augmentation (rotate, affine) — be conservative to avoid breaking the labels.
- **Depth / stereo**: careful with photometric augmentation so left/right consistency holds; see [`mod-104`](../mod-104-3d-vision-nerf-and-gaussian-splatting/).
- **Medical / satellite imagery**: domain-specific; see [`mod-111`](../mod-111-cv-verticals-medical-geospatial-industrial/).

Reference library: [Albumentations](https://albumentations.ai/docs/) for CPU pipelines, [Kornia](https://kornia.readthedocs.io/) for GPU-side differentiable augmentation, [NVIDIA DALI](https://docs.nvidia.com/deeplearning/dali/) for high-throughput GPU pipelines, [`timm.data`](https://huggingface.co/docs/timm/) for ImageNet-canonical pipelines.

## Decision 4 — regularisation + early stopping

- **Stochastic depth / drop path.** Scales with model depth and dataset size; 0.1 for small models, 0.4-0.5 for ConvNeXt-L / ViT-L on ImageNet-1k.
- **Weight decay.** 0.05 default for AdamW; reduce to 0.01 for small datasets where regularisation is dominated by augmentation.
- **EMA (exponential moving average of weights).** Nearly free, adds 0.1-0.5 top-1. Enable by default; `timm` ships it as a flag.
- **Clip grad.** 1.0 as a safety net; catches divergence from augmentation outliers.
- **Early stopping.** On validation metric with a 5-10 epoch patience window. Do not use train loss.

## Decision 5 — the evaluation + checkpoint policy

- **Validation metric.** The downstream task's primary metric (top-1 / mAP / mIoU / HOTA). Secondary metrics (per-slice, robustness) run less often; see [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety/).
- **Checkpoint cadence.** Every epoch to a rolling-3 buffer; best-by-metric to a permanent slot; plus the EMA weights as a separate checkpoint. `torchvision` + `timm` + PyTorch Lightning all support this.
- **Reproducibility.** Seed everything; log the exact `timm` / `torchvision` weight tag the run started from; checkpoint the exact augmentation config (not just a filename of the config) via W&B or MLflow. See [`mod-107`](../mod-107-cv-data-engineering-and-synthetic-data/) for the data-versioning side.

## A template fine-tune job skeleton

```python
# Minimal reference: ConvNeXt-T fine-tune to a new classification task
import timm
import torch
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import OneCycleLR

model = timm.create_model(
    "convnext_tiny.fb_in22k_ft_in1k",
    pretrained=True,
    num_classes=NUM_CLASSES,          # replaces the classification head
    drop_path_rate=0.1,
)

train_loader = DataLoader(train_ds, batch_size=512, shuffle=True, num_workers=8)
val_loader   = DataLoader(val_ds,   batch_size=512, shuffle=False, num_workers=8)

optim = AdamW(
    model.parameters(),
    lr=1e-3,
    weight_decay=0.05,
)
sched = OneCycleLR(optim, max_lr=1e-3, total_steps=len(train_loader) * EPOCHS)
scaler = torch.cuda.amp.GradScaler()
ema = timm.utils.ModelEmaV2(model, decay=0.9999)
mixup_fn = timm.data.Mixup(mixup_alpha=0.8, cutmix_alpha=1.0, label_smoothing=0.1, num_classes=NUM_CLASSES)

for epoch in range(EPOCHS):
    model.train()
    for images, labels in train_loader:
        images, labels = images.cuda(), labels.cuda()
        images, labels = mixup_fn(images, labels)
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            logits = model(images)
            loss = torch.nn.functional.cross_entropy(logits, labels)
        scaler.scale(loss).backward()
        scaler.unscale_(optim)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optim); scaler.update()
        sched.step(); ema.update(model)
        optim.zero_grad()
    # … evaluation on val_loader, EMA checkpoint, best-metric save …
```

Chapter 06 builds the organisation-wide standard on top of these templates; exercise 03 walks the DINOv2-frozen-feature variant; exercise 04 walks a domain MAE pretraining into a downstream fine-tune.

## Peer handoffs

- `senior-ml-engineer` (L30) owns the per-model training run — they consume the template, not design it.
- `training-pipeline-engineer` (L25) owns the distributed-training platform — chapter 07's contract pins the recipe into a job submission.
- `fine-tuning-engineer` (L30) owns VLM / diffusion SFT + PEFT recipes — their templates look different; see [`mod-105`](../mod-105-vision-language-and-multimodal-models/) and [`mod-106`](../mod-106-generative-vision-and-diffusion/).
- `model-evaluation-engineer` (L30) owns the statistical rigour of the validation — bootstrap CIs, paired tests, calibration. The fine-tune template calls their eval harness; it does not reinvent it.

## Summary

- Decide the freeze level before touching hyperparameters. Freeze → probe → partial unfreeze → full fine-tune is the escalation ladder.
- ViTs want a lower base LR than CNNs and *want* layer-wise LR decay (LLRD).
- Dense-prediction tasks want longer schedules, multi-scale training, backbone LR lower than head LR, and conservative augmentation.
- Augmentation stack is library-standard (RandAugment, Mixup, CutMix for classification; Mosaic / Copy-Paste for detection); task-dependent choices follow.
- Always ship with EMA, stochastic depth, label smoothing, gradient clipping — these are near-free.
- Pin the exact `timm` / `torchvision` weight tag the run started from. Un-pinned starts are un-reproducible starts.
