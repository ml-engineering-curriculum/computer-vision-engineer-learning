# exercise-02: `timm` and `torchvision` Backbone Sweep

**Estimated effort:** 3 hours.

## Objective

Build a small backbone-sweep harness that treats `timm` and `torchvision` as swappable reference implementations, run it on a labelled classification dataset you pick, and ship a short comparison report. By the end you should know — hands-on — how to swap backbones in a day, how to read the throughput and accuracy numbers against each other, and how to recognise when a weight tag you were about to pin is stale.

## Prerequisites

- Chapters 01, 02 of this module.
- A working PyTorch environment with CUDA (one GPU is enough) or a free Colab / Kaggle equivalent.
- `pip install timm torchvision torchmetrics` plus a logging tool of your choice (W&B, MLflow, or a CSV).
- Dataset: one of
    - [Caltech-101 / 256](https://data.caltech.edu/) — fastest to iterate on.
    - [Oxford-IIIT Pets](https://www.robots.ox.ac.uk/~vgg/data/pets/) — classification + segmentation potential; small enough to run under 20 min per backbone.
    - [Food-101](https://data.vision.ee.ethz.ch/cvl/datasets_extra/food-101/).
    - Any in-domain classification dataset you have access to under 100k images.

## Problem statement

Pick **one** classification dataset above and sweep **five backbones**, three from the CNN column and two from the transformer column — at least one representative from each family you read in chapters 01 / 02:

- A ResNet variant (e.g., `timm` `resnet50.a1_in1k` or `torchvision` `ResNet50_Weights.IMAGENET1K_V2`).
- An EfficientNet / EfficientNetV2 variant (e.g., `timm` `tf_efficientnetv2_s.in21k_ft_in1k`).
- A ConvNeXt / ConvNeXt V2 variant (e.g., `timm` `convnext_tiny.fb_in22k_ft_in1k`).
- A Swin or SwinV2 variant (e.g., `timm` `swin_base_patch4_window7_224.ms_in22k`).
- A DINOv2 ViT variant used as a **frozen feature extractor** (`timm` `vit_small_patch14_dinov2.lvd142m` or `vit_base_patch14_dinov2.lvd142m`), with a linear probe.

Fine-tune each backbone on the dataset. For the DINOv2 variant, fine-tune only the linear probe (freeze the backbone); for the others, use the full-fine-tune template from chapter 05 with shared augmentation.

## Requirements

Your harness must:

1. **Treat backbones as swappable.** A single CLI flag (`--model <timm-tag-or-torchvision-enum>`) picks the backbone. The rest of the training loop is unchanged across runs. Load weights from both libraries using a small adapter shim.
2. **Pin the exact starting weights.** Log the library (`timm` / `torchvision`), the tag / enum string, and the model's parameter count for each run. For `timm`, the run name should include the full `arch.pretrain_tag`.
3. **Use the same augmentation + LR schedule across runs** (chapter 05's classification template). Document the one exception for DINOv2 frozen-features (lower LR, no mixup).
4. **Measure both accuracy and throughput.** Report top-1 (or multi-class accuracy equivalent) on val + test, plus images/second at inference on batch 1 and batch 32.
5. **Produce a comparison report** (one Markdown page) with:
    - A 5-row results table: backbone / weights tag / params / val top-1 / test top-1 / inference throughput / trainable-param count.
    - A short paragraph per backbone naming at least one surprising result (e.g., "DINOv2 ViT-S/14 linear-probe at 86% beat a full fine-tune of ResNet-50 at 83%; this is why chapter 04 pins DINOv2 as the frozen-feature default").
    - A one-sentence recommendation: which of these five would you pin as the default for *this* dataset, and why.

## Starter guidance

- Start with the `timm` CLI (`timm/scripts/train.py`) or write a 150-line `train.py` of your own. Both are legitimate; the second builds muscle for the training-job contract in exercise 06.
- For `torchvision` and `timm` interoperability: `torchvision` models return a `torch.nn.Module` directly; `timm.create_model(..., num_classes=N)` does the same. Write one adapter: `def build_model(name: str, num_classes: int) -> nn.Module`.
- Use the standard ImageNet normalisation `(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])` across runs. DINOv2 uses the same (per the DINOv2 code); SigLIP and some others do not.
- Stop each run after a fixed epoch budget (10-30, depending on dataset size). The sweep's value is the comparison, not squeezing the last 0.5 top-1 out of any single model.
- Log to W&B / MLflow / a CSV. Save the run config and the model repo sha alongside each row — reproducibility matters for a comparison.
- For DINOv2 as a frozen feature extractor: `model.forward_features(x)` returns the dense + CLS tokens; use `pool()` or take `[:, 0]` for the classification head. Freeze the backbone with `for p in backbone.parameters(): p.requires_grad = False`.

## Acceptance criteria

The exercise is complete when:

- The sweep ran end-to-end on five backbones from both `timm` and `torchvision`, with no manual edits to the training loop between runs.
- The results table is populated with real numbers, including trainable-param counts (very different between frozen-feature and full-fine-tune rows).
- The comparison report names one row where you changed your prior — e.g., where the CNN beat the ViT, or where the DINOv2 frozen probe beat a full fine-tune. If nothing surprised you, your dataset was too easy; re-run with a harder slice.
- A peer could reproduce the full sweep by running `./run_sweep.sh` (or equivalent) from your repo, given a dataset path. Reproducibility includes pinned package versions.
- The report ends with a one-sentence "which would I pin" recommendation backed by the numbers.

## Stretch goals

- Add a **sixth backbone** that is a *mobile* option (MobileNetV3, EfficientNet-B0, MobileViT) and rerun; see what the accuracy / throughput trade-off looks like. This previews the mod-109 edge-deploy conversation.
- Add a **second augmentation configuration** (e.g., no mixup/cutmix) and measure the delta per backbone — the delta is bigger for ViTs than for ConvNets, which is one of the points of chapter 02.
- Add a **int8 PTQ pass** on one of the ConvNet rows using [`torchao`](https://github.com/pytorch/ao) or `torch.ao.quantization`; report the accuracy drop. Previews mod-109.
- Produce the Pareto frontier plot (throughput vs accuracy, color-coded by backbone family). This is the artefact you will ship into an architecture review.
