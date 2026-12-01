# Transformer Backbone Families at Production Depth — ViT, DeiT, Swin, MaxViT

## Why this matters

Vision transformers won the modelling conversation in 2020–2023 but have never fully won the production conversation. The reasons are concrete: no convolutional inductive bias means ViTs need more data or much better pretraining; fixed patch grids make multi-scale dense prediction awkward; global self-attention is quadratic in token count, which breaks at 1024² input. Every transformer family in this chapter exists to answer one or more of those failures.

A staff-altitude CV Engineer owns which transformer the team ships, which it reads but does not ship, and which it waits one more conference cycle on. This chapter walks the four that matter: **ViT** (the baseline every other paper references), **DeiT** (how to train a ViT without 300M images), **Swin / SwinV2** (hierarchical windowed attention — the production-usable transformer for dense tasks), and **MaxViT** (the modern hybrid that keeps the window + convolution + global block in one stem). The goal is not to know these in isolation — it is to defend the choice between them and a CNN from chapter 01.

## ViT — *An Image Is Worth 16x16 Words* (Dosovitskiy et al., ICLR 2021)

[The ViT paper](https://arxiv.org/abs/2010.11929) made a single structural claim: with enough pretraining data, a plain Transformer encoder applied to image patches (16×16 pixels linearly projected to tokens) matches or beats convolutional networks on ImageNet. The architecture is minimal:

```
image (N, 3, 224, 224)
  → split into 14×14 patches of 16×16
  → linear-project each patch to a D-dim token    → (N, 196, D)
  → prepend learnable [CLS] token                 → (N, 197, D)
  → add learned 1-D positional embedding
  → L × standard Transformer encoder blocks
  → LayerNorm + classifier head on the [CLS] token
```

Three things to internalise:

1. **Pretraining data is the lever.** ViT-B/16 at scratch on ImageNet-1k underperforms a ResNet-50 (~77% vs ~76% top-1, but with much higher compute). On JFT-300M pretraining it beats every CNN of its era. The paper is explicitly about scaling pretraining, not about architecture.
2. **No hierarchy.** Every layer operates at the same (14×14 or 16×16) resolution. For classification this is fine. For dense prediction (detection / segmentation) it is a problem the next three papers solve.
3. **Self-attention is global, quadratic in tokens.** Doubling input resolution is 4× tokens and 16× attention FLOPs. ViT-B/16 at 384² is tractable; at 1024² (typical for detection) it is not without additional tricks.

Variants that live in production repos today:

- **ViT-B/16, ViT-L/14, ViT-H/14** at various patch sizes (smaller patch → more tokens → more compute, better accuracy).
- **[DINOv2](https://arxiv.org/abs/2304.07193) ViTs** (ViT-S/14, ViT-B/14, ViT-L/14, ViT-g/14) — the default *feature-extractor* checkpoint for most downstream CV tasks today. The backbone is a ViT; the pretraining is where the value is. Deep treatment in chapter 03.
- **[SigLIP / SigLIP 2](https://arxiv.org/abs/2303.15343) ViTs** — image encoders in VLM stacks. Covered in [`mod-105`](../mod-105-vision-language-and-multimodal-models/).

Read the original ViT paper once, then move on. The architecture is 50 lines of PyTorch; the content is in the pretraining.

## DeiT — ViT Without the Data Moat (Touvron et al., ICML 2021)

[*Training data-efficient image transformers & distillation through attention*](https://arxiv.org/abs/2012.12877) answered "can we train a ViT on ImageNet-1k only?" with **yes, if you add distillation and a strong augmentation recipe.** DeiT's contribution is two-fold:

1. **The DeiT training recipe** — RandAugment, Mixup, CutMix, stochastic depth, EMA, cosine LR with warmup, label smoothing. This is the recipe `timm`'s `A1` / `A2` / `A3` recipes descend from.
2. **A distillation token** — a second learnable token (alongside `[CLS]`) that attends to the sequence and is supervised by a CNN teacher (typically RegNetY). The two heads vote at inference.

Why this matters for the staff-level call:

- When you cannot pretrain on 100M+ images, DeiT's recipe makes a ViT trainable from ImageNet-1k scratch. Most organisations without their own JFT-scale corpus live in exactly this regime.
- The distillation-from-a-CNN-teacher trick appears again in DINO, DINOv2, and the MAE + distillation follow-ups. Understanding it once pays compound interest.

Variants: DeiT-Ti / S / B at 16-pixel patches, 224² and 384² resolutions. For production, DeiT-S distilled is a credible ViT-small checkpoint when the budget is tight.

## Swin and SwinV2 — Hierarchical Windowed Attention

### Swin Transformer (Liu et al., ICCV 2021 — best paper)

[The Swin paper](https://arxiv.org/abs/2103.14030) fixed the two production problems with ViT:

- **Hierarchy via patch merging.** Swin produces feature maps at strides 4, 8, 16, 32 — the same hierarchy an FPN consumes — by merging 2×2 patches between stages. Detection and segmentation heads plug straight in.
- **Windowed self-attention.** Attention is computed within small non-overlapping windows (default 7×7 or 8×8). Compute is linear in image size, not quadratic.
- **Shifted windows.** Alternating layers shift the window partition by half a window. Information crosses window boundaries without reintroducing global attention. The shifted-window scheme is the paper's central contribution.

Swin-T / S / B / L are the four production-ready sizes. Most detection / segmentation SOTAs between 2021 and 2023 use a Swin backbone (e.g., Mask2Former's default; DINO-DETR; many OpenMMLab leaderboard entries). See [`mod-103`](../mod-103-detection-segmentation-tracking-production/).

### Swin Transformer V2 (Liu et al., CVPR 2022)

[SwinV2](https://arxiv.org/abs/2111.09883) addressed three scaling issues:

- **Post-norm with scaled-cosine attention** — stabilises training at ~3B parameters.
- **Log-spaced continuous position bias** — lets a model trained at 192² transfer to 1024² inputs. This is a production-important property: train at a moderate resolution, serve at a high one.
- **Self-supervised pretraining at scale** (SimMIM — covered in chapter 04).

Default production stance: Swin-T / S for edge-adjacent dense prediction, Swin-B / L for cloud dense prediction, SwinV2 when fine-tune resolution differs materially from pretraining resolution.

Read the Swin paper once (worth it — the shifted-window figure is one of the clearest in the literature); read SwinV2 only if you will train at scale or serve at varying resolutions.

## MaxViT — Hybrid Multi-Axis Attention (Tu et al., ECCV 2022)

[MaxViT](https://arxiv.org/abs/2204.01697) stacks three blocks per stage:

- **MBConv block** (same as EfficientNet) for local convolutional inductive bias.
- **Block attention** — attention within non-overlapping windows (local global attention).
- **Grid attention** — attention across a dilated grid of tokens (global sparse attention).

This hybrid captures convolution's inductive bias, Swin-style local attention, and global context in each stage. MaxViT-T / S / B / L and the follow-up [CoAtNet](https://arxiv.org/abs/2106.04803) (same team, slightly earlier) occupy a strong point on the accuracy / FLOPs curve for ImageNet, detection, and segmentation.

Where this matters in production:

- When the surface is cloud GPU and the product tolerates a MaxViT's higher compute, MaxViT-S/B is a credible ceiling model for classification and detection.
- When the surface is mobile, MaxViT is usually too heavy; use EfficientNetV2 or a Swin-T derivative instead.

## The transformer decision tree

```
Task shape = ?
│
├── Image classification, cloud/datacenter, large pretraining budget
│     → ViT-B/16 or ViT-L/14, DINOv2-initialised (chapter 03)
│
├── Image classification, ImageNet-only data budget
│     → DeiT-S / DeiT-B for ViT shape
│     → or revert to ConvNeXt-T / S (chapter 01) — often simpler
│
├── Dense prediction (detection / segmentation), cloud
│     → Swin-B / L backbone + task head (mod-103)
│     → MaxViT-S / B when accuracy ceiling justifies the FLOPs
│
├── Dense prediction, edge GPU (Jetson Orin, L4)
│     → Swin-T / ConvNeXt-T (chapter 01) — benchmark both, decide by latency table
│
├── Mobile NPU
│     → *Not a plain ViT.* MobileViT-S / MobileViTv2, EfficientFormer, FastViT, or
│       EfficientNetV2-S — see mod-109 for the compression + deploy depth
│
└── Feature extractor for "everything downstream"
      → DINOv2 ViT-L/14 or ViT-g/14, frozen, probe-tuned per task (chapter 03)
```

The tree is not a replacement for the paper-reading tax. It is a cheat-sheet for architecture review — it tells you where to start the conversation, not where to end it.

## Why "just use the latest" is wrong

ViT-H/14 may be SOTA on a specific benchmark. That does not make it the production answer. A staff-altitude call weighs:

- **Export + deploy maturity.** Can your inference stack run this model at target latency on target hardware, int8-quantized, with CI coverage? Swin runs in TensorRT with care; MaxViT has fewer production references. ConvNeXt is boring; boring is a feature.
- **Fine-tuning data regime.** Under ~5k images, a ConvNeXt or ResNet usually beats a ViT. Between 5k–100k, DINOv2-frozen-feature-extractor often wins both. Over 100k, the ViT story gets stronger.
- **Peer coordination cost.** If `ai-infra-performance` (peer, L30 — see chapter 07) has to write a custom TensorRT plugin for your attention variant, you have committed their quarter. Confirm that cost before, not after.
- **Known failure modes.** ViTs are more fragile under distribution shift at small-training-set regimes; this shows up in [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety/) robustness audits.

Chapter 03 pins the choice-by-surface explicitly; this chapter is the vocabulary.

## Reading these papers at engineer depth

| Paper | Read for | Time |
|---|---|---|
| [Dosovitskiy et al. — ViT (ICLR 2021)](https://arxiv.org/abs/2010.11929) | Patchify + CLS + positional embedding; data-scale ablation (Table 2) | 60-90 min |
| [Touvron et al. — DeiT (ICML 2021)](https://arxiv.org/abs/2012.12877) | Distillation token; the recipe (Table 9) | 45-60 min |
| [Liu et al. — Swin (ICCV 2021)](https://arxiv.org/abs/2103.14030) | Patch merging; shifted windows (Figure 2); hierarchical feature maps | 60-90 min |
| [Liu et al. — SwinV2 (CVPR 2022)](https://arxiv.org/abs/2111.09883) | Post-norm cosine attention; log-space position bias | 30-45 min (optional) |
| [Tu et al. — MaxViT (ECCV 2022)](https://arxiv.org/abs/2204.01697) | Block/grid attention stems (Figure 2) | 45-60 min (optional) |

## Reference implementations

```python
# ViT and Swin from torchvision — the production-pinned path
import torchvision.models as tv

m_vit = tv.vit_b_16(weights=tv.ViT_B_16_Weights.IMAGENET1K_SWAG_E2E_V1)
m_swin = tv.swin_v2_b(weights=tv.Swin_V2_B_Weights.IMAGENET1K_V1)

# timm — breadth (DeiT, MaxViT, Swin variants, DINOv2 weights)
import timm
m_deit = timm.create_model("deit_base_distilled_patch16_224", pretrained=True)
m_maxvit = timm.create_model("maxvit_small_tf_224.in1k", pretrained=True)
m_dinov2 = timm.create_model("vit_large_patch14_dinov2.lvd142m", pretrained=True, num_classes=0)
```

The `timm` naming convention is `<arch>.<pretrain-tag>` — knowing which `.<pretrain-tag>` is which recipe is part of the fluency this module builds. [`timm` results tables](https://github.com/huggingface/pytorch-image-models/tree/main/results) are the canonical cross-reference.

## Summary

- ViT is the baseline reference; nobody ships plain ViT-B/16 untouched — they ship a DINOv2-pretrained ViT, a DeiT-distilled ViT, or a SigLIP ViT inside a VLM.
- DeiT's recipe made ViTs trainable on ImageNet-1k alone; the recipe lives on in `timm`.
- Swin / SwinV2 is the production-usable transformer for dense prediction — hierarchical, linear-cost attention, task heads plug in.
- MaxViT is the hybrid that often wins the accuracy ceiling on cloud GPUs.
- The choice between transformer and CNN is a surface-and-data decision, not an aesthetic one. Chapter 03 pins it down.
