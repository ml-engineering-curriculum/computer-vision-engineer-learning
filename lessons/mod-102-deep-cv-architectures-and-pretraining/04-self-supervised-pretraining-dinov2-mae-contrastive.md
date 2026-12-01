# Self-Supervised Pretraining — DINOv2, MAE, and the Contrastive Family

## Why this matters

Supervised ImageNet-1k pretraining underwrites most CV systems in production today, but the ceiling is visible. The last five years of vision research pushed the pretraining signal from "labels on 1.3M curated images" to "self-supervision on 100M+ loosely-filtered images." The resulting foundation-model checkpoints — DINOv2 above all — now beat supervised pretraining on most downstream CV benchmarks *and* are the feature extractor of choice for downstream tasks the team does not yet know it will have.

A staff-altitude CV Engineer owns the self-supervised pretraining plan: which paradigm the team adopts, which checkpoints the registry pins, whether the team pretrains its own or takes an open checkpoint, and what the fine-tune contract to downstream task heads looks like. This chapter walks the three paradigms you must know — **masked image modelling** (MAE / SimMIM / ConvNeXt V2 FCMAE), **contrastive / self-distillation** (SimCLR, MoCo, BYOL, DINO, DINOv2), and the hybrid approach DINOv2 actually uses — and names the current default.

## The three paradigms

| Family | Signal | Canonical paper | Representative checkpoints |
|---|---|---|---|
| **Masked image modelling** | Reconstruct masked image tokens from visible ones | [MAE](https://arxiv.org/abs/2111.06377) (He et al., CVPR 2022); [SimMIM](https://arxiv.org/abs/2111.09886) (Xie et al., CVPR 2022); [ConvNeXt V2 FCMAE](https://arxiv.org/abs/2301.00808) | MAE ViT-L/16, ViT-H/14; ConvNeXt V2 (all sizes) |
| **Contrastive / self-distillation** | Two views of the same image agree; two views of different images disagree | [SimCLR](https://arxiv.org/abs/2002.05709), [MoCo v3](https://arxiv.org/abs/2104.02057), [BYOL](https://arxiv.org/abs/2006.07733), [DINO](https://arxiv.org/abs/2104.14294) | SimCLR ResNet-50; MoCo v3 ViT-B; DINO ViT-B/16 |
| **Hybrid self-distillation + MIM + curated data** | Student-teacher self-distillation, iBOT masked-token loss, curated-at-scale data | [DINOv2](https://arxiv.org/abs/2304.07193) (Oquab et al., Meta FAIR, 2023); [iBOT](https://arxiv.org/abs/2111.07832) | **DINOv2 ViT-S/14, B/14, L/14, g/14** |

## DINOv2 — the current default feature extractor

[DINOv2](https://arxiv.org/abs/2304.07193) is, as of this module's reading, the default self-supervised feature extractor for most downstream CV tasks across industry. Why:

1. **Dense + global features.** DINOv2 features work frozen for classification, segmentation, depth, retrieval, correspondence, and open-vocabulary recognition. One backbone, many downstream heads. The paper demonstrates competitive numbers on all of these with the backbone *frozen* and only a light task head trained.
2. **Transfer without labels.** A downstream team with 1k–50k labels per task, no interest in running a 1000-GPU pretraining job, can take the released DINOv2 checkpoint, freeze it, fit a linear / MLP / DPT head, and ship. This is the "turn backbone decision into a non-decision" story.
3. **Scale that an organisation can consume.** DINOv2 released ViT-S/14, ViT-B/14, ViT-L/14, and ViT-g/14 checkpoints. The S/14 variant runs at edge-GPU latency; L/14 is the production sweet spot on cloud.
4. **Open weights, open code.** [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2) ships weights, inference code, downstream probes, and training code. `timm` pulls the weights ([`vit_*_patch14_dinov2.lvd142m`](https://github.com/huggingface/pytorch-image-models)). `transformers` ships [`AutoModel.from_pretrained("facebook/dinov2-base")`](https://huggingface.co/docs/transformers/model_doc/dinov2).

The method inside DINOv2 stacks three ideas:

- **Student-teacher self-distillation** (from [DINO](https://arxiv.org/abs/2104.14294)) — two random crops of the same image feed a student + EMA-teacher ViT; the student matches the teacher's output distribution via cross-entropy.
- **Masked image modelling** (from [iBOT](https://arxiv.org/abs/2111.07832)) — part of the student's patches are masked; the student predicts the teacher's embedding for the masked patches as well as the global DINO head.
- **Curated-at-scale data** — a 142M-image curated dataset ("LVD-142M") built by retrieval-based deduplication against a reference set of curated datasets. The data-curation pipeline, not just the loss, is the paper's contribution.

The practical consequence: **do not pretrain your own general-purpose feature extractor** unless you have a domain corpus the open DINOv2 cannot see (medical slides, satellite tiles, specialised industrial imagery) or a scale budget that competes with FAIR's. For most organisations the correct default is "pin the open DINOv2 L/14 checkpoint in the registry; fine-tune downstream heads."

```python
# DINOv2 L/14 as a frozen feature extractor (via timm)
import timm
import torch

backbone = timm.create_model(
    "vit_large_patch14_dinov2.lvd142m",
    pretrained=True,
    num_classes=0,                 # headless — returns features
    img_size=518,                  # DINOv2 default; 14×37=518
)
backbone.eval()
for p in backbone.parameters():
    p.requires_grad = False

with torch.no_grad():
    features = backbone.forward_features(images)   # (N, 1+H*W/196, D)
    cls_token = features[:, 0]                     # (N, D) — classification head
    patch_tokens = features[:, 1:]                 # (N, H*W/196, D) — dense heads
```

## MAE — masked image modelling for ViTs

[Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377) (He et al., CVPR 2022) introduced the asymmetric encoder-decoder MAE recipe:

1. Split the image into patches; mask 75% of them at random.
2. Encode only the visible 25% with a full ViT encoder.
3. Decode the full set (visible tokens + learned mask tokens) with a small decoder; reconstruct the raw pixels for masked patches.
4. Discard the decoder after pretraining; the encoder is the backbone.

Why MAE matters even when DINOv2 is the default:

- **Domain-specific pretraining.** When you have a corpus the open DINOv2 cannot see (confidential, specialised), MAE is a cheaper recipe to run than DINOv2 — no student-teacher, no multi-view crops, straightforward reconstruction loss.
- **ConvNeXt V2 FCMAE.** [ConvNeXt V2](https://arxiv.org/abs/2301.00808) adapted MAE to a fully-convolutional architecture — proof that masked image modelling is not transformer-only. Shipping a ConvNeXt V2 backbone with FCMAE pretraining is the credible CNN alternative to a DINOv2 ViT.
- **Fine-tuning dominance.** MAE-pretrained ViTs often fine-tune better than contrastive-pretrained ones on dense tasks (detection, segmentation) at matched parameter count.

Known limits: masked image modelling does less well on retrieval / nearest-neighbour tasks than contrastive methods, because it is not trained to produce a globally-discriminative CLS token. Use MAE when you will fine-tune. Use DINOv2 when you want to also use the backbone frozen.

## The contrastive family — what to know, what to skip

The contrastive paradigm underwrote every published SSL result from 2019 through 2021. The main entries:

- **[SimCLR](https://arxiv.org/abs/2002.05709)** (Chen et al., ICML 2020) — the first contrastive recipe to match supervised pretraining. Two augmented views, a projection head, InfoNCE loss, very large batches.
- **[MoCo / MoCo v2 / MoCo v3](https://arxiv.org/abs/2003.04297)** (He et al.) — a momentum-encoder queue of negatives; works at smaller batch than SimCLR.
- **[BYOL](https://arxiv.org/abs/2006.07733)** (Grill et al., NeurIPS 2020) — predict a target network's output; no negatives needed.
- **[SimSiam](https://arxiv.org/abs/2011.10566)** (Chen & He, CVPR 2021) — stop-gradient trick, no momentum.

What a staff-altitude read gets out of this family:

- **Legacy / conceptual grounding** — DINO, DINOv2, and iBOT inherit the dual-view structure and negative-free loss shapes from BYOL / DINO.
- **Resource-constrained pretraining** — if you cannot afford DINOv2-class compute and MAE is not a fit, MoCo v3 remains a defensible recipe for domain-specific ResNet / ViT pretraining.
- **Benchmarks for your own SSL** — if you pretrain in a domain where no SSL baseline exists, SimCLR and BYOL are the papers reviewers will expect you to cite and match.

Most organisations will not train a new SimCLR / MoCo / BYOL run from scratch. Read the papers once; use `timm` or `lightly-ai/lightly` if you need to reproduce one.

## Deciding which paradigm to adopt

```
What's the goal?
│
├── General-purpose feature extractor, frozen, many downstream heads
│     → DINOv2 (open checkpoint, pinned in registry) — DEFAULT
│
├── Fine-tune a backbone end-to-end on a downstream task
│     → DINOv2 or MAE-initialised backbone; both beat supervised init
│       on most dense tasks when fine-tune data is non-trivial
│
├── Pretrain on your own domain corpus (medical, satellite, industrial)
│     → MAE (ViT) or ConvNeXt V2 FCMAE (CNN); hand off the
│       distributed-training job to training-pipeline-engineer (chapter 07)
│     → If frozen-feature-reuse matters later, consider DINOv2 recipe
│       but budget +3-5× the compute
│
├── Research-grade benchmark on an unusual data regime
│     → MoCo v3 / BYOL / SimCLR as controls; DINOv2 as the ceiling
│
└── Zero-shot vision-language retrieval / open-vocabulary
      → Not this module. Covered in mod-105 (CLIP / SigLIP).
```

## The transfer-learning standard (previewed here, pinned in chapter 06)

A staff-altitude CV Engineer authors a transfer-learning standard across the org. The three decisions the standard pins:

1. **Default pretraining weights per backbone.** "The organisation standardises on `vit_large_patch14_dinov2.lvd142m` for ViT-L use; `convnext_base.fb_in22k_ft_in1k` for ConvNeXt-B use; `resnet50.a1_in1k` (timm A1 recipe) for ResNet-50 use. Alternatives require a peer review."
2. **Default fine-tune recipe per task family.** See chapter 05.
3. **When to pretrain your own** — a cost + data-coverage test every proposal must pass.

Chapter 06 writes the full standard. Exercise 05 asks you to do the same for a chosen organisation.

## Reading these papers at engineer depth

| Paper | Read for | Time |
|---|---|---|
| [He et al. — MAE (CVPR 2022)](https://arxiv.org/abs/2111.06377) | Asymmetric encoder-decoder; mask ratio ablation (Fig. 5); fine-tune vs linear probe | 60-90 min |
| [Oquab et al. — DINOv2 (2023)](https://arxiv.org/abs/2304.07193) | Data curation pipeline (§3); loss composition; frozen-feature downstream numbers | 90-120 min |
| [Caron et al. — DINO (ICCV 2021)](https://arxiv.org/abs/2104.14294) | Student-teacher setup; EMA teacher; the figure-1 attention-map illustration | 45-60 min |
| [Woo et al. — ConvNeXt V2 (CVPR 2023)](https://arxiv.org/abs/2301.00808) | FCMAE recipe; GRN motivation | 30-45 min |
| [Chen et al. — SimCLR (ICML 2020)](https://arxiv.org/abs/2002.05709) | InfoNCE; the augmentation-matters ablation (Figure 5) | 45-60 min (optional) |
| [Zhou et al. — iBOT (ICLR 2022)](https://arxiv.org/abs/2111.07832) | Masked-token self-distillation; combined objective | 30-45 min (optional) |

## Peer coordination for SSL at scale

Pretraining DINOv2-class checkpoints is a distributed-training job that *belongs to the peer*:

- **`training-pipeline-engineer` (peer, L25)** owns the FSDP / DeepSpeed / TorchTitan platform the job runs on. Chapter 07 writes the handoff contract. The CV Engineer's input is the model, the data, the recipe, the eval target, the budget; the platform engineer picks the sharding strategy, the activation checkpointing, the gradient-accumulation schedule, the fault-recovery policy, and the compute reservation.
- **`ai-infra-performance` (peer, L30)** owns the fused-kernel / compiler path if the pretraining job depends on one. For DINOv2 ViT-L/14 that is typically off-the-shelf PyTorch 2 compile + FlashAttention; for a larger ViT-H/14 or ViT-g/14 run on specific hardware, peer involvement is likely.

The CV Engineer does not write those systems. They hand them a well-specified training-job contract (chapter 07) and consume the result.

## Summary

- Self-supervised pretraining is now the pretraining default; supervised ImageNet pretraining is the fallback.
- DINOv2 is the current default general-purpose feature extractor; pin the open ViT-L/14 checkpoint in the registry and build downstream heads on top of it.
- MAE (and ConvNeXt V2 FCMAE) is the recipe for domain-specific pretraining the team runs itself.
- The contrastive family (SimCLR / MoCo / BYOL / DINO) is the conceptual backbone of modern SSL; most organisations will not run one from scratch today.
- The staff-altitude call is the pretraining *standard* — which checkpoints the org pins, which it pretrains, which it never retrains. Chapter 06 writes it.
- Peer coordination: distributed pretraining platform to `training-pipeline-engineer`; kernels / compiler to `ai-infra-performance`. Chapter 07 writes those contracts.
