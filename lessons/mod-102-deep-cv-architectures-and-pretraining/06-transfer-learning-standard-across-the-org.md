# The Transfer-Learning Standard — The Artefact the Org Actually Uses

## Why this matters

A staff-altitude CV Engineer leaves behind an organisation-level artefact that shortens every downstream team's first week. The three previous chapters built the vocabulary and the templates; this chapter writes them into a **transfer-learning standard** — a short, versioned document that every CV-adjacent team in the org treats as the default. Deviations are allowed but must be peer-reviewed and recorded. The standard is how you get out of the loop of answering the same "which backbone?" question for every new project.

The standard is three things pinned together: the **backbone-per-task-family** default, the **pretraining-weights-per-backbone** default, and the **fine-tune-template-per-regime** default. Everything in the standard points at a `timm` tag, a `torchvision` weights enum, a Hugging Face Hub checkpoint, or a documented internal checkpoint. No hand-waving.

Exercise 05 asks you to write one for a scenario of your choice. This chapter is the template.

## The three sections of the standard

### Section 1 — default backbones per task family

```
TASK FAMILY                  DEFAULT BACKBONE               SURFACE-SENSITIVE OVERRIDES
──────────────────────────── ────────────────────────────── ─────────────────────────────────────
Classification (RGB)         ResNet-50                      Cloud quality: ConvNeXt-B
                                                            Mobile NPU: EfficientNetV2-S
                                                            Frozen-feature reuse: DINOv2 L/14

Detection (2D)               ConvNeXt-T backbone +          Cloud quality: Swin-B backbone +
                             anchor-free head                DETR-family head (mod-103)
                                                            Edge: YOLOv8 / v11 (Ultralytics)

Semantic segmentation        ConvNeXt-T + UperNet            Cloud quality: Swin-B + Mask2Former
                                                            Medical 3D: nnU-Net (mod-111)

Instance / panoptic seg      Swin-T + Mask2Former            Cloud quality: Swin-B + Mask2Former
                                                            Open-vocabulary: SAM / SAM 2 (mod-103)

Dense feature extraction     DINOv2 ViT-L/14 (frozen)        Edge: DINOv2 ViT-S/14 or ViT-B/14
                                                            Open-vocabulary: SigLIP (mod-105)

Depth estimation             Depth Anything V2 (DPT head    Metric depth: ZoeDepth / depth-anything
                             on DINOv2 features) — mod-104   metric variants (mod-104)

VLM image encoder            SigLIP (see mod-105)            CLIP ViT-L/14 as cross-check only

Open-vocabulary detection    Grounding DINO (mod-103)        OWL-ViT when zero-shot speed matters

Generative image backbone    Stable Diffusion XL / FLUX.1   See mod-106
                             (see mod-106)
```

Every row is a backbone + task-head pair. The "default" column is what a new project starts with; the "surface-sensitive overrides" column names the exceptions and when each applies. Deviation requires a one-pager defence (chapter 03's template) and a peer-review sign-off.

### Section 2 — default pretraining weights per backbone

Every backbone in Section 1 is paired with the exact pretraining weights the registry pins. Example rows from a representative standard:

```
BACKBONE                 PINNED WEIGHTS                              TAG / URL
──────────────────────── ─────────────────────────────────────────── ─────────────────────────────────
ResNet-50                timm A1 recipe, ImageNet-1k                 timm: resnet50.a1_in1k
                         torchvision IMAGENET1K_V2 (fallback)        torchvision: ResNet50_Weights.IMAGENET1K_V2

ConvNeXt-T               ImageNet-22k pretrained, 1k fine-tuned      timm: convnext_tiny.fb_in22k_ft_in1k
ConvNeXt-B               ImageNet-22k pretrained, 1k fine-tuned      timm: convnext_base.fb_in22k_ft_in1k
ConvNeXt V2-B            FCMAE + ImageNet-22k + 1k fine-tune         timm: convnextv2_base.fcmae_ft_in22k_in1k

EfficientNetV2-S         ImageNet-21k pretrained, 1k fine-tuned      timm: tf_efficientnetv2_s.in21k_ft_in1k

Swin-B                   ImageNet-22k pretrained                     timm: swin_base_patch4_window7_224.ms_in22k

ViT-L/14 (DINOv2)        DINOv2 LVD-142M SSL (frozen or fine-tune)   timm: vit_large_patch14_dinov2.lvd142m
                                                                     HF: facebook/dinov2-large
ViT-B/14 (DINOv2)                                                    timm: vit_base_patch14_dinov2.lvd142m
ViT-S/14 (DINOv2)                                                    timm: vit_small_patch14_dinov2.lvd142m

MAE ViT-L/16             MAE pretrained ImageNet-1k, 1k fine-tuned   timm: vit_large_patch16_224.mae

SigLIP ViT-L/16          SigLIP WebLI                                HF: google/siglip-large-patch16-384
                                                                     (see mod-105)
```

Every row names the *exact* tag the registry serves. New projects consuming a backbone call the registry — they do not pick a tag themselves. This is how you keep reproducibility across teams at scale.

**When to pretrain your own.** Three conditions, all must be true:

1. The downstream corpus is covered badly by the open pretraining data (medical slides, satellite imagery, specialised industrial domains).
2. The downstream data budget to pretrain ≥ 1M images in-domain.
3. The business value of the uplift ≥ the pretraining compute cost (typically 1-10k GPU-hours for a domain MAE; 10-100k for a domain DINOv2).

If any condition fails, pin the open weights. Otherwise hand a pretraining job to `training-pipeline-engineer` via chapter 07's contract.

### Section 3 — default fine-tune template per regime

The three fine-tune regimes the standard covers, each with a pinned template (chapter 05 writes them):

```
REGIME                           TEMPLATE                                   VARIES PER TASK
────────────────────────────── ───────────────────────────────────── ────────────────────────────
Classification fine-tune        timm_imagenet_ft_v1.yaml                   epochs, batch, aug magnitude
(ResNet / ConvNeXt)             (AdamW lr 1e-3, cosine, mixup, cutmix,
                                EMA, stochastic depth 0.1, 90 epochs)

ViT fine-tune (DINOv2 / MAE     vit_llrd_ft_v1.yaml                        epochs, LLRD γ, drop_path
/ DeiT)                         (AdamW lr 1e-4, cosine, LLRD 0.75,
                                mixup, cutmix, EMA, 50 epochs)

Dense-task fine-tune            mmdet_1x_v1.py / mmseg_160k_v1.py          schedule 1× / 3×, backbone LR ratio
(detection / segmentation)      (backbone LR 1e-5, head LR 1e-4,
                                COCO 1× / 3× schedule, multi-scale)
```

Template files live in a shared training-config repo. Fine-tune jobs reference them by version tag. Non-standard configs require a peer-reviewed delta.

## Governance — how the standard gets enforced

The standard is only useful if the organisation uses it. Four lightweight mechanisms:

1. **Registry enforcement.** The model registry (W&B / MLflow / in-house) rejects uploads whose starting weights are not on the pinned list, unless the job is tagged as an "experiment" or includes a peer-reviewed deviation record.
2. **Training-job contract (chapter 07).** Every production-run training job has a required "backbone weights" and "fine-tune template version" field. The training platform refuses to run a job without them.
3. **Quarterly refresh cadence.** The standard has a version number and a documented refresh schedule (quarterly is typical). When a new paper or weight set credibly overtakes an incumbent, the refresh-cycle proposal process updates the row.
4. **Review gates.** Every launch review and every mod-108 evaluation report pulls the standard version used. Deviations surface automatically.

## Known failure modes of the standard

- **Over-pinning.** If the standard says "always ResNet-50" without surface overrides, teams either violate the standard quietly or ship suboptimal models. Keep the "surface-sensitive overrides" column visible.
- **Stale weights.** DINOv2 in late 2023 was the right default; a successor two years later might not be. Treat the standard as versioned. The paper-reading cadence (chapter 07 of mod-101) feeds the refresh.
- **Over-scoping.** The standard covers the common cases. Edge research, VLMs, 3D, generative — each has its own module and its own sub-standard. Do not cram them all into one document.
- **Hidden bespoke pretraining.** Teams that pretrain on in-house data without routing through `training-pipeline-engineer` produce weights the registry does not know about, which breaks reproducibility for anyone downstream. The registry-enforcement rule above exists to catch this.

## Example: a transfer-learning standard one-pager

```
=================================================================
  CV TRANSFER-LEARNING STANDARD — v2026.1
=================================================================

Owner:       CV Platform
Reviewers:   staff-ml-engineer (co-sign), senior-agentic-ai-engineer (VLM row)
Refreshed:   Quarterly. Last refresh: 2026-Q4. Next: 2027-Q1.

1. DEFAULT BACKBONES (Section 1 table) — see internal registry.

2. PINNED PRETRAINING WEIGHTS — see internal registry.

3. FINE-TUNE TEMPLATES — see training-config repo tags.

4. HOW TO DEVIATE
   - File a one-page defence (template: mod-102 chapter 03).
   - Attach a comparison run on the task's standard eval slice.
   - Route to CV Platform for peer review.
   - If approved: deviation is recorded in registry metadata and
     the launch review packet.

5. WHEN TO PRETRAIN YOUR OWN
   - Three-condition test: domain gap, 1M+ images, compute budget.
   - Route pretraining via training-pipeline-engineer job contract.
   - Pretrained weights get registered under the same naming scheme
     as the open weights.

6. OUT OF SCOPE
   - VLM post-training: see fine-tuning-engineer standard.
   - Diffusion post-training: see fine-tuning-engineer standard.
   - 3D / NeRF / Gaussian Splatting: see mod-104 standard.

=================================================================
```

Exercise 05 asks you to write this one-pager for a chosen organisational scenario. Ship it in two pages maximum.

## Peer coordination

- `staff-ml-engineer` (peer, L40) co-signs when the standard crosses CV / generalist ML boundaries (e.g., the training-template conventions should match generalist ML's conventions).
- `training-pipeline-engineer` (peer, L25) owns the platform the templates run on; the standard pins recipe + checkpoint, the platform owns the execution — chapter 07's contract pins the handoff.
- `fine-tuning-engineer` (peer, L30) owns the VLM / diffusion transfer-learning standard, which the CV standard references rather than duplicates.
- `ai-eval-engineer` + `model-evaluation-engineer` (peer, L30) are the gatekeepers for the eval slices that deviations must attach to.

## Summary

- The transfer-learning standard is the organisation-level artefact: default backbone per task, pinned weights per backbone, default fine-tune template per regime.
- It names `timm` tags / `torchvision` weight enums / HF checkpoints — no hand-waving.
- Enforcement is through the registry, the training-job contract, a quarterly refresh cadence, and launch-review gates.
- Deviations are allowed with a one-pager defence and a peer review; they do not happen silently.
- VLM, diffusion, and 3D standards live in their own modules and their own owners; the CV standard references them.
- Exercise 05 produces a one-page standard for a scenario of your choice.
