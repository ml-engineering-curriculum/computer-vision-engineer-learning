# mod-102 — Deep CV Architectures and Pretraining at Production Scale

**Estimated effort:** 18 hours.

**Scope:** Compares CNN (ResNet, EfficientNet / EfficientNetV2, ConvNeXt / ConvNeXt V2) and transformer (ViT, DeiT, Swin / SwinV2, MaxViT) backbones at production depth; defends the staff-level backbone choice per deployment surface (data-center, Jetson / edge GPU, Snapdragon / Apple NPU, browser). Authors the self-supervised pretraining plan (DINOv2 as the current default feature extractor, MAE for domain-specific pretraining, SimCLR / MoCo / BYOL for conceptual grounding) and the fine-tune recipes that go from a pretrained backbone to a shipped downstream task. Defines the **transfer-learning standard** every team in the organisation starts from and routes the distributed-training platform work to `training-pipeline-engineer` (peer, L25) and the kernel / fused-op depth to `ai-infra-performance` (peer, L30). Uses `timm`, PyTorch Vision, and Hugging Face Transformers as the shipping reference libraries.

**Peer / dependent modules.**

- [`mod-101`](../mod-101-cv-role-and-perception-stack-architecture) — perception-stack overview; this module fills block [4] (backbone + task heads).
- [`mod-103`](../mod-103-detection-segmentation-tracking-production) — detection / segmentation / tracking heads that sit on top of these backbones.
- [`mod-104`](../mod-104-3d-vision-nerf-and-gaussian-splatting) — 3D, NeRF, Gaussian Splatting.
- [`mod-105`](../mod-105-vision-language-and-multimodal-models) — VLMs; consumes SigLIP / DINOv2 encoders.
- [`mod-106`](../mod-106-generative-vision-and-diffusion) — diffusion models.
- [`mod-107`](../mod-107-cv-data-engineering-and-synthetic-data) — the data side of the fine-tune and the SSL pretraining.
- [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety) — evaluation and robustness that gate every launched backbone.
- [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment) — compression and export of the backbones for edge deployment.

## Learning objectives

- Compare CNN families (ResNet, EfficientNet / EfficientNetV2, ConvNeXt / ConvNeXt V2) and transformer families (ViT, DeiT, Swin / SwinV2, MaxViT) as production backbones and defend the staff-level choice per deployment surface (data-center, Jetson / edge GPU, Snapdragon / Apple NPU, browser).
- Read the canonical papers at engineer depth — ResNet, EfficientNet, ConvNeXt, ViT, Swin — and use `timm` and PyTorch Vision as the reference implementations the team ships against.
- Author a self-supervised pretraining plan — DINOv2 as the feature extractor of choice for most downstream CV tasks, MAE for masked-image-modelling on in-domain corpora, SimCLR / MoCo / BYOL as the conceptual backbone of modern SSL — and the fine-tune recipe from a pretrained backbone to a downstream task.
- Defend the transfer-learning standard across the organisation — which backbone is the default per task family, which pretraining weights the registry pins, which fine-tune hyperparameter template every team uses.
- Coordinate with `training-pipeline-engineer` (peer, L25) on the distributed-training platform (FSDP / DeepSpeed / TorchTitan) this training runs on, and with `ai-infra-performance` (peer, L30) on the kernel / fused-op depth that stays in that peer's hands.

## Chapters

1. [`01-cnn-backbone-families-at-production-depth.md`](01-cnn-backbone-families-at-production-depth.md) — ResNet, EfficientNet / EfficientNetV2, ConvNeXt / ConvNeXt V2 and when each still earns its slot.
2. [`02-transformer-backbone-families-at-production-depth.md`](02-transformer-backbone-families-at-production-depth.md) — ViT, DeiT, Swin / SwinV2, MaxViT; where transformers do and do not fit production.
3. [`03-backbone-choice-per-deployment-surface.md`](03-backbone-choice-per-deployment-surface.md) — the surface-specific decision tree; the one-pager defence template.
4. [`04-self-supervised-pretraining-dinov2-mae-contrastive.md`](04-self-supervised-pretraining-dinov2-mae-contrastive.md) — DINOv2 (the current default), MAE / ConvNeXt V2 FCMAE, and the contrastive family (SimCLR / MoCo / BYOL / DINO).
5. [`05-fine-tune-recipes-from-pretrained-backbone.md`](05-fine-tune-recipes-from-pretrained-backbone.md) — freeze → probe → partial → full-fine-tune; ViT vs CNN recipes; LLRD; augmentation; checkpointing.
6. [`06-transfer-learning-standard-across-the-org.md`](06-transfer-learning-standard-across-the-org.md) — the organisation-level standard: default backbones, pinned pretraining weights, default fine-tune templates, governance, refresh cadence.
7. [`07-peer-coordination-training-platform-and-kernels.md`](07-peer-coordination-training-platform-and-kernels.md) — the training-job contract to `training-pipeline-engineer` and the kernel-depth handoff to `ai-infra-performance`.

## Exercises

Prompts in [`exercises/`](exercises/). Solutions are not in this repo — they live in the paired [`computer-vision-engineer-solutions`](https://github.com/ml-engineering-curriculum/computer-vision-engineer-solutions) repo, generated separately.

- [`exercise-01-cnn-vs-vit-backbone-choice-drill.md`](exercises/exercise-01-cnn-vs-vit-backbone-choice-drill.md) — write the one-pager defended backbone choice for a concrete surface + task.
- [`exercise-02-timm-and-torchvision-backbone-sweep.md`](exercises/exercise-02-timm-and-torchvision-backbone-sweep.md) — build a swappable backbone-sweep harness; run five backbones; produce the comparison report.
- [`exercise-03-dinov2-feature-extractor-fine-tune.md`](exercises/exercise-03-dinov2-feature-extractor-fine-tune.md) — fine-tune DINOv2 frozen features for classification + segmentation; compare to end-to-end fine-tune.
- [`exercise-04-mae-pretraining-on-a-small-domain-corpus.md`](exercises/exercise-04-mae-pretraining-on-a-small-domain-corpus.md) — pretrain a small MAE on an out-of-distribution corpus; compare the resulting backbone to ImageNet-supervised init and DINOv2 init.
- [`exercise-05-transfer-learning-standard-authoring.md`](exercises/exercise-05-transfer-learning-standard-authoring.md) — author the organisation-wide transfer-learning standard for a chosen scenario.
- [`exercise-06-training-job-contract-to-training-pipeline-engineer.md`](exercises/exercise-06-training-job-contract-to-training-pipeline-engineer.md) — write the training-job contract YAML + companion memo the peer could submit without a clarifying question.

## Labs and quizzes

- [`labs/`](labs/) — long-form hands-on labs (none yet scoped; the module's hands-on work is covered by the exercises).
- [`quizzes/`](quizzes/) — knowledge checks (none yet; follow-up autonomous cycle).

## External references

See [`resources.md`](resources.md) for the curated reading, benchmark, and tooling list.
