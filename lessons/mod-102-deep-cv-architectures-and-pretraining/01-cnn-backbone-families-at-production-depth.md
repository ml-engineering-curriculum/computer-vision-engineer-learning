# CNN Backbone Families at Production Depth — ResNet, EfficientNet, ConvNeXt

## Why this matters

The CNN families in this chapter are not legacy. ResNet-50 is still the most-cited vision backbone in production MLOps — because it is the fastest to serve, the easiest to quantize, the most predictable under distribution shift, and the one every inference stack (TensorRT, Core ML, OpenVINO, LiteRT, ONNX Runtime) supports first-class. EfficientNet remains the default when the budget is latency-on-mobile-NPU. ConvNeXt is the modern CNN answer to "is the ViT really better?" — on many production tasks, no, it is not.

A staff-altitude CV Engineer owns the backbone choice per deployment surface. "Just use a ViT" is not a defensible answer. This chapter walks the CNN column; chapter 02 walks the transformer column; chapter 03 pins the choice down per surface.

## ResNet (He et al., CVPR 2016) — the baseline you do not skip

[*Deep Residual Learning for Image Recognition*](https://arxiv.org/abs/1512.03385) introduced the residual block:

```
y = F(x, {W_i}) + x
```

where `F` is a stack of conv → BN → ReLU → conv → BN. The identity shortcut lets gradients bypass the nonlinear transform, which is the empirical reason training stays stable past ~20 layers. The paper ships five variants — ResNet-18 / 34 / 50 / 101 / 152 — and a bottleneck variant (1×1 → 3×3 → 1×1) that is what "ResNet-50" means in every modern paper and every production pipeline.

What makes ResNet still the production baseline a decade later:

- **Export-stack coverage.** Every ONNX exporter, every TensorRT parser, every Core ML converter, every OpenVINO model zoo, every LiteRT example ships a ResNet-50 path. If a backbone does not export cleanly, ResNet-50 is the fallback.
- **Quantization behaviour.** ResNet-50 int8 PTQ (post-training quantization) typically loses < 1 point of ImageNet top-1 with modest calibration. This is not true for most transformer backbones without QAT (quantization-aware training) — see [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment).
- **Benchmarks.** [MLPerf Inference](https://mlcommons.org/benchmarks/inference-datacenter/) uses ResNet-50 as the datacenter-image-classification reference. Every vendor publishes a number. You can defend a choice against a cross-vendor baseline.
- **Pretraining ubiquity.** PyTorch Vision ships [`IMAGENET1K_V2`](https://pytorch.org/vision/stable/models/resnet.html) weights with 80.858 top-1 (the retrained recipe from [*How to train your ResNet*](https://pytorch.org/blog/how-to-train-state-of-the-art-models-using-torchvision-latest-primitives/)); `timm` ships many more. For a downstream task where ImageNet pretraining is the right prior, this is "import, done."

Ship ResNet-50 (or ResNet-101 when accuracy headroom justifies it) as the default production backbone for RGB classification / dense-head feature extraction when the surface is a GPU, a CPU, or a mid-tier edge NPU. Do not ship ResNet-18 at production — it is a didactic size, not a production one; EfficientNet-B0 beats it per-FLOP.

## EfficientNet and EfficientNetV2 (Tan & Le, ICML 2019 / 2021) — the mobile / NPU workhorse

[*EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*](https://arxiv.org/abs/1905.11946) made two contributions:

1. **MBConv blocks** — mobile inverted bottlenecks (from MobileNetV2) with squeeze-and-excitation, producing high accuracy per FLOP.
2. **Compound scaling** — jointly scale depth, width, and input resolution with fixed coefficients derived from a small base model. This produces the B0 → B7 family: eight models on one Pareto curve.

[EfficientNetV2 (ICML 2021)](https://arxiv.org/abs/2104.00298) replaced early-stage MBConv with Fused-MBConv (a 3×3 expansion conv instead of 1×1 + depthwise), delivering faster training and faster inference on accelerators that do not love depthwise convolutions.

Where EfficientNet earns the default slot:

- **Snapdragon Hexagon, Apple Neural Engine, LiteRT.** Mobile accelerators prefer MBConv-shaped compute. Depthwise + 1×1 + SE map to specialised ops in QNN / Core ML / LiteRT more naturally than large dense convs.
- **Per-FLOP / per-param accuracy.** EfficientNet-B0 at ~5M params / ~0.4 GFLOPs delivers ~77% ImageNet top-1 — a production-usable mobile baseline. EfficientNetV2-S at ~22M / ~8.8 GFLOPs is still the default when "small vision transformer" is not latency-feasible.
- **Compound scaling as a product knob.** When the product-management ask is "we have three surfaces — flagship, mid-tier, entry — ship the same model at three accuracy/latency points," the EfficientNet scaling ladder answers it without redesigning the architecture.

Known failure modes to name in a review:

- Depthwise convolution utilisation on NVIDIA GPUs is low — EfficientNet is slower than a ResNet-50 of similar accuracy at datacenter scale. **Do not ship EfficientNet to a cloud-GPU surface unless mobile parity is the goal.**
- Original EfficientNet uses swish/SiLU and SE; each needs explicit int8 QAT support on the target NPU. Verify before committing.

## ConvNeXt and ConvNeXt V2 (Liu et al., CVPR 2022 / 2023) — the modern-CNN answer

[*A ConvNet for the 2020s*](https://arxiv.org/abs/2201.03545) took the ViT recipe — larger kernels, inverted-bottleneck design, GELU, LayerNorm, fewer activation functions — and applied it to a pure convolutional net. ConvNeXt-T / S / B / L / XL match or exceed Swin Transformer at the same compute budget on ImageNet / COCO / ADE20K.

[ConvNeXt V2 (CVPR 2023)](https://arxiv.org/abs/2301.00808) added:

- Global Response Normalisation (GRN) for better feature diversity.
- A fully-convolutional MAE pretraining recipe (FCMAE) — ConvNeXt V2 ships with self-supervised ImageNet weights that are competitive with ViT MAE at the same scale.

Why the staff-level call sometimes lands on ConvNeXt instead of a ViT:

- **Dense-prediction convenience.** Hierarchical feature maps (4 stages at strides 4, 8, 16, 32) drop into detection / segmentation heads (FPN, Mask R-CNN, UperNet) without a windowed-attention adaptation step.
- **Input-resolution flexibility.** No fixed patch grid. Train at 224, fine-tune at 512, serve at whatever the product wants — no positional-embedding interpolation gymnastics.
- **Convolutional inductive bias in small-data regimes.** When the downstream dataset is under ~10k images, a ConvNeXt fine-tune often outperforms a ViT fine-tune of the same size, as the Liu et al. paper and subsequent `timm` sweeps document. See chapter 05 on small-data fine-tuning.
- **Export stack.** ConvNeXt exports cleanly to ONNX and runs well on TensorRT. Depthwise 7×7 kernels are not free on every NPU — validate.

## The CNN decision tree

```
Deployment surface = ?
│
├── Datacenter GPU (A100 / H100 / L40S, large batch)
│     → ResNet-50 for stable baselines
│     → ConvNeXt-Base / Large when accuracy headroom justifies +15-25% FLOPs
│
├── Mid-tier edge GPU (Jetson Orin NX, Jetson AGX, L4)
│     → ResNet-50 / ResNet-101 (TensorRT int8 well-trodden)
│     → ConvNeXt-Tiny when hierarchical features matter and FP16 budget allows
│
├── Mobile NPU (Snapdragon Hexagon, Apple ANE)
│     → EfficientNet-B0 / B2 for production, QAT'd
│     → EfficientNetV2-S when accuracy budget allows ~9 GFLOPs
│     → MobileNetV3 / MobileViT for the extreme-mobile end
│
├── Microcontroller / DSP
│     → MobileNetV3-Small, MobileNetV1 for strictest envelopes
│
└── Browser (WebGPU / ONNX Runtime Web)
      → ResNet-18 / ResNet-50 (best-tested browser path)
      → MobileNet family
```

None of the above is a hard rule. Each can be defeated by a specific product constraint — but a staff-altitude reviewer should recognise which branch the team is on and defend any deviation.

## Reading these papers at engineer depth

Reading the four papers below once each is part of this module's work. Objective: be able to answer "why that choice?" in an architecture review without reopening the paper.

| Paper | Read for | Time |
|---|---|---|
| [He et al. — ResNet (CVPR 2016)](https://arxiv.org/abs/1512.03385) | Residual block definition; why identity shortcut; depth/accuracy curve; bottleneck design; BN placement | 60-90 min |
| [Tan & Le — EfficientNet (ICML 2019)](https://arxiv.org/abs/1905.11946) | MBConv + SE; compound-scaling formulation; the B0 → B7 derivation | 45-60 min |
| [Tan & Le — EfficientNetV2 (ICML 2021)](https://arxiv.org/abs/2104.00298) | Fused-MBConv rationale; progressive learning schedule | 30-45 min |
| [Liu et al. — ConvNeXt (CVPR 2022)](https://arxiv.org/abs/2201.03545) | The "modernise the CNN" recipe — table 1 of the paper walks every architectural change and its ImageNet delta; this is the pedagogical table of this decade | 60-90 min |
| [Woo et al. — ConvNeXt V2 (CVPR 2023)](https://arxiv.org/abs/2301.00808) | FCMAE + GRN; why self-supervised pretraining matters even for CNNs | 30-45 min |

Chapter 07 of [`mod-101`](../mod-101-cv-role-and-perception-stack-architecture/07-paper-reading-cadence-at-staff-altitude.md) sets the cadence; this chapter is what "canonical paper, engineer depth" means in practice.

## Reference implementation: `timm` and PyTorch Vision

Both libraries ship these backbones. The team should pin one as the import surface and the other as the fallback. A common split in production repos:

- [**`timm`**](https://huggingface.co/docs/timm/index) (PyTorch Image Models, Ross Wightman / Hugging Face) — the single largest collection of vision backbones in PyTorch; ships competitive training recipes (`A1 / A2 / A3`), pretrained weights for every variant, and granular `forward_features` / `forward_head` APIs that compose cleanly with downstream heads.
- [**PyTorch Vision (`torchvision.models`)**](https://pytorch.org/vision/stable/models.html) — the PyTorch-upstream reference set; fewer backbones but the ones every export tool, every quantization backend, every reference docker image tests against. Weights are enum-tagged (`ResNet50_Weights.IMAGENET1K_V2`) with documented recipes.

Default stance: prefer `timm` for research, breadth, and SSL weights; prefer `torchvision` for anything that has to export cleanly through a long inference stack. Exercise 02 asks the team to build a backbone-sweep harness that treats both as swappable.

```python
# Reference: load the same architecture family from each library.
import timm
import torchvision

# timm — breadth, many variants, SSL weights
m_timm = timm.create_model("convnext_base.fb_in22k_ft_in1k", pretrained=True, num_classes=0)  # headless
feat = m_timm.forward_features(x)  # (N, C, H/32, W/32)

# torchvision — enum-tagged, production-pinned
m_tv = torchvision.models.convnext_base(weights=torchvision.models.ConvNeXt_Base_Weights.IMAGENET1K_V1)
```

## Summary

- ResNet remains the production baseline — not because it is accurate, but because the entire inference ecosystem tests against it.
- EfficientNet / EfficientNetV2 is the mobile-NPU / per-FLOP default; avoid it on cloud GPUs.
- ConvNeXt / ConvNeXt V2 is the modern-CNN counterpart to a ViT — often wins on dense-prediction tasks and in small-data regimes.
- The deployment surface, not the paper's ImageNet number, drives the choice.
- `timm` and `torchvision` are the two libraries the team ships against; pin one as primary, keep the other as fallback.
