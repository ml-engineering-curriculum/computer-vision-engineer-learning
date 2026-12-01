# Resources — mod-102

Curated references for CNN + transformer backbones, self-supervised pretraining, fine-tune recipes, the transfer-learning standard, and the peer-coordination handoffs this module sets up.

## Canonical backbone papers

### CNN column

- He, K., Zhang, X., Ren, S., & Sun, J. ["Deep Residual Learning for Image Recognition"](https://arxiv.org/abs/1512.03385), CVPR 2016. ResNet.
- Tan, M. & Le, Q. ["EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"](https://arxiv.org/abs/1905.11946), ICML 2019. MBConv + compound scaling.
- Tan, M. & Le, Q. ["EfficientNetV2: Smaller Models and Faster Training"](https://arxiv.org/abs/2104.00298), ICML 2021. Fused-MBConv + progressive learning.
- Howard, A. et al. ["Searching for MobileNetV3"](https://arxiv.org/abs/1905.02244), ICCV 2019. Mobile-first CNN reference.
- Liu, Z. et al. ["A ConvNet for the 2020s"](https://arxiv.org/abs/2201.03545), CVPR 2022. ConvNeXt.
- Woo, S. et al. ["ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders"](https://arxiv.org/abs/2301.00808), CVPR 2023. ConvNeXt V2 + FCMAE.
- Wightman, R., Touvron, H., & Jégou, H. ["ResNet strikes back: An improved training procedure in timm"](https://arxiv.org/abs/2110.00476), NeurIPS 2021 workshop. The `timm` A1/A2/A3 recipes.

### Transformer column

- Dosovitskiy, A. et al. ["An Image Is Worth 16x16 Words: Transformers for Image Recognition at Scale"](https://arxiv.org/abs/2010.11929), ICLR 2021. ViT.
- Touvron, H. et al. ["Training data-efficient image transformers & distillation through attention"](https://arxiv.org/abs/2012.12877), ICML 2021. DeiT.
- Liu, Z. et al. ["Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"](https://arxiv.org/abs/2103.14030), ICCV 2021 (best paper). Swin.
- Liu, Z. et al. ["Swin Transformer V2: Scaling Up Capacity and Resolution"](https://arxiv.org/abs/2111.09883), CVPR 2022. SwinV2.
- Tu, Z. et al. ["MaxViT: Multi-Axis Vision Transformer"](https://arxiv.org/abs/2204.01697), ECCV 2022. Block + grid attention.
- Dai, Z. et al. ["CoAtNet: Marrying Convolution and Attention for All Data Sizes"](https://arxiv.org/abs/2106.04803), NeurIPS 2021. Hybrid conv + attention.

### Mobile / efficient transformer variants

- Mehta, S. & Rastegari, M. ["MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer"](https://arxiv.org/abs/2110.02178), ICLR 2022.
- Vasu, P. K. A. et al. ["FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization"](https://arxiv.org/abs/2303.14189), ICCV 2023. (Apple.)
- Li, Y. et al. ["EfficientFormer: Vision Transformers at MobileNet Speed"](https://arxiv.org/abs/2206.01191), NeurIPS 2022.

## Self-supervised pretraining

### Masked image modelling

- He, K. et al. ["Masked Autoencoders Are Scalable Vision Learners"](https://arxiv.org/abs/2111.06377), CVPR 2022. MAE.
- Xie, Z. et al. ["SimMIM: A Simple Framework for Masked Image Modeling"](https://arxiv.org/abs/2111.09886), CVPR 2022.
- Zhou, J. et al. ["iBOT: Image BERT Pre-Training with Online Tokenizer"](https://arxiv.org/abs/2111.07832), ICLR 2022.
- Woo, S. et al. ["ConvNeXt V2 (FCMAE)"](https://arxiv.org/abs/2301.00808), CVPR 2023. Masked image modelling for CNNs.

### Contrastive and self-distillation

- Chen, T. et al. ["A Simple Framework for Contrastive Learning of Visual Representations"](https://arxiv.org/abs/2002.05709), ICML 2020. SimCLR.
- He, K. et al. ["Momentum Contrast for Unsupervised Visual Representation Learning"](https://arxiv.org/abs/1911.05722), CVPR 2020. MoCo.
- Chen, X. & He, K. ["An Empirical Study of Training Self-Supervised Vision Transformers"](https://arxiv.org/abs/2104.02057), ICCV 2021. MoCo v3.
- Grill, J.-B. et al. ["Bootstrap Your Own Latent"](https://arxiv.org/abs/2006.07733), NeurIPS 2020. BYOL.
- Chen, X. & He, K. ["Exploring Simple Siamese Representation Learning"](https://arxiv.org/abs/2011.10566), CVPR 2021. SimSiam.
- Caron, M. et al. ["Emerging Properties in Self-Supervised Vision Transformers"](https://arxiv.org/abs/2104.14294), ICCV 2021. DINO.

### DINOv2 and related foundation-model-scale CV SSL

- Oquab, M. et al. ["DINOv2: Learning Robust Visual Features without Supervision"](https://arxiv.org/abs/2304.07193), 2023. Current default feature extractor.
- Darcet, T. et al. ["Vision Transformers Need Registers"](https://arxiv.org/abs/2309.16588), ICLR 2024. Register-tokens finding; relevant when re-using DINOv2-family features.
- Depth Anything team. ["Depth Anything V2"](https://arxiv.org/abs/2406.09414), 2024. DINOv2 features → metric depth.

## Reference libraries + reproducibility

- [PyTorch Vision (`torchvision.models`)](https://pytorch.org/vision/stable/models.html) — production-pinned backbones + weights.
- [`timm` (PyTorch Image Models)](https://huggingface.co/docs/timm/index) — broadest collection of vision backbones in PyTorch; includes DINOv2 / MAE / Swin / ConvNeXt / EfficientNet with pinned recipes.
- [`timm` results tables](https://github.com/huggingface/pytorch-image-models/tree/main/results) — per-architecture ImageNet accuracy + throughput references.
- [Hugging Face Transformers vision models](https://huggingface.co/docs/transformers/index) — `AutoModel.from_pretrained("facebook/dinov2-*")`, SigLIP, etc.
- [`facebookresearch/dinov2`](https://github.com/facebookresearch/dinov2) — reference code + weights + downstream probes for DINOv2.
- [`facebookresearch/mae`](https://github.com/facebookresearch/mae) — reference MAE pretraining + fine-tune code.
- [`facebookresearch/dino`](https://github.com/facebookresearch/dino) — reference DINO (v1) code.
- [`lightly-ai/lightly`](https://github.com/lightly-ai/lightly) — SSL-first PyTorch library (SimCLR / MoCo / BYOL / SimSiam / DINO).
- [Kornia](https://kornia.readthedocs.io/) — differentiable PyTorch CV ops; GPU-side augmentation.
- [NVIDIA DALI](https://docs.nvidia.com/deeplearning/dali/) — GPU data-loading + augmentation pipelines.
- [Albumentations](https://albumentations.ai/docs/) — CPU-side augmentation library.
- [FFCV](https://ffcv.io/) — fast dataset loading.
- [Webdataset](https://github.com/webdataset/webdataset) — tar-sharded dataset loading for large-scale pretraining.

## Distributed-training platform (peer-owned, chapter 07)

- [PyTorch Fully Sharded Data Parallel (FSDP)](https://pytorch.org/docs/stable/fsdp.html) — upstream FSDP.
- [TorchTitan](https://github.com/pytorch/torchtitan) — reference distributed-training stack.
- [DeepSpeed](https://www.deepspeed.ai/) — ZeRO stages 1-3, offload.
- [NVIDIA Megatron-LM](https://github.com/NVIDIA/Megatron-LM) / [NeMo Framework](https://github.com/NVIDIA/NeMo) — tensor + pipeline parallel.
- [Ray](https://docs.ray.io/en/latest/train/train.html), [Determined AI](https://docs.determined.ai/), [SLURM](https://slurm.schedmd.com/) — orchestration surfaces the peer selects between.
- [FlashAttention](https://github.com/Dao-AILab/flash-attention) — fused-attention kernels.

## Benchmarks + standards

- [MLPerf Inference — Datacenter](https://mlcommons.org/benchmarks/inference-datacenter/) and [Edge / Mobile](https://mlcommons.org/benchmarks/inference-mobile/) — cross-vendor inference benchmarking.
- [ImageNet-1k / ImageNet-22k / ImageNet-21k-P](https://www.image-net.org/) — the dominant CV pretraining corpora.
- [ImageNet-V2](https://github.com/modestyachts/ImageNetV2) — the matched-collection test set.
- [COCO](https://cocodataset.org/), [ADE20K](https://groups.csail.mit.edu/vision/datasets/ADE20K/), [Cityscapes](https://www.cityscapes-dataset.com/), [LVIS](https://www.lvisdataset.org/) — downstream task benchmarks referenced in the fine-tune examples.

## Vendor model zoos and on-device references

- [NVIDIA NGC catalogue](https://catalog.ngc.nvidia.com/) — Jetson / cloud reference models.
- [Qualcomm AI Hub](https://aihub.qualcomm.com/) — on-device latency + accuracy numbers for Snapdragon NPUs.
- [Apple Core ML Models](https://developer.apple.com/machine-learning/models/) — reference Core ML packages.
- [Intel OpenVINO Model Zoo](https://github.com/openvinotoolkit/open_model_zoo) — Intel inference references.
- [LiteRT examples](https://ai.google.dev/edge/litert) — Android / cross-mobile CV examples.
- [Hugging Face Hub (vision tasks)](https://huggingface.co/models?pipeline_tag=image-classification) — community + vendor checkpoints.

## Governance / registry infrastructure

- [Weights & Biases model registry](https://docs.wandb.ai/guides/model_registry) — managed registry.
- [MLflow Model Registry](https://mlflow.org/docs/latest/model-registry.html) — open-source registry.
- [DVC](https://dvc.org/doc) — data + model-version pinning.
- [FiftyOne (Voxel51)](https://docs.voxel51.com/) — dataset and prediction inspection; backbone-comparison slice reports.

## Related conference / lab blogs (for the paper-reading cadence)

- [CVF Open Access](https://openaccess.thecvf.com/), [NeurIPS Proceedings](https://papers.neurips.cc/), [ICLR via OpenReview](https://openreview.net/group?id=ICLR.cc).
- [Meta FAIR research](https://ai.meta.com/research/), [NVIDIA Research](https://research.nvidia.com/), [Google DeepMind](https://deepmind.google/research/), [Apple ML Research](https://machinelearning.apple.com/), [Microsoft Research](https://www.microsoft.com/en-us/research/).
- [Hugging Face Papers](https://huggingface.co/papers) — curated daily digest.
- [Papers With Code — Image Classification / Backbones](https://paperswithcode.com/task/image-classification).
