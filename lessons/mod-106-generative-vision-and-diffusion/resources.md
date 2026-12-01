# Resources for mod-106-generative-vision-and-diffusion

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## Diffusion foundations — DDPM, DDIM, score-based SDE, schedulers (chapter 01)

- Sohl-Dickstein, Weiss, Maheswaranathan, Ganguli — [Deep Unsupervised Learning using Nonequilibrium Thermodynamics (ICML 2015, arXiv:1503.03585)](https://arxiv.org/abs/1503.03585). The original diffusion-probabilistic-model formulation.
- Ho, Jain, Abbeel — [Denoising Diffusion Probabilistic Models (NeurIPS 2020, arXiv:2006.11239)](https://arxiv.org/abs/2006.11239). The ε-prediction loss that revived the field.
- Song, Meng, Ermon — [Denoising Diffusion Implicit Models / DDIM (ICLR 2021, arXiv:2010.02502)](https://arxiv.org/abs/2010.02502). Non-Markovian deterministic sampler; the inference-chain-decoupling move.
- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole — [Score-Based Generative Modeling through Stochastic Differential Equations (ICLR 2021, arXiv:2011.13456)](https://arxiv.org/abs/2011.13456). The continuous-time unification; probability-flow ODE.
- Song, Ermon — [Generative Modeling by Estimating Gradients of the Data Distribution / NCSN (NeurIPS 2019, arXiv:1907.05600)](https://arxiv.org/abs/1907.05600). The score-matching parent of the SDE formulation.
- Nichol, Dhariwal — [Improved Denoising Diffusion Probabilistic Models (ICML 2021, arXiv:2102.09672)](https://arxiv.org/abs/2102.09672). Cosine schedule; learned variance.
- Dhariwal, Nichol — [Diffusion Models Beat GANs on Image Synthesis (NeurIPS 2021, arXiv:2105.05233)](https://arxiv.org/abs/2105.05233). Classifier guidance; large-scale ablation.
- Ho, Salimans — [Classifier-Free Diffusion Guidance (NeurIPS 2021 WS, arXiv:2207.12598)](https://arxiv.org/abs/2207.12598). The guidance trick every pipeline uses.
- Karras, Aittala, Aila, Laine — [Elucidating the Design Space of Diffusion-Based Generative Models / EDM (NeurIPS 2022, arXiv:2206.00364)](https://arxiv.org/abs/2206.00364). The modern reparameterisation; the design-space table.
- Lu, Zhou, Bao, Chen, Li, Zhu — [DPM-Solver (NeurIPS 2022, arXiv:2206.00927)](https://arxiv.org/abs/2206.00927) and [DPM-Solver++ (arXiv:2211.01095)](https://arxiv.org/abs/2211.01095). The dominant ε-prediction ODE solver family.
- Zhao et al. — [UniPC (NeurIPS 2023, arXiv:2302.04867)](https://arxiv.org/abs/2302.04867). Predictor-corrector; competitive at very low step counts.
- Liu, Gong, Liu — [Flow Straight and Fast / Rectified Flow (ICLR 2023, arXiv:2209.03003)](https://arxiv.org/abs/2209.03003). The flow-matching foundation behind SD 3 and FLUX.
- Lipman, Chen, Ben-Hamu, Nickel, Le — [Flow Matching for Generative Modeling (ICLR 2023, arXiv:2210.02747)](https://arxiv.org/abs/2210.02747). The conditional-flow-matching objective.
- Salimans, Ho — [Progressive Distillation (ICLR 2022, arXiv:2202.00512)](https://arxiv.org/abs/2202.00512). v-prediction parameterisation; foundational distillation.
- Lin, Liu, Li, Yang — [Common Diffusion Noise Schedules and Sample Steps are Flawed (arXiv:2305.08891)](https://arxiv.org/abs/2305.08891). Zero-terminal-SNR fix; v-prediction's canonical use.
- Rombach et al. — [High-Resolution Image Synthesis with Latent Diffusion Models (CVPR 2022, arXiv:2112.10752)](https://arxiv.org/abs/2112.10752). The latent-diffusion architecture every modern open-weights model uses.
- Anderson — [Reverse-time stochastic differential equations (Stochastic Processes and their Applications, 1982)](https://www.sciencedirect.com/science/article/pii/0304414982900515). The reverse-SDE theorem the score-based paper builds on.

### Libraries + reference implementations

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers). The shipping reference library; schedulers, pipelines, model types.
- [Diffusers docs — scheduler API](https://huggingface.co/docs/diffusers/main/en/api/schedulers/overview). Canonical scheduler-swap patterns.
- [`k-diffusion`](https://github.com/crowsonkb/k-diffusion). Katherine Crowson's reference for Karras-era samplers.
- [OpenAI improved-diffusion](https://github.com/openai/improved-diffusion). The reference implementation for Nichol & Dhariwal 2021.

## Latent-diffusion backbones — SD 1.5 / 2.1 / SDXL / SD 3, FLUX, references (chapter 02)

- Rombach et al. — [Latent Diffusion Models (CVPR 2022, arXiv:2112.10752)](https://arxiv.org/abs/2112.10752). The parent paper; VAE + UNet + CLIP text conditioning.
- [Stable Diffusion 1.5 (RunwayML, Hugging Face card)](https://huggingface.co/runwayml/stable-diffusion-v1-5). Legacy ecosystem anchor.
- [Stable Diffusion 2 / 2.1 (Stability AI)](https://stability.ai/news/stable-diffusion-v2-release). OpenCLIP-H text encoder; v-prediction.
- Podell et al. — [SDXL (ICLR 2024, arXiv:2307.01952)](https://arxiv.org/abs/2307.01952). Dual text encoder; size / crop conditioning; base + refiner.
- Esser et al. — [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis / SD 3 (ICML 2024, arXiv:2403.03206)](https://arxiv.org/abs/2403.03206). MM-DiT; T5-XXL; rectified flow.
- [Stable Diffusion 3.5 (Stability AI)](https://stability.ai/news/introducing-stable-diffusion-3-5). The late-2024 production release line.
- [Black Forest Labs — FLUX.1 announcement + model cards](https://blackforestlabs.ai/announcing-black-forest-labs/). FLUX.1-pro / dev / schnell variants.
- [FLUX.1-dev model card](https://huggingface.co/black-forest-labs/FLUX.1-dev) and [FLUX.1-schnell model card](https://huggingface.co/black-forest-labs/FLUX.1-schnell). Licenses, architecture notes.
- Saharia et al. — [Imagen (NeurIPS 2022, arXiv:2205.11487)](https://arxiv.org/abs/2205.11487). T5-XXL conditioning insight; cascaded pixel-space diffusion.
- Ramesh et al. — [Zero-Shot Text-to-Image Generation / DALL-E (ICML 2021, arXiv:2102.12092)](https://arxiv.org/abs/2102.12092). The autoregressive-VQ-VAE ancestor.
- Ramesh et al. — [Hierarchical Text-Conditional Image Generation with CLIP Latents / unCLIP / DALL-E 2 (arXiv:2204.06125)](https://arxiv.org/abs/2204.06125). CLIP-prior + decoder diffusion.
- Betker, Goh, Jing, Brooks, et al. — [Improving Image Generation with Better Captions / DALL-E 3 (tech report)](https://cdn.openai.com/papers/dall-e-3.pdf). Synthetic-caption training + LLM prompt rewriting.
- Peebles, Xie — [DiT (ICCV 2023, arXiv:2212.09748)](https://arxiv.org/abs/2212.09748). The scalable diffusion-transformer backbone SD 3 / FLUX / Sora descend from.
- [Imagen 2/3/4 (DeepMind)](https://deepmind.google/technologies/imagen/). The closed Google reference.
- [Adobe Firefly](https://firefly.adobe.com/). Commercial reference; copyright-clean training-data pitch.

## Controllable generation (chapter 03)

- Zhang, Rao, Agrawala — [Adding Conditional Control to Text-to-Image Diffusion Models / ControlNet (ICCV 2023, arXiv:2302.05543)](https://arxiv.org/abs/2302.05543). Zero-conv side-channel; the shipping pattern.
- Mou et al. — [T2I-Adapter (AAAI 2024, arXiv:2302.08453)](https://arxiv.org/abs/2302.08453). Lightweight alternative to ControlNet.
- [ControlNet-XS (Heidelberg / Stability)](https://vislearn.github.io/ControlNet-XS/). Parameter-efficient ControlNet variant.
- Ye, Zhang, Zhan, Liu, Liu, Zheng — [IP-Adapter (arXiv:2308.06721)](https://arxiv.org/abs/2308.06721). Decoupled cross-attention for reference-image conditioning.
- Wang, Huang, Yan, Jin, Zhou, Hu, Liao, Lu, Zhou — [InstantID (arXiv:2401.07519)](https://arxiv.org/abs/2401.07519). Zero-shot identity + pose composition.
- Li et al. — [PhotoMaker (CVPR 2024, arXiv:2312.04461)](https://arxiv.org/abs/2312.04461). Stacked-ID conditioning from a reference gallery.
- Guo et al. — [PuLID (arXiv:2404.16022)](https://arxiv.org/abs/2404.16022). ID preservation with fast sampling.
- Lugmayr et al. — [RePaint (CVPR 2022, arXiv:2201.09865)](https://arxiv.org/abs/2201.09865). Inpainting via resampling.
- Avrahami, Lischinski, Fried — [Blended Latent Diffusion (ACM TOG 2023, arXiv:2206.02779)](https://arxiv.org/abs/2206.02779). Latent-space mask blending.
- Levin, Fried — [Differential Diffusion (arXiv:2306.00950)](https://arxiv.org/abs/2306.00950). Soft inpainting via per-pixel strength.
- Ruiz et al. — [DreamBooth (CVPR 2023, arXiv:2208.12242)](https://arxiv.org/abs/2208.12242). Per-subject fine-tuning (handed off to `fine-tuning-engineer`).
- Hu et al. — [LoRA (ICLR 2022, arXiv:2106.09685)](https://arxiv.org/abs/2106.09685). PEFT backbone every adapter uses.
- [`controlnet_aux`](https://github.com/huggingface/controlnet_aux). Canonical ControlNet-preprocessor library.
- [`insightface`](https://github.com/deepinsight/insightface). ArcFace face-embedding backbone for identity adapters.
- [C2PA](https://c2pa.org/). Content-provenance standard; shipping-grade generated-content signing.

## Few-step distillation (chapter 04)

- Salimans, Ho — [Progressive Distillation (ICLR 2022, arXiv:2202.00512)](https://arxiv.org/abs/2202.00512). Foundational distillation + v-prediction.
- Song, Dhariwal, Chen, Sutskever — [Consistency Models (ICML 2023, arXiv:2303.01469)](https://arxiv.org/abs/2303.01469). The consistency objective.
- Luo, Tan, Huang, Li, Zhao — [Latent Consistency Models / LCM (arXiv:2310.04378)](https://arxiv.org/abs/2310.04378). Consistency training in latent space.
- Luo et al. — [LCM-LoRA (arXiv:2311.05556)](https://arxiv.org/abs/2311.05556). LoRA-shaped distillation that composes with the ecosystem.
- Sauer, Lorenz, Blattmann, Rombach — [Adversarial Diffusion Distillation / ADD / SDXL Turbo (arXiv:2311.17042)](https://arxiv.org/abs/2311.17042). 1-step distillation with a DINOv2 discriminator.
- Sauer, Boesel, Dockhorn, Blattmann, Esser, Rombach — [LADD (arXiv:2403.12015)](https://arxiv.org/abs/2403.12015). Latent-space adversarial distillation.
- Lin et al. — [SDXL-Lightning (arXiv:2402.13929)](https://arxiv.org/abs/2402.13929). Progressive + adversarial with LoRA variants.
- Ren et al. — [Hyper-SD (arXiv:2404.13686)](https://arxiv.org/abs/2404.13686). Consistency + reward feedback.
- Yin et al. — [DMD / DMD2 (CVPR 2024, arXiv:2311.18828)](https://arxiv.org/abs/2311.18828). Distribution-matching distillation.
- [SDXL Turbo model card](https://huggingface.co/stabilityai/sdxl-turbo) and [SD Turbo model card](https://huggingface.co/stabilityai/sd-turbo). Shipping variants.
- [`latent-consistency/lcm-sdxl` model card](https://huggingface.co/latent-consistency/lcm-sdxl) and [`latent-consistency/lcm-lora-sdxl`](https://huggingface.co/latent-consistency/lcm-lora-sdxl).
- [Hugging Face Diffusers — inference with LCM](https://huggingface.co/docs/diffusers/main/en/tutorials/inference_with_lcm). Canonical distilled-pipeline API.

## Video diffusion (chapter 05)

- Blattmann, Rombach et al. — [Stable Video Diffusion (arXiv:2311.15127)](https://arxiv.org/abs/2311.15127). UNet + temporal layers; data curation study.
- Guo et al. — [AnimateDiff (ICLR 2024, arXiv:2307.04725)](https://arxiv.org/abs/2307.04725). Plug-in temporal module for any SD 1.5 fine-tune.
- Yang et al. — [CogVideoX (arXiv:2408.06072)](https://arxiv.org/abs/2408.06072). 3D causal VAE + MM-DiT expert transformer; T5 conditioning.
- Peebles, Xie — [DiT (ICCV 2023, arXiv:2212.09748)](https://arxiv.org/abs/2212.09748). The DiT backbone video-diffusion models inherit.
- Ho et al. — [Video Diffusion Models (NeurIPS 2022, arXiv:2204.03458)](https://arxiv.org/abs/2204.03458). Foundational video-diffusion paper.
- Blattmann et al. — [Align Your Latents / Video LDM (CVPR 2023, arXiv:2304.08818)](https://arxiv.org/abs/2304.08818). Video latent diffusion; the ancestor of SVD.
- Singer et al. — [Make-A-Video (arXiv:2209.14792)](https://arxiv.org/abs/2209.14792). Meta's text-to-video baseline.
- Qiu et al. — [FreeNoise (ICLR 2024, arXiv:2310.15169)](https://arxiv.org/abs/2310.15169). Training-free long-video via rolling noise.
- [OpenAI Sora technical report](https://openai.com/research/video-generation-models-as-world-simulators). Spacetime patches; scalable diffusion transformer.
- [Google Veo](https://deepmind.google/technologies/veo/). Closed reference.
- [Runway Gen-3 / Gen-4](https://runwayml.com/research/introducing-gen-3-alpha). Commercial reference.
- [Kling (Kuaishou)](https://kling.kuaishou.com/). Strong public closed model.
- [Luma Dream Machine](https://lumalabs.ai/dream-machine). Camera-motion-strong commercial product.
- [Wan 2.1 / 2.2 (Alibaba DAMO)](https://wanxai.com/) and [`Wan-AI/Wan2.1-T2V-14B`](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). Current open-weights SOTA; verify licenses per variant.
- [CogVideoX repo](https://github.com/THUDM/CogVideo). Reference training / inference code.
- [Diffusers — video pipeline docs](https://huggingface.co/docs/diffusers/main/en/using-diffusers/text-img2vid). Canonical API for SVD / CogVideoX / Wan.

## Evaluation (chapter 06)

- Heusel, Ramsauer, Unterthiner, Nessler, Hochreiter — [FID (NeurIPS 2017, arXiv:1706.08500)](https://arxiv.org/abs/1706.08500). The canonical distribution metric.
- Bińkowski, Sutherland, Arbel, Gretton — [Demystifying MMD GANs / KID (ICLR 2018, arXiv:1801.01401)](https://arxiv.org/abs/1801.01401). Unbiased alternative to FID.
- Parmar, Zhang, Zhu — [On Aliased Resizing and Surprising Subtleties in GAN Evaluation / Clean-FID (CVPR 2022, arXiv:2104.11222)](https://arxiv.org/abs/2104.11222). The implementation-matters paper.
- Sajjadi et al. — [Precision and Recall (NeurIPS 2018, arXiv:1806.00035)](https://arxiv.org/abs/1806.00035).
- Kynkäänniemi et al. — [Improved Precision and Recall (NeurIPS 2019, arXiv:1904.06991)](https://arxiv.org/abs/1904.06991). Mode-coverage vs. mode-fidelity split.
- Hessel, Holtzman, Forbes, Le Bras, Choi — [CLIPScore (EMNLP 2021, arXiv:2104.08718)](https://arxiv.org/abs/2104.08718). Reference-free prompt-alignment metric.
- Fu, Hamilton, Brandt, Feinberg, Zhang, Isola — [DreamSim (NeurIPS 2023, arXiv:2306.09344)](https://arxiv.org/abs/2306.09344). Human-aligned perceptual similarity.
- Zhang, Isola, Efros, Shechtman, Wang — [LPIPS (CVPR 2018, arXiv:1801.03924)](https://arxiv.org/abs/1801.03924). Predecessor perceptual metric.
- Wu, Hilliges, Prisacariu, Xu, et al. — [HPSv2 (arXiv:2306.09341)](https://arxiv.org/abs/2306.09341). Human-preference reward model.
- Xu, Liu, Wu, Tong, Li, Ding, Tang, Dong — [ImageReward (NeurIPS 2023, arXiv:2304.05977)](https://arxiv.org/abs/2304.05977). BLIP-based preference model.
- Kirstain, Polyak, Singer, Matiana, Penna, Levy — [Pick-a-Pic / PickScore (NeurIPS 2023, arXiv:2305.01569)](https://arxiv.org/abs/2305.01569). User-pref dataset + model.
- Hu, Namburu, et al. — [TIFA (ICCV 2023, arXiv:2303.11897)](https://arxiv.org/abs/2303.11897). VQA-based attribute/count metric.
- Huang, Yu, He, Tu, Yan, Zhang, Zhou, et al. — [VBench (CVPR 2024, arXiv:2311.17982)](https://arxiv.org/abs/2311.17982). Video-diffusion 16-dimension benchmark.
- [`clean-fid`](https://github.com/GaParmar/clean-fid). The pinned-preprocessing FID library.
- [`torch-fidelity`](https://github.com/toshas/torch-fidelity). PyTorch FID / KID / IS / Precision / Recall.
- [`hpsv2`](https://github.com/tgxs002/HPSv2). HPSv2 reference implementation.
- [`ImageReward`](https://github.com/THUDM/ImageReward). ImageReward reference.
- [VBench repo](https://github.com/Vchitect/VBench). Reference video-eval code.

## Datasets referenced across the module

- Deng et al. — [ImageNet-1k (CVPR 2009)](https://www.image-net.org/). FID / Inception-feature baseline.
- Lin et al. — [MSCOCO (ECCV 2014, arXiv:1405.0312)](https://arxiv.org/abs/1405.0312). Standard text-to-image eval reference.
- Schuhmann et al. — [LAION-5B (NeurIPS 2022, arXiv:2210.08402)](https://arxiv.org/abs/2210.08402). Open image-text pretraining corpus (archived).
- Gadre et al. — [DataComp (NeurIPS 2023, arXiv:2304.14108)](https://arxiv.org/abs/2304.14108). Modern CLIP-data curation benchmark.
- Changpinyo et al. — [Conceptual Captions 12M (CVPR 2021, arXiv:2102.08981)](https://arxiv.org/abs/2102.08981). Caption pretraining corpus.
- [LAION-Aesthetic](https://laion.ai/blog/laion-aesthetics/). Aesthetic-subset used widely for SD-era fine-tunes.
- [Pick-a-Pic dataset](https://huggingface.co/datasets/yuvalkirstain/pickapic_v2). User-pref pairs.

## Tools, libraries, and leaderboards

- [Hugging Face Diffusers](https://github.com/huggingface/diffusers). Shipping reference.
- [Hugging Face `accelerate`](https://github.com/huggingface/accelerate). Multi-GPU + CPU-offload orchestration.
- [Hugging Face `peft`](https://github.com/huggingface/peft). LoRA / DreamBooth PEFT reference.
- [`bitsandbytes`](https://github.com/TimDettmers/bitsandbytes). 4-bit / 8-bit quantisation, used for FLUX / SD 3 memory-fit.
- [`optimum-quanto`](https://github.com/huggingface/optimum-quanto). Hugging Face's quantisation library.
- [`torchao`](https://github.com/pytorch/ao). Native PyTorch quantisation (fp8, int8).
- [`xformers`](https://github.com/facebookresearch/xformers). Memory-efficient attention; essential for large-UNet inference under VRAM pressure.
- [`k-diffusion`](https://github.com/crowsonkb/k-diffusion). Katherine Crowson's EDM-style sampler reference.
- [`AUTOMATIC1111 Stable-Diffusion-WebUI`](https://github.com/AUTOMATIC1111/stable-diffusion-webui). Dominant user-facing SD UI; reference for many ecosystem conventions (negative prompts, "reference-only").
- [`ComfyUI`](https://github.com/comfyanonymous/ComfyUI). Node-graph SD workflow tool; useful for composing ControlNet + IP-Adapter visually before porting to Diffusers.
- [Artificial Analysis — image leaderboard](https://artificialanalysis.ai/text-to-image). Public preference rankings. Note dates when quoting.
- [LMSYS Chatbot Arena Image Arena](https://lmarena.ai/). Human-preference crowdsourced rankings.
- [Hugging Face Open VLM / Image leaderboards](https://huggingface.co/spaces). Community-maintained benchmarks (dates matter).

## Peer-track and internal cross-references

- [mod-102 — deep CV architectures and pretraining](../mod-102-deep-cv-architectures-and-pretraining/). ViT / UNet / MM-DiT vocabulary.
- [mod-105 — vision-language and multimodal models](../mod-105-vision-language-and-multimodal-models/). CLIP / SigLIP / T5 text encoders used throughout.
- [mod-107 — CV data engineering and synthetic data](../mod-107-cv-data-engineering-and-synthetic-data/). Generative models as synthetic-data engines.
- [mod-108 — CV evaluation, robustness, safety](../mod-108-cv-evaluation-robustness-and-safety/). Deepfake, provenance, safety eval beyond chapter 06.
- `fine-tuning-engineer` (peer, level 30): deep distillation recipes; per-subject / per-aesthetic fine-tunes; DreamBooth / LoRA / ControlNet training from scratch.
- `ai-eval-engineer` (peer, level 30): online eval, LLM-as-judge, CI gating, trace / dashboard infrastructure.
- `edge-ai-engineer` (peer, level 30): on-device deployment of distilled diffusion models (mod-109).
