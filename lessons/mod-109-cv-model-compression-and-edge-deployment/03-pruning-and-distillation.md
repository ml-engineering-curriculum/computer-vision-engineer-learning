# Pruning and Distillation — Structured / Unstructured, MobileSAM / FastSAM, DeiT, LCM

## Why this matters

Quantization gets you 2–4× on compute and 4–8× on memory, but it does not change the **shape** of the model. If the model is a 630M-parameter SAM encoder, quantizing it still leaves 630M parameters to shuffle through the NPU. If the model is a 25-step latent-diffusion UNet, quantizing a step is still 25 steps. The other two compression levers — **pruning** (remove weights or whole channels) and **distillation** (train a smaller model to mimic a bigger one) — change the shape, and that is often the only way to hit a mobile-SoC latency budget.

The staff-altitude practice is to run these levers **in addition to** quantization, not instead of. The sequence that ships is: pick the student architecture → distill from the teacher → prune where structural slack exists → quantize the result → evaluate against the baseline with [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) discipline → export. Chapter 02 covered the quantize step; this chapter covers the architecture-shaping steps.

## Pruning — structured and unstructured

### What pruning is

Pruning removes weights from a trained network. **Unstructured** pruning zeroes individual weights by magnitude (or by some saliency score) and keeps the dense layout; the result is a sparse tensor that only helps on hardware that accelerates sparsity (NVIDIA Ampere+ 2:4 structured sparsity, Intel NPUs, some NPUs). **Structured** pruning removes whole channels, heads, or blocks; the result is a smaller dense model that is faster on any hardware, no sparse-math support required. The canonical references are [Han, Pool, Tran, Dally — "Learning both Weights and Connections for Efficient Neural Networks" (NeurIPS 2015, arXiv:1506.02626)](https://arxiv.org/abs/1506.02626) and [Han, Mao, Dally — "Deep Compression" (ICLR 2016, arXiv:1510.00149)](https://arxiv.org/abs/1510.00149) for the original story, and [Liu, Li, Shen, Huang, Yan, Zhang — "Learning Efficient ConvNets through Network Slimming" (ICCV 2017, arXiv:1708.06519)](https://arxiv.org/abs/1708.06519) for the structured-pruning story.

### Which kind of pruning for which situation

- **Structured channel / head / block pruning** is the default for CV deployment. The output is a smaller dense model that runs faster on every target (Jetson, CPU, NPU, mobile). It composes cleanly with quantization and with export to ONNX / TensorRT / Core ML. This is almost always the right first choice.
- **Unstructured magnitude pruning** is the right choice only when the deployment target supports it: NVIDIA Ampere+ with 2:4 structured sparsity (actually a constrained flavour of unstructured — see [NVIDIA's 2:4 docs](https://developer.nvidia.com/blog/accelerating-inference-with-sparsity-using-ampere-and-tensorrt/) and [Mishra et al. — "Accelerating Sparse Deep Neural Networks" (arXiv:2104.08378)](https://arxiv.org/abs/2104.08378)) can give ~2× on matmuls; on arbitrary-sparse hardware you may get a memory win but no latency win.
- **Head pruning** in ViT / Swin / DeiT backbones is a well-studied special case ([Michel, Levy, Neubig — "Are Sixteen Heads Really Better than One?" (NeurIPS 2019, arXiv:1905.10650)](https://arxiv.org/abs/1905.10650)). Often you can drop 1/3 of attention heads with no measurable task loss; this is the cheapest structured win on transformer backbones.

### Pruning recipe shape

The standard recipe — regardless of library — is **sensitivity analysis → mask → fine-tune → re-evaluate**:

1. **Sensitivity analysis.** For each layer, try pruning 10 / 30 / 50 / 70% of channels (or heads) and measure the accuracy drop on a small held-out set. Layers with a steep drop at 30% are "sensitive"; layers with a flat drop up to 70% have slack.
2. **Mask.** Choose a per-layer pruning ratio that keeps total FLOPs below a target while concentrating pruning on the slack layers. Save the masks.
3. **Fine-tune.** With the masks applied, fine-tune for 5–10% of the original training budget to recover accuracy.
4. **Re-evaluate.** Run the full [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) eval plan on the pruned model, with bootstrap CIs and per-slice tables.
5. **Chain.** If quantizing afterwards, the quantization recipe runs on the pruned model, not on the dense baseline.

### Tooling

- **`torch.nn.utils.prune`** — the stdlib PyTorch pruning API. Supports unstructured and structured pruning with magnitude / L1 / L2 / random / custom saliency. Fine for one-off experiments.
- **[`torchao` sparsity](https://github.com/pytorch/ao)** — the newer PyTorch-native path; supports 2:4 and block sparsity and composes with `torch.compile`.
- **[Intel NNCF](https://github.com/openvinotoolkit/nncf)** — filter pruning via gradient-based saliency, aligned with OpenVINO deployment. The `nncf.compress_weights` API also handles pruning + quantization together.
- **[NVIDIA Apex / `apex.contrib.sparsity`](https://github.com/NVIDIA/apex)** — Ampere 2:4 utilities.
- **[NetsPresso](https://github.com/Nota-NetsPresso)**, **[TAO Toolkit](https://developer.nvidia.com/tao-toolkit)** — vendor packages that wrap pruning + QAT loops.

Pruning is historically more brittle than quantization — the accuracy numbers after fine-tune move around a lot with hyperparameters. Treat every pruning sweep like a mini-training run, with seeds and CIs and slice tables, not a one-shot operation.

## Distillation — the teacher-student pattern

### The core idea

[Hinton, Vinyals, Dean — "Distilling the Knowledge in a Neural Network" (NeurIPS 2014 WS, arXiv:1503.02531)](https://arxiv.org/abs/1503.02531) introduced the formulation: train a smaller **student** model to match the (temperature-softened) output distribution of a larger **teacher**, usually with an additional "task" loss on the hard labels. The soft targets carry information the hard labels don't — what the teacher thinks is "almost the right class" — and that information lets the student generalise better than training from scratch.

The modern CV applications of this pattern that this role ships are three:

1. **Segmentation distillation** — MobileSAM, FastSAM, and their descendants.
2. **Classification / backbone distillation** — DeiT's distillation-token recipe.
3. **Diffusion step distillation** — LCM / LCM-LoRA for few-step image generation.

Each is a different *architecture* of distillation, not just the generic Hinton pattern.

### MobileSAM and FastSAM — segmentation distillation for SAM

[SAM (Kirillov et al., ICCV 2023, arXiv:2304.02643)](https://arxiv.org/abs/2304.02643) is the Meta reference image-segmentation foundation model with a ~630M-parameter ViT-H image encoder. On a Jetson Orin NX it is unacceptably slow for real-time use; on a mobile SoC it is a non-starter. Two distilled variants put SAM-grade segmentation on the edge:

- **[MobileSAM](https://arxiv.org/abs/2306.14289) (Zhang et al., 2023)**. Replaces the ViT-H image encoder with a smaller ViT-tiny / ViT-small backbone and distills from SAM's encoder outputs — the image embeddings — using an L2 or cosine-similarity loss. Keeps SAM's mask decoder untouched (it is already small). The result is a ~10 MB encoder with a measurable but modest IoU drop on the SAM-1B benchmarks; the reference code is at [`mobile-sam` on GitHub](https://github.com/ChaoningZhang/MobileSAM).
- **[FastSAM](https://arxiv.org/abs/2306.12156) (Zhao et al., 2023)**. A more aggressive rework: replaces SAM entirely with a YOLOv8-seg-based instance segmentor trained on a subset of SA-1B, then re-exposes the SAM-style promptable interface (point / box / text via CLIP) as a post-processing layer. Trades architectural fidelity for ~50× speedup. Reference at [`FastSAM` on GitHub](https://github.com/CASIA-IVA-Lab/FastSAM).

The distillation recipe the staff-altitude engineer defends — which variant for which deployment — is the exercise. MobileSAM retains the SAM pipeline shape (useful for drop-in replacement); FastSAM is faster but wears a different model under the hood.

Related families to be aware of:

- **[EfficientSAM (Xiong et al., CVPR 2024, arXiv:2312.00863)](https://arxiv.org/abs/2312.00863)**. SAMI-pretrained image encoder using masked-image pretraining as a distillation target.
- **[EdgeSAM (Zhou et al., arXiv:2312.06660)](https://arxiv.org/abs/2312.06660)**. SAM distilled to a RepViT-style edge-friendly backbone.
- **[SAM 2 (Ravi et al., 2024)](https://arxiv.org/abs/2408.00714)**. The follow-up with video support; its edge distillations are still an active research area as of this writing.

### DeiT — distillation-token for classification

[DeiT (Touvron et al., ICML 2021, arXiv:2012.12877)](https://arxiv.org/abs/2012.12877) demonstrated that a Vision Transformer can be trained to high accuracy on ImageNet alone (without the JFT-300M pretraining that ViT originally required) by using a **distillation token** in addition to the standard class token. The distillation token attends to patches the same way the class token does and is supervised by the teacher's prediction (typically a CNN like RegNet). The final prediction is an average of the class-token and distillation-token logits.

The recipe is important beyond the specific DeiT models because:

- It is a **structural** distillation — the distillation signal enters the architecture through an extra token, not through a KL-divergence loss on the output distribution alone.
- It composes cleanly with pruning (you can drop heads or blocks after distillation) and with quantization (the token-level computation is standard self-attention).
- The teacher-is-CNN, student-is-transformer asymmetry turns out to be a feature: the teacher's inductive bias leaks into the student's attention patterns.

For production CV classification / recognition on edge, the useful variants to know are:

- **DeiT-Tiny / DeiT-Small / DeiT-Base** — the original scales.
- **DeiT III ([Touvron et al., ECCV 2022, arXiv:2204.07118](https://arxiv.org/abs/2204.07118))** — improved training recipe.
- **LeViT ([Graham et al., ICCV 2021, arXiv:2104.01136](https://arxiv.org/abs/2104.01136))** — hybrid CNN-transformer designed for inference speed; uses the DeiT-style distillation token.

The `timm` library ([`timm`](https://github.com/huggingface/pytorch-image-models)) ships pretrained DeiT / LeViT weights and the distillation-token code; it is the shipping reference.

### LCM and LCM-LoRA — few-step diffusion distillation

Latent-diffusion models (SDXL, SD3, Flux) at their default 25–50 sampling steps are unacceptable for interactive on-device use. **Consistency Models** ([Song, Dhariwal, Chen, Sutskever — "Consistency Models" (ICML 2023, arXiv:2303.01469)](https://arxiv.org/abs/2303.01469)) introduced a training objective that lets a single-step prediction match the final result of the full diffusion trajectory. **Latent Consistency Models** ([Luo, Tan, Huang, Li, Zhao — "Latent Consistency Models" (arXiv:2310.04378)](https://arxiv.org/abs/2310.04378)) applied the idea to latent diffusion, producing SDXL-quality generation in 2–8 steps via a distillation process (the LCM is distilled *from* a pretrained SDXL teacher using the consistency objective).

**[LCM-LoRA](https://arxiv.org/abs/2311.05556) (Luo et al., 2023)** is the deployment-friendly form: instead of training a full LCM student, train only a LoRA adapter over the teacher's weights, so that loading the base checkpoint + the LCM-LoRA at inference gives a few-step sampler. One LCM-LoRA works across any fine-tuned derivative of the base model (any SDXL LoRA, any ControlNet). This is the pattern that put few-step SDXL into [`diffusers`](https://huggingface.co/docs/diffusers/) as `LCMScheduler` and it is what makes mobile / on-device diffusion practical.

Adjacent few-step families worth knowing:

- **[SDXL Turbo / ADD (Sauer, Lorenz, Blattmann, Rombach, 2023)](https://arxiv.org/abs/2311.17042)** — adversarial diffusion distillation; different training objective, similar deployment story (1–4 step sampling). Non-commercial license as of release; check current terms.
- **[SD3 Turbo / LADD (Sauer et al., 2024, arXiv:2403.12015)](https://arxiv.org/abs/2403.12015)** — latent ADD for SD3.
- **[DMD / DMD2 (Yin et al., CVPR 2024, arXiv:2311.18828)](https://arxiv.org/abs/2311.18828)** — distribution matching distillation.
- **[Hyper-SD (Ren et al., 2024, arXiv:2404.13686)](https://arxiv.org/abs/2404.13686)** — trajectory-segmented consistency distillation.

The staff-altitude call — which few-step distillation for which product — depends on licensing, teacher availability, quality bar, and whether the downstream app will also ship LoRAs / ControlNets. LCM-LoRA has the broadest ecosystem fit; SDXL Turbo and Hyper-SD can be faster at the expense of flexibility.

### Distillation recipe shape — the shared pattern

For all three CV applications above, the shipping recipe is:

1. **Pick the teacher.** Frozen weights of the production model (SAM, ResNet / RegNet, SDXL / SD3).
2. **Pick the student architecture.** Smaller backbone (ViT-tiny / LeViT / YOLOv8-seg), smaller UNet, or a LoRA over the teacher. The choice is defended per target — a Jetson Orin can hold a ViT-small student; a Snapdragon XR can only hold a ViT-tiny; LCM-LoRA ships to any SDXL deployment because the base weights stay unchanged.
3. **Pick the distillation signal.** Output logits / embeddings / latent trajectories / feature maps. For segmentation, it is usually the encoder embeddings (MobileSAM) or the full output (FastSAM). For classification, it is the distillation-token logits. For diffusion, it is the consistency objective over latent trajectories.
4. **Pick the loss.** L2 / cosine on embeddings; KL on soft labels; mean-squared-error on latents; adversarial on image samples. A task loss (hard labels, denoising MSE) is usually added for stability.
5. **Pick the data.** The teacher's output over the training distribution, or a subset. For VLMs / diffusion, the data is typically a large unlabelled prompt / image corpus; for detection / segmentation, the labelled training set plus unlabelled imagery through the teacher.
6. **Train.** The pipeline-engineering peer operates the training platform; the CV engineer specifies loss weights, schedule, and eval cadence.
7. **Evaluate with [mod-108](../mod-108-cv-evaluation-robustness-and-safety/) discipline.** The student is evaluated on the full plan, not just the task metric — bootstrap CIs, per-slice tables, OOD check, fairness slices.
8. **Chain with quantization and pruning.** The distilled student goes through chapter 02's quantization ladder. Pruning may or may not add further compression — measure first.

## Putting the levers together — one compressed-model spec

A staff-altitude artefact for a single edge-shipped model combines all three levers:

```yaml
# recipes/ped-detector-jetson-orin-nx.yaml
teacher:
  model: yolov8l
  checkpoint_sha: <pin>
  eval_baseline: coco_val_mAP=0.528, small_objects=0.312
student:
  model: yolov8s
  initialisation: pretrained_on_coco
distillation:
  losses:
    - name: feature_map_l2
      weight: 1.0
      source: teacher.model[-3]
      target: student.model[-3]
    - name: detection_distill  # bbox + classification
      weight: 0.5
    - name: task_loss  # hard labels
      weight: 1.0
  epochs: 30
  training_pipeline:
    owner: training-pipeline-engineer (peer, level 25)
    cluster: perception-training
pruning:
  method: structured_channel_prune
  saliency: "L1 norm per output channel"
  per_layer_ratio: derived_from_sensitivity_sweep
  overall_flops_reduction: 0.25
  fine_tune_epochs: 5
quantization:
  method: ptq_static
  toolkit: tensorrt_model_optimizer
  precision: int8
  calibration_set: s3://cv-calibration/pedestrian-mix-v1.3.0.parquet
target:
  runtime: tensorrt
  hardware: jetson_orin_nx_16gb
  latency_slo_ms: 25   # p99 at 640x640
  thermal_state: sustained_30fps_120s_warmup
eval_plan: ../../mod-108-cv-evaluation-robustness-and-safety/exercises/exercise-01-cv-eval-plan-mAP-hota-fid-mmmu.md
pass_fail:
  coco_val_mAP: ">= 0.510"
  small_objects: ">= 0.285"
  p99_latency_ms: "<= 25"
  jetson_power_w: "<= 10"
```

That YAML is the compressed-model equivalent of the quantization recipe in chapter 02 — it is the contract the deployment gate reads.

## Where distillation and pruning fail silently

- **Distillation that collapses mode diversity**. A diffusion LCM that samples beautifully from short prompts and collapses to a single image on long compositional prompts. The [HPSv2 / DrawBench / GenEval](../mod-108-cv-evaluation-robustness-and-safety/03-generative-and-vlm-eval-metrics.md) numbers from mod-108 are the mitigator — distillation evals have to include compositional prompts, not just "a cat on a skateboard".
- **Pruning that passes aggregate and fails long tail**. A channel-pruned detector with a stable overall mAP that has silently lost `AP_r` on LVIS rare classes. Per-class tables (mod-108 chapter 04) are the mitigator.
- **Student that beats the teacher on the eval set** — a classic sign of eval-set leakage into distillation data, not of genuinely better generalisation. Re-evaluate on a held-out slice the teacher has never seen.
- **Quantizing a distilled student without re-sensitivity**. Pruned-and-distilled models have a different error surface than the baseline; the quantization scales from the baseline do not necessarily transfer. Re-calibrate.

## Summary

- Pruning changes the model's shape; distillation produces a smaller model that mimics a larger one. Both compose with the quantization ladder from chapter 02.
- Structured pruning is almost always the right default for CV edge; unstructured is for Ampere 2:4-sparsity-capable hardware. Head pruning is the cheapest win on transformer backbones.
- The three canonical CV distillation patterns to ship: MobileSAM / FastSAM for segmentation, DeiT distillation-token for classification, LCM / LCM-LoRA for few-step diffusion.
- The recipe is shared: pick teacher → pick student → pick signal → pick loss → pick data → train → eval → chain with quantization.
- Common failure modes: mode collapse in distilled diffusion, long-tail collapse in pruned detectors, eval-set leakage, and skipped re-calibration after distillation.
- Next chapter: ONNX + ONNX Runtime as the cross-platform baseline that every target falls back to.
