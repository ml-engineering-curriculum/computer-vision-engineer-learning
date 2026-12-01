# exercise-02: MobileSAM and FastSAM — a Segmentation-Distillation Walkthrough

**Estimated effort:** 3 hours.

## Objective

Reproduce the **two canonical SAM edge-distillation patterns** from [chapter 03](../03-pruning-and-distillation.md) at reading depth, author a distillation recipe for one of them, and defend the choice between **MobileSAM** (encoder-replacement + embedding-distillation) and **FastSAM** (YOLO-backbone instance segmentation with a SAM-style promptable interface) for a specified deployment surface.

You are **not** training a new SAM-from-scratch; you *are* either:

- Running MobileSAM / FastSAM inference on your dev machine and measuring their behaviour.
- Authoring a distillation recipe you would hand to the training-pipeline-engineer peer for execution.

## Prerequisites

- Chapter 03 of this module.
- The two primary papers: [Zhang et al. — MobileSAM (arXiv:2306.14289)](https://arxiv.org/abs/2306.14289) and [Zhao et al. — FastSAM (arXiv:2306.12156)](https://arxiv.org/abs/2306.12156). Skim [SAM (Kirillov et al., arXiv:2304.02643)](https://arxiv.org/abs/2304.02643) if you have not.
- The reference repos: [`MobileSAM`](https://github.com/ChaoningZhang/MobileSAM), [`FastSAM`](https://github.com/CASIA-IVA-Lab/FastSAM).
- A GPU (A10G / A100 / 4090-class is enough; Jetson AGX Orin preferable for the deployment-side latency numbers).
- Optional: an evaluation subset with SAM-style prompt supervision — SA-1B is massive, so a 500-image subset from a public source (COCO + annotations re-purposed as point / box prompts) is fine.

## Problem statement

### Part 1 — pick a deployment surface

Pick one, concrete:

- Jetson Orin NX 16 GB (robotics perception, 30 FPS at 720p with other tasks running).
- iPhone 15 Pro (interactive photo-editing app, 200 ms user-perceived latency at 1024×1024).
- Snapdragon 8 Gen 3 handset (on-device photo editing or AR).
- Intel NUC with the NPU (industrial smart camera, 15W envelope).

Pin the latency SLA, memory budget, and accuracy bar (mIoU on your chosen eval subset, or a product-defined "mask-quality rating").

### Part 2 — reproduce behaviour of both

Clone both repos. Run inference on 100 images from your chosen deployment distribution (not the SAM-1B sample images). For each model:

- Report wall-clock latency per prompt on dev GPU (not yet on target device) at 1024×1024, batch 1.
- Report mask IoU against ground truth (if you have per-mask labels) OR a qualitative mask-quality rating on a sampled 20 images.
- Report model size on disk and GPU memory at inference.
- Note any failure cases: masks missed entirely, masks over-segmented, prompt-type that one supports and the other does not.

For FastSAM, try at least two prompting paths: point prompt and text prompt (the CLIP-matching one from the FastSAM README).

### Part 3 — pick one and author the distillation recipe

You will ship *one* of MobileSAM or FastSAM (not both). Pick, with stated rationale drawing on part 2 numbers:

- MobileSAM if the deployment path prefers "SAM shape, cheaper encoder" — the original SAM API drops in; the mask decoder is unchanged; segmentation quality is close to SAM.
- FastSAM if the deployment path can accept a different underlying model for 50× speedup and does not need SAM's full prompt flexibility.

Then author the distillation recipe following the chapter 03 pattern:

```yaml
# recipes/sam-distill-<your-choice>.yaml
teacher:
  model: sam-vit-h
  checkpoint: s3://cv-models/sam-vit-h-4b8939.pth
  eval_baseline: sa-1b_mask_iou=0.88 (public number)
student:
  arch: <mobilesam|fastsam-yolov8-seg-x>
  init: <reference checkpoint or scratch>
distillation:
  signal: <encoder-embedding-l2|detect-task-and-mask-task>
  loss_weights:
    embedding_l2: 1.0            # for MobileSAM
    mask_bce: 0.5                 # for MobileSAM (reuses frozen decoder)
    detect_classification: 1.0    # for FastSAM
    detect_bbox: 1.0              # for FastSAM
    segmentation_mask: 1.0        # for FastSAM
  epochs: ~20 (reference MobileSAM used much less data)
  batch_size: <defend based on GPU budget>
  optimizer: adamw
  data_pipeline:
    source: <SA-1B subset size + license + slice coverage>
    augmentation: minimal (preserve mask boundaries)
training_pipeline:
  owner: training-pipeline-engineer (peer, level 25)
  compute_budget_gpu_days: <estimate>
quantization_followup:
  recipe: ./recipes/<model>-int8-<target>.yaml
  reference: exercise-01
deployment_target:
  surface: <chosen in part 1>
  runtime: <tensorrt|coreml|litert|openvino|qnn>
accuracy_target:
  mIoU: ">= 0.82 (within 6pp of teacher)"
  per_slice: ">= 0.75 on small-objects slice"
latency_target:
  p99_ms: <from part 1 SLA>
```

### Part 4 — defend the choice

A one-page memo in `decision_memo.md`:

- The deployment surface, SLA, memory budget, accuracy bar.
- The measured numbers from part 2 — both models on a shared eval sample, with context.
- The chosen model and why: which number closed the decision, which one made the other unacceptable.
- The handoffs: the training-pipeline-engineer peer owns the training execution; the CV engineer owns the eval + the compressed-model deployment artefact; the `ai-infra-performance` peer is a possible dependency if any custom kernel (e.g., a fused mask decoder) is needed.
- The post-distillation plan: how this feeds into exercise-01 (quantization) and whichever deployment exercise targets your surface (exercise-04 / 06 / 07).

## Requirements

1. **Both repos reproduced** — latency / IoU / memory table, 100+ images, honest quality notes.
2. **Latency protocol** from [chapter 04](../04-onnx-and-onnxruntime.md): warm-up, p50/p95/p99, named SKU.
3. **Prompt-type coverage** for FastSAM: at minimum point and (text or box) prompts.
4. **Distillation-recipe YAML** that a training-pipeline-engineer peer could execute without clarifications.
5. **Decision memo** with the measured numbers that justify the choice.
6. **Pointer to follow-on exercise** — which of exercise-01 / 04 / 05 / 06 / 07 picks up the distilled model for the deployment pass.
7. **No training of your own** — the deliverable is the recipe, not the trained student.

## Starter guidance

- Both repos ship easy demo notebooks. Use them for part 2; spend engineering cycles on the recipe and the memo, not on fixing a broken env.
- MobileSAM's reference training script is in its repo (`train_mobilesam.py`-equivalent); FastSAM's distillation is more nuanced because it trains a YOLOv8-seg from scratch on a SAM-derived dataset. The training-pipeline-engineer peer runs the training; your job is the recipe.
- For the deployment-surface comparison, use the public numbers from the two repos' READMEs as *context*, not as your numbers. Your numbers are the ones you measured.
- If your chosen surface is iPhone / Apple, cross-reference the public Core-ML-converted MobileSAM checkpoints available in community model zoos — they may make your "adopt" vs "build" decision an adopt.
- For the text-prompt FastSAM path, know that the "text" interface uses a CLIP matching step after mask proposal; it is slower than point / box.
- Look at related families noted in chapter 03 — EfficientSAM, EdgeSAM, SAM 2 edge variants — for a stretch comparison.

## Acceptance criteria

A reviewer can:

1. Read the part-2 measurements and see both models fairly compared (same images, same SKU, same prompt-types where supported).
2. Read `recipes/sam-distill-<your-choice>.yaml` and understand what the training-pipeline-engineer peer would execute.
3. Read `decision_memo.md` and agree the chosen model is justified by the measured numbers — or push back with a specific counter-argument.
4. Trace the handoffs: training-pipeline-engineer (training), `ai-infra-performance` (any custom kernels), the deployment-exercise pointer (compile / compress / deploy).
5. Verify that the deployment target's SLA appears in the recipe and the memo, not just as context.

## Stretch goals

- **Add EdgeSAM** ([Zhou et al., arXiv:2312.06660](https://arxiv.org/abs/2312.06660)) and **EfficientSAM** ([Xiong et al., arXiv:2312.00863](https://arxiv.org/abs/2312.00863)) to the comparison. Four-way table.
- **Evaluate SAM 2** ([Ravi et al., arXiv:2408.00714](https://arxiv.org/abs/2408.00714)) if your deployment target supports video / interactive segmentation; note that edge SAM 2 distillation is still an active research area.
- **Carry one distilled student through quantization** (exercise-01) and TensorRT / OpenVINO / Core ML / QNN compile (exercise-04 / 06 / 07) end-to-end on your target surface. Produce the measured deployment number, not the recipe number.
- **Challenge-based distillation**: identify three images where your chosen base model fails and add them to a curated distillation mini-batch; argue whether this is a legitimate recipe refinement or test-set leakage.
- **Mask-boundary quality** separately from mIoU: for a segmentation-sensitive use case (medical, industrial defect, visual-effects alpha), report Boundary IoU ([Cheng et al., CVPR 2021, arXiv:2103.16562](https://arxiv.org/abs/2103.16562)) alongside standard mIoU.
