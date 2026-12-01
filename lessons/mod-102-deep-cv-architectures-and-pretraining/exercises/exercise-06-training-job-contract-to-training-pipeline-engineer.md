# exercise-06: Training-Job Contract to `training-pipeline-engineer`

**Estimated effort:** 2 hours.

## Objective

Write a complete **training-job contract** — the eight-field YAML from chapter 07 — that `training-pipeline-engineer` (peer, L25) could submit as a distributed-training job without asking you a clarifying question. The scenario is a backbone pretraining or a production-scale fine-tune of your choice. The artefact is the exact shape of handoff a staff-altitude CV Engineer is expected to produce every time a non-trivial training run moves off their laptop and onto the cluster.

## Prerequisites

- Chapter 07 (peer coordination) of this module — the eight-field contract template.
- Chapter 06 (transfer-learning standard) for the recipe templates the contract references.
- Chapter 05 (fine-tune recipes) for the LLRD / scheduler / augmentation templates.
- Optional: skim the [`training-pipeline-engineer-learning`](../../../../training-pipeline-engineer-learning) curriculum to see what the peer actually owns at L25 — this gives you a clearer sense of where to stop authoring vs defer.

## Problem statement

Pick **one** job below. Write the full contract. Both the job description and the contract should be reproducible without further Q&A.

- **A. DINOv2 fine-tune.** Fine-tune `vit_large_patch14_dinov2.lvd142m` on an in-house 2M-image classification corpus (500 classes). Target: 90 epochs, 1024 global batch, A100-80GB × 64, BF16.
- **B. ConvNeXt-B dense-task fine-tune.** Fine-tune `convnext_base.fb_in22k_ft_in1k` with a Mask2Former head on a 400k-image instance-segmentation corpus (120 classes). Target: 50 epochs, 32 global batch, A100-80GB × 32, FP16.
- **C. Domain MAE pretraining.** Pretrain a ViT-B/16 MAE from scratch on a 1.5M-image unlabelled in-domain corpus (say satellite imagery or industrial defect imagery). Target: 400 epochs, 4096 global batch, A100-80GB × 128, BF16.
- **D. Swin-B detection fine-tune.** Fine-tune `swin_base_patch4_window7_224.ms_in22k` with a DINO-DETR head on a 700k-image detection corpus (300 classes). Target: COCO-style 3× schedule, 32 global batch, H100 × 24, BF16.

## Requirements

Your contract must populate every field in the chapter 07 YAML template:

1. **`model`** — family, config path, starting weights (registry tag + sha256 placeholder).
2. **`data`** — train/val manifests, dataset card, schema contract, augmentation config, loader choice.
3. **`recipe`** — template reference (`fine_tune/vit_llrd_ft_v1.yaml` or equivalent) plus any overrides.
4. **`objective`** — primary metric, success threshold with CI expectation, secondary metrics.
5. **`budget`** — wall-clock, GPU-hours, surface (hardware × count).
6. **`reproducibility`** — seed, determinism, checkpoint cadence, EMA handling.
7. **`ownership`** — named CV Engineer, named training-pipeline-engineer, named senior-ml-engineer on-call.
8. **`handoff_back`** — how the resulting checkpoint lands in the registry, where the eval report goes.

Alongside the YAML, write a **short companion memo (one page max)** with three sections:

- **What is in this job.** The business / task context. Two paragraphs.
- **Why these numbers.** Reference the chapter in which each non-default knob was decided (e.g., "batch 1024 — chapter 05 ViT template default"; "LLRD 0.75 — chapter 05, MAE-fine-tune norm"; "90 epochs — chapter 05 says 50-100 for ViT fine-tune, chose 90 because validation plateaued at 72 in the exercise-02 sweep").
- **What is not in this contract.** Three to five things you explicitly do *not* decide here — sharding strategy, activation checkpointing, grad-accumulation, cluster reservation, pre-emption-recovery policy — and name them as the peer's call per chapter 07.

## Starter guidance

- **Copy the template literally.** Resist the temptation to rename fields or re-shape the YAML. The template exists so that the peer's job-submission tool can parse it mechanically; divergence is friction.
- **Pin every reference.** Every registry tag, every config path, every augmentation config, every eval slice list should be a real string, not `TBD`. Where a real string does not exist yet in your scenario, write `<will-be-produced-by-...>` and name who produces it.
- **Over-specify the objective.** The `primary_metric`, the `success_threshold`, and the `secondary_metrics` should be enough for the peer to reject the run without you being in the room if the numbers come back short. "Good mAP" is not a threshold.
- **Under-specify the sharding.** You should not say "use FSDP ZeRO-3 with activation checkpointing on layers X-Y." That is the peer's craft. If your contract has that, delete it.
- **Chapter 06's transfer-learning standard** is where you pull the recipe-template version tag from. If it does not exist yet for your scenario, authoring it is a prerequisite — exercise 05 produces it.
- **Chapter 07's `ai-infra-performance` note** — in the companion memo, if any field of the job touches a custom kernel (very unlikely for a stock ViT / ConvNeXt / Swin fine-tune), name it. Otherwise say "no `ai-infra-performance` engagement expected; stock PyTorch 2 + FlashAttention path."

## Acceptance criteria

The contract is complete when:

- The YAML passes the hand-wavy parsing test: another CV Engineer could `yq` it and understand every value.
- Every non-default knob has a reference to the chapter + section in this module (or in the sibling modules) where its value is justified.
- The ownership block names three people; "owner: TBD" is not acceptable.
- The companion memo's "what is not in this contract" section lists at least three things that are explicitly not in your scope. If it is empty, you are absorbing the peer's work.
- A reviewer playing the `training-pipeline-engineer` role can read the contract + memo and (a) agree to submit the job as specified or (b) raise exactly the right objections (budget vs model size mismatch, missing eval harness interface, etc.) — but not objections about ambiguity.
- The success-threshold is tight enough that the peer can let the run fail without re-opening the contract.

A useful self-check: imagine the peer asks you "what if the dataloader is the bottleneck?" The contract should either name the loader (webdataset / DALI / ffcv) or hand the question explicitly to the peer. "I don't know" is fine as long as it is written down.

## Stretch goals

- Write a **failure-recovery appendix** to the contract: what happens if the job pre-empts at epoch 40? Who resumes it, from which checkpoint, with which eval gate? This is often where real contracts fail silently in production.
- Write the **eval-harness interface** the peer calls during training (subprocess / imported function / in-process callback). Make it specific enough that both the CV Engineer and the peer can test against it.
- Write a **joint review agenda** (half-page) for the kickoff meeting between you, the `training-pipeline-engineer`, and the on-call `senior-ml-engineer`. What decisions must be nailed down at the meeting; what can be decided asynchronously.
- Produce the **second job in sequence**: after this fine-tune completes, what is the downstream job (quantization + export for deploy)? Point at mod-109's compressed-model export contract (which does not yet exist in this curriculum but will) and sketch the first draft of its interface.
