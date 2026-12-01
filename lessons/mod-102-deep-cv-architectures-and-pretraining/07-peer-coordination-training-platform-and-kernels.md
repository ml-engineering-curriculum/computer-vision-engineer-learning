# Peer Coordination — The Training Platform and the Kernel Depth You Do Not Own

## Why this matters

By the time this module's work is being shipped — a DINOv2-class pretraining run on an internal corpus, a multi-node ConvNeXt or Swin fine-tune on hundreds of thousands of labelled images, an int8-quantized export going to a Jetson — you have hit the limits of what one CV Engineer carries alone. Two peer tracks exist to carry the parts you do not: **`training-pipeline-engineer`** (peer, level 25) owns the distributed-training platform; **`ai-infra-performance`** (peer, level 30) owns the deep CUDA / TensorRT kernel work.

A staff-altitude failure mode is to absorb that work silently and ship a slower, more fragile system because you did not involve the peers. This chapter writes the handoff contracts.

## What `training-pipeline-engineer` (peer, L25) owns

The peer's scope is the **distributed-training platform** your backbone pretraining and your large-scale fine-tuning run on. In vendor-language terms:

- **[FSDP](https://pytorch.org/docs/stable/fsdp.html)** (Fully Sharded Data Parallel, PyTorch upstream) — the default at reasonable scale.
- **[DeepSpeed](https://www.deepspeed.ai/)** (Microsoft) — ZeRO stages 1-3, offload, inference engines.
- **[Megatron-LM / NeMo](https://github.com/NVIDIA/Megatron-LM)** (NVIDIA) — tensor-parallel + pipeline-parallel at large-model scale.
- **[TorchTitan](https://github.com/pytorch/torchtitan)** (PyTorch upstream) — the reference distributed-training stack for 2024+ workflows.
- **Cluster orchestration** — SLURM / Kubernetes Volcano / Determined.AI / Ray — plus the artefacts the team actually treats as the job-submission surface.
- **Fault recovery** — checkpoint stride, pre-emption handling, auto-resume.

A staff-level CV Engineer **consumes** this platform. They do not re-design it, they do not pick the sharding strategy, they do not tune the gradient-accumulation schedule. They ship the model, the data, the recipe, the eval target, and the budget — in a contract the peer can submit.

### The training-job contract (the artefact)

The contract has eight required fields. Anything missing is work the peer will do under-specified; anything added is scope-creep onto the CV Engineer's seat. Chapter 06 of mod-108 and chapter 04 of mod-101 touch adjacent contracts; this is the pretraining / fine-tune one.

```yaml
# training-job-contract.yaml — the artefact the CV Engineer hands over

model:
  family: "ViT-L/14 DINOv2-initialised"
  config: ./configs/vit_l_14_dinov2.yaml
  starting_weights:
    registry_tag: timm://vit_large_patch14_dinov2.lvd142m
    sha256: <pin-the-exact-file-hash>

data:
  train_manifest:   s3://cv-platform/datasets/our-corpus/v3.2/train.manifest
  val_manifest:     s3://cv-platform/datasets/our-corpus/v3.2/val.manifest
  dataset_card:     ./datasheets/our-corpus-v3.2.md       # see mod-107
  schema_contract:  ./schemas/perception-dataset-v1.schema.json
  augmentation_cfg: ./configs/augment_v4.yaml
  loader: timm  # or: ffcv / webdataset / NVIDIA DALI

recipe:
  template: fine_tune/vit_llrd_ft_v1.yaml      # from the transfer-learning standard
  overrides:
    epochs: 60
    base_lr: 1.5e-4
    layer_decay: 0.75
    batch_size_global: 4096
    bf16: true
    gradient_clip: 1.0

objective:
  primary_metric: "top-1 on val/our-corpus-v3.2"
  success_threshold: ">= 86.5"                 # bootstrap CI reporting required
  secondary_metrics:
    - "per-slice mAP on slices in ./slices/v1.yaml"
    - "ImageNet-1k zero-shot linear probe"

budget:
  wall_clock_hours_max: 48
  gpu_hours_max: 4000
  surface: "A100-80GB x 64"                    # or H100 x N, etc.

reproducibility:
  seed: 42
  deterministic: true
  record_checkpoints_every_n_steps: 2000
  record_ema_separately: true

ownership:
  cv_engineer: <name>                          # authors contract, reviews result
  training_pipeline_engineer: <name>           # owns execution, platform, infra
  senior_ml_engineer: <name>                   # on-call during the run

handoff_back:
  checkpoint_published_to_registry: true
  tag_template: "fine_tune/<model>/<objective>/<date>"
  eval_report_pushed_to: s3://cv-platform/eval/v3.2/<run-id>/
```

The CV Engineer owns every field above the `ownership` line. The peer owns the sharding strategy, the activation-checkpointing budget, the gradient-accumulation schedule, the fault-recovery policy, the exact cluster reservation, the DataLoader worker tuning, and the per-node throughput. Those do not appear in the contract because they are the peer's craft.

### What to confirm with the peer before submitting

- **Platform capability vs the model.** For DINOv2-scale pretraining, FSDP works on 64-256 GPUs of A100 / H100. For ViT-g/14 or ViT-H/14 at 1024² inputs, the peer may need to enable tensor parallelism — confirm feasibility, do not assume it.
- **Checkpoint format.** The registry format and the platform's native format may differ. The peer owns translation; the CV Engineer owns pinning the registry-side schema.
- **Reproducibility guarantees.** For launch-review submissions (mod-108), deterministic mode may matter. For exploration, it is a performance tax. Decide before the run.
- **Evaluation hooks.** The peer runs the training loop; the CV Engineer owns the eval harness that runs inside it. Agree on the interface — subprocess, imported function, in-process callback.

### What *not* to try to carry yourself

- Writing a custom FSDP wrapper for a new attention variant.
- Hand-tuning gradient-accumulation to squeeze a pretraining run into a small cluster.
- Writing a torch.compile compilation cache for the training loop.
- Writing custom pipeline-parallel schedules.

Every item above is weeks of work in the peer's domain. Escalate; do not absorb.

## What `ai-infra-performance` (peer, L30) owns

The peer's scope is the **kernel / fused-op / compiler depth** under your training and (more often) your inference path. In vendor-language terms:

- **CUDA kernel authoring** — hand-written CUDA or CUTLASS when a standard op is latency-dominant.
- **Fused ops** — fused LayerNorm + residual, fused attention, fused QKV projection; integration with PyTorch 2 compile and Triton.
- **[FlashAttention](https://github.com/Dao-AILab/flash-attention)** — v1 / v2 / v3 integration and version-pinning.
- **TensorRT plugins** — when a model uses an op TensorRT does not natively support, the peer authors the plugin.
- **CUDA Graphs** — latency-hiding for small-batch inference on GPU.
- **[torch.compile / Inductor](https://pytorch.org/tutorials/intermediate/torch_compile_tutorial.html)** depth — graph breaks, dynamic shape handling, backend selection.

Where the CV Engineer meets the peer:

- When a chosen backbone (chapter 02) uses an attention variant or activation function that does not export cleanly to the target inference stack. Example: a shifted-window attention on Jetson that does not have a TensorRT reference.
- When a pretraining job is dominated by a specific op's latency and PyTorch 2 compile does not fix it.
- When the mod-109 int8 / int4 compression path needs a custom quantization kernel to hit accuracy.

The handoff is simpler than the training-platform one. The CV Engineer brings:

- The model, with the exact op surface that is the bottleneck.
- The surface (e.g., "Jetson Orin, TensorRT 10, FP16, batch 1-4").
- The latency target and the current gap.
- A reproducible benchmark the peer can iterate against.

The peer owns the kernel. **The CV Engineer does not write the kernel.**

### When to *not* escalate

If the model exports cleanly to the target stack with standard operators and PyTorch 2 compile is producing acceptable latency, the peer does not need to be involved. Reserve their time for the cases the stock path cannot answer. Over-escalation burns their quarter on work that would have resolved itself.

A good triage question before pinging the peer: "Have I run `torch.compile`, replaced plain attention with FlashAttention, and confirmed the op surface via `torch.onnx.export(..., verbose=True)`?" If not, do that first.

## Co-signed artefacts

Two artefacts are co-signed across the three roles. Clarity on who carries the pen, who reviews, and who approves saves a review cycle.

### 1. The training-job contract (above)

- **CV Engineer:** author the contract.
- **`training-pipeline-engineer`:** review feasibility, approve for execution, own infra.
- **`senior-ml-engineer` (L30):** on-call during the run.

### 2. The compressed-model export + deploy contract (preview of mod-109)

- **CV Engineer:** specify target surface, latency / accuracy envelope, quantization budget, fallback.
- **`ai-infra-performance`:** author custom kernels / plugins where needed; sign off on the final engine.
- **`senior-ml-engineer` (L30):** run the production deploy.

Full contract template lives in [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment/).

## Anti-patterns to avoid

- **Carrying the peer's work silently** — "I'll just set up FSDP myself this once." This is how organisational scope creeps, not how you build leverage. If the platform does not exist yet, escalate to a staff-ML / infra decision; do not shadow-build.
- **Under-specifying the contract** — "fine-tune this backbone on our data" is not a contract. Every field in the YAML above exists because a real run has hit a problem the absence of that field caused.
- **Over-specifying what the peer owns** — telling `training-pipeline-engineer` to use ZeRO-2 vs ZeRO-3 is their decision. State the model, the data, the budget; let them pick the strategy.
- **Delaying the kernel conversation** — if a model your team committed to does not export cleanly, pinging `ai-infra-performance` at the end of the quarter is late. Involve them at architecture-review time.

## Exercise preview

Exercise 06 asks you to write the training-job contract for a real scenario (fine-tune of a chosen backbone on a chosen dataset). The acceptance criterion is that `training-pipeline-engineer` could submit it as a job without asking you a clarifying question.

## Summary

- `training-pipeline-engineer` (peer, L25) owns the distributed-training platform; the CV Engineer owns the job contract (model, data, recipe, eval, budget, ownership).
- `ai-infra-performance` (peer, L30) owns deep CUDA / TensorRT / torch.compile depth; the CV Engineer brings the model, the surface, the latency gap.
- Both peers get a well-specified contract, not a vague request. The eight-field YAML in this chapter is the artefact.
- Staff altitude is co-signing — "I own X; I ship it to you with these fields filled in; you own Y; I approve the result." Not "I own X-and-Y."
- Over-escalation burns the peer's quarter; under-escalation ships fragile systems. Chapter 05's fine-tune template tells you where the boundary usually sits.
