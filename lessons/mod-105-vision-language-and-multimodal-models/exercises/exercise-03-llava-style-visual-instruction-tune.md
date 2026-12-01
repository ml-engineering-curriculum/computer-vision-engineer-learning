# exercise-03: LLaVA-Style Visual Instruction Tune

**Estimated effort:** 3 hours of hands-on wall-clock (the actual training run is longer; design the run so it fits a single-GPU overnight budget).

## Objective

Produce a **small, reproducible visual instruction fine-tune** of an open-weights VLM on a domain task, running the full chapter 03 recipe end-to-end:

1. Prepare an instruction dataset (public mix + synthetic + domain gold).
2. Pick a trainable-parameter configuration (projector-only / LoRA / full).
3. Train for one epoch.
4. Evaluate against the base model on a held-out eval set, including a POPE-style hallucination check.
5. Ship the one-page handoff doc that chapter 03 defined for the `fine-tuning-engineer` peer.

The point of this exercise is not to beat state-of-the-art; it is to **run the entire recipe honestly** so that when you execute it at scale on real product data, every step is already muscle memory.

## Prerequisites

- Chapters 02 (VLM families) and 03 (visual instruction tuning).
- `transformers`, [`peft`](https://github.com/huggingface/peft), [`trl`](https://github.com/huggingface/trl), `accelerate`, `datasets`, `bitsandbytes`, `torch`.
- A single GPU with ≥ 24 GB VRAM is enough for a 2B-class VLM + LoRA; for 7B class, use QLoRA with 4-bit base weights + LoRA adapters, or a multi-GPU node.

## Problem statement

Pick **one** of two tracks.

### Track A — public-dataset domain (recommended)

Pick a public visual QA dataset with a narrow domain and a clean format. Good options:

- **[ScienceQA](https://scienceqa.github.io/)** ([Lu et al., NeurIPS 2022, arXiv:2209.09513](https://arxiv.org/abs/2209.09513)) — multimodal science QA with diagrams.
- **[ChartQA](https://arxiv.org/abs/2203.10244)** — chart question-answering.
- **[DocVQA](https://arxiv.org/abs/2007.00398)** — document question-answering.
- **[OCRBench](https://github.com/Yuliang-Liu/MultimodalOCR)** — OCR benchmark; use the training split for fine-tune.

Fine-tune the chosen VLM to specialise on this domain.

### Track B — your own domain

Collect 100–300 image-question-answer triples on a domain of your choice (product photos, satellite tiles, museum artefacts, cooking photos, floor plans — anything with a clean specialised vocabulary). Format them into the VLM's chat template.

## Required steps

### Step 1 — Dataset preparation

Build `train.jsonl` and `eval.jsonl` with records like:

```json
{
  "image": "path/to/image.png",
  "messages": [
    {"role": "user", "content": "What is the SKU on the box?"},
    {"role": "assistant", "content": "ABC-12345-X"}
  ]
}
```

Rules:

- **Train / eval split pinned**: the eval set images **never** appear in training.
- **Negative data included**: at least 10% of training examples have a "I cannot see X" or "This is not visible" answer. Chapter 03's rule: without these, the model always hallucinates.
- **Format consistency**: when the task has a canonical output format (e.g., SKU = 10 chars, chart answer = a number), enforce it in your gold labels.
- Document the composition in `data_card.md` — how many examples, how collected, licensing.

### Step 2 — Pick the fine-tune recipe

Pick one of **A / B / C** from chapter 03:

- **A — projector-only.** Fine-tune only the vision→LLM projector/adapter. Fast; limited capacity.
- **B — LoRA on LLM + projector-full.** Vision encoder frozen. **The default recommendation.** Rank 16 or 32; `alpha = 2 * rank`; target all linear layers of the LLM.
- **C — Full-parameter fine-tune.** Everything unfrozen. Overkill for this exercise; only pick if you have the compute.

Pin hyperparameters in `train_config.yaml`:

```yaml
model: Qwen/Qwen2-VL-2B-Instruct   # or PaliGemma-3B-pt-224, LLaVA-NeXT-Mistral-7B
recipe: lora_on_llm
lora:
  r: 16
  alpha: 32
  dropout: 0.05
  target_modules: all-linear
frozen:
  vision_encoder: true
  llm_base: true          # LoRA adapts; base weights frozen
  projector: false
optim:
  lr_projector: 2e-5
  lr_lora: 2e-4
  scheduler: cosine
  warmup_ratio: 0.03
  epochs: 1
  grad_accum: 4
  per_device_batch_size: 2
preprocessing:
  image_tokens_per_image_max: 1024
  resolution_policy: native-dynamic
```

### Step 3 — Train

Use `trl.SFTTrainer` or Hugging Face's `Trainer` with the VLM's data collator. Save `trainer_state.json` + `loss_curve.png` as artefacts.

Validate before full training:

- A **1-step overfit test** on a batch of 2 examples should drive loss toward zero in 50 steps. If it doesn't, your loss masking is wrong (common bug).
- Confirm the loss is **masked to the assistant tokens only** — print the attention mask for one example and verify by eye.

### Step 4 — Evaluation

Build two eval splits:

- **Task eval** — held-out from your dataset. Report exact-match accuracy or BLEU / ROUGE / F1 depending on the task format.
- **Hallucination guard** — subset of POPE (POPE-pop, 500 examples). Report Accuracy, F1, and **yes-ratio**. Chapter 05's rule: a large yes-ratio shift means your model is hallucinating more.
- **Generalist stability** — run the base model and the fine-tuned model on 50 MMBench or MMBench-dev questions. Report whether the generalist number regressed by more than 2 points (if yes, write it up as a risk).

### Step 5 — Handoff doc

Write the one-page `handoff-to-fine-tuning-engineer.md` from chapter 03's template. Fill in all fields with real numbers from your run.

## Requirements

1. All code lives in one repo with a pinned `requirements.txt`.
2. `python train.py --config train_config.yaml` and `python eval.py --ckpt out/final` are the two commands a reviewer runs.
3. The fine-tuned model **beats the base model on the task eval** by a meaningful margin (≥ 5 pp on exact-match, or ≥ 3 pp on F1). If it does not, diagnose and document what went wrong — a failed fine-tune honestly diagnosed is a pass; a failed fine-tune glossed over is a fail.
4. POPE-pop yes-ratio shifts by less than ±0.05 from base. If it doesn't, call it out as "hallucination regression" and propose a mitigation (more negative data, lower LR, fewer epochs).
5. MMBench-dev generalist delta ≤ 2 pp. If it isn't, this is the "text-only / generalist regression" risk from chapter 06.
6. The handoff doc exists and is complete; no `TBD` / `?` placeholders.

## Starter guidance

- **Chat template is load-bearing.** Use `tokenizer.apply_chat_template(..., add_generation_prompt=False)` to format training examples. The `add_generation_prompt=True` form is for inference, not training.
- **Loss mask must exclude the user turn and the image tokens.** `trl.SFTTrainer` handles this via `DataCollatorForCompletionOnlyLM` (text-only) or the VLM-specific collator. Verify with a print of `input_ids[labels != -100]` for one example.
- **Start with 2B models.** PaliGemma-3B, Qwen2-VL-2B, SmolVLM — all fit on a single 24 GB GPU with LoRA and run a 1-epoch 1K-example fine-tune in < 2 hours. Debug the recipe at this scale; graduate to 7B when the recipe works.
- **Image-token budget is real.** PaliGemma at 224px uses 256 image tokens; Qwen2-VL native-dynamic can push into 4K image tokens at high resolution. Pin `image_tokens_per_image_max` and observe actual values in a sampling of training batches.
- **Use QLoRA (`load_in_4bit=True`) for 7B+** — bitsandbytes 4-bit base + bf16 LoRA adapters fits the training run in ~16 GB VRAM. The [QLoRA paper](https://arxiv.org/abs/2305.14314) is required reading; the [`peft`](https://github.com/huggingface/peft) docs have cookbooks.
- **Hugging Face VLM fine-tuning guides.** The [LLaVA-NeXT fine-tune notebook](https://github.com/huggingface/notebooks) and the [PaliGemma fine-tune tutorial](https://huggingface.co/blog/paligemma) are the cleanest references.

## Acceptance criteria

A reviewer can:

1. Clone the repo, `pip install -r requirements.txt`, run the train + eval commands, and reproduce (within noise) the numbers in `handoff-to-fine-tuning-engineer.md`.
2. Read the data card and the training config and know exactly what model, data, and recipe produced the fine-tune.
3. Verify the loss mask by running the single-example debug script (`python scripts/debug_loss_mask.py --example 7`).
4. Read the handoff doc and understand which open questions you are escalating to the `fine-tuning-engineer` peer.
5. Spot-check 10 fine-tuned-model outputs on the eval set and agree they look qualitatively better than the base-model outputs on the same inputs.

Self-check: if the base model was already 80% accurate on your task and your fine-tune is 82%, do you honestly need to fine-tune, or should you be investing in the prompt / data side? Chapter 03's rule: the fine-tune is a hammer; make sure the problem is a nail.

## Stretch goals

- **Compare two recipes side by side.** Train recipe A (projector-only) and recipe B (LoRA) on the same data; report the quality / compute trade. Chapter 03 claims B wins on most domain tasks; confirm or refute on yours.
- **Rank sweep.** Train three LoRA variants with `r ∈ {8, 16, 32}`; plot task-eval vs rank. The curve is usually flat past r=16; confirm on your task.
- **Text-only replay.** Run 100 IFEval or MMLU prompts through your fine-tuned VLM with **no image** and compare the text-only answer quality against the base LLM. This is the "text-only regression" check chapter 06 asks for; make it part of your handoff doc.
- **Preference-pair bootstrapping.** Generate 50 pairs of `(prompt, winner_response, loser_response)` from your fine-tune's outputs. Hand these to `fine-tuning-engineer` as the kickoff dataset for a DPO stretch — this is the clean peer-boundary artefact chapter 03 described.
- **Serving stub.** Package the final checkpoint behind a FastAPI endpoint that respects the preprocessing SHA and loads the LoRA adapters on top of the base model at startup. Measure cold-start and steady-state latency at p50 / p95.
