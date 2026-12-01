# Visual Instruction Tuning and the VLM Fine-Tune Recipe

## Why this matters

Picking a VLM backbone (chapter 02) is the first half of shipping a visual-language product; **adapting it to your domain** is the second. You have three shaped asks that land on the CV engineer's desk:

1. "The off-the-shelf VLM is 70% right on our data; make it 90%."
2. "Teach it a new output format — structured JSON, a specialised grounding schema, a custom OCR convention."
3. "Add a new capability — read the kind of charts our users send, understand our CAD drawings, recognise our product SKUs."

All three are variations of the same recipe: **visual instruction tuning** on a curated `(image, prompt → response)` dataset, with carefully chosen degrees of freedom (full parameter fine-tune, projector-only, LoRA, or something in between).

This chapter pins the recipe at CV-engineer depth and names the boundary to the `fine-tuning-engineer` peer who owns the deep post-training (PEFT techniques beyond LoRA, RLHF, DPO, preference data curation) — the stuff that gets product-specific, deep, and nasty.

## What visual instruction tuning actually is

LLaVA (Liu et al., 2023; chapter 02) coined the term. The ingredients:

- A **base VLM** — a pretrained vision encoder + projector + LLM. The projector has been trained on image-caption alignment (or arrives pretrained from an open-weights checkpoint).
- A **visual-instruction dataset** — triples of `(image, instruction, response)`. The instruction is a natural-language prompt about the image; the response is the desired answer.
- Standard **autoregressive language-modelling loss on the response only** — the image tokens, the system prompt, and the user instruction are context; the loss fires on the assistant's reply.

That is literally it. The entire LLaVA-1.0 recipe is "convert the vision encoder output to language tokens through a projector; put image tokens + instruction into the LLM's context; run cross-entropy on the response tokens; backprop into whichever parameters you declared trainable."

What looks easy at the loss level is hard everywhere else. The three operational loops you have to run well are **dataset preparation**, **image-token budgeting**, and **trainable-parameter selection**.

## Dataset preparation — the single biggest lever

LLaVA bootstrapped its 158K-example instruction set by prompting GPT-4 with **captions + bounding-box labels** from COCO and asking it to generate three types of responses:

- **Conversation** — multi-turn dialogue about the image.
- **Detailed description** — one long structured description.
- **Complex reasoning** — questions requiring step-by-step inference.

Three practical shapes have crystallised since:

### Shape 1 — Synthetic instruction data (LLaVA-style)

Use an existing strong VLM (GPT-4V, Claude, Qwen2-VL, LLaVA-1.5) as a **data generator**. Feed it your images; prompt it to produce `(instruction, response)` pairs. This is the fastest way to bootstrap but inherits the generator's biases (and its hallucinations — POPE, chapter 05, exists for a reason).

Practical hygiene:

- Mix question types deliberately — do not let the generator over-produce one shape.
- Hand-label a few hundred examples as a **gold set**; evaluate the generator's agreement with the gold before scaling the generation pipeline.
- Filter generations: shortness filters catch degenerate outputs; vision-language consistency filters (re-run the generated QA through a judge VLM) catch hallucinated references.

### Shape 2 — Repurposed public datasets

VQAv2, GQA, OK-VQA, TextVQA, ChartQA, DocVQA, ScienceQA, OCR-VQA, A-OKVQA, RefCOCO (grounding), Visual Genome — each already provides `(image, question, answer)`. Format them into the chat template, join into the mix, train. [LLaVA-1.5's instruction mix](https://arxiv.org/abs/2310.03744) made this practice explicit; most modern open-weights VLMs do some version of it.

### Shape 3 — Domain-specific gold data

For the "make the VLM work on our actual data" ask, there is no substitute for 1K–10K hand-curated examples **on your traffic**. This is the expensive step. A few heuristics:

- **One canonical format** per task. "What is the SKU in this image?" → always a 10-character SKU, no prose padding. The model learns the format quickly and learns the content less quickly; make the format cheap.
- **Negative data too.** If the model should answer "I cannot see a SKU" when no SKU is visible, half your data needs to be no-SKU images with that answer. Otherwise the model always hallucinates a SKU.
- **Difficulty stratification.** Easy / medium / hard splits of your gold set, tracked separately through training, catch regressions.

### The right mix

The practical default is **all three in the same training run** — a base of repurposed public data (keeps the VLM's generalist capability from collapsing), a layer of synthetic instructions (teaches new formats), and a top of domain gold data (teaches the new task). LLaVA-1.5 and LLaVA-NeXT's mixes are good reference compositions — read the dataset cards.

## Image-token budget — the hyperparameter nobody documents

Chapter 02 pinned the per-family token counts. For fine-tuning, three questions:

1. **How many tokens per image at train time?** A 2880-token LLaVA-NeXT setting is expensive — 4× the VRAM of a 576-token LLaVA-1.5 setting at the same batch size. Train at the resolution you will serve at; mismatches hurt.
2. **How many images per example?** Single-image is still the default for fine-tunes; interleaved / multi-image fine-tuning (IDEFICS2, LLaVA-NeXT-Interleave) multiplies the per-example token count linearly.
3. **What is the LLM's context budget?** A 32k-context LLM has room for one large AnyRes image (~2880 tokens) + a few-thousand-token instruction + response. A long chat history + a document image can blow the budget silently.

At serving time:

```
tokens_per_request =  len(image_tokens)
                    + len(system_prompt_tokens)
                    + len(instruction_tokens)
                    + len(response_tokens)
                    ≤ context_window
```

Fine-tune with the **same tokens-per-image policy** (resolution, tiling, aspect-ratio handling) you will serve with. Divergence here is one of the common "fine-tuned VLM works in training, disappoints in production" failures.

## Trainable parameters — the three recipes

Given a `(vision_encoder, projector, LLM)` triple, the practical options differ by what gets gradient updates:

### Recipe A — Projector-only tune

Train the projector (MLP or Q-Former); freeze vision + LLM. This is what LLaVA-1.0 did for its stage-1 pretraining. Cheap, fast, and the right first thing to try when the ask is "align a new vision encoder to this LLM." Rarely the right choice for the "teach a new task" ask — the projector capacity is small.

### Recipe B — Projector + LoRA on the LLM

Projector is full-parameter trainable; the LLM gets low-rank adapters ([Hu et al., ICLR 2022, arXiv:2106.09685](https://arxiv.org/abs/2106.09685)). Freeze the vision encoder. This is the shipping default for most domain fine-tunes.

Key knobs — CV-engineer defaults, confirm with [Hu et al.] and the `peft` library ([`huggingface/peft`](https://github.com/huggingface/peft)):

- **Rank `r`** — 16 or 32 for serious fine-tunes; 8 for exploratory runs. [QLoRA (Dettmers et al., NeurIPS 2023, arXiv:2305.14314)](https://arxiv.org/abs/2305.14314) is a load-bearing variant when the LLM is 7B+ and the GPU is modest.
- **`alpha`** — typically `2r` as a starting scale.
- **Target modules** — all linear layers (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` on a Llama-family LLM). Target-only-QKV is an older convention that under-performs.
- **`lora_dropout`** — 0.05 is a safe default.

The LLM freezes preserve text-only behaviour, which matters when the product has a separate text path. Vision-encoder freezes are the right default unless you have strong evidence that the vision tower is wrong for your domain.

### Recipe C — Full-parameter fine-tune

Everything unfrozen. Requires 8× the VRAM of the LoRA path, requires more data to not catastrophically forget, and is the right recipe only for the "we are forking the model for our domain" ask. LLaVA-1.5 and -NeXT were full-parameter fine-tunes on top of a frozen vision encoder; Qwen2-VL and InternVL also full-parameter-tune the LLM + the projector + sometimes the vision tower in staged phases.

Vision-encoder-trainable or vision-encoder-frozen is the next axis:

- **Frozen vision encoder** — the default. The vision tower was pretrained on hundreds of millions of image-text pairs; your 10K domain examples will corrupt it, not improve it.
- **Unfrozen vision encoder** — only if you have strong evidence that domain shift is in the visual features (e.g., overhead satellite imagery, medical modalities) and you have enough data to not overfit. Usually a small learning rate (10× lower than the LLM's LR) is the right discipline.

### The decision table

| Ask | Recipe | Rough data budget | Rough compute |
|---|---|---|---|
| New vision encoder, align to existing LLM | A (projector-only) | 100K–1M captions | 1 node-hour at 7B scale |
| Domain fine-tune (OCR / chart / product QA on your data) | **B (LoRA)** | **5K–50K instructions** | **8 node-hours at 7B scale** |
| Fork the model for a vertical | C (full) | 100K+ instructions | days of multi-node training |
| Add a new output format (grounding schema, JSON contract) | B (LoRA), small epochs | 1K–10K curated examples | 1–4 node-hours |

Numbers are order-of-magnitude. The `fine-tuning-engineer` peer owns the precise recipe once scale or capability demands it.

## The handoff to `fine-tuning-engineer` (peer, level 30)

The CV engineer is expected to **ship a VLM fine-tune** — projector-only pretraining, LoRA / QLoRA, mix-of-public-data + domain gold — with enough skill to produce a measurable quality win and hand off a clean experiment. The deep post-training stack is a peer's house. The boundary:

**CV engineer owns:**

- The visual-instruction-tuning data pipeline (public mixes + synthetic + domain gold).
- Image-token budget / preprocessing / resolution policy.
- First-pass SFT and LoRA recipes on the chosen backbone.
- The eval on CV-specific benchmarks (chapter 05) and the task's internal eval set.

**`fine-tuning-engineer` owns (and you escalate to them for):**

- **Preference data collection + DPO / IPO / KTO** on VLM outputs ([Rafailov et al., NeurIPS 2023, arXiv:2305.18290](https://arxiv.org/abs/2305.18290); [Ethayarajh et al., arXiv:2402.01306](https://arxiv.org/abs/2402.01306)).
- **RLHF** — PPO, reward-model training, KL-regularised policy optimisation.
- Advanced **PEFT** variants beyond LoRA — [DoRA (Liu et al., ICML 2024, arXiv:2402.09353)](https://arxiv.org/abs/2402.09353), adapter composition, mixture-of-LoRA routing.
- Hallucination-reduction fine-tuning recipes (RLHF-V, POVID, or whatever this quarter's SOTA is on the open side).
- Catastrophic-forgetting mitigation (replay buffers, EWC, continual learning tooling).

The handoff artefact from CV engineer to `fine-tuning-engineer` is a clean document (one page is enough):

```
Backbone               : qwen2-vl-7b-instruct
Dataset                : our-mix-v3 (public_mix: 60%, synthetic: 20%, gold: 20%)
                         300K total examples, train/val/eval split pinned
Preprocessing          : qwen2-vl processor, native dynamic resolution, ≤ 4096 image tokens
Trainable parameters   : projector (full) + LLM LoRA (r=32, alpha=64, all-linear, dropout=0.05)
                         vision encoder frozen
Hyperparameters        : lr=2e-5 (projector), 2e-4 (LoRA); cosine schedule; 1 epoch
                         global batch = 128 (per-device 2 × grad-accum 8 × 8 GPUs)
Eval                   : MMMU-val 48.3 → 51.1; our-internal-eval 72% → 84%
                         POPE-pop F1 stable; MMBench stable.
Open asks              : hallucination on long free-form answers;
                         preference-pair collection recipe for DPO.
```

The handoff doc is the thing that keeps the peer-boundary clean. Write it before the hand-off conversation, not during it.

## Pitfalls that keep showing up

- **Forgetting the system prompt / chat template.** Every VLM has its own chat template; mismatches silently kill performance. Use `tokenizer.apply_chat_template` (Hugging Face) or the family's canonical template; do not hand-roll.
- **Using the wrong image preprocessing.** Mentioned in chapter 01, worth saying again — the preprocessor is pinned to the checkpoint; mismatches silently halve your accuracy.
- **Loss on the whole conversation.** The loss must mask image tokens + user turns and only fire on assistant turns; the default LLaVA recipe does this, but hand-written training loops miss it.
- **Training resolution ≠ serving resolution.** Fine-tune at 448×448, serve at 336×336 → quality drops. Pin the policy end-to-end.
- **Catastrophic forgetting on text-only tasks.** Especially with full-parameter tunes. Mix in a small percentage of text-only instruction data if your product has a text-only path. [The `nlp-engineer` peer's eval harness catches this early.]
- **Overfit on the format, under-fit on the content.** Easier to teach a model to output `{"sku": "..."}` than to teach it to *read* the SKU. The gold-data negative split is what catches this.
- **Validation / test leakage via synthetic data.** If the generator saw your eval set, your eval is compromised. Freeze eval images out of the generator's prompt pool.

## Where the lab exercises land

The paired exercises in this module (`exercises/exercise-03-llava-style-visual-instruction-tune.md`) walk a CV engineer through the end-to-end recipe on a realistic small-scale dataset — 2–3 days of wall-clock on a single multi-GPU node.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Liu et al. — [LLaVA / Visual Instruction Tuning (NeurIPS 2023, arXiv:2304.08485)](https://arxiv.org/abs/2304.08485) | The recipe end-to-end | 90 min |
| Liu et al. — [LLaVA-1.5 (arXiv:2310.03744)](https://arxiv.org/abs/2310.03744) | The refined instruction mix | 60 min |
| Hu et al. — [LoRA (ICLR 2022, arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) | The dominant PEFT technique | 60 min |
| Dettmers et al. — [QLoRA (NeurIPS 2023, arXiv:2305.14314)](https://arxiv.org/abs/2305.14314) | 4-bit + LoRA fine-tuning; what makes 7B+ VLM fine-tunes practical | 60 min |
| Rafailov et al. — [DPO (NeurIPS 2023, arXiv:2305.18290)](https://arxiv.org/abs/2305.18290) | The preference-tuning technique you hand off to `fine-tuning-engineer` | 60 min |
| Hugging Face [`peft`](https://github.com/huggingface/peft) + [`trl`](https://github.com/huggingface/trl) docs | The practical tooling layer | 90 min |
| Hugging Face [`transformers` VLM fine-tuning guides](https://huggingface.co/docs/transformers/main/model_doc/llava_next#finetuning) | Canonical fine-tune reference code for LLaVA-NeXT, Qwen2-VL, PaliGemma | 60 min |
| Sun et al. — [RLHF-V for VLM hallucination (CVPR 2024, arXiv:2312.10665)](https://arxiv.org/abs/2312.10665) | What the peer handoff looks like on hallucination reduction | 45 min |

## Summary

- Visual instruction tuning is LM cross-entropy on `(image, instruction, response)` triples with the response as the loss target — the architecture is the only thing visual about it.
- The three levers are the **instruction dataset** (public mix + synthetic + domain gold), the **image-token budget** (pinned to serving), and the **trainable-parameter set** (projector-only / LoRA / full).
- LoRA with rank 16–32 on all linear layers of the LLM, projector-full, vision-frozen is the right shipping default for a domain fine-tune.
- The CV engineer ships the SFT + PEFT recipe; the `fine-tuning-engineer` peer owns DPO / RLHF / advanced PEFT / hallucination-reduction tuning. A one-page handoff doc is the boundary artefact.
- Chapter 04 picks up with open-vocabulary detection — bridging a VLM to Grounding DINO / OWL-ViT and evaluating on LVIS / Open Images rare classes.
