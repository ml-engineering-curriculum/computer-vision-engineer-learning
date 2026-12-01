# exercise-02: VLM Family Comparison and Backbone Choice

**Estimated effort:** 3 hours.

## Objective

Produce the **"VLM backbone pick"** memo your staff engineer would hand to a VP of engineering, backed by a reproducible head-to-head inference comparison on a concrete scenario. The deliverable is 2–3 pages of decision rationale (not a sales pitch), a small notebook that runs the comparison, and a published serving-contract draft.

This is the chapter 02 shipping-shaped artefact: the organisation standardises on one VLM backbone; you justify the pick.

## Prerequisites

- Chapter 02 (instruction-tuned VLM families).
- `transformers >= 4.44` (for Qwen2-VL + PaliGemma + LLaVA-NeXT + InternVL support), `accelerate`, `Pillow`, `torch`.
- A GPU with ≥ 24 GB VRAM makes the 7B comparisons comfortable; otherwise use 4-bit quantisation via `bitsandbytes` or restrict to 2B models.

## Problem statement

Pick a **concrete product scenario** your team is shipping. Options:

- **Scenario A — retail-product QA.** User sends a product photo, asks "what size is on the label?" / "is this box damaged?" / "what brand is this?"
- **Scenario B — document / invoice QA.** User sends a scanned invoice or receipt, asks line-item or totals questions.
- **Scenario C — industrial inspection assistant.** User sends a plant-floor photo, asks about equipment state (gauge value, label, defect presence).
- **Scenario D — a scenario from your own work** if you have one.

Pick **at least three** VLM backbones from chapter 02's catalogue:

- Required: one Qwen family (Qwen2-VL-7B-Instruct or Qwen2.5-VL-7B-Instruct).
- Required: one LLaVA family (LLaVA-NeXT-Mistral-7B or LLaVA-OneVision-7B).
- Required: one SigLIP-backed small VLM (PaliGemma-3B or InternVL2-4B).
- Optional: a larger (34B / 70B) VLM for ceiling reference.

## Required deliverables

### 1 — Capability matrix

For each backbone, fill in these rows with evidence from the model card and your scenario-test outputs:

| Row | Qwen2-VL-7B | LLaVA-NeXT-7B | PaliGemma-3B |
|---|---|---|---|
| Vision tower |  |  |  |
| Image-token budget (default serving config) |  |  |  |
| Native dynamic resolution? |  |  |  |
| Grounding (structured bbox) in base model? |  |  |  |
| OCR competence |  |  |  |
| Chat-template / prompt convention |  |  |  |
| Licence |  |  |  |
| Fine-tune recipe maturity (chapter 03) |  |  |  |

The sources for each row are the paper, the model card, and a direct test. Record the URL you used. Do not invent values; write `?` and move on if a row cannot be filled.

### 2 — Head-to-head on 20 scenario examples

Collect 20 images from your scenario (your own captures, or sample from public datasets like TextVQA / DocVQA / ChartQA / RefCOCO / your industrial-photo dataset of choice).

Craft 20 questions — one per image — covering the scenario's capabilities. For each `(image, question)` pair, run all three VLMs and capture:

- The answer text.
- Latency (wall-clock on your hardware).
- Output tokens.
- A **binary correctness label you assign** (reviewer-mode: eyeball the answer, mark ✓/✗).

Produce a `results.csv` and a side-by-side comparison in a notebook.

### 3 — Draft serving contract

Based on the winner, draft the **six-field VLM serving contract** (chapter 02's shape):

```
org-standard-vlm@v1
  backbone        : <your pick>
  vision tower    : <checkpoint SHA>
  preprocessing   : <processor SHA>
  chat template   : <template version>
  image-token policy: <native dynamic / tiled / fixed>
  latency SLO     : p50 ≤ ... ms, p95 ≤ ... ms at <resolution> on <hardware>
  release cadence : quarterly review; emergency pin for security / regression
```

### 4 — Decision memo

Two to three pages. Sections:

- **Scenario** (one paragraph).
- **Candidates** (table, pointing at the capability matrix).
- **Scoring on our 20-example test** (table).
- **Recommendation** (one paragraph + explicit "we pick X for the next 12 months").
- **Risks + mitigations** (bullets — licence exposure, text-only regression on the LLM side, image-token-budget pressure, OCR corner cases).
- **Upgrade plan** (one paragraph — how the org will decide when to re-review).

## Requirements

1. One command runs the 20-example head-to-head (`python run_comparison.py`).
2. Correct licensing — do not ship a comparison that mixes incompatible licences without flagging it in the memo.
3. All three VLMs use their **canonical chat templates** (via `tokenizer.apply_chat_template`); do not hand-roll prompts.
4. Preprocessing comes from each model's shipped processor (`AutoProcessor`); never swap.
5. Run every model with the same decoding config (temperature=0 / greedy), to make the comparison fair.
6. Memo's "recommendation" paragraph must cite at least one scenario example where the winner wins and one where it loses.

## Starter guidance

- **Memory on a single 24 GB GPU.** Qwen2-VL-7B in fp16 is ~15 GB; LLaVA-NeXT-7B in fp16 is ~14 GB; PaliGemma-3B in fp16 is ~6 GB. Load one model at a time, encode / decode, free, and move to the next. Use 4-bit quantisation (`bitsandbytes`) if you need to keep all three resident — but note the quantisation hurts comparison fairness.
- **Dynamic resolution matters.** Qwen2-VL and InternVL process the image at its native resolution; LLaVA-NeXT uses AnyRes tiling; PaliGemma has a fixed input resolution (224 or 448 depending on the checkpoint). Record which policy each one applies — it is the thing that changes behaviour on your scenario most.
- **Grounding output is not a free text answer.** Qwen2-VL emits `<box>(x1,y1),(x2,y2)</box>` tokens; PaliGemma emits `<locXXXX>` location tokens; LLaVA-NeXT does not ship with grounding by default. If your scenario needs grounding, this is a hard filter.
- **OCR competence varies widely.** Qwen2-VL and InternVL do well on OCR out of the box; LLaVA-NeXT is passable; PaliGemma has a dedicated OCR variant. Do not judge OCR capability from one image — use ≥ 5 OCR-heavy examples.
- **Hugging Face docs** — each backbone has a model card with example inference code. Start from there, do not invent.

## Acceptance criteria

A reviewer can:

1. Run the comparison script and reproduce the `results.csv` within noise.
2. Read the capability matrix and know the licence, vision tower, and image-token budget of each candidate without re-reading the papers.
3. Read the decision memo and state the recommendation + the one scenario-example reason in one sentence.
4. Read the draft serving contract and know what SHA, what preprocessor, and what latency SLO the organisation is committing to.
5. Spot-check 3 of your 20 correctness labels and agree they were labelled consistently.

Self-check: when a VP asks "how do you know this is the right pick for 12 months?", can you point at the risks + upgrade-plan section with a 60-second answer? If not, revise the memo.

## Stretch goals

- **Add the open leaderboard snapshot.** Pull MMBench / MMMU / OCRBench scores for each candidate from the [Open VLM Leaderboard](https://huggingface.co/spaces/opencompass/open_vlm_leaderboard) and include them in the matrix. Note which rows your own eval agrees with and which it disagrees with (common).
- **Image-token-budget stress.** For each VLM, push the input to its maximum resolution (Qwen2-VL goes to very large resolutions natively; LLaVA-NeXT and InternVL tile) and measure the token count + latency delta. This is the number that decides whether you can fit a 50-page PDF + user turn into the context window.
- **Chat-template ablation.** For each winner, test one non-canonical prompt (plain text, no chat template) and record how much quality degrades. This is the "chat template is load-bearing" lesson from chapter 03.
- **Fine-tune-readiness pass.** For the winner, cite the exact chapter 03 recipe you would apply (projector-only vs LoRA vs full), the data mix, and the first-pass eval you would run. This is the bridge to exercise-03.
- **70B tier.** Run one 20-example batch against a 70B+ VLM (if you have the hardware or API access). Document how much the winner's budget leaves on the table vs the ceiling.
