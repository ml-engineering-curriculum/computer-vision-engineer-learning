# exercise-04: Qwen2-VL Grounding and OCR Capability Eval

**Estimated effort:** 2 hours.

## Objective

Produce a honest, reproducible capability report on a chosen VLM's **grounding** and **OCR** behaviour, evaluated against public benchmarks and a 20-example internal gold set. The deliverable is a one-page report that tells your team:

- How well the model finds specific objects by phrase (RefCOCO-style grounding).
- How well the model reads text in images (OCRBench / TextVQA).
- How often it hallucinates (POPE).
- How well it handles the format contract — does it emit bounding boxes in the schema you asked for, every time?

Chapter 02 pinned Qwen2-VL as the "general visual chat + OCR + grounding" default; chapter 05 pinned the evaluation discipline. This exercise is where you confirm the claim holds on your traffic shape.

## Prerequisites

- Chapters 02 (VLM families) and 05 (VLM evaluation).
- `transformers`, `torch`, `datasets`, `pillow`, `shapely` (for IoU calculations).
- Qwen2-VL-7B-Instruct on a ≥ 24 GB GPU, or Qwen2-VL-2B-Instruct on a smaller GPU. Alternative backbones (e.g., InternVL2) work; the exercise assumes Qwen2-VL because its grounding output schema is first-class.

## Problem statement

Build a reproducible eval harness measuring the chosen VLM on three axes:

### Axis 1 — Grounding (object localisation by phrase)

- Pick 50 images from **RefCOCO / RefCOCO+ / RefCOCOg** ([Yu et al., 2016, arXiv:1608.00272](https://arxiv.org/abs/1608.00272)) validation split — any mix.
- For each image + referring expression, prompt the model to return a bounding box for the referred object.
- Parse the box from the model's output (Qwen2-VL emits `<|box_start|>(x1,y1),(x2,y2)<|box_end|>` or similar; check the model card for the current convention).
- Compute **IoU** between the predicted box and the ground-truth box.
- Report **Accuracy@IoU=0.5** (the standard RefCOCO metric).

### Axis 2 — OCR (text in images)

- Pick 50 images from **OCRBench** (or a split of TextVQA / ST-VQA / DocVQA if OCRBench access is limited).
- Prompt the model to read the text; capture the answer.
- Compare against ground truth with either normalised exact match (strip whitespace, lowercase) or an edit-distance metric (character error rate).
- Report **accuracy** and **median character edit distance**.

### Axis 3 — Hallucination floor (POPE-pop subset)

- Pick 200 POPE-pop examples from the public benchmark ([Li et al., 2023, arXiv:2305.10355](https://arxiv.org/abs/2305.10355)).
- Prompt the model with each yes/no question; capture the answer.
- Report **Accuracy, Precision, Recall, F1, yes-ratio**.
- Chapter 05's rule: yes-ratio in the 0.45–0.55 range is healthy; outside that, the model is biased.

### Axis 4 — Internal gold set (20 of your own)

- Create 20 `(image, task, ground_truth)` examples on data you care about.
- Mix the three axes — ~8 grounding, ~8 OCR, ~4 hallucination.
- Judge the model's outputs manually; produce a simple ✓/✗ label.

## Required deliverables

1. `run_eval.py` — one entry point that produces `report.json` + `report.md`.
2. `report.md` — ~1 page with: model name + SHA, dataset splits used, the four axes' numbers in one table, and a short interpretation paragraph.
3. `samples/` — 10 qualitative examples per axis, showing input image + prompt + predicted output + ground-truth (PNG or markdown).
4. `format_contract.md` — document the exact prompt you used per axis. Chapter 05's rule: prompts are load-bearing; pin them.

## Requirements

1. Use the **canonical chat template** of the chosen VLM (via `tokenizer.apply_chat_template`); do not hand-roll.
2. **Greedy decoding** (`do_sample=False`, `temperature=0`). Non-greedy decoding makes the report non-reproducible.
3. The grounding box parser must be **robust to format drift** — if the model emits a box in an unexpected format (missing brackets, wrong order), log a parsing failure and count it as IoU=0 (do not drop it).
4. Report the **parsing-failure rate** separately on the grounding axis. A high rate (> 10%) is a red flag about the format contract, not about localisation quality.
5. Save pixel-level predicted-vs-ground-truth overlays for the grounding axis (≥ 5 examples, mix of correct and incorrect).

## Starter guidance

- **Qwen2-VL's grounding output format** is documented in the model card: coordinates are normalised to a `[0, 1000]` grid relative to the resized input, or absolute pixel coordinates depending on the prompt convention. Read the card; do not guess.
- **Prompt discipline.** For grounding: `"Please provide the bounding box of {referring_expression}."`. For OCR: `"What text is written in the image?"`. For POPE: `"Is there a {object} in the image? Please answer yes or no."`. Pin these; trying 10 variants silently bloats your eval surface.
- **POPE-pop subset.** The POPE dataset is public on Hugging Face as [`lmms-lab/POPE`](https://huggingface.co/datasets/lmms-lab/POPE) or via the original authors' repo. Use the "popular" split as the chapter 05 default.
- **IoU implementation.** `shapely.geometry.box` + `.intersection()` / `.union()` is the cleanest, works for axis-aligned boxes. Add a hand-written assertion that your IoU function returns 1.0 on self-overlap.
- **Sanity check the parse.** Before running the full eval, run 5 grounding examples by hand and visually confirm the parser converts `<|box_start|>...<|box_end|>` to a real `(x1, y1, x2, y2)` tuple in the image's pixel space. This is the step that catches 60% of grounding-eval bugs.

## Acceptance criteria

A reviewer can:

1. Run `python run_eval.py --model Qwen/Qwen2-VL-7B-Instruct` and reproduce the numbers in `report.md`.
2. Read `format_contract.md` and know exactly which prompts produced the numbers.
3. Open five grounding-overlay PNGs and verify the predicted-vs-ground-truth boxes look like what the numbers say they are.
4. Confirm the parsing-failure rate is < 10% on grounding; if not, a diagnosis is included.
5. Read the one-page interpretation and know, in one sentence, whether this model is "ship-ready" for your scenario.

Self-check: if your POPE yes-ratio is 0.65, is that model broken or is the prompt biased? Chapter 05's rule: investigate before concluding.

## Stretch goals

- **Compare two backbones** on the same harness (e.g., Qwen2-VL-7B vs InternVL2-8B). Report deltas. The harness should accept `--model` as an argument so backbone-switching costs nothing.
- **Grounding failure taxonomy.** For the grounding misses, classify into (a) wrong object localised, (b) correct object but poor box tightness, (c) correct box but wrong coordinate scale, (d) parsing failure. Build a confusion matrix of failure modes. This is the staff-altitude artefact that turns "35% Acc@0.5" into a prioritised fix list.
- **OCR noise injection.** Add synthetic blur / low-resolution / JPEG artefacts to 20 OCR examples; measure quality degradation. This is the robustness pre-check that mod-108 will pick up at depth.
- **Fine-tune readiness.** Based on this report, draft a one-paragraph prescription for **exercise-03**: should the team fine-tune this backbone on your domain, or is the base model good enough? Chapter 03's rule: run this report first, then decide.
- **Prompt-contract regression.** Sweep three prompt variants ("Please provide the bounding box of X" vs "Where is X?" vs "Output the coordinates of X"); report the grounding-accuracy delta. This is the "prompts are load-bearing" experiment.
