# exercise-05: Open-Vocabulary Detection — VLM + Grounding DINO / OWL-ViT Bridge

**Estimated effort:** 3 hours.

## Objective

Ship an **open-vocabulary detection pipeline** that bridges a VLM upstream with an open-vocab detector downstream, evaluated honestly on LVIS rare classes (or Open Images V7 long-tail). The deliverable is a repo with two bridges — **proposer** and **verifier** — and a report that argues which pattern fits which product shape.

This is the chapter 04 shipping-shape artefact. mod-103 chapter 06 covered the detectors; this exercise is where the detector meets the VLM.

## Prerequisites

- Chapter 04 (open-vocabulary detection with VLM bridges).
- mod-103 chapter 06 (open-vocab detectors at depth).
- `transformers` (for Grounding DINO + OWLv2 + Qwen2-VL), `torch`, `pillow`, `pycocotools`, `datasets`.
- A GPU with ≥ 16 GB VRAM is comfortable; CPU works for small batches but is slow.

## Problem statement

Build **two bridged pipelines** and compare them on a ~200-image evaluation.

### Pipeline P — VLM-as-proposer

```
image + user_query  →  VLM  (produces class list)
                                ↓
                       Grounding DINO or OWLv2  (produces boxes)
                                ↓
                         (phrase, box, score) tuples
```

The VLM takes an image and a natural-language query ("find the stuff someone would use to make tea") and produces a phrase list fed to the detector. Grounding DINO or OWLv2 handles the pixel localisation.

### Pipeline V — VLM-as-verifier

```
image + known class list  →  Grounding DINO or OWLv2  (produces candidate boxes)
                                      ↓
                                  (crop per box)
                                      ↓
                      VLM  ("does this crop show {class}? yes/no")
                                      ↓
                            filtered detections
```

The VLM post-filters detector proposals to kill hallucinated boxes.

## Required data

Pick **one**:

- **LVIS v1** validation subset (100 images). The accepted yardstick for open-vocab detection (chapter 04). Use the `rare` partition where possible.
- **Open Images V7** validation subset (100 images). Broader class list; useful if LVIS does not match your product shape.
- **Your own domain** (100 images). Rare / specialised categories where classical detectors do not apply.

Record the dataset in `data_card.md` with license and exact selection method.

## Required deliverables

### 1 — Working pipelines

- `pipelines/proposer.py` implementing pipeline P.
- `pipelines/verifier.py` implementing pipeline V.
- Both CLI-runnable on a single image with a single query, for debugging.

### 2 — Eval harness

`run_eval.py` runs both pipelines on the chosen dataset and reports:

- **LVIS-style AP** per partition (overall / rare / common / frequent).
- **Precision / Recall @ score threshold** sweep.
- **End-to-end wall-clock** per image, broken into VLM-step time and detector-step time.
- **VLM hallucination rate** (for P): fraction of proposed classes not actually in the image's ground-truth.
- **VLM filter rate** (for V): fraction of detector proposals the VLM rejected (both correct rejections and correct keeps).

### 3 — Report

~1 page comparing P and V. Sections:

- **Setup** (dataset, VLM, detector).
- **Headline numbers** (one table).
- **When P wins** (one paragraph with cited examples).
- **When V wins** (one paragraph with cited examples).
- **Recommendation for the next product build** (one paragraph tying P / V to concrete product shapes from chapter 04's rubric).

### 4 — Qualitative samples

10 side-by-side comparison figures: ground-truth boxes, pipeline-P output, pipeline-V output. Highlight at least 3 "P hallucination" examples and 3 "V correctly filters a bad detector proposal" examples.

## Requirements

1. One command runs each pipeline end-to-end (`python pipelines/proposer.py --image X --query Y`).
2. One command runs the full eval (`python run_eval.py --config eval.yaml`).
3. Use the canonical preprocessors shipped with each model; chapter 01's rule.
4. Pin VLM prompts in `prompts.md` — three prompts total: proposer-prompt, verifier-prompt, and the Grounding DINO / OWLv2 phrase-formatting rule.
5. Report numbers for **at least one shared score threshold** (e.g., detector score ≥ 0.3) and the full P / R sweep.

## Starter guidance

- **Grounding DINO prompt format.** Dot-separated class list ending with a period: `"cat. dog. umbrella."`. See chapter 04's note on the `box_threshold` + `text_threshold` knobs.
- **OWLv2 prompt format.** List-of-lists: `[["cat", "dog", "umbrella"]]` per image. Simpler than Grounding DINO's phrase-level grounding; cleaner when the VLM's job is to produce a class list.
- **VLM proposer prompt** — start with: `"Looking at this image, list every object visible that matches the user's query '{query}'. Respond with a comma-separated list of noun phrases, no explanations."`. Pin and iterate.
- **VLM verifier prompt** — start with: `"Does this image crop show a {class}? Answer only 'yes' or 'no'."`. The crop should be at least 50% of the detector's box (pad slightly for context).
- **LVIS AP.** `pycocotools` + `lvis-api` (if the dataset uses the LVIS schema). Or compute your own AP: sort detections by score, sweep thresholds, compute P/R.
- **Watch the hallucination rate** in P. Chapter 04 warns that VLMs hallucinate classes; on LVIS, the "proposer suggests a class not in the image" rate can be 20–40% without careful prompting. Reducing it is the first thing to tune.
- **Batch VLM verifier calls.** `N` boxes per image × 100 images = 10K+ VLM calls if you do them one at a time. Batch them into VLM batches; Qwen2-VL and PaliGemma support batched image inputs.
- **Vicinity to mod-103 chapter 06.** You implement the bridge; the detectors themselves (including fine-tuning knobs, latency per-detector, Grounded-SAM pattern) are covered there.

## Acceptance criteria

A reviewer can:

1. Run both pipelines on their own test image and get sane outputs.
2. Run the eval harness and reproduce the numbers in the report within noise.
3. Read the report and know which pattern (P or V) to use for an upcoming product build, with one sentence of justification.
4. Spot-check 3 of the qualitative samples and agree they show what the report claims.
5. Read the hallucination-rate number for the proposer and cite it as a known risk of the P pattern.

Self-check: if your proposer VLM hallucinates 30% of class lists but your end-to-end AP is still competitive, what is the detector doing that saves you? Chapter 04's rule: Grounding DINO rejects most of those hallucinated phrases at the box-scoring step. Verify this in your data.

## Stretch goals

- **Chain to SAM 2.** Add a third stage that converts final detections to masks via SAM 2 (mod-103 chapters 04 + 06). Report mask-mIoU on a small instance-segmentation eval slice.
- **Compare Grounding DINO vs OWLv2** in the same P pipeline. Report AP delta + latency delta. Chapter 04 claims phrase-level grounding (GDINO) wins on compositional queries; test on 10 compositional examples.
- **Prompt-engineering the proposer.** Try three variants of the proposer prompt (constrained to a vocabulary, chain-of-thought with reasoning, image-grounded template) and report the hallucination-rate delta.
- **Fine-tune the detector.** Follow chapter 04's "fine-tune on your class list while preserving open-vocab" recipe for either Grounding DINO or OWLv2 on 50–100 of your domain examples. Report AP delta on your held-out set.
- **Latency budget.** Produce a 95th-percentile end-to-end latency number for each pipeline on your hardware; relate it back to the exercise-02 serving contract.
- **Hybrid — P then V.** Chain proposer → detector → verifier. Report whether the combined pipeline's AP beats either P or V alone. Theoretically yes; measure empirically.
