# Open-Vocabulary Detection — Bridging a VLM with Grounding DINO / OWL-ViT

## Why this matters

A general-purpose VLM (chapter 02) can *describe* what is in an image and *point* at things in natural language, but its "grounding" is at the chat-token level — a free-text phrase like "the red mug on the left" — not at the bounding-box level that a downstream perception consumer needs. For products that must produce `(class, box, score)` tuples over an **open vocabulary** — class names not fixed at training time — the practical pattern is a **bridge**:

```
user text   →   VLM (optional: query rewriting, class list expansion)
                                                    │
                                                    ▼
                               Open-vocabulary detector (Grounding DINO / OWL-ViT)
                                                    │
                                                    ▼
                                          (phrase, box, score) tuples
                                                    │
                                                    ▼
                                (optional) SAM 2 → precise masks
```

mod-103 chapter 06 covered the open-vocabulary detectors themselves at engineer depth. This chapter picks up where that one left off and covers **how a VLM feeds them**, how to evaluate the bridged pipeline on LVIS rare / Open Images V7 long-tail, and how to decide between "VLM-as-proposer" and "VLM-as-verifier" for your product.

## Why you need a bridge at all

Three asks force the bridge:

1. **Natural-language query.** Users say "the one with the dent on the hood." You need a detector that handles phrases, not just class names.
2. **Open-ended taxonomy.** Your class list grows weekly; retraining a classical detector each time is impractical.
3. **Long-tail recall.** You need to detect rare categories that have 0–5 training examples. Classical detectors overfit the head.

A VLM alone fails #1 at pixel precision, #2 at speed (an autoregressive VLM is ~100× slower than a DETR-style detector), and #3 silently (open-vocabulary detectors are explicitly trained for long-tail, and have the benchmarks to prove it).

A classical detector alone fails #1 (no language input) and #2 (fixed class head).

**The bridge** — VLM upstream for language / taxonomy, open-vocab detector downstream for pixel-accurate boxes — is the shipping shape.

## The two bridge roles — VLM as proposer, VLM as verifier

### Role 1 — VLM as proposer (query rewriter / class-list expander)

The product takes free-form user input; the VLM produces the **detector-ready class list** or **phrase prompt**.

```
user: "find the stuff someone would use to make tea"
      │
      ▼
VLM (prompted with the image + the user text):
   → ["tea kettle", "mug", "teapot", "tea bag", "loose tea", "spoon"]
      │
      ▼
Grounding DINO with prompt "tea kettle. mug. teapot. tea bag. loose tea. spoon."
      │
      ▼
boxes + scores per phrase
```

What the VLM is adding:

- **World knowledge.** The user says "stuff for tea"; the VLM knows which objects are involved. Grounding DINO does not — it was trained on phrases, not reasoning.
- **Vocabulary normalisation.** User says "soda can"; the VLM maps to the canonical class your downstream consumer expects (`beverage_can`).
- **Phrase expansion for recall.** Grounding DINO often benefits from multiple phrasings of the same object ("car", "automobile", "vehicle") being passed together and merged downstream.

Caveat: the VLM introduces a round of latency and a round of hallucination. Pin the query-rewrite prompt; evaluate it against a gold `(user_query → class_list)` set before trusting it.

### Role 2 — VLM as verifier (filter / refiner / describer)

The detector produces candidate boxes; the VLM confirms, rejects, or refines them.

```
Grounding DINO with the raw prompt
      │
      ▼
candidate boxes + scores
      │
      ▼  (crop each box)
VLM (prompted with the crop + "does this crop show X?"):
   → verify_score ∈ [0, 1]
      │
      ▼
filtered + merged final detections
```

What the VLM is adding:

- **Fine-grained visual verification** — the detector gives you a box with score 0.6; the VLM looks at the crop and tells you whether it is actually a "green glass bottle" or a "green plastic bottle."
- **Attribute reasoning** — colour, pose, state-of-object ("is the laptop open?"), relational information.
- **Hallucination reduction** — Grounding DINO sometimes returns a box with reasonable score for a phrase that is not in the image. The VLM catches those.

Caveat: `N` detections → `N` VLM crops → `N` VLM calls. The verifier role is a latency / cost multiplier; batch aggressively, cache embeddings, consider using a cheaper verifier VLM (SigLIP zero-shot classification is often enough) before invoking the heavy chat model.

### Which role to run first

| Product shape | Default pattern |
|---|---|
| User types a phrase; need pixel-accurate boxes | VLM-as-proposer + Grounding DINO |
| Fixed, known class list; need to kill hallucinated boxes | Grounding DINO + VLM-as-verifier |
| Open, growing class list + attribute reasoning | Both — VLM proposes, detector detects, VLM verifies |
| Latency-sensitive, finite vocab | YOLO-World alone (prompt-then-detect); no VLM at runtime |

## Grounding DINO + VLM — the practical pattern

[**Grounding DINO** (Liu et al., ECCV 2024, [arXiv:2303.05499](https://arxiv.org/abs/2303.05499))](https://arxiv.org/abs/2303.05499) accepts a text prompt — typically a dot-separated class list — and returns `(phrase, box, score)` tuples where `phrase` is a sub-span of the input prompt.

```python
# Illustrative — exact API varies; see huggingface/transformers GroundingDinoProcessor.
prompt = ". ".join(vlm_proposed_classes) + "."
inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
with torch.inference_mode():
    outputs = model(**inputs)
results = processor.post_process_grounded_object_detection(
    outputs=outputs,
    input_ids=inputs["input_ids"],
    box_threshold=0.35,
    text_threshold=0.25,
    target_sizes=[image.size[::-1]],
)
```

Three practical knobs:

- **`box_threshold`** — the score below which detections are dropped. 0.35 is a reasonable starting default; tune per product.
- **`text_threshold`** — the word-level alignment threshold. Grounding DINO returns phrases where every word scores above this bar.
- **Prompt format** — Grounding DINO is sensitive to how classes are separated. Dot-separated ("car. person. dog.") is the canonical format. Mixed natural prose ("find cars, people, and dogs") usually works but with weaker precision.

**Grounding DINO 1.5 Pro / 1.6 / 2.0** ([Ren et al., arXiv:2405.10300](https://arxiv.org/abs/2405.10300)) are the stronger successors at the time of writing. The bridging pattern above is identical.

## OWL-ViT / OWLv2 + VLM — the alternative

[**OWL-ViT** (Minderer et al., ECCV 2022, [arXiv:2205.06230](https://arxiv.org/abs/2205.06230))](https://arxiv.org/abs/2205.06230) and [**OWLv2** (Minderer et al., NeurIPS 2023, [arXiv:2306.09683](https://arxiv.org/abs/2306.09683))](https://arxiv.org/abs/2306.09683) take a **class-list** style input (one phrase per class, not a sentence) and are the cleaner integration target when the VLM's job is "produce the class list."

```python
# Illustrative — see huggingface/transformers Owlv2Processor.
texts = [vlm_proposed_classes]           # list-of-lists; each inner list is per-image
inputs = processor(images=image, text=texts, return_tensors="pt").to(device)
with torch.inference_mode():
    outputs = model(**inputs)
results = processor.post_process_grounded_object_detection(
    outputs=outputs, threshold=0.2, target_sizes=[image.size[::-1]],
)
```

When to pick which:

- **OWLv2** — classifier-style queries, cleaner HF API, strongest LVIS rare AP in its weight class at release. Preferred when the VLM produces a clean list and the product does not need compositional phrases.
- **Grounding DINO** — phrase-level / compositional grounding ("the red mug to the left of the laptop"). Preferred when the VLM's output is natural prose, not a class list.

## OWL-ViT image-conditioned detection — the other open-vocab trick

OWL-ViT has a built-in **image-conditioned** mode: given an exemplar crop ("this specific pallet jack model"), the detector finds instances of that visual query in the test image. Useful when the vocabulary is *things you can show*, not *things you can describe* — specific SKUs, specific logos, proprietary parts. OWLv2 inherits this capability.

```python
# Illustrative — the `query_images` argument swaps text for an image exemplar.
inputs = processor(images=image, query_images=exemplar_crop, return_tensors="pt")
```

The VLM can produce the exemplar crop (either by bounding-box-prompting on a reference image or by passing a user-provided crop). This closes the loop for products where "a picture of the thing" is the primary input.

## Evaluation — LVIS rare, Open Images V7, and the long-tail honest story

The benchmarks that measure this pipeline fairly:

### LVIS

[**LVIS** (Gupta et al., CVPR 2019, [arXiv:1908.03195](https://arxiv.org/abs/1908.03195))](https://arxiv.org/abs/1908.03195) — 1203 classes partitioned into **frequent / common / rare** by image count. "LVIS rare AP" is the honest metric: it measures the long-tail generalisation that classical detectors cannot reach. The same COCO images, retagged — so you can compare with a COCO detector directly on the frequent split and watch how the rare-class AP collapses.

Standard metrics: `AP`, `AP50`, `AP75`, `APr` (rare), `APc` (common), `APf` (frequent). In open-vocab eval, **the detector is given the class list at inference time** and **not trained on LVIS at all** (`LVIS-zero-shot`), or trained on `LVIS-base` (frequent + common) and evaluated on rare only.

### Open Images V7

[**Open Images V7**](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) — 9M images, ~600 object classes, ~2M instance segmentations. The scale is the point: when your product's long-tail distribution is wider than LVIS's 1203 classes, Open Images is the next step up.

### LVIS zero-shot as the staff-level yardstick

The accepted public yardstick for an open-vocabulary detector is **LVIS zero-shot `APr`**. A few ballpark numbers from the literature (always verify at release):

| Model | LVIS APr (zero-shot) | Notes |
|---|---|---|
| ViLD (Gu et al., ICLR 2022) | ~16.6 | The CLIP-distillation baseline |
| OWL-ViT L/14 | ~25 | Reported in [arXiv:2205.06230](https://arxiv.org/abs/2205.06230) |
| OWLv2 L/14 | ~44 | Reported in [arXiv:2306.09683](https://arxiv.org/abs/2306.09683) |
| Grounding DINO Swin-T | ~27 | Reported in [arXiv:2303.05499](https://arxiv.org/abs/2303.05499) |
| Grounding DINO 1.5 Pro | ~55 | Reported in [arXiv:2405.10300](https://arxiv.org/abs/2405.10300) |

<!-- needs-research: refresh these numbers against each model's current release cards before publishing to learners; the paper numbers drift as checkpoints are retrained. -->

### The eval loop you will actually run

```
for image in eval_set:
    classes = vlm_proposer(image, user_query)         # or ground-truth class list
    detections = grounding_dino(image, classes)       # (phrase, box, score)
    optionally: detections = vlm_verifier(image, detections)

report:
    LVIS-style per-rarity AP
    per-class AP breakdown
    time budget per image (VLM prop ms + detector ms + VLM verify ms)
    hallucination rate (phrases returned that did not exist in the image)
    recall at K classes-per-image
```

Two things are not in standard LVIS eval but you should track:

- **Hallucination rate of the VLM proposer.** On N test images, how often does the VLM propose a class that is not in the ground-truth? High hallucination rate → high FP rate downstream, regardless of detector quality.
- **End-to-end wall-clock.** Bridging adds latency; the product budget is the real constraint.

## Fine-tuning the bridge

You do not have to run the open-vocab detector zero-shot forever. Both Grounding DINO and OWLv2 can be **fine-tuned on your class list while preserving open-vocab capability** (mod-103 chapter 06 covered this). Two bridge-specific additions:

- **Fine-tune the VLM proposer's prompt**, not just the detector. The prompt format is part of the contract; try a handful of templates and pin the best.
- **Co-train VLM + detector only if you have a lot of data.** The default is independent fine-tunes with a pinned contract between them.

## Boundaries and downstreams

- **mod-103 chapter 06** — the detectors themselves. Decision rubric OWLv2 vs Grounding DINO vs YOLO-World lives there.
- **mod-103 chapter 03–04** — SAM 2 downstream for pixel masks. `Grounded-SAM(-2)` is the canonical chain.
- **This module, chapter 05** — hallucination benchmarks (POPE); apply to both the VLM proposer and the VLM verifier.
- **`senior-agentic-ai-engineer` (peer, level 40)** — when "the VLM" is wrapped as a tool an agent calls on demand (chapter 06 covers the handoff contract). The bridge described here is also commonly an agent tool: `locate(image, text) → [(phrase, box, score)]`.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Minderer et al. — [OWL-ViT (ECCV 2022, arXiv:2205.06230)](https://arxiv.org/abs/2205.06230) | CLIP-ViT + detection head; image-conditioned mode | 60 min |
| Minderer et al. — [OWLv2 (NeurIPS 2023, arXiv:2306.09683)](https://arxiv.org/abs/2306.09683) | Scaling via web pseudo-labels; the LVIS APr story | 45 min |
| Liu et al. — [Grounding DINO (ECCV 2024, arXiv:2303.05499)](https://arxiv.org/abs/2303.05499) | Cross-modality decoder; phrase-level grounding | 90 min |
| Ren et al. — [Grounding DINO 1.5 (arXiv:2405.10300)](https://arxiv.org/abs/2405.10300) | Pro + Edge variants; current bridged-detection SOTA at release | 45 min |
| Gupta et al. — [LVIS (CVPR 2019, arXiv:1908.03195)](https://arxiv.org/abs/1908.03195) | The long-tail detection benchmark that measures open-vocab honestly | 45 min |
| Gu et al. — [ViLD (ICLR 2022, arXiv:2104.13921)](https://arxiv.org/abs/2104.13921) | The CLIP-distillation precursor; context for all open-vocab work | 45 min |
| [IDEA-Research / Grounded-SAM(-2)](https://github.com/IDEA-Research/Grounded-Segment-Anything) + [SAM 2 (arXiv:2408.00714)](https://arxiv.org/abs/2408.00714) | The segmentation downstream of the bridge | 45 min |

## Summary

- The bridge pattern — VLM for language / taxonomy upstream, open-vocab detector for pixel-accurate boxes downstream — is the practical shape for shipping open-vocabulary detection with a VLM in the loop.
- The two bridge roles are **proposer** (VLM produces a class list / phrase; detector consumes) and **verifier** (detector produces candidates; VLM confirms, rejects, or refines).
- Grounding DINO fits natural prose prompts; OWLv2 fits classifier-style class lists; OWL-ViT's image-conditioned mode fits "a picture of the thing" exemplar queries.
- Evaluate on LVIS zero-shot `APr` as the honest open-vocab yardstick; track VLM-proposer hallucination rate and end-to-end wall-clock alongside.
- Chapter 05 covers the broader VLM evaluation landscape — MMMU, MMBench, MME, POPE, SEED-Bench — and the handoff to `ai-eval-engineer` for app-layer eval harness ownership.
