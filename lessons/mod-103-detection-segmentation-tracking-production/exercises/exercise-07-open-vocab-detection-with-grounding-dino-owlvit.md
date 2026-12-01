# exercise-07: Open-Vocabulary Detection with Grounding DINO and OWL-ViT / OWLv2

**Estimated effort:** 3 hours.

## Objective

Build a three-model open-vocabulary detection bake-off: **Grounding DINO**, **OWLv2**, and **YOLO-World**, run on the same images with the same text queries, and produce a side-by-side comparison report. Then wire the chosen detector into **Grounded-SAM** (or Grounded-SAM 2 on video) to produce precise masks. The point is to feel the three models' distinct behaviours — phrase grounding, classifier-style querying, real-time throughput — and to know which one you would ship for a given open-vocabulary scenario.

## Prerequisites

- Chapter 06 (open-vocabulary detection and segmentation) of this module.
- Chapter 04 (SAM / SAM 2 as production operators) — Grounded-SAM is chapter 04 ∘ chapter 06.
- PyTorch + CUDA GPU with ≥ 16 GB VRAM.
- Install:
    - [`IDEA-Research/GroundingDINO`](https://github.com/IDEA-Research/GroundingDINO) with the Swin-T or Swin-B checkpoint, or [`transformers` `GroundingDinoForObjectDetection`](https://huggingface.co/docs/transformers/model_doc/grounding-dino) for the easier HF path.
    - OWLv2 via [`transformers` `Owlv2ForObjectDetection`](https://huggingface.co/docs/transformers/model_doc/owlv2) with `google/owlv2-base-patch16-ensemble`.
    - YOLO-World via Ultralytics (`yolo predict model=yolov8s-worldv2.pt source=...`) or the reference [`AILab-CVC/YOLO-World`](https://github.com/AILab-CVC/YOLO-World) codebase.
    - (Stretch) [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything) or [`sam2`](https://github.com/facebookresearch/sam2) for the Grounded-SAM step.
- A test image set — pick one:
    - A 50-image subset of COCO val with your own hand-authored "long-tail" queries (phrases COCO's 80 classes do not name).
    - A 50-image subset of [LVIS v1 val](https://www.lvisdataset.org/) with the LVIS-rare class list as queries — the standard open-vocab benchmark setting.
    - A 50-image in-domain set for a real product scenario (retail, industrial, medical).

## Problem statement

### Task 1 — Three-model bake-off

For each of your 50 test images and a fixed list of 10-30 text queries (phrases, not single words — "orange safety cone," "forklift with operator," "red handbag"):

1. Run **Grounding DINO** with the query list (joined with periods as the model expects: `"forklift. pallet jack. operator. safety cone."`). Emit `(phrase, box, score)` tuples.
2. Run **OWLv2** with the same query list as independent class names. Emit `(class, box, score)` tuples.
3. Run **YOLO-World** with the same vocabulary via `model.set_classes(["forklift", "pallet jack", ...])`. Emit `(class, box, score)` tuples.
4. For each model, also log per-image latency on your hardware.

### Task 2 — Side-by-side comparison

Produce a comparison report (Markdown, 1-2 pages) that includes:

- A latency table — ms per image at batch 1 for each model on your hardware, at the precision you ran (FP16 default).
- A **qualitative** comparison on a curated 10-image gallery — each image shows the three models' outputs side by side with query labels. Choose images that highlight where the models disagree.
- A **quantitative** comparison on at least one metric — either (a) LVIS-rare AP if you use the LVIS subset, with LVIS protocol via `pycocotools`; or (b) hand-authored ground truth on the 50 images with precision/recall at a chosen score threshold. Document the protocol.
- A one-paragraph conclusion: which model you would ship for the scenario, which for high-accuracy batch work, and when the behaviour differences would flip the choice.

### Task 3 — Grounded-SAM wiring

Chain **the chosen detector** into SAM (or SAM 2 on a short video clip) to produce precise masks per detection. Produce a 10-image mask gallery.

- Grounding DINO + SAM is the reference Grounded-SAM pipeline.
- OWLv2 + SAM works the same way — box prompts.
- YOLO-World + SAM is less common but works — box prompts.

## Requirements

1. **Same vocabulary, same images, byte-identical queries across models.** The comparison fails if OWLv2 sees `"orange safety cone"` and Grounding DINO sees `"safety cone"`.
2. **Document the phrase-grounding quirk.** Grounding DINO returns sub-phrase groundings; a query of `"the red cat on the laptop"` can produce boxes for `"red cat"`, `"laptop"`, and the compound. The report must name how you handled this (keep sub-phrases vs collapse to the top-level phrase).
3. **Thresholds matter.** OWLv2 and Grounding DINO both have "box threshold" and "text threshold" hyperparameters that dominate the output distribution. Pick a threshold per model from a short grid; document the choice.
4. **Pin everything.** Model checkpoint SHAs, HF model revisions, framework commit shas, PyTorch + CUDA versions.
5. **Qualitative gallery, not just tables.** Open-vocab detection is a visual-output problem; the comparison requires the gallery.
6. **One real product scenario in the conclusion.** Pick one of chapter 06's deployment patterns (real-time moderation, retail shelf audit, long-tail driving perception) and name which detector you would ship for it — and why.

## Starter guidance

- **OWLv2 is slower than you expect at HF-default precision.** Use `torch.float16` and move the model and inputs to `cuda`. For batch 1, expect 50-150 ms on an A100 at ViT-B; the ViT-L variant is 2-3× slower.
- **Grounding DINO's input format is a joined, period-separated prompt** — `"cat. dog. forklift."`. Space-and-separator sensitivity is a real thing; follow the [reference README](https://github.com/IDEA-Research/GroundingDINO#demo).
- **YOLO-World's "prompt-then-detect" mode** (`model.set_classes(...)`) pre-embeds the vocabulary once, making subsequent inference as fast as YOLOv8. Use it if you care about throughput.
- **For box-to-mask (Grounded-SAM), reuse the cached SAM embedding** from exercise 05's Task 1. Detector produces N boxes; decoder runs N times from the cached embedding. ~4 ms per box.
- **LVIS-rare evaluation protocol.** If you use LVIS as the quantitative benchmark, be aware the "rare" split is specifically defined; use the official [LVIS evaluator](https://github.com/lvis-dataset/lvis-api).
- **Hand-labelled ground truth** is often the right call for a small test set. 50 images × 5 instances each = 250 boxes; one engineer can label that in an hour using SAM-assisted tools (exercise 05).
- **Thresholds comparison.** OWLv2's default `score_threshold=0.1` is usually too low in practice; try 0.2-0.3. Grounding DINO's default `box_threshold=0.35, text_threshold=0.25` is more reasonable but worth sweeping.

## Acceptance criteria

The exercise is complete when:

- All three detectors ran on the same 50 images with the same queries; output is in the repo as JSON per model per image.
- The latency table + qualitative gallery + quantitative metric are in the comparison report.
- The threshold choices per model are documented and defensible.
- The Grounded-SAM mask gallery (Task 3) is in the repo with 10 example images.
- The conclusion names a scenario and a shipped model, with a concrete reason (latency, accuracy, phrase grounding) — not a generic "they're all good."
- `./reproduce.sh` (or an equivalent documented command list) re-runs all three detectors + the Grounded-SAM step.

## Stretch goals

- **Fine-tune Grounding DINO or YOLO-World on an in-domain phrase set** while keeping the open-vocab capability. Chapter 06 names the two paths — frozen text head (keep open-vocab) vs full fine-tune (lose it on unseen phrases). Measure the generalisation trade-off.
- **Grounded-SAM 2 on video.** Extend Task 3 to a short video clip — detect objects on frame 0 with Grounding DINO, propagate masks with SAM 2's `VideoPredictor`. Produce an overlay video.
- **Classifier-only mode for comparison.** Evaluate the same queries with a classical trained detector (YOLOv11 trained on the LVIS or COCO closed vocabulary). The point is to measure the open-vocab-versus-closed-vocab delta on the exact same queries — a staff-level artefact.
- **OWLv2 image-conditioned detection.** Use OWLv2's image-conditioned mode (query with an example crop, not a text phrase) on a few test cases and document where image-conditioned beats text-conditioned.
- **ONNX export** of YOLO-World's prompt-then-detect frozen-vocabulary variant and benchmark in ONNX Runtime; measures the "deployable open-vocab detector" path.
- **Novel phrase stress test.** Run the three detectors on phrases designed to be hard for each (compositional queries for OWLv2, single-word queries with ambiguous semantics for Grounding DINO, phrases outside the YOLO-World vocabulary-embedding support). Document each model's failure mode.
