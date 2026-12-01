# exercise-05: SAM and SAM 2 Promptable Segmentation Pipeline

**Estimated effort:** 4 hours.

## Objective

Build a two-mode promptable-segmentation pipeline: (1) an **interactive click-to-mask tool** on single images using SAM, and (2) a **video-labelling / mask-propagation tool** using SAM 2. Ship both as reproducible scripts plus a short deployment report that includes the encoder-cache latency profile and names one real production pattern from chapter 04 that each tool enables.

The goal is to get hands-on with SAM / SAM 2 as production operators — the encode-once / prompt-many pattern, the three mask candidates per prompt, the memory-bank behaviour on video, the places where things drift. You are *not* training a SAM variant.

## Prerequisites

- Chapter 04 (promptable segmentation — SAM and SAM 2) of this module.
- Chapter 07 (shipping frameworks) for the Hugging Face vs Meta-reference trade-off.
- PyTorch + CUDA GPU with ≥ 16 GB VRAM.
- Install both:
    - [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything) and the ViT-H checkpoint.
    - [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2) and the SAM 2.1 Hiera-Large (or Base) checkpoint.
- A test image set (COCO val subset, Unsplash, your own photos) and a short test video clip (≤ 30 s, 720p is fine).

## Problem statement

### Task 1 — SAM click-to-mask tool

Build a minimal interactive segmentation tool. Interface can be CLI (point coordinates passed via arguments), a Jupyter notebook with `matplotlib.event`, a Gradio app, or a small Streamlit UI — whichever matches your preference. The tool must:

- Accept an image path and a set of `(x, y, +/-)` prompt points.
- Run the SAM image encoder **once** per image, cache the embedding, and run the mask decoder **per prompt**.
- Return all three candidate masks + their IoU predictions; show them side by side.
- Support box prompts (`(x1, y1, x2, y2)`) in addition to point prompts.
- Log the encoder time and the per-prompt decoder time.

### Task 2 — SAM 2 video mask-propagation tool

Build a video mask-propagation script using SAM 2's `VideoPredictor`. The tool must:

- Accept a short video (or a sequence of frames at `data/frames/%04d.jpg`).
- Accept initial prompts (click points or a box) on **frame 0**.
- Propagate masks through the clip; emit a per-frame PNG mask and a composited overlay video.
- Support **corrective interactions** — the tool should accept additional prompts on any later frame (frame index + prompt) and re-propagate.
- Log total inference time, memory-bank size growth, and the frame where you inserted each corrective prompt.

### Task 3 — Deployment report (1 page, Markdown)

Document both tools with:

- Hardware + SAM / SAM 2 checkpoint names + pinned SHAs.
- Encoder-latency vs decoder-latency breakdown for Task 1. Illustrate the encode-once / prompt-many cost model.
- Latency per frame for Task 2 (steady-state and after corrective prompts).
- A short failure gallery — 5 cases where the model got the mask wrong, with a hypothesis each.
- One real deployment pattern from chapter 04 that each tool is a prototype of (e.g., "Task 1 is a prototype of the interactive annotation tool in pattern 1").

## Requirements

1. **Encode-once / prompt-many.** In Task 1, if you re-encode on every prompt, the exercise is a fail. The encoder-cache is the production-shaped pattern.
2. **Three candidate masks.** In Task 1, the UI / output must surface all three masks (`low_res_masks` / `masks` / `iou_predictions`), not just the top one. A production annotator tool needs the fallback candidates.
3. **Corrective interactions in Task 2.** The video tool is incomplete without a way to drop a new prompt mid-clip. Reference code: the SAM 2 `add_new_points_or_box` + re-propagation pattern in [the SAM 2 notebooks](https://github.com/facebookresearch/sam2/tree/main/notebooks).
4. **Measured latency, not quoted.** Both tools must log real measured ms numbers on your hardware. Do not paste the paper's numbers.
5. **Pin everything.** Model checkpoint SHA; SAM / SAM 2 commit sha; precision (`torch.float16` or `torch.bfloat16` is standard).

## Starter guidance

- For SAM: `SamPredictor` wraps the encode-then-prompt pattern. Call `predictor.set_image(img)` once, then `predictor.predict(point_coords=..., point_labels=..., multimask_output=True)` per prompt.
- For SAM 2 video: use `SAM2VideoPredictor.init_state(video_path)` then `add_new_points_or_box(inference_state, frame_idx=0, obj_id=1, points=..., labels=...)` then iterate `propagate_in_video(inference_state)`.
- The video predictor's **memory bank** grows with the clip; long clips may run out of memory. Document the failure mode if you hit it.
- Box prompts in SAM are often more reliable than click prompts for detector-produced boxes — the detector-then-SAM pattern (chapter 04 pattern 2) is a good single-image test case.
- For Task 2's failure gallery, pick a clip with at least one occlusion or one new object entering the frame. Those are the cases that stress the memory bank.
- The license on SAM / SAM 2 code and weights is Apache-2.0; the SA-1B / SA-V datasets are research-licensed — you do not need the datasets for this exercise.
- Latency budget check: on an A100, ViT-H SAM encodes a 1024² image in ~400 ms. Each click-decode is ~4 ms. SAM 2 Hiera-Large is ~2× faster image-side. These are order-of-magnitude anchors.

## Acceptance criteria

The exercise is complete when:

- Both tools run end-to-end from the pinned checkpoints with a documented command (`python sam_tool.py --image X --points "..."` and `python sam2_video.py --video X --init-prompt "..."`).
- Task 1 output shows all three candidate masks with their IoU predictions on at least five test images.
- Task 2 output is a video overlay of propagated masks on a ≥ 10 s clip, with **at least one corrective interaction** visible in the result.
- The latency breakdown in the report has measured numbers for (a) SAM encoder, (b) SAM decoder per prompt, (c) SAM 2 per-frame propagation. "≈" / "about" is not acceptable — measure.
- The failure gallery contains five concrete cases with brief hypotheses each; empty "the model worked" reports are incomplete.
- Every piece is pinned by SHA — model checkpoint, SAM / SAM 2 repo commit, PyTorch version.

## Stretch goals

- **MobileSAM / FastSAM / EfficientSAM swap.** Replace SAM ViT-H with [MobileSAM](https://github.com/ChaoningZhang/MobileSAM) or [EfficientSAM](https://github.com/yformer/EfficientSAM); measure the encode-latency delta and the mask-quality delta on your test set. The "do we distill or not" question becomes concrete.
- **Automatic Mask Generator (AMG).** Run `SamAutomaticMaskGenerator` on a test image; produce the full set of auto-prompted masks with a dedup pass. Note the AMG cost — ~10× encoder work.
- **Detector-then-SAM pipeline.** Chain a YOLOv11 or Grounding DINO detector into SAM for box-prompted masks on a test image set. One page in the report showing the boxes + refined masks side by side; previews exercise 07.
- **Bake into an annotation tool.** Wrap Task 1 as a CVAT / Label Studio / FiftyOne custom segmenter. This is the real production shape.
- **SAM 2 for single-object tracking.** On a short clip, use SAM 2 as a visual-object tracker (one object initialised by a click on frame 0) and compare to a lightweight SOT baseline (SiamRPN++ / MixFormer). Report drift characteristics.
- **ONNX export.** Export the SAM decoder (not the encoder — too large) to ONNX for use in a browser annotation tool. [Meta's SAM repo ships a decoder-only ONNX export script](https://github.com/facebookresearch/segment-anything/blob/main/scripts/export_onnx_model.py); run it and benchmark in ONNX Runtime Web.
