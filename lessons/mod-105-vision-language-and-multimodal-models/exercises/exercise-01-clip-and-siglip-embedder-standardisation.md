# exercise-01: CLIP and SigLIP Embedder Standardisation

**Estimated effort:** 2 hours.

## Objective

Ship a **candidate "organisation-standard image-text embedder"** — a pinned checkpoint + preprocessor + tokeniser + serving contract — and defend the pick with numbers from your own benchmark run on a small retrieval + zero-shot task. This is the shipping-shape artefact chapter 01 asked you to produce.

The deliverable is a ~200-line Python repo plus a one-page decision memo. A reviewer should be able to run it in < 10 minutes on a single consumer GPU (or CPU, if slow) and reproduce every number in the memo.

## Prerequisites

- Chapter 01 of this module (CLIP and SigLIP at engineer depth).
- `torch`, `transformers` or [`open_clip_torch`](https://github.com/mlfoundations/open_clip), `datasets`, `faiss-cpu`, `numpy`.
- Access to a GPU with ≥ 12 GB VRAM is nice but optional.

## Problem statement

Pick **at least three** checkpoints to compare. Required: one OpenAI CLIP (e.g., `openai/clip-vit-large-patch14`), one OpenCLIP LAION model (e.g., `laion/CLIP-ViT-H-14-laion2B-s32B-b79K`), one SigLIP or SigLIP 2 (e.g., `google/siglip-base-patch16-224` or `google/siglip2-base-patch16-224`). Optional: an EVA-CLIP checkpoint for heavy-weight comparison.

For each checkpoint, run the same four measurements on the same data:

### Measurement 1 — Preprocessing fidelity

- Load the shipped preprocessor from Hugging Face / `open_clip`.
- Record the normalisation statistics, input resolution, interpolation mode, and tokeniser type.
- Save them into `preprocessing_card.json` per checkpoint.

### Measurement 2 — Zero-shot image classification

- Use the ImageNet-1k validation subset (take the first 1000 images from [`imagenet-1k`](https://huggingface.co/datasets/imagenet-1k) `validation`, or the smaller public [`imagenette2`](https://github.com/fastai/imagenette) / [`imagewoof`](https://github.com/fastai/imagenette#imagewoof) if licensing is a problem) — the point is to have labelled image-text pairs you did not pick for the comparison.
- Report **top-1 accuracy** using the OpenAI 80-prompt ensemble (available in the OpenAI CLIP repo) and a one-prompt baseline (`"a photo of a {label}."`). Document the gap.

### Measurement 3 — Zero-shot cross-modal retrieval

- Use the [Flickr30k](https://shannon.cs.illinois.edu/DenotationGraph/) or MSCOCO 1k-image test split (the Karpathy split is the standard).
- Encode all images and all captions with each checkpoint.
- Report **Recall@1 / @5 / @10** for text-to-image and image-to-text retrieval.

### Measurement 4 — Serving profile

- For a batch of 32 images at the checkpoint's native resolution, measure **image-encoding latency (p50, p95)** and **VRAM footprint** on your available GPU (or CPU).
- Report **embedding dimensionality** and **bytes per vector at float16**.

## Requirements

1. One `candidates.yaml` lists each checkpoint, its preprocessor SHA, and its tokeniser SHA.
2. One command (`python run_benchmark.py --config candidates.yaml`) runs all measurements and writes `results.json` + `results.md` tables.
3. **Never mix preprocessors across checkpoints.** The harness should refuse to run if the preprocessor doesn't come from the same repo as the checkpoint.
4. L2-normalise embeddings before cosine-similarity calculation.
5. Tag an "org-standard-embedder@v1" pick in the memo with a six-field contract (chapter 01's template):
   - checkpoint, preprocessor SHA, tokeniser SHA, output dim, latency SLO target, version lifecycle.

## Starter guidance

- Hugging Face [`AutoProcessor`](https://huggingface.co/docs/transformers/en/main_classes/processors) + [`AutoModel`](https://huggingface.co/docs/transformers/en/main_classes/model) will load both CLIP and SigLIP cleanly. [`open_clip_torch`](https://github.com/mlfoundations/open_clip) is often simpler for the OpenCLIP LAION models.
- The OpenAI CLIP 80-prompt ensemble lives in the repo's `notebooks/` directory — copy it rather than regenerating.
- SigLIP uses **sigmoid** scoring, not softmax. For zero-shot classification, apply the learned temperature + bias to logits and sigmoid them; the predicted class is still `argmax` over the per-class scores, but calibrated differently.
- For retrieval, FAISS `IndexFlatIP` is sufficient at 1K-vector scale — no need to build an IVF index; focus on reproducibility over scale.
- Precompute embeddings once and cache to `.npy` / `.safetensors` before running retrieval; do not re-embed on every run.

## Acceptance criteria

A reviewer can:

1. Read the memo (`decision.md`) and understand *why* you picked the checkpoint you picked — tied to numbers, not vibes.
2. Reproduce every number in the results table by running one command.
3. Verify the "preprocessor-mismatch refusal" by swapping preprocessors manually and confirming the harness errors out.
4. Read `preprocessing_card.json` and know the exact normalisation statistics, input resolution, and tokeniser for each candidate.
5. Read the six-field `org-standard-embedder@v1` contract and know the exact SHA of the checkpoint and preprocessor your downstream team should consume.

Self-check: can you explain in two sentences the difference between CLIP's InfoNCE loss and SigLIP's sigmoid loss, and why it changes which checkpoint wins in a small-batch fine-tune? If not, re-read chapter 01 before submitting.

## Stretch goals

- **Add a classical / ImageNet baseline.** Encode images with a plain ViT (DINOv2) or ResNet-50 feature extractor; demonstrate that image-image similarity on this baseline **beats** CLIP / SigLIP for near-duplicate retrieval on your own data. This is the "CLIP is not a perceptual similarity model" result from chapter 01.
- **Hubness correction.** Add a DBNorm / query-side centering step to the retrieval pipeline and measure the Recall@1 delta — expect a small but real improvement.
- **Index size trade.** For your best checkpoint, run FAISS IVF-PQ at 4× and 8× compression; report the recall-vs-compression curve.
- **Internal-eval mock.** Create a tiny (20-image) "your product" benchmark — your own photos labelled with text — and show that it ranks the candidates differently from ImageNet / Flickr30k. This is the chapter 01 lesson that leaderboards lie.
- **Ship a serving stub.** Wrap the chosen embedder in a minimal FastAPI / gRPC service, enforce the normalisation + L2-normalise invariant, add a `/healthz` endpoint that returns the model SHA. One file; < 100 lines.
