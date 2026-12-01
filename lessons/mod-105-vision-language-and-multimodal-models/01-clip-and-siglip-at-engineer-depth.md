# CLIP and SigLIP at Engineer Depth

## Why this matters

Every modern vision-language system — zero-shot classifiers, cross-modal retrieval, open-vocabulary detectors (mod-103 chapter 06), the vision tower of almost every open-weights VLM (chapter 02), guidance signals for text-to-image diffusion (mod-106), the alignment signal in video-text pretraining — rides on top of a **contrastive image-text encoder**. CLIP (Radford et al., 2021) is the canonical one; SigLIP (Zhai et al., 2023) is the current practical default for most new systems.

The staff-level expectation is that you can:

- Read either paper on reflex and explain the one-line loss.
- Choose between CLIP, SigLIP, SigLIP 2, EVA-CLIP, and OpenCLIP checkpoints for a specific retrieval or zero-shot task.
- Standardise one of them as the **organisation's embedder** — a single checkpoint + preprocessing contract that downstream teams consume.

This chapter builds the mental model for that standardisation decision.

## The contrastive image-text pretraining recipe

### CLIP — the InfoNCE formulation

[**CLIP** (Radford et al., ICML 2021, [arXiv:2103.00020](https://arxiv.org/abs/2103.00020))](https://arxiv.org/abs/2103.00020) — "Learning Transferable Visual Models From Natural Language Supervision" — trains a pair of encoders:

- `f_image : image → R^d` (a ViT or ResNet).
- `f_text  : text  → R^d` (a Transformer text encoder).

Given a batch of `N` image-text pairs, project each into a shared L2-normalised `d`-dimensional embedding space, then optimise a symmetric cross-entropy loss over the `N × N` similarity matrix:

```
                  exp(sim(I_i, T_i) / τ)
L_i→t = − log  ─────────────────────────────────
               Σ_j  exp(sim(I_i, T_j) / τ)

L = ½ (L_i→t + L_t→i)
```

where `sim(a, b) = a · b` (dot product on unit-norm vectors, so equivalent to cosine similarity) and `τ` is a learnable temperature initialised to `0.07`. This is a standard **InfoNCE** objective ([van den Oord et al., 2018](https://arxiv.org/abs/1807.03748)) applied cross-modally. Each image treats its paired caption as the positive and the other `N-1` captions in the batch as negatives — and vice-versa.

The scale that makes CLIP work is 400M image-text pairs scraped from the open web (the "WIT" dataset — not public). ViT-B/32, ViT-B/16, ViT-L/14, and ViT-L/14-336 are the public checkpoints on OpenAI's [`openai/CLIP`](https://github.com/openai/CLIP) repo.

### The two consequences of the softmax-based loss

The softmax over all `N × N` cells is both CLIP's strength and its ceiling:

1. **Every negative must be in-batch.** Large batch sizes (OpenAI used 32,768; LAION-scale replications push into the hundreds of thousands) are necessary for a meaningful negative pool — which means CLIP scales through tricks like local-batch + gradient accumulation + sharded softmax.
2. **The partition function is global over the batch.** Doubling the batch doubles memory for the similarity matrix; you cannot cheaply trade batch for steps.

SigLIP removes both constraints.

### SigLIP — the sigmoid pairwise formulation

[**SigLIP** (Zhai et al., ICCV 2023, [arXiv:2303.15343](https://arxiv.org/abs/2303.15343))](https://arxiv.org/abs/2303.15343) — "Sigmoid Loss for Language Image Pre-Training" — replaces the softmax over the batch with an **independent binary cross-entropy per pair**:

```
L = − (1/N²) · Σ_{i,j}  log σ( z_ij · (t · sim(I_i, T_j) + b) )

where z_ij = +1 if i == j else −1
      t, b = learnable scalar temperature and bias
      σ    = sigmoid
```

Every `(i, j)` cell is scored independently — the positive pairs (`i == j`) push `sim → +∞`, the negative pairs push `sim → −∞`, and there is no global normalisation. Three operational consequences:

- **Batch size decouples from the loss.** SigLIP scales to arbitrary batch via data parallelism; each worker computes its own tile of the `N × N` matrix, no cross-worker softmax needed.
- **Small batches still train.** CLIP needs tens of thousands of in-batch negatives; SigLIP trains cleanly at batch 4k on a single node and continues to improve monotonically past 32k. Zhai et al. showed strong zero-shot ImageNet numbers at batch sizes the CLIP recipe cannot reach cleanly.
- **The learnable bias `b`** is a practical fix for the extreme class imbalance (`N` positives, `N² − N` negatives per batch).

For nearly all new embedder work in 2025+, start with SigLIP or SigLIP 2 — CLIP remains the default only for reproducing older results or for interop with a frozen downstream model that was trained against CLIP's exact embedding space.

### SigLIP 2 — the current shipping default

[**SigLIP 2** (Tschannen et al., 2025, [arXiv:2502.14786](https://arxiv.org/abs/2502.14786))](https://arxiv.org/abs/2502.14786) extends SigLIP with:

- A **captioner-generated** caption stream in addition to web alt-text, closing the data-quality gap with LAION-style curation.
- **Self-distillation** and masked-prediction auxiliary losses on top of the contrastive objective.
- **Dynamic-resolution variants** (`NaFlex`) that preserve aspect ratio and accept variable token counts — a direct response to the VLM-era need for high-resolution inputs (chapters 02–03).
- Multilingual training by default.

Weights live under [`google/siglip2-*`](https://huggingface.co/collections/google/siglip2-67b5dcef38c175486e240107) on Hugging Face. The `naflex` family is the right default when the downstream is a VLM; the standard 224/384 variants remain cheaper for pure retrieval.

### EVA-CLIP, OpenCLIP, and the production option space

- [**OpenCLIP** (Ilharco et al., [github](https://github.com/mlfoundations/open_clip))](https://github.com/mlfoundations/open_clip) — the reproducible-training reference. OpenCLIP released the first strong open LAION-2B-trained CLIP checkpoints (`ViT-H/14`, `ViT-g/14`, `ViT-bigG/14`) via the LAION collaboration. Any new contrastive-embedder project should start by reading OpenCLIP's training script; it is the cleanest reference code in the ecosystem.
- [**EVA-CLIP** (Sun et al., [arXiv:2303.15389](https://arxiv.org/abs/2303.15389))](https://arxiv.org/abs/2303.15389) — EVA image-backbone initialisation + large-scale LAION-style training. [EVA-CLIP-18B (Sun et al., arXiv:2402.04252)](https://arxiv.org/abs/2402.04252) scaled this to 18B parameters. Strong zero-shot classification numbers; heavier than SigLIP at equivalent FLOPs.
- **Chinese-CLIP, mCLIP, MetaCLIP** — specialised variants for non-English or data-process-ablation work. Named here for recognition; you reach for them only when the task names them.

| Checkpoint family | Best for | Caveat |
|---|---|---|
| OpenAI CLIP ViT-L/14 | Reproducing 2021-2023 papers; alignment with legacy VLMs | Frozen vocab; English-only; not the strongest option any more |
| OpenCLIP ViT-H/14 / ViT-g/14 | Retrieval at high quality; LAION-2B-trained | Larger latency than ViT-L |
| **SigLIP / SigLIP 2** | **Default for new work in 2025+; VLM vision towers** | Most VLM backbones (PaliGemma, Qwen2-VL) already use it |
| EVA-CLIP | Max zero-shot ImageNet; multimodal foundation initialisation | Heavy; interop with newer VLMs is weaker than SigLIP |
| DFN-CLIP, MetaCLIP | Data-process ablations; the "CLIP without LAION noise" line | Newer and less battle-tested outside the paper |

## Zero-shot classification — the canonical first demo

Given a CLIP-family encoder pair, classify an image into a **novel** class list without any task-specific training:

```python
# Illustrative pseudocode — matches the OpenCLIP / Hugging Face SigLIP API shape.
labels = ["a photo of a cat", "a photo of a dog", "a photo of a bird"]

image_feat = image_encoder(image)                 # (1, d), L2-normalised
text_feats = text_encoder(labels)                 # (C, d), L2-normalised

logits = image_feat @ text_feats.T                # (1, C)
# For CLIP: softmax over classes.
probs  = (logits / temperature).softmax(dim=-1)
# For SigLIP: independent per-class probabilities.
probs  = (temperature * logits + bias).sigmoid()
```

Two staff-altitude points that get glossed over:

- **Prompt template matters a lot.** Radford et al. §3.1.4 report that moving from `"cat"` to `"a photo of a cat"` gives ~1.3% zero-shot ImageNet gain; ensembling 80 templates gives another ~3.5%. The OpenAI CLIP repo ships the 80-prompt ImageNet ensemble; do not re-derive it.
- **Hubness** ([Radovanović et al., 2010](https://www.jmlr.org/papers/volume11/radovanovic10a/radovanovic10a.pdf)). In high-dimensional embedding spaces a small number of "hub" points rank in the top-K for many queries. Retrieval and some zero-shot variants benefit from hubness correction — mean-shift / query-side centering / DBNorm. The practical effect on a long-tail class list is non-trivial.

Sigmoid (SigLIP) vs softmax (CLIP) also changes behaviour at the margin — SigLIP's per-class independent probabilities are the honest thing when a photo might be both "a cat" and "an animal"; CLIP's softmax forces a mutually-exclusive choice. Pick the right decision rule for your downstream.

## Embedding-based retrieval — what the vector really is

For retrieval over a corpus of `M` images:

```
Offline:
  for each image I in corpus:
      store  v_I = image_encoder(I)   (L2-normalised, d-dim)

Query:
  v_q = text_encoder(query)
  rank corpus by  v_I · v_q          (descending)
```

Three choices that decide whether this works in production:

1. **Normalise.** L2-normalise both sides. Cosine similarity on normalised vectors reduces to dot product, which every ANN index (FAISS, ScaNN, HNSW) optimises for. **Do not forget to re-normalise after any mixing / averaging.**
2. **Index.** For `M < ~1M` an in-memory exhaustive dot-product on an A100 is faster than any ANN. For larger scales, [FAISS](https://github.com/facebookresearch/faiss) (IVF-PQ, IVF-HNSW, OPQ) is the reference library; [ScaNN](https://github.com/google-research/google-research/tree/master/scann) is Google's open-source answer; [HNSW via `hnswlib`](https://github.com/nmslib/hnswlib) covers the easy case. The [ANN Benchmarks](https://ann-benchmarks.com/) are the canonical comparison.
3. **Storage.** `d ∈ {512, 768, 1024}` and `float16` gets you ~2 kB per vector. At 1B vectors that is 2 TB of index — plan for **product quantisation** / **int8 scalar quantisation** early.

Retrieval quality is measured with Recall@K, mAP@K, or (when the labels allow) nDCG. On MSCOCO / Flickr30k the convention is Recall@1 / @5 / @10 for both image-to-text and text-to-image directions ([Lin et al., ECCV 2014](https://arxiv.org/abs/1405.0312); [Young et al., TACL 2014](https://aclanthology.org/Q14-1006/)).

### The image-text alignment is not image-image similarity

A load-bearing reminder: CLIP's image encoder was trained to pull images close to their **captions**, not close to other images of the same subject. The resulting image-image similarity is useful (and routinely used for de-duplication, clustering, product-matching), but it is a **side effect**. For serious image-image retrieval, you might want a backbone trained for it (DINOv2 / DINOv3 — see mod-102 chapter 04). This is the single most common "CLIP embeddings are weird for my use case" complaint.

## Preprocessing is part of the contract

The image preprocessing is **not interchangeable** across checkpoints. Mixing OpenAI CLIP's normalisation statistics with a SigLIP checkpoint silently degrades every downstream metric. Pin it:

| Family | Resize | Crop | Normalisation mean / std |
|---|---|---|---|
| OpenAI CLIP | shortest-side to `input_res`, bicubic | center-crop | `(0.48145, 0.45782, 0.40821) / (0.26862, 0.26130, 0.27577)` |
| OpenCLIP (LAION) | shortest-side, bicubic | center-crop | same as OpenAI CLIP for most checkpoints |
| SigLIP (standard) | resize both sides to `input_res`, bicubic | **no crop** | `(0.5, 0.5, 0.5) / (0.5, 0.5, 0.5)` |
| SigLIP 2 NaFlex | preserve aspect ratio; token budget | — | `(0.5, 0.5, 0.5) / (0.5, 0.5, 0.5)` |

Rules of thumb:

- Always use the **shipped preprocessor** (`CLIPProcessor`, `SiglipProcessor` in `transformers`, or `open_clip`'s `_transform` factory). Never hand-roll.
- Record the exact preprocessing hash in your model-metadata JSON. A retrieval index built against one preprocessor is **invalid** against another.
- Text tokenisation is also pinned per family (BPE for CLIP; SentencePiece / `mT5` for SigLIP). Do not swap tokenisers.

## Shipping a CLIP-family embedder as an organisational default

The staff-level ask is not "run CLIP"; it is "**standardise one embedder** so twenty downstream teams agree on the same embedding space." A workable contract has six fields:

```
org-standard-embedder@v1
  checkpoint      : google/siglip2-so400m-patch14-384
  input           : image bytes OR text string (one per request)
  preprocessing   : SiglipProcessor commit SHA = …
  tokenizer       : google/siglip2 tokenizer commit SHA = …
  output          : 1152-dim float16, L2-normalised
  temperature,bias: pinned (recorded; required for calibrated scores)
  latency SLO     : p50 ≤ 30 ms, p95 ≤ 80 ms per image on L4
  versioning      : bump major on any weight change; embeddings are not comparable across majors
```

Rolling this out looks like:

1. **Pick the checkpoint.** SigLIP 2 SO400M at 384px is the current strong default when you can afford a ~700M-param vision tower; `base-patch16-224` is the cheap edge option.
2. **Benchmark** on **your** retrieval / classification set — not on ImageNet. Internal benchmarks beat leaderboard gloss every time.
3. **Publish a serving surface** (gRPC / REST / Triton) that pins preprocessing + weights and returns embeddings. Downstream teams only consume the surface, never the raw model.
4. **Index with FAISS / ScaNN / Vespa / pgvector** depending on scale; publish a client library that handles normalisation + ANN.
5. **Lifecycle discipline.** When you upgrade from SigLIP 2 to the next generation, the embedding space changes — **re-index everything**. Version your index alongside the embedder.

The [MTEB](https://huggingface.co/spaces/mteb/leaderboard) benchmark leaderboard is the public analogue of this process for text embedders; the vision side does not yet have one dominant leaderboard (Kaggle's older `PASCAL VOC`-style retrieval doesn't cover it; MMEB and MMTEB are early). Benchmark on your data.

## Where CLIP / SigLIP shows up elsewhere in the curriculum

- **Open-vocabulary detection** (mod-103 chapter 06): OWL-ViT, OWLv2, Grounding DINO, YOLO-World all use a CLIP / SigLIP-style text encoder to embed the query.
- **VLM vision towers** (chapters 02–04 of this module): LLaVA-1.5 uses CLIP ViT-L/14; LLaVA-NeXT uses CLIP ViT-L/14 or SigLIP; PaliGemma uses SigLIP; Qwen2-VL uses a custom ViT with SigLIP-style training.
- **Text-to-image guidance** (mod-106): Stable Diffusion 1.x uses CLIP text encodings; SDXL uses OpenCLIP ViT-bigG/14; SD 3 / FLUX use a T5-XXL text encoder alongside CLIP.
- **Reranking / deduplication** (mod-107): CLIP similarity is standard for near-duplicate filtering in curation pipelines.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Radford et al. — [CLIP (ICML 2021, arXiv:2103.00020)](https://arxiv.org/abs/2103.00020) | The InfoNCE formulation; zero-shot prompting; training scale | 90 min |
| van den Oord et al. — [InfoNCE / CPC (arXiv:1807.03748)](https://arxiv.org/abs/1807.03748) | The contrastive-loss foundation CLIP inherits | 45 min |
| Zhai et al. — [SigLIP (ICCV 2023, arXiv:2303.15343)](https://arxiv.org/abs/2303.15343) | The sigmoid loss and its batch-size implications | 60 min |
| Tschannen et al. — [SigLIP 2 (arXiv:2502.14786)](https://arxiv.org/abs/2502.14786) | Current shipping default; captioner + NaFlex | 45 min |
| Sun et al. — [EVA-CLIP (arXiv:2303.15389)](https://arxiv.org/abs/2303.15389) | The main CLIP-training-recipe alternative | 45 min |
| Ilharco et al. — [OpenCLIP repo + reports](https://github.com/mlfoundations/open_clip) | The reproducible-training reference | 60 min |
| [FAISS wiki — IVF-PQ guide](https://github.com/facebookresearch/faiss/wiki) | How the ANN index actually behaves on CLIP embeddings | 45 min |

## Summary

- Contrastive image-text pretraining learns a shared embedding space; CLIP uses InfoNCE (softmax over batch), SigLIP uses an independent sigmoid per pair.
- SigLIP / SigLIP 2 is the current shipping default: cheaper at small batch, scales cleaner at large batch, and matches the VLM-era need for high-resolution dynamic-aspect inputs.
- Zero-shot classification and embedding retrieval are the two demos; both depend critically on the **exact** preprocessing + tokenisation that shipped with the checkpoint.
- Image-text alignment is not image-image similarity — if you need the latter, reach for DINOv2 / DINOv3 from mod-102.
- "Shipping a CLIP-family embedder as the org default" is a six-field contract (checkpoint, preprocessor, tokeniser, output shape, latency SLO, version lifecycle) that twenty downstream teams agree to consume.
- Chapter 02 picks up where the vision tower meets the LLM — the architectural choices for the instruction-tuned VLM families.
