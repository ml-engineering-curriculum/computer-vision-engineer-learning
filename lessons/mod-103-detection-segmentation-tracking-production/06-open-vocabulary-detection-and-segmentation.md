# Open-Vocabulary Detection and Segmentation

## Why this matters

Classical detection and segmentation (chapters 01-04) assume a **fixed class list, known at training time**. This assumption breaks the moment a product has to handle long-tail classes, user-provided categories, or a growing taxonomy — "find all the pallet jacks," "segment every red-painted part," "detect this specific logo variant we added last week."

The open-vocabulary family removes the fixed-class assumption. The model consumes a text (or image) query at inference time and returns detections / masks that match the query. The query is the class name — typed, phrased, embedded, or even specified by example.

This chapter names the three practical open-vocabulary detectors (OWL-ViT / OWLv2, Grounding DINO, YOLO-World) and the two shipping open-vocabulary segmentation pipelines (Grounded-SAM, OpenSeg / ODISE), and defines when each earns its production slot.

## Where open-vocabulary fits in the stack

The common pattern:

```
VLM encoder (CLIP, SigLIP, BERT, or a specialised encoder)
  ↓ text or image embedding of query
  ↓
Query-aware detector  (OWL-ViT / Grounding DINO / YOLO-World)
  ↓ boxes + classes aligned to the query
  ↓
(optional) SAM / SAM 2 refines boxes → precise masks
  ↓
Output: (phrase, score, box or mask) tuples
```

The detector *is* the open-vocabulary stage; VLMs sit upstream and provide the query embedding. mod-105 covers VLMs at the modelling level; this chapter covers how the VLM output lands in the detection / segmentation layer.

## OWL-ViT and OWLv2 (Minderer et al., ECCV 2022 / NeurIPS 2023)

### OWL-ViT

[**OWL-ViT** ([arXiv:2205.06230](https://arxiv.org/abs/2205.06230))](https://arxiv.org/abs/2205.06230), "Simple Open-Vocabulary Object Detection with Vision Transformers," is a clean formulation:

1. Take a CLIP-pretrained ViT encoder for both image and text.
2. Append a lightweight detection head directly on the image patch tokens — no FPN, no RPN.
3. Fine-tune on standard detection data (OWL-ViT uses a mixture of OpenImages, O365, VG) while keeping the CLIP image-text alignment usable.

At inference time, you pass a text query; the detection head scores each image patch's bounding-box prediction against the query embedding. OWL-ViT also supports **image-conditioned detection** — "find everything that looks like this crop" — which is first-class in the API.

Reference code: [`google-research/scenic`](https://github.com/google-research/scenic) with the OWL-ViT project, plus [Hugging Face `OwlViTForObjectDetection`](https://huggingface.co/docs/transformers/model_doc/owlvit).

### OWLv2

[**OWLv2** ([arXiv:2306.09683](https://arxiv.org/abs/2306.09683))](https://arxiv.org/abs/2306.09683) — "Scaling Open-Vocabulary Object Detection." Three practical improvements:

- **Self-training on web-scale pseudo-labels.** OWLv2 uses OWL-ViT to label web image-text pairs and trains on that noisy labelled set — a scaling trick that pushes LVIS rare-class AP from ~22% to ~35%.
- **Architectural refinements** — better class-token fusion, better objectness head.
- **Reference weights for the base and larger variants** at [`google/owlv2-base-patch16-ensemble`](https://huggingface.co/google/owlv2-base-patch16-ensemble) and [`google/owlv2-large-patch14-ensemble`](https://huggingface.co/google/owlv2-large-patch14-ensemble).

Production stance: OWLv2 is the **shipping default for open-vocabulary detection** when the product can tolerate the ViT latency (datacenter GPU or L4). For edge / real-time deployment, YOLO-World is the alternative (below).

## Grounding DINO (Liu et al., ECCV 2024)

[**Grounding DINO** ([arXiv:2303.05499](https://arxiv.org/abs/2303.05499))](https://arxiv.org/abs/2303.05499) — "Marrying DINO with Grounded Pre-Training for Open-Set Object Detection." Builds on the DINO-DETR detector (chapter 01) and adds:

- **Feature enhancer** — cross-modal self-attention fusing text and image at the encoder.
- **Language-guided query selection** — text-conditioned decoder queries.
- **Cross-modality decoder** — text-image cross-attention at every decoder layer.

The output is a set of `(phrase, box, score)` tuples where phrases are grounded sub-spans of the input prompt ("the cat on the chair" → the detector returns boxes for *cat*, *chair*, and jointly for *the cat on the chair*).

Grounding DINO's practical advantages:

- **Phrase-level grounding, not just class names.** The model handles compositional queries like "the red mug to the left of the laptop," which classifier-style open-vocab detectors (OWL-ViT) do not.
- **Strong zero-shot COCO numbers** — 52.5 AP without any COCO training at release, more than any classical detector that *did* train on COCO.
- **The upstream of Grounded-SAM** — the standard open-vocab segmentation pipeline chains Grounding DINO → SAM.

Reference code: [`IDEA-Research/GroundingDINO`](https://github.com/IDEA-Research/GroundingDINO). [Hugging Face `GroundingDinoForObjectDetection`](https://huggingface.co/docs/transformers/model_doc/grounding-dino) exposes an easy inference API.

### Grounding DINO 1.5 and 1.6

IDEA Research has released [Grounding DINO 1.5](https://arxiv.org/abs/2405.10300) (`Pro` and `Edge` variants) and subsequent 1.6 refinements — Pro targets higher accuracy; Edge targets real-time inference. Track these; they are the current open-vocab detection SOTA at the time of writing.

## YOLO-World (Cheng et al., CVPR 2024)

[**YOLO-World** ([arXiv:2401.17270](https://arxiv.org/abs/2401.17270))](https://arxiv.org/abs/2401.17270) — "Real-Time Open-Vocabulary Object Detection." A YOLOv8 variant with a text-aware head (RepVL-PAN) that supports offline (prompt-then-detect, custom vocabulary pre-computed and baked in) and online (text query at inference) modes. Three production-shaped wins:

- **Real-time inference.** YOLO-World-S runs at >50 fps on a V100; comparable to a regular YOLOv8-S. This is the first open-vocabulary detector with *YOLO latency*.
- **"Prompt-then-detect" freezes the vocabulary.** After deployment, you pre-embed your fixed set of 50 or 500 phrases once; inference becomes a classifier over that vocabulary, with no text encoder at runtime.
- **Ultralytics integration.** YOLO-World is available directly via Ultralytics' CLI as a model you can fine-tune and export.

Production stance: YOLO-World is the open-vocabulary default when latency matters and the vocabulary is semi-stable (hundreds of phrases, swappable without retraining). OWLv2 wins on hard long-tail / open-world recall at the cost of latency.

## The open-vocabulary detector decision

```
Latency sensitive, finite vocabulary?
│
├── Yes: ship YOLO-World (prompt-then-detect) on the real-time edge
│
└── No: ship Grounding DINO or OWLv2 on datacenter GPU
        │
        ├── Need phrase-level / compositional grounding?
        │     → Grounding DINO / Grounding DINO 1.5 Pro
        │
        └── Classifier-style categorical queries only?
              → OWLv2 (easier Hugging Face integration)
```

## Open-vocabulary segmentation

Open-vocabulary segmentation is primarily shipped as a pipeline rather than as a single model.

### Grounded-SAM

[Grounded-SAM](https://github.com/IDEA-Research/Grounded-Segment-Anything) chains:

```
Grounding DINO: text → boxes
  ↓
SAM: boxes → masks
  ↓
Output: (phrase, mask) tuples
```

This is the first pipeline most teams reach for when the ask is "segment this novel class without training data." [Grounded-SAM 2](https://github.com/IDEA-Research/Grounded-SAM-2) extends to video via SAM 2.

The pipeline is modular — swap Grounding DINO for OWLv2, swap SAM for SAM 2 or MobileSAM. The whole pipeline is Apache-2.0, except that upstream SA-1B / SA-V dataset licences restrict commercial training-data redistribution (chapter 04).

### OpenSeg, ODISE, FC-CLIP, CAT-Seg

These are **native** open-vocabulary segmentation models (rather than two-stage pipelines):

- [**OpenSeg** (Ghiasi et al., ECCV 2022, [arXiv:2112.12143](https://arxiv.org/abs/2112.12143))](https://arxiv.org/abs/2112.12143) — class-agnostic mask proposals + CLIP alignment.
- [**ODISE** (Xu et al., CVPR 2023, [arXiv:2303.04803](https://arxiv.org/abs/2303.04803))](https://arxiv.org/abs/2303.04803) — uses Stable Diffusion's internal features as a frozen backbone; crosses over to mod-106.
- [**FC-CLIP** (Yu et al., NeurIPS 2023, [arXiv:2308.02487](https://arxiv.org/abs/2308.02487))](https://arxiv.org/abs/2308.02487) — frozen convolutional CLIP backbone for open-vocab panoptic.
- [**CAT-Seg** (Cho et al., CVPR 2024, [arXiv:2303.11797](https://arxiv.org/abs/2303.11797))](https://arxiv.org/abs/2303.11797) — cost-aggregation on CLIP similarity maps; one of the strongest open-vocab semantic segmenters.
- [**APE** (Shen et al., CVPR 2024, [arXiv:2312.02153](https://arxiv.org/abs/2312.02153))](https://arxiv.org/abs/2312.02153) — a unified open-vocab detector + segmenter, trained with the universal visual perception framework.

Production stance: for most products, the Grounded-SAM(-2) pipeline is still easier to ship than any single native model, because the pieces are independently debuggable. Reach for OpenSeg / ODISE / FC-CLIP / CAT-Seg when you want a single model, when you need panoptic output (Grounded-SAM is mask-at-a-time), or when the upstream Grounding DINO's phrase-matching behaviour misaligns with your vocabulary.

## Fine-tuning the open-vocabulary models

An open-vocabulary detector is not a drop-in replacement for a trained class-specific detector — but it can be *fine-tuned* on a class-specific dataset while **retaining open-vocab capability**. Two shapes:

1. **Fine-tune on your class list, keep the text head frozen.** Preserves the model's open-vocab behaviour on unseen classes while improving accuracy on the specialised list.
2. **Fine-tune the text head too.** Often beats classical detectors on your specific list — but you lose the open-vocab recall on other categories.

YOLO-World and Grounding DINO both ship fine-tune configs. Treat the fine-tuned open-vocab detector as "best of both" when the product has a growing-but-mostly-known class list.

## Latency and cost envelope

Rough shipping-point numbers — treat as an order of magnitude, not a spec.

| Model | Backbone | Env | Image latency (approx.) | Notes |
|---|---|---|---|---|
| YOLO-World-S | YOLOv8-S | V100 / L4 | 10-25 ms | Real-time; prompt-then-detect for best speed |
| OWLv2-base | ViT-B/16 | A100 | 50-150 ms | Hugging Face reference baseline |
| OWLv2-large | ViT-L/14 | A100 | 150-400 ms | Highest OWLv2 accuracy |
| Grounding DINO Swin-B | Swin-B | A100 | 100-200 ms | Strong zero-shot COCO/LVIS |
| Grounding DINO 1.5 Pro | Specialised | A100 | 100-250 ms | Current open-vocab SOTA |
| Grounded-SAM | GDINO + SAM | A100 | ~500 ms (cached encoder: ~150 ms) | The classical "text → mask" pipeline |

Benchmarks live in each paper; verify numbers against your target before committing.

## Boundaries to other modules

- **The VLM encoders** come from [`mod-105`](../mod-105-vision-language-and-multimodal-models). CLIP, SigLIP, EVA-CLIP, and friends are the upstream of every open-vocabulary detector.
- **Evaluation of open-vocab under domain shift** → [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety). LVIS-rare AP is a proxy; open-world evaluation on your distribution is the real bar.
- **Generative products that consume these masks** → [`mod-106`](../mod-106-generative-vision-and-diffusion). Grounded-SAM → ControlNet / inpainting is the standard pipeline for text-driven image editing.
- **Autonomous-driving open-vocabulary** → [`mod-110`](../mod-110-perception-for-autonomous-systems). Long-tail traffic objects benefit; 3D variants exist but are specialised.

## Recommended reading at engineer depth

| Paper | Read for | Time |
|---|---|---|
| [Gu et al. — ViLD (ICLR 2022, [arXiv:2104.13921](https://arxiv.org/abs/2104.13921))](https://arxiv.org/abs/2104.13921) | The CLIP-distillation baseline that preceded modern open-vocab detectors | 45 min |
| [Minderer et al. — OWL-ViT (ECCV 2022)](https://arxiv.org/abs/2205.06230) | CLIP ViT + detection head; image-conditioned detection | 60 min |
| [Minderer et al. — OWLv2 (NeurIPS 2023)](https://arxiv.org/abs/2306.09683) | Self-training on web pseudo-labels; scaling recipe | 45 min |
| [Liu et al. — Grounding DINO (ECCV 2024)](https://arxiv.org/abs/2303.05499) | Cross-modality decoder; phrase-level grounding | 60-90 min |
| [Cheng et al. — YOLO-World (CVPR 2024)](https://arxiv.org/abs/2401.17270) | Real-time open-vocab detection; prompt-then-detect | 45-60 min |
| [IDEA-Research — Grounded-SAM(-2)](https://github.com/IDEA-Research/Grounded-Segment-Anything) + [`arXiv:2401.14159`](https://arxiv.org/abs/2401.14159) | The modular open-vocab segmentation pipeline | 45 min |
| [Xu et al. — ODISE (CVPR 2023)](https://arxiv.org/abs/2303.04803) | Open-vocab panoptic using diffusion features; mod-106 crossover | 45-60 min |

## Summary

- Open-vocabulary detection removes the fixed-class assumption; the query is the class name at inference time.
- Default detector choices: YOLO-World (real-time), Grounding DINO (compositional / phrase-level), OWLv2 (classifier-style queries + HF integration).
- Open-vocabulary segmentation ships as Grounded-SAM(-2) by default; native alternatives (ODISE, FC-CLIP, CAT-Seg, APE) are growing but still specialised.
- Fine-tuning an open-vocab detector on a known class list is the "best-of-both" shipping path when the vocabulary is growing but mostly known.
- VLM encoders (mod-105) are the upstream; generative conditioning (mod-106) and autonomous-driving perception (mod-110) are the downstream.
