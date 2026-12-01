# Promptable Segmentation — SAM and SAM 2 as Production Operators

## Why this matters

SAM changed what segmentation is for. Before SAM, a segmentation model was something you *trained* against a fixed class list. After SAM, segmentation is also an *operator* — a pretrained function you call with a prompt (a point, a box, a mask, or in SAM 2 a video clip and a few clicks) and it returns a mask. No labelled data for your domain; no fine-tune.

This changes what the CV engineer owns. You still train task-specific detectors and segmenters (chapters 01-03). But you also integrate SAM / SAM 2 as a **production operator** for three jobs the trained models cannot do cheaply:

1. **Data labelling.** Click-to-segment makes human annotators 5-10× faster.
2. **Interactive product features.** "Tap to select" in a photo app, "click to extract" in a design tool, "box the object" in a review UI.
3. **Long-tail / open-vocabulary segmentation,** usually paired with a detector or text grounder (Grounding DINO + SAM; chapter 06).

SAM is not a replacement for Mask2Former or YOLO-seg. It is a different *shape* of segmentation that composes with them.

## SAM — Segment Anything Model (Kirillov et al., ICCV 2023)

[*Segment Anything*](https://arxiv.org/abs/2304.02643) (Kirillov et al., Meta FAIR, 2023) released three things together:

1. **A model.** A ViT image encoder (ViT-B / L / H, with H as the reference) + a prompt encoder (points, boxes, text, dense masks) + a lightweight mask decoder that outputs three candidate masks + a confidence score for each. The decoder is extremely cheap — you pay the encoder cost once per image and then every prompt is ~milliseconds.
2. **A dataset — SA-1B.** 1.1 billion masks over 11 million licensed images, built by a data-engine loop where SAM-in-training labels images that humans then correct. The largest segmentation dataset by three orders of magnitude at release. SA-1B is [released under a research licence](https://ai.meta.com/datasets/segment-anything/) — ok for training, read the terms before commercial redistribution.
3. **A reference codebase.** [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything), Apache-2.0, with Automatic Mask Generator and prompt-at-a-time APIs.

### What SAM predicts, and what it does not

SAM is **class-agnostic**. The mask decoder predicts "which pixels belong to the object you prompted" — it does not predict the class. If your product needs a class label, you need a classifier on top of the mask (or a detector upstream that generated the box prompt in the first place).

SAM returns **three candidate masks per prompt** at three scales — a tiny submask, a mid-scale mask, a whole-object mask — with confidence scores. The product decides which to use. In most interactive apps, the highest-confidence mask is correct; when it is not, exposing the three candidates in a UI gives the user a cheap fallback.

### The encoder-decoder cost split

The practical production fact about SAM:

- The **image encoder** (ViT-H: ~632M parameters) is expensive — ~400ms on an A100 for a 1024×1024 image.
- The **prompt + mask decoder** is cheap — ~4ms per prompt once the encoder has run.

The deployment pattern falls out of this split:

- **Encode once, prompt many.** For interactive UIs, run the encoder once when the image loads, cache the embedding, then every click or box prompt runs only the decoder.
- **Batch encode, then stream decoder.** For data-labelling pipelines, pre-compute image embeddings in a batch job; then annotators drive the decoder from a cached embedding.
- **MobileSAM / FastSAM / EfficientSAM for edge.** [MobileSAM (Zhang et al., [arXiv:2306.14289](https://arxiv.org/abs/2306.14289))](https://arxiv.org/abs/2306.14289) replaces the ViT-H encoder with a Tiny-ViT distilled from SAM; [FastSAM (Zhao et al., [arXiv:2306.12156](https://arxiv.org/abs/2306.12156))](https://arxiv.org/abs/2306.12156) uses a YOLOv8-seg trained on SA-1B subset; [EfficientSAM (Xiong et al., CVPR 2024, [arXiv:2312.00863](https://arxiv.org/abs/2312.00863))](https://arxiv.org/abs/2312.00863) uses SAMI-pretrained ViT. Use these when SAM-H latency is a product blocker.

### The three SAM operator modes

| Mode | Prompt | Use case |
|---|---|---|
| **Click prompt** | Positive / negative point(s) | Interactive annotation, "tap to select" in a product |
| **Box prompt** | 2D bbox (often from a detector) | Detector → SAM pipeline (classifier upstream; SAM produces precise mask) |
| **Everything mode (AMG)** | None — SAM auto-prompts a dense grid | Dataset bootstrapping, "give me every object" scanning |

The **Automatic Mask Generator** (AMG) prompts SAM on a dense grid of points, deduplicates by NMS, and returns every object SAM finds. AMG is slower (~10× encoder work) but is the mode that opened up SAM for exploratory data labelling and the Grounded-SAM pipeline (chapter 06).

## SAM 2 — Segment Anything in Images and Videos (Ravi et al., ICLR 2025)

[*SAM 2: Segment Anything in Images and Videos*](https://arxiv.org/abs/2408.00714) (Ravi et al., Meta FAIR, 2024) extends SAM in four production-shaped ways:

1. **Video segmentation.** SAM 2 maintains a **memory bank** of past frames' embeddings and mask decodings. A click on frame 1 propagates a mask across frames 2 to N via streaming, with arbitrary additional clicks for correction. This is the capability that was missing in SAM — tracking a mask across time.
2. **Image segmentation is also better.** On the SAM-23 image eval, SAM 2 beats SAM on 8/9 datasets with ~6× faster image inference.
3. **New dataset — SA-V.** ~51k videos, ~643k masklets (per-object temporal masks). Released alongside the model.
4. **Unified architecture.** The image-encoder cost is lower than SAM's (Hiera backbone instead of ViT-H), and the same model handles images and videos — a single embedding path.

The reference code is [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2), Apache-2.0, with explicit `ImagePredictor` and `VideoPredictor` APIs.

### Production patterns SAM 2 enables

- **Video-labelling pipelines.** Label frame 1 with a few clicks; SAM 2 propagates the mask across the clip. Correct any drift with one or two more clicks. This is the one labelling-tool improvement most teams feel immediately.
- **Interactive video editing / background replace / sports / medical.** Masks that persist across frames are the raw material for every video-AI product.
- **Long-tail object tracking with promptable initialisation.** Instead of training a tracker (chapter 05), prompt SAM 2 once per object and let it stream — covered where the trade-off matters in chapter 05.

### What SAM 2 still does not do

- **Classifier.** Same class-agnostic property as SAM. Pair with a detector or Grounding DINO upstream.
- **Dense auto-prompting on video.** SA-V and SAM 2 are designed around interactive prompting; AMG-equivalent for video is possible but not first-class.
- **Real-time on edge NPUs today.** The ViT / Hiera encoder is still expensive. Edge deployment needs distillation (MobileSAM-style for SAM 2 is an active research direction).

## Deployment patterns

### Pattern 1: Interactive annotation tool

```
UI loads an image
  ↓
Backend: run SAM / SAM 2 image encoder, cache the embedding keyed by image id
  ↓
User click → frontend sends (image id, points) → backend runs decoder only
  ↓
Return 3 candidate masks → UI shows best one; "variants" dropdown for the other two
```

Latency budgets: encoder ≤ 2 seconds (one-time, on load); decoder ≤ 100 ms per click. This is the pattern [Labelbox](https://labelbox.com/), [CVAT](https://www.cvat.ai/), [FiftyOne](https://docs.voxel51.com/), and [Roboflow](https://roboflow.com/) have all adopted.

### Pattern 2: Detector + SAM pipeline

```
Detector (YOLO / Mask2Former / Grounding DINO) → (class, box, score) per object
  ↓
For each box: SAM box-prompt → refined precise mask
  ↓
Postprocess: filter by score, dedupe, cls-specific threshold → final (cls, mask) set
```

Use when the detector you have produces coarse boxes but your downstream needs tight masks — robot grasping, matting, image editing. SAM adds ~200ms per image on A100 for the encoder plus ~4ms per box; cached embedding reduces the per-image cost to the decoder work.

### Pattern 3: Grounded-SAM / open-vocabulary pipeline

```
Text prompt ("cat sitting on a laptop")
  ↓
Grounding DINO or OWLv2: text → boxes
  ↓
SAM / SAM 2: boxes → masks
  ↓
Return (phrase, mask) tuples
```

Covered in chapter 06. This is the pipeline that unlocks "segment this novel class without any training data."

### Pattern 4: Video labelling / editing with SAM 2

```
User clicks on an object in frame 0
  ↓
SAM 2 produces frame-0 mask + stores in memory bank
  ↓
Propagate forward frame-by-frame with mask-decoder calls
  ↓
Annotator adds corrective clicks on any frame where drift appears
  ↓
Export masklet per object → downstream training dataset or video product
```

The critical production control is **how often to insert a corrective frame** — drift accumulates on long clips. Budget one corrective interaction every ~30 frames as a starting point and tune per domain.

## When not to use SAM / SAM 2

Not every segmentation problem is a SAM problem.

- **Known class list, fixed input distribution, high-volume inference.** Train Mask2Former or YOLOv8-seg. You will get better per-pixel accuracy at a fraction of the inference cost.
- **Semantic segmentation with stuff classes** (road, sky, grass). SAM is class-agnostic and instance-shaped; it will not produce a coherent "sky" region. Use Mask2Former / SegFormer.
- **Dense, heavily occluded scenes** (retail shelves, cell microscopy). SAM's AMG produces many duplicates and ambiguous mask candidates; a trained panoptic model usually wins.
- **Edge NPU, real-time.** Even MobileSAM / FastSAM / EfficientSAM is slower than YOLOv8-seg at the same accuracy on most mobile accelerators today. Verify on your target.

## Licensing

- **SAM / SAM 2 code**: Apache-2.0 — commercial use permitted.
- **SAM weights**: Apache-2.0.
- **SAM 2 weights**: Apache-2.0 for the main checkpoints; verify at [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2).
- **SA-1B dataset**: a research-use licence; redistribution and commercial use have restrictions — [read the terms](https://ai.meta.com/datasets/segment-anything/) before using SA-1B to train a shipping product.
- **SA-V dataset**: similar research-use terms; [see the SAM 2 dataset licence](https://github.com/facebookresearch/sam2).

Legal signoff on the dataset licence is often more restrictive than the weights licence; name both at review time.

## Recommended reading at engineer depth

| Paper / repo | Read for | Time |
|---|---|---|
| [Kirillov et al. — SAM (ICCV 2023)](https://arxiv.org/abs/2304.02643) | Promptable-segmentation formulation; prompt encoder design; the data engine; SA-1B construction | 90 min |
| [Ravi et al. — SAM 2 (ICLR 2025)](https://arxiv.org/abs/2408.00714) | Memory-bank architecture; streaming video segmentation; Hiera backbone | 90 min |
| [`facebookresearch/segment-anything`](https://github.com/facebookresearch/segment-anything) README + Automatic Mask Generator notebook | How the three prompting modes actually look in code | 45 min |
| [`facebookresearch/sam2`](https://github.com/facebookresearch/sam2) README + the two inference notebooks | ImagePredictor vs VideoPredictor APIs; propagation + correction loop | 60 min |
| [Zhang et al. — MobileSAM ([arXiv:2306.14289](https://arxiv.org/abs/2306.14289))](https://arxiv.org/abs/2306.14289) | Distillation recipe + why ViT-H is the latency bottleneck | 30 min |

## Summary

- SAM / SAM 2 are **promptable segmentation operators**, not trained-per-class models. Pair with a classifier, detector, or text grounder upstream.
- The encoder-decoder cost split (expensive encoder, cheap decoder) drives the production deployment pattern — cache the embedding, prompt the decoder many times.
- SAM 2 adds streaming video segmentation via a memory bank; this is the capability that unlocked video-labelling and video-editing products.
- Ship SAM in: interactive annotation tools, detector-then-mask pipelines, Grounded-SAM open-vocab pipelines, SAM 2 video-labelling.
- Do not ship SAM when the class list is known and fixed, when stuff-class semantic seg is the task, or when the surface is edge-NPU-real-time — train Mask2Former / YOLOv8-seg / SegFormer instead.
- Licence: code is Apache-2.0, weights are Apache-2.0, datasets (SA-1B, SA-V) are research-licensed — check before productising.
