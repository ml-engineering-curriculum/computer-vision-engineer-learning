# Augmentation at Scale — Albumentations, Diffusers Generative Augmentation, DALI

## Why this matters

Augmentation is the cheapest way to multiply your effective dataset. It is also the single most-abused training knob: a bad augmentation policy breaks label alignment (box labels after a random crop that cut the object in half), introduces artefacts the test distribution never sees (pink-tinted images because you normalised in the wrong colourspace), or over-regularises and hurts accuracy. The augmentation plan is an artefact — a YAML or policy module — reviewed like a training recipe.

Three shipping tools cover the space this module cares about:

- **[Albumentations](https://albumentations.ai/)** — the dominant image-augmentation library. Fast, bbox / mask / keypoint-aware, well-maintained. The pure image-space augmentation story.
- **[Hugging Face Diffusers](https://huggingface.co/docs/diffusers/index)** — the shipping library for diffusion-based *generative* augmentation. SDXL inpainting as a synthetic-augmentation operator is the operative pattern. Covered at mathematical depth in [mod-106](../mod-106-generative-vision-and-diffusion/).
- **[NVIDIA DALI](https://developer.nvidia.com/dali)** — the GPU-side data-loading pipeline. Replaces CPU-bound `DataLoader` + Albumentations when you are I/O- or CPU-bound, which is almost every large-scale CV training job on an H100 class box.

This chapter builds the augmentation plan across these three tools and names the choices you'll defend in a design review.

## Albumentations — the baseline image-space story

### Why Albumentations, not torchvision.transforms

- Faster, especially on bounding-box / segmentation-mask-aware transforms. The library is OpenCV-backed and designed for CV tasks from the start (unlike `torchvision.transforms`, which carries image-classification assumptions).
- First-class support for **joint transforms over image + bboxes + masks + keypoints**. `A.RandomCrop(256, 256)` applied to an image and its bounding boxes updates the box coordinates coherently — the kind of bug that takes a day to debug when you roll your own.
- A clean **composition + probability API**: `A.Compose([...], bbox_params=A.BboxParams(format="pascal_voc", min_visibility=0.3))`.
- A large catalogue of geometric, colour, and noise transforms covering most published augmentation recipes.

### The contract: augmentation + target transforms must stay aligned

The single most common augmentation bug in production: image transform diverges from label transform. Albumentations solves this by composing *everything* in one call:

```python
import albumentations as A
from albumentations.pytorch import ToTensorV2

transform = A.Compose([
    A.LongestMaxSize(max_size=640),
    A.PadIfNeeded(min_height=640, min_width=640, border_mode=0),
    A.HorizontalFlip(p=0.5),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, p=0.5),
    A.OneOf([
        A.RandomCrop(height=512, width=512),
        A.RandomSizedBBoxSafeCrop(height=512, width=512),
    ], p=1.0),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2(),
], bbox_params=A.BboxParams(format="pascal_voc", label_fields=["class_labels"], min_visibility=0.3))

out = transform(image=img, bboxes=bboxes, class_labels=labels)
# out["image"] has shape (3, 512, 512); out["bboxes"] has updated coords
```

Three anchor points to internalise:

1. **Bounding-box format is explicit.** `pascal_voc` is `(x_min, y_min, x_max, y_max)`; `coco` is `(x_min, y_min, width, height)`; `yolo` is normalised `(cx, cy, w, h)`. Pick one, write it on the dataset header, enforce.
2. **`min_visibility`** drops boxes whose visible fraction post-crop is below threshold. Set it or you will train on boxes that cover 2 pixels of a cat.
3. **Normalisation is a transform like any other.** It must happen *after* colour-space augmentation and *before* `ToTensorV2`. Reordering breaks the training loop silently.

### A sensible default policy for detection / segmentation

The following is a strong baseline for most natural-image detection / segmentation tasks. Tune, don't copy-paste verbatim.

```python
train_transform = A.Compose([
    A.RandomScale(scale_limit=(-0.5, 1.0), p=0.5),             # 0.5x – 2x
    A.PadIfNeeded(min_height=640, min_width=640, border_mode=0),
    A.RandomCrop(height=640, width=640),                         # or BBoxSafeRandomCrop
    A.HorizontalFlip(p=0.5),
    A.OneOf([
        A.MotionBlur(blur_limit=5),
        A.GaussianBlur(blur_limit=5),
        A.MedianBlur(blur_limit=5),
    ], p=0.2),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1, p=0.5),
    A.GaussNoise(var_limit=(10.0, 50.0), p=0.2),
    A.Normalize(mean=..., std=...),
    ToTensorV2(),
], bbox_params=A.BboxParams(format="pascal_voc", min_visibility=0.3, label_fields=["labels"]))
```

What's missing, deliberately:

- **No vertical flip by default.** Most natural scenes have gravity; vertical flip breaks the "up is up" prior. Enable only for aerial / medical / microscopy.
- **No aggressive rotation by default.** A 90° rotation of a car dataset is nonsense. For aerial / symmetric data, use `A.Rotate(limit=180)` instead.
- **No `CutOut` / `CoarseDropout` by default.** Useful for robustness but harmful at high occlusion rates for small-object detection. Tune carefully.

### Mixup, CutMix, Mosaic — the "compositional" augmentations

Three augmentations that **cannot be expressed inside a single-image Albumentations pipeline** because they combine multiple images:

- **[Mixup](https://arxiv.org/abs/1710.09412)** (Zhang et al., ICLR 2018): `x = λ·x_1 + (1-λ)·x_2`, labels mixed similarly. Classification-first; works for detection via label-mixing of bboxes with probability.
- **[CutMix](https://arxiv.org/abs/1905.04899)** (Yun et al., ICCV 2019): paste a random rectangle from image B into image A.
- **[Mosaic](https://arxiv.org/abs/2004.10934)** (YOLOv4, Bochkovskiy et al., 2020): stitch 4 images into a 2×2 grid, with bounding boxes correspondingly combined. Now the standard for YOLO-family training.

These are implemented in the model-specific training frameworks ([Ultralytics / `ultralytics`](https://github.com/ultralytics/ultralytics) has Mosaic + Mixup; [MMDetection](https://github.com/open-mmlab/mmdetection) has `MixUp`, `Mosaic`, `CutMix` as named transforms). The CV engineer specifies: "Mosaic probability 1.0 for first 250 epochs, 0.5 for next 50, off for final 10." The framework implements it.

### AutoAugment / RandAugment / TrivialAugment — the "search over policies" line

- **[AutoAugment](https://arxiv.org/abs/1805.09501)** (Cubuk et al., CVPR 2019): reinforcement-learning search over augmentation policy space. Expensive to run; use the published policies.
- **[RandAugment](https://arxiv.org/abs/1909.13719)** (Cubuk et al., NeurIPS 2020): two hyperparameters, `N` operations and `M` magnitude. Nearly as good as AutoAugment with 1000× less search. The default search-free choice.
- **[TrivialAugment](https://arxiv.org/abs/2103.10158)** (Müller, Hutter, ICCV 2021): one op per image, uniformly random magnitude. Zero hyperparameters. Nearly as good as RandAugment.

All three are available in `torchvision.transforms.v2` (`v2.RandAugment`, `v2.AutoAugment`, `v2.TrivialAugmentWide`). For detection they land in MMDetection / Detectron2 as policy transforms.

Rule of thumb: for classification use TrivialAugment as a search-free default; for detection start with Mosaic + colour jitter + flip and only add RandAugment if the colour-space test distribution is notably different from train.

## Diffusers-based generative augmentation

The theoretical ground is [mod-106](../mod-106-generative-vision-and-diffusion/); this chapter is about the operator and the policy. The operator is **SDXL inpainting** (or FLUX.1-fill, or SD3-inpaint) used as a controlled synthetic-augmentation step.

### The operator

Given a training image `x`, a mask `m` identifying "the region to resynthesise," and a prompt `c`:

```
x_aug = SDXL-Inpaint(x, m, c)
```

The output `x_aug` keeps the unmasked region pixel-identical to `x` and replaces the masked region with a plausible synthesis conditioned on `c`. The label for the unmasked region is unchanged; the label for the masked region depends on how you set up the operator.

Three practical patterns:

1. **Background-resynthesis.** Mask the background (everything outside the labelled bounding boxes); resynthesise it with varied prompts ("in a snowstorm," "at night," "on a rainy day"). Labels (the objects) are unchanged. Cheapest and safest.
2. **Object-resynthesis for intra-class diversity.** Mask one object; resynthesise with a prompt describing a variant of the same class ("a dented silver sedan with rust patches"). Label is unchanged (same class), appearance is new. Useful for long-tail class diversity.
3. **New-object insertion.** Mask a random empty region; prompt to insert a new object of a specified class. Labels **must be updated** — you now have a synthetic bounding box with a synthetic class label. Risky without careful quality control.

Diffusers skeleton for pattern 1:

```python
from diffusers import AutoPipelineForInpainting
import torch

pipe = AutoPipelineForInpainting.from_pretrained(
    "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
    torch_dtype=torch.float16,
    variant="fp16",
).to("cuda")

aug = pipe(
    prompt="a parking lot at night, light rain, wet pavement, dramatic lighting",
    image=original_image,       # PIL.Image, 1024×1024
    mask_image=background_mask, # PIL.Image, 1024×1024, white=resynthesise, black=keep
    strength=0.99,              # ~1.0 fully regenerates masked region
    guidance_scale=7.0,
    num_inference_steps=25,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
```

### Chapter-04-of-mod-106's distillation pays off here

A 25-step SDXL-inpaint takes 2-4 seconds per image on an A100. Across a 1M-image training set that's a week. Three mitigations:

- Use a **distilled variant** — LCM-SDXL at 4 steps (`latent-consistency/lcm-sdxl`) or SDXL-Lightning at 2-4 steps. ~10× speedup at a modest quality cost.
- Generate **offline, once, cached** — the augmented copies become a static synthetic-companion dataset, versioned alongside the real dataset in DVC (chapter 06).
- Generate **a fraction of the dataset only** — e.g., 10% synthetic, 90% real, with the synthetic fraction weighted equally in training. Prevents compute explosion and limits distribution drift (see sim-to-real discussion in chapter 05).

### The failure modes to actively guard against

Generative augmentation can poison a training set faster than labelling errors because the problems are statistical.

1. **Label-image drift.** Pattern 2 (object resynthesis) silently drifts the visual appearance of a class away from the dataset's true distribution. Measure the generated-vs-real class-feature distance with CLIP / DINOv2 embeddings; refuse to ingest when the drift exceeds a threshold.
2. **Mode collapse.** The diffusion model has preferences. A prompt "a car" biases toward a narrow visual mode. Vary prompts; use **IP-Adapter** or ControlNet-canny to ground the resynthesis on real-image structure.
3. **Spurious-correlation amplification.** If your prompt says "night scene," the diffusion model may always add streetlights. Model learns "streetlight ⟹ car" because every synthetic car has one. Review the generated samples for unintended feature correlation.
4. **Safety / content.** SDXL / SD 3 / FLUX can emit content you do not want in your training set. Run a content filter on all synthesis outputs. [Hugging Face's `safety-checker`](https://huggingface.co/spaces/CompVis/stable-diffusion-license) is a start; a product-specific filter is usually better.
5. **License / IP.** The SDXL / SD 3 / FLUX training corpora include copyrighted material. Check the model licence against your use case. FLUX.1 schnell is Apache-2.0; FLUX.1-dev is non-commercial. SDXL 1.0's CreativeML Open RAIL-M licence allows commercial use with carveouts. **Legal review is your job for synthesis at production scale.**

### Research references for diffusion-augmentation

- [Trabucco, Doherty, Gurinas, Salakhutdinov, "Effective Data Augmentation with Diffusion Models" (ICLR 2024, arXiv:2302.07944)](https://arxiv.org/abs/2302.07944) — a principled recipe; shows accuracy gains on fine-grained classification.
- [Azizi, Kornblith, Saharia, Norouzi, Fleet, "Synthetic Data from Diffusion Models Improves ImageNet Classification" (TMLR 2023, arXiv:2304.08466)](https://arxiv.org/abs/2304.08466) — a strong positive result, with caveats about scale.
- [He, Sun, Zheng, Chen, Yang, "Is Synthetic Data from Generative Models Ready for Image Recognition?" (ICLR 2023, arXiv:2210.07574)](https://arxiv.org/abs/2210.07574) — the "yes, but..." answer; naming the regimes where synthesis helps and where it does not.
- [Burg, Sattler, Rubinstein, Matthew, "A Data Augmentation Perspective on Diffusion Models and Retrieval" (NeurIPS 2023 workshop, arXiv:2304.10253)](https://arxiv.org/abs/2304.10253) — unifies synthesis and retrieval-based augmentation.

## NVIDIA DALI — the GPU-side data pipeline

Albumentations is CPU-bound. For large-scale training on H100 / H200 hardware, CPU preprocessing becomes the bottleneck long before GPU compute does. [NVIDIA DALI (Data Loading Library)](https://developer.nvidia.com/dali), [GitHub](https://github.com/NVIDIA/DALI), is the GPU-native replacement.

### What DALI does

- JPEG / PNG / TIFF / video decoding on the GPU via nvJPEG / nvJPEG2000 / NVDEC.
- Random crop, resize, colour-space conversion, normalisation — fused GPU kernels.
- A pipeline API that overlaps decode / preprocess / model-forward across CPU, GPU, and I/O.
- Multi-framework (PyTorch, TensorFlow, MXNet, JAX) bindings.

### A minimal PyTorch + DALI pipeline

```python
from nvidia.dali import pipeline_def, fn
from nvidia.dali.plugin.pytorch import DALIClassificationIterator, LastBatchPolicy
from nvidia.dali.types import DALIDataType

@pipeline_def(batch_size=256, num_threads=4, device_id=0)
def dali_train_pipeline(data_dir, shard_id, num_shards):
    jpegs, labels = fn.readers.file(
        file_root=data_dir,
        shard_id=shard_id, num_shards=num_shards,
        random_shuffle=True, name="Reader",
    )
    images = fn.decoders.image_random_crop(
        jpegs,
        device="mixed",
        output_type=DALIDataType.RGB,
        random_aspect_ratio=[0.75, 1.333],
        random_area=[0.08, 1.0],
    )
    images = fn.resize(images, resize_x=224, resize_y=224)
    coin = fn.random.coin_flip(probability=0.5)
    images = fn.flip(images, horizontal=coin)
    images = fn.crop_mirror_normalize(
        images, dtype=DALIDataType.FLOAT, output_layout="CHW",
        mean=[0.485*255, 0.456*255, 0.406*255],
        std=[0.229*255, 0.224*255, 0.225*255],
    )
    return images, labels.gpu()

pipe = dali_train_pipeline(data_dir="/data/imagenet/train", shard_id=rank, num_shards=world_size)
loader = DALIClassificationIterator(pipe, reader_name="Reader", last_batch_policy=LastBatchPolicy.DROP)
```

DALI is **worth the effort** when:

- Training on a multi-H100 / H200 node and `nvidia-smi` shows < 95% GPU utilisation.
- The dataset is JPEG-heavy and `pillow-simd` + Albumentations isn't keeping up.
- Training data > node RAM and OS page cache is thrashing.

DALI is **not worth the effort** when:

- You're on a single consumer GPU for research. Stick with `DataLoader` + Albumentations.
- Your augmentation stack has operations not in DALI (DALI covers most, but not everything Albumentations ships — e.g., `RandomSizedBBoxSafeCrop` is CPU-only).
- You are I/O-bound by network storage. Fix storage first (chapter 07's handoff); DALI doesn't help there.

### Alternatives in the same lane

- **[torchvision.transforms.v2](https://pytorch.org/vision/stable/transforms.html#v2-api)** — the modern torchvision API, with mixed CPU/GPU support, native bbox / mask / video transforms, and TorchScript-compatibility. Narrower op catalogue than Albumentations; good for simple pipelines.
- **[FFCV](https://github.com/libffcv/ffcv)** — Fast Forward CV; a dataset-format-level optimisation (custom `.beton` format, loader + lightweight transforms). Fast but requires format conversion; opinionated.
- **[WebDataset](https://github.com/webdataset/webdataset)** — streaming tar-sharded dataset format; pairs well with DALI for cluster training.
- **[`tf.data` service / TFDS](https://www.tensorflow.org/api_docs/python/tf/data/experimental/service)** — TensorFlow-ecosystem equivalent.

### The storage-format decision

DALI and FFCV both benefit from large contiguous shards (WebDataset `.tar`, FFCV `.beton`, or TFRecord). For a static training set this is a one-time convert step; for a continuously-growing active-learning dataset you need the shard-rebuild pipeline in your plumbing. The pipeline construction here is `ai-infra-ml-platform`'s workstream (chapter 07); the format choice is yours.

## The augmentation policy as an artefact

The augmentation policy lives as a **versioned YAML or Python config module** reviewed in PRs. Required contents:

- Per-split transforms (train / val / test / calibration — val+test are usually identity + normalisation).
- Per-class overrides (if a long-tail class needs different augmentation).
- The generative-augmentation operator spec (if any) — prompt list, inpaint model SHA, inference steps, guidance scale, generated-sample QA threshold.
- The DALI pipeline module reference.
- The version header: `augmentation_version: 2.1.0`.

Example YAML skeleton:

```yaml
augmentation_version: 2.1.0
splits:
  train:
    base:
      type: albumentations
      module: aug_policies.detection_v2.train_transform
    compositional:
      - type: mosaic
        probability: 1.0
        epochs: [0, 250]
      - type: mixup
        probability: 0.15
        epochs: [0, 260]
    generative:
      enabled: true
      fraction: 0.10
      operator: sdxl_inpaint_bg_resynthesis_v1
      operator_config:
        model_id: diffusers/stable-diffusion-xl-1.0-inpainting-0.1
        model_sha: ...
        steps: 25
        guidance_scale: 7.0
        prompt_bank: aug_policies.prompt_bank_night_rain_fog
  val:
    base:
      type: albumentations
      module: aug_policies.detection_v2.val_transform
```

Reviewers should be able to read the file and recreate the augmentation locally without reading the model code.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Buslaev et al. — [Albumentations (Information 2020)](https://www.mdpi.com/2078-2489/11/2/125) | The library's design principles | 45 min |
| Zhang et al. — [Mixup (ICLR 2018, arXiv:1710.09412)](https://arxiv.org/abs/1710.09412) | The regularisation argument | 30 min |
| Yun et al. — [CutMix (ICCV 2019, arXiv:1905.04899)](https://arxiv.org/abs/1905.04899) | The strongest single-image compositional aug | 30 min |
| Bochkovskiy, Wang, Liao — [YOLOv4 / Mosaic (arXiv:2004.10934)](https://arxiv.org/abs/2004.10934) | Mosaic's original use | 45 min |
| Cubuk et al. — [RandAugment (NeurIPS 2020, arXiv:1909.13719)](https://arxiv.org/abs/1909.13719) | Search-free policy | 30 min |
| Müller, Hutter — [TrivialAugment (ICCV 2021, arXiv:2103.10158)](https://arxiv.org/abs/2103.10158) | The hyperparameter-free line | 30 min |
| Azizi et al. — [Synthetic Data Improves ImageNet (TMLR 2023, arXiv:2304.08466)](https://arxiv.org/abs/2304.08466) | The strongest positive result for diffusion aug | 60 min |
| Trabucco et al. — [Effective Data Augmentation with Diffusion Models (ICLR 2024, arXiv:2302.07944)](https://arxiv.org/abs/2302.07944) | A recipe for fine-grained aug | 60 min |
| [NVIDIA DALI docs](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/) | The shipping GPU-side pipeline | 90 min hands-on |

## Summary

- **Albumentations** is the baseline image-space augmentation library. Use it for everything *except* multi-image compositions and GPU-side acceleration.
- The augmentation policy must keep **images, bounding boxes, masks, and keypoints consistent**. Albumentations' joint `Compose` with `bbox_params` / `keypoint_params` enforces this.
- **Mosaic, Mixup, CutMix** are multi-image augmentations implemented in training-framework code (Ultralytics, MMDetection), not in Albumentations. Specify probability and epoch schedule.
- **RandAugment** / **TrivialAugment** replace policy search for classification. **Mosaic + colour jitter + flip** is the detection default.
- **Diffusers-based generative augmentation** (SDXL / FLUX / SD3 inpainting) is a powerful operator for background resynthesis, intra-class diversification, and new-object insertion. Watch for mode collapse, spurious-correlation amplification, label-image drift, content safety, and licence.
- Distill the diffusion model (LCM / Lightning / Turbo) and / or run the generation **offline, cached, versioned** to make the compute budget tractable.
- **NVIDIA DALI** moves the data pipeline to the GPU. Worth it when `nvidia-smi` shows idle GPU during large-scale training; otherwise stay on `DataLoader` + Albumentations.
- The augmentation policy is a **versioned YAML / module artefact** with its own version header. Review it in PRs.
- Next chapter: synthetic data at programme scope — simulator-based for AV, diffusion-based for long-tail, and the sim-to-real transfer recipe.
