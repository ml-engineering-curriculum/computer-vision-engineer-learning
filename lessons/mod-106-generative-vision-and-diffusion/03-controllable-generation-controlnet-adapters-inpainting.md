# Controllable Generation — ControlNet, T2I-Adapter, IP-Adapter, InstantID, Inpainting

## Why this matters

A text-to-image model with a clean prompt is a demo. A **product** is the same model plus controls — a pose, a layout, a reference image, a mask, an identity. Every shipping text-to-image / text-to-video product in 2025 is a carefully-staged composition of the base backbone from chapter 02 with **spatial conditioners**, **reference-image conditioners**, **inpainting / outpainting masks**, and the occasional **identity preserver**. The compositional taxonomy is where the staff-level decision lives.

The expectation: given a product requirement — "lock the character's pose to this skeleton," "restyle this photo in the artist's aesthetic," "keep the person recognisable across variations," "fill in the sky but leave the building" — pick the right conditioner (or composition of conditioners), know which backbone it ships against, know its memory / latency cost, and know the failure modes.

This chapter is the taxonomy, not an exhaustive catalogue.

## The one picture — where conditioners plug in

```
text(s)  ──► text encoder(s) ──┐
                                │
reference  ──► image encoder ──┤          ┌────► output
(CLIP / DINO)                   ├─► c  ──►│
                                │          │ UNet / MM-DiT
spatial    ──► ControlNet ─────►│          │  (ε / v / velocity)
(pose, edge,   T2I-Adapter       │          │       ▲
 depth, seg)                    │          │       │
                                │          │    x_t, t
mask + init ──► inpaint latents ─┘          │
(in VAE space)                              │
                                            ▼
                                   sampler → VAE decoder → pixels
```

Four broad families of conditioners, each with its own insertion point:

1. **Spatial-structure conditioners** (ControlNet, T2I-Adapter, ControlNet-XS). Inject a dense spatial signal (edge, depth, pose, segmentation) into the UNet / MM-DiT via a side-channel branch.
2. **Reference-image conditioners** (IP-Adapter, Reference-Only, PhotoMaker). Inject an image embedding into the text-attention stream so the output resembles a reference without copying it pixel-for-pixel.
3. **Identity conditioners** (InstantID, PuLID, PhotoMaker, IP-Adapter-FaceID). Specialisation of (2) using a face encoder; preserves recognisable identity across pose / lighting / style changes.
4. **Masked / partial-input conditioners** (inpainting, outpainting, image-to-image `strength`). Start from a real latent plus a mask and denoise selectively.

Each family has a different attachment point, a different training story, and different composition rules. The rest of the chapter walks them in that order.

## Spatial-structure conditioners

### ControlNet — the canonical pattern

[**Zhang, Rao, Agrawala**, "Adding Conditional Control to Text-to-Image Diffusion Models" (ICCV 2023, [arXiv:2302.05543](https://arxiv.org/abs/2302.05543))](https://arxiv.org/abs/2302.05543). The paper that turned diffusion from a prompt-only toy into a shipping-grade controllable system.

The idea in one paragraph: clone the encoder half of the diffusion backbone's UNet, keep the base model **frozen**, and train the clone (the "ControlNet branch") on `(conditioning, image)` pairs. Connect the clone's layer outputs back into the base UNet's decoder via **zero-convolutions** — 1×1 convs initialised at zero. At training step zero, the ControlNet branch contributes exactly zero to the base output (preserving the base's prior); gradient flow pushes the zero-convs non-zero over training.

Why it worked where previous attempts hadn't:

- **Zero-initialisation** prevents destructive early-training interference with the base model's prior.
- **Trainable copy of the full encoder** has enough capacity to learn arbitrary spatial conditioning.
- **Frozen base** keeps the model's original generative distribution intact — no catastrophic forgetting.
- **Per-conditioning checkpoint**: one ControlNet is trained per conditioning type (depth, canny, pose, ...). You can swap and compose at inference.

A ControlNet adds **~360 M parameters** to SD 1.5 (~860 M base) — ~40% of base. Inference cost adds the ControlNet-branch forward pass: ~1.3× latency, ~1.4× VRAM.

**Standard conditioning preprocessors** (always run **before** the ControlNet, never raw image → ControlNet):

| Conditioning | Preprocessor (pip install `controlnet_aux`) | Use for |
|---|---|---|
| `canny` | `CannyDetector` (OpenCV Canny edges) | Preserving fine edge structure; line art |
| `depth` | `MidasDetector`, `ZoeDetector`, `DepthAnythingV2Detector` | 3D composition; parallax-faithful generation |
| `openpose` | `OpenposeDetector` | Human pose / hand skeleton |
| `mlsd` | `MLSDdetector` | Architectural lines; straight edges |
| `seg` | `UniformerDetector` / `OneformerDetector` / `Mask2FormerDetector` (ADE20K / COCO classes) | Layout from semantic map |
| `scribble` / `softedge` / `hed` | `HEDdetector`, `PidiNetDetector` | Rough sketch → image |
| `lineart` / `lineart_anime` | `LineartDetector`, `LineartAnimeDetector` | Line-art preservation |
| `normal` | `NormalBaeDetector` | Surface-normal conditioning |
| `tile` | downsample-then-upscale conditioning | High-res upsampling without blur |
| `inpaint` | mask + noised init | See the masked-input section below |

A rule that saves many hours: **the preprocessor is part of the ControlNet contract**. A ControlNet trained on `MidasDetector` depth will produce washed-out results if you feed it `DepthAnythingV2Detector` depth, even though both look like depth maps — the distribution of depth values is different, and the ControlNet's conditioning input is calibrated to the one it saw at training. Check the ControlNet's model card for the exact preprocessor.

Diffusers API shape:

```python
from diffusers import StableDiffusionXLControlNetPipeline, ControlNetModel, AutoencoderKL
import torch

controlnet = ControlNetModel.from_pretrained(
    "diffusers/controlnet-canny-sdxl-1.0",
    torch_dtype=torch.float16,
)
pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    controlnet=controlnet,
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a bronze statue of a dancer",
    image=canny_edge_map,                 # pre-computed with CannyDetector
    controlnet_conditioning_scale=0.8,    # the control strength knob
    control_guidance_start=0.0,
    control_guidance_end=0.8,             # drop control in late steps for more freedom
).images[0]
```

Three knobs to internalise:

- `controlnet_conditioning_scale ∈ [0, 1+]` — how strongly the ControlNet biases sampling. `1.0` is "faithful to the conditioning"; drop to `0.5-0.7` when the conditioning fights the prompt.
- `control_guidance_start / end ∈ [0, 1]` — fraction of the timesteps across which the ControlNet is active. Dropping control in late steps lets the model add detail the conditioning doesn't specify (a classic "sketch early, paint free late" recipe).
- **Multiple ControlNets in parallel.** Pass a list of ControlNet models and a list of conditioning images — Diffusers will sum the contributions weighted by per-adapter scales. Stacking pose + canny is a staple of ControlNet workflows.

### T2I-Adapter — the cheaper alternative

[**Mou et al.**, "T2I-Adapter: Learning Adapters to Dig out More Controllable Ability" (AAAI 2024, [arXiv:2302.08453](https://arxiv.org/abs/2302.08453))](https://arxiv.org/abs/2302.08453). Contemporaneous with ControlNet; smaller and faster, slightly lower fidelity.

Instead of cloning the encoder, train a lightweight ~77 M-parameter CNN that extracts multi-scale features from the conditioning map and **adds** them to the UNet's encoder features at each resolution. No full-encoder clone; no zero-convs.

Trade-offs vs ControlNet:

- ~4× fewer parameters, ~1.1× latency vs ~1.3× for ControlNet.
- Slightly weaker control fidelity on hard conditioning (OpenPose hand-level detail degrades more).
- Compose cleanly with ControlNet — T2I-Adapter + ControlNet is a valid stack when you want cheap style control plus one strong spatial control.

**When to reach for it**: tight VRAM / latency budget; conditioning that is "soft" (style, colour palette) rather than hand-level pose precision; stacking multiple cheap conditioners.

### ControlNet-XS and ControlNet-SD3 variants

The 2024–2025 generation of control adapters:

- [**ControlNet-XS** (Heidelberg / Stability, [project page](https://vislearn.github.io/ControlNet-XS/))](https://vislearn.github.io/ControlNet-XS/) — a ControlNet variant with ~50× fewer parameters by sharing weights between the base and control branches at every resolution. Comparable fidelity, large memory win.
- **ControlNet for SD 3** and **ControlNet for FLUX.1** — late-2024 / 2025 ports to the MM-DiT backbones. The attachment point changes (MM-DiT blocks instead of UNet encoder), but the training pattern — frozen base + zero-init side-channel — is the same. Ecosystem density is **much** lower than SDXL at the time of writing; verify the specific ControlNet exists for your backbone before planning on it.

## Reference-image conditioners

### IP-Adapter — the ship default

[**Ye, Zhang, Zhan, Liu, Liu, Zheng**, "IP-Adapter: Text Compatible Image Prompt Adapter for Text-to-Image Diffusion Models" (arXiv:2308.06721](https://arxiv.org/abs/2308.06721))](https://arxiv.org/abs/2308.06721). Tencent. The clean way to condition on an image without inpainting / img2img.

The mechanic: pass the reference image through a **frozen CLIP ViT image encoder**, project the CLIP embedding into the UNet's text-embedding space with a small trainable projection, and add **decoupled cross-attention layers** to each UNet block that attend to the image embedding in parallel to the text embedding. "Decoupled" is the load-bearing word — image and text cross-attention have separate K / V projections, so the model learns to weigh them independently.

Why it works where "ControlNet with image as conditioning" doesn't: the CLIP embedding is a **semantic** embedding, not a spatial one. IP-Adapter asks "make an image like this, under the text prompt," not "make an image whose pixel-level structure matches this." Perfect for style / subject reference without copying.

Diffusers API:

```python
pipe.load_ip_adapter(
    "h94/IP-Adapter",
    subfolder="sdxl_models",
    weight_name="ip-adapter_sdxl.bin",
)
pipe.set_ip_adapter_scale(0.6)

image = pipe(
    prompt="a watercolor painting of a forest",
    ip_adapter_image=reference_style_image,
).images[0]
```

Knobs:

- `ip_adapter_scale ∈ [0, 1+]` — image-prompt strength. `1.0` lets the image override text; `0.3-0.6` is the typical product default (image biases style, text drives content).
- **Face-specific variant**: `ip-adapter-faceid` / `ip-adapter-faceid-plus-v2` use an [InsightFace](https://github.com/deepinsight/insightface) ArcFace face embedding instead of CLIP; see the identity section below.
- **Plus variants**: `ip-adapter-plus_sdxl.bin` / `ip-adapter-plus_sd15.bin` use the CLIP ViT-H image encoder with *patch* tokens (fine-grained), giving stronger reference fidelity at the cost of a slight loss of prompt obedience.

**When to reach for it**: style transfer, aesthetic reference, "give me more of this," subject-centric generation when ControlNet pose is too restrictive. The single most useful non-ControlNet conditioner in the SDXL ecosystem.

### T2I-Adapter Style, Reference-Only, and the long tail

A number of early-2023 reference conditioners — **Reference-Only** (AUTOMATIC1111 built-in), **Shuffle T2I-Adapter**, **Style Adapter** — predate IP-Adapter. They work but are strictly dominated by IP-Adapter on quality and are maintained less actively. Reach for them only if your pipeline is stuck on SD 1.5 and specific legacy recipes depend on them.

## Identity conditioners — keeping the person recognisable

Identity preservation is a pernicious problem. IP-Adapter at high scale over-copies the reference; LoRA fine-tuning on one person's photos works but takes minutes to hours per subject. The 2023–2024 generation of **identity conditioners** aim for **zero-shot**: one reference face → recognisable generations with pose / style / scene freedom.

### InstantID

[**Wang, Huang, Yan, Jin, Zhou, Hu, Liao, Lu, Zhou**, "InstantID: Zero-shot Identity-Preserving Generation in Seconds" ([arXiv:2401.07519](https://arxiv.org/abs/2401.07519))](https://arxiv.org/abs/2401.07519). InstantX team. SDXL-first.

Two-branch architecture:

- **IdentityNet** — an ArcFace face embedding projected into the UNet's text embedding space (IP-Adapter-FaceID lineage).
- **ControlNet-pose** — accepts a face-landmark map as spatial conditioning, locking face position and orientation.

The composition is what makes it work: the semantic conditioner carries "who," and the spatial conditioner carries "where / how posed." Both are zero-shot, no per-subject training.

Caveats: SDXL-only in the reference implementation; identity fidelity degrades on non-frontal poses and non-adult faces; adversarial / consent considerations are first-class (chapter 06 and mod-108).

### PhotoMaker

[**Li et al.**, "PhotoMaker: Customizing Realistic Human Photos via Stacked ID Embedding" (CVPR 2024, [arXiv:2312.04461](https://arxiv.org/abs/2312.04461))](https://arxiv.org/abs/2312.04461). Tencent / Shanghai AI Lab. Different take: stack multiple reference images (4-10 of the same person) into a single ID embedding via a trainable aggregator; attach to the UNet similar to IP-Adapter.

More data per subject (vs InstantID's single-shot) buys higher fidelity and better pose freedom. The right choice when a product collects a mini-gallery per user.

### PuLID

[**Guo et al.**, "PuLID: Pure and Lightning ID Customization via Contrastive Alignment" ([arXiv:2404.16022](https://arxiv.org/abs/2404.16022))](https://arxiv.org/abs/2404.16022). ByteDance. Combines identity conditioning with Lightning-style 1-step sampling; particularly good at preserving ID at low step counts.

### The contract — which identity conditioner for which product

| Need | Conditioner | Reference count | Backbone |
|---|---|---|---|
| Single selfie → avatar variations | InstantID | 1 | SDXL |
| Mini-gallery → stylised portraits | PhotoMaker | 4-10 | SDXL / SD 1.5 |
| Face-ID + stacking without pose lock | IP-Adapter-FaceID-Plus-v2 | 1-5 | SDXL / SD 1.5 |
| 1-step latency budget + ID | PuLID | 1 | SDXL / FLUX |
| Per-user bespoke fine-tune | DreamBooth / LoRA fine-tune | 5-30 | Any, offline training | → Hand off to `fine-tuning-engineer` |

## Masked / partial-input conditioners — inpainting, outpainting, image-to-image

The simplest conditioner is "start from a real image, not noise." The `strength` and `mask` parameters are often what the product actually needs.

### Image-to-image — the `strength` knob

[Diffusers `StableDiffusionImg2ImgPipeline` / `StableDiffusionXLImg2ImgPipeline`](https://huggingface.co/docs/diffusers/using-diffusers/img2img). Given an initial image `x_0`:

1. VAE-encode to `z_0`.
2. Add noise to get `z_τ` at timestep `τ = strength · T`.
3. Run the reverse chain from `τ` to `0`.

`strength = 1.0` is pure text-to-image; `strength = 0.0` returns the original; `strength = 0.3-0.7` is the product-typical range for "restyle this but keep the structure." Strength composes naturally with ControlNet / IP-Adapter and is often the first control knob you reach for — it is zero additional parameters and no model to load.

Rule of thumb: when a product manager says *"restyle this image,"* always try `strength=0.5` img2img **before** reaching for a ControlNet. It is free.

### Inpainting

A **real** inpainting model is a checkpoint trained with mask conditioning — the UNet expects 9 input channels (4 latent + 1 mask + 4 masked-latent) instead of 4. Examples: [`runwayml/stable-diffusion-inpainting`](https://huggingface.co/runwayml/stable-diffusion-inpainting) (SD 1.5-based), [`diffusers/stable-diffusion-xl-1.0-inpainting-0.1`](https://huggingface.co/diffusers/stable-diffusion-xl-1.0-inpainting-0.1). Use `StableDiffusionInpaintPipeline` / `StableDiffusionXLInpaintPipeline`.

Alternatives for backbones without a dedicated inpainting model:

- **"Non-inpainting" inpainting** — run img2img with `strength=1.0` and mask-blend the result with the original in VAE latent space. Works, but seams are harder to hide. Diffusers' standard inpaint pipeline will do this for a non-inpainting checkpoint.
- **ControlNet-Inpaint** — a ControlNet trained specifically for inpainting takes `(masked image, mask)` as conditioning. Compatible with any base model.
- **Soft Inpainting / Differential Diffusion** ([Levin & Fried, 2024, arXiv:2306.00950](https://arxiv.org/abs/2306.00950)) — per-pixel strength; the mask becomes a continuous `[0,1]` map letting edges blend smoothly.

### Outpainting

Outpainting is inpainting with the mask being "everything outside the original image." Mechanically identical to inpainting, but the base model's priors on image completion matter more because there is no neighbouring content inside the frame to constrain the generation. SDXL and FLUX produce substantially better outpainting than SD 1.5 because of the size / crop / target conditioning in SDXL and the general prompt-fidelity in FLUX.

### Mask contract — what preprocessing matters

- **Binary vs soft masks.** Soft-edged masks (dilation + Gaussian blur, ~5-20 px) produce smoother transitions than hard-edged masks.
- **Mask inversion.** Diffusers / A1111 / ComfyUI sometimes disagree on "1 = inpaint" vs "1 = keep." Check your pipeline's convention once and lock it down.
- **Mask resolution.** The mask is downsampled 8× to match the VAE latent; features smaller than ~8 pixels on the mask will be lost.

## Composition rules — the hard part

Stacking conditioners is where the staff-level judgement lives. The compatibility matrix for SDXL:

|  | ControlNet | T2I-Adapter | IP-Adapter | Inpaint | LoRA | Img2img |
|---|---|---|---|---|---|---|
| ControlNet | ✓ (multi) | ✓ | ✓ | ✓ (inpaint-CN) | ✓ | ✓ |
| T2I-Adapter | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| IP-Adapter | ✓ | ✓ | ✓ (multi) | ✓ | ✓ | ✓ |
| Inpaint model | ✓ | ✓ | ✓ | n/a | ✓ | n/a |
| LoRA | ✓ | ✓ | ✓ | ✓ | ✓ (multi) | ✓ |
| Img2img | ✓ | ✓ | ✓ | n/a | ✓ | n/a |

All combinations are compatible at the API level. The **quality** interactions are the actual constraint:

- **ControlNet + IP-Adapter**: typically fine at IP-Adapter scale ≤ 0.6 + ControlNet scale ≈ 0.8. Higher IP-Adapter scales over-ride the spatial control.
- **Two ControlNets** (pose + canny, depth + openpose): sum weights to ~1.0-1.2. Above that, the sampler produces ghosted / overcommitted structures.
- **IP-Adapter + inpainting**: use the inpaint model; pass the reference as `ip_adapter_image`. The IP-Adapter conditioning applies to the inpainted region.
- **LoRA + ControlNet + IP-Adapter**: all three compose, but the aesthetic of the LoRA can fight the IP-Adapter reference. Expect per-product tuning.
- **CFG scale scales everything.** Higher CFG amplifies both the prompt and the conditioner contributions; if the conditioned output looks oversaturated, the fix is often **lower CFG**, not lower adapter scale.

**A default stacking recipe that rarely explodes:**

```
backbone        : SDXL 1.0 base (or FLUX.1-schnell for 4-step latency)
LoRA(s)         : ≤ 2 LoRAs, each at weight 0.6-0.8 — product aesthetic
ControlNet      : 1 strong spatial control, scale 0.7-0.9, guidance_end=0.8
IP-Adapter      : 1 reference image, scale 0.4-0.6 — style / subject
inpainting      : use dedicated SDXL inpaint checkpoint when mask present
sampler         : DPM++ 2M Karras, 25-30 steps
CFG scale       : 5-7 (lower than the base-model default of 7.5)
```

Whatever your product, start here and move one knob at a time.

## The product-need → conditioner cheat sheet

| Product need | First conditioner | If that fails |
|---|---|---|
| "Restyle this photo" | img2img `strength=0.5` + prompt | + IP-Adapter at scale 0.3 for style anchor |
| "Preserve this layout" | ControlNet depth or canny | + T2I-Adapter edge stack |
| "Preserve this pose" | ControlNet OpenPose | + ControlNet depth |
| "Preserve this person's face" | InstantID or PhotoMaker | → LoRA fine-tune (fine-tuning-engineer) |
| "Match this aesthetic" | IP-Adapter scale 0.6 | + Style LoRA |
| "Fill in this region" | SDXL inpainting checkpoint | + ControlNet-Inpaint |
| "Extend the canvas" | Outpainting via inpaint checkpoint | + img2img on stitched canvas |
| "Line-art → colour" | ControlNet lineart | + T2I-Adapter colour |
| "Sketch → image" | ControlNet scribble | + img2img on the sketch |
| "Depth map → image" | ControlNet depth | + ControlNet normal |
| "Semantic layout → image" | ControlNet seg | + ControlNet depth |

## Backbone ↔ conditioner ecosystem — what actually exists

The uncomfortable truth: adapter density varies dramatically by backbone. Verify before promising.

| Backbone | ControlNet / adapter density |
|---|---|
| SD 1.5 | Densest; every conditioner exists multiple ways |
| SDXL 1.0 | Very dense; the shipping default |
| SD 2.1 | Sparse; legacy |
| SD 3 / 3.5 | Moderate and growing — depth, canny, pose ControlNet-style ports exist; face-identity adapters lag |
| FLUX.1-dev | Growing fast — BFL's `FLUX.1-Depth` / `FLUX.1-Canny` / `FLUX.1-Redux` ship as separate conditioning checkpoints (non-commercial); community ControlNets exist |
| FLUX.1-schnell | Lagging — most adapters are trained on dev weights |

The licensing nuance: a ControlNet trained against **FLUX.1-dev** inherits the FLUX non-commercial license. Verify the ControlNet's license separately from the base model.

## Memory and latency cost

Approximate deltas on top of the base-model cost from chapter 02, SDXL 1.0, fp16, 30 steps, 1024×1024.

| Conditioner | +VRAM | +Latency |
|---|---|---|
| ControlNet (one) | ~1.5 GB | +25-40% |
| T2I-Adapter (one) | ~0.5 GB | +5-10% |
| IP-Adapter | ~0.7 GB | +10-15% |
| InstantID (IdentityNet + pose ControlNet) | ~2.2 GB | +40% |
| Inpaint model | 0 (replaces base) | 0 (replaces base) |
| LoRA (one, rank 32) | ~0.1 GB | +2-5% |
| Img2img | 0 | − (fewer steps) |

Stacking adds roughly linearly. ControlNet + IP-Adapter on SDXL at 1024 is ~14 GB VRAM, ~6-7 s on an A100 for 30 steps. Chapter 04's distillation knocks the latency by a factor of 4-8×.

## Safety and consent

Identity conditioners and inpainting create a straight path to deepfake / impersonation misuse. The shipping checklist:

- **Consent gate** — enforce at the API layer that identity references come with user consent. Mandatory for product deployment.
- **Face-area detection + review** — flag generations where a known public person is likely rendered. Hand off to mod-108 and the `ai-eval-engineer` for the eval and policy stack.
- **Content provenance** — sign generations with [C2PA](https://c2pa.org/) credentials. Diffusers has first-class [C2PA integration](https://huggingface.co/docs/diffusers/main/en/optimization/c2pa) <!-- needs-research: confirm the current status of C2PA signing in Diffusers before shipping as fact -->.
- **Audit log** — store `(user, prompt, conditioning hashes, output hash)` for every generation; retention per legal.

Chapter 06 picks up the evaluation of these safety properties.

## Fine-tune boundary

A reminder from chapter 02: per-subject fine-tuning (DreamBooth, LoRA on a few photos), full-aesthetic LoRA training, and identity-adapter training are all **`fine-tuning-engineer` work** (peer, level 30). Your chapter-03 scope is "compose existing adapters." The handoff contract:

- You deliver: adapter stack baseline numbers, prompt / conditioning pairs that fail, target metrics (identity similarity, prompt-adherence, aesthetic).
- They deliver: a fine-tuned LoRA / adapter whose numbers beat your baseline without regressing the base model's prior.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Zhang, Rao, Agrawala — [ControlNet (ICCV 2023, arXiv:2302.05543)](https://arxiv.org/abs/2302.05543) | Zero-conv side-channel conditioning; the shipping pattern | 90 min |
| Mou et al. — [T2I-Adapter (AAAI 2024, arXiv:2302.08453)](https://arxiv.org/abs/2302.08453) | The lightweight alternative | 45 min |
| Ye et al. — [IP-Adapter (arXiv:2308.06721)](https://arxiv.org/abs/2308.06721) | Decoupled cross-attention; reference-image conditioning | 60 min |
| Wang et al. — [InstantID (arXiv:2401.07519)](https://arxiv.org/abs/2401.07519) | Zero-shot identity + pose composition | 60 min |
| Li et al. — [PhotoMaker (CVPR 2024, arXiv:2312.04461)](https://arxiv.org/abs/2312.04461) | Stacked-ID conditioning | 45 min |
| Guo et al. — [PuLID (arXiv:2404.16022)](https://arxiv.org/abs/2404.16022) | ID + fast sampling composition | 45 min |
| Lugmayr et al. — [RePaint (CVPR 2022, arXiv:2201.09865)](https://arxiv.org/abs/2201.09865) | The inpainting baseline paper | 60 min |
| Avrahami, Lischinski, Fried — [Blended Latent Diffusion (ACM TOG 2023, arXiv:2206.02779)](https://arxiv.org/abs/2206.02779) | Latent-space mask blending | 45 min |
| [Diffusers — ControlNet / IP-Adapter / inpainting tutorials](https://huggingface.co/docs/diffusers/using-diffusers/controlnet) | Current API; composition patterns | 2 h hands-on |
| [controlnet_aux repo](https://github.com/huggingface/controlnet_aux) | The canonical preprocessor collection | 30 min to scan |

## Summary

- Controllable generation is four conditioner families: **spatial structure** (ControlNet, T2I-Adapter), **reference image** (IP-Adapter), **identity** (InstantID, PhotoMaker, PuLID), and **masked inputs** (inpainting, outpainting, img2img).
- ControlNet's zero-conv side-channel pattern is the shipping default for dense spatial control; T2I-Adapter is the cheap substitute.
- IP-Adapter's decoupled cross-attention is the shipping default for reference-image conditioning; identity adapters extend it with ArcFace embeddings.
- The preprocessor is part of the conditioner contract — Midas depth ≠ ZoeDepth ≠ DepthAnythingV2. Check the model card.
- All conditioners compose at the API level; the quality interactions are the real constraint. Lower CFG + scale ≤ 0.8 + guidance_end 0.8 is a stacking recipe that rarely explodes.
- Adapter ecosystem density is the hidden backbone-choice constraint: SD 1.5 ≈ SDXL ≫ SD 3.5 > FLUX. Verify your adapter exists before promising the product.
- Per-subject or per-aesthetic fine-tuning is `fine-tuning-engineer` scope; your job is to compose existing adapters and defend when fine-tuning is needed.
- Identity conditioners sit on a deepfake fault line; consent gates, provenance signing, and audit logs are shipping requirements, not optional.
- Chapter 04 attacks the inference latency these conditioners add via few-step distillation.
