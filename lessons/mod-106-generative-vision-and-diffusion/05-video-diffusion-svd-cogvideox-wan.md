# Video Diffusion — Stable Video Diffusion, CogVideoX, Wan, Sora References

## Why this matters

Video-diffusion moved from research demos to shipping products in 2023–2025. Stable Video Diffusion (SVD) in late 2023 was the first open-weights image-to-video model you could actually use; CogVideoX in mid-2024 was the first open-weights text-to-video competitive with closed systems; Wan 2.1 / 2.2 extended it further; closed systems (OpenAI Sora, Google Veo, Runway Gen-3 / Gen-4, Kling, Luma Dream Machine, Pika) raised the public bar every six months.

The staff-level expectation is **working depth**, not research depth: you can pick between the open-weights backbones for a product, size the compute and VRAM, know the temporal-coherence failure modes, and defend the fallback plan when the model does not produce what the prompt describes. Deep research-grade video-diffusion work — training a new model from scratch, inventing a temporal module — sits at `fine-tuning-engineer` + the ML-research track.

This chapter is the working map: what is shipping, what each model is architecturally, what the compute budget looks like, and when to reach for which.

## The two architectural lineages

Open-weights video diffusion in 2025 forks into two broad lineages, mirroring the image side:

1. **UNet-based image → video** — extend a pretrained image diffusion backbone (SD 2.1 / SDXL) with **temporal layers** interleaved among the spatial layers. Stable Video Diffusion (SVD) and AnimateDiff are in this family.
2. **MM-DiT-based text → video** — build a transformer that operates on **spacetime latent tokens** from a video VAE, trained with flow-matching and T5 conditioning. CogVideoX, Wan, and (by inference from the Sora report) Sora are in this family.

Lineage 1 is cheaper and cleaner for short clips (2-4 seconds) at image resolution. Lineage 2 is more expensive but produces the longer, higher-coherence clips that read as "proper video" rather than "image with motion."

## The forward process, extended to video

Chapter 01's forward process extends trivially: let `x_0` be a video tensor of shape `(T_frames, H, W, C)` rather than an image. Train the network to predict the noise `ε` from `x_t` and a timestep `t`. The math is unchanged. The engineering is where the cost comes from:

- **Memory**: an SDXL image is 1024×1024×4 latent = 16k values; a 5-second CogVideoX 720p video is 49 frames × 90 × 160 × 16 ≈ 11M latent values — 700× more.
- **Temporal coherence**: the network must learn that the dog in frame 10 is the same dog as in frame 1. Spatial-only convolutions do not transfer this.
- **Compute**: flops scale linearly in frames; attention scales **quadratically** in tokens if applied globally across spacetime. This is the single biggest architectural question video diffusion has faced.

## Stable Video Diffusion (SVD) — the open-weights image-to-video baseline

[**Blattmann, Rombach et al.**, "Stable Video Diffusion: Scaling Latent Video Diffusion Models to Large Datasets" (Stability AI, [arXiv:2311.15127](https://arxiv.org/abs/2311.15127))](https://arxiv.org/abs/2311.15127). Released November 2023. Image-to-video; **not text-to-video** directly.

Architecture:

- **Base**: SD 2.1 UNet, extended with **temporal attention and temporal convolution** layers inserted after every spatial attention / conv block. The temporal attention is 1D across frames at each spatial position.
- **Training**: the two-stage recipe is the paper's main empirical contribution — pretrain on a large (uncurated) video dataset at low resolution, then fine-tune on a smaller curated set. This "data curation" study is the paper's most-cited result.
- **Conditioning**: the input image is encoded by the VAE and concatenated to the noise at every frame (so the model sees "this is frame 0" implicitly). A CLIP ViT-H image embedding is passed through the standard cross-attention stream. **No text encoder.**
- **Outputs**: 14 frames (SVD) or 25 frames (SVD-XT). Native resolution 576×1024 / 1024×576. At 6–30 fps depending on sampler config.

Two shipping variants on Hugging Face:

- [`stabilityai/stable-video-diffusion-img2vid`](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid) — 14 frames.
- [`stabilityai/stable-video-diffusion-img2vid-xt`](https://huggingface.co/stabilityai/stable-video-diffusion-img2vid-xt) — 25 frames. The one you use.

Diffusers API:

```python
from diffusers import StableVideoDiffusionPipeline
import torch

pipe = StableVideoDiffusionPipeline.from_pretrained(
    "stabilityai/stable-video-diffusion-img2vid-xt",
    torch_dtype=torch.float16,
).to("cuda")

frames = pipe(
    image=init_image,
    num_frames=25,
    decode_chunk_size=8,                # VAE-decode a few frames at a time; OOM-saver
    motion_bucket_id=127,               # motion-amount conditioning: 0 ≈ still, 255 ≈ wild
    fps=7,                              # frame-rate conditioning
    noise_aug_strength=0.02,            # input-image noise augmentation
).frames[0]
```

Critical knobs:

- **`motion_bucket_id`** (0-255): SVD was trained with motion-bucket conditioning. 127 is the shipped default; higher = more motion, more likely to collapse; lower = less motion, closer to a still image.
- **`noise_aug_strength`**: how much noise is added to the init image before it is seen by the model. Higher = more creativity / motion; lower = more faithful but can produce "still life with small motions."
- **`decode_chunk_size`**: the VAE decoder runs frame-by-frame; a chunk size of 8 instead of 25 drops VRAM substantially at the cost of a slight end-of-chunk discontinuity.

Realities:

- **No text conditioning.** You condition on a start image and a motion scalar — that is it. For text-driven video, compose with an upstream text-to-image step (SDXL / FLUX) to produce the init image.
- **Short clips.** 25 frames at 7 fps is ~3.5 seconds. Longer-form is a stitching problem, see below.
- **Quality is 2023-generation.** Kling 1.5 / 2.0 / Sora / Veo have moved past it on motion coherence and object persistence; SVD is the open baseline and the easiest way to prototype.

VRAM: ~16 GB fp16 for SVD-XT at 25 frames; with CPU offload and chunked VAE, ~8 GB feasible.

### AnimateDiff — the "add temporal layers to any SD 1.5" line

[**Guo et al.**, "AnimateDiff: Animate Your Personalized Text-to-Image Diffusion Models without Specific Tuning" (ICLR 2024, [arXiv:2307.04725](https://arxiv.org/abs/2307.04725))](https://arxiv.org/abs/2307.04725). Contemporaneous with SVD. Trains a **temporal-attention adapter** that plugs into any SD 1.5 UNet, so you can take any community-fine-tuned SD 1.5 checkpoint and animate it. The AnimateDiff motion module ships separately from the base.

Limits: SD-1.5-based, so 512-native, and the motion range is more limited than SVD. But the "plug-in to any fine-tune" property is unique in 2025; it is still the right pick when the product has an existing SD 1.5 aesthetic LoRA they refuse to re-build.

## CogVideoX — the open-weights MM-DiT text-to-video

[**Yang et al.**, "CogVideoX: Text-to-Video Diffusion Models with An Expert Transformer" (THUDM / Zhipu, [arXiv:2408.06072](https://arxiv.org/abs/2408.06072))](https://arxiv.org/abs/2408.06072). Released August 2024. The first open-weights text-to-video model that produces 5–6-second clips at 720p with reasonable text fidelity and motion coherence.

Architecture:

- **3D causal VAE** that tokenises the video into **spacetime patches** (time compression ≈ 4×, spatial 8× per axis). This is the big architectural move the family shares with (what the Sora tech report describes of) Sora.
- **MM-DiT with expert-transformer blocks**. Text and video tokens share attention but have **separate MLP** blocks per modality. 2 B (CogVideoX-2B) and 5 B (CogVideoX-5B) parameters; 7 B variants in the CogVideoX1.5 generation.
- **Conditioning**: T5-XXL text encoder, same as SD 3 / FLUX. The T5 branch does the heavy semantic lifting.
- **Flow-matching** training objective (chapter 01), with a rectified-flow-style reflow stage.
- **Output**: 49 frames at 8 fps = ~6 seconds, 720×480 (2B) or 720×480 / 1360×768 (5B / 1.5).

Variants:

- [`THUDM/CogVideoX-2b`](https://huggingface.co/THUDM/CogVideoX-2b) — 2 B parameters, cheaper.
- [`THUDM/CogVideoX-5b`](https://huggingface.co/THUDM/CogVideoX-5b) — 5 B parameters, 2024-OSS quality ceiling.
- [`THUDM/CogVideoX-5b-I2V`](https://huggingface.co/THUDM/CogVideoX-5b-I2V) — image-to-video variant.
- `CogVideoX1.5-5B-I2V` / `CogVideoX1.5-5B-SAT` — the Jan 2025 upgrade with 10-second generation.

Diffusers API:

```python
from diffusers import CogVideoXPipeline
pipe = CogVideoXPipeline.from_pretrained(
    "THUDM/CogVideoX-5b",
    torch_dtype=torch.bfloat16,
).to("cuda")

video = pipe(
    prompt="A detailed shot of a cat gracefully leaping onto a wooden table ...",
    num_inference_steps=50,
    num_frames=49,
    guidance_scale=6,
).frames[0]
```

VRAM and latency:

- **CogVideoX-5B at fp16 full-precision**: ~36 GB VRAM. OOM on A100 40 GB with default settings; 80 GB A100 or H100 recommended.
- **CogVideoX-5B with CPU offload + bf16**: ~12 GB VRAM, ~10 min per clip on an A100.
- **CogVideoX-2B**: ~16 GB fp16; comfortably on A100 40 GB.

Realities:

- **5-10 seconds of 720p video per generation.** Longer than SVD, shorter than Sora's advertised 60 s.
- **Prompt fidelity is strong** — T5-XXL does its work. Complex multi-object prompts work better than SVD's img2vid baseline.
- **Motion coherence is uneven** on fine-grained actions (hands, writing, complex interactions). Expect to filter heavily.
- **Latency**: CogVideoX-5B at 50 steps on an H100 takes ~5 min per clip. Not real-time anything.

## Wan — the Alibaba open-weights line

[**Alibaba DAMO / Wan**, "WAN 2.1 Technical Report" ([blog](https://wanxai.com/))](https://wanxai.com/) and [`Wan-AI/Wan2.1-T2V-14B`](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B). Early 2025. The next generation of open-weights text-to-video; successor in spirit to CogVideoX.

Architectural highlights (per the technical report):

- 14 B-parameter flow-matching MM-DiT; 1.3 B parameter smaller variant.
- 3D causal VAE with higher temporal compression than CogVideoX.
- Text-to-video, image-to-video, and video-to-video variants in the same family.
- Native support for **up to 8 seconds at 720p**.
- Open weights under an Apache-2.0-style license (confirm per variant).

Why it matters: at the time of writing, Wan 2.1 / 2.2 is the strongest open-weights text-to-video model and the right default for new product work when the compute budget fits. SD 3.5-tier compute / VRAM applies.

<!-- needs-research: Confirm the exact license of each Wan 2.1 / 2.2 variant and its current public leaderboard ranking before quoting externally. -->

## The Sora reference — architectural insight from the tech report

[**OpenAI Sora** ([technical report, February 2024](https://openai.com/research/video-generation-models-as-world-simulators))](https://openai.com/research/video-generation-models-as-world-simulators). Closed weights; 60-second 1080p generation at launch; wide product release via ChatGPT Plus in late 2024.

The tech report is light on specifics but names three architectural moves:

- **Spacetime patches**: encode variable-resolution, variable-length video as a sequence of spacetime patch tokens (a video analogue of ViT patches). This is the architectural idea CogVideoX and Wan explicitly adopt.
- **Scalable diffusion transformer** on those spacetime patches — a DiT, not a UNet. The Peebles & Xie DiT paper ([arXiv:2212.09748](https://arxiv.org/abs/2212.09748)) is the architectural ancestor.
- **Video-native training data at scale**, including synthetic and licensed video with GPT-assisted recaptioning (same pattern as DALL-E 3 recaptioning).

You will not deploy Sora. But you should be able to explain the "spacetime patches + DiT + T5 + recaptioning" stack when a stakeholder asks why CogVideoX / Wan look the way they do — because they descend from the same intellectual lineage.

### Other closed references

- [**Google Veo 2 / Veo 3**](https://deepmind.google/technologies/veo/) — Google's flagship text-to-video, 4K generation, strong physics coherence. Shipping via Vertex AI.
- [**Runway Gen-3 / Gen-4**](https://runwayml.com/) — commercial product with strong motion coherence; proprietary.
- [**Kling 1.5 / 2.0 / 2.5**](https://kling.kuaishou.com/) — Kuaishou. One of the strongest public models on physics coherence.
- [**Luma Dream Machine**](https://lumalabs.ai/dream-machine) — commercial; particularly strong camera-motion control.
- [**Pika / Hailuo / MiniMax**](https://pika.art/) — various commercial offerings.

Public benchmarks place these systems ahead of open-weights on most axes; chapter 06 covers the evaluation.

## The temporal-coherence failure-mode taxonomy

Video-diffusion models fail in characteristic ways. Know them so you recognise them in the output and can report them cleanly.

| Failure mode | Symptom | Common cause | Mitigation |
|---|---|---|---|
| **Flicker** | Per-pixel noise from frame to frame; small-detail shimmer | Temporal module too weak; frame-independent noise at decode | Lower `motion_bucket_id`, use the latest checkpoint, decode larger chunks |
| **Object permanence failure** | A subject vanishes / appears / morphs between frames | Diffusion has no notion of object persistence; long context tokens drop detail | Shorter clips, better prompts, use I2V with a strong init frame |
| **Collapse to still** | Nearly motionless output | Motion conditioning too low; or bad training-data bias on the prompt type | Raise `motion_bucket_id` / `noise_aug_strength` |
| **Over-motion / smear** | Blurry, warping output | Motion conditioning too high; CFG too high | Lower motion and CFG |
| **Hand / limb corruption** | Classic diffusion-hand pathology, amplified over time | Insufficient training data for complex articulation | Mask the region and inpaint-per-frame, or re-prompt |
| **Camera-drift** | Scene pans when it should be static | Temporal module overfits on training-set camera motion | Explicit "static camera, no zoom" prompt; motion-bucket low |
| **Text-rendering in motion** | Text that was correct in frame 0 degrades | T5 conditioning is per-frame; no explicit text-rendering coherence | Avoid text-in-video; rely on post-process overlays |

Expect **content filtering** to be a real part of a shipping video-generation product: the acceptance rate of "usable" generations is 20-60% for even the best open models in 2025. Multi-sample + preference-pick is often part of the inference loop, not an afterthought.

## Longer-form video — stitching and extension

Open-weights models produce 4-10 seconds per inference; product requirements often ask for 30-60 seconds. The techniques:

1. **Chain extension** — generate a clip, use its last frame as the init of the next clip, splice. Produces visible discontinuities at splice points; the strongest short-clip models are often the worst at this because their motion is too dynamic.
2. **FreeNoise / rolling-noise stitching** ([Qiu et al., ICLR 2024, arXiv:2310.15169](https://arxiv.org/abs/2310.15169)) — share noise across overlapping windows; extend without retraining.
3. **Model-native long-form** — some backbones (CogVideoX1.5, Wan 2.2) support ≥ 10-second generation directly; prefer this when available.
4. **Hierarchical sketch → in-fill** ([LVDM, VideoCrafter2, Lumiere-style](https://arxiv.org/abs/2211.13221)) — generate a sparse set of keyframes, then infill temporal frames. Not yet a shipping pattern in open-weights.

For most products in 2025, **generate multiple short clips + stitch manually** is the honest answer. "One-shot 60-second video from a prompt" is a closed-model capability.

## The shipping comparison table

Approximate numbers; benchmark on your own data. fp16 / bf16, standard config.

| Model | Params | Max clip | Max res | VRAM | Latency H100 | Text cond? | License |
|---|---|---|---|---|---|---|---|
| **SVD-XT** | ~1.5 B | 25 frames (~3 s) | 1024×576 | ~16 GB | ~45 s | ✗ (I2V) | Stability NC Research |
| AnimateDiff | SD 1.5 base + ~400 MB | ~16 frames (~2 s) | 512 | ~6 GB | ~30 s | ✓ (via SD 1.5) | base-model license |
| **CogVideoX-2B** | 2 B | 49 frames (~6 s) | 720×480 | ~16 GB | ~2 min | ✓ T5-XXL | Apache-2.0 |
| **CogVideoX-5B** | 5 B | 49 frames (~6 s) | 720×480 | ~24 GB (offload) | ~5 min | ✓ T5-XXL | CogVideoX License |
| CogVideoX1.5-5B | 5 B | 81 frames (~10 s) | 1360×768 | ~24 GB (offload) | ~8 min | ✓ T5-XXL | CogVideoX License |
| **Wan 2.1 T2V 14B** | 14 B | ~8 s | 720p | ~40 GB (offload) | ~10 min | ✓ T5 | Apache-ish (verify) |
| Sora / Veo / Kling / Gen-4 | closed | 10-60 s | 1080p-4K | closed | closed | ✓ | API only |

<!-- needs-research: Verify each row's exact numbers against the model card / tech report and the current CogVideoX / Wan version at the time this content ships. -->

## The staff-level decision rubric

1. **Do you need text-to-video, or image-to-video?**
   - Image-to-video → SVD-XT (cheap, battle-tested) or CogVideoX-5B-I2V (better quality, more VRAM).
   - Text-to-video → CogVideoX or Wan; SVD + upstream SDXL/FLUX for the init image is a cheaper alternative.
2. **License?**
   - Apache-2.0 required → CogVideoX-2B (text-to-video) or Wan 1.3B (per variant verification). SVD-XT is Stability research-only.
3. **VRAM / latency budget?**
   - ≤ 16 GB → SVD, AnimateDiff, CogVideoX-2B.
   - ≤ 24 GB → CogVideoX-5B (with offload).
   - ≤ 40 GB → Wan 14B (with offload).
4. **Clip length?**
   - 2-4 s → SVD / AnimateDiff suffice.
   - 5-6 s → CogVideoX-5B.
   - 8-10 s → CogVideoX1.5 or Wan 2.1 / 2.2.
   - > 10 s → Chain extension, or closed APIs.
5. **Quality bar?**
   - "Good enough to prototype" → SVD or CogVideoX-2B.
   - "Shippable to end users" → CogVideoX-5B / Wan; expect a 30-60% rejection rate on first-pass generations.
   - "Matches Sora / Kling demos" → Closed-model API, not open weights.

**The honest default in 2025**: CogVideoX-5B or Wan 2.1 for text-to-video shipping; SVD-XT for image-to-video prototyping. Reach for Veo / Sora / Kling / Gen-4 via API when the product cannot clear the open-weights bar.

## Memory discipline — what fits on what

Video-diffusion VRAM comes from three places:

1. **The transformer's parameter weights** (fp16: `params × 2` bytes). CogVideoX-5B: ~10 GB.
2. **The activations during the forward / backward pass** (dominant for training, matters at inference for long-context models). For a 49-frame CogVideoX inference, activations peak at ~10-15 GB at fp16.
3. **The VAE decode step** — a 3D causal VAE decode of 49 frames at 720×480 is memory-heavy; chunked decode is essential.

Operational moves:

- `enable_sequential_cpu_offload()` — layer-by-layer CPU paging; essential on < 24 GB.
- `enable_vae_tiling()` + `enable_vae_slicing()` — tile / slice the VAE decode.
- `bf16` over `fp16` where the model supports it — same memory, more numerically stable for long sequences.
- **fp8 quantisation** of the transformer (via `bitsandbytes` or [torchao](https://github.com/pytorch/ao)) — ~2× VRAM reduction, 5-10% quality loss.
- **CPU-RAM budget**: offloading 5 B parameters needs ~10 GB system RAM; plan for it.

## Evaluation preview — chapter 06

- **Per-frame image metrics** (CLIPScore, FID per frame) are necessary but not sufficient.
- **VBench** ([Huang et al., CVPR 2024, arXiv:2311.17982](https://arxiv.org/abs/2311.17982)) — 16-dimension benchmark for video generation (subject consistency, background consistency, motion smoothness, dynamic degree, aesthetic quality, imaging quality, temporal flickering, etc.). The canonical video-diffusion eval.
- **VBench-2** — the 2025 expansion covering physical-coherence dimensions.
- **Per-dimension failure analysis** matters more than a single aggregate score — a model that scores high on "aesthetic" but low on "subject consistency" is a specific product trap.

## Safety and content provenance

Video amplifies the identity / deepfake concerns from chapter 03. Shipping requirements:

- Consent / opt-in gating for identity references.
- [C2PA](https://c2pa.org/) provenance signing on video output (same chain as image).
- Face-swap-style misuse review workflow — mandatory for public products.

The eval and policy stack hands off to mod-108 and the `ai-eval-engineer` peer.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Blattmann et al. — [SVD (arXiv:2311.15127)](https://arxiv.org/abs/2311.15127) | UNet + temporal layers; data-curation study | 90 min |
| Guo et al. — [AnimateDiff (ICLR 2024, arXiv:2307.04725)](https://arxiv.org/abs/2307.04725) | Plug-in temporal module for SD 1.5 | 60 min |
| Yang et al. — [CogVideoX (arXiv:2408.06072)](https://arxiv.org/abs/2408.06072) | 3D causal VAE + MM-DiT expert transformer; T5 conditioning | 2 h |
| Peebles, Xie — [DiT (ICCV 2023, arXiv:2212.09748)](https://arxiv.org/abs/2212.09748) | The DiT backbone video models adopt | 60 min |
| [OpenAI Sora technical report](https://openai.com/research/video-generation-models-as-world-simulators) | Spacetime patches; scaling-law insights | 45 min |
| Qiu et al. — [FreeNoise (ICLR 2024, arXiv:2310.15169)](https://arxiv.org/abs/2310.15169) | Training-free long-video via rolling noise | 45 min |
| Huang et al. — [VBench (CVPR 2024, arXiv:2311.17982)](https://arxiv.org/abs/2311.17982) | The multi-dimension video-eval benchmark | 60 min |
| [Diffusers — SVD / CogVideoX / Wan pipeline docs](https://huggingface.co/docs/diffusers/main/en/api/pipelines/overview) | Current API; memory-offload config | 90 min hands-on |
| [Wan technical report](https://wanxai.com/) | 2025 open-weights SOTA architecture | 60 min |

## Summary

- Open-weights video diffusion in 2025 forks into **image-to-video UNet** (SVD, AnimateDiff) and **text-to-video MM-DiT with 3D VAE** (CogVideoX, Wan).
- SVD is the easiest I2V to prototype with; AnimateDiff is the right pick to animate an SD 1.5 aesthetic.
- CogVideoX-5B is the shipping T2V default for mid-2024; Wan 2.1 / 2.2 is the strongest open model in 2025.
- The Sora lineage — **spacetime patches + DiT + T5 + recaptioning** — is the architectural idea both CogVideoX and Wan descend from; you will not deploy Sora but you should explain it.
- Closed APIs (Sora, Veo, Kling, Gen-4) remain the quality ceiling; use them for reference, not shipping, unless the product can take a per-call fee.
- Temporal-coherence failure modes (flicker, object permanence failure, over-motion) are catalogued and recognisable — know them before stakeholders ask.
- VRAM and latency are the hard engineering constraints: 5 B parameters + 49-frame 720p is a 24 GB fp16 / 5-minute-per-clip problem, not a real-time problem.
- Longer-form (>10 s) open-weights video is a stitching problem; one-shot 60 s is a closed-model capability.
- Safety (consent gates, C2PA, audit log) is a shipping requirement, not optional.
- Chapter 06 is the evaluation discipline — VBench / VBench-2 for video; per-dimension scores over single aggregates.
