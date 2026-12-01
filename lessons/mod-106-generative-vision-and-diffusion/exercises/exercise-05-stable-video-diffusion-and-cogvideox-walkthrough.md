# exercise-05: Stable Video Diffusion and CogVideoX Walkthrough

**Estimated effort:** 3 hours.

## Objective

Produce **ten short video clips** — five with Stable Video Diffusion (image-to-video) and five with CogVideoX (text-to-video) — and write a short memo characterising their quality, latency, VRAM, and failure modes for a product-level decision. The goal is working-depth comfort with the two open-weights lineages chapter 05 names.

A reviewer should be able to reproduce the clips and the memo in ~90 minutes on an H100 (or ~3 hours on an A100 40 GB with offload). Running on < 24 GB GPUs is possible for SVD and CogVideoX-2B; CogVideoX-5B needs sequential CPU offload.

## Prerequisites

- Chapters 01, 02, 05 of this module.
- Chapter 06 for the eval framing — VBench is a stretch goal here, not a requirement.
- `torch`, `diffusers`, `transformers`, `accelerate`, `imageio`, `imageio-ffmpeg`, `pillow`.
- `ffmpeg` on the system PATH.
- GPU access as above.
- Legal clarity on the content you generate — these models can produce identity-adjacent content; follow your org's guidelines.

## Problem statement

Pick a **product scenario** that needs short video output. Examples:

- *"Animate product hero shots — 3-5 second subtle-motion loops for a landing page."* → SVD.
- *"Generate 5-6 second storyboard clips from a scene description."* → CogVideoX.
- *"Produce motion reference for a 3D-asset pipeline."* → Either.

### Part 1 — SVD-XT image-to-video (5 clips)

- Pick 5 source images that match your scenario. 1024×576 or 576×1024 is SVD-XT's native; crop / resize accordingly.
- Generate each clip at 25 frames, `motion_bucket_id=127`, `fps=7`, `noise_aug_strength=0.02`.
- Save as both MP4 and a 5-frame "strip" PNG for quick review.
- Record wall-clock latency and peak VRAM per clip.

### Part 2 — SVD-XT motion-knob sweep (1 source image, 3 settings)

Pick one source image from Part 1. Generate three variants:

- `motion_bucket_id=40, noise_aug_strength=0.01` (low motion).
- `motion_bucket_id=127, noise_aug_strength=0.02` (default).
- `motion_bucket_id=220, noise_aug_strength=0.1` (high motion).

Compare visually. Note the failure modes — low-motion collapses to a still; high-motion produces smear or object-permanence failure.

### Part 3 — CogVideoX text-to-video (5 clips)

- Write 5 text-prompts matched to your scenario. Prefer detailed, sentence-level prompts with explicit subject + action + scene + camera + style.
- Generate each with **CogVideoX-2B or CogVideoX-5B** — pick based on VRAM. Default config: 49 frames, 50 steps, CFG 6.
- Save MP4 and 5-frame strip.
- Record latency and peak VRAM.
- Note the difference between your 5 prompts: which ones the model follows well, which it does not.

### Part 4 — Failure-mode catalogue

For both SVD and CogVideoX, label each of your 5+5=10 clips with the failure modes from chapter 05's taxonomy:

- Flicker
- Object permanence failure
- Collapse to still
- Over-motion / smear
- Hand / limb corruption
- Camera drift
- Text rendering degradation

Even a clean clip should be labelled "no observed failures." Add a short note per clip (one sentence).

### Part 5 — Memo

Write `memo.md` (one page):

- Scenario sentence.
- SVD clips vs. CogVideoX clips: which model for which scenario, with specifics.
- Latency / VRAM table (per clip and per model).
- Failure-mode summary (which modes most common on your prompts).
- Shipping decision: SVD for prototyping your scenario, or CogVideoX, or "both open-weights fall short and we need an API."
- If "need an API," name the fallbacks (Veo, Sora, Kling, Gen-4, Luma) and acknowledge the cost.
- Safety note: consent / C2PA / audit-log requirements for the scenario.

## Requirements

1. **One command** (`python run_video.py --config video.yaml`) reproduces all 10 clips and the motion-knob sweep. Checkpoints, resolutions, and seeds come from the config.
2. **Pinned Diffusers version** in `requirements.txt`.
3. **Memory-friendly inference**: use `enable_model_cpu_offload()` and `enable_vae_tiling()` for CogVideoX; `decode_chunk_size=8` for SVD. Pin these in the harness.
4. **Fixed seeds** so clips are reproducible.
5. The memo must explicitly cite the **temporal-coherence failure-mode table** from chapter 05 for the clip labels.
6. Store the per-clip metadata (checkpoint SHA, prompt, seed, config, latency, VRAM, failure labels) as a `clips.jsonl`.

## Starter guidance

- SVD-XT loader:
  ```python
  from diffusers import StableVideoDiffusionPipeline
  pipe = StableVideoDiffusionPipeline.from_pretrained(
      "stabilityai/stable-video-diffusion-img2vid-xt",
      torch_dtype=torch.float16,
  ).to("cuda")
  pipe.enable_model_cpu_offload()
  frames = pipe(image=init_pil, num_frames=25, decode_chunk_size=8,
                motion_bucket_id=127, fps=7, noise_aug_strength=0.02).frames[0]
  ```
- CogVideoX-5B loader:
  ```python
  from diffusers import CogVideoXPipeline
  pipe = CogVideoXPipeline.from_pretrained("THUDM/CogVideoX-5b", torch_dtype=torch.bfloat16)
  pipe.enable_sequential_cpu_offload()
  pipe.vae.enable_tiling()
  video = pipe(prompt=prompt, num_inference_steps=50, num_frames=49, guidance_scale=6).frames[0]
  ```
- Encoding video: `imageio.mimwrite("clip.mp4", frames, fps=7, codec="libx264", quality=8)`. The frames list is a list of H×W×3 numpy arrays or PIL Images.
- **Crop / resize to native resolution before passing to SVD**. SVD at non-native aspect ratios produces worse motion.
- Do NOT use the Diffusers `safety_checker` on video pipelines — it is per-frame and slow; at the product level, use a classifier on the first frame only, or defer to mod-108.

## Acceptance criteria

A reviewer can:

1. Run the harness end-to-end and reproduce 10 clips + 3 motion-knob variants, inside the documented latency / VRAM envelope.
2. Watch the clips and see the failure-mode labels in `clips.jsonl` match what they see.
3. Read the memo and understand which model was picked for the scenario, with specific per-prompt evidence.
4. See the SVD motion-knob sweep visually — the "collapse to still" and "over-motion" modes should be reproducible on demand.
5. See the safety / provenance note and have a clear sense of what the shipping checklist needs beyond "the model works."

Self-check: in two sentences, explain *what the 3D causal VAE does in CogVideoX / Wan and why image-diffusion backbones cannot do it*. If you cannot, re-read chapter 05's "Two architectural lineages" and "CogVideoX" sections.

## Stretch goals

- **Chain two SVD clips** using the last frame of clip N as the init of clip N+1. Report the splice-point discontinuity visually.
- **CogVideoX-5B-I2V**: run the image-to-video variant on the same 5 source images from Part 1 and compare to SVD-XT. Expect better coherence, higher latency, higher VRAM.
- **AnimateDiff-SD-1.5**: add a third lineage — install [`AnimateDiff`](https://github.com/guoyww/AnimateDiff) or its Diffusers port, run 3 prompts on top of an SD 1.5 base + an existing aesthetic LoRA. Shows the "animate the existing aesthetic" shape.
- **VBench slice**. Run a tiny subset of VBench (subject consistency + motion smoothness only) on your 10 clips. Numbers will be noisy at this scale — the point is to see the harness working.
- **Prompt-rewriting demo**. Pick 2 of your CogVideoX prompts, rewrite them through a GPT / Claude prompt-expander (into more concrete, scene-rich descriptions), and regenerate. Compare quality. This demonstrates the DALL-E 3 / Sora recaptioning pattern from chapter 05.
- **FP8 quantisation**. For CogVideoX-5B, quantise the transformer to fp8 via `optimum-quanto` or `bitsandbytes`. Measure VRAM and quality delta.
- **Latency profile**. For CogVideoX, instrument per-step timing via `callback_on_step_end` and plot. Most time is in the transformer forward; the VAE decode is a visible single-shot cost at the end.
