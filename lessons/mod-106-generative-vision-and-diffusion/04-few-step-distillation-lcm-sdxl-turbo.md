# Few-Step Distillation — LCM, SDXL Turbo, LCM-LoRA, SD3-Turbo

## Why this matters

A 30-step SDXL inference is ~4 s on an A100 and ~10 s on an L4. A 4-step inference is ~0.5 s and ~1.3 s respectively — the difference between a "wait and see" product and a **real-time** product. That order-of-magnitude is what **few-step distillation** buys you.

The 2023–2025 generation of distillation techniques — Consistency Models, LCM, LCM-LoRA, SDXL Turbo (ADD), SDXL Lightning, Hyper-SDXL, SD3-Turbo, FLUX.1-schnell — collapse the number of sampling steps from 25-50 down to 1-8 while preserving most of the base model's quality. You, the computer-vision-engineer, will **use** these distilled models and **choose between them**. The deep engineering of a new distillation recipe (defining the loss, selecting the teacher trajectory, running the adversarial head) is `fine-tuning-engineer` scope — but you own the choice and the shipping budget.

This chapter is the map of the design space: what the techniques are, what quality / step trade they buy, and which one to reach for in a given product.

## The core idea — regress the teacher's long path into a short path

Rephrase chapter 01 in distillation terms. A trained diffusion model `ε_θ` defines a deterministic trajectory in latent space under the probability-flow ODE:

```
z_T  →  z_{T-1}  →  ...  →  z_1  →  z_0           (50 steps, teacher)
```

A **student** `f_φ(z_t, t)` tries to map any point on that trajectory directly to a point far ahead:

```
z_T  →  z_0                                         (1 step, student)
z_T  →  z_{T/2}  →  z_0                             (2 steps, student)
```

Four broad families of training objectives achieve this, and every named technique below is a specific one of them.

| Family | Loss shape | Representative |
|---|---|---|
| **Progressive distillation** | Student predicts the output of 2 teacher steps; iterate halving | Salimans & Ho 2022 |
| **Consistency models / LCM** | Student predicts `z_0` directly from any `z_t`; self-consistent across `t` | Song et al. 2023; Luo et al. 2023 |
| **Adversarial distillation** | Add a GAN-style discriminator that compares student output to real images | SDXL Turbo (ADD), LADD |
| **Rectified flow reflow** | Re-fit a straight-path flow to the teacher's trajectory samples | 2-Rectified Flow; InstaFlow |

The last decade's distillation history fits in those four rows. Modern techniques combine them (e.g., ADD = consistency-like regression + adversarial head).

## Progressive distillation — the foundational recipe

[**Salimans, Ho**, "Progressive Distillation for Fast Sampling of Diffusion Models" (ICLR 2022, [arXiv:2202.00512](https://arxiv.org/abs/2202.00512))](https://arxiv.org/abs/2202.00512). The paper that started the field.

Idea: distill a `2N`-step teacher into an `N`-step student, repeat. The student is trained on a regression loss where the target is the result of running **two** teacher steps; after convergence, you half the step count and distill again. After `log_2(1000) ≈ 10` rounds, you have a 1-step sampler.

Three practical contributions of the paper that outlasted the specific recipe:

1. **v-prediction** parameterisation (introduced in Appendix D), now the standard for distillation and zero-terminal-SNR models.
2. **Loss weighting** that handles the extreme SNR regime at small `t`.
3. **Progressive halving** as a stable training schedule.

Why you rarely implement it directly in 2025: consistency models (below) achieve the same endpoint with a single training stage rather than `log_2(T)` stages. But the ideas live inside every modern distillation recipe.

## Consistency Models — the "self-consistent" student

[**Song, Dhariwal, Chen, Sutskever**, "Consistency Models" (ICML 2023, [arXiv:2303.01469](https://arxiv.org/abs/2303.01469))](https://arxiv.org/abs/2303.01469). OpenAI. The idea that collapsed the recursive distillation stages into a single training run.

**The consistency property**: define a student `f_φ(z_t, t)` that maps any point on the teacher's probability-flow ODE trajectory directly to the trajectory's endpoint `z_0`. Train `f_φ` so that for any two points `(z_t, t)` and `(z_{t'}, t')` on the same trajectory,

```
f_φ(z_t, t)  ≈  f_φ(z_{t'}, t')  ≈  z_0
```

This is a **self-consistency** constraint — the student must produce the same prediction regardless of which `t` you query it at. The loss is `L = ||f_φ(z_{t+Δ}, t+Δ) − stop_grad(f_φ(z_t, t))||`, with the "teacher's one-step" relating `z_{t+Δ}` to `z_t`.

Two consequences:

- **One-step sampling**: feed `z_T ~ N(0, I)` to `f_φ` and read off `z_0`.
- **Multi-step sampling** by alternating: predict `z_0`, re-noise to `z_{t'}`, predict `z_0` again — iterate to refine. 4 iterations is the typical sweet spot.

The consistency-model objective is **the** foundation of the LCM family; most few-step diffusion products in 2024–2025 are consistency models under the hood.

## LCM — Latent Consistency Models

[**Luo, Tan, Huang, Li, Zhao**, "Latent Consistency Models: Synthesizing High-Resolution Images with Few-Step Inference" ([arXiv:2310.04378](https://arxiv.org/abs/2310.04378))](https://arxiv.org/abs/2310.04378). Tsinghua. Oct 2023.

The step that made consistency models practical: apply the objective in **VAE latent space** (chapter 01) on top of a pretrained Stable Diffusion teacher. 4-step 512×512 generation at near-SD-1.5 quality; 8-step at parity. Open checkpoints on Hugging Face: [`SimianLuo/LCM_Dreamshaper_v7`](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7), [`latent-consistency/lcm-sdxl`](https://huggingface.co/latent-consistency/lcm-sdxl).

API shape:

```python
from diffusers import DiffusionPipeline, LCMScheduler
import torch

pipe = DiffusionPipeline.from_pretrained(
    "latent-consistency/lcm-sdxl",
    torch_dtype=torch.float16,
).to("cuda")
pipe.scheduler = LCMScheduler.from_config(pipe.scheduler.config)

image = pipe(
    prompt="a photo of an astronaut on Mars",
    num_inference_steps=4,
    guidance_scale=1.0,                 # LCM has baked-in guidance; CFG ≠ needed
).images[0]
```

Three gotchas for shippers:

- **`LCMScheduler` is required.** LCM uses a specific sigma schedule; a mismatched scheduler produces noise.
- **Guidance is baked.** LCM internally bakes in a CFG scale from training. At inference, `guidance_scale` should be near `1.0` (no classifier-free guidance). Setting it high either does nothing (if the LCM ignored it in distillation) or produces oversaturated outputs.
- **Step count matters.** 1-2 steps works but has visible degradation; 4-8 steps is the quality sweet spot. Beyond 8, no further gain — the consistency property prevents it.

## LCM-LoRA — the universal 4-step adapter

[**Luo et al.**, "LCM-LoRA: A Universal Stable-Diffusion Acceleration Module" ([arXiv:2311.05556](https://arxiv.org/abs/2311.05556))](https://arxiv.org/abs/2311.05556). Nov 2023. **Probably the most important distillation paper for shippers.**

The move: instead of training a full LCM student (which overwrites the base model's weights), train only a **LoRA** on top of the base, with the consistency objective. The resulting ~200 MB LoRA file can be **loaded on top of any fine-tuned variant of the base** and converts it to a 4-step model.

Consequences:

- **One LCM-LoRA per base family.** One LoRA for SD 1.5, one for SDXL. Both apply to arbitrarily many community fine-tunes of those bases.
- **LoRA composition.** You can stack LCM-LoRA with aesthetic LoRAs, product LoRAs, style LoRAs. The LCM-LoRA weight (`cross_attention_kwargs={"scale": ...}` or `set_adapters()`) must be close to 1.0; aesthetic LoRAs retain their normal weight range.
- **Mix-and-match with ControlNet / IP-Adapter.** LCM-LoRA composes with chapter 03's adapters, so you can have 4-step ControlNet-conditioned SDXL without re-distilling.

This is the single technique I would highlight if you only have 15 minutes to speed up an existing pipeline.

## SDXL Turbo — adversarial diffusion distillation

[**Sauer, Lorenz, Blattmann, Rombach**, "Adversarial Diffusion Distillation" (Stability AI, [arXiv:2311.17042](https://arxiv.org/abs/2311.17042))](https://arxiv.org/abs/2311.17042). Nov 2023. Stability AI's answer to LCM — a different training objective, a different quality profile.

The distillation loss has **two terms**:

- **Score distillation loss**: a knowledge-distillation term that matches the student's `x_0` prediction against the teacher's at a sampled `(z_t, t)` — similar in spirit to consistency distillation.
- **Adversarial loss**: a frozen DINOv2 backbone is used as the feature extractor; a trainable discriminator head on top of DINOv2 features distinguishes real images from student samples. Student minimises adversarial loss as usual.

The adversarial head is the **sharpening** term — the pure regression loss tends to produce slightly-blurry outputs at 1-2 steps; the adversarial objective pushes the student into the real-image manifold.

[**SDXL Turbo**](https://huggingface.co/stabilityai/sdxl-turbo) ships SDXL at **1 step** with ~SDXL-30-step quality on preference evaluations; 4-step produces visibly better quality but diminishing returns. Released December 2023 under the Stability AI Non-Commercial Research License; a separate [SD Turbo](https://huggingface.co/stabilityai/sd-turbo) checkpoint ships SD 2.1 at 1 step.

```python
from diffusers import AutoPipelineForText2Image
pipe = AutoPipelineForText2Image.from_pretrained(
    "stabilityai/sdxl-turbo",
    torch_dtype=torch.float16,
).to("cuda")

image = pipe(
    prompt="a close-up of a hedgehog",
    num_inference_steps=1,
    guidance_scale=0.0,                   # Turbo has guidance baked out
).images[0]
```

ADD's relationship to LCM: different losses, overlapping use cases. ADD tends to produce **sharper** 1-step outputs; LCM tends to be **more composable** (LCM-LoRA exists; ADD's distilled weights do not cleanly LoRA-ify). Choose per product.

### LADD — Latent Adversarial Diffusion Distillation

[**Sauer, Boesel, Dockhorn, Blattmann, Esser, Rombach**, "Fast High-Resolution Image Synthesis with Latent Adversarial Diffusion Distillation" ([arXiv:2403.12015](https://arxiv.org/abs/2403.12015))](https://arxiv.org/abs/2403.12015). March 2024. The follow-up that moves the ADD discriminator from DINOv2-on-pixels to a discriminator on the **latent** space.

Why it matters: enables application of ADD to SD 3 / FLUX scale, where pixel-space adversarial training would be prohibitive; the SD 3.5 Turbo variants descend from this line.

## SDXL Lightning and Hyper-SDXL — the 2024 alternatives

- [**SDXL Lightning**, ByteDance ([arXiv:2402.13929](https://arxiv.org/abs/2402.13929))](https://arxiv.org/abs/2402.13929). A combination of progressive distillation + adversarial loss, with **both full-UNet checkpoints and LoRA variants**. 1 / 2 / 4 / 8 step options. Typically competitive with or slightly better than SDXL Turbo on preference benchmarks at equal step counts.
- [**Hyper-SD**, ByteDance ([arXiv:2404.13686](https://arxiv.org/abs/2404.13686))](https://arxiv.org/abs/2404.13686). A unified consistency + reward-feedback (RLHF-style human-preference optimisation) distillation; ships 1 / 2 / 4 / 8-step SDXL and SD 1.5 variants.

Both come with Apache-2.0 LoRA variants for SDXL and are the practical default when SDXL Turbo's license does not fit.

## SD3-Turbo and FLUX.1-schnell — flow-matching distillation

The flow-matching backbones (chapter 02) get their own distillation line.

- **SD 3.5 Large Turbo** — a 4-step distilled variant of SD 3.5 Large. Combines flow-matching reflow (straightening the trajectory) with adversarial distillation.
- **FLUX.1-schnell** (Apache-2.0) — the 4-step distilled variant of FLUX.1-dev. The schnell checkpoint is the result of a flow-matching-specific distillation recipe at Black Forest Labs; architecturally identical to FLUX.1-dev with different weights.

Shipper's note: **FLUX.1-schnell is the only Apache-2.0 open-weights model in the current SOTA tier.** For commercial products that need a permissive license, it is the default.

## The shipping comparison table — pick one per product

| Distilled model | Base | Steps | VRAM fp16 | License | Comes as |
|---|---|---|---|---|---|
| LCM-LoRA SD 1.5 | SD 1.5 | 4 | base + ~200 MB | OpenRAIL-M | LoRA (composable) |
| LCM-LoRA SDXL | SDXL 1.0 | 4-8 | base + ~400 MB | OpenRAIL++-M | LoRA (composable) |
| SDXL Turbo | SDXL 1.0 | 1-4 | ~12 GB | Stability NC Research | Full UNet |
| SDXL Lightning | SDXL 1.0 | 1-8 | ~12 GB | OpenRAIL++-M / Apache | LoRA or full |
| Hyper-SDXL | SDXL 1.0 | 1-8 | ~12 GB | OpenRAIL++-M | LoRA or full |
| SD 3.5 Large Turbo | SD 3.5 Large | 4 | ~22 GB | Stability Community | Full |
| **FLUX.1-schnell** | FLUX.1-dev | 1-4 | ~24 GB | **Apache-2.0** | Full |
| LCM-LoRA + ControlNet | SDXL + ControlNet | 4-8 | base + CN + LoRA | per-component | Compose |

## The decision rubric

Order questions by the hardest constraint first.

1. **License?**
   - Apache-2.0 required → **FLUX.1-schnell** (highest quality) or **Hyper-SDXL / SDXL Lightning LoRA** (lower VRAM).
   - OpenRAIL++-M acceptable → SDXL Lightning / Hyper-SDXL / LCM-LoRA SDXL.
   - Research / internal only → add SDXL Turbo and SD 3.5 Turbo to the option set.
2. **VRAM / step budget?**
   - ≤ 8 GB fp16 → LCM-LoRA SD 1.5 or SDXL Lightning LoRA on a quantised SDXL.
   - ≤ 12 GB fp16 → SDXL Turbo / SDXL Lightning / Hyper-SDXL / LCM-LoRA SDXL.
   - ≥ 24 GB fp16 or fp8 FLUX → FLUX.1-schnell.
3. **Must compose with existing LoRA / ControlNet?** → Prefer a **LoRA-shaped distillation** (LCM-LoRA, SDXL Lightning LoRA, Hyper-SDXL LoRA) over a full-UNet one (SDXL Turbo). LoRA stacks; full UNets replace.
4. **Quality bar at the given step count?** → Benchmark on your prompts with chapter 06's metrics. Public leaderboards say Hyper-SDXL ≈ SDXL Lightning > SDXL Turbo at 4 steps in 2024 <!-- needs-research: refresh with the current preference-leaderboard numbers before quoting externally -->. Your prompts and aesthetic may invert it.

**Shipping defaults I would quote back to a stakeholder in late 2025:**

- Need **real-time (1-step) SDXL on a consumer GPU**: SDXL Lightning LoRA at 2-step or Hyper-SDXL LoRA at 2-step, composed with your product LoRA.
- Need **real-time SDXL with full control (ControlNet + IP-Adapter)**: LCM-LoRA SDXL at 4-step. The LoRA shape is what makes the composition clean.
- Need **best-quality open commercial 4-step**: FLUX.1-schnell.
- Need **1-step SDXL**: SDXL Turbo if the research license fits; else Hyper-SDXL at 1-step with quality caveats.

## Why CFG behaves differently in distilled models

A subtle trap: classifier-free guidance assumes a **two-forward-pass** inference (conditional + unconditional). Most distilled models **bake the CFG scale into the student** during training, so:

- Setting `guidance_scale > 1.0` at inference **does nothing** on a model trained with CFG baked in.
- Setting `guidance_scale` on a model that was NOT trained with CFG distillation may do nothing or may produce artifacts.
- Negative prompts **often do not work** on distilled models. The sampler API accepts them but the model ignores them, or worse, degrades silently.

Check the model card. If a distilled model advertises "guidance embedded" / "guidance distilled", treat CFG as a non-knob and tune your prompt directly.

## Memory and latency budget — the chapter's payoff

SDXL 1.0 base @ 30 DPM++ steps vs. the distilled variants, fp16, 1024×1024, on an A100 40 GB and an L4 24 GB. Approximate.

| Pipeline | Steps | A100 latency | L4 latency | VRAM |
|---|---|---|---|---|
| SDXL base | 30 | 4.2 s | 10 s | 12 GB |
| SDXL + LCM-LoRA | 4 | 0.7 s | 1.6 s | 12 GB |
| SDXL Turbo | 1 | 0.2 s | 0.5 s | 12 GB |
| SDXL Lightning LoRA | 2 | 0.4 s | 0.9 s | 12 GB |
| Hyper-SDXL LoRA | 2 | 0.4 s | 0.9 s | 12 GB |
| FLUX.1-dev | 25 | 12 s | OOM | 24 GB |
| FLUX.1-schnell | 4 | 2.0 s | 5 s | 24 GB |

The 5–20× latency win is the whole point. The caveat: distilled models **lose a bit of quality**. On preference benchmarks the 4-step LCM or 2-step Lightning is 5-10% lower on human-preference metrics than the 30-step base <!-- needs-research: cite specific HPSv2 / ImageReward numbers from the distillation papers if included -->. That is the engineering trade — chapter 06 is how you measure whether it is acceptable.

## Combining distillation with chapter 03's adapters

The composition rules extend chapter 03:

- **LCM-LoRA + aesthetic LoRA + ControlNet**: compose freely. `scheduler = LCMScheduler`, `num_inference_steps = 4-8`, `guidance_scale = 1.0`.
- **SDXL Turbo + ControlNet**: works but quality at 1 step + ControlNet is lower than 4-step LCM + ControlNet. The ControlNet forward adds latency even at 1-step diffusion.
- **IP-Adapter + distilled base**: IP-Adapter composes but tends to over-dominate at low step counts (fewer steps = less time for the base's prior to express). Drop `ip_adapter_scale` 20-30% relative to the non-distilled recipe.
- **FLUX.1-schnell + FLUX ControlNets**: works; latency win is substantial.

## Handoff — `fine-tuning-engineer` scope

The handoff contract for new distillation recipes:

- **Your scope (computer-vision-engineer, level 40)**: evaluate the available distilled checkpoints, pick one, defend the pick against the base-model baseline on chapter-06 metrics, write the integration, and own the production latency / VRAM / quality trade.
- **`fine-tuning-engineer` scope (peer, level 30)**:
  - Training a new distilled variant of a product-specific fine-tuned checkpoint (e.g., "distill our brand SDXL LoRA into a 4-step LoRA").
  - Implementing a new distillation objective (ADD / LADD / reflow / consistency) from scratch.
  - Running the compute-intensive distillation training sweeps.
  - Debugging distillation-training failures (collapsed-to-grey, discriminator overfit, consistency-loss divergence).

The handoff artefact you deliver is the **evaluation report**: on your product prompts, with chapter 06's metrics, where the off-the-shelf distilled model falls short and where it does not. That is the brief the fine-tuning engineer needs.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Salimans, Ho — [Progressive Distillation (ICLR 2022, arXiv:2202.00512)](https://arxiv.org/abs/2202.00512) | Foundational recipe; v-prediction | 60 min |
| Song, Dhariwal, Chen, Sutskever — [Consistency Models (ICML 2023, arXiv:2303.01469)](https://arxiv.org/abs/2303.01469) | The consistency objective; multi-step iteration | 90 min |
| Luo et al. — [LCM (arXiv:2310.04378)](https://arxiv.org/abs/2310.04378) | Consistency in latent space; SD-compatible | 60 min |
| Luo et al. — [LCM-LoRA (arXiv:2311.05556)](https://arxiv.org/abs/2311.05556) | The LoRA-shaped distillation that composes | 60 min |
| Sauer et al. — [ADD / SDXL Turbo (arXiv:2311.17042)](https://arxiv.org/abs/2311.17042) | Adversarial distillation; 1-step sampling | 60 min |
| Sauer et al. — [LADD (arXiv:2403.12015)](https://arxiv.org/abs/2403.12015) | Adversarial distillation in latent space; SD3-Turbo lineage | 45 min |
| Lin et al. — [SDXL Lightning (arXiv:2402.13929)](https://arxiv.org/abs/2402.13929) | Progressive + adversarial distillation, LoRA checkpoints | 60 min |
| Ren et al. — [Hyper-SD (arXiv:2404.13686)](https://arxiv.org/abs/2404.13686) | Consistency + reward-feedback | 60 min |
| Liu et al. — [Rectified Flow (ICLR 2023, arXiv:2209.03003)](https://arxiv.org/abs/2209.03003) | Reflow as a distillation mechanism | 60 min |
| [Diffusers — distilled scheduler / pipeline docs](https://huggingface.co/docs/diffusers/main/en/tutorials/inference_with_lcm) | API; composition patterns | 90 min hands-on |

## Summary

- Few-step distillation turns a 25-50-step diffusion model into a 1-8-step sampler, a 5-20× latency improvement at a 5-10% quality cost.
- Four families: **progressive distillation**, **consistency models (LCM)**, **adversarial distillation (ADD / LADD)**, **rectified-flow reflow**. Modern techniques combine them.
- **LCM-LoRA** is the single most practically-important move — a 200-400 MB adapter that converts any SD 1.5 / SDXL fine-tune into a 4-step model and composes with ControlNet / IP-Adapter / aesthetic LoRAs.
- **SDXL Turbo / SDXL Lightning / Hyper-SDXL** are the full-checkpoint 1-step / few-step options for SDXL; license and LoRA-vs-full-checkpoint shape distinguish them.
- **FLUX.1-schnell** is the Apache-2.0 open-weights SOTA for 4-step sampling.
- Classifier-free guidance is **baked in** on most distilled models; setting CFG scale at inference often does nothing or regresses quality.
- Pick with the rubric: license, VRAM, LoRA-composability, quality at your step budget. Defaults: LCM-LoRA SDXL for composable; FLUX.1-schnell for Apache-2.0 quality; SDXL Turbo for 1-step research.
- The handoff for new distillation recipes is to `fine-tuning-engineer`. Your deliverable is the evaluation report against the base.
- Chapter 05 extends the generative scope to video; chapter 06 is how you measure the quality / latency trade.
