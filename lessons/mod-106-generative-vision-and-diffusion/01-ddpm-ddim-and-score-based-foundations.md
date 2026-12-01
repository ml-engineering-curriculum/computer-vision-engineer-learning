# DDPM, DDIM, and the Score-Based Foundations

## Why this matters

Every production image / video diffusion system you will touch — Stable Diffusion, SDXL, SD 3, FLUX.1, Stable Video Diffusion, CogVideoX, Wan — is a specific instantiation of the **denoising-diffusion probabilistic model** (Ho et al., 2020) or its continuous-time generalisation, the **score-based SDE** (Song et al., 2021). The architectural pieces vary (UNet vs. MM-DiT, pixel-space vs. latent, classifier-free vs. flow-matching), but the mathematical backbone is one object: a learned noise / score predictor plus a numerical integrator that walks noise back to data.

The staff-level expectation is that you can:

- Read Ho et al. 2020, Song et al. 2021, Song & Ermon 2020, and the Karras et al. 2022 "elucidated" paper on reflex — one weekend, four papers — and explain the forward / reverse process in one page.
- Pick between scheduler families (DDIM, DPM-Solver, Euler, Heun, ...) for a given step budget and quality bar, instead of accepting a library default.
- Reason about classifier-free-guidance scale, prediction parameterisation (ε / v / x₀ / flow-velocity), and noise-schedule shape when debugging a sampler that produces oversaturated, blurry, or structurally broken images.
- Treat Hugging Face **Diffusers** as the reference library: schedulers, pipelines, model types, and the public API every other library tracks.

This chapter builds the mental model the rest of the module sits on. Chapters 02-05 are architecture / product chapters; the math lives here.

## The forward process — turning data into noise

Pick a data point `x₀ ~ q(x₀)`. Define a Markov chain that adds Gaussian noise over `T` discrete steps with a schedule `β_t ∈ (0, 1)`:

```
q(x_t | x_{t-1}) = N(x_t ; sqrt(1 - β_t) · x_{t-1}, β_t · I)
```

The closed-form "jump to any `t`" identity — the single most useful fact in all of diffusion — follows from `α_t = 1 - β_t` and `ᾱ_t = ∏_{s=1}^{t} α_s`:

```
q(x_t | x_0) = N(x_t ; sqrt(ᾱ_t) · x_0, (1 - ᾱ_t) · I)

x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 - ᾱ_t) · ε,     ε ~ N(0, I)
```

Two consequences you will use every day:

- **Training is "one-step" in disguise.** You sample `t` uniformly from `{1, ..., T}`, sample `ε`, build `x_t` with the identity above, and ask the network to predict `ε`. You never iterate the forward chain; the closed form is exact.
- **Signal-to-noise.** The ratio `SNR(t) = ᾱ_t / (1 - ᾱ_t)` is the honest axis — `t` and `β_t` are schedule-dependent, `SNR` is schedule-invariant. A huge amount of modern diffusion engineering (v-prediction, zero-terminal-SNR, rectified flow) is best understood as reshaping `SNR(t)`.

The noise schedule `β_t` is a hyperparameter. DDPM's default is a linear schedule on `β_t` from `1e-4` to `0.02`; Stable Diffusion 1.x / 2.x uses a **scaled-linear** schedule on `sqrt(β_t)` because it keeps SNR bounded away from zero at `t = T` — critical for pixel-space quality at low resolution. The "**cosine schedule**" ([Nichol & Dhariwal, "Improved DDPM", ICML 2021, arXiv:2102.09672](https://arxiv.org/abs/2102.09672)) is now the dominant choice for high-resolution latent models because the linear schedule wastes too many steps where the image is already unrecognisable noise.

## The reverse process — turning noise into data

The reverse chain `p_θ(x_{t-1} | x_t)` is parameterised as a Gaussian whose mean is a learned function of `(x_t, t)`. [**Ho et al. 2020**, "Denoising Diffusion Probabilistic Models" (NeurIPS 2020, [arXiv:2006.11239](https://arxiv.org/abs/2006.11239))](https://arxiv.org/abs/2006.11239) showed that the variational lower bound reduces, up to a constant, to a **re-weighted ε-prediction loss**:

```
L_simple(θ) = E_{t, x_0, ε}  ‖ ε − ε_θ( sqrt(ᾱ_t) · x_0 + sqrt(1 - ᾱ_t) · ε ,  t ) ‖²
```

Read that line twice. The network's only job is: given a noisy image `x_t` and a timestep `t`, predict the noise that was added. Everything else — the full probabilistic model, the generative sampler, the score function — is scaffolding around this one regression.

### Equivalent prediction parameterisations

Three ways to parameterise the network's output; **all are mathematically equivalent** given the forward process, but the loss weighting and numerical conditioning differ.

- **ε-prediction** (DDPM default). Predict `ε_θ(x_t, t)`. Dominant choice for pixel-space diffusion at low `t`.
- **x₀-prediction**. Predict `x̂_θ(x_t, t)`. More stable at high noise (large `t`) where ε-prediction's target is pure noise. Used in some inpainting pipelines.
- **v-prediction** ([Salimans & Ho, "Progressive Distillation", ICLR 2022, arXiv:2202.00512](https://arxiv.org/abs/2202.00512), Appendix D). Predict `v = sqrt(ᾱ_t) · ε − sqrt(1 − ᾱ_t) · x_0`. Makes the loss well-behaved across all SNR levels; required for the "zero-terminal-SNR" fix ([Lin et al. 2023, arXiv:2305.08891](https://arxiv.org/abs/2305.08891)). Adopted by SD 2.1 and SD-Turbo.

The Diffusers config field is `prediction_type ∈ {"epsilon", "sample", "v_prediction"}`. If you mix a v-prediction checkpoint with an ε-prediction scheduler config (or vice-versa) the output is noise. The two mistakes I see most often in production pipelines are (a) mismatched prediction type and (b) mismatched noise schedule between the trained model and the scheduler used at inference.

### The DDPM ancestral sampler

Starting from `x_T ~ N(0, I)`, iterate `T` steps:

```
μ_θ(x_t, t) = (1 / sqrt(α_t)) · ( x_t  −  (β_t / sqrt(1 - ᾱ_t)) · ε_θ(x_t, t) )
x_{t-1}      = μ_θ(x_t, t)  +  σ_t · z,     z ~ N(0, I)
```

The variance `σ_t²` can be fixed (DDPM-small or DDPM-large) or **learned** ([Nichol & Dhariwal, 2021](https://arxiv.org/abs/2102.09672)). Fixed-variance DDPM at `T = 1000` steps is the honest baseline: faithful, slow, and the thing every faster sampler is trying to approximate.

## DDIM — the deterministic sampler and why it changed everything

[**Song, Meng, Ermon**, "Denoising Diffusion Implicit Models" (ICLR 2021, [arXiv:2010.02502](https://arxiv.org/abs/2010.02502))](https://arxiv.org/abs/2010.02502) made two moves that are now the standard operating assumption for every sampler built since.

### Move 1 — decouple the inference chain from the training chain

DDPM's reverse chain has length `T` (whatever you trained with — usually 1000). DDIM showed you can define a **non-Markovian** generative process over any subsequence `τ ⊂ {1, ..., T}`, and the trained ε-predictor remains valid. **You can sample in 50 steps from a model trained with 1000.**

### Move 2 — set the sampling stochasticity to zero

Parameterise the reverse update as:

```
x_{t-1}  =  sqrt(ᾱ_{t-1}) · x̂_0(x_t)   +   sqrt(1 - ᾱ_{t-1} - σ_t²) · ε_θ(x_t, t)   +   σ_t · z

where  x̂_0(x_t)  =  (x_t  −  sqrt(1 - ᾱ_t) · ε_θ(x_t, t))  /  sqrt(ᾱ_t)
```

Choosing `σ_t = 0` gives a **deterministic** sampler — the same noise `x_T` always lands at the same `x_0`. This unlocks:

- **Image-to-image.** Invert a real image to its latent `x_T` and resample with a modified prompt / control.
- **Interpolation** in noise space.
- **Classifier-free guidance** whose effect is stable across runs.
- **Distillation** (chapter 04) — the deterministic trajectory is what gets regressed into a few-step student.

DDIM with 50 steps and `η = 0` (fully deterministic) is still a sensible baseline in 2025 for correctness checks, even though faster solvers now dominate the quality / speed Pareto.

## The continuous-time view — score-based SDEs

[**Song et al.**, "Score-Based Generative Modeling through Stochastic Differential Equations" (ICLR 2021 best paper, [arXiv:2011.13456](https://arxiv.org/abs/2011.13456))](https://arxiv.org/abs/2011.13456) is the paper that re-wrote the field in one unified framework.

The forward process is a stochastic differential equation:

```
dx = f(x, t) dt + g(t) dw                 (forward SDE)
```

For DDPM-style **variance-preserving (VP)** diffusion, `f(x, t) = − ½ β(t) · x` and `g(t) = sqrt(β(t))`. For score-matching-style **variance-exploding (VE)** diffusion (NCSN; [Song & Ermon, NeurIPS 2019, arXiv:1907.05600](https://arxiv.org/abs/1907.05600)), `f = 0` and the noise variance grows over time.

The reverse-time SDE ([Anderson 1982](https://www.sciencedirect.com/science/article/pii/0304414982900515)) exists in closed form in terms of the **score function** `∇_x log p_t(x)`:

```
dx = [ f(x, t)  −  g(t)²  ∇_x log p_t(x) ] dt  +  g(t) dw̄                  (reverse SDE)
```

And — crucially — there is a deterministic **probability-flow ODE** with the same marginals:

```
dx = [ f(x, t)  −  ½ g(t)²  ∇_x log p_t(x) ] dt                            (probability flow ODE)
```

Three load-bearing consequences:

1. **DDPM is discrete-time VP-SDE.** DDIM is a discretisation of the **probability-flow ODE** for the VP-SDE. Everything called a "scheduler" in Diffusers is a numerical ODE / SDE solver applied to one of these two formulations. The naming is historical; the math is one family.
2. **Score ≡ noise.** Under VP-SDE, `∇_x log p_t(x) = − ε_θ(x_t, t) / sqrt(1 - ᾱ_t)`. The noise predictor is a reparameterisation of the score. "Denoising diffusion" and "score matching" are the same objective in different clothes.
3. **ODE vs. SDE.** The ODE path is deterministic and admits high-order solvers; the SDE path injects stochastic noise at every step and can escape error-accumulation. Modern practice is: use ODE solvers (DPM-Solver, Heun) for low step counts; use SDE / ancestral when quality at high step counts is worth the compute.

[**Karras, Aittala, Aila, Laine**, "Elucidating the Design Space of Diffusion-Based Generative Models" (NeurIPS 2022, [arXiv:2206.00364](https://arxiv.org/abs/2206.00364))](https://arxiv.org/abs/2206.00364) — "EDM" — unified the VP / VE / sub-VP formulations under a single `(σ, s, c_in, c_out, c_skip, c_noise)` reparameterisation and is the paper that modern practitioners read to understand what a scheduler actually computes. If you only have time to read one paper after Ho 2020, read EDM.

## Scheduler families — DDIM, DPM-Solver, Euler, Heun, and the rest

The sampler is a numerical integrator applied to either the probability-flow ODE or the reverse SDE. The **Diffusers scheduler** classes are the shipping surface. Rough map of the field, with the Diffusers class name in brackets:

| Family | Diffusers class | Order | Typical steps | Notes |
|---|---|---|---|---|
| DDPM ancestral | `DDPMScheduler` | 1 (SDE) | 1000 | Reference baseline; slow but faithful. |
| DDIM | `DDIMScheduler` | 1 (ODE, `η=0`) | 25–100 | Deterministic. The correctness baseline. |
| PNDM | `PNDMScheduler` | 2 (predictor-corrector) | 25–50 | SD 1.x's original default. |
| Euler | `EulerDiscreteScheduler` | 1 (ODE) | 20–50 | Simplest workable sampler on EDM parameterisation. Good quality / step. |
| Heun (Karras) | `HeunDiscreteScheduler` | 2 (ODE) | 15–40 | EDM's workhorse; 2x compute per step for a better trajectory. |
| DPM-Solver (1/2/3) | `DPMSolverMultistepScheduler` / `DPMSolverSinglestepScheduler` | 1–3 (ODE) | 10–25 | [Lu et al. 2022, arXiv:2206.00927](https://arxiv.org/abs/2206.00927) and [arXiv:2211.01095](https://arxiv.org/abs/2211.01095). High-order exponential integrator specialised for diffusion ODE. Dominant 2023-2024 default. |
| UniPC | `UniPCMultistepScheduler` | 3+ (ODE) | 5–20 | [Zhao et al. 2023, arXiv:2302.04867](https://arxiv.org/abs/2302.04867). Predictor-corrector; often beats DPM at very low step counts. |
| LCM | `LCMScheduler` | distilled | 1–8 | Needs a model distilled under the consistency-model objective; see chapter 04. |
| Flow-matching Euler | `FlowMatchEulerDiscreteScheduler` | 1 (flow) | 25–50 | For rectified-flow / flow-matching models (SD3, FLUX). See chapter 02. |

Rules of thumb:

- For a brand-new model, **start at DPM-Solver++ 2M (`DPMSolverMultistepScheduler` with `algorithm_type="dpmsolver++"`, `solver_order=2`, `use_karras_sigmas=True`), 25-30 steps.** That is the default that wins the most quality-per-step Pareto benchmarks for ε-prediction latent models.
- For reproducibility and debugging, drop to **DDIM `η=0`**. Mysteries vanish faster with a deterministic baseline.
- For a flow-matching model (SD3 / FLUX), use the **`FlowMatchEulerDiscreteScheduler`** — the DPM-Solver variants assume a specific SDE formulation that flow-matching does not satisfy.
- Changing scheduler mid-flight **does not require re-training**. The network is a score / noise / velocity regressor; the scheduler is an integrator applied on top.

### Karras `σ` schedule and `timestep spacing`

A subtle source of bugs: `num_inference_steps` alone does not pin the sampling trajectory — the **mapping from step index to noise level** does. Diffusers schedulers expose:

- `timestep_spacing ∈ {"linspace", "leading", "trailing"}` — "trailing" is the standard for zero-terminal-SNR models.
- `use_karras_sigmas: True` — remaps the discrete `t` into the EDM `σ` grid of Karras et al.

Mixing a "linspace" timestep spacing with a model trained under "trailing" (e.g., SDXL's zero-SNR variants) produces washed-out, grey outputs. Record the exact scheduler config alongside the checkpoint SHA.

## Classifier-free guidance — the knob every product tunes

[**Ho & Salimans**, "Classifier-Free Diffusion Guidance" (NeurIPS 2021 workshop, [arXiv:2207.12598](https://arxiv.org/abs/2207.12598))](https://arxiv.org/abs/2207.12598) is a one-page idea that controls every text-to-image pipeline you will ship.

At training time, randomly drop the conditioning (say, 10% of batches have the caption replaced by an empty string). The model implicitly learns both conditional `ε_θ(x_t, c)` and unconditional `ε_θ(x_t, ∅)` predictors.

At inference, extrapolate along the conditional direction:

```
ε̂ = ε_θ(x_t, ∅)  +  w · ( ε_θ(x_t, c)  −  ε_θ(x_t, ∅) )
```

- `w = 1`: honest conditional sampling.
- `w = 0`: unconditional.
- `w ∈ [3, 10]`: product-typical "turn up the prompt." SDXL defaults to `7.5`; SD 1.5 to `7.5` as well; SD 3 to `4.5–7`; FLUX.1 uses a different mechanism (see below).

The cost: **two network passes per step** (conditional + unconditional) via batching. CFG also degrades diversity and can produce oversaturated / unnatural outputs at high scale — [Saharia et al. ("Imagen"), 2022, arXiv:2205.11487](https://arxiv.org/abs/2205.11487) report "contrast / saturation artefacts" above `w ≈ 7` and recommend **dynamic thresholding**. [SDXL](https://arxiv.org/abs/2307.01952) introduced the practice of lower CFG for the refiner. Expect to spend real effort on a product-specific CFG sweep.

### Negative prompts are just CFG with a non-empty unconditional

Replacing `ε_θ(x_t, ∅)` with `ε_θ(x_t, c_neg)` — where `c_neg = "blurry, low quality, watermark"` — is the trick AUTOMATIC1111 / ComfyUI / Stable-Diffusion-WebUI popularised. It is not a new technique; it is the CFG formula with a user-defined negative anchor. Useful but quickly overtuned; chapter 03 discusses product-level control alternatives.

### Rectified flow / flow matching — the SD 3 / FLUX branch

[**Liu et al.**, "Flow Straight and Fast: Rectified Flow" (ICLR 2023, [arXiv:2209.03003](https://arxiv.org/abs/2209.03003))](https://arxiv.org/abs/2209.03003) and [**Lipman et al.**, "Flow Matching for Generative Modeling" (ICLR 2023, [arXiv:2210.02747](https://arxiv.org/abs/2210.02747))](https://arxiv.org/abs/2210.02747) reparameterise the problem: instead of score / noise, train a velocity field `v_θ(x_t, t)` such that `dx/dt = v_θ(x_t, t)` transports samples from noise to data along **straight paths**.

The key practical consequence: flow-matching models accept **far fewer inference steps** (single-digit steps can be competitive) and the ODE-integration view is primary (there is no SDE formulation to worry about). SD 3 and FLUX are flow-matching models; they use `FlowMatchEulerDiscreteScheduler` in Diffusers and have their own CFG-like mechanism (SD 3 uses standard CFG; FLUX.1-dev uses a **guidance-distilled** conditioning where the guidance scale is baked in as a model input). Chapter 02 covers the backbone-level consequences.

## Latent diffusion — the pixel-space-is-wasteful insight

[**Rombach et al.**, "High-Resolution Image Synthesis with Latent Diffusion Models" (CVPR 2022, [arXiv:2112.10752](https://arxiv.org/abs/2112.10752))](https://arxiv.org/abs/2112.10752) is the architectural pivot behind every open-weights text-to-image model. Instead of running diffusion in RGB pixel space (`512×512×3 = 786,432` values), run it in the latent space of a pretrained VAE (`64×64×4 = 16,384` values — **48×** cheaper per step).

The pipeline is three stages:

```
Text  → text encoder → c
Pixels → VAE encoder → z_0        # training only
          diffusion in z-space    # ε_θ(z_t, t, c)
Noise → sampler → z_0 → VAE decoder → pixels
```

Everything the rest of this module touches — SD 1.x / 2.x / SDXL / SD3 / FLUX / SVD / CogVideoX — is a latent-diffusion model. The VAE is a hyperparameter-space you rarely retrain but need to be able to swap: SDXL and SD 3 ship upgraded VAEs; chapter 02 catalogues them.

## Diffusers — the shipping reference library

[**Hugging Face Diffusers** (github.com/huggingface/diffusers)](https://github.com/huggingface/diffusers) is the canonical implementation. Every open-weights model in this module has a reference Diffusers pipeline; every paper that adds a new model or scheduler lands in Diffusers within weeks of the paper drop. The API shape to internalise:

```python
# Illustrative — exact classes vary by model.
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
import torch

pipe = StableDiffusionPipeline.from_pretrained(
    "stabilityai/stable-diffusion-xl-base-1.0",
    torch_dtype=torch.float16,
).to("cuda")

pipe.scheduler = DPMSolverMultistepScheduler.from_config(
    pipe.scheduler.config,
    algorithm_type="dpmsolver++",
    solver_order=2,
    use_karras_sigmas=True,
)

image = pipe(
    prompt="a photo of an astronaut riding a horse",
    negative_prompt="blurry, low quality",
    num_inference_steps=30,
    guidance_scale=7.0,
    generator=torch.Generator("cuda").manual_seed(42),
).images[0]
```

The seven pieces of the pipeline to understand:

1. **`pipe.unet`** (or `pipe.transformer` for MM-DiT models) — the ε / v / velocity predictor.
2. **`pipe.vae`** — the latent encoder/decoder.
3. **`pipe.text_encoder` / `pipe.tokenizer`** — single (SD 1.x), dual (SDXL), triple (SD 3), or T5 + CLIP (FLUX).
4. **`pipe.scheduler`** — the integrator. Swap freely.
5. **`pipe.safety_checker`** (SD 1.x / 2.x) — optional NSFW classifier. Default-on in SD 1.x; absent in SDXL / SD 3 / FLUX. Content safety is owned at the application layer; see mod-108.
6. **`pipe.components`** — a dict of all above; the way you hot-swap VAEs / text encoders without re-downloading.
7. **`pipe.enable_model_cpu_offload()` / `pipe.enable_xformers_memory_efficient_attention()`** — the two memory knobs. You will reach for them.

Rules of thumb:

- Treat the Diffusers model-type (`StableDiffusionXLPipeline`, `StableDiffusion3Pipeline`, `FluxPipeline`, `StableVideoDiffusionPipeline`, `CogVideoXPipeline`) as **the contract**. Writing your own training / sampling loop around a Diffusers checkpoint is a legitimate research move; shipping with a hand-rolled loop against a volatile upstream rarely pays off.
- The library's `README` + `docs/source/` is more up-to-date than most papers for shipping-level questions (negative-prompt behaviour, `use_karras_sigmas`, dtype corner cases).
- Pin the Diffusers version in your `requirements.txt`. The library changes scheduler internals across minor versions; metric reproducibility depends on the exact release.

## Where the rest of the module picks this up

- **Chapter 02** — the same math, with specific VAE / text-encoder / UNet / MM-DiT instantiations for SD 1.5, SD 2.1, SDXL, SD 3, FLUX.1, and the Imagen / DALL-E references.
- **Chapter 03** — classifier-free guidance generalises to spatial conditioning via ControlNet / T2I-Adapter / IP-Adapter, which modify `ε_θ(x_t, t, c)` with a side-channel conditioning signal.
- **Chapter 04** — few-step distillation (LCM, SDXL Turbo, SD3-Turbo) is exactly "regress a 50-step DDIM / flow trajectory into a 1-4-step student." The math foundation here is the ODE-integration view.
- **Chapter 05** — video diffusion extends the UNet / MM-DiT with a temporal axis and conditions on first-frame or text; the scheduler math is unchanged.
- **Chapter 06** — evaluating a diffusion model is not evaluating a classifier; FID / CLIPScore / HPSv2 all presuppose the generation-process math above.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Ho, Jain, Abbeel — [DDPM (NeurIPS 2020, arXiv:2006.11239)](https://arxiv.org/abs/2006.11239) | The ε-prediction loss + reverse Markov chain | 90 min |
| Song, Meng, Ermon — [DDIM (ICLR 2021, arXiv:2010.02502)](https://arxiv.org/abs/2010.02502) | Non-Markovian sampler; deterministic trajectory | 60 min |
| Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole — [Score-based SDE (ICLR 2021, arXiv:2011.13456)](https://arxiv.org/abs/2011.13456) | Continuous-time unification; probability-flow ODE | 2 h |
| Karras, Aittala, Aila, Laine — [EDM (NeurIPS 2022, arXiv:2206.00364)](https://arxiv.org/abs/2206.00364) | Design-space table; the formulation modern practitioners use | 2 h |
| Nichol, Dhariwal — [Improved DDPM (ICML 2021, arXiv:2102.09672)](https://arxiv.org/abs/2102.09672) | Cosine schedule; learned variance | 45 min |
| Ho, Salimans — [Classifier-Free Guidance (NeurIPS 2021 WS, arXiv:2207.12598)](https://arxiv.org/abs/2207.12598) | The CFG trick | 30 min |
| Lu et al. — [DPM-Solver (NeurIPS 2022, arXiv:2206.00927)](https://arxiv.org/abs/2206.00927) + [DPM-Solver++ (arXiv:2211.01095)](https://arxiv.org/abs/2211.01095) | The dominant ε-prediction sampler | 90 min |
| Lipman et al. — [Flow Matching (ICLR 2023, arXiv:2210.02747)](https://arxiv.org/abs/2210.02747) | The SD 3 / FLUX objective | 90 min |
| Rombach et al. — [Latent Diffusion (CVPR 2022, arXiv:2112.10752)](https://arxiv.org/abs/2112.10752) | Why the UNet runs in latent space | 90 min |
| [Hugging Face Diffusers docs](https://huggingface.co/docs/diffusers/index) | The shipping API | 2 h hands-on |

## Summary

- **Forward process**: `x_t = sqrt(ᾱ_t) · x_0 + sqrt(1 - ᾱ_t) · ε` — one closed-form equation; training is a one-step noise-prediction regression.
- **Reverse process**: a learned Gaussian whose mean is a function of `ε_θ(x_t, t)`; DDPM samples it with `T = 1000` ancestral steps.
- **DDIM**: non-Markovian deterministic sampler trained-free on top of any DDPM-style model; cuts inference to 25-100 steps.
- **Score-based SDE**: continuous-time generalisation; the reverse SDE and the probability-flow ODE are both expressible in terms of `∇ log p_t(x)` ≡ `ε_θ`.
- **Schedulers**: numerical integrators. DPM-Solver++ 2M + Karras sigmas is the current ε-prediction default; `FlowMatchEuler` is the flow-matching default; DDIM remains the correctness baseline.
- **Classifier-free guidance**: `ε̂ = ε_∅ + w · (ε_c − ε_∅)` — one line of code, one scale to tune, 2× the inference cost.
- **Prediction type / schedule / scheduler must match the trained model.** Mismatches are the top-two production bugs.
- **Latent diffusion** runs the whole chain in a VAE latent, ~48× cheaper than pixel space; every modern open-weights model is a latent-diffusion model.
- **Hugging Face Diffusers** is the shipping reference library — pin the version, read the source, never hand-roll a loop against a moving upstream.
- The next chapter compares the specific latent-diffusion backbones — SD 1.5 / 2.1 / SDXL / SD 3 / FLUX — built on top of this foundation.
