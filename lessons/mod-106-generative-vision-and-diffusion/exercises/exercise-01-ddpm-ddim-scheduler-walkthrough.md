# exercise-01: DDPM / DDIM / Scheduler Walkthrough

**Estimated effort:** 2 hours.

## Objective

Build a **working mental model** of the DDPM / DDIM / probability-flow-ODE formalism by implementing a minimal end-to-end sampler on top of a pretrained Stable Diffusion 1.5 checkpoint, and then reproducing the same output under three different Diffusers schedulers. The deliverable is a short notebook that (a) shows the ε-prediction identity visually, (b) demonstrates that DDIM `η=0` is deterministic in the way chapter 01 claims, and (c) catalogues the quality / step trade-off across four schedulers.

A reviewer should be able to run the notebook in < 15 minutes on a single consumer GPU (or ~30 minutes on CPU, slow but viable).

## Prerequisites

- Chapter 01 of this module (DDPM, DDIM, and the score-based foundations).
- `torch`, `diffusers`, `transformers`, `accelerate`, `numpy`, `matplotlib`, `pillow`.
- Access to a GPU with ≥ 8 GB VRAM is strongly preferred; CPU works for the first two parts.

## Problem statement

### Part 1 — Forward process by hand (no model required)

Pick a real image (any JPEG / PNG; 512×512 or smaller). Resize it to the SD 1.5 input resolution and encode it with the SD 1.5 VAE to a `(1, 4, 64, 64)` latent `z_0`.

- Implement the forward-process identity `z_t = sqrt(ᾱ_t) · z_0 + sqrt(1 − ᾱ_t) · ε` using the Diffusers `DDPMScheduler`'s `alphas_cumprod` tensor. **Do NOT iterate the forward Markov chain**; use the closed form.
- For `t ∈ {0, 100, 250, 500, 750, 999}`, generate `z_t`, decode it with the VAE, and plot the resulting images in a grid.
- On a second row, plot the corresponding **ε** that produced each `z_t`, decoded through the VAE (yes, you will feed Gaussian noise through the VAE; it is not meaningful visually, but it is the honest thing to show).
- Report `SNR(t) = ᾱ_t / (1 − ᾱ_t)` as a table or plot.

**Point of the exercise**: the closed-form identity is one line of code, and `t` indexes "how noisy."

### Part 2 — The ε-prediction identity

Load the SD 1.5 UNet. For the same `z_t` values you produced in Part 1 and the empty prompt (`""`):

- Call `unet(z_t, t, encoder_hidden_states=text_embed_empty)` to get `ε_θ(z_t, t)`.
- Verify that running one DDPM step by hand (equation from chapter 01's "DDPM ancestral sampler") produces a `z_{t-1}` whose VAE decode looks like a slightly-less-noisy version of the Part 1 image at `t`.
- Compare your hand-rolled single step to `DDPMScheduler.step(ε_θ, t, z_t).prev_sample`. They should match **exactly** (float32) or near-exactly (float16).

**Point of the exercise**: the Diffusers scheduler and your hand-written step are the same math.

### Part 3 — DDIM determinism

Using the same UNet + empty prompt + fixed seed:

- Run a 50-step DDIM sampler with `η = 0`.
- Run it again with the **same noise seed**. Compare the two outputs — they must be pixel-identical.
- Run it with `η = 1.0` (DDPM-equivalent stochasticity) twice with the same seed, and observe the differences.
- Record the two outputs side-by-side with the mean / max pixel difference as a caption.

### Part 4 — Scheduler bakeoff

For a fixed prompt (choose one that renders well on SD 1.5; "a photograph of a corgi wearing a tuxedo" is fine) and a fixed seed:

- Sample under each of these schedulers at **5, 10, 20, 50, 100 steps**:
  - `DDIMScheduler` (η=0)
  - `DPMSolverMultistepScheduler` with `algorithm_type="dpmsolver++"`, `solver_order=2`, `use_karras_sigmas=True`
  - `EulerDiscreteScheduler` with `use_karras_sigmas=True`
  - `HeunDiscreteScheduler`
- For each `(scheduler, step_count)` pair, record the generated image, the wall-clock time, and — if you have the budget — the CLIPScore against the prompt (OpenAI CLIP-L; see chapter 06).
- Tabulate wall-clock time and visual quality (eyeball-rated 1-5) as a `5 × 4` grid.
- Write one paragraph: given this table, which (scheduler, step) combination would you ship for an interactive demo? Defend the pick.

## Requirements

1. **Single notebook** (`walkthrough.ipynb`) that runs top-to-bottom in one GPU session or one CPU session; no external file dependencies beyond the SD 1.5 checkpoint.
2. **No hand-rolled UNet / VAE** — load from Diffusers.
3. The forward-process identity must be implemented as a **two-line function**, not fetched from a scheduler method (you should know what `alphas_cumprod` is).
4. The DDIM determinism check must assert with a `torch.allclose` call; pin a tolerance and report it.
5. The bakeoff table must be a real pandas / markdown table in the notebook, not a one-line note.

## Starter guidance

- The Diffusers [SD 1.5 model card](https://huggingface.co/runwayml/stable-diffusion-v1-5) has the canonical `from_pretrained` recipe.
- `scheduler.alphas_cumprod` is a 1D tensor of length `num_train_timesteps` (1000 by default). Index into it as `alphas_cumprod[t]`.
- The forward-process function:
  ```python
  def forward(z0, t, eps, alphas_cumprod):
      a = alphas_cumprod[t].sqrt()
      s = (1 - alphas_cumprod[t]).sqrt()
      return a * z0 + s * eps
  ```
- The VAE decoder expects latents divided by `pipe.vae.config.scaling_factor` (0.18215 for SD 1.5). Multiplying when you encode, dividing when you decode. This is the single most common "my VAE output is black / white / grey" bug — check it twice.
- For Part 3 determinism, use `torch.Generator(device).manual_seed(seed)` to pin the noise, not `torch.manual_seed`.
- `DPMSolverMultistepScheduler` is in `diffusers.schedulers` — `.from_config(pipe.scheduler.config, algorithm_type="dpmsolver++", solver_order=2, use_karras_sigmas=True)` is the canonical constructor from an existing pipeline.
- Do not include a safety checker — it adds time and is not relevant here.

## Acceptance criteria

A reviewer can:

1. Run the notebook top-to-bottom without edits and get the same figures.
2. Look at Part 1's grid and see noise progressively dominating; the SNR plot should be visibly monotone decreasing.
3. Look at Part 2's verification and see a `torch.allclose(hand_rolled, scheduler_step)` assertion that passes.
4. Look at Part 3 and see pixel-identical outputs for the η=0 case and visually-different outputs for the η=1 case under the same seed.
5. Read Part 4's bakeoff table and the one-paragraph recommendation, and have enough information to agree or push back.

Self-check: in two sentences, explain to a new engineer *why* DDIM at 50 steps approximates DDPM at 1000 steps but with a different noise trajectory. If you cannot, re-read chapter 01's "DDIM — the deterministic sampler" section.

## Stretch goals

- **Re-run the bakeoff on a v-prediction model** (e.g., `stabilityai/stable-diffusion-2-1`) and confirm that mixing `prediction_type="epsilon"` into the v-prediction scheduler produces broken output (demonstrates the chapter-01 "prediction-type mismatch" bug).
- **Classifier-free guidance ablation**: for a fixed scheduler + step count, sweep `guidance_scale ∈ {1, 3, 5, 7, 9, 13}`. Show the saturation / contrast failure at high CFG that the Imagen paper reports.
- **Reproduce the "first-step-matters-most" fact**: fix all but the first step's noise and show that changing it vs. changing a late-step noise has disproportionately different effects on the output.
- **Zero-terminal-SNR**: load `stabilityai/stable-diffusion-2-1` with its zero-terminal-SNR variant and run DDIM with and without `timestep_spacing="trailing"`. The "linspace" case will be noticeably greyer / lower contrast — the classic bug from chapter 01.
- **Instrument with diffusers' `callback_on_step_end`** to inspect the latent trajectory step-by-step; plot the L2 distance between consecutive latents to see how the sampler "front-loads" structure in early steps.
