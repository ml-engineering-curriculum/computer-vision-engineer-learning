# Evaluation — FID / KID, CLIPScore, DreamSim, VBench, HPSv2 / ImageReward

## Why this matters

Generative models cannot be evaluated the way classifiers can. There is no ground-truth label; the output is a sample from a distribution. The eval question becomes: **does the generated distribution match the real distribution, and does each sample match its conditioning**. Those are two different questions answered by two different metric families.

Add to that the structural fact that **the public FID scores in papers are not comparable to each other** — different preprocessing, different reference sets, different TF / PyTorch Inception weights all move FID by ≥ 20% ([Parmar, Zhang, Zhu, 2022, "On Aliased Resizing and Surprising Subtleties in GAN Evaluation", CVPR 2022, arXiv:2104.11222](https://arxiv.org/abs/2104.11222)). The staff-level discipline is to pick one metric per question, **pin the implementation**, and know what each metric is blind to.

The expectation: given a product — a text-to-image shipping candidate, a bespoke fine-tune, a distilled 4-step variant, a video-diffusion clip — you can write a one-page evaluation plan that names the metrics, the reference datasets, the implementation (library + commit SHA + reference statistics file), and the pass / fail bar. You hand off the app-layer eval harness (traces, judges, eval-gated CI / CD, online eval) to `ai-eval-engineer` (peer, level 30); you own the generative-metric pick and the baseline numbers.

## The three questions an evaluation answers

| Question | Metric family | Example |
|---|---|---|
| **Is the output distribution faithful to the real distribution?** | FID, KID, Precision/Recall | FID 20 on COCO-30k |
| **Does each output match its conditioning?** | CLIPScore, DreamSim, text-image recall | CLIPScore 0.32 on prompt set |
| **Would a human prefer this output over an alternative?** | HPSv2, ImageReward, PickScore | HPSv2 28.4 on prompt set |

For video: **VBench / VBench-2** decomposes "faithful distribution" and "coherent motion" into 16 named sub-metrics; you do not compute a single aggregate.

Every real eval combines metrics from at least two of these three families.

## Distribution-matching metrics — FID and KID

### FID — Frechet Inception Distance

[**Heusel, Ramsauer, Unterthiner, Nessler, Hochreiter**, "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (NeurIPS 2017, [arXiv:1706.08500](https://arxiv.org/abs/1706.08500))](https://arxiv.org/abs/1706.08500). The reference metric for image-generation quality, imperfect and dominant.

Recipe:

1. Pick an `InceptionV3` feature extractor pretrained on ImageNet (specifically the 2048-dim pre-fc pool layer).
2. Encode a reference set `R` (real images) and a generated set `G` into the 2048-dim feature space.
3. Fit a multivariate Gaussian to each: `(μ_R, Σ_R)`, `(μ_G, Σ_G)`.
4. Compute the Fréchet distance between them:

```
FID(R, G) = ‖μ_R − μ_G‖² + Tr( Σ_R + Σ_G − 2 (Σ_R Σ_G)^{1/2} )
```

Lower is better; `0` means the two Gaussians are identical in the Inception feature space. Convention: `FID-30k` is FID computed with 30 000 samples each side; `FID-50k` is 50 000.

**What FID is blind to:**

- **Mode collapse at a scale smaller than the Gaussian.** A generator that produces 30 000 near-duplicates can score the same FID as one producing diverse outputs if the means match.
- **Text-conditioning fidelity.** FID does not know the prompt; a generator that produces beautiful images unrelated to the prompt will score well.
- **Per-sample quality distribution.** FID averages; two generators with the same FID can have very different tails.
- **Human preference.** The ImageNet-pretrained Inception feature space does not align with human aesthetic preference — [HPSv2 and ImageReward](#human-preference-metrics) exist precisely because FID does not predict human preference well on modern diffusion models.

**Sample size sensitivity**: FID is biased toward higher values at smaller sample sizes. Most papers report FID-30k or FID-50k; FID-1k is noisy and not comparable across runs. The reference statistics (`μ_R`, `Σ_R`) should be computed once per dataset with large `N` and cached.

### KID — Kernel Inception Distance

[**Bińkowski, Sutherland, Arbel, Gretton**, "Demystifying MMD GANs" (ICLR 2018, [arXiv:1801.01401](https://arxiv.org/abs/1801.01401))](https://arxiv.org/abs/1801.01401). An unbiased alternative to FID using the maximum mean discrepancy (MMD) with a polynomial kernel.

```
KID(R, G) = MMD²_{polynomial_kernel}( φ(R), φ(G) )

where φ is the same Inception feature extractor.
```

Why bother: KID has an **unbiased finite-sample estimator** (FID does not) and admits confidence intervals. For small sample budgets (< 10 000 generations) KID is the more honest metric; for large budgets they tell the same story.

Rule of thumb: report **both FID and KID** when the sample budget is under 10k. Report FID alone above 30k.

### The clean-fid / torch-fidelity pin

**The implementation matters more than the metric.** Four common sources of silent FID divergence:

1. **Resizing algorithm.** OpenCV bilinear, PIL bicubic, and PIL bilinear produce different FID scores. Parmar et al.'s "clean-fid" paper traces this directly.
2. **Inception weights.** The original TF-Inception checkpoint vs. the PyTorch-converted vs. torchvision's current weights differ.
3. **Preprocessing.** [-1, 1] vs [0, 1] scaling; RGB vs BGR channel order; integer vs float dtype.
4. **Reference-stats file.** FID is a distance to a reference; if two papers use different reference sets (COCO vs. COCO + LAION-aesthetic), the numbers are not comparable.

[**Parmar, Zhang, Zhu**, "On Aliased Resizing and Surprising Subtleties in GAN Evaluation" (CVPR 2022, [arXiv:2104.11222](https://arxiv.org/abs/2104.11222))](https://arxiv.org/abs/2104.11222) and the [`clean-fid` library](https://github.com/GaParmar/clean-fid) pin the preprocessing to exactly match the original TF reference.

[`torch-fidelity`](https://github.com/toshas/torch-fidelity) is the other standard — a PyTorch-native implementation computing FID, KID, Inception Score, and Precision / Recall with a single library.

**The staff-level pin**:

- Use **`clean-fid`** when reproducing a specific paper's FID number against its stated protocol.
- Use **`torch-fidelity`** when computing new baselines in a controlled eval harness (cleaner API, batched).
- **Never compare** a FID from one implementation to a FID from another. Re-compute both sides under the same library.

A canonical eval setup:

```python
from cleanfid import fid

# Pre-compute reference statistics once per dataset
fid.make_custom_stats(
    name="coco30k",
    fdir="/data/coco/val30k",
    mode="clean",
)

# Compute FID for a generator
score = fid.compute_fid(
    gen=generate_fn,                  # a callable that returns a batch of PIL images
    num_gen=30000,
    dataset_name="coco30k",
    mode="clean",
    seed=42,
)
```

### Precision / Recall — the "mode coverage vs. mode fidelity" split

[**Sajjadi et al.**, "Assessing Generative Models via Precision and Recall" (NeurIPS 2018, [arXiv:1806.00035](https://arxiv.org/abs/1806.00035))](https://arxiv.org/abs/1806.00035) and the follow-up [**Kynkäänniemi et al.**, "Improved Precision and Recall Metric for Assessing Generative Models" (NeurIPS 2019, [arXiv:1904.06991](https://arxiv.org/abs/1904.06991))](https://arxiv.org/abs/1904.06991).

- **Precision** (aka Density): fraction of generated samples whose Inception feature lies inside the k-NN manifold of real samples → "sample quality / fidelity."
- **Recall** (aka Coverage): fraction of real samples whose Inception feature is covered by generated samples' k-NN → "mode coverage / diversity."

A generator with high precision and low recall is **mode collapsing**: beautiful, repetitive outputs. High recall + low precision is **diverse but low-quality**. FID collapses both into one number; precision / recall separates them. Compute both when you need to debug a generator that scores a mysterious FID.

## Conditioning-fidelity metrics — CLIPScore, DreamSim, and friends

### CLIPScore

[**Hessel, Holtzman, Forbes, Le Bras, Choi**, "CLIPScore: A Reference-free Evaluation Metric for Image Captioning" (EMNLP 2021, [arXiv:2104.08718](https://arxiv.org/abs/2104.08718))](https://arxiv.org/abs/2104.08718).

For a text-to-image generator producing `image` from `prompt`:

```
CLIPScore = max(0, 2.5 · cos( CLIP_image_embed(image), CLIP_text_embed(prompt) ))
```

Range is roughly `[0, 1]` in practice; `2.5 ·` is a convention from the paper to shift the cosine's typical range of ~0.1-0.4 into an interpretable band.

**What CLIPScore measures**: semantic alignment between the prompt and the image. Higher = better prompt adherence.

**What it is blind to**:

- **Image quality** entirely. A blurry low-quality image can score high if it contains the right subject.
- **Attribute binding** at the sub-object level. "A red cube on a blue sphere" → the model drew both objects + both colours, in the wrong binding; CLIP may not penalise this.
- **Count fidelity**. "Five apples" → the image has three apples. CLIP will barely notice.
- **Negative prompts**. CLIP embeds the whole prompt; it cannot differentiate "a dog, not a cat" from "a dog or a cat."

Pair with a distribution metric (FID / KID) or a human-preference metric (HPSv2 / ImageReward).

### Variants of CLIPScore worth knowing

- **SigLIP-score**: same recipe with SigLIP instead of CLIP. Often better-correlated with human judgement on in-distribution prompts.
- **LongCLIP-score** ([Zhang et al. 2024, arXiv:2403.15378](https://arxiv.org/abs/2403.15378)): uses a long-context CLIP for prompts longer than CLIP's 77-token limit.
- **Reference-based CLIP** (used in captioning eval): compares image embedding to a reference-caption embedding instead of the generated caption.
- **TIFA / VQA-based** ([Hu et al., ICCV 2023, arXiv:2303.11897](https://arxiv.org/abs/2303.11897)): generate QA pairs from the prompt, use a VLM to score the image's answers. Measures attribute binding / count / spatial relations that CLIP misses.

### DreamSim — perceptual similarity that correlates with human judgement

[**Fu, Hamilton, Brandt, Feinberg, Zhang, Isola**, "DreamSim: Learning New Dimensions of Human Visual Similarity using Synthetic Data" (NeurIPS 2023, [arXiv:2306.09344](https://arxiv.org/abs/2306.09344))](https://arxiv.org/abs/2306.09344). MIT. A learned perceptual distance trained on human-triplet similarity judgments; outperforms LPIPS, DISTS, and raw CLIP embedding distance on alignment with human perception.

Use DreamSim for:

- **Image-image similarity** eval (e.g., "is this inpainted output close to the original outside the mask?").
- **Variation quality** eval ("how similar are these two IP-Adapter outputs to the reference?").
- **Identity-preservation** eval ("does this InstantID output look like the input person?", paired with an ArcFace similarity).

Available via [`dreamsim`](https://github.com/ssundaram21/dreamsim) with a pretrained checkpoint.

### LPIPS and DISTS — the predecessors

[**Zhang, Isola, Efros, Shechtman, Wang**, "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (CVPR 2018, LPIPS, [arXiv:1801.03924](https://arxiv.org/abs/1801.03924))](https://arxiv.org/abs/1801.03924) is still a common perceptual-similarity baseline — a learned VGG-based distance. DreamSim typically beats it on alignment with modern human judgement on diffusion outputs, but LPIPS is cheaper to compute and acceptable when the two are highly correlated for your use case.

## Human-preference metrics

The fundamental problem FID / CLIPScore address indirectly: **which image would a human pick**. The 2023-2024 generation of human-preference models train a reward model on large-scale human-ranking datasets.

### HPSv2 — Human Preference Score v2

[**Wu, Hilliges, Prisacariu, Xu, et al.**, "Human Preference Score v2" ([arXiv:2306.09341](https://arxiv.org/abs/2306.09341))](https://arxiv.org/abs/2306.09341). A CLIP ViT-H fine-tuned on 798k human preference annotations across 4 photorealism / stylistic domains. Takes `(prompt, image)` and returns a scalar. The de-facto standard human-preference proxy in 2024 diffusion papers.

```python
import hpsv2
score = hpsv2.score(image, prompt, hps_version="v2.1")  # float in [0, 1]
```

HPSv2 scores 25-30 are typical for strong open-weights models; 30+ for FLUX / SDXL-Lightning-tuned fine-tunes. **Absolute HPSv2 numbers between papers are not comparable** because of prompt-set differences; relative deltas on the same prompt set are the thing to measure.

### ImageReward

[**Xu, Liu, Wu, Tong, Li, Ding, Tang, Dong**, "ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation" (NeurIPS 2023, [arXiv:2304.05977](https://arxiv.org/abs/2304.05977))](https://arxiv.org/abs/2304.05977). Tsinghua + Zhipu. A BLIP-based reward model trained on 137k expert comparison annotations. Scores can be positive or negative (typical range [-2, 2]).

HPSv2 and ImageReward **often disagree** on per-image rankings — they were trained on different annotation protocols with different demographic coverage. Report **both** when the eval matters; they complement each other.

### PickScore

[**Kirstain, Polyak, Singer, Matiana, Penna, Levy**, "Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation" (NeurIPS 2023, [arXiv:2305.01569](https://arxiv.org/abs/2305.01569))](https://arxiv.org/abs/2305.01569). A CLIP-H fine-tuned on 500k user-generated preference pairs from the Pick-a-Pic app — closer to "what random users prefer" than HPSv2 / ImageReward's curated annotations.

**The honest shipping move**: compute **HPSv2 + ImageReward + PickScore** on your eval prompt set. Where all three agree, trust the delta. Where they disagree, you have a judgement call that likely requires actual human eval.

## VBench — the video evaluation harness

[**Huang, Yu, He, Tu, Yan, Zhang, Zhou, et al.**, "VBench: Comprehensive Benchmark Suite for Video Generative Models" (CVPR 2024, [arXiv:2311.17982](https://arxiv.org/abs/2311.17982))](https://arxiv.org/abs/2311.17982). The reference eval harness for text-to-video.

VBench decomposes video quality into **16 dimensions**, each with a dedicated metric:

| Dimension | What it measures | How |
|---|---|---|
| Subject consistency | Does the subject persist across frames? | DINO feature consistency |
| Background consistency | Does the background persist? | CLIP feature consistency |
| Temporal flickering | Per-frame intensity flicker | MAE across adjacent frames |
| Motion smoothness | Smoothness of motion field | Flow-based |
| Dynamic degree | How much motion? | RAFT flow magnitude |
| Aesthetic quality | Per-frame aesthetic score | LAION-aesthetic predictor |
| Imaging quality | Per-frame image quality | MUSIQ |
| Object class | Is the named object present? | GRIT detection |
| Multiple objects | Multi-object scenes rendered correctly? | GRIT multi-object |
| Human action | Is the named action depicted? | UMT-based video classification |
| Colour / spatial relationship / scene / appearance style / temporal style / overall consistency | Prompt-dimensions | Various |

[**VBench-2**](https://arxiv.org/abs/2503.21755) <!-- needs-research: confirm the exact arXiv ID and dimension list of VBench-2 before citing in the final module --> extends this to physics-coherence dimensions (gravity, collision, articulation).

Shipping discipline for video:

- **Never report a single VBench aggregate score** as the model's quality — the dimensions are not equally product-relevant.
- **Pick 4-6 dimensions** that matter for your product (subject consistency + motion smoothness + aesthetic + prompt-dimensions) and report those.
- **Compute VBench on prompts your product will actually see**, not on the paper's generic prompt set. The VBench authors publish the prompt list; swap it for yours.

## The one-page evaluation plan — the shipping artefact

A workable eval plan has six sections. Keep it one page.

```
1. Scope. What is being evaluated (checkpoint SHA, scheduler config, step count, resolution).
   Example: SDXL-Lightning-4-step vs SDXL-30-step DPM++2M, on COCO-5k Karpathy split.

2. Prompt set. Named corpus, size, how it was selected.
   Example: COCO-5k Karpathy split, plus 200 product-specific long prompts from logs.

3. Reference set. For FID / KID. Dataset name + preprocessing + sample count.
   Example: COCO val 30k, clean-fid "clean" mode, 299×299 bicubic resize.

4. Metrics. One per question. Library + version pinned.
   - Distribution: FID (clean-fid 0.1.35), KID
   - Conditioning: CLIPScore (ViT-L/14, OpenAI weights), TIFA (if attribute binding matters)
   - Preference: HPSv2.1, ImageReward, PickScore
   - For video: VBench dimensions {subject consistency, motion smoothness, aesthetic, prompt-object}

5. Pass / fail bar. Explicit deltas, not absolute scores.
   Example: FID delta ≤ +2 vs base; CLIPScore ≥ 0.28; HPSv2 within 0.5 of base.

6. Statistical discipline. Sample count, random seeds, bootstrap CI, failure analysis.
   Example: N=5000 per candidate, seed=42, 95% CI via 100-bootstrap, review the bottom 50 per dim.
```

Deliver this plan **before** generating the 5000 samples. The plan is what prevents "re-scored under a new metric to get the paper accepted" and makes the review cycle with product and legal auditable.

## Common evaluation pitfalls

1. **Comparing FID across implementations.** As above — pin the library.
2. **Comparing FID across reference sets.** COCO-30k vs COCO-5k vs LAION-aesthetic-10k are different numbers. Record which.
3. **Comparing CLIPScore across CLIP checkpoints.** OpenAI CLIP-L vs SigLIP-L give different scores; different per-prompt rankings.
4. **Cherry-picked reference images.** Showing the best 4 of 20 generations is honest only if you label it. For eval, always use a seeded random draw.
5. **Metric on the wrong data distribution.** HPSv2 was trained on photorealistic / fantasy / illustration / anime prompts; running it on a tightly-constrained product domain (industrial inspection, medical) gives noisy numbers.
6. **No human eval.** For products, 50-200 human ratings on the delta cases is the only honest tiebreaker between HPSv2 and ImageReward disagreements. Budget for this.
7. **Over-aggregating video eval.** A VBench "overall score" hides product-relevant failures. Report per-dimension.
8. **Base-model baseline missing.** The question "does our fine-tune help" is only answerable with the base's numbers under the same harness.

## Handoff — what is `ai-eval-engineer` scope

Chapter 06 is the metric-selection and generative-metric baseline work. The downstream app-layer eval work hands off to `ai-eval-engineer` (peer, level 30):

| Your (CV-engineer) scope | `ai-eval-engineer` scope |
|---|---|
| Pick the right generative metric for the question | Design the online eval loop (traces, A/B, shadow) |
| Compute baseline FID / CLIPScore / HPSv2 numbers | Instrument the generation pipeline for logging |
| Define the pass / fail bar on the delta | Gate CI / CD on eval-run deltas |
| Write the one-page eval plan | Build the eval dashboard; run production eval |
| Run per-dimension failure analysis | Design LLM-as-judge rubrics for complex quality claims |
| Benchmark distilled vs base, fine-tuned vs base | Collect and version human-rating sets |

The handoff artefact is the one-page eval plan plus the baseline-metrics result file (CSV / JSON of per-run scores + prompt + seed + checkpoint SHA).

## Safety evaluation — what belongs in mod-108

Three categories of evaluation sit **outside** this chapter and hand off to mod-108 and `ai-eval-engineer`:

- **Safety / content moderation**: NSFW, hate, violence, child-safety classifiers on outputs.
- **Bias / fairness**: skin-tone / gender / age distribution over neutral prompts.
- **Deepfake / impersonation**: face-similarity to a reference known-identity set.

The chapter-06 metric families (FID / CLIP / HPSv2 / VBench) do not cover any of these. Treat them as a parallel evaluation track.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Heusel et al. — [FID (NeurIPS 2017, arXiv:1706.08500)](https://arxiv.org/abs/1706.08500) | The canonical distribution metric | 60 min |
| Parmar, Zhang, Zhu — [Clean-FID (CVPR 2022, arXiv:2104.11222)](https://arxiv.org/abs/2104.11222) | Why FID implementations disagree; the pin | 60 min |
| Bińkowski et al. — [KID (ICLR 2018, arXiv:1801.01401)](https://arxiv.org/abs/1801.01401) | Unbiased alternative to FID; CIs | 45 min |
| Kynkäänniemi et al. — [Improved Precision/Recall (NeurIPS 2019, arXiv:1904.06991)](https://arxiv.org/abs/1904.06991) | Mode-coverage vs. mode-fidelity split | 45 min |
| Hessel et al. — [CLIPScore (EMNLP 2021, arXiv:2104.08718)](https://arxiv.org/abs/2104.08718) | Reference-free prompt-alignment | 45 min |
| Fu et al. — [DreamSim (NeurIPS 2023, arXiv:2306.09344)](https://arxiv.org/abs/2306.09344) | Human-aligned perceptual similarity | 60 min |
| Wu et al. — [HPSv2 (arXiv:2306.09341)](https://arxiv.org/abs/2306.09341) | Human-preference reward model | 45 min |
| Xu et al. — [ImageReward (NeurIPS 2023, arXiv:2304.05977)](https://arxiv.org/abs/2304.05977) | Complementary preference model | 45 min |
| Kirstain et al. — [Pick-a-Pic / PickScore (NeurIPS 2023, arXiv:2305.01569)](https://arxiv.org/abs/2305.01569) | User-pref model and dataset | 30 min |
| Hu et al. — [TIFA (ICCV 2023, arXiv:2303.11897)](https://arxiv.org/abs/2303.11897) | VQA-based attribute/count eval | 45 min |
| Huang et al. — [VBench (CVPR 2024, arXiv:2311.17982)](https://arxiv.org/abs/2311.17982) | The 16-dimension video eval | 90 min |
| [`clean-fid` repo](https://github.com/GaParmar/clean-fid), [`torch-fidelity` repo](https://github.com/toshas/torch-fidelity) | Reference implementations | 60 min hands-on |

## Summary

- Generative eval splits into three questions: **distribution-match** (FID / KID / Precision/Recall), **conditioning-fidelity** (CLIPScore / TIFA / DreamSim), **human-preference proxy** (HPSv2 / ImageReward / PickScore).
- FID is the dominant distribution metric, but **implementation matters more than the metric** — pin `clean-fid` or `torch-fidelity` and record the reference-stats file.
- KID gives an unbiased small-sample alternative to FID; report both under 10k samples.
- CLIPScore is blind to attribute binding and count; pair with TIFA / VQA metrics when these matter.
- DreamSim is the human-aligned perceptual similarity; use for image-image comparisons (IP-Adapter outputs, inpaint regions, identity preservation).
- HPSv2 / ImageReward / PickScore are the human-preference proxies; report ≥ 2 of them and treat agreement as real signal, disagreement as a judgment call.
- VBench decomposes video quality into 16 dimensions; never aggregate to a single number for a product.
- The shipping artefact is a **one-page eval plan** that pins scope, prompts, reference, metrics (with library SHA), pass/fail bar, and statistical discipline.
- Safety / bias / deepfake eval is a parallel track handed off to mod-108 and `ai-eval-engineer`.
- The chapter-06 handoff to `ai-eval-engineer` is the online eval harness, CI gating, and LLM-as-judge rubrics — your deliverable stops at the baseline plan and numbers.
