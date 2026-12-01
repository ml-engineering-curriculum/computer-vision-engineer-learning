# Generative and Vision-Language Eval Metrics

## Why this matters

Generative image / video models from [mod-106](../mod-106-generative-vision-and-diffusion/) and vision-language models from [mod-105](../mod-105-vision-language-and-multimodal-models/) do not have ground-truth outputs the way a detector does. There is no "the right mask" for "a cat wearing a wizard hat". The metrics are therefore a mix of:

- **Distribution-level** metrics (FID, KID) — does the generated distribution match a reference distribution?
- **Semantic-alignment** metrics (CLIPScore, PickScore, HPSv2, VBench) — does the generation match the prompt?
- **Human-preference proxies** (HPSv2, ImageReward, PickScore) — does the generation look good to humans?
- **Multi-task benchmarks** (MMMU, MMBench, SEED-Bench, MME, POPE) — can the VLM answer questions about an image?

Each measures something real; none measures the thing you actually care about. The staff-altitude move is to **report multiple** metrics, understand what each one captures, and pair them with a human-eval study on a frozen prompt set for the launch gate. This chapter walks the canonical metric set and names the libraries that are the reference implementations.

## Generative-image metrics

### FID — Fréchet Inception Distance

[Heusel, Ramsauer, Unterthiner, Nessler, Hochreiter, "GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium" (NeurIPS 2017, arXiv:1706.08500)](https://arxiv.org/abs/1706.08500) introduced FID. The idea:

1. Embed real images and generated images through [Inception-V3](https://arxiv.org/abs/1512.00567) up to the `pool_3` layer (2048-d).
2. Fit a multivariate Gaussian to each.
3. Compute the Fréchet (Wasserstein-2) distance between the two Gaussians:

$$
\mathrm{FID} = \|\mu_r - \mu_g\|_2^2 + \mathrm{tr}\big(\Sigma_r + \Sigma_g - 2(\Sigma_r \Sigma_g)^{1/2}\big)
$$

Lower is better. FID is a distribution-level metric; it does not evaluate individual images and does not use captions.

**Gotchas you must report with every FID number:**

- **Sample count.** FID is biased downward at low sample counts. Convention: 50k generated vs 50k reference images (`FID-50k`). Below 10k, the number is meaningless.
- **Reference distribution.** FID depends on *what you compare against*. Report `FID-vs-CocoVal2014-30k`, `FID-vs-LAION-2B-subset`, or similar. Comparing FIDs across papers that used different references is invalid.
- **Inception weights.** The public [`pytorch-fid`](https://github.com/mseitzer/pytorch-fid) reference uses TF's Inception weights (via a pretrained state-dict); PyTorch's native `inception_v3` weights give different numbers. Report which.
- **Image preprocessing.** Centre-crop vs resize, `uint8` vs `float32`, PIL vs cv2 — all shift FID by multiple points. Pin the pipeline.
- **Clean-FID.** [Parmar, Zhang, Zhu, "On Aliased Resizing and Surprising Subtleties in GAN Evaluation" (CVPR 2022, arXiv:2104.11222)](https://arxiv.org/abs/2104.11222) documents that common resizing bugs inflate FID by large factors. Use [`clean-fid`](https://github.com/GaParmar/clean-fid) rather than rolling your own.

### KID — Kernel Inception Distance

[Bińkowski, Sutherland, Arbel, Gretton, "Demystifying MMD GANs" (ICLR 2018, arXiv:1801.01401)](https://arxiv.org/abs/1801.01401) proposed KID as the unbiased alternative to FID. KID is the squared Maximum Mean Discrepancy between Inception features under a polynomial kernel. Unlike FID, KID is unbiased and has a confidence interval you can report. Use it when:

- Sample sizes are small (below 10k).
- You need a CI on a distribution-level metric.
- You are comparing closely-ranked models.

Report both when sample size allows. `clean-fid` computes KID with the same preprocessing discipline as clean-FID.

### Inception Score (IS) — avoid as a headline number

[Salimans, Goodfellow, Zaremba, Cheung, Radford, Chen, "Improved Techniques for Training GANs" (NIPS 2016, arXiv:1606.03498)](https://arxiv.org/abs/1606.03498) proposed IS. [Barratt & Sharma, "A Note on the Inception Score" (arXiv:1801.01973)](https://arxiv.org/abs/1801.01973) documented its weaknesses (confused by in-distribution-but-wrong images, insensitive to intra-class variety, dependent on Inception's class distribution, which is ImageNet-1k). IS is reportable for backwards comparability; it should not be the headline.

### Precision / Recall for generative models

[Kynkäänniemi, Karras, Laine, Lehtinen, Aila, "Improved Precision and Recall Metric for Assessing Generative Models" (NeurIPS 2019, arXiv:1904.06991)](https://arxiv.org/abs/1904.06991) extended FID with a precision / recall decomposition: precision measures how many generated samples lie near the real manifold (fidelity), recall measures how much of the real manifold the generator covers (diversity). A model with high FID could have low recall (mode collapse) or low precision (plausible but wrong). Reporting both is the way to tell the two apart. [`torchmetrics.image.ImageDistanceMetric`](https://lightning.ai/docs/torchmetrics/stable/image/) and [`torch-fidelity`](https://github.com/toshas/torch-fidelity) implement this.

## Prompt-alignment metrics

### CLIPScore

[Hessel, Holtzman, Forbes, Le Bras, Choi, "CLIPScore: A Reference-free Evaluation Metric for Image Captioning" (EMNLP 2021, arXiv:2104.08718)](https://arxiv.org/abs/2104.08718) defines CLIPScore as `2.5 * max(cos(CLIP_image, CLIP_text), 0)`. For image-generation eval, drop the 2.5 scaling and report the raw cosine. The idea: a good generation has high cosine similarity with its prompt in CLIP space.

**Caveats:**

- **CLIP-model-dependent.** [ViT-L/14 OpenAI CLIP](https://github.com/openai/CLIP) is the historical default; newer evals use [SigLIP](https://arxiv.org/abs/2303.15343) or [CLIP ViT-H/14 LAION-2B](https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K). Different CLIP models give different CLIPScores; report the backbone SHA.
- **Model-inherited bias.** CLIP has well-documented demographic + concept biases ([Agarwal et al., "Evaluating CLIP: Towards Characterization of Broader Capabilities and Downstream Implications" (arXiv:2108.02818)](https://arxiv.org/abs/2108.02818)). A CLIPScore judgement inherits them.
- **Saturation.** CLIPScore saturates around 0.35; differences between top-tier generators are often below CLIPScore's noise floor.

### PickScore, HPSv2, ImageReward — human-preference models

A different generation-evaluation family: train a small reward model on human preferences over paired generations, then use the reward model to score new generations.

- **PickScore** ([Kirstain, Polyak, Singer, Matiana, Penna, Levy, "Pick-a-Pic: An Open Dataset of User Preferences for Text-to-Image Generation" (NeurIPS 2023, arXiv:2305.01569)](https://arxiv.org/abs/2305.01569)) — reward model trained on the open Pick-a-Pic dataset.
- **HPSv2** ([Wu, Hao, Zhang, Fan, Xia, Lai, Zhang, Yue, Li, "Human Preference Score v2" (arXiv:2306.09341)](https://arxiv.org/abs/2306.09341); [GitHub](https://github.com/tgxs002/HPSv2)) — reward model trained on the HPDv2 preference dataset; today's canonical human-preference proxy for text-to-image.
- **ImageReward** ([Xu, Liu, Wu, Tong, Li, Ding, Tang, Dong, "ImageReward: Learning and Evaluating Human Preferences for Text-to-Image Generation" (NeurIPS 2023, arXiv:2304.05977)](https://arxiv.org/abs/2304.05977); [GitHub](https://github.com/THUDM/ImageReward)) — reward model from the THUDM group.
- **MPS** ([Zhang, Liu, Dong, Chen, Zhu, Liu, Qiao, "MPS: Learning Multi-dimensional Human Preference for Text-to-Image Generation" (CVPR 2024, arXiv:2405.14705)](https://arxiv.org/abs/2405.14705)) — multi-dimensional preference scoring.

**Report HPSv2 as the current human-preference headline**, with PickScore / ImageReward as cross-checks. Report the backbone CLIP + the preference-model SHA for reproducibility.

### Compositional-prompt-following — T2I-CompBench and DPG-Bench

CLIPScore / HPSv2 under-score compositional errors (two objects, correct colours, correct count, correct spatial relation). Two benchmarks exist:

- **T2I-CompBench** ([Huang, Xie, Zhang, et al., "T2I-CompBench: A Comprehensive Benchmark for Open-world Compositional Text-to-image Generation" (NeurIPS 2023, arXiv:2307.06350)](https://arxiv.org/abs/2307.06350); [GitHub](https://github.com/Karine-Huang/T2I-CompBench)) — 6k compositional prompts across attribute binding, object relationships, numeracy, with a VQA-model-based auto-evaluator.
- **DPG-Bench** ([Hu, Chen, Huang, Wang, Liu, Xue, Chao, Wu, Chen, "ELLA: Equip Diffusion Models with LLM for Enhanced Semantic Alignment" (arXiv:2403.05135)](https://arxiv.org/abs/2403.05135)) — dense-prompt-graph benchmark with 1k long-form prompts.
- **GenEval** ([Ghosh, Hajishirzi, Schmidt, "GenEval: An Object-Focused Framework for Evaluating Text-to-Image Alignment" (NeurIPS 2023, arXiv:2310.11513)](https://arxiv.org/abs/2310.11513); [GitHub](https://github.com/djghosh13/geneval)) — detector-based evaluator for single-object / two-object / counting / colour / position / colour-attribution.

Report GenEval for product-facing generators; it is the closest to "did the model follow the prompt" with an auto-scorable protocol.

## Generative-video metrics

[VBench (Huang, Zhou, Wu, Han, et al., "VBench: Comprehensive Benchmark Suite for Video Generative Models" (CVPR 2024, arXiv:2311.17982)](https://arxiv.org/abs/2311.17982); [GitHub](https://github.com/Vchitect/VBench); [leaderboard](https://vchitect.github.io/VBench-project/)) is the reference video-generation benchmark. Sixteen dimensions, including:

- **Subject consistency** (frame-to-frame CLIP similarity of the main subject).
- **Background consistency** (same for background).
- **Temporal flickering** (patch-wise temporal variation).
- **Motion smoothness** (optical-flow-based metric).
- **Dynamic degree** (how much actually changes — anti-static-video).
- **Aesthetic quality** (LAION aesthetic predictor).
- **Imaging quality** ([MUSIQ no-reference quality estimator](https://arxiv.org/abs/2108.05997)).
- **Object class accuracy** (GRiT-based evaluator).
- Colour, spatial relationship, scene, multiple objects, appearance style, temporal style, overall consistency.

Report the full sixteen-dimensional table plus a weighted summary. VBench also has `VBench-I2V` (image-to-video) and `VBench-Long` (long-video) extensions.

Related video-generation metrics:

- **FVD** (Fréchet Video Distance) — [Unterthiner, van Steenkiste, Kurach, Marinier, Michalski, Gelly, "Towards Accurate Generative Models of Video" (arXiv:1812.01717)](https://arxiv.org/abs/1812.01717). Video analogue of FID, over an [I3D](https://arxiv.org/abs/1705.07750) backbone. Report alongside VBench.
- **FID-VID** — FID on per-frame features, averaged.

## Vision-language-model benchmarks

For VLMs from [mod-105](../mod-105-vision-language-and-multimodal-models/), the model-level benchmark set is:

### MMMU — multi-discipline reasoning

[Yue, Ni, Zhang, Zheng, Liu, Zhang, Stevens, Jiang, Ren, Sun, Wei, et al., "MMMU: A Massive Multi-discipline Multimodal Understanding and Reasoning Benchmark for Expert AGI" (CVPR 2024, arXiv:2311.16502)](https://arxiv.org/abs/2311.16502). ~11.5k multimodal questions across 30 subjects, requiring college-level knowledge. The headline VLM benchmark on the post-GPT-4V side. [Website / leaderboard](https://mmmu-benchmark.github.io/). Also `MMMU-Pro` ([arXiv:2409.02813](https://arxiv.org/abs/2409.02813)) — harder subset, longer options.

### MMBench — multiple-choice breadth

[Liu, Duan, Zhang, Li, Zhang, Zhao, Yuan, Wang, He, Liu, Chen, Lin, "MMBench: Is Your Multi-modal Model an All-around Player?" (ECCV 2024, arXiv:2307.06281)](https://arxiv.org/abs/2307.06281). 3k+ multiple-choice questions over 20 ability dimensions, with a **circular-evaluation** protocol (rotate the answer-choice order; a model is right only if it picks the correct answer under all orderings — guards against position bias). [Leaderboard](https://mmbench.opencompass.org.cn/).

### POPE — object-hallucination

[Li, Du, Zhou, Wang, Zhao, Wen, "Evaluating Object Hallucination in Large Vision-Language Models" (EMNLP 2023, arXiv:2305.10355)](https://arxiv.org/abs/2305.10355) defines POPE — Polling-based Object Probing Evaluation. For each image, sample N yes/no questions of the form "Is there a $object in the image?" where $object is drawn from (a) ground-truth objects, (b) randomly-sampled COCO classes, (c) popular classes, or (d) classes that co-occur with GT. Report accuracy, precision, recall, F1. A hallucinating VLM says "yes" too often → low precision; a cautious VLM says "no" too often → low recall. POPE is the canonical object-hallucination gate for VLMs. [GitHub](https://github.com/RUCAIBox/POPE).

### MME — perception + cognition

[Fu, Chen, Mei, Wang, Peng, Lin, Qiu, Qiu, Chen, Sun, Ji, "MME: A Comprehensive Evaluation Benchmark for Multimodal Large Language Models" (arXiv:2306.13394)](https://arxiv.org/abs/2306.13394). ~2.3k yes/no questions across 14 subtasks, split into Perception (10 tasks) and Cognition (4 tasks). Output: `MME-Perception` and `MME-Cognition` summed scores.

### SEED-Bench

[Li, Ge, Ge, Wang, Gao, Fu, Zhou, Qi, Zhao, Ye, Shan, "SEED-Bench: Benchmarking Multimodal LLMs with Generative Comprehension" (CVPR 2024, arXiv:2307.16125)](https://arxiv.org/abs/2307.16125). ~19k multiple-choice across 12 dimensions, with an automated GPT-4-based option ranker. [GitHub](https://github.com/AILab-CVC/SEED-Bench).

### Task-specific VQA benchmarks

Also report when relevant:

- **VQAv2** ([Goyal, Khot, Summers-Stay, Batra, Parikh, "Making the V in VQA Matter" (CVPR 2017, arXiv:1612.00837)](https://arxiv.org/abs/1612.00837)).
- **TextVQA** ([Singh et al., CVPR 2019, arXiv:1904.08920](https://arxiv.org/abs/1904.08920)) — OCR-in-the-wild reading.
- **DocVQA** ([Mathew, Karatzas, Jawahar, WACV 2021, arXiv:2007.00398](https://arxiv.org/abs/2007.00398)) — document understanding.
- **ChartQA** ([Masry et al., ACL 2022, arXiv:2203.10244](https://arxiv.org/abs/2203.10244)) — chart reasoning.
- **MathVista** ([Lu et al., ICLR 2024, arXiv:2310.02255](https://arxiv.org/abs/2310.02255)) — visual math reasoning.
- **RefCOCO / RefCOCO+ / RefCOCOg** ([Yu et al., ECCV 2016, arXiv:1608.00272](https://arxiv.org/abs/1608.00272)) — referring expression grounding.

### The unified evaluator — lmms-eval / VLMEvalKit

Do not roll your own VLM benchmark harness. Two open-source unified evaluators:

- [**`lmms-eval`** (EvolvingLMMs-Lab)](https://github.com/EvolvingLMMs-Lab/lmms-eval) — the Multimodal fork of `lm-eval-harness`. Covers MMMU, MMBench, POPE, MME, SEED-Bench, VQAv2, DocVQA, ChartQA, MathVista, and many more, with model adapters for LLaVA / InstructBLIP / InternVL / Qwen-VL / CogVLM / etc.
- [**`VLMEvalKit`** (open-compass)](https://github.com/open-compass/VLMEvalKit) — OpenCompass-maintained unified evaluator, similar coverage. Powers the [OpenVLM leaderboard](https://rank.opencompass.org.cn/leaderboard-multimodal).

Pick one, pin the SHA, use it for every VLM eval in your portfolio. Rolling your own `question_template.format(...)` loop inevitably diverges from the published benchmarks and produces numbers you cannot compare.

## The boundary to `ai-eval-engineer`

**Model-level** VLM evaluation — MMMU, MMBench, POPE, lmms-eval — is CV-owned and in scope for this module.

**App-level** VLM evaluation — the harness that evaluates the VLM *as called from your application*, with its specific prompt template, with tool-use / retrieval augmentation, with an LLM-as-judge rubric specific to your product, with an end-to-end regression suite — is owned by `ai-eval-engineer` (peer, level 30). The tooling they use ([DeepEval](https://github.com/confident-ai/deepeval), [Promptfoo](https://www.promptfoo.dev/), [ragas](https://github.com/explodinggradients/ragas), [LangSmith](https://docs.smith.langchain.com/), [TruLens](https://www.trulens.org/)) is different; the slice set is app-specific; the pass / fail bar is product-specific.

CV engineering **hands the model-level numbers** to `ai-eval-engineer` and **consumes the app-level numbers back**; it does not build the app-level harness. Chapter 08 names this handoff in detail.

## Human evaluation — the final arbiter for generative models

No automated metric substitutes for human eval on a frozen prompt set for the product's deployment distribution. The right protocol:

1. **Frozen prompt set** — 100-500 prompts drawn from the product's actual usage distribution. Signed off by product. Version-pinned.
2. **Per-prompt N=3 generations** — one per model under test; three seeds to average over stochasticity.
3. **Pairwise preference** — randomised A/B or A/B/C, with the model identity blinded to the rater.
4. **Per-dimension rubric** — overall, prompt-alignment, aesthetic quality, safety / lack-of-harmful-content. Each on a 5-point Likert or forced-choice.
5. **Multiple raters per generation** — ≥ 3; compute Fleiss' κ or Krippendorff's α to document reliability; see [mod-107 chapter 02](../mod-107-cv-data-engineering-and-synthetic-data/02-labelling-platform-and-ontology-governance.md) for the IAA methodology.
6. **Attention checks and gold-set** — hidden gold-standard pairs with known preferred output; raters failing gold are dropped and their labels re-collected.

Human eval is expensive and slow. Automated metrics (HPSv2, CLIPScore, VBench, GenEval, MMMU) are the *CI* layer; human eval is the *launch gate* layer. [Otani, Togashi, Sawai, Ishigami, Nakashima, Rahtu, Heikkilä, Satoh, "Toward Verifiable and Reproducible Human Evaluation for Text-to-Image Generation" (CVPR 2023, arXiv:2304.01816)](https://arxiv.org/abs/2304.01816) is the methodology reference.

## Anti-patterns to catch in review

- **FID with sample size < 10k.** Meaningless. Report either 50k or switch to KID.
- **Comparing FIDs across papers with different reference distributions.** Invalid.
- **CLIPScore as the only alignment metric.** Add GenEval / T2I-CompBench + human eval.
- **IS (Inception Score) as headline.** Report for backwards comparability only; not a shipping gate.
- **VLM benchmark numbers from a hand-rolled prompt template.** Use `lmms-eval` / `VLMEvalKit`.
- **MMBench without circular evaluation.** The whole point of MMBench is position-bias control.
- **VBench overall-score only.** Report the 16 dimensions; "overall score" hides which dimension regressed.
- **Human eval with < 3 raters per generation or no attention checks.** Use the Otani et al. methodology.
- **No human-eval study at all for a generative product launch.** Automated metrics do not substitute for a product-gate human study.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Heusel et al. — [FID (NeurIPS 2017, arXiv:1706.08500)](https://arxiv.org/abs/1706.08500) | The generative-distribution-level metric | 45 min |
| Bińkowski et al. — [KID (ICLR 2018, arXiv:1801.01401)](https://arxiv.org/abs/1801.01401) | Unbiased alternative with CIs | 45 min |
| Parmar et al. — [Clean-FID (CVPR 2022, arXiv:2104.11222)](https://arxiv.org/abs/2104.11222) | Why your FID number is probably wrong | 45 min |
| Hessel et al. — [CLIPScore (EMNLP 2021, arXiv:2104.08718)](https://arxiv.org/abs/2104.08718) | Reference-free prompt-alignment metric | 30 min |
| Wu et al. — [HPSv2 (arXiv:2306.09341)](https://arxiv.org/abs/2306.09341) | Human-preference proxy | 30 min |
| Ghosh et al. — [GenEval (NeurIPS 2023, arXiv:2310.11513)](https://arxiv.org/abs/2310.11513) | Compositional / object-focused T2I eval | 30 min |
| Huang et al. — [VBench (CVPR 2024, arXiv:2311.17982)](https://arxiv.org/abs/2311.17982) | 16-dimensional video-gen benchmark | 60 min |
| Yue et al. — [MMMU (CVPR 2024, arXiv:2311.16502)](https://arxiv.org/abs/2311.16502) | Expert-level VLM benchmark | 60 min |
| Liu et al. — [MMBench (ECCV 2024, arXiv:2307.06281)](https://arxiv.org/abs/2307.06281) | Circular-evaluation VLM benchmark | 60 min |
| Li et al. — [POPE (EMNLP 2023, arXiv:2305.10355)](https://arxiv.org/abs/2305.10355) | VLM object-hallucination gate | 30 min |
| Otani et al. — [Human eval for T2I (CVPR 2023, arXiv:2304.01816)](https://arxiv.org/abs/2304.01816) | The methodology for the launch-gate human study | 60 min |
| [`clean-fid` (GaParmar)](https://github.com/GaParmar/clean-fid) | Reference FID / KID implementation | 60 min hands-on |
| [`lmms-eval` (EvolvingLMMs-Lab)](https://github.com/EvolvingLMMs-Lab/lmms-eval) | VLM eval harness | 2 h hands-on |
| [`VLMEvalKit` (open-compass)](https://github.com/open-compass/VLMEvalKit) | Alternative VLM eval harness | 2 h hands-on |

## Summary

- Generative-image distribution metrics: FID (headline, with sample-count / reference / preprocessing pinned), KID (unbiased, with CI), precision / recall decomposition (fidelity vs diversity).
- Generative-image alignment metrics: CLIPScore (with backbone pinned), HPSv2 / PickScore / ImageReward (human-preference proxies), GenEval / T2I-CompBench / DPG-Bench (compositional).
- Generative-video metrics: VBench (16 dimensions, explicit decomposition) + FVD for continuity.
- VLM benchmarks: MMMU (expert-level), MMBench (multi-ability, circular evaluation), POPE (object hallucination), MME (perception + cognition), SEED-Bench (12-dimensional). Use `lmms-eval` or `VLMEvalKit` as the unified harness; do not roll your own.
- The boundary to `ai-eval-engineer`: model-level VLM benchmarks are CV-owned; app-level harnesses (DeepEval / Promptfoo / ragas / LangSmith / TruLens) are peer-owned.
- Human eval on a frozen product-prompt set is the final arbiter for generative launches; automated metrics gate CI.
- Next chapter: the uncertainty / slice / calibration discipline that every metric from chapters 02–03 needs to be reported with.
