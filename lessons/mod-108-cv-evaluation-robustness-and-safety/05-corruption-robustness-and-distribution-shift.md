# Corruption Robustness and Distribution Shift

## Why this matters

A CV model trained on a curated dataset will see uncurated data in production. The camera will be dirty; the weather will not look like the training distribution; the user will hold the phone at an angle; a hospital will scan on a different vendor; an autonomous vehicle will drive at night in rain in a city the training set does not include. **In-distribution accuracy does not predict out-of-distribution accuracy**, and the gap is large and measurable. This chapter walks the standard benchmark suite for measuring it: common-corruption (ImageNet-C), natural adversarial / rendition (ImageNet-A / ImageNet-R), and real-world distribution shift (WILDS).

The reference for the empirical regularity: [Taori, Dave, Shankar, Carlini, Recht, Schmidt, "Measuring Robustness to Natural Distribution Shifts" (NeurIPS 2020, arXiv:2007.00644)](https://arxiv.org/abs/2007.00644). Taori et al. plotted ID accuracy against OOD accuracy across hundreds of models and benchmarks; the relationship is **linear, below the diagonal, and essentially universal**. Buying ID accuracy buys sub-point OOD accuracy. The gap is the thing you must measure.

## ImageNet-C — synthetic common corruptions

### What it is

[Hendrycks & Dietterich, "Benchmarking Neural Network Robustness to Common Corruptions and Perturbations" (ICLR 2019, arXiv:1903.12261)](https://arxiv.org/abs/1903.12261). ImageNet-C synthesises 15 corruption types at 5 severity levels on the ImageNet validation set:

- **Noise**: Gaussian noise, shot noise, impulse noise.
- **Blur**: defocus blur, glass blur, motion blur, zoom blur.
- **Weather**: snow, frost, fog, brightness.
- **Digital**: contrast, elastic transform, pixelate, JPEG compression.

Each corruption × severity produces a copy of ImageNet-val. Severity 1 is mild; severity 5 is destructive but still recognisable to a human. Also published:

- **ImageNet-P** — perturbation sequences; measures prediction stability under small perturbations.
- **CIFAR-10-C / CIFAR-100-C** — same corruption suite on CIFAR.
- The paper also introduces the three hold-out corruptions (speckle noise, Gaussian blur, saturate) that should *not* be used for training; they are meant as a cleaner OOD generalisation signal.

The [`robustbench` library](https://github.com/RobustBench/robustbench) and [`imagecorruptions`](https://github.com/bethgelab/imagecorruptions) are the reference implementations. The [original data](https://zenodo.org/records/2235448) is on Zenodo.

### mCE — mean Corruption Error

The headline metric. For each (corruption, severity) pair, compute the top-1 error. Average over severities to get CE per corruption. Normalise by the AlexNet baseline error (the "unnormalised" vs "normalised" distinction matters):

$$
\mathrm{CE}_c = \frac{\sum_s E_{s,c}^{\text{model}}}{\sum_s E_{s,c}^{\text{AlexNet}}}, \quad \mathrm{mCE} = \frac{1}{15} \sum_c \mathrm{CE}_c
$$

Lower is better; mCE = 1 means your model is as bad as AlexNet; mCE < 1 means better. Report both the raw per-corruption errors and the normalised mCE.

### Relative mCE

Also from the paper. `Relative CE = (E_corrupted − E_clean) / (E_corrupted_AlexNet − E_clean_AlexNet)`. This isolates **the gap caused by the corruption** from the clean-accuracy improvement. A model with great clean accuracy and no robustness gain shows up as mCE much lower than AlexNet but relative-mCE similar to AlexNet. Report both.

### Why ImageNet-C matters even if you do not train on ImageNet

ImageNet-C is a *reference instrument* for measuring corruption robustness. Even if your model is trained for pedestrian detection, running your detector on an ImageNet-C-corrupted *held-out detection set* (apply the same 15 corruptions to your detection test set) gives you a number that is directly comparable across model families. The corruption suite is domain-portable; see [`imagecorruptions` + `coco-c` style evaluators](https://github.com/bethgelab/robustness) for the extension.

### Running ImageNet-C in practice

```python
from imagecorruptions import corrupt, get_corruption_names

for corruption in get_corruption_names():
    for severity in range(1, 6):
        corrupted = corrupt(image, corruption_name=corruption, severity=severity)
        # Evaluate model on corrupted
```

For a detector / segmenter, apply the corruption to the test-set images but keep the ground-truth annotations unchanged. The corruption is a model-side stressor, not an annotation change.

## ImageNet-A — natural adversarial

### What it is

[Hendrycks, Zhao, Basart, Steinhardt, Song, "Natural Adversarial Examples" (CVPR 2021, arXiv:1907.07174)](https://arxiv.org/abs/1907.07174). ImageNet-A is a hand-curated set of 7500 real-world images in 200 ImageNet classes that **fool strong classifiers** without any adversarial perturbation. The authors ran ResNet-50 on a large web-scraped pool, kept only the images the model got wrong, and manually filtered to keep genuinely hard cases (not label errors).

These are **natural adversarial examples**: unusual poses, backgrounds, lighting, obstruction. They test whether a model generalises or just memorises training-set appearance.

Metric: top-1 accuracy on ImageNet-A. [Data on the paper's GitHub](https://github.com/hendrycks/natural-adv-examples).

### How to interpret

ImageNet-A numbers are much lower than ImageNet. A model with 76% ImageNet top-1 may get 2% on ImageNet-A; a 90% ImageNet model may get 20% on ImageNet-A. The gap is real-world generalisation; closing it is the research-hard problem of the last decade. Report ImageNet-A as a secondary number alongside ImageNet-top-1.

## ImageNet-R — rendition / style

### What it is

[Hendrycks, Basart, Mu, Kadavath, Wang, Dorundo, Desai, Zhu, Parajuli, Guo, Song, Steinhardt, Gilmer, "The Many Faces of Robustness: A Critical Analysis of Out-of-Distribution Generalization" (ICCV 2021, arXiv:2006.16241)](https://arxiv.org/abs/2006.16241). ImageNet-R is 30 000 images of 200 ImageNet classes rendered in **artistic / non-photorealistic styles** — paintings, cartoons, graffiti, origami, embroidery, sculpture, sketch, tattoo, video-game, etc.

Tests whether the model picks up on shape / semantic structure or chases texture. Deep nets famously chase texture ([Geirhos, Rubisch, Michaelis, Bethge, Wichmann, Brendel, "ImageNet-trained CNNs are biased towards texture" (ICLR 2019, arXiv:1811.12231)](https://arxiv.org/abs/1811.12231)); ImageNet-R exposes it. [Data on GitHub](https://github.com/hendrycks/imagenet-r).

### Metric

Top-1 accuracy on ImageNet-R. Report alongside ImageNet-A; the two together give a strong "does this model actually see shape?" signal.

## ImageNet-V2 — same distribution, different sample

[Recht, Roelofs, Schmidt, Shankar, "Do ImageNet Classifiers Generalize to ImageNet?" (ICML 2019, arXiv:1902.10811)](https://arxiv.org/abs/1902.10811). ImageNet-V2 is a replication of the ImageNet test-set collection process, performed years later. It should be identically distributed to ImageNet-val; it is not — every model drops 5-10% top-1. The gap is a baseline for the "replication-of-the-same-protocol" shift and should be part of the robustness report.

## ObjectNet — controlled variation

[Barbu, Mayo, Alverio, Luo, Wang, Gutfreund, Tenenbaum, Katz, "ObjectNet: A large-scale bias-controlled dataset for pushing the limits of object recognition models" (NeurIPS 2019)](https://papers.nips.cc/paper_files/paper/2019/hash/97af07a14cacba681feacf3012730892-Abstract.html). 50k images of objects in unusual poses / backgrounds / viewpoints, collected with *controlled* variation. Every ImageNet model drops 40-50% top-1 on ObjectNet. [Data + licence](https://objectnet.dev/).

## WILDS — real-world distribution shifts

### What it is

[Koh, Sagawa, Marklund, Xie, Zhang, Balsubramani, Hu, Yasunaga, Phillips, Gao, Lee, David, Stavness, Guo, Earnshaw, Haque, Beery, Leskovec, Kundaje, Pierson, Wang, Liang, Finn, "WILDS: A Benchmark of In-the-Wild Distribution Shifts" (ICML 2021, arXiv:2012.07421)](https://arxiv.org/abs/2012.07421). WILDS is a curated benchmark of **ten real-world distribution shifts** across domains:

- **iWildCam** — species classification, train vs test camera traps are different locations.
- **Camelyon17** — tumour / no-tumour pathology, train vs test hospitals are different.
- **RxRx1** — cell classification, train vs test experimental batches are different.
- **FMoW** — satellite imagery, train vs test are different regions or time ranges.
- **PovertyMap** — poverty regression, train vs test are different African countries.
- **GlobalWheat** — wheat-head detection across continents and seasons.
- **OGB-MolPCBA / Civil Comments / Py150 / Amazon** — non-CV but shipped in the same benchmark.

Each shift has a defined `train / id-val / id-test / val / test` split, with `id-*` being in-distribution (training-domain) and `val / test` being OOD. The OOD vs ID gap is the headline.

[WILDS library on GitHub](https://github.com/p-lambda/wilds) is the reference implementation. [Paper website](https://wilds.stanford.edu/).

### WILDS 2.0 — unlabelled OOD data

[Sagawa, Koh, Lee, Gao, Xie, Shankar, Finn, Liang, "Extending the WILDS Benchmark for Unsupervised Adaptation" (ICLR 2022 workshop, arXiv:2112.05090)](https://arxiv.org/abs/2112.05090) extended WILDS with unlabelled OOD data, enabling the domain-adaptation / test-time-training line.

### Which WILDS slices matter for which products

- **Camera-trap / medical / satellite / agricultural** products — use WILDS directly as a benchmark; it is in your distribution.
- **Driving / robotics / consumer-vision** products — use WILDS as a *portable benchmark* that measures the methodology's shift-robustness, but build the product-specific OOD slice from your own data.

The core WILDS methodology — **named, versioned, split-by-domain distribution shifts** — is the discipline to port into your product. Every production CV system should have a WILDS-style shift set: one or more named shifts (geography, time, sensor, demographic, condition) with explicit train / ID-test / OOD-test splits.

## The OOD flag — an engineering primitive

Besides the per-slice robustness report, a shipping CV system needs an **OOD flag** at inference time: a scalar the model emits indicating "this input is not from my training distribution; treat the output with reduced trust". This is a first-class model-output field, not a nice-to-have. The methodology families:

- **Max-softmax probability (MSP)** — the baseline from [Hendrycks & Gimpel, "A Baseline for Detecting Misclassified and Out-of-Distribution Examples in Neural Networks" (ICLR 2017, arXiv:1610.02136)](https://arxiv.org/abs/1610.02136). Low MSP → likely OOD. Weak but free.
- **Energy score** — [Liu, Wang, Owens, Li, "Energy-based Out-of-distribution Detection" (NeurIPS 2020, arXiv:2010.03759)](https://arxiv.org/abs/2010.03759). Stronger than MSP; free at inference.
- **Mahalanobis distance** — [Lee, Lee, Lee, Shin, "A Simple Unified Framework for Detecting Out-of-Distribution Samples and Adversarial Attacks" (NeurIPS 2018, arXiv:1807.03888)](https://arxiv.org/abs/1807.03888). Fit a Gaussian per class in a feature layer; score by Mahalanobis distance.
- **ODIN** — [Liang, Li, Srikant, "Enhancing The Reliability of Out-of-distribution Image Detection" (ICLR 2018, arXiv:1706.02690)](https://arxiv.org/abs/1706.02690). Temperature scaling + input-perturbation for OOD.
- **Virtual Logit Matching / Generalized ODIN / ReAct** — stronger methods, OpenOOD summarises.

The canonical benchmark: [**OpenOOD** (Zhang, Yang, et al., NeurIPS 2023, arXiv:2306.09301)](https://arxiv.org/abs/2306.09301); [GitHub](https://github.com/Jingkang50/OpenOOD). A unified eval harness across the methods above, across near-OOD and far-OOD splits, with the reference splits CIFAR-10 / 100 / ImageNet / TinyImageNet.

### The OOD-flag contract

An OOD flag has three fields a reviewer should see:

- **Score** — the raw scalar (max-softmax, energy, Mahalanobis, whichever).
- **Threshold** — the cut-point at which the system takes action, calibrated against a held-out OOD set to a target false-positive rate on in-distribution inputs (typically 1%).
- **Action** — what the product does when the flag fires. Options: fallback to a simpler / more conservative model, defer to a human, surface a warning to the user, log and continue.

Without the threshold + action, the score is decoration. The threshold is part of the eval contract; the action is part of the product contract.

## Applying robustness benchmarks beyond classification

The ImageNet-C / -A / -R suite is classification-flavoured. For the CV tasks this track ships:

- **Detection / segmentation** — apply the 15 corruptions to your test-set *images* (not annotations); evaluate AP / mIoU. See [Michaelis, Mitzkus, Geirhos, Rusak, Bringmann, Ecker, Bethge, Brendel, "Benchmarking Robustness in Object Detection: Autonomous Driving when Winter is Coming" (arXiv:1907.07484)](https://arxiv.org/abs/1907.07484) — "COCO-C" convention.
- **Tracking** — perturb video frames; measure HOTA. See [Zhang, Quan, Nghiem, Reed, Weibel, Mohammadian Alvarez, Tian, "A Generalized Robustness Benchmark for Multi-Object Tracking" (arXiv:2209.00188)](https://arxiv.org/abs/2209.00188) for the methodology.
- **Pose** — apply corruptions to the test imagery; measure OKS-AP / PCK.
- **3D / autonomous systems** — see [mod-110](../mod-110-perception-for-autonomous-systems/); AV-specific robustness (sensor degradation, adversarial weather) has its own benchmarks ([nuScenes-C](https://arxiv.org/abs/2205.14951), [SemanticKITTI-C](https://arxiv.org/abs/2206.04213)).
- **VLMs** — [MMVP (Tong, Liu, Wang, Fergus, LeCun, Xie, "Eyes Wide Shut? Exploring the Visual Shortcomings of Multimodal LLMs" (CVPR 2024, arXiv:2401.06209)](https://arxiv.org/abs/2401.06209)); perturbation-robustness for VLMs is an active research area.

The general recipe: freeze your test set, apply a **versioned, documented** corruption suite, report `metric_corrupted / metric_clean` per corruption × severity, then average. Call the number `metric-C` (e.g., `mAP-C`, `mIoU-C`, `HOTA-C`). Pin the corruption-library SHA.

## The robustness-report template

Every shipping CV model gets this table in the model card (chapter 08):

```markdown
### Robustness Report — detector-v4.7 on production_v3.1.0

**Clean metric:** AP = 0.457 (95% CI [0.449, 0.464])

#### Common-corruption robustness (ImageNet-C protocol on production_v3.1.0)

| Corruption | Sev 1 | Sev 2 | Sev 3 | Sev 4 | Sev 5 | avg CE | rel CE |
|---|---|---|---|---|---|---|---|
| Gaussian noise | 0.440 | 0.418 | 0.381 | 0.312 | 0.219 | 0.354 | 1.08 |
| motion blur | 0.447 | 0.431 | 0.403 | 0.351 | 0.284 | 0.383 | 1.03 |
| fog | 0.421 | 0.389 | 0.342 | 0.287 | 0.209 | 0.330 | 1.14 |
| ... | | | | | | | |
| **mCE (avg over 15)** | | | | | | | 1.07 |

#### Natural-shift robustness

| Shift | Metric | Δ vs clean |
|---|---|---|
| Different-sensor (iPhone-15 vs training Samsung) | AP = 0.398 | −0.059 |
| Different-geography (US vs training EU) | AP = 0.412 | −0.045 |
| Night slice (ID → OOD) | AP = 0.287 | −0.170 |
| ObjectNet-style unusual poses | AP = 0.352 | −0.105 |

#### OOD-flag performance

- Method: Energy score (from penultimate logits).
- Threshold: calibrated to FPR 1% on production_v3.1.0 clean set.
- TPR on `fog-severity-5`: 92%.
- TPR on `different-sensor`: 61%.
- TPR on `objectnet-style`: 57%.
- Action on flag fire: fallback to the conservative-detection recipe (lower score threshold, higher NMS).
```

Attach the reliability-diagram-like plot of "metric vs corruption severity" for each corruption — a one-glance summary of model vs baseline.

## Anti-patterns to catch in review

- **Reporting ImageNet-C mCE without the AlexNet normalisation**, so the number is not comparable to the literature.
- **Reporting only clean accuracy.** Clean accuracy does not predict OOD; the gap is model-family-dependent.
- **Reporting ImageNet-A without ImageNet-R** (or vice versa). They measure different failure modes (natural adversarial vs texture-bias).
- **Testing WILDS with the ID-val split as the OOD test** (the ID-val is in-distribution; the real OOD test is `test`).
- **OOD flag with no threshold or no action.** Score alone is not a contract.
- **Applying corruptions to the annotations** (e.g., motion-blurring a segmentation mask). Corrupt images, not labels.
- **Comparing `mAP-C` across different corruption-library versions.** Pin SHAs.
- **Reporting corruption robustness for a text-pretrained VLM with no corruption-robustness number.** VLMs have their own robustness failure modes; chapter 03 covers POPE and MMVP as the baseline.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Hendrycks & Dietterich — [ImageNet-C (ICLR 2019, arXiv:1903.12261)](https://arxiv.org/abs/1903.12261) | The canonical common-corruption benchmark | 60 min |
| Hendrycks et al. — [Natural Adversarial Examples / ImageNet-A (CVPR 2021, arXiv:1907.07174)](https://arxiv.org/abs/1907.07174) | Non-synthetic OOD stress | 45 min |
| Hendrycks et al. — [ImageNet-R / Many Faces of Robustness (ICCV 2021, arXiv:2006.16241)](https://arxiv.org/abs/2006.16241) | Style / rendition robustness | 45 min |
| Recht et al. — [Do ImageNet Classifiers Generalize to ImageNet? / ImageNet-V2 (ICML 2019, arXiv:1902.10811)](https://arxiv.org/abs/1902.10811) | The replication-shift baseline | 60 min |
| Taori et al. — [Measuring Robustness to Natural Distribution Shifts (NeurIPS 2020, arXiv:2007.00644)](https://arxiv.org/abs/2007.00644) | The ID-vs-OOD linear-gap regularity | 60 min |
| Koh et al. — [WILDS (ICML 2021, arXiv:2012.07421)](https://arxiv.org/abs/2012.07421) | Real-world distribution-shift benchmark | 90 min |
| Sagawa et al. — [WILDS 2.0 (ICLR 2022 WS, arXiv:2112.05090)](https://arxiv.org/abs/2112.05090) | Unlabelled OOD extension | 45 min |
| Michaelis et al. — [Benchmarking Robustness in Object Detection (arXiv:1907.07484)](https://arxiv.org/abs/1907.07484) | COCO-C-style detection robustness | 45 min |
| Geirhos et al. — [ImageNet-trained CNNs are biased toward texture (ICLR 2019, arXiv:1811.12231)](https://arxiv.org/abs/1811.12231) | Why ImageNet-R works | 60 min |
| Hendrycks & Gimpel — [MSP OOD baseline (ICLR 2017, arXiv:1610.02136)](https://arxiv.org/abs/1610.02136) | The OOD-flag baseline | 30 min |
| Liu et al. — [Energy-based OOD (NeurIPS 2020, arXiv:2010.03759)](https://arxiv.org/abs/2010.03759) | Energy-score OOD | 45 min |
| Zhang, Yang et al. — [OpenOOD (NeurIPS 2023, arXiv:2306.09301)](https://arxiv.org/abs/2306.09301) | Unified OOD benchmark | 60 min |
| [`robustbench`](https://github.com/RobustBench/robustbench) | Reference implementation of ImageNet-C evaluation | 60 min hands-on |
| [`imagecorruptions`](https://github.com/bethgelab/imagecorruptions) | Corruption library | 30 min hands-on |
| [WILDS GitHub](https://github.com/p-lambda/wilds) | WILDS loaders + evaluators | 2 h hands-on |
| [OpenOOD GitHub](https://github.com/Jingkang50/OpenOOD) | OOD-detection methodology | 2 h hands-on |

## Summary

- ID accuracy does not predict OOD accuracy (Taori et al.); the gap is universal, linear, and below the diagonal.
- ImageNet-C is the synthetic-corruption benchmark: 15 corruptions × 5 severities; metric is mCE (AlexNet-normalised); also relative mCE to isolate the shift from clean-accuracy improvements.
- ImageNet-A (natural adversarial) and ImageNet-R (rendition / style) are the natural-shift benchmarks; report both — they measure different failure modes.
- WILDS is the real-world distribution-shift benchmark (10 shifts with named train / ID-test / OOD-test splits); the methodology — **named, versioned shifts** — ports into every production CV system.
- Every production CV system ships with an OOD flag: a score (energy / Mahalanobis / ODIN), a threshold calibrated to 1% FPR on ID, and an explicit fallback action.
- Corruption benchmarks extend beyond classification: `mAP-C` for detection, `mIoU-C` for segmentation, `HOTA-C` for tracking.
- The shipping report is a per-corruption × severity table + a per-natural-shift table + the OOD-flag performance at the threshold.
- Next chapter: adversarial robustness — RobustBench, Foolbox, ART, NIST AI 100-2, MITRE ATLAS.
