# Uncertainty, Slices, and Significance

## Why this matters

A mAP number without a confidence interval is a wish. The difference between `model A = 0.432 mAP` and `model B = 0.439 mAP` is +0.7 points, which could be a real improvement, a seed-dependent fluctuation, a change in label noise on five test images, or a data-loader shuffle that touched the small-object slice. You cannot tell by staring at the two numbers; you tell by **computing the bootstrap CI on the delta and deciding whether the CI crosses zero**. This chapter is the uncertainty-reporting discipline that every metric from chapters 02 and 03 needs to be wrapped in.

The context: this is where you lean on `model-evaluation-engineer` (peer, level 30). They own the depth of statistical methodology — bootstrap variance estimators, [DeLong-style ROC comparison](https://doi.org/10.2307/2531595), scoring rules, calibration-curve theory. CV engineering **consumes that depth** and applies it to the detection / segmentation / tracking / generative / VLM surfaces. The failure pattern: CV engineering reinventing the bootstrap wheel from scratch.

## Four pieces of the uncertainty-reporting cube

1. **Point estimate** — the metric itself (mAP, PQ, HOTA, HPSv2, MMMU accuracy).
2. **Uncertainty around the point** — confidence interval, usually bootstrap-based.
3. **Slice decomposition** — the metric on every slice the product cares about.
4. **Significance of a delta** — against a baseline or between candidates.

A reportable number has all four. Let's walk each.

## The bootstrap, concretely

The classical reference is [Efron & Tibshirani, "An Introduction to the Bootstrap" (Chapman & Hall, 1993)](https://doi.org/10.1201/9780429246593). For evaluation of CV models, the standard recipe:

```python
import numpy as np
rng = np.random.default_rng(0)

def bootstrap_metric(samples, metric_fn, n_boot=1000, ci=0.95):
    """
    samples: list of per-sample eval records (e.g., per-image TP/FP/FN or per-image mAP contribution).
    metric_fn: function mapping a resampled list -> scalar metric.
    """
    point = metric_fn(samples)
    boot_estimates = np.empty(n_boot)
    n = len(samples)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)                 # resample with replacement
        boot_estimates[b] = metric_fn([samples[i] for i in idx])
    lo = np.quantile(boot_estimates, (1 - ci) / 2)
    hi = np.quantile(boot_estimates, 1 - (1 - ci) / 2)
    return point, (lo, hi), boot_estimates
```

Three practical notes:

- **Resample at the right unit.** For detection, resample images, not detections (per-image resampling preserves within-image dependence). For video tracking, resample tracks or clips, not frames. For VLM eval, resample questions. **Resampling at the wrong unit inflates the CI; it does not fix it.**
- **Resample under the matching procedure.** In detection the `(TP, FP, FN)` labels depend on the whole set of detections per image; the bootstrap must re-run the matching per bootstrap sample. [`pycocotools`](https://github.com/cocodataset/cocoapi) does not do this natively — you need to call `COCOeval` per bootstrap resample. [`torchmetrics.detection.MeanAveragePrecision`](https://lightning.ai/docs/torchmetrics/stable/detection/mean_average_precision.html) in bootstrap mode is the saner path.
- **`n_boot=1000`** is the usual floor; `n_boot=10000` if you need tight CIs on close deltas.

For VLM / classification eval where per-sample metrics are additive, the bootstrap is an easy post-hoc wrapper — resample the per-sample correctness array and average. For detection / seg / tracking it is a full re-eval per resample, and is correspondingly expensive. Design the evaluator to be fast in the inner loop.

### Bias-corrected and accelerated (BCa) bootstrap

Plain percentile bootstrap can have miscoverage at low sample sizes. [BCa bootstrap (Efron, 1987)](https://doi.org/10.1080/01621459.1987.10478410) corrects for median bias and acceleration. [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) with `method="BCa"` is the reference implementation. Use BCa when the sample size is small (hundreds, not thousands) and the metric is skewed.

### Paired bootstrap for model-vs-model deltas

For comparing two models on the same test set, bootstrap the **per-sample delta**, not the two metrics independently. The per-sample delta has lower variance (both models see the same resample), so the CI on the delta is tighter.

```python
def bootstrap_delta(samples_A, samples_B, metric_fn, n_boot=1000):
    assert len(samples_A) == len(samples_B)
    n = len(samples_A)
    point_delta = metric_fn(samples_A) - metric_fn(samples_B)
    boot = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        A_resampled = [samples_A[i] for i in idx]
        B_resampled = [samples_B[i] for i in idx]
        boot[b] = metric_fn(A_resampled) - metric_fn(B_resampled)
    return point_delta, np.quantile(boot, [0.025, 0.975])
```

If the CI on the delta crosses zero, the improvement is not significant at the 95% level. `p_value = 2 * min(mean(boot >= 0), mean(boot <= 0))` is the two-sided bootstrap p.

## Significance testing beyond the bootstrap

### McNemar's test — paired binary outcomes

For VLM yes/no accuracy, image-classification correctness, hallucination-vs-not-hallucination — any paired binary outcome — [McNemar's test](https://en.wikipedia.org/wiki/McNemar%27s_test) is the right significance test. [`statsmodels.stats.contingency_tables.mcnemar`](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html) is the reference.

### Wilcoxon signed-rank — paired continuous metrics

For per-sample continuous metrics (per-image IoU, per-prompt HPSv2), use the [Wilcoxon signed-rank test](https://en.wikipedia.org/wiki/Wilcoxon_signed-rank_test). Nonparametric; does not assume Gaussian.

### DeLong — paired AUROC

For ROC-AUC comparison on a binary task: [DeLong, DeLong, Clarke-Pepe, "Comparing the Areas Under Two or More Correlated Receiver Operating Characteristic Curves" (Biometrics 1988)](https://doi.org/10.2307/2531595). Still the standard. [`roc_comparison` (yandexdataschool)](https://github.com/yandexdataschool/roc_comparison) is a Python reference.

### Multiple-testing correction

When you report many slices, you're running many tests. Use a multiple-testing correction — [Benjamini-Hochberg FDR control](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) is the standard. [`statsmodels.stats.multitest.multipletests`](https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html) is the reference. Without correction, with 20 slices and an α=0.05 test, you expect one false positive by chance.

## Slice reporting as a first-class artefact

Slices are the versioned, named subsets you evaluate on. They are defined in [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md) as part of the dataset-version artefact; this chapter uses them as the reporting cube.

### The slice reporting template

```markdown
### Slice Report: detector-v4.7 vs detector-v4.6 on production_v3.1.0

| Slice | N (images) | AP (v4.7) | 95% CI | Δ vs v4.6 | 95% CI on Δ | p-value |
|---|---|---|---|---|---|---|
| all | 12 450 | 0.457 | [0.449, 0.464] | +0.012 | [+0.006, +0.018] | <0.001 |
| day | 9 820 | 0.491 | [0.483, 0.500] | +0.010 | [+0.003, +0.016] | 0.002 |
| night | 1 890 | 0.348 | [0.325, 0.372] | +0.023 | [+0.008, +0.038] | 0.004 |
| rain | 740 | 0.287 | [0.252, 0.323] | −0.019 | [−0.047, +0.008] | 0.14 |
| small_objects | 4 320 | 0.189 | [0.179, 0.199] | +0.021 | [+0.014, +0.029] | <0.001 |
| pedestrian_occluded | 1 240 | 0.213 | [0.195, 0.232] | −0.008 | [−0.022, +0.006] | 0.25 |
```

The thing a reviewer reads off this table: v4.7 is better overall and on day / night / small-objects, flat-ish on pedestrian_occluded, and **regresses on rain** — but the rain regression's CI overlaps zero, so it is not significant at p=0.05. The decision: ship v4.7, flag the rain regression as a watch item, drive active learning (chapter 03 of [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)) toward rain to shore up the next iteration.

Without the CIs, "rain down 1.9 points" would read as a shipping blocker. With the CIs, you know it is a noise-level observation that has a direction worth watching.

### The slice set to require

Every CV eval ships against this baseline slice set, in addition to task-specific slices:

- **`all`** — the full test set.
- **Class-level** — one slice per class (for classification / detection / segmentation).
- **Scale** — small / medium / large (for detection / seg / 3D).
- **Scene / condition** — day / night / rain / snow / fog / glare / sun (for driving / outdoor), lit / dim / dark (for indoor).
- **Demographic** — chapter 07 pins this; required for any task where humans appear.
- **Hardware** — sensor model, resolution class (e.g., 2MP vs 8MP), colour space.
- **Geography** — if your product has geo variance (ADAS, retail, surveillance).
- **In-distribution vs OOD** — chapter 05 pins the OOD-detection trigger.
- **Rare / common / frequent** — LVIS-style for long-tail detection / classification.

Slice sets are versioned with the dataset ([mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) chapter 06); the eval contract pins "which slice definitions at which version". A new slice is a minor-version bump on the dataset; a redefined slice is a major bump.

## Calibration — the orthogonal axis

Accuracy answers "is the model right?" Calibration answers "when the model says it is 90% confident, is it right 90% of the time?" The two are independent.

### ECE — Expected Calibration Error

[Guo, Pleiss, Sun, Weinberger, "On Calibration of Modern Neural Networks" (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599) defines ECE: bin predictions by confidence, compute `|accuracy_in_bin − mean_confidence_in_bin|`, weighted by bin size, then average. Low ECE = well-calibrated.

```python
def ece(confidences, correct, n_bins=15):
    """
    confidences: (N,) array of predicted probabilities.
    correct: (N,) array of 0/1 correctness.
    """
    bin_edges = np.linspace(0, 1, n_bins + 1)
    ece_val = 0.0
    for i in range(n_bins):
        in_bin = (confidences >= bin_edges[i]) & (confidences < bin_edges[i + 1])
        if in_bin.sum() == 0:
            continue
        acc = correct[in_bin].mean()
        conf = confidences[in_bin].mean()
        ece_val += (in_bin.sum() / len(confidences)) * abs(acc - conf)
    return ece_val
```

Gotchas:

- **Bin count matters.** 10, 15, 20 bins are common; report the choice.
- **Adaptive vs equal-width bins.** [Nixon, Dusenberry, Zhang, Jerfel, Tran, "Measuring Calibration in Deep Learning" (CVPRW 2019, arXiv:1904.01685)](https://arxiv.org/abs/1904.01685) prefers adaptive bins (equal-count, not equal-width) — reports the number more robustly.
- **Top-label vs class-wise.** `top_label_ECE` (calibration of the predicted class) is the usual report; class-wise ECE (one per class, averaged) catches calibration failures hidden by one dominant class.
- **For object detection, calibration lives on confidence vs localisation-conditional recall**, not on class probabilities. See [Küppers, Kronenberger, Shantia, Haselhoff, "Multivariate Confidence Calibration for Object Detection" (CVPRW 2020, arXiv:2004.13278)](https://arxiv.org/abs/2004.13278) and [D-ECE in the `netcal` library](https://github.com/EFS-OpenSource/calibration-framework).

### Reliability diagrams

The visual companion of ECE. Plot accuracy vs confidence per bin; the diagonal is perfect calibration. Deviation above the diagonal is under-confidence; below is over-confidence (the modern-deep-net failure mode). Attach reliability diagrams to the model card (chapter 08).

### Recalibration — temperature scaling

[Guo et al. (ICML 2017)](https://arxiv.org/abs/1706.04599) showed that **temperature scaling** — dividing logits by a learned scalar `T` before softmax, fit on a held-out validation set by minimising NLL — fixes most of the modern-net calibration failure at near-zero compute cost. A post-hoc one-parameter fix. Report ECE pre- and post-temperature; a well-calibrated model does not need it.

### The Brier score and other proper scoring rules

[Brier, "Verification of Forecasts Expressed in Terms of Probability" (1950)](https://doi.org/10.1175/1520-0493(1950)078%3C0001:VOFEIT%3E2.0.CO;2) — the squared-error scoring rule. Lower is better. Decomposes into reliability (calibration) + resolution (sharpness) + uncertainty.

[Log-loss / negative log-likelihood](https://en.wikipedia.org/wiki/Cross_entropy) — the other standard proper scoring rule. Both are **proper** — rewarded by honest probabilities; a model that reports `p=1` and is wrong gets destroyed.

Report both when calibration matters; proper scoring rules are the formal statement of "well-calibrated probabilities are useful".

## Variance sources — seed, data-order, and the "N=1 eval" trap

A single training run gives a single eval number. That number has variance across:

- **Random seed** — model initialisation, data-loader order, augmentation stochasticity.
- **Data split** — the train/val/test assignment.
- **Hyperparameter noise** — within-schedule stochasticity of optimisers.

The variance is often larger than the headline deltas. [Bouthillier, Laurent, Vincent, "Unreproducible Research is Reproducible" (ICML 2019)](https://proceedings.mlr.press/v97/bouthillier19a.html) and [Jordan, "Calibrated Chaos" (ICML 2024 workshop, arXiv:2402.01522)](https://arxiv.org/abs/2402.01522) document that seed-level variance on CIFAR / ImageNet is often > 0.5 top-1 accuracy. Every shipping-eval pipeline should either:

- **Run `N ≥ 3` seeds** and report mean ± std, or
- **Explicitly document that only one seed was run** and the delta exceeds the project's historical seed-level variance.

For large-model training where N=3 seeds is prohibitive, document the single-seed variance on a small-scale model as the proxy. [Dodge, Gururangan, Card, Schwartz, Smith, "Show Your Work" (EMNLP 2019, arXiv:1909.03004)](https://arxiv.org/abs/1909.03004) is the canonical reference for the N-vs-performance budget trade-off.

## The ML Reproducibility Checklist

Every eval report should answer the [NeurIPS ML Reproducibility Checklist (Pineau et al.)](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf) questions about evaluation:

- Number of runs / seeds, variance source.
- Statistical significance of reported differences.
- A description of central tendency (mean, median) and variation (std, IQR, CI).
- The exact command / script / config to reproduce.
- The hardware and software environment.

For CV specifically, add:

- **Dataset version pin** (`production_v3.1.0`) — [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).
- **Slice-definitions version** (`slices_v1.2.0`).
- **Metric library SHA** (`pycocotools==2.0.7`, `clean-fid==0.1.35`, `TrackEval@<commit>`).
- **Evaluator config** — IoU thresholds, score thresholds, max detections, matching strategy.

## Anti-patterns to catch in review

- **"N=1" seed with a < 1-point delta claimed as a win.** Run seeds or acknowledge the noise floor.
- **Bootstrap on the wrong resample unit** (e.g., resampling detections, not images).
- **Bootstrap percentile that ignores BCa at small N.**
- **No significance test on a close delta.** Compute McNemar / Wilcoxon / bootstrap-delta.
- **Multiple slices reported without multiple-testing correction.** Apply Benjamini-Hochberg.
- **ECE on 10 equal-width bins with class imbalance hiding the problem.** Use adaptive binning or class-wise ECE.
- **Metric library version floating.** Pin every library SHA in the eval report.
- **Comparing a bootstrap CI to "±1 standard deviation"**. CIs and SDs are different; report whichever you compute, say which.
- **Treating "p < 0.05" as "important".** Clinical significance ≠ statistical significance. A 0.1-point improvement with p < 0.001 may be irrelevant to the product.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Efron & Tibshirani — [An Introduction to the Bootstrap (Chapman & Hall, 1993)](https://doi.org/10.1201/9780429246593) | The bootstrap, canonical | 4 h (book) |
| Efron — [BCa Bootstrap (JASA 1987)](https://doi.org/10.1080/01621459.1987.10478410) | Bias-corrected bootstrap | 60 min |
| DeLong, DeLong, Clarke-Pepe — [Comparing ROC Curves (Biometrics 1988)](https://doi.org/10.2307/2531595) | AUROC significance | 45 min |
| Benjamini & Hochberg — [Controlling the FDR (JRSS-B 1995)](https://doi.org/10.1111/j.2517-6161.1995.tb02031.x) | Multiple testing correction | 45 min |
| Guo et al. — [On Calibration of Modern Neural Networks (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599) | ECE, reliability diagrams, temperature scaling | 60 min |
| Nixon et al. — [Measuring Calibration in Deep Learning (CVPRW 2019, arXiv:1904.01685)](https://arxiv.org/abs/1904.01685) | Adaptive-binning ECE | 30 min |
| Küppers et al. — [Multivariate Calibration for Object Detection (CVPRW 2020, arXiv:2004.13278)](https://arxiv.org/abs/2004.13278) | Detection-specific D-ECE | 45 min |
| Bouthillier, Laurent, Vincent — [Unreproducible Research is Reproducible (ICML 2019)](https://proceedings.mlr.press/v97/bouthillier19a.html) | Seed-level variance | 45 min |
| Dodge et al. — [Show Your Work (EMNLP 2019, arXiv:1909.03004)](https://arxiv.org/abs/1909.03004) | N-seeds-vs-performance budget | 45 min |
| Pineau et al. — [ML Reproducibility Checklist (NeurIPS)](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf) | What a reviewer should demand | 20 min |
| [`scipy.stats.bootstrap`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html) | Reference bootstrap implementation | 30 min hands-on |
| [`statsmodels.stats`](https://www.statsmodels.org/stable/stats.html) | McNemar, multiple testing, inter-rater | 30 min hands-on |
| [`netcal`](https://github.com/EFS-OpenSource/calibration-framework) | Calibration framework with D-ECE | 60 min hands-on |

## Summary

- Every reported metric gets a bootstrap CI; `n_boot ≥ 1000`, BCa at small N, paired resampling for model-vs-model deltas.
- Resample at the right unit (image for detection, track for MOT, question for VLM); re-run matching per resample for detection / seg.
- Significance tests: McNemar for paired binary, Wilcoxon signed-rank for paired continuous, DeLong for paired AUROC, bootstrap-delta otherwise. Apply Benjamini-Hochberg FDR when reporting many slices.
- The slice reporting template is a table: slice × metric × CI × Δ × Δ-CI × p. Every shipping eval uses it.
- Calibration is an orthogonal axis: report ECE (adaptive-bin), reliability diagram, Brier / log-loss; apply temperature scaling if post-hoc calibration is needed.
- Variance sources: seed, data split, hyperparam noise. Run N ≥ 3 seeds or document the noise floor.
- Pin metric-library SHAs, dataset version, slice-definition version, evaluator config.
- `model-evaluation-engineer` (peer, level 30) owns the methodology depth; CV engineering consumes and applies it.
- Next chapter: corruption and distribution-shift robustness — ImageNet-C / -A / -R, WILDS.
