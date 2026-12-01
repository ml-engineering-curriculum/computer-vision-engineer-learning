# exercise-02: Active Learning Loop with BALD and CORESET

**Estimated effort:** 3 hours.

## Objective

Build a working **active-learning loop** on a small image-classification dataset that exercises both an **uncertainty-based** acquisition function (BALD via MC-dropout) and a **diversity-based** one (CORESET / k-center-greedy), measures the AL lift against a random-sampling baseline, and audits calibration at each round.

The target is the chapter-03 engineering skills: implementing the acquisition functions, running the loop at cadence, and reporting the lift *honestly*. You should finish with a notebook or small codebase that produces a labelled curve of `accuracy vs. # labels` for three arms: `random`, `BALD`, and `CORESET`.

## Prerequisites

- Chapter 03 of this module (active learning).
- `torch`, `torchvision`, `numpy`, `matplotlib`, `scikit-learn`, `tqdm`. Optional: [`baal`](https://github.com/baal-org/baal), [`faiss-cpu`](https://github.com/facebookresearch/faiss).
- A GPU is helpful but not required. CIFAR-10 at this scale fits on CPU.

## Problem statement

Use **CIFAR-10** (via `torchvision.datasets.CIFAR10`) as the dataset. The setup:

- **Initial labelled set**: 1000 images, stratified across classes (100 per class).
- **Pool**: the remaining 49 000 training images, treated as unlabelled.
- **Test set**: the full 10 000 CIFAR-10 test images.
- **Model**: a small CNN with dropout in the classifier head (e.g., a ResNet-18 with `Dropout(0.25)` after the penultimate linear, or a simple VGG-like net). Must have dropout so MC-dropout is meaningful.
- **Rounds**: 10 AL rounds. Per round, select `K = 500` new items from the pool, add them to the labelled set, retrain from scratch (fixed seed, fixed epochs) on the updated labelled set, and measure test accuracy.

### Part 1 — Random-sampling baseline

Implement a baseline loop where `K = 500` items are sampled uniformly at random from the pool each round. Run for 10 rounds. Record `accuracy vs. # labels`.

This is the honest comparison. Every AL method must beat it to be worth deploying.

### Part 2 — BALD via MC-dropout

Implement BALD (chapter 03's formula):

```
BALD(x) = H(E_θ[p(y|x,θ)]) − E_θ[H(p(y|x,θ))]
```

Where the expectation is approximated by `T` MC-dropout forward passes with `model.train()` at inference time. Use `T = 20`.

Per round:

1. Score every pool item with BALD.
2. Pick the top `K = 500` items.
3. Add to labelled set, retrain from scratch, measure test accuracy.

Record `accuracy vs. # labels`. Compare to the random baseline.

### Part 3 — CORESET (k-center-greedy)

Implement the greedy k-center algorithm from [Sener & Savarese 2018](https://arxiv.org/abs/1708.00489):

```
def kcenter_greedy(unlabelled_feats, labelled_feats, k):
    # distances from each unlabelled to its nearest labelled
    min_dist = pairwise_min_dist(unlabelled_feats, labelled_feats)
    chosen = []
    for _ in range(k):
        idx = int(min_dist.argmax())
        chosen.append(idx)
        new_dist = pairwise_dist(unlabelled_feats, unlabelled_feats[idx:idx+1]).squeeze(-1)
        min_dist = torch.minimum(min_dist, new_dist)
    return chosen
```

Use features from the **penultimate layer of the current model**. Alternative: use CLIP / DINOv2 embeddings (pretrained, stable across rounds) — if you do this, say so in the writeup.

Per round:

1. Compute features on all labelled + pool items.
2. Run k-center-greedy to pick `K = 500` items whose features are far from the labelled set.
3. Add to labelled set, retrain from scratch, measure test accuracy.

### Part 4 — Calibration audit

After every round, compute **Expected Calibration Error (ECE)** on the test set, binned into 15 confidence bins:

```python
def ece(probs, labels, n_bins=15):
    conf, pred = probs.max(dim=1)
    correct = (pred == labels).float()
    bin_edges = torch.linspace(0, 1, n_bins + 1)
    total = 0.0
    for b in range(n_bins):
        in_bin = (conf >= bin_edges[b]) & (conf < bin_edges[b + 1])
        if in_bin.sum() == 0:
            continue
        bin_acc = correct[in_bin].mean()
        bin_conf = conf[in_bin].mean()
        total += (in_bin.float().mean() * (bin_conf - bin_acc).abs()).item()
    return total
```

Plot ECE vs. # labels for all three arms on a shared axis. If BALD's ECE is systematically higher than random, flag that — it means BALD is picking items the model is miscalibrated-overconfident about, and the acquisition signal is biased.

### Part 5 — Writeup (`report.md`, ≤ 2 pages)

Report:

1. The `accuracy vs. # labels` curves for all three arms.
2. The `ECE vs. # labels` curves for all three arms.
3. The **AL lift** at the final round: `(BALD_acc − random_acc) / random_acc` and `(CORESET_acc − random_acc) / random_acc`, with a 95% bootstrap CI (resample test-set predictions 1000 times).
4. A paragraph on what you observed. Was BALD or CORESET stronger? Did either method's ECE drift noticeably? What class(es) dominate the AL-selected set?
5. A paragraph on what you would ship for a production system — your pick between BALD / CORESET / a hybrid, and why.

## Requirements

1. **Reproducible training.** Fixed seed; fixed epochs per round; fixed hyperparameters. Retraining from scratch each round keeps the comparison clean.
2. **Three arms must share the same initial 1000-image labelled set** and the same test set.
3. **Record per-round selections** — save a `selections_round_K.json` with the chosen indices. You should be able to inspect which classes were picked.
4. **MC-dropout must enable dropout at inference time** (`model.train()` or an explicit `Dropout(p).forward` with `self.training=True`). A common bug is calling `.eval()` and getting deterministic outputs.
5. **ECE is on the test set, not the pool.** Pool items are unlabelled; you can't compute ECE on them.
6. **Report a bootstrap CI** on the final accuracy delta.

## Starter guidance

- A ResNet-18 with `nn.Dropout(0.25)` after the penultimate pooling layer works fine. Train for ~20-30 epochs per round at CIFAR-10 scale.
- Pre-compute pool features **once per round** (post-training), not per candidate — saves 500× work.
- For CORESET on penultimate features, L2-normalise the features first so distances are comparable across classes.
- The AL lift at round 10 should be *modest* for CIFAR-10 — this is a well-explored benchmark; typical AL lift in the published literature at these settings is 2-5% absolute accuracy. If you see 20%, check for a leak.
- Watch for **class imbalance in BALD selections**. BALD will often over-sample one or two classes that the model is persistently uncertain about. The bootstrap CI will highlight whether this is noise or real.
- The [`baal` library](https://github.com/baal-org/baal) has reference implementations of MC-dropout and BALD. Legal to use as a reference; the point of the exercise is to understand the mechanism, not reimplement it from scratch (though reimplementing is a stretch goal).

## Acceptance criteria

A reviewer can:

1. Run the notebook / script top-to-bottom and reproduce the three curves.
2. See, from the plots, whether BALD and CORESET beat random at matched label counts.
3. Read the bootstrap-CI number for the final-round AL lift. If the CI crosses zero, the exercise correctly reports that the lift is not statistically significant.
4. See the ECE-vs-labels plot and flag any arm whose calibration is degrading.
5. Read the one-paragraph production recommendation and understand the pick.

Self-check: in two sentences, explain *why* BALD without BatchBALD can select a batch of near-duplicate uncertain items, and what symptom you would see in your selections log if that were happening. If you cannot, re-read chapter 03's "BatchBALD" section.

## Stretch goals

- **BatchBALD** — implement [BatchBALD (Kirsch et al. 2019)](https://arxiv.org/abs/1906.08158) and compare to plain BALD at `K = 500`. Expect the per-label efficiency to improve, especially at large `K`.
- **BADGE** — implement [BADGE (Ash et al. 2020)](https://arxiv.org/abs/1906.03671) (gradient-embedding k-means++). Compare to BALD and CORESET. BADGE often wins when both axes matter.
- **Loss-prediction head** — implement [Learning Loss (Yoo & Kweon 2019)](https://arxiv.org/abs/1905.03677) with a small auxiliary head trained in parallel. Compare to the others; note how it ranks CIFAR-10 items.
- **Imbalanced CIFAR-10** — artificially downsample 3 classes to 10× fewer examples in the pool. Re-run all arms. Watch whether BALD / CORESET find the rare classes faster than random — this is the AL-for-long-tail argument from chapter 03.
- **Temperature scaling** — fit a temperature parameter on a held-out calibration set after each round; re-plot ECE after temperature scaling. Should drop dramatically.
- **Hard-negative mining layer** — after each round of BALD selection, run TTA (horizontal flip) on the top items and keep only those where predictions differed. This is a cheap hard-negative-mining augmentation from chapter 03.
- **Port to a detection task** — rerun the AL loop with [YOLOv8n from Ultralytics](https://docs.ultralytics.com/) on [Pascal VOC](http://host.robots.ox.ac.uk/pascal/VOC/) or [COCO](https://cocodataset.org/). Use per-image mean-prediction-entropy as the acquisition; note how the ranking differs from classification.
