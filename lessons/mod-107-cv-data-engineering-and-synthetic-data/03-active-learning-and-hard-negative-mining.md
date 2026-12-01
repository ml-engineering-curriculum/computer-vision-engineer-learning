# Active Learning — BALD, CORESET, Learning Loss, and Hard-Negative Mining

## Why this matters

Given a fixed labelling budget, active learning (AL) selects the examples most worth labelling next. The claim is not academic. [Sorscher, Geirhos, Shekhar, Ganguli, Morcos, "Beyond neural scaling laws: beating power law scaling via data pruning" (NeurIPS 2022, arXiv:2206.14486)](https://arxiv.org/abs/2206.14486) showed that with the right subset-selection strategy, loss can decrease *exponentially* in training-set size rather than as a power law — a scaling-law-level win driven entirely by which examples enter training. [Birodkar, Mobahi, Bengio, "Semantic Redundancies in Image Classification Datasets" (arXiv:1901.11409)](https://arxiv.org/abs/1901.11409) found that 10% of ImageNet can be deleted with no accuracy loss, and the deletions can be selected automatically.

The upshot: a labelling programme without an AL loop is a labelling programme that pays for images you already know how to classify. This chapter builds the shipping AL loop — acquisition strategies (uncertainty / diversity / loss-prediction), hard-negative mining as a special case, and the feedback into the labelling queue.

The classic reference is [Settles, "Active Learning Literature Survey" (University of Wisconsin tech report, 2009)](https://minds.wisconsin.edu/handle/1793/60660). For deep-learning-era AL, the three clusters of methods below are the ones you will actually ship.

## The AL loop as a system

```
unlabelled pool  ──┐
                   ▼
   acquisition function (uncertainty / diversity / loss-pred)
                   │
                   ▼
   top-K items ──> labelling queue (chapter 02 platform)
                   │
                   ▼
   newly labelled ──> training set
                   │
                   ▼
            retrain or fine-tune model
                   │
                   ▼
   run inference on pool ──> back to acquisition function
```

The loop runs on a cadence — weekly or biweekly at steady state, more often during cold-start / new-class rollouts. The acquisition function is the engineering decision; the rest is plumbing (owned by `ai-infra-ml-platform`).

Terminology to standardise on:
- **Pool** — the unlabelled dataset you're selecting from.
- **Query batch** — the top-K items selected each round.
- **Budget** — total labelling spend across all rounds.
- **Acquisition function** — the scoring function over the pool.

Three families of acquisition functions matter at engineer depth: **uncertainty-based**, **diversity-based**, and **loss-prediction**. Serious programmes combine them.

## Family 1 — Uncertainty-based acquisition

Label the items the model is most unsure about. Operationalising "unsure" has a few canonical forms.

### Entropy and margin (the baselines)

For a softmax-output model with probabilities `p = (p_1, ..., p_C)`:

- **Entropy**: `H(p) = − Σ_i p_i log p_i`. Pick items with highest entropy. Dead simple; a strong baseline.
- **Least confident**: `1 − max_i p_i`. Pick items where the top class is weakest.
- **Margin**: `p_{(1)} − p_{(2)}`. Pick items where the gap between top-1 and top-2 is smallest.

Rule of thumb: entropy works best for multi-class; margin works best when you care about decision-boundary accuracy; least-confident is rarely the right default. All three are O(C) per item and cost nothing on top of inference.

### MC-Dropout and BALD — the Bayesian move

Softmax probabilities are poorly calibrated on their own ([Guo, Pleiss, Sun, Weinberger, "On Calibration of Modern Neural Networks", ICML 2017, arXiv:1706.04599](https://arxiv.org/abs/1706.04599)). **Epistemic uncertainty** — the model's uncertainty about its own parameters — is the honest signal. Entropy conflates epistemic and aleatoric uncertainty; BALD separates them.

**Monte Carlo Dropout** ([Gal, Ghahramani, "Dropout as a Bayesian Approximation", ICML 2016, arXiv:1506.02142](https://arxiv.org/abs/1506.02142)) is the cheap way to approximate Bayesian inference: leave dropout *on* at inference time, run `T` stochastic forward passes, and treat the `T` outputs as samples from the model posterior.

**BALD** — Bayesian Active Learning by Disagreement ([Houlsby, Huszár, Ghahramani, Lengyel, "Bayesian Active Learning for Classification and Preference Learning" (arXiv:1112.5745, 2011)](https://arxiv.org/abs/1112.5745); shipped in deep learning by [Gal, Islam, Ghahramani, "Deep Bayesian Active Learning with Image Data", ICML 2017, arXiv:1703.02910](https://arxiv.org/abs/1703.02910)) picks items that maximise:

```
BALD(x) = H(E_θ[p(y|x,θ)]) − E_θ[H(p(y|x,θ))]
        = "mean prediction's entropy" − "mean of predictions' entropies"
```

The first term is high when the *average* prediction is uncertain. The second term is high when the *individual* predictions are each uncertain (i.e., always-uncertain → aleatoric). BALD picks items where the *disagreement across sampled models* is high — pure epistemic uncertainty. That is exactly what you want to label.

Minimal PyTorch sketch:

```python
import torch, torch.nn.functional as F

@torch.no_grad()
def bald_scores(model, x, n_samples=20):
    # Model must have dropout layers; enable dropout at inference.
    model.train()  # dropout on, batchnorm handled per-model
    probs = torch.stack([F.softmax(model(x), -1) for _ in range(n_samples)], 0)  # (T, N, C)
    mean_probs = probs.mean(0)                                                    # (N, C)
    entropy_of_mean = -(mean_probs * mean_probs.clamp_min(1e-12).log()).sum(-1)  # (N,)
    mean_of_entropy = -(probs * probs.clamp_min(1e-12).log()).sum(-1).mean(0)    # (N,)
    return entropy_of_mean - mean_of_entropy                                      # (N,)
```

The cost is `T × ` forward-pass cost per item; `T = 10..25` is enough for stable ranking.

Alternative epistemic-uncertainty sources that don't require dropout: **deep ensembles** ([Lakshminarayanan, Pritzel, Blundell, "Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles", NeurIPS 2017, arXiv:1612.01474](https://arxiv.org/abs/1612.01474)), **MC-batchnorm** ([Teye, Azizpour, Smith, "Bayesian Uncertainty Estimation for Batch Normalized Deep Networks", ICML 2018, arXiv:1802.06455](https://arxiv.org/abs/1802.06455)), **last-layer SNGP** ([Liu et al., "Simple and Principled Uncertainty Estimation with Deterministic Deep Learning via Distance Awareness", NeurIPS 2020, arXiv:2006.10108](https://arxiv.org/abs/2006.10108)). Ensembles are the strongest but N× expensive; SNGP is the modern production choice if you can bake it into the model head.

### BatchBALD — don't pick K near-duplicates

BALD scores each item independently. Naively taking the top-K leaves you with a batch of near-duplicates — K images of the same ambiguous object class, all equally informative *individually* but jointly adding little new signal. **BatchBALD** ([Kirsch, van Amersfoort, Gal, "BatchBALD: Efficient and Diverse Batch Acquisition for Deep Bayesian Active Learning", NeurIPS 2019, arXiv:1906.08158](https://arxiv.org/abs/1906.08158)) fixes this: it picks the batch that jointly maximises mutual information with the model posterior, greedily. Open-source implementation: [`batchbald_redux`](https://github.com/BlackHC/batchbald_redux).

Rule of thumb: BatchBALD matters once `K > ~16`. For small query batches BALD's top-K is fine.

## Family 2 — Diversity-based acquisition (CORESET, k-means-diverse)

Uncertainty alone biases toward redundant batches. Diversity-based methods pick a representative subset of the pool, under the assumption that labels spread evenly across feature space generalise better.

### CORESET — the geometric cover

[Sener, Savarese, "Active Learning for Convolutional Neural Networks: A Core-Set Approach" (ICLR 2018, arXiv:1708.00489)](https://arxiv.org/abs/1708.00489). Reformulate AL as **k-center**: given the already-labelled set `L` and pool `P`, pick the set `S ⊂ P` of size `K` that minimises the maximum distance from any pool point to the nearest labelled or selected point. Formally:

```
S* = argmin_S  max_{x ∈ P}  min_{y ∈ L ∪ S}  d(x, y)
```

This is NP-hard; the standard greedy k-center algorithm is a 2-approximation and runs in `O(K · |P|)` with a kd-tree:

```python
def kcenter_greedy(unlabelled_feats, labelled_feats, k):
    # Distances from each unlabelled point to its nearest labelled point
    min_dist = pairwise_min_dist(unlabelled_feats, labelled_feats)  # (N,)
    chosen = []
    for _ in range(k):
        idx = int(min_dist.argmax())
        chosen.append(idx)
        new_dist = pairwise_dist(unlabelled_feats, unlabelled_feats[idx:idx+1]).squeeze(-1)
        min_dist = torch.minimum(min_dist, new_dist)
    return chosen
```

CORESET on **features from the model's penultimate layer** is the standard. Pretrained encoders (CLIP, DINOv2) also work and let you decouple AL from training cadence. For large pools, use [FAISS](https://github.com/facebookresearch/faiss) for the nearest-neighbour queries.

### k-means-diverse and BADGE

**k-means-diverse**: run k-means with `K` centroids on pool features, label the pool point nearest each centroid. Cheaper than k-center but can collapse when clusters are very unequal in size.

**BADGE** — Batch Active Learning by Diverse Gradient Embeddings ([Ash, Zhang, Krishnamurthy, Langford, Agarwal, "Deep Batch Active Learning by Diverse, Uncertain Gradient Lower Bounds", ICLR 2020, arXiv:1906.03671](https://arxiv.org/abs/1906.03671)). Combines uncertainty and diversity: embed each pool point as its gradient of the last-layer loss w.r.t. the hypothetical label, then run k-means++ on those gradient embeddings. The gradient magnitude captures uncertainty; the k-means++ sampling ensures diversity. BADGE is competitive with CORESET and simpler to combine with existing training loops. Open-source: [reference implementation in `baal`](https://github.com/baal-org/baal).

### Rules of thumb for diversity

- CORESET on CLIP / DINOv2 features is the strongest cold-start strategy (when you have very little labelled data and uncertainty signals are unreliable).
- Once you have enough labels to train a non-trivial model, **BADGE or uncertainty + CORESET-filter** usually beats pure CORESET.
- Diversity alone is weak on long-tailed data — a geometric cover of a heavy-tailed distribution still spends budget on the common body of the distribution, not the tail. Combine with uncertainty.

## Family 3 — Loss-prediction (Learning Loss)

[Yoo, Kweon, "Learning Loss for Active Learning" (CVPR 2019, arXiv:1905.03677)](https://arxiv.org/abs/1905.03677). Attach a small auxiliary head to the model that predicts the **training loss** of each input. At AL time, items with highest predicted loss are the ones the model is expected to be wrong about — label those.

Why it's worth knowing: it's **task-agnostic** (works for detection, segmentation, depth — anything with a loss, not just classification), **cheap** (one small head), and **shippable** (train the loss-prediction head jointly with the task head using a simple margin-ranking loss). The ranking loss (rather than regressing the loss value directly) is the design detail that makes it work — see section 3.2 of the paper.

Caveat: loss-prediction tends to over-select hard outliers. Combine with diversity (CORESET or BADGE-style sampling from the top-ranked set) in production.

## Hard-negative mining — AL for detection, in disguise

For classifiers, "hard negative" and "high-uncertainty negative" are roughly the same thing. For **object detectors** the concept is older and sharper.

An object detector proposes many regions per image; only a small fraction contain objects. The "negatives" (background regions) overwhelm the positives in count. Hard-negative mining is the practice of training on the **highest-scoring negatives** — the regions the model mistakenly scored as foreground — rather than random negatives.

### The history

- **Dalal & Triggs HOG** ([CVPR 2005](https://lear.inrialpes.fr/people/triggs/pubs/Dalal-cvpr05.pdf)) — hard-negative mining was a named step from the start of pedestrian detection.
- **Felzenszwalb, Girshick, McAllester, Ramanan — DPM** (PAMI 2010) — latent-SVM with hard-negative mining.
- **Girshick — R-CNN** ([CVPR 2014, arXiv:1311.2524](https://arxiv.org/abs/1311.2524)) — bootstrapped hard negatives as a training step.
- **Shrivastava, Gupta, Girshick — OHEM** ([CVPR 2016, arXiv:1604.03540](https://arxiv.org/abs/1604.03540)) — Online Hard Example Mining; integrate the mining into every training step.
- **Lin et al. — Focal Loss (RetinaNet)** ([ICCV 2017, arXiv:1708.02002](https://arxiv.org/abs/1708.02002)) — reparameterise the loss so easy examples contribute less, making explicit hard-negative mining unnecessary. The dominant modern move.

Focal loss replaces most **training-time** hard-negative mining in modern detectors. But **active-learning-time** hard-negative mining is still a strong signal: run inference on the unlabelled pool, find images with high-scoring false positives (either per your current model's score or by anomaly detection against labelled image statistics), and send them to the labelling queue. The modern name for this is sometimes "disagreement-based mining" or "high-loss mining" when you have ground-truth; in the AL pool you have no labels, so you use the model's uncertainty / confidence as the proxy.

### Shipping-level implementation

Run detection inference on the unlabelled pool. For each image:

- Count **high-confidence boxes with low agreement across TTA** (test-time augmentation — flip, scale, crop). Where TTA predictions disagree, the model is unstable.
- Count **high-confidence boxes with no anchor cluster** (isolated, likely false positive) vs. clustered.
- Compute **feature-space distance** between predicted box crops and known-class cluster centroids. Outliers are candidates for new classes or edge-of-distribution instances.

The image score is a weighted combination. Send the top-K to labelling.

For segmentation and instance tasks, [Sinha, Ebrahimi, Darrell, "Variational Adversarial Active Learning" (ICCV 2019, arXiv:1904.00370)](https://arxiv.org/abs/1904.00370) and the `VAAL` family are reasonable; most production teams use detector-style disagreement mining adapted to the task.

## Calibration — the audit your AL loop needs

Active learning that selects on softmax uncertainty is only trustworthy if the uncertainty is calibrated. [Guo et al., "On Calibration of Modern Neural Networks" (ICML 2017)](https://arxiv.org/abs/1706.04599) is the canonical reference. The practice:

- Reserve a small **calibration set** (1-5k labelled examples).
- Compute the **Expected Calibration Error (ECE)** on it, binned by predicted confidence.
- Fit **temperature scaling** on the calibration set: a single scalar `T` that divides logits before softmax. Minimises ECE without changing predictions. [Code example in the Guo paper's repo](https://github.com/gpleiss/temperature_scaling).
- Re-audit ECE after every retraining round. Model weights drift; calibration drifts with them.

For detection, the equivalent audit is: for each confidence bucket, check that the fraction of detections at that confidence that are correct matches the bucket's midpoint. [Küppers, Kronenberger, Shantia, Haselhoff, "Multivariate Confidence Calibration for Object Detection" (CVPR Workshops 2020, arXiv:2004.13278)](https://arxiv.org/abs/2004.13278) is a reasonable reference. Uncalibrated AL will over-weight whichever class the model is systematically overconfident on.

## The shipping libraries

- [`modAL`](https://github.com/modAL-python/modAL) — scikit-learn-shaped Python AL library. Easy to prototype, less maintained; good for notebooks.
- [`baal`](https://github.com/baal-org/baal) — Bayesian Active Learning Library, ElementAI-origin. Supports BALD, BatchBALD, MC-dropout, Deep Ensembles. PyTorch-first. The production-friendlier choice.
- [`activelearning` in `ignite`](https://pytorch.org/ignite/) — reference AL training loops.
- [FiftyOne's AL plugin / `fiftyone-brain`](https://docs.voxel51.com/user_guide/brain.html#active-learning) — integrates AL acquisition with the FiftyOne dataset/analysis platform you'll use in chapter 06. Strong for CV-specific tasks.

## Rules of thumb for a production AL programme

- **Cold start**: start with CORESET on CLIP / DINOv2 features. You have no model yet, so uncertainty is noise. Diversity is all you've got.
- **Mid-regime**: switch to BADGE or BALD-with-BatchBALD once you have a model whose uncertainty is calibrated (check ECE ≤ 5%).
- **Long-tail / rare-class rollout**: pure diversity under-samples the tail. Augment with **class-conditional uncertainty mining** — explicitly look for low-confidence predictions of the rare class, even if overall uncertainty is average.
- **Query-batch size**: 100-500 is a good default. Smaller batches give better per-label efficiency but more retraining overhead; larger batches amortise retraining but hit diminishing returns on diversity.
- **Round cadence**: biweekly at steady state. The retraining round, the labelling round, and the eval round should be on the same cadence.
- **Measure the AL lift**. Keep a random-sampling baseline running on 10-20% of the labelling budget. Report `model(AL-only data) vs. model(random-only data)` at matched label counts, on the same slice-defined eval. If AL is not beating random by 5-15% of labels at matched performance, you have a bug or your signal is miscalibrated.
- **Store the acquisition scores**. Every item labelled has a score that caused it to be labelled. Store that score alongside the label. It's your audit trail when the AL loop is challenged.

## Where this hands off

- **The `ai-infra-ml-platform` peer** owns the pipeline that runs the inference-over-pool step, scores items, and pushes top-K to the labelling queue. CV engineering authors the contract: what feature embedding to use, what acquisition function, what K, what cadence.
- **The labelling programme** (chapter 02) is the consumer. The AL loop produces a queue; the labelling programme processes it.
- **The dataset-analysis tool** (chapter 06, FiftyOne) is the inspection surface. "Show me the items that scored highest on the Nov-14 acquisition round" is a FiftyOne query.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Settles — [Active Learning Literature Survey (UWisc 2009)](https://minds.wisconsin.edu/handle/1793/60660) | The landscape before deep AL | 60 min |
| Gal, Islam, Ghahramani — [Deep Bayesian Active Learning (ICML 2017, arXiv:1703.02910)](https://arxiv.org/abs/1703.02910) | MC-dropout + BALD in deep learning | 60 min |
| Kirsch, van Amersfoort, Gal — [BatchBALD (NeurIPS 2019, arXiv:1906.08158)](https://arxiv.org/abs/1906.08158) | The diversity-aware batch fix | 45 min |
| Sener, Savarese — [CORESET (ICLR 2018, arXiv:1708.00489)](https://arxiv.org/abs/1708.00489) | Geometric diversity | 60 min |
| Ash et al. — [BADGE (ICLR 2020, arXiv:1906.03671)](https://arxiv.org/abs/1906.03671) | Combined uncertainty + diversity | 60 min |
| Yoo, Kweon — [Learning Loss (CVPR 2019, arXiv:1905.03677)](https://arxiv.org/abs/1905.03677) | Task-agnostic loss-prediction AL | 45 min |
| Shrivastava et al. — [OHEM (CVPR 2016, arXiv:1604.03540)](https://arxiv.org/abs/1604.03540) | Hard-negative mining baseline | 30 min |
| Lin et al. — [Focal Loss / RetinaNet (ICCV 2017, arXiv:1708.02002)](https://arxiv.org/abs/1708.02002) | Why training-time HNM has faded | 45 min |
| Guo et al. — [On Calibration (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599) | The calibration audit AL needs | 45 min |
| Sorscher et al. — [Beyond Scaling Laws (NeurIPS 2022, arXiv:2206.14486)](https://arxiv.org/abs/2206.14486) | AL / pruning as a scaling-law-level win | 90 min |

## Summary

- Active learning chooses which unlabelled examples to label next, given a fixed budget. Done well, it beats random labelling at matched performance by a meaningful margin.
- Three method families: **uncertainty** (entropy, BALD, BatchBALD), **diversity** (CORESET, k-means-diverse, BADGE), **loss-prediction** (Learning Loss). Production systems combine them.
- **BALD** separates epistemic from aleatoric uncertainty via MC-dropout or ensembles; it's the right default once your model is calibrated.
- **CORESET** picks a geometric cover of the pool; strong at cold start. **BADGE** combines the two cleanly.
- **Hard-negative mining** is active learning for detectors, from the DPM era; focal loss replaces most training-time HNM but AL-time HNM is still a strong signal.
- **Calibration** audits (ECE + temperature scaling) are non-optional; uncalibrated uncertainty makes AL biased.
- Shipping libraries: `baal`, `modAL`, `fiftyone-brain`. Ship via `ai-infra-ml-platform`'s pipeline; CV engineering authors the contract.
- Always keep a **random-sampling baseline** running on 10-20% of budget so you can measure AL lift honestly.
- Next chapter: augmentation — the signal multiplier that sits between the labelled dataset and the training loop.
