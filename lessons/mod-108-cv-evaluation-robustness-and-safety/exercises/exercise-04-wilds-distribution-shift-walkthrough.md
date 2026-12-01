# exercise-04: WILDS Distribution-Shift Walkthrough

**Estimated effort:** 3 hours.

## Objective

Load one **WILDS** dataset end-to-end, train a baseline model (or fine-tune a pretrained backbone), evaluate on both the in-distribution test split and the out-of-distribution test split, measure the ID-vs-OOD gap, and author a distribution-shift section for the robustness report. The exercise targets chapter 05's WILDS material and gives you hands-on experience with the one benchmark family that measures **real-world** distribution shifts rather than synthetic corruptions.

The deliverable is a Python script, a results CSV, and a half-page distribution-shift section that slots into appendix B of the model card. A reviewer should see the ID-vs-OOD gap and know whether the model would survive the shift in production.

## Prerequisites

- Chapter 05 of this module.
- `wilds`, `torch`, `torchvision`, `timm` installed. The `wilds` package is the reference loader: `pip install wilds`.
- Disk space for one WILDS dataset. Pick one by storage budget:
  - **Camelyon17** — 10 GB; pathology; good small-model target.
  - **iWildCam** — 11 GB; wildlife-camera classification; strong ID-vs-OOD gap.
  - **FMoW** — 50 GB; satellite imagery; larger but well-studied.
  - **GlobalWheat** — 5 GB; agricultural object detection.
  - **RxRx1** — 8 GB; cell classification; good for a quick first-pass.
- GPU strongly recommended; a single GPU-hour is enough for a baseline on Camelyon17 or RxRx1.

## Problem statement

### Part 1 — the baseline training script (`train.py`)

Pick a WILDS dataset and train a baseline model. The `wilds` library makes this close to one-liner:

```python
from wilds import get_dataset
from wilds.common.data_loaders import get_train_loader

dataset = get_dataset(dataset="camelyon17", download=True)
train_data = dataset.get_subset("train", transform=my_transform)
train_loader = get_train_loader("standard", train_data, batch_size=64)
# Train your model on train_loader.
```

Requirements:

- **Baseline**: ERM (empirical risk minimisation, i.e., plain supervised training). WILDS also supports GroupDRO / IRM / CORAL / FixMatch; ERM is the baseline every WILDS paper reports against.
- **Model**: any reasonable choice — `densenet121` on Camelyon17 is the paper default; `resnet50` works on most others. `timm` backbones are fine.
- **Training**: 5-20 epochs is enough to show the ID-vs-OOD gap. This exercise is about **evaluation**, not training-recipe depth.
- **Seed protocol**: 2-3 seeds if feasible. Chapter 04 — the single-seed variance is often meaningful.

### Part 2 — the ID-vs-OOD evaluation

Evaluate the trained model on:

- `train` (training subset — the trivial check that training worked).
- `id_val` (in-distribution val, same domains as train).
- `id_test` (in-distribution test, same domains as train — if available for your dataset).
- `val` (OOD val, held-out domains).
- `test` (OOD test, held-out domains).

Report the task metric (accuracy / F1 / mAP depending on the dataset) on each split. The headline number is the **`id_test` vs `test` delta** — the quantified ID-vs-OOD gap.

Per-group / per-domain breakdown: WILDS provides `dataset.eval(y_pred, y_true, metadata)` that returns both the aggregate metric and the per-group breakdown (per-hospital for Camelyon17, per-camera-trap for iWildCam, per-region for FMoW). Report the full breakdown table.

Emit `wilds_results.csv` with columns `split, group, metric, n_samples, 95pct_ci_lo, 95pct_ci_hi`.

### Part 3 — bootstrap CIs

Per chapter 04: every reported number gets a bootstrap CI. For WILDS:

- Resample at the **image level** for classification tasks.
- Resample at the **domain level** for the "between-domain" generalisation view — this is the aggressive version that acknowledges domain-level variance is the dominant source. [Gulrajani & Lopez-Paz, "In Search of Lost Domain Generalization" (ICLR 2021, arXiv:2007.01434)](https://arxiv.org/abs/2007.01434) makes the case for the domain-level view.

Report both when sample sizes allow. The domain-level CI is wider; it is also the more honest number for deployment.

### Part 4 — the distribution-shift section (`shift_section.md`, half page)

Author a half-page markdown section intended for appendix B of the model card. Structure:

1. **Dataset + shift description** — one paragraph. What is the shift (e.g., Camelyon17: train hospitals 1-3, OOD hospital 5; iWildCam: train camera traps A-B-C, OOD traps D-E).
2. **Headline table** — three rows:
   | Split | Metric | N | 95% CI |
   |---|---|---|---|
   | `id_test` | 0.934 | 34k | [0.927, 0.940] |
   | `test` (OOD) | 0.712 | 20k | [0.703, 0.721] |
   | Δ | −0.222 | | [−0.232, −0.212] |
3. **Per-domain breakdown** — the WILDS-provided per-group table.
4. **Interpretation** — one paragraph. Which domain is worst? Is the gap in line with published ERM baselines (WILDS paper + leaderboard)? What is the implication for production?
5. **OOD-flag sketch** — if you had to deploy this, what would the OOD flag look like? Energy score threshold calibrated to 1% FPR on `id_val`; expected TPR on the worst OOD domain. This is a sketch, not a run — the methodology, not the number.

### Part 5 — comparison to published ERM

[Koh et al. 2021 (WILDS paper, arXiv:2012.07421)](https://arxiv.org/abs/2012.07421) reports ERM baselines per dataset. Add a one-line comparison in your report:

- "Our ERM baseline on Camelyon17: `test` accuracy = 0.712 ± 0.018. Koh et al. published ERM: 0.705 ± 0.020. In line."

If your number is wildly off, debug — model choice, augmentation, training length, or seed variance are the usual suspects.

## Requirements

1. **`train.py`** — trains the baseline; pinned seed; writes `model.pt`.
2. **`eval.py`** — runs the evaluation across splits and groups; writes `wilds_results.csv`.
3. **`wilds_results.csv`** — per-split and per-group metrics with bootstrap CIs.
4. **`shift_section.md`** — half-page markdown per Part 4.
5. **Comparison to published ERM** per Part 5.
6. **Reproducibility hooks** — pinned seeds, library SHAs, `wilds` version. Hash the trained-model weights.
7. **A note on domain-level CI** — compute at least once to show you can; report in the shift section if it is meaningfully different.

## Starter guidance

- **Start with Camelyon17 or RxRx1.** They are the smallest (training in < 1 h on one GPU) and have the clearest ID-vs-OOD gap.
- **Follow the WILDS example scripts.** [`examples/run_expt.py`](https://github.com/p-lambda/wilds/blob/main/examples/run_expt.py) has the baseline recipe; you can adapt it rather than writing from scratch.
- **Expect 5-25 percentage-point drops** from ID to OOD on most WILDS datasets with ERM. Camelyon17 ERM drops from ~95% on `id_test` to ~70% on `test` (OOD); this is normal.
- **Do not chase methods in this exercise.** GroupDRO / IRM / CORAL / FixMatch close *some* of the gap; running them is a stretch goal, not the main deliverable.
- **For bootstrap at domain level**, resample the list of OOD-domain IDs with replacement, then evaluate on each resample. This is low-N (5-10 OOD domains in Camelyon17 / iWildCam) so CIs are wide — that is the point.
- **The WILDS leaderboard** at [wilds.stanford.edu](https://wilds.stanford.edu/) has published ERM numbers per dataset; use as the comparison baseline.

## Acceptance criteria

A reviewer can:

1. Run `python train.py` and reproduce the trained model (within seed variance).
2. Run `python eval.py` and reproduce the WILDS results CSV.
3. Read `shift_section.md` and identify the ID-vs-OOD gap within 30 seconds.
4. Trace the "0.712" to a line in the CSV and the reported comparison to the WILDS paper.
5. Find the per-domain breakdown and spot the worst OOD domain.

Self-check: present the shift section to a colleague and ask "would you deploy this model?". If the answer is "yes, fine" without caveats, your interpretation section is not sharp enough — a 22-point gap is large.

## Stretch goals

- **Run GroupDRO or IRM** on the same dataset. [Sagawa, Koh, Hashimoto, Liang, "Distributionally Robust Neural Networks" (ICLR 2020, arXiv:1911.08731)](https://arxiv.org/abs/1911.08731); [Arjovsky, Bottou, Gulrajani, Lopez-Paz, "Invariant Risk Minimization" (arXiv:1907.02893)](https://arxiv.org/abs/1907.02893). Compare to ERM; measure the gap-closure vs ID-cost trade-off.
- **Run two WILDS datasets.** iWildCam has a different shift character (species distribution per camera trap) than Camelyon17 (staining distribution per hospital). Comparing the two sharpens intuition.
- **Build the OOD-flag for real.** Compute energy scores on the ID-val split and on the OOD-test split; find the threshold that gives 1% FPR on ID; report TPR on OOD. Add an ROC plot.
- **WILDS 2.0 — unsupervised adaptation.** Use the unlabelled OOD data provided by WILDS 2.0 ([Sagawa et al. 2022](https://arxiv.org/abs/2112.05090)); run a baseline adaptation (pseudo-labelling or FixMatch); report the gap-closure.
- **Compare to a stronger backbone.** Swap ResNet for DINOv2 or CLIP features; measure the ID-vs-OOD gap at the frozen-feature level. Self-supervised pretraining generally closes some of the gap. [Taori et al. 2020](https://arxiv.org/abs/2007.00644) called out backbone effects; verify empirically.
- **Shift decomposition** — for iWildCam or Camelyon17, break down the shift into "appearance-shift" (lighting / staining) vs "label-distribution shift" (different species mix / tumour prevalence per domain). Report the two components separately.
- **Pair with exercise-02** — run the ImageNet-C protocol on the WILDS test set. Robustness to synthetic corruptions is different from robustness to natural distribution shifts; a report that has both is stronger than either alone.
