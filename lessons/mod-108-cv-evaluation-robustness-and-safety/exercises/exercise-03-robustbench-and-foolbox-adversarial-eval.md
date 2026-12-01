# exercise-03: RobustBench and Foolbox Adversarial Evaluation

**Estimated effort:** 3 hours.

## Objective

Run the **RobustBench-style adversarial evaluation** against a classifier using the **Foolbox** and **Adversarial Robustness Toolbox (ART)** attack engines, author a NIST-AI-100-2-grounded threat model, and ship a one-page adversarial-robustness report. The exercise targets chapter 06 end-to-end: the threat taxonomy, the attack library, the benchmark methodology, the defence posture.

The deliverable is a Python script that runs the attacks, a one-page threat-model document, and the adversarial-robustness report that goes into appendix C of the model card. A reviewer should read all three and know **(a)** what adversary the model is defended against, **(b)** what adversary it is not, and **(c)** the measured robustness number against each attack.

## Prerequisites

- Chapter 06 of this module.
- A **model to evaluate**. Options:
  - Non-adversarially-trained baseline: `timm`'s `resnet50.a1_in1k` — expect to be badly broken; that is the point.
  - Adversarially-trained for reference: any model from the [RobustBench model zoo](https://github.com/RobustBench/robustbench) (e.g., `Engstrom2019Robustness`, `Debenedetti2022Light_XCiT-S12`, `Wang2023Better_WRN-28-10`).
- A **test set** — CIFAR-10 val or ImageNet val subset (100-1000 images is fine for the classroom setting).
- `foolbox`, `adversarial-robustness-toolbox` (`art`), and optionally `autoattack` installed.
- GPU strongly recommended; adversarial attacks are iterative.

## Problem statement

### Part 1 — the threat model (`threat_model.md`, ≤ 1 page)

Before writing any code, write the one-page threat model. Structure:

1. **Scope** — what is the model, where is it deployed, who are the users.
2. **Adversary** — script kiddie / motivated individual / well-resourced / nation-state. Capabilities: black-box / gray-box / white-box. Resources: query budget, compute.
3. **Attacker goal** — targeted misclassification? Untargeted degradation? Membership inference? Model extraction?
4. **Attack budget** — explicit. For evasion, choose an `L_p` norm (`L_∞` is the default on vision) and an `ε`. Common choices: `L_∞ ≤ 8/255` on CIFAR; `L_∞ ≤ 4/255` on ImageNet. Justify from the product context.
5. **NIST AI 100-2 families in scope** — evasion only, or also poisoning / privacy / abuse? Cite the section numbers.
6. **MITRE ATLAS techniques in scope** — reference by ATLAS ID.
7. **Out-of-scope** — equally explicit. "Physical-world patches are not evaluated because the product is API-only." "Poisoning is out-of-scope because training-data pipeline is access-controlled."
8. **Red-team handoff** — who runs the live attacks on production, when, and what report is expected.

### Part 2 — the attack script (`attack.py`)

Run four attacks against the model:

1. **FGSM baseline** — one-step, ε from the threat model. Use `foolbox.attacks.FGSM`.
2. **PGD** — 20 steps, random start, ε from the threat model. Use `foolbox.attacks.LinfPGD`.
3. **AutoAttack** — the standardised attack ensemble. Use either the [`autoattack` reference implementation](https://github.com/fra31/auto-attack) or ART's wrapper. Run at the same ε.
4. **A black-box attack** — `foolbox.attacks.LinfSquareAttack` or ART's `SquareAttack`, with a 5000-query budget.

Record, for each attack × ε:

- Clean accuracy.
- Robust accuracy.
- Mean perturbation `L_∞` norm (should be `≤ ε`; verify).
- Attack success rate (`1 − robust_acc`).
- Wall-clock per 1000 images.

Emit a CSV (`attack_results.csv`) and a markdown table.

### Part 3 — the adversarial-robustness report (`adv_report.md`)

Author the report (≤ 1 page):

1. **Portfolio summary** — model + SHA, test set + size, library versions (`foolbox`, `art`, `autoattack`).
2. **Threat model reference** — one-line summary + link to `threat_model.md`.
3. **Attack table** — Clean / FGSM / PGD / AutoAttack / Square, all at the same `ε`.
4. **Attack-success-vs-ε curve** — for PGD (the controllable attack), sweep `ε ∈ {1/255, 2/255, 4/255, 8/255, 16/255}` and plot robust-accuracy vs ε. Save as `robust_vs_eps.png`.
5. **Baseline comparison** — alongside your model, run AutoAttack against one RobustBench-published model at the same ε. The delta tells you what defence is reachable.
6. **Defence posture** — what defences are in production, what defences are not, what the acceptance rationale is.
7. **Known gaps** — the attacks you did not run, and why. Physical-world, patch, adaptive-to-defence, transfer-from-surrogate, poisoning, privacy.

### Part 4 — an ART add-on

Bolt on one ART-specific capability that Foolbox does not cover:

- **Option A: Membership-inference baseline** — use `art.attacks.inference.membership_inference.MembershipInferenceBlackBox` to measure membership-inference vulnerability against your model's training set. Report the AUROC.
- **Option B: Backdoor-trigger test** — use `art.attacks.poisoning.BadNetsTrojanAttack` to inject a 5×5 trigger into 1% of a reserved training subset, retrain a small model, and show that the trigger activates the target class. Demonstrates the poisoning threat on a toy scale.

Document which you chose and why.

## Requirements

1. **`threat_model.md`** — one page, all 8 sections above. Explicit NIST AI 100-2 + MITRE ATLAS references.
2. **`attack.py`** — runs the four attacks; reproducible with pinned seeds + pinned library SHAs.
3. **`attack_results.csv`** — one row per attack × ε, with the columns above.
4. **`adv_report.md`** — one-page report.
5. **`robust_vs_eps.png`** — the PGD ε-sweep plot.
6. **One ART add-on** per Part 4.
7. **Explicit verification** that attack perturbations are within the ε ball. Compute `np.max(np.abs(x_adv - x_clean))` per batch and assert it is `≤ ε + 1e-5`. If it is not, the attack is cheating (projection bug).
8. **A section in the report naming the adaptive-attack question** — if your model has any defence (even just "we JPEG-recompress inputs"), note that the AutoAttack result is a lower bound on true robustness, not a guarantee. Cite [Tramèr et al., "On Adaptive Attacks" (arXiv:2002.08347)](https://arxiv.org/abs/2002.08347).

## Starter guidance

- **Start non-adversarial.** Run the attacks against a plain `resnet50.a1_in1k`. Expect to see robust accuracy drop to 1-10% at `ε = 4/255`. This is normal and informative — it is the baseline for the gain from adversarial training.
- **Then run against a RobustBench model.** Pick one like `Engstrom2019Robustness`. Expect robust accuracy in the 35-55% range on CIFAR-10 at `ε = 8/255`. The delta is the robustness budget adversarial training buys.
- **Preprocessing alignment is crucial.** Foolbox's `PyTorchModel(bounds=(0,1), preprocessing={"mean": ..., "std": ..., "axis": -3})` is the common gotcha; if the mean / std / axis is wrong, the attack will fail silently (adversarial examples that don't fool the model).
- **Verify by sanity check.** After an attack, look at the images. If the adversarial image looks identical to the clean one and the prediction changed — attack worked. If the image is visibly distorted and the prediction did not change — attack did not work (or the model is robust on that example).
- **Keep AutoAttack bounded.** The full AutoAttack (APGD-CE + APGD-DLR + FAB + Square) takes 30 minutes on 1000 CIFAR images on an A100. Run it on a subset first.
- **For the ART add-on**, start from the ART tutorials: [`get_started_fgsm.ipynb`](https://github.com/Trusted-AI/adversarial-robustness-toolbox/blob/main/notebooks/get_started_fgsm.ipynb), [`mia_blackbox_demo.ipynb`](https://github.com/Trusted-AI/adversarial-robustness-toolbox/tree/main/notebooks). The library has worked examples for both options.
- **The threat model is harder than the code.** Spend 30 minutes on `threat_model.md` before you touch `attack.py`.

## Acceptance criteria

A reviewer can:

1. Read `threat_model.md` and identify the adversary, budget, in-scope and out-of-scope attack families, and NIST AI 100-2 / MITRE ATLAS references within 5 minutes.
2. Run `python attack.py` and reproduce `attack_results.csv`.
3. Read `adv_report.md` and identify the AutoAttack-at-ε robustness number and the gap vs the RobustBench baseline.
4. Trace the "4/255" value in the results to a line in `threat_model.md`.
5. See the ε-sweep plot and read off the ε at which robust accuracy crosses 50%.
6. Find the ART add-on result (membership-inference AUROC or backdoor trigger success rate).

Self-check: if a colleague asked "why is your model not adversarially trained?", you should be able to cite the specific trade-off from the threat model (compute budget, accepted residual risk) in one sentence. If you cannot, the threat model is incomplete.

## Stretch goals

- **Adversarial training as a defence** — train a small model with PGD-adversarial training ([Madry et al. 2018 recipe](https://arxiv.org/abs/1706.06083)); re-run the attack sweep; measure the clean-accuracy loss and robust-accuracy gain.
- **Randomised smoothing** — wrap your model with a Gaussian-smoothing defence ([Cohen et al. 2019](https://arxiv.org/abs/1902.02918)); compute certified radii; report at `r = 0.1, 0.25, 0.5`.
- **Patch attack** — use `foolbox` or `art`'s `AdversarialPatchPyTorch` to train a square sticker that fools the model when applied to any image. Attach the resulting patch; note it could not be used against any real system — this is for eval only.
- **Transfer attack** — attack a surrogate model (e.g., `resnet18`), take the adversarial examples, and run them against your target model (`resnet50`). Measure transferability. High transferability means the adversary does not need model access — only a similar surrogate.
- **Detection-model attack** — DAG attack ([Xie et al. 2017](https://arxiv.org/abs/1703.08603)) against a YOLO / Faster R-CNN model. Extend your threat model + report to the detection task.
- **Red-team report format** — reshape the `adv_report.md` into a red-team-style findings doc, with severity ratings and reproduction steps per finding. Compare the two formats; note which audience each serves.
- **NIST AI 100-2 cross-walk** — for each attack you ran, cite the specific NIST AI 100-2 section (e.g., "AutoAttack at L∞=4/255 ↔ §5.1 untargeted-evasion, white-box"). Attach as an appendix.
- **ATLAS Navigator layer** — use the [ATLAS Navigator](https://mitre-atlas.github.io/atlas-navigator/) to build a heat map of which techniques this exercise covered vs did not. Save as a JSON layer.
