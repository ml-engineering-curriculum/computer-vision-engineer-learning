# Adversarial Robustness — RobustBench, Foolbox, ART, NIST AI 100-2, MITRE ATLAS

## Why this matters

Natural distribution shift is the *passive* robustness story: the world is harder than the training set. Adversarial robustness is the *active* story: someone is trying to break the model. The two are different failure modes, both must be measured, and the measurement discipline is different.

The industry evidence that adversarial examples are a production concern, not a research curiosity: [Eykholt, Evtimov, Fernandes, Li, Rahmati, Xiao, Prakash, Kohno, Song, "Robust Physical-World Attacks on Deep Learning Visual Classification" (CVPR 2018, arXiv:1707.08945)](https://arxiv.org/abs/1707.08945) — physical-world stickers on stop signs; [Kurakin, Goodfellow, Bengio, "Adversarial Examples in the Physical World" (ICLR 2017 workshop, arXiv:1607.02533)](https://arxiv.org/abs/1607.02533) — printed-and-photographed adversarial examples; [Thys, Van Ranst, Goedemé, "Fooling automated surveillance cameras: adversarial patches to attack person detection" (CVPRW 2019, arXiv:1904.08653)](https://arxiv.org/abs/1904.08653) — patch attacks on person detectors. The attack surface is real, the defenders have limited budget, and the staff-altitude move is to have a threat model, a known baseline, and a measured defence posture — not to pretend the attacks are hypothetical.

This chapter walks the four load-bearing surfaces:

1. **The threat taxonomy** — NIST AI 100-2 and MITRE ATLAS.
2. **The attack library** — the attacks you run to benchmark your defence.
3. **The benchmark** — RobustBench and its methodology.
4. **The tooling** — Foolbox, Adversarial Robustness Toolbox (ART), CleverHans, TorchAttacks.

## The threat taxonomy — NIST AI 100-2 and MITRE ATLAS

### NIST AI 100-2 (2024)

[NIST AI 100-2e2023 — Adversarial Machine Learning: A Taxonomy and Terminology of Attacks and Mitigations (2024)](https://doi.org/10.6028/NIST.AI.100-2e2023) is the US federal government's canonical adversarial-ML taxonomy. Reading the document end-to-end is the hour that reorients your thinking from "adversarial examples" to "the four attack families, each with their own defence economics".

The top-level taxonomy:

- **Evasion attacks** — the attacker crafts an input that the deployed model mis-classifies. White-box (attacker has the model), gray-box (attacker has query access), black-box (attacker observes outputs). Image-classification FGSM / PGD / AutoAttack live here.
- **Poisoning attacks** — the attacker corrupts the training data or training process. Availability-poisoning (degrade overall accuracy), targeted-poisoning (plant a specific error), backdoor / trojan (plant a trigger-activated behaviour). [BadNets (Gu, Dolan-Gavitt, Garg, arXiv:1708.06733)](https://arxiv.org/abs/1708.06733) is the reference.
- **Privacy attacks** — the attacker extracts training-data information from the model. Membership inference, attribute inference, model extraction, model inversion. [Shokri, Stronati, Song, Shmatikov, "Membership Inference Attacks" (S&P 2017, arXiv:1610.05820)](https://arxiv.org/abs/1610.05820).
- **Abuse attacks** (new in the 2024 edition) — the attacker uses the model for a purpose the designer did not intend. Jailbreak, prompt injection, misalignment exploitation. More relevant for LLM / VLM; generalises to CV in chapter-07-flavour fairness-bypass contexts.

For each family: attacker's goal, attacker's knowledge, attacker's capability, and the defender's countermeasures. The taxonomy is dense; the **right use for a CV eval report** is to pick the attack families your threat model includes, cite the specific NIST AI 100-2 section, and run the corresponding attacks.

### MITRE ATLAS

[MITRE ATLAS — Adversarial Threat Landscape for Artificial-Intelligence Systems](https://atlas.mitre.org/). Modeled on MITRE ATT&CK; a matrix of attacker **tactics** × **techniques** against ML systems, backed by real-world case studies.

Tactics include Reconnaissance, Resource Development, Initial Access, ML Model Access, Execution, Persistence, Defense Evasion, Discovery, Collection, ML Attack Staging, Exfiltration, Impact. Each has 5-20 named techniques; each technique has mitigations and procedure examples.

Load-bearing use: ATLAS gives you a **catalogue** to red-team against. For every production CV system, work through the ATLAS matrix as part of the threat model — not all techniques apply, but the ones that do should be measured, and the "untested" techniques should be explicitly scoped out. The [ATLAS Navigator](https://mitre-atlas.github.io/atlas-navigator/) is the interactive version.

### How the threat model maps to your eval

The threat model is a one-page document in the model card (chapter 08) answering:

1. **Who is the adversary?** Script kiddie, motivated individual, well-resourced criminal, nation-state. The budget and sophistication differ by orders of magnitude.
2. **What does the adversary have access to?**
   - Model weights (white-box)?
   - Model queries (black-box via API)?
   - Input or output channels only?
3. **What is the adversary's goal?** Degrade overall accuracy, cause a specific misclassification, extract training data, bypass a fairness audit?
4. **What is the attack budget?** `L_∞ ≤ 8/255`, `L_2 ≤ 1.0`, one physical sticker, N queries per minute, a poisoned fraction of training data.
5. **Which NIST AI 100-2 families are in scope?** Evasion, poisoning, privacy, abuse.
6. **Which ATLAS tactics / techniques are in scope?** Reference by ATLAS ID.
7. **What is out of scope?** Equally explicit. "We do not evaluate against adaptive attacks" is a scope statement; so is "we do not model physical-world stickers".

Without the threat model, every adversarial robustness number is hanging in air — attacker capability drives attack strength, which drives the number.

## The attack library

### Evasion — the gradient-based baseline

- **FGSM — Fast Gradient Sign Method** — [Goodfellow, Shlens, Szegedy, "Explaining and Harnessing Adversarial Examples" (ICLR 2015, arXiv:1412.6572)](https://arxiv.org/abs/1412.6572). One-step: `x' = x + ε · sign(∇_x L(x, y))`. The baseline; fast, weak, often overestimates defence strength.
- **PGD — Projected Gradient Descent** — [Madry, Makelov, Schmidt, Tsipras, Vladu, "Towards Deep Learning Models Resistant to Adversarial Attacks" (ICLR 2018, arXiv:1706.06083)](https://arxiv.org/abs/1706.06083). Iterative FGSM with random start and projection onto the `L_p` ball. The standard evasion baseline.
- **C&W — Carlini-Wagner** — [Carlini, Wagner, "Towards Evaluating the Robustness of Neural Networks" (S&P 2017, arXiv:1608.04644)](https://arxiv.org/abs/1608.04644). Optimisation-based, usually strongest at finding minimum-perturbation adversarial examples.
- **AutoAttack** — [Croce, Hein, "Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks" (ICML 2020, arXiv:2003.01690)](https://arxiv.org/abs/2003.01690). An *ensemble* of four attacks (APGD-CE, APGD-DLR, FAB, Square) run in sequence. **Use this as the primary evasion-attack benchmark.** It is parameter-free, strong, and the RobustBench standard.

### Evasion — the black-box family

- **Square Attack** — [Andriushchenko, Croce, Flammarion, Hein, "Square Attack: a query-efficient black-box adversarial attack via random search" (ECCV 2020, arXiv:1912.00049)](https://arxiv.org/abs/1912.00049). Score-based black-box; part of AutoAttack.
- **NES** — Natural Evolution Strategies; [Ilyas, Engstrom, Athalye, Lin, "Black-box Adversarial Attacks with Limited Queries and Information" (ICML 2018, arXiv:1804.08598)](https://arxiv.org/abs/1804.08598).
- **Boundary attack** — [Brendel, Rauber, Bethge, "Decision-Based Adversarial Attacks" (ICLR 2018, arXiv:1712.04248)](https://arxiv.org/abs/1712.04248). Decision-based; only observes top-1.
- **Transfer attacks** — train a surrogate model, attack it, hope the attack transfers.

### Evasion — patch and physical-world

- **Adversarial patches** — [Brown, Mané, Roy, Abadi, Gilmer, "Adversarial Patch" (NeurIPS 2017 WS, arXiv:1712.09665)](https://arxiv.org/abs/1712.09665). A localised patch that the attacker prints and sticks on an object.
- **Physical attacks on detectors / sign recognition** — Eykholt et al. 2018 (sign stickers), Thys et al. 2019 (person-detection patches), [Zhao, Tian, Grosse, Lu, Papernot, "Seeing isn't Believing: Towards More Robust Adversarial Attack Against Real World Object Detectors" (CCS 2019)](https://doi.org/10.1145/3319535.3354259).
- **Expectation over Transformations (EOT)** — [Athalye, Engstrom, Ilyas, Kwok, "Synthesizing Robust Adversarial Examples" (ICML 2018, arXiv:1707.07397)](https://arxiv.org/abs/1707.07397). The technique for making adversarial examples robust to camera transformations (used in physical-world patch attacks).

### Poisoning and backdoors

- **BadNets** — [Gu, Dolan-Gavitt, Garg (arXiv:1708.06733)](https://arxiv.org/abs/1708.06733). Trigger-based backdoor: a small visual pattern in the input activates a target class.
- **Clean-label backdoors** — [Turner, Tsipras, Madry, "Label-Consistent Backdoor Attacks" (arXiv:1912.02771)](https://arxiv.org/abs/1912.02771). The poisoned training data has correct labels, so defence by label inspection fails.
- **Data-poisoning for availability** — [Shafahi, Huang, Najibi, Suciu, Studer, Dumitras, Goldstein, "Poison Frogs" (NeurIPS 2018, arXiv:1804.00792)](https://arxiv.org/abs/1804.00792). Targeted poisoning that fools transfer-learning-based classifiers.

Poisoning evaluation is about training-set hygiene (see [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/) chapter 02 on labelling-platform security, chapter 06 on dataset versioning) and detection tools ([Neural Cleanse (Wang et al., S&P 2019)](https://doi.org/10.1109/SP.2019.00031), [STRIP (Gao et al., ACSAC 2019, arXiv:1902.06531)](https://arxiv.org/abs/1902.06531)).

### Privacy — membership inference, model extraction, inversion

- **Membership inference** — [Shokri et al. (S&P 2017)](https://arxiv.org/abs/1610.05820). Can an attacker tell if a specific example was in the training set?
- **Model extraction** — [Tramèr, Zhang, Juels, Reiter, Ristenpart, "Stealing Machine Learning Models via Prediction APIs" (USENIX Sec 2016, arXiv:1609.02943)](https://arxiv.org/abs/1609.02943). Can an attacker clone the model via its API?
- **Model inversion** — [Fredrikson, Jha, Ristenpart, "Model Inversion Attacks" (CCS 2015)](https://doi.org/10.1145/2810103.2813677). Can an attacker reconstruct training inputs from the model?
- **Gradient-leakage attacks** — [Zhu, Liu, Han, "Deep Leakage from Gradients" (NeurIPS 2019, arXiv:1906.08935)](https://arxiv.org/abs/1906.08935) — in federated-learning settings.

## The attack-engine libraries

### Foolbox

[Foolbox (Rauber, Brendel, Bethge, SciPy 2017)](https://github.com/bethgelab/foolbox); [Rauber, Zimmermann, Bethge, Brendel, "Foolbox Native" (JOSS 2020)](https://joss.theoj.org/papers/10.21105/joss.02607). A clean, framework-agnostic (PyTorch / TensorFlow / JAX via EagerPy) adversarial-attack library. Models wrap in a `foolbox.Model` interface; attacks are classes; the API is tight.

```python
import foolbox as fb
model = fb.PyTorchModel(pytorch_model, bounds=(0, 1), preprocessing={"mean": ..., "std": ...})
attack = fb.attacks.LinfPGD()
raw_advs, clipped_advs, success = attack(model, images, labels, epsilons=[0.03, 0.06])
```

Attacks covered: FGSM, PGD (L_inf / L_2 / L_1), Carlini-Wagner, DeepFool, Boundary, HopSkipJump, Spatial, DeepFool, EAD, Decoupled Direction and Norm, Virtual Adversarial, and many more.

### ART — Adversarial Robustness Toolbox

[ART (IBM Research; now Linux Foundation AI & Data)](https://github.com/Trusted-AI/adversarial-robustness-toolbox); [Nicolae et al., "Adversarial Robustness Toolbox v1.0.0" (arXiv:1807.01069)](https://arxiv.org/abs/1807.01069). Broader scope than Foolbox: not just evasion, but **poisoning, extraction, inference, and defences** — all in one library. If your threat model includes poisoning / backdoors / membership-inference, ART is the right choice.

Covered attacks and defences:

- **Evasion**: FGSM, PGD, C&W, Boundary, HopSkipJump, Square, AutoAttack, Shadow Attack, Wasserstein, patch, laser, adversarial textures.
- **Poisoning**: BadNets, Clean-Label, Feature Collision (Poison Frogs), Hidden Trigger.
- **Extraction**: Copycat CNN, KnockoffNets, Functionally Equivalent Extraction.
- **Inference**: Membership Inference (black-box / white-box), Attribute Inference, Model Inversion.
- **Defences**: adversarial training (PGD, FastAT, TRADES), input preprocessing (JPEG, bit-depth, feature squeezing), detectors (Binary Input Detector, Fast Generalized Subset Scan), certified defences (randomized smoothing).

ART is the right choice for a comprehensive evaluation; Foolbox is the right choice for a focused, clean evasion attack suite. Use both — they complement each other, and running both is a cross-check on your threat-model coverage.

### CleverHans and TorchAttacks

- [**CleverHans** (McDaniel, Papernot, Goodfellow, Fawzi, Patel, et al., arXiv:1610.00768)](https://arxiv.org/abs/1610.00768); [GitHub](https://github.com/cleverhans-lab/cleverhans). The original adversarial-ML library; TensorFlow-rooted, PyTorch support added later. Historical reference; most teams now use Foolbox or ART.
- [**TorchAttacks** (Kim, arXiv:2010.01950)](https://arxiv.org/abs/2010.01950); [GitHub](https://github.com/Harry24k/adversarial-attacks-pytorch). PyTorch-native; clean API; good for when you want an attack baked into a PyTorch training loop.
- [**AutoAttack** (reference implementation)](https://github.com/fra31/auto-attack). Standalone; the authoritative AutoAttack code.

## The benchmark — RobustBench

[RobustBench (Croce, Andriushchenko, Sehwag, Debenedetti, Flammarion, Chiang, Mittal, Hein, "RobustBench: a standardized adversarial robustness benchmark" (NeurIPS 2021 Datasets & Benchmarks, arXiv:2010.09670)](https://arxiv.org/abs/2010.09670); [website + leaderboards](https://robustbench.github.io/); [GitHub](https://github.com/RobustBench/robustbench).

RobustBench is the standardised benchmark for **classifier** adversarial robustness. The three competition tracks:

- **CIFAR-10 / CIFAR-100 — L_∞ at ε = 8/255**.
- **CIFAR-10 — L_2 at ε = 0.5**.
- **ImageNet — L_∞ at ε = 4/255**.

Also a **common-corruption** track (ImageNet-C / CIFAR-C) — robustness to natural perturbations.

### The RobustBench methodology (what to copy for your own benchmark)

1. **Fixed attack suite** — AutoAttack as the primary attack; parameter-free, strong, standardised.
2. **Fixed ε and norm** — stated up-front; attacks that cross the ball are invalid.
3. **Fixed test set** — the standard 10 000 CIFAR-10 / ImageNet val images.
4. **No adaptive attacks required by default** — AutoAttack is designed to be a strong-but-standardised baseline; adaptive attacks are an open research question.
5. **Reproducible model zoo** — RobustBench's `robustbench.load_model(...)` fetches the author-published weights; you can run AutoAttack against them from a notebook.
6. **Clean-accuracy and robust-accuracy on the same leaderboard** — robustness is not free; the trade-off is visible.

The gotchas of the RobustBench methodology:

- **Only classification.** Detection / segmentation / tracking / generative / VLM do not have an equivalent standardised benchmark; the community is working on it ([RobustBench extensions](https://robustbench.github.io/)). For detection, [Michaelis et al. 2019 — COCO-C](https://arxiv.org/abs/1907.07484) and ad-hoc PGD-on-detector extensions are the state of the art.
- **L_p threat models are a convenience, not the real adversary.** Real attackers do not care about `L_∞ ≤ 8/255`; they care about physical patches, print-and-photograph, EOT. RobustBench's L_p numbers are a *proxy* for defence strength, not a measurement of real-world resilience.
- **Adaptive attacks matter.** [Tramèr, Carlini, Brendel, Madry, "On Adaptive Attacks to Adversarial Example Defenses" (NeurIPS 2020, arXiv:2002.08347)](https://arxiv.org/abs/2002.08347) and [Carlini et al., "On Evaluating Adversarial Robustness" (arXiv:1902.06705)](https://arxiv.org/abs/1902.06705) document dozens of published defences that fell to simple adaptive attacks. For a *published* defence, adaptive-attack evaluation is required; for an *evaluated* model, AutoAttack is a reasonable baseline.

Your shipping report cites RobustBench as the methodology and runs AutoAttack at the agreed ε; your threat model names the additional attack families (physical, black-box, poisoning) that do or do not apply.

## The defence side — a quick tour

Running attacks is one half; the other half is deciding whether to defend. The defence families to know:

- **Adversarial training** — [Madry et al. 2018](https://arxiv.org/abs/1706.06083) (PGD-AT); [Zhang, Yu, Jiao, Xing, El Ghaoui, Jordan, "Theoretically Principled Trade-off between Robustness and Accuracy" (ICML 2019, arXiv:1901.08573)](https://arxiv.org/abs/1901.08573) (TRADES); [Wong, Rice, Kolter, "Fast is better than free" (ICLR 2020, arXiv:2001.03994)](https://arxiv.org/abs/2001.03994) (FastAT). The strongest empirical defence against evasion; costs ~5-10× training compute and 2-5 points clean accuracy.
- **Randomised smoothing** — [Cohen, Rosenfeld, Kolter, "Certified Adversarial Robustness via Randomized Smoothing" (ICML 2019, arXiv:1902.02918)](https://arxiv.org/abs/1902.02918). *Certified* defence: given a radius `r`, provably no adversarial example exists within `r`. Downsides: inference is ~100× slower (smoothing requires many forward passes) and certified radii are small.
- **Input preprocessing** — JPEG compression, bit-depth reduction, feature squeezing. Often falls to adaptive attacks ([Carlini et al. 2019](https://arxiv.org/abs/1902.06705)).
- **Detection** — detect adversarial examples at inference time and reject. Mixed track record.

The right posture for a staff CV engineer is: **know the adversarial-training trade-off, evaluate before and after, report both**; **cite certified defences as an option for safety-critical workloads**; **be skeptical of preprocessing / detection defences in the absence of adaptive-attack evaluation**.

## The adversarial-robustness report template

Every CV model with a nontrivial threat model ships this in the model card (chapter 08):

```markdown
### Adversarial Robustness Report — detector-v4.7 on production_v3.1.0

**Threat model summary:**
- Adversary: motivated individual with black-box API access (NIST AI 100-2 §5, evasion; MITRE ATLAS tactics TA0008, TA0012).
- Attack budget: L_∞ ≤ 4/255 (API-facing image uploads).
- Out of scope: physical-world patches; poisoning (training pipeline access-controlled, see risk register [RR-2026-071]).

**Attack results:**

| Attack | ε (L_∞) | Clean AP | Robust AP | Δ |
|---|---|---|---|---|
| None | 0 | 0.457 | 0.457 | 0.000 |
| FGSM (baseline) | 2/255 | 0.457 | 0.312 | −0.145 |
| FGSM | 4/255 | 0.457 | 0.221 | −0.236 |
| PGD-20 | 4/255 | 0.457 | 0.189 | −0.268 |
| AutoAttack | 4/255 | 0.457 | 0.172 | −0.285 |
| Square (black-box, 5000 queries) | 4/255 | 0.457 | 0.204 | −0.253 |

**Defences in production:** input-rate-limiting, API auth, JPEG recompression at ingest (not a security control; a hygiene one).

**Known gaps:**
- Model is not adversarially trained; AP drops 29 points at the in-scope ε. Risk accepted (rationale in risk register [RR-2026-071]).
- No patch-attack testing (out of scope).
- No poisoning testing (training pipeline is access-controlled).

**Red-team findings:** [link to red-team report dated 2026-10-15].
```

Attach the per-corruption, per-attack table. The **Δ** column is what the risk-register entry quotes. Chapter 08 details the handoff.

## Boundary to the red team

Running AutoAttack from a notebook once per model is CV engineering's job. Running **ongoing penetration testing against production** is the red team's job. The red team:

- Runs adversarial examples against the live serving stack, not just the model.
- Tests the ingress path (API auth, rate limiting, input validation) in combination with model attacks.
- Chains attacks across the ATLAS matrix (reconnaissance → access → staging → exfiltration).
- Reports in the red-team-report cadence (quarterly or annually) that the risk register consumes.

CV engineering **supplies the threat model** and **consumes the red-team findings**; the red team does not do the ML-eng work, and CV engineering does not do the offensive-security work. The boundary is cleaner than it looks: the moment the attack touches a non-model component (auth, rate limiter, logging), it is the red team's territory.

## Anti-patterns to catch in review

- **FGSM alone as the "robustness number".** FGSM is a baseline; always add PGD or AutoAttack.
- **Non-standard ε** — "ε = 0.01 in `[0, 1]`" is not an L_∞ budget in the usual convention; state the units (fraction of 255, or [0, 1]).
- **Attacks that cross the ε ball during the attack** (forgot to project). Verify.
- **Reported clean accuracy that differs between the clean and adversarial run** — means the attack library has a different preprocessing pipeline. Debug and align.
- **No threat model.** Adversarial numbers without an attacker model are decoration.
- **Claiming defence without an adaptive attack** for the specific defence class (preprocessing, detection, mask-based).
- **Running RobustBench numbers on a model that was not trained to the benchmark** and comparing to leaderboard entries. The leaderboard is for adversarially-trained models; a non-adv-trained model's 10% robust accuracy is a baseline, not a leaderboard entry.
- **Running attacks only on classification when the production task is detection.** Use detector-specific attacks ([DAG (Xie, Wang, Zhang, Zhou, Xie, Yuille, ICCV 2017, arXiv:1703.08603)](https://arxiv.org/abs/1703.08603), [Patch4Object, physical patches]).

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| [NIST AI 100-2e2023 — Adversarial ML Taxonomy (2024)](https://doi.org/10.6028/NIST.AI.100-2e2023) | The US-federal canonical taxonomy | 3-4 h |
| [MITRE ATLAS](https://atlas.mitre.org/) | Tactics × techniques matrix against ML | 2 h |
| Goodfellow, Shlens, Szegedy — [FGSM (ICLR 2015, arXiv:1412.6572)](https://arxiv.org/abs/1412.6572) | Adversarial examples, foundational | 45 min |
| Madry et al. — [PGD / Towards Deep Learning Models Resistant to Adversarial Attacks (ICLR 2018, arXiv:1706.06083)](https://arxiv.org/abs/1706.06083) | The PGD attack + adversarial training baseline | 90 min |
| Carlini, Wagner — [C&W Attack (S&P 2017, arXiv:1608.04644)](https://arxiv.org/abs/1608.04644) | Optimisation-based attack | 60 min |
| Croce, Hein — [AutoAttack (ICML 2020, arXiv:2003.01690)](https://arxiv.org/abs/2003.01690) | The standardised ensemble attack | 60 min |
| Carlini et al. — [On Evaluating Adversarial Robustness (arXiv:1902.06705)](https://arxiv.org/abs/1902.06705) | The adaptive-attack hygiene paper | 90 min |
| Tramèr et al. — [On Adaptive Attacks (NeurIPS 2020, arXiv:2002.08347)](https://arxiv.org/abs/2002.08347) | Thirteen defences that fell to adaptive attacks | 90 min |
| Croce et al. — [RobustBench (NeurIPS 2021 D&B, arXiv:2010.09670)](https://arxiv.org/abs/2010.09670) | The benchmark methodology | 60 min |
| Gu, Dolan-Gavitt, Garg — [BadNets (arXiv:1708.06733)](https://arxiv.org/abs/1708.06733) | Trigger-based backdoors | 45 min |
| Shokri et al. — [Membership Inference (S&P 2017, arXiv:1610.05820)](https://arxiv.org/abs/1610.05820) | Privacy-attack foundational | 60 min |
| Eykholt et al. — [Robust Physical-World Attacks (CVPR 2018, arXiv:1707.08945)](https://arxiv.org/abs/1707.08945) | Stop-sign stickers | 60 min |
| Thys et al. — [Adversarial patches for person detection (CVPRW 2019, arXiv:1904.08653)](https://arxiv.org/abs/1904.08653) | Patch attacks on detectors | 45 min |
| Athalye et al. — [Synthesizing Robust Adversarial Examples / EOT (ICML 2018, arXiv:1707.07397)](https://arxiv.org/abs/1707.07397) | Physical-world attack methodology | 60 min |
| Zhang et al. — [TRADES (ICML 2019, arXiv:1901.08573)](https://arxiv.org/abs/1901.08573) | Robustness-accuracy trade-off | 60 min |
| Cohen et al. — [Randomized Smoothing (ICML 2019, arXiv:1902.02918)](https://arxiv.org/abs/1902.02918) | Certified defence | 60 min |
| [`foolbox`](https://github.com/bethgelab/foolbox) | Framework-agnostic attack library | 2 h hands-on |
| [`adversarial-robustness-toolbox` (ART)](https://github.com/Trusted-AI/adversarial-robustness-toolbox) | Comprehensive attack / defence library | 3 h hands-on |
| [AutoAttack reference](https://github.com/fra31/auto-attack) | Standardised attack | 1 h hands-on |
| [`robustbench`](https://github.com/RobustBench/robustbench) | Benchmark + model zoo | 2 h hands-on |

## Summary

- Threat model first: adversary, access, goal, budget, which NIST AI 100-2 families and MITRE ATLAS techniques are in scope. Without the threat model, the numbers are decoration.
- The attack-family map (NIST AI 100-2): evasion, poisoning, privacy, abuse. Each has a different defence economics.
- Evasion attack baselines: FGSM (floor), PGD (standard), AutoAttack (standardised ensemble, use as primary), C&W (minimum-perturbation), Square (black-box).
- Physical-world and patch attacks matter for products with physical adversaries (ADAS, surveillance, retail).
- Poisoning / backdoors matter when the training-data supply chain is not access-controlled.
- Attack-engine libraries: Foolbox (clean evasion), ART (comprehensive — evasion + poisoning + privacy + defences). Use both.
- RobustBench is the classifier benchmark (AutoAttack at a fixed ε / norm on CIFAR / ImageNet); adopt its methodology (standard attack, fixed budget, fixed test set) for your own task benchmarks.
- Defences: adversarial training (strongest empirical, 5-10× compute); randomised smoothing (certified, 100× inference); preprocessing / detection (skeptical by default).
- Red team runs live attacks against the serving stack; CV engineering supplies the threat model and consumes the red-team report.
- Next chapter: demographic and fairness evaluation — NIST FRVT and per-demographic error-rate reporting.
