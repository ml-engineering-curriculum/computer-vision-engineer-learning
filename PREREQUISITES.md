# Prerequisites for the Computer Vision Engineer track

**Role level:** 40 (staff-altitude deep specialist — ML Engineering family)

This track assumes the inherited depth below. Lower-level tracks own these skills primarily; this packet does not re-teach them.

## Assumed lower-level tracks

- [`ai-infra-junior-engineer-learning`](../ai-infra-junior-engineer-learning) (level 10) — engineering-craft prerequisites: Linux, Git, Python, packaging, HTTP APIs.
- [`ml-engineer-learning`](../ml-engineer-learning) (level 20) — classical ML, PyTorch / sklearn fundamentals, training-loop basics, experiment hygiene, model packaging. This curriculum assumes fluent PyTorch and basic distributed training.
- [`senior-ml-engineer-learning`](../senior-ml-engineer-learning) (level 30) — single-team ML engineering: production training loop, model packaging + registry, experiment loop at team scope, one-model reliability, single-A/B experimentation. This track builds on top at staff altitude.

## Assumed working knowledge (not taught here)

- **Python and numeric stack** — NumPy, pandas, matplotlib — at the level required to author training loops, dataset transforms, and evaluation reports.
- **PyTorch depth** — `torch.nn` module authoring, custom datasets / data loaders, mixed-precision + grad-scaler, basic distributed launch (`torchrun`, DDP). Deep platform-engineering depth (FSDP, DeepSpeed, Megatron, TorchTitan, cluster orchestration) is linked to [`training-pipeline-engineer-learning`](../training-pipeline-engineer-learning) (peer, level 25) and consumed, not owned, here.
- **Basic classical CV** — image I/O, colour spaces, basic filtering and edge detection, feature detection fundamentals — at least the first four chapters of [Szeliski 2022](https://szeliski.org/Book/) or equivalent. This track refreshes this in mod-101 but does not teach it from scratch.
- **Deep-learning fundamentals** — SGD / Adam / LR-scheduler families, dropout + batch-norm + layer-norm, standard regularisation. Expected inherited from [`ml-engineer-learning`](../ml-engineer-learning).
- **Experiment hygiene** — Weights & Biases or MLflow experiment-tracking fluency, basic model-registry semantics, A/B evaluation — inherited from [`senior-ml-engineer-learning`](../senior-ml-engineer-learning).

## Not taught here (linked out)

| Topic | Owner | Reason |
|---|---|---|
| Distributed-training platform engineering (FSDP / DeepSpeed / Megatron / TorchTitan / cluster orchestration) | [`training-pipeline-engineer-learning`](../training-pipeline-engineer-learning) (level 25) | This role authors the CV training-job contract; peer builds the platform |
| Deep CUDA-kernel, fused-op, CUDA-graph, TensorRT-plugin authoring | [`ai-infra-performance-learning`](../ai-infra-performance-learning) (level 30) | Working compression + export depth in mod-109; deep kernel-authoring linked out |
| Full post-training stack for VLMs and diffusion (SFT / PEFT / LoRA / RLHF / DPO recipe engineering) | [`fine-tuning-engineer-learning`](../fine-tuning-engineer-learning) (level 30) | Staff-altitude architectural call in mod-105 + mod-106; deep recipes linked out |
| Benchmark / statistical / judge-vs-human calibration methodology depth | [`model-evaluation-engineer-learning`](../model-evaluation-engineer-learning) (level 30) | Methodology used in mod-108; deep methodology-of-methodology linked out |
| Application-layer VLM / agent evaluation engineering (traces, judges, eval-gated CI/CD, online eval) | [`ai-eval-engineer-learning`](../ai-eval-engineer-learning) (level 30) | Hand-off in mod-105 + mod-108 |
| NLP / language-side depth for the vision-language contract | [`nlp-engineer-learning`](../nlp-engineer-learning) (level 30) | Vision-side of VLM lives here; language-side linked out |
| Engineering craft of AI risk (red-team programs, adversarial-ML engineering, fairness, privacy, guardrails) at program scope | [`ai-risk-engineer-learning`](../ai-risk-engineer-learning) (level 25) | CV-specific robustness + demographic audit lives in mod-108; deep governance program engineering linked out |
| Deep ML/AI security at platform scale (model-extraction defence at the edge, judge supply-chain, MLSecOps) | [`ai-infra-security-learning`](../ai-infra-security-learning) (level 35) | CV-specific adversarial robustness at working depth here; platform-scale linked out |
| MLOps pipeline implementation (CI/CD, registry, deployment gates) | [`ai-infra-mlops-learning`](../ai-infra-mlops-learning) (level 25) + [`ai-infra-ml-platform-learning`](../ai-infra-ml-platform-learning) (level 30) | This role authors the CV release / canary / rollback contract; peers implement |
| Agent / multi-agent framework depth that consumes CV tools | [`senior-agentic-ai-engineer-learning`](../senior-agentic-ai-engineer-learning) (peer, level 40) | Hand-off defined in mod-105 |
| Robotics controls, motion planning, autonomy-stack depth below perception | — (future `robotics-controls-engineer` track if bootstrapped) | Perception contract authored here; downstream linked out |
| Regulatory-affairs leadership (FDA 510(k) / PMA submission authoring) + functional-safety-practitioner leadership (ISO 26262) | Regulatory-affairs / FS-engineer tracks (not in this monorepo) | ML-engineering evidence slice authored in mod-110 + mod-111; program leadership linked out |
| Org- and industry-wide ML technical direction, multi-year CV platform strategy, board-level framing | [`principal-ml-engineer-learning`](../principal-ml-engineer-learning) (level 50) | Linked up |

## Recommended reading before starting

- Szeliski, [*Computer Vision: Algorithms and Applications* (2nd ed., 2022)](https://szeliski.org/Book/) — chapters 1–4 at minimum.
- Hartley & Zisserman, [*Multiple View Geometry in Computer Vision* (2nd ed.)](https://www.robots.ox.ac.uk/~vgg/hzbook/) — chapters 1–3 and 10–11 for 3D-vision depth.
- PyTorch Vision + `timm` + Hugging Face Transformers + Diffusers — comfortable loading and fine-tuning the common model families.
- A recent CVPR / ICCV / ECCV best-paper tour — stay fluent with [CVF Open Access](https://openaccess.thecvf.com/) and the paper-reading cadence this track operationalises.
