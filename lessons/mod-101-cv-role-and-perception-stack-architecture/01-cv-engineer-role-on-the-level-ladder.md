# The Computer Vision Engineer on the Level Ladder

## Why this matters

Hiring a staff-altitude Computer Vision Engineer (level 40) only pays off when the organisation is clear about what the role is supposed to *own* and what it is supposed to *defer*. Without that clarity, the role either collapses into a glorified senior-ML engineer (level 30) — doing one-model, one-team work — or expands into a shadow principal (level 50), writing strategy documents instead of perception stacks. Both failure modes are common. This chapter nails the role down to a job description you could paste into a req, and names the four adjacent roles whose scope it must *not* absorb.

This track treats the Computer Vision Engineer as the staff-altitude deep specialist in the ML Engineering family. That is a deliberate choice — the same way `nlp-engineer` is the language specialist and `fine-tuning-engineer` is the post-training specialist, this role is the perception-stack specialist. Everything else in this module, and everything in `mod-102` through `mod-112`, rests on the boundary this chapter draws.

## The four altitudes around this role

| Level | Role | What they own |
|---|---|---|
| 30 | [`senior-ml-engineer`](../../../senior-ml-engineer-learning) | Single-team ML engineering — production training loop, model packaging + registry, one-model reliability, single-variant A/B |
| 40 | **`computer-vision-engineer` (this)** | Perception-stack architecture, deep-CV backbone + task-head choice, CV data/eval/compression at portfolio scope, CV program leadership |
| 40 | [`staff-ml-engineer`](../../../staff-ml-engineer-learning) | Multi-team ML program framing that is **domain-agnostic** — shared training infra decisions, generalist ML roadmap, cross-domain evaluation |
| 50 | [`principal-ml-engineer`](../../../principal-ml-engineer-learning) | Org- and industry-wide ML technical direction, multi-year platform strategy, board-level framing |

Everything that follows is a *delta* between those columns.

## What this role owns (and senior-ml-engineer does not)

A senior-ML engineer at level 30 can train a ResNet on COCO, package it, hit a mAP target, and stand up a serving endpoint. That is one-model, one-team work. The CV Engineer at level 40 is called in precisely when that frame breaks down:

- **The input is a sensor *array*, not a dataset.** The team ships cameras + stereo + RGBD + LiDAR + radar + IMU, has to argue about calibration drift, and has to pick a synchronisation strategy that holds at vehicle / drone / headset timescales. See chapter 03.
- **The output is a *contract*, not a model.** Downstream autonomy / robotics / product teams pin their planners, controllers, and UIs to the perception interface. Changing a class ontology or a coordinate frame breaks their stack. See chapter 04.
- **The portfolio is multiple backbones, multiple task heads, multiple deployment surfaces.** Not one YOLOv8 — a family of detectors / segmenters / trackers / 3D / VLM / generative models on cloud + Jetson + Core ML + LiteRT. The level-40 call is which backbone / head / export stack to *standardise*. See `mod-102`, `mod-109`.
- **The evaluation is launch-rigour.** mAP alone is insufficient; the role defends per-slice tables, bootstrap CIs, common-corruption and adversarial deltas, demographic audits, and a model-card + residual-risk packet. See `mod-108`.
- **The cadence is paper-reading as an obligation.** CVPR / ICCV / ECCV / NeurIPS / ICLR currency is how this role keeps the stack from aging. See chapter 07.

A senior-ML engineer *consumes* the perception-stack architecture the CV Engineer ships. They do not get to re-design it per sprint.

## What this role defers *down* and *sideways at lower level*

Staff altitude is about picking boundaries, not stretching them. This role actively hands off:

- **Down to `senior-ml-engineer` (L30)** — the production training loop, model packaging, registry hygiene, single-team on-call. The CV Engineer *authors the training-job contract and the eval contract*; the L30 engineer runs them.
- **Down to `ml-engineer` (L20)** — classical ML / PyTorch / sklearn fundamentals. Assumed, not re-taught.
- **Down to `ai-infra-junior-engineer` (L10)** — Linux, Git, Python, packaging, HTTP APIs.
- **Sideways to `training-pipeline-engineer` (peer, L25)** — FSDP / DeepSpeed / Megatron / TorchTitan, cluster orchestration, elastic pretraining platforms. The CV Engineer *consumes* this platform to pretrain DINOv2-scale backbones; they do not build it.
- **Sideways to `ai-infra-performance` (peer, L30)** — CUDA-kernel authoring, fused ops, TensorRT plugins, CUDA graphs. The CV Engineer *takes an int8 TensorRT engine to the edge* (mod-109); they do not author the custom plugin.
- **Sideways to `fine-tuning-engineer` (peer, L30)** — the SFT / PEFT / LoRA / RLHF / DPO recipe engineering for VLMs and diffusion. The CV Engineer *picks the architectural family and the post-training shape* (mod-105 / mod-106); they do not own the recipe atlas.
- **Sideways to `model-evaluation-engineer` (peer, L30)** — deep benchmark / statistical / calibration methodology. The CV Engineer *uses* bootstrap CIs, paired tests, and judge-vs-human calibration in mod-108; the peer owns the methodology-of-methodology.
- **Sideways to `ai-eval-engineer` (peer, L30)** — application-layer VLM / agent evaluation (traces, LLM-as-judge harness, eval-gated CI/CD, online eval).
- **Sideways to `nlp-engineer` (peer, L30)** — the language side of the VLM contract. Tokenisers, chat templates, instruction-following behaviour.
- **Sideways to `ai-risk-engineer` (peer, L25)** — the engineering craft of AI risk at program scope. The CV Engineer *packages the CV-specific robustness + demographic audit evidence* (mod-108); the peer runs the risk register and guardrails program.
- **Sideways to `ai-infra-security` (peer, L35)** — deep ML/AI security at platform scale (model-extraction defence at the edge, judge supply-chain, MLSecOps).

A useful instinct: if the artefact in question would survive a backbone swap, it belongs to a peer or a lower-level owner. The CV Engineer's artefacts *are* the backbone, the heads, the perception contract, and the vertical-regulatory evidence slice.

## What this role carries *sideways at the same level*

At level 40 there are four peers with whom the CV Engineer co-exists. The boundary is "same altitude, different column":

- **`staff-ml-engineer` (L40, generalist ladder counterpart)** — multi-team ML program framing that is *domain-agnostic*. Think shared training infra decisions, generalist ML roadmap, cross-domain evaluation guidelines. The CV Engineer brings the perception-specific slice; `staff-ml-engineer` carries the generalist slice. When both exist in one org, they co-sign the ML roadmap; when only one exists, that person covers both columns at a visible stretch.
- **`senior-agentic-ai-engineer` (L40)** — agentic systems. If the product uses a VLM as a tool inside an agent, the CV Engineer owns the VLM; the agentic engineer owns the agent harness, tool-calling, planner, memory.
- **`ai-infra-senior-architect` (L40)** — cross-service infra architecture. The CV Engineer *consumes* the inference platform, model registry, feature store, observability plane that this architect designs.
- **`ai-infra-team-lead` (L40)** — engineering-manager path. Same altitude, different *ladder* (manager vs individual-contributor). The CV Engineer is an IC; the team-lead is a manager; they share headcount planning, roadmap framing, hiring.

Peer co-signing is the staff-altitude norm. "I own X and I will co-sign Y with you" is a stronger stance than either "I own both" or "that is your problem."

## What this role hands *up* to principal-ml-engineer (L50)

Level 50 is org- and industry-wide direction. The CV Engineer hands up:

- Multi-year CV platform strategy that crosses org boundaries (e.g., "the labelling platform should be the same across the AV team and the medical team").
- Board-level framing for CV investments that need C-suite sponsorship.
- Industry-wide positioning — talks, papers, standards participation, open-source stewardship at a scale that affects the field.

The CV Engineer at L40 *contributes* to all of these — authors the technical slice, drafts the briefing pack, gives the first draft of the board memo. The principal signs them out and carries them across the political boundary.

## What this role declares *out of scope*

Staff altitude is as much about closed doors as open ones. The CV Engineer explicitly does **not** own:

- **Robotics controls, motion planning, autonomy-stack depth below perception.** Ships the perception contract (chapter 04); does not plan trajectories or tune controllers. A future `robotics-controls-engineer` track would own this when bootstrapped.
- **Functional-safety-practitioner leadership (full ISO 26262 for AV).** Authors the ML-engineering evidence slice in `mod-110`; does not lead the certification program.
- **Regulatory-affairs leadership (FDA 510(k) / PMA submission authoring for medical SaMD).** Authors the ML-engineering evidence slice in `mod-111`; does not lead the submission.

If a scope creep conversation lands on the CV Engineer's desk and the right answer is any of these three, the correct move is to name the owning track, propose a joint working session, and route the follow-up — not to absorb the work silently.

## Example: a role-scope memo for a new hire

> **Role:** Computer Vision Engineer, L40, ML Engineering family.
>
> **Owns:**
> - The perception-stack architecture across the camera + LiDAR + radar + IMU array.
> - The deep-CV backbone + task-head + VLM + generative-vision portfolio.
> - The CV release contract (export, compression, canary, rollback) for cloud + Jetson + mobile targets.
> - The CV evaluation + robustness + demographic-audit + model-card packet for every launched model.
> - The CV data-engineering program (labelling ontology, active-learning loop, synthetic-data standard).
> - The CV paper-reading cadence for the team.
>
> **Defers:**
> - To `senior-ml-engineer` (L30) for the per-model training-loop execution and on-call.
> - To `training-pipeline-engineer` (L25) for the distributed-pretraining platform.
> - To `ai-infra-performance` (L30) for CUDA-kernel and TensorRT-plugin authoring.
> - To `fine-tuning-engineer` (L30) for VLM / diffusion SFT + LoRA + RLHF + DPO recipes.
> - To `model-evaluation-engineer` (L30) for benchmark / statistical / calibration methodology-of-methodology.
> - To `ai-eval-engineer` (L30) for application-layer VLM / agent eval harnesses.
> - To `nlp-engineer` (L30) for the language side of the VLM contract.
> - To `ai-risk-engineer` (L25) and `ai-infra-security` (L35) for risk-program and MLSecOps depth.
> - To `principal-ml-engineer` (L50) for org- and industry-wide direction.
>
> **Co-signs:**
> - The ML roadmap with `staff-ml-engineer` (L40).
> - The agentic-vision contract with `senior-agentic-ai-engineer` (L40).
> - The headcount plan with `ai-infra-team-lead` (L40).
>
> **Out of scope:** robotics controls, functional-safety leadership, regulatory-affairs leadership.

Exercise 01 asks you to write exactly this memo for a role scenario of your own.

## Summary

- The CV Engineer at L40 is the staff-altitude deep perception specialist in the ML Engineering family.
- The role owns the perception-stack architecture, the backbone + head + VLM + generative portfolio, the CV release contract, the evaluation + robustness packet, the data program, and the paper-reading cadence.
- It defers down (L30 single-team ML, L25 training platform), sideways (fine-tuning recipes, eval methodology, agentic harness, infra architecture, risk program), and up (principal for org-wide direction).
- Staff altitude is a boundary, not a stretch. The remaining chapters of this module make each boundary concrete.
