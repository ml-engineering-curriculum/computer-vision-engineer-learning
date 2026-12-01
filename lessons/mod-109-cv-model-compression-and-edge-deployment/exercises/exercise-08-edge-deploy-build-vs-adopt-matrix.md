# exercise-08: Author the Edge-Deploy Build-vs-Adopt Matrix

**Estimated effort:** 3 hours.

## Objective

Author the **capstone artefact** of this module: a full **edge-deploy build-vs-adopt matrix** for a concrete CV portfolio across the device surfaces this role ships to, defended against an MLPerf Inference-anchored benchmark, with every cell's peer handoffs explicit. This is the artefact a VP of engineering signs; it is the deliverable the module produces.

Chapter 08 is the primary reference.

## Prerequisites

- All eight chapters of this module.
- At least two of exercises 01, 04, 06, 07 complete — the matrix is defended by real engineering numbers, not opinions.
- Access to the public [MLPerf Inference leaderboards](https://mlcommons.org/benchmarks/) (Datacenter + Edge + Mobile divisions) for the comparison anchors.
- A real or fictional CV portfolio you can reason about: either your team's actual deployments, or a well-defined fictional one (e.g., "retail analytics at 100 stores: 4 cameras per store; SaaS backend that also exposes a VLM-powered doc-extraction API; iPhone app that generates product-image variations").

## Problem statement

### Part 1 — pin the portfolio

In `portfolio.md`:

- The product scope (what the organisation ships today + what's on the roadmap for the next 2 quarters).
- The tasks in scope: detection, segmentation, classification, VLM, diffusion. Enumerate.
- The surfaces to ship to: datacenter (SKU), Jetson (SKU), Intel appliance / laptop, iPhone / iPad, Android handset, Snapdragon XR, Snapdragon automotive, browser, etc. Enumerate.
- The business constraints: deadlines, compliance (ISO 26262, HIPAA, EU AI Act Annex III), team size, peer-team availability.

### Part 2 — the matrix

In `build_vs_adopt_matrix.md`, the matrix with one row per surface and one column per task. Each cell is a YAML block like the one in [chapter 08](../08-mlperf-and-build-vs-adopt-matrix.md):

```yaml
cell:
  surface: jetson_orin_nx_16gb
  task: object_detection
decision: build
rationale: >
  Custom pedestrian detector; AI Hub Models' YOLO variant is tuned for handset, not
  for Jetson; latency bar is 25 ms p99 at 640x640; we have the int8 QAT recipe from
  exercise-01.
shipping_artefact:
  model_card: cv-registry.example.com/peddet-v4.6-jetson-orin-nx
  engine: s3://cv-engines/peddet-v4.6-orin-nx-trt10.4.engine
  config: deployment/triton/peddet/config.pbtxt
peers:
  serving_owner: ai-infra-mlops
  perf_owner_if_plugin_needed: ai-infra-performance
accuracy_baseline:
  coco_val_mAP_fp32: 0.521
  coco_val_mAP_compressed: 0.512
  per_slice_report: ./eval_reports/peddet_v4.6.md
latency:
  p50_ms: 14
  p95_ms: 22
  p99_ms: 24
  sustained_thermal_state: orin_nx_20W_after_120s_warmup
mlperf_anchor:
  benchmark: retinanet
  our_number_fps: 180
  public_number_fps: 220  # nearest MLPerf Edge submission on same device
  delta_pct: -18
  investigation_note: "15% of gap is custom NMS plugin overhead; 3% is tracker warmup."
status: shipping_v4.6
risks:
  - "DLA offload not yet attempted — may be an addition late in cycle."
```

At minimum, fill the cells for:

- 4 surfaces × 3 tasks = 12 cells, OR
- 3 surfaces × 4 tasks = 12 cells.

Skip-cells are legitimate and often most of the matrix at an honest team. A skip-cell still has a YAML block:

```yaml
cell:
  surface: snapdragon_xr2_gen2
  task: vlm
decision: skip
rationale: >
  No business line serves XR with on-device VLM; capacity is reserved for detection
  + hand-pose on this surface; revisit Q2 2026 if the AR strategy expands.
revisit_date: 2026-06-30
owning_stakeholder: product_cv_lead
```

### Part 3 — MLPerf-anchored benchmark report

In `mlperf_anchored_report.md`:

- Pick 2–3 workload / scenario pairs from MLPerf Inference that closest match your production models (ResNet-50 for classifier; RetinaNet for detector; 3D-UNet for medical seg if in scope; Stable Diffusion for diffusion if in scope).
- For each (device × workload × scenario), report:
  - Your compressed-model number.
  - The nearest public MLPerf submission number for the same hardware.
  - The delta.
  - A one-sentence note on what explains the delta — "we are at 0.3× because our preprocessor is on CPU; fixing that is scheduled for v5.0"; "we are at 0.9× which is in line with expectation".
- If there is no close match in MLPerf for your model, acknowledge it and pick the closest proxy.

### Part 4 — the executive memo

The capstone document — `edge_deploy_decision_memo.md` — 2 to 3 pages, aimed at a VP of engineering:

1. **Scope** — the portfolio + deadlines + constraints.
2. **The matrix at a glance** — summary table (surface × task → build / adopt / skip) with no detail.
3. **Headline decisions** — the 3-5 most important decisions (e.g., "we skip Snapdragon XR this quarter"; "we adopt MediaPipe Pose rather than building our own"; "we build LCM-LoRA-distilled SDXL on-Mac but skip iPhone diffusion for v4").
4. **MLPerf-anchored posture** — one paragraph: where are we vs the industry on each major workload; the top two gaps and why.
5. **Peer-team dependencies** — who owns what, at what quantity of effort ("`ai-infra-performance`: 1 FTE-week for the custom NMS plugin; `ai-infra-mlops`: 2 FTE-weeks for Triton rollout plan; `training-pipeline-engineer`: 4 FTE-weeks for the QAT run").
6. **Risks** — the one or two risks most likely to miss the deadline (e.g., "iPhone diffusion depends on Core ML's Neural Engine compiling the UNet without CPU fallback — we have a 60% probability estimate").
7. **Ask** — if you are asking the VP for anything (budget, headcount, extension, de-scope), it goes here.

### Part 5 — the governance hook

A `handoffs/` folder with a one-page memo per peer handoff, templated:

- `handoffs/ai-infra-performance.md` — the TRT plugin ask (or confirmation that none is required).
- `handoffs/ai-infra-mlops.md` — the serving rollout plan hand-off.
- `handoffs/training-pipeline-engineer.md` — the QAT / distillation run schedule hand-off.
- `handoffs/model-evaluation-engineer.md` — the statistical-methodology peer consult request.
- `handoffs/fine-tuning-engineer.md` — the generative-model post-training peer consult (if VLM / diffusion in scope).
- `handoffs/ai-risk-engineer.md` — the risk-register entries for the compressed-model deployments.

Each memo is 1 page: what you own, what the peer owns, the contract (inputs / outputs / SLA), the timeline.

## Requirements

1. **Portfolio pinned** — tasks, surfaces, constraints enumerated.
2. **12-cell matrix minimum** — every cell has a decision (build / adopt / skip) with rationale.
3. **Build cells have a shipping-artefact pointer** — a model card URL, an engine pin, a `config.pbtxt` location.
4. **MLPerf-anchored report** — 2–3 workloads × devices × scenarios with the delta column populated or "TBD + reason".
5. **Executive memo** — 2–3 pages; readable by a non-CV VP in 10 minutes.
6. **Handoffs folder** — at minimum 3 peer handoff memos.
7. **Risks named, not elided** — the memo includes the one or two deadline-threatening risks explicitly.
8. **No pretend numbers** — every quantitative claim either cites a measurement, cites an MLPerf public submission, or is marked `TBD`.

## Starter guidance

- **Start from the executive memo.** Writing the memo first — even as a rough draft — tells you which cells are load-bearing and which can be summary-level.
- **Resist exhaustiveness.** A matrix with every cell filled in equal detail is a matrix nobody reads. Depth on 3-5 cells, summary on the rest.
- **Make the skip-cells deliberate.** "Not in scope for this cycle; revisit Q2" with an owning stakeholder is much better than silence. Silence reads as "we forgot about it".
- **Cite the chapter 08 decision rule.** The three questions (does the product differentiate? is there a vendor asset? does the surface earn a slot this cycle?) are the vocabulary the cells should use.
- **The MLPerf anchor is a sanity check, not a leaderboard submission.** If your Jetson Orin NX result is at 0.3× public MLPerf, something is broken; fix it or acknowledge it in the memo.
- **The handoff memos are more important than they look.** They are what peer-team leads will actually read; the matrix is the context.
- **Red-team the memo**: hand it to a senior colleague and ask them to find one cell where a different decision would ship a better product. If they can't, your cells are either right or too vague.

## Acceptance criteria

A reviewer (or VP) can:

1. Read `edge_deploy_decision_memo.md` in 10 minutes and understand what the team ships, what the team skips, and the top risks.
2. Open `build_vs_adopt_matrix.md`, pick any cell, and find decision + rationale + shipping artefact + peer owners.
3. Open `mlperf_anchored_report.md` and see the delta to the industry on the headline workloads.
4. Hand each file in `handoffs/` to the named peer-team lead and have them confirm the contract is clear and actionable.
5. Trace any "we ship v4.6 of the detector" claim to an eval report (from exercise-01) + an engine artefact (from exercise-04) + a deployment config.

## Stretch goals

- **Portfolio-level cost model**: compute dollar-cost per 1000 inferences across the matrix (datacenter: GPU-hours; edge: unit cost amortised over lifetime; per-stream for video). The matrix with a cost column is the matrix a CFO signs.
- **Three-quarter roadmap**: evolve the matrix forward two quarters — "cells we plan to flip from skip to build". A risk-register entry per planned flip.
- **Governance alignment to [mod-108](../../mod-108-cv-evaluation-robustness-and-safety/)**: cross-reference the model-card and risk-register entries from mod-108 with the matrix; confirm every build-cell has a current model card.
- **Public comparison**: cite public MLPerf Mobile submissions if relevant for your matrix's Snapdragon cells; the mobile division sometimes has closer matches than the Edge division.
- **Scenario stress-test**: author the decision memo for a pivot ("we also need to ship to iOS Vision Pro next quarter"). Which cells flip? Where does the peer-team dependency chain stretch?
- **Peer review**: present the matrix to a peer `staff-ml-engineer` (level 40) or `ai-infra-senior-architect` (level 40) and capture their pushback. Update the memo; mark the diff.
