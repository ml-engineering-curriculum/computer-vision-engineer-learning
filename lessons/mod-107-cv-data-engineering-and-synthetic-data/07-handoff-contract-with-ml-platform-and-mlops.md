# The Handoff Contract — Coordinating with ML Platform and MLOps

## Why this matters

A CV data programme can only move as fast as its slowest pipeline. If every active-learning round waits two weeks on a hand-rolled S3 → Label Studio → model-inference → S3 orchestration that only the previous engineer understood, you do not have a programme; you have a side-project that keeps getting un-paused. The platform plumbing has to be built by people whose day job is building platform plumbing.

Two peer roles own that plumbing:

- **`ai-infra-ml-platform` (peer, level 30)** — the pipeline platform. Dataflow, scheduling, distributed training / inference, feature-store / data-infra, GPU scheduling, cluster-level concerns.
- **`ai-infra-mlops` (peer, level 25)** — the model-lifecycle surface. Model registry, deployment pipelines, canary / shadow / rollback, serving-time monitoring, drift detection.

CV engineering authors the **contracts** these peers implement against. This chapter builds those contracts: what fields they contain, what guarantees they make, what review cadence they ship on. The role boundary is: CV engineering specifies **what** the data / model infrastructure must do; the platform peers decide **how** to do it.

## The six contracts CV engineering authors

For each contract: the artefact, its owner, its consumer, its cadence, and its review loop.

### Contract 1 — The dataset-ingest contract

**What:** a specification for how raw captures / labels / synthetic outputs land in the versioned dataset store (DVC remote + FiftyOne snapshot, chapter 06).

**Author:** CV engineering.
**Implementer:** `ai-infra-ml-platform` (the pipeline that writes blobs + metadata + commits DVC pointers).
**Consumer:** downstream training, eval, active-learning pipelines.

Required fields:

- **Source taxonomy**. "Raw captures from fleet X", "labelled outputs from vendor Y", "synthetic outputs from operator Z". Each source has a schema.
- **Schema per source**. Image format, resolution range, colour space, EXIF / sensor-metadata requirements, annotation format (COCO / YOLO / custom), coordinate convention, split-assignment rule.
- **Ordering guarantees**. Append-only? Replayable? Partition key?
- **PII handling**. Face-blur step mandatory? License-plate blur? Child-subject handling? Point of enforcement?
- **Quality gates**. Minimum resolution, max blur, min contrast, duplicate detection, invalid-format rejection. Failures route to a review queue, not silently dropped.
- **Latency SLA**. "From capture time to appearing in the next AL inference run: ≤ 48 h."
- **Idempotency**. Re-ingesting the same source must not double-count.
- **Observability**. Per-batch counts, per-batch rejection reasons, ingestion-pipeline-run-ID lineage.

**Review cadence**: contract changes go through a design review signed off by CV lead + platform lead. Operational SLAs reviewed quarterly against incident data.

### Contract 2 — The active-learning pipeline contract

**What:** the pipeline that runs model inference over the unlabelled pool, computes acquisition scores, selects top-K, and writes to the labelling queue.

**Author:** CV engineering (chapter 03).
**Implementer:** `ai-infra-ml-platform` (the inference-at-scale pipeline, the scoring job, the labelling-queue writer).
**Consumer:** the labelling programme (chapter 02).

Required fields:

- **Input**: pool location, pool filter (freshness, geographic shard, etc.), dataset-version pin.
- **Model artefact** to score with: model ID + SHA. **Must be the pinned eval model**, not the latest-trained.
- **Acquisition function**: name + parameters (e.g., `BALD` with `n_samples=20`; `CORESET` with `feature_source=dinov2`).
- **Batch budget**: `K` items per round; `K/baseline_fraction` reserved for a random-baseline arm (chapter 03's "measure the AL lift" hygiene).
- **Output schema**: the format the labelling platform consumes (Label Studio JSON, CVAT task JSON, Scale task JSON).
- **Audit trail**: every selected item carries the acquisition round ID, the acquisition score, the random-arm flag.
- **Cadence**: biweekly steady-state; configurable.

The reason this contract matters: without it, the AL loop either runs on inconsistent models, inconsistent filters, or without the random-arm baseline — all of which make it impossible to prove AL is working.

### Contract 3 — The augmentation / training-data contract

**What:** the policy YAML (chapter 04) + DALI / DataLoader pipeline that training jobs consume.

**Author:** CV engineering.
**Implementer:** `ai-infra-ml-platform` (the DALI pipeline module, the training-time data-loading infrastructure).
**Consumer:** training jobs.

Required fields:

- **Policy version** header.
- **Per-split transforms** reference (Albumentations module path or YAML).
- **Compositional augmentation schedule** (Mosaic on/off per epoch range).
- **Generative-augmentation operator** config: model SHA, prompt bank, synthesis-fraction, caching location.
- **DALI pipeline** module path and version.
- **Storage format** (WebDataset `.tar`, FFCV `.beton`, raw JPEG) and shard layout.

The platform peer owns performance (throughput, GPU utilisation) and reproducibility (bit-identical outputs given a seed). CV engineering owns correctness (the augmentation is the right augmentation for the task).

### Contract 4 — The eval-slice contract

**What:** the slice definitions (chapter 06) and metric specifications that eval runs against.

**Author:** CV engineering (ownership shared with [mod-108](../mod-108-cv-evaluation-robustness-and-safety/)).
**Implementer:** `ai-infra-mlops` (the eval runner, the metric-store, the dashboard).
**Consumer:** every training job's post-training evaluation; every deployment gate.

Required fields:

- **Slice-definitions file** path + version (versioned with the dataset).
- **Metric per slice**: `all → mAP@0.5`, `small_objects → mAP@0.5`, `pedestrians_occluded → recall@IoU0.5`, etc.
- **Acceptance threshold per slice** OR a pass/fail bar in `Δ vs baseline` terms ("mAP delta ≥ −1.0 vs model v4.6 on the `night` slice").
- **Statistical discipline**: bootstrap CI, random-seed count, significance threshold.
- **Failure action**: block deployment, warn, or ignore. Explicit per slice.

This contract is the **go / no-go** surface for deployment. Changing it should require a signed PR.

### Contract 5 — The deployment-gate contract

**What:** the quality gates that a new model must pass to replace the production model.

**Author:** CV engineering + MLOps peer.
**Implementer:** `ai-infra-mlops` (the model-registry gate, the canary-rollout mechanism).
**Consumer:** deployment pipeline.

Required fields:

- **Dataset-version pin**: which dataset the gate is evaluated against.
- **Eval-slice contract** reference.
- **Statistical thresholds** per slice.
- **Shadow-traffic requirements**: % of prod traffic shadowed to new model before promotion; % of shadow traffic reviewed by a human.
- **Rollback trigger**: what metric (serving latency, error rate, slice-accuracy regression on a daily-recomputed slice) auto-rolls-back.
- **Explicit human sign-off**: who approves promotion past shadow → canary → full rollout.

`ai-infra-mlops` builds the gate; CV engineering writes what the gate must check.

### Contract 6 — The monitoring / drift-detection contract

**What:** the serving-time observability spec — what metrics, what dashboards, what alerts.

**Author:** CV engineering (slice-aware drift) + MLOps peer (operational).
**Implementer:** `ai-infra-mlops` (the serving instrumentation, the dashboard, the paging policy).
**Consumer:** the on-call rotation.

Required fields:

- **Per-slice serving accuracy proxies**: human-labelled-sample stream from prod inputs (expensive, high-signal) or model-agreement proxies (cheap, lower-signal).
- **Feature-distribution drift metrics**: CLIP / DINOv2 embedding distribution distance between production inputs and training-set inputs, binned by time.
- **Serving-latency and error-rate** operational metrics (these are MLOps-owned; CV engineering authors the slice-aware layer on top).
- **Alert thresholds**: static (e.g., `p95 latency > 150ms`) and dynamic (e.g., `embedding drift exceeds historical p99`).
- **Alert routing**: who gets paged for which failure. Perception-slice regressions go to the CV on-call; serving latency goes to platform on-call.

## The RACI the module runs on

A compact responsibility matrix for the six contracts:

```
                             CV Eng   ML Platform  MLOps   Labelling Vendor  Product
Ontology authoring             R         -           -           -               C
Labelling SLA / vendor QA      R         -           -           A               C
AL acquisition function        R         A           -           -               I
AL pipeline execution          C         R           -           -               I
Augmentation policy            R         A           -           -               -
DALI / DataLoader impl         C         R           -           -               -
Synthetic-data recipe          R         A           -           -               C
Dataset-version PR             R         C           C           -               I
Slice definitions              R         -           A           -               C
Eval runner                    C         -           R           -               -
Deployment gate                C         -           R           -               A
Serving monitoring             C         -           R           -               I

R = Responsible, A = Accountable, C = Consulted, I = Informed
```

The important lines:

- Everything "**author / own the spec**" is CV engineering's **R**.
- Everything "**build / run the pipeline**" is **R** for the platform peer.
- Everything "**gate / deploy**" is **R** for MLOps.
- Product has sign-off (**A**) on labelling SLA and on deployment gates — they own the user-facing consequence.

## The interface patterns

Three idioms the contracts can share across the organisation:

### Pattern 1 — Contract files in a shared `contracts/` repo

Every contract above lives as a YAML / markdown file in a shared `contracts/` repo. The platform / MLOps teams implement `against` a specific contract SHA. Changes to contracts are PRs with mandatory review from all touched roles. This gives you the audit trail and the versioning. The pattern is similar to [Pact](https://pact.io/) consumer-driven contracts in microservice land.

### Pattern 2 — Data-contract validation in CI

A pipeline-side CI job validates every new dataset version against:

- The ingest contract (every field present, every quality gate passed)
- The augmentation-policy contract (the referenced DALI pipeline exists and is reachable)
- The eval-slice contract (every slice has a defined metric and threshold)

Reject the PR if any check fails. [Great Expectations](https://greatexpectations.io/) and [`pandera`](https://pandera.readthedocs.io/) are relevant tools on the tabular side; for CV, the validation is usually custom. Consider also [MLCommons' MLPerf and Croissant](https://github.com/mlcommons/croissant) for standard metadata.

### Pattern 3 — Observability of contract adherence

The contracts have measurable adherence properties — ingestion latency against SLA, labelling-queue depth against policy, slice-coverage trend, AL-lift against random-baseline. Build a monthly dashboard that reports all of them. CV engineering reviews it; platform / MLOps peers review it; the shared dashboard is the shared source of truth.

## What CV engineering specifically does NOT do

Relisting, because the failure mode of a staff CV engineer is to accidentally take on the platform peer's work:

- **Does not build the Airflow / Kubeflow / Argo DAGs.** Authors the spec; platform builds the DAG.
- **Does not operate the Ray / Spark / Flink cluster.** Platform operates; CV engineering is a tenant.
- **Does not maintain the model registry.** MLOps maintains; CV engineering publishes to and reads from it.
- **Does not build the canary / shadow-traffic rollout.** MLOps builds; CV engineering writes the gate predicates.
- **Does not page on serving-latency failures.** Platform / MLOps on-call does. CV engineering is paged for slice-accuracy regressions and data-quality incidents.
- **Does not build the GPU scheduler or the storage system.** Platform owns.

Doing those jobs feels productive — you're moving fast, nobody is blocking you — and it is a trap. The leverage is in making the platform teams successful. They are better than you at what they do.

## The handoff ritual

Every substantial change (a new acquisition function, a new synthetic-data operator, a new slice definition) goes through a four-step ritual:

1. **Design doc** by CV engineering. One page: the proposed change, the artefacts affected, the contracts touched, the rough implementation plan.
2. **Review with the platform / MLOps peers**. 30 minutes. They raise technical constraints; you negotiate the spec.
3. **Contract PR**. The updated contract file. Review cycle; merge.
4. **Implementation PR** (platform / MLOps). Reviewed by CV engineering for contract adherence.

Steps 1–3 are CV engineering-owned; step 4 is platform / MLOps-owned. Skipping any step causes drift between what the pipeline is supposed to do and what it does.

## Scope-check case studies

Three scenarios to pattern-match on at the job:

**Case 1 — "We need to double our labelling throughput for the new product launch."**

CV scope: author updated labelling spec, scale the ontology / calibration pack, raise the vendor-side SLA. Platform scope: expand the ingest pipeline to handle 2× volume. MLOps scope: ensure the training infra can retrain on the new volume without regressing latency. The failure pattern: CV engineering tries to "optimise the labelling pipeline" (which is a vendor + platform concern).

**Case 2 — "Serving latency regressed 20% after the last model push."**

CV scope: check whether a model-architecture change in the training recipe is the cause. MLOps scope: own the investigation (latency is their R). Platform scope: inspect the serving infrastructure. The failure pattern: CV engineering dives into serving-infra tuning. Not your R.

**Case 3 — "A new slice (night-time cyclist) is regressing on the production model."**

CV scope: own the diagnosis end-to-end — is the slice under-represented in training (ingest / AL), is the augmentation policy stripping relevant signal (chapter 04), is the synthetic data for this slice drifting (chapter 05), is the slice definition itself wrong (chapter 06)? Platform / MLOps scope: provide the eval / monitoring infrastructure. The failure pattern: CV engineering escalates to platform without doing the slice diagnosis first.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Sculley et al. — [Hidden Technical Debt in Machine Learning Systems (NeurIPS 2015)](https://papers.nips.cc/paper/2015/hash/86df7dcfd896fcaf2674f757a2463eba-Abstract.html) | The role boundaries this chapter encodes exist to prevent these failure modes | 45 min |
| Breck, Cai, Nielsen, Salib, Sculley — [The ML Test Score (BigData 2017)](https://research.google/pubs/the-ml-test-score-a-rubric-for-ml-production-readiness-and-technical-debt-reduction/) | The checklist that becomes your contracts | 60 min |
| Paleyes, Urma, Lawrence — [Challenges in Deploying Machine Learning (ACM Comput. Surv. 2022, arXiv:2011.09926)](https://arxiv.org/abs/2011.09926) | Where cross-team handoffs break; 100+ case studies | 90 min |
| [MLOps: Continuous Delivery and Automation Pipelines in ML (Google Cloud)](https://cloud.google.com/architecture/mlops-continuous-delivery-and-automation-pipelines-in-machine-learning) | Reference architecture | 60 min |
| [The Machine Learning Reproducibility Checklist (Pineau et al., NeurIPS)](https://www.cs.mcgill.ca/~jpineau/ReproducibilityChecklist.pdf) | The reviewer-facing version of the contracts | 20 min |

## Summary

- CV engineering authors contracts; `ai-infra-ml-platform` and `ai-infra-mlops` implement them. Six contracts: ingest, active-learning pipeline, augmentation / training-data, eval-slice, deployment-gate, monitoring.
- Each contract has fields, cadence, and a signed-off review loop. Contracts live in a shared repo; implementations are PR'd against a specific contract SHA.
- The RACI is clear-cut: CV engineering is **R** for all specs; platform is **R** for data pipelines; MLOps is **R** for model-lifecycle surfaces; product is **A** for user-facing SLAs.
- Validation / CI / observability on contract adherence is not optional — if nobody checks the contract is honoured, the contract is a wish.
- CV engineering **does not** build the DAGs, operate the clusters, maintain the registry, build the rollout mechanics, or page on serving latency.
- The handoff ritual: design doc → peer review → contract PR → implementation PR.
- Cross-cutting: the contracts here are the integration surface with [mod-108 (evaluation / robustness / safety)](../mod-108-cv-evaluation-robustness-and-safety/) downstream.
- Module close: with these contracts, slices, versioned datasets, AL loop, augmentation policy, and synthetic programme in place, the CV portfolio has a data operating system. The rest of the role (modelling depth, deployment-side concerns) sits on top.
