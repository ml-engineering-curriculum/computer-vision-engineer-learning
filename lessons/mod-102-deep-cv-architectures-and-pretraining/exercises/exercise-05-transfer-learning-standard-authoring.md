# exercise-05: Transfer-Learning Standard Authoring

**Estimated effort:** 2 hours.

## Objective

Author the **transfer-learning standard** for a specific organisational scenario — the one-to-two-page document that pins the default backbone per task family, the pinned pretraining weights per backbone, and the default fine-tune template per regime (chapter 06's template). This is the artefact a staff-altitude CV Engineer leaves behind so that every downstream team starts from the same defaults and deviations happen on purpose rather than by accident.

## Prerequisites

- Chapters 01-06 of this module.
- [`CURRICULUM.md`](../../../CURRICULUM.md) — peer-role names used in the governance section.
- The `timm` / `torchvision` / Hugging Face weight catalogues (you will cite specific tags).

## Problem statement

Pick **one** organisational scenario below. Write the transfer-learning standard for it.

- **A. Series B autonomous-trucking startup.** 28 engineers; two on-truck perception surfaces (Jetson AGX Orin on primary and a DLA-fallback ECU). Perception tasks: 2D + 3D detection, segmentation, tracking, depth, occupancy. Data: hundreds of thousands of hours of driving data, 40M labelled frames. Training compute budget: ~100k A100-hours per quarter for *all* ML training. You are the first L40 hire.
- **B. FAANG-scale AR/XR org.** 12 engineers on the perception sub-team; shipping on-device scene understanding for a next-generation headset (Snapdragon-class NPU). Tasks: 3D hand/eye/body tracking, depth from monocular + stereo, visual-inertial SLAM, scene segmentation, embedding extraction for retrieval. Data: licensed + synthetic + Captures pipelines, plus proprietary interior-scene corpus of ~5M images. Training compute is centrally allocated; 40-200k A100-hours per quarter depending on cycle.
- **C. Medical-imaging SaaS at Series C.** Four L30 engineers; FDA-cleared SaMD product for radiology triage (chest X-ray + abdominal CT). Tasks: multi-label classification, 3D segmentation, triage ranking. Data: 2M labelled studies under DICOM, specific hospital-site partitions; some sites prohibit model export. Training compute: ~15k A100-hours per quarter.
- **D. Defense / geospatial programme.** Six engineers L25-L30; cloud + air-gapped edge. Tasks: object detection on satellite imagery (Sentinel-2, Planet, Maxar), change detection, super-resolution. Data: terabyte-scale of imagery, strict access controls; synthetic data from simulators accepted. Training compute: ~8k A100-hours per quarter on-prem GPUs; no cloud bursting.

## Requirements

Your standard must contain, at minimum:

1. **Header.** One sentence pinning the scope: "CV Transfer-Learning Standard for <org> — owner, reviewers, refresh cadence, version."
2. **Section 1 — default backbones per task family.** A table with at least **six rows** covering the task families that are actually in scope for your scenario. For each, name the default backbone and at least one surface-sensitive override.
3. **Section 2 — pinned pretraining weights per backbone.** For every backbone listed in Section 1, name the exact `timm` tag, `torchvision` weights enum, or Hugging Face checkpoint. Include the pretraining-data source (ImageNet-1k vs 22k vs JFT vs LVD-142M vs in-house). At least **two rows** should be DINOv2 variants where chapter 04's logic applies to your scenario. For cases where you recommend pretraining your own, include a placeholder slot with the "will produce" caveat.
4. **Section 3 — default fine-tune template per regime.** Point at three fine-tune templates (classification, ViT, dense-prediction) by version tag; note the varies-per-task knobs (chapter 05).
5. **Section 4 — when to pretrain your own.** Apply chapter 04's three-condition test to your scenario. Which task families in your scenario pass the test (if any)? Which do not? Name specific tasks.
6. **Section 5 — governance.** Who approves deviations, where the registry-enforcement lives, who co-signs. Name peer roles by name from [`CURRICULUM.md`](../../../CURRICULUM.md).
7. **Section 6 — refresh cadence.** When is the next refresh? What events trigger an out-of-cycle refresh (new SOTA paper, vendor firmware change, downstream-team feedback)?
8. **Section 7 — out of scope.** What this standard does *not* cover (VLM post-training, diffusion post-training, 3D / NeRF — each pointed at its own owner / module).

Length: two pages maximum. If it is longer, you are over-scoping.

## Starter guidance

- Chapter 06 ships the template. Copy it into your working file and specialise the rows for your scenario.
- Do not just list every backbone from chapter 01 / 02. A standard is specifically a *selection*. Each row should earn its slot by representing a concrete task family in your scenario.
- Cite exact weight tags. `"some DINOv2 model"` is wrong; `"timm: vit_large_patch14_dinov2.lvd142m"` is right. Pin the registry schema in the "pinned weights" table.
- For scenario B (XR) and scenario C (medical): some open weights may have licensing restrictions that block commercial deployment. Note where this applies and what you would substitute.
- For scenario D (defense / air-gapped): the "pin the open weights" default is still correct in most cells, but the registry flow has to explicitly bridge the air gap. Note it in Section 5.
- Treat the "when to pretrain your own" section seriously. For scenario B's AR/XR interior-scene corpus, the three-condition test may well pass — write that out explicitly, with the training-pipeline-engineer handoff pointed at exercise 06.
- The out-of-scope section is as important as the in-scope one. It says "I draw the line here; the VLM standard is written by X; the diffusion standard is written by Y." That is the staff-altitude move.

## Acceptance criteria

The standard is complete when a reviewer can:

- Identify the scenario and the shape of the organisation in under 60 seconds from the header.
- Look up the default backbone for any task family the organisation ships, and get a concrete answer.
- Look up the exact pretraining weights for any listed backbone and get a tag they could paste into `timm.create_model()`.
- Identify where the deviation process lives and who approves one.
- Trace every backbone + weights choice to a chapter in this module (01 / 02 / 03 / 04) or to the chapter 06 template.
- See the three-condition test from chapter 04 explicitly applied to the scenario (even if the answer is "no in-house pretraining this year for any task family").

A self-check: hand the standard to another CV Engineer who has not read your scenario description. Ask them to tell you what the organisation does. If the standard is correct, they should be able to describe the surface mix (cloud / edge / mobile) and the task mix (detection / segmentation / etc.) from the standard alone.

## Stretch goals

- Write the **registry-enforcement rule** as a pseudocode snippet: "if upload.starting_weights not in registry.pinned_weights and not upload.deviation_review.approved: reject." This moves the standard from a document to an enforceable policy.
- For scenario B (XR) or D (geospatial): write the **in-house pretraining proposal** that chapter 04's three-condition-test justifies — one page with scope, budget, data volume, expected downstream wins, and the handoff to `training-pipeline-engineer`. This previews exercise 06.
- Write the **first quarterly refresh** memo (even if dated hypothetically): what changed in the field, which rows of the standard are on the review list, and which rows are confirmed unchanged.
- Add a **deprecation table** — which backbones, pretraining weights, or fine-tune templates are "sunsetting this quarter, do not start new projects on them." A staff-altitude standard says what to leave *behind* as explicitly as what to adopt.
