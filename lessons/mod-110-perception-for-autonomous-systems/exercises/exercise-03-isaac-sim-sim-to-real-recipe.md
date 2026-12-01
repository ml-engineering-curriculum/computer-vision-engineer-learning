# exercise-03: Isaac Sim Sim-to-Real Recipe

**Estimated effort:** 4 hours.

## Objective

Set up a **synthetic-data pipeline in [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) / [Isaac Lab](https://isaac-sim.github.io/IsaacLab/)** for a bounded robotics perception task, train a vision model on the synthetic data with domain randomisation, evaluate on a held-out real-world set (or a plausibly-real surrogate), and author a defended **sim-to-real recipe document** that measures and reports the sim-to-real gap. The exercise exercises chapter 04 (robotics sim-to-real) and inherits the sim-to-real audit discipline from [mod-107 chapter 05](../../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md).

## Prerequisites

- Chapters 01 + 04 of this module; mod-107 chapter 05 for the sim-to-real baseline.
- Isaac Sim installed (local Workstation install, or the [`isaac-sim` container on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim)).
- Optional: Isaac Lab installed for the RL / IL pattern (not required for this exercise; the exercise is perception-centric).
- An NVIDIA GPU with ≥12 GB VRAM for rendering + training. The reference scene can be scoped to fit.
- A small **real-world eval set** for the chosen task — either (a) 50-200 real-world photos you collect yourself with a phone camera matching the sim scene, or (b) an open RGB-D dataset matching the task (e.g., [YCB-Video](https://rse-lab.cs.washington.edu/projects/posecnn/) for object pose, [NYU Depth V2](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) for indoor segmentation).

## Problem statement

### Part 1 — pick a bounded task

Pick **one** of the following tasks, scoped to be completable in the budget:

- **Task A: Tabletop object classification / bounding-box detection.** Scene: a tabletop with 3–5 objects from a known class set (cup / bottle / box / book / fruit). Goal: detect + classify.
- **Task B: Floor-level obstacle semantic segmentation.** Scene: an indoor floor with assorted obstacles (toys / bags / wires / chairs). Goal: semantic segmentation of "drivable floor" vs "obstacle" vs "wall."
- **Task C: 6-DoF object pose estimation.** Scene: a single textured target object on a tabletop in a known object pose. Goal: estimate `(R, t)` from a single RGB frame.

Pick one; stay with it. Do not scope-creep across tasks.

### Part 2 — build the Isaac Sim synthetic generation pipeline

Use [Omniverse Replicator](https://docs.omniverse.nvidia.com/py/replicator/) (the Isaac Sim synthetic-data framework) to:

1. **Author a USD scene** that contains the task's required assets. Reuse [Omniverse / Isaac Sim stock assets](https://docs.omniverse.nvidia.com/isaacsim/latest/isaac_assets.html) where possible; convert simple OBJ / glTF external assets to USD as needed.
2. **Set up domain randomisation** across at least these axes:
   - **Lighting** — sun angle (where applicable), ambient intensity, HDR environment map.
   - **Materials / textures** — albedo, roughness, specularity on at least 3 object categories.
   - **Camera** — focal length (± 20%), camera pose (SE(3) with bounded extents), image noise.
   - **Objects** — pose (SE(3)), count where variable, class presence.
   - **Background** — environment-map sampling from at least 5 HDRs.
3. **Generate 10,000 synthetic samples** with ground-truth labels appropriate to the task (2D boxes + class, segmentation masks, or 6-DoF poses). Save in a format your trainer accepts (COCO JSON is fine for detection + segmentation; `.npy` per-sample for pose).
4. **Visualise a random 20-sample grid** to sanity-check that DR is actually randomising and ground-truth labels are correct.

### Part 3 — train the vision model

Train a **foundation-backbone-anchored** vision model on the 10k synthetic samples:

- Backbone: [DINOv2-base](https://github.com/facebookresearch/dinov2) frozen or lightly fine-tuned, or [SAM encoder](https://github.com/facebookresearch/segment-anything) encoder frozen.
- Task head: appropriate to the task (detection head via `mmdet`, segmentation via `mmsegmentation`, pose head via a simple 6-DoF regression).
- Train to convergence on the synthetic set.
- Report in-sim val accuracy.

### Part 4 — evaluate on real + measure the sim-to-real gap

On your real-world eval set (50-200 samples):

1. **Zero-shot sim-to-real**: evaluate the sim-trained model on real without any fine-tuning. Report task-appropriate metrics with bootstrap 95% CIs.
2. **Sim-to-real gap**: `metric(sim_only, real_test) / metric(real_sota, real_test)`. If you don't have a real-SOTA number, compare against a pretrained-only (zero-task-specific-training) backbone baseline on the real set.
3. **Short real fine-tune**: hold out at least half the real set; fine-tune on the remaining real samples (say 30 samples) with a small LR; re-evaluate on the held-out real set. Report the sim-pretrain + real-fine-tune number.
4. **DR ablation**: train a second model variant with **no / minimal DR** (lights fixed, textures fixed). Compare to the DR variant on real-eval. Report the gap.

### Part 5 — the recipe document

Write `sim_to_real_recipe.md`:

- Task description + Operational Design Domain (ODD) you are claiming the recipe covers.
- The USD scene manifest (asset list, origins, licenses).
- The DR configuration (axes + distributions) in YAML, pinned.
- The training recipe (backbone, head, hyperparameters, compute).
- **Three metric rows**:
  - sim-only → sim-eval
  - sim-only → real-eval (the headline sim-to-real number)
  - sim-pretrain + real-fine-tune → real-eval
- **DR ablation table** (full DR vs minimal DR on real-eval).
- **Sim-to-real gap number** with the calculation shown.
- **Three failure cases** you observed on real-eval and your analysis of each (appearance gap? content gap? real-world lighting outside the DR distribution?).
- **One "rejected recipe variant"** — a DR configuration or training variant you tried and didn't ship, with the measured reason.
- **Legal / IP hygiene note**: licenses of every asset used (Isaac Sim stock, any imported model, any HDRI). Call out any non-commercial restrictions.

### Part 6 — the sim-to-real audit plan

Half-page plan for how you would **continuously monitor** the sim-to-real gap once this recipe is in production:

- What feature-distribution metric (FID on DINOv2 features, MMD on CLIP features) would you track?
- How often? On what sample size?
- What triggers a retrain?
- Where in the perception-contract (chapter 07) would you expose a "degraded due to sim-to-real drift" signal?

## Requirements

1. **Pinned task** — one of A / B / C, stated at the top of the report.
2. **Working Isaac Sim pipeline** — a script or `.py` / `.usd` scene that reproducibly generates the synthetic set.
3. **At least 5 DR axes** exercised with explicit distribution bounds.
4. **10k synthetic samples** generated and used in training.
5. **Real-world eval set** of ≥50 samples with labels (ground-truth).
6. **Four model runs**: full-DR sim-only, minimal-DR sim-only, full-DR + real-fine-tune, (optional) real-only baseline.
7. **Bootstrap 95% CIs** on all real-eval numbers.
8. **Sim-to-real gap number** with calculation.
9. **Recipe document** with ODD, DR config, training, metrics, failures, honest reject.
10. **Monitoring plan** half-page.

## Starter guidance

- **Isaac Sim can be heavy to spin up.** The [`Isaac Sim 4.x` container on NGC](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim) is often the lowest-friction path. Workstation install works but has bigger dependency surface.
- **Start with Replicator's reference examples**. [`replicator-composer`](https://docs.omniverse.nvidia.com/py/replicator/) ships a car / warehouse / factory tabletop demo; fork one.
- **Start with Task A or B**; Task C (6-DoF pose) is harder because of the real-world eval set's difficulty.
- **For the real eval set**, collecting 100 phone photos of a tabletop under varied lighting is enough for Task A/B; for Task C, you need a 6-DoF pose labelled set — reuse YCB-Video or similar.
- **Use a frozen foundation backbone.** Training a ViT from scratch on 10k samples will under-fit. DINOv2 or SAM encoder frozen + a small head gets you 80% of the real-eval performance at 20% of the compute.
- **Visualise 20 random synthetic samples before training**. If the DR distribution has collapsed (all cups suddenly look identical because a texture is stuck), you'll see it here, not in the eval report.
- **Keep the DR axes documented**. A "we randomised everything" claim is not auditable; a YAML listing `lighting.sun_elevation ∈ Uniform(10°, 80°)` is.
- **Document license obligations**. Several Isaac Sim stock assets have specific redistribution terms; mod-107 chapter 06's Datasheets discipline applies.

## Acceptance criteria

A reviewer can:

1. Run the Isaac Sim pipeline and generate a small subset of the 10k samples (full re-generation may take hours).
2. Open `sim_to_real_recipe.md` and find the task, ODD, DR axes, training recipe, metrics table, DR ablation, and honest reject.
3. Compute the sim-to-real gap from the reported numbers and recover the reported gap value.
4. Find the monitoring plan and understand how drift would be detected in production.
5. Audit the asset-license table and confirm every asset used has a license entry.

Self-check: ask a colleague who has not read the exercise to look at the real-eval scores and say whether they would deploy this model. If their answer is "I don't know what ODD this is supposed to cover," tighten the ODD statement.

## Stretch goals

- **Add dynamics randomisation** — object masses, frictions, physics-material parameters varied in Replicator. Report whether it affects your appearance-focused tasks (hint: it shouldn't for Task A/B).
- **Add a diffusion-based augmentation pass** per mod-107 chapter 05 — apply [ControlNet](https://arxiv.org/abs/2302.05543) + SDXL to shade the sim renders toward real-photo distribution. Report the real-eval delta.
- **Add [Habitat 3.0](https://aihabitat.org/)** as a second simulator; compare the sim-to-real performance when training on Habitat vs Isaac for the same task. Document which wins and hypothesise why.
- **Evaluate the model on a shifted real-world set** (different room / lighting / object skin) and report the drop. This is your "zone-3 SOTIF" preview for chapter 06.
- **File the kernel ask**: profile the training loop, identify the slowest op, and sketch (don't implement) the custom-kernel request you would file to `ai-infra-performance` (peer).
- **Ship it through TensorRT on a Jetson Orin** — compile the chosen model, run eval on the Jetson, report latency + accuracy at a pinned power mode. Tie back to mod-109.
