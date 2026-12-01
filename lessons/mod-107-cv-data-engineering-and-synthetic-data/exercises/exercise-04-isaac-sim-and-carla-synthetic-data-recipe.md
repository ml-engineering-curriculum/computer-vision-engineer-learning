# exercise-04: Isaac Sim / CARLA Synthetic-Data Recipe

**Estimated effort:** 3 hours.

## Objective

Design the **synthetic-data recipe** for a specific autonomous-systems perception problem, pick between Isaac Sim / Omniverse and CARLA, generate a small synthetic dataset, and lay out the **sim-to-real transfer plan**. The exercise exercises the chapter-05 skills: scenario / ODD authoring, domain-randomisation parameter choice, and the sim-to-real audit.

The deliverable is a recipe document plus a working proof-of-concept — not a fully productionised sim programme. A reviewer should be able to read the recipe and reproduce a small synthetic dataset end-to-end.

## Prerequisites

- Chapter 05 of this module (synthetic data and sim-to-real).
- Access to either [Isaac Sim](https://developer.nvidia.com/isaac-sim) (requires an NVIDIA RTX GPU; free licence for individuals via the [NGC catalog](https://catalog.ngc.nvidia.com/) or the Omniverse launcher) **or** [CARLA](https://carla.org/) (runs on Linux, Windows, or in a headless Docker container — `nvidia/cuda`-based). If neither simulator is available on your hardware, you may substitute [BlenderProc](https://github.com/DLR-RM/BlenderProc) and clearly say so in your writeup.
- `numpy`, `opencv-python`, `pillow`, `fiftyone`, `open_clip_torch` for the audit.
- A real target dataset (chapter 05 recipe step 1). [KITTI](https://www.cvlibs.net/datasets/kitti/) 1000-image subset, [BDD100K](https://bdd-data.berkeley.edu/) subset, or any permission-friendly on-road dataset works.

> Note: This exercise is deliberately infrastructure-heavy. If simulator setup takes more than an hour of configuration on your hardware, swap to BlenderProc and reduce the scenario scope. The engineering content is in the **recipe design and the sim-to-real audit**, not in the install.

## Problem statement

### Part 1 — Pick a scenario and author the ODD (`odd.md`)

Pick a **narrow, well-defined** scenario. Examples:

- "Ego-vehicle approaches an unsignalised 4-way intersection with one left-turning oncoming vehicle, in daylight, dry weather."
- "Mobile robot picks up one of three box types from a conveyor in indoor lighting."
- "Drone identifies a defect in a solar-panel array under direct sunlight."

Write the ODD / scenario specification:

1. **Scope**. The task (detection / segmentation / classification), the target sensor (RGB camera resolution, FOV, mount), the use case.
2. **ODD parameters**. For each parameter, the range: ego speed, oncoming-speed, lighting, weather, surface, object placement, camera pose jitter. Pin exact ranges; vague ranges ("night-ish") are useless to a simulation engineer.
3. **Classes to label**. Each class the perception model must detect in this scenario.
4. **Out-of-scope**. What this scenario does NOT cover. Important for downstream slice definitions.

### Part 2 — Simulator pick + justification (`simulator_choice.md`, ≤ ½ page)

Pick Isaac Sim or CARLA. Defend the pick against the chapter-05 rubric:

- If **on-road driving** → CARLA default; Isaac Sim viable for indoor.
- If **indoor robotics / manipulation** → Isaac Sim default.
- Consider: availability on your hardware, licence terms, your ODD alignment with the simulator's built-in assets, ease of randomisation.

### Part 3 — Domain-randomisation parameter list (`dr_params.yaml`)

Write the randomisation parameter list in YAML:

```yaml
dr_version: 0.1.0
scenario_id: intersection_lefturn_dry_daylight
seeds: 500  # number of scenario instances to generate
randomisation:
  weather:
    cloudiness: [0.0, 0.4]      # fraction
    precipitation: 0.0           # locked for this ODD
  lighting:
    sun_azimuth_deg: [60, 300]
    sun_altitude_deg: [15, 65]
  ego:
    speed_mps: [8.0, 14.0]
    camera_pitch_deg: [-2.0, 2.0]
    camera_yaw_deg: [-1.5, 1.5]
  oncoming_vehicle:
    speed_mps: [5.0, 20.0]
    model: ["sedan", "suv", "pickup", "van"]   # categorical
  pedestrian_count: [0, 3]
  background_actors:
    vehicles: [0, 8]
    pedestrians: [0, 6]
```

### Part 4 — Generate a small synthetic dataset

Use the simulator's scripting API ([Isaac Sim Replicator](https://docs.omniverse.nvidia.com/py/replicator/) / [CARLA Python API](https://carla.readthedocs.io/en/latest/python_api/) / BlenderProc) to generate **200 synthetic RGB frames with ground-truth annotations** (2D bounding boxes for all actors in the camera frame, with class labels and KITTI-style truncation / occlusion flags).

Store under `synth_v0_1_0/` with:

- `images/*.png` — the RGB frames.
- `annotations/instances.json` — COCO-format annotations.
- `metadata.json` — per-frame: scenario seed, dr parameters sampled, simulator version SHA.
- `dr_params.yaml` — the Part 3 file.
- `odd.md` — the Part 1 file.

### Part 5 — The sim-to-real audit (`sim_to_real_audit.md`)

Load both the synthetic dataset and a 200-image **real** subset of your target dataset into FiftyOne. Then:

1. **Visual inspection.** Generate a side-by-side 4×2 grid of 4 random-matched synthetic + real images. Save as `audit/side_by_side.png`.
2. **Feature-space drift.** Compute CLIP ViT-L/14 embeddings for all 200 synthetic + 200 real images via `fiftyone-brain`'s `compute_embeddings`. Then run `compute_visualization` (UMAP), colour by `source ∈ {sim, real}`. Save as `audit/umap.png`. Qualitatively: do the clusters overlap or separate?
3. **Numerical drift.** Compute CLIP-feature Fréchet distance between the two sets (reuse the code from exercise-03). Report the number.
4. **Class-balance check.** Per class, the fraction of instances in sim and real. Is any class systematically over- or under-represented?

Half-page writeup of the audit findings with each observation tied to a concrete fix (widen the DR range, add more actor variety, reduce exposure variance, add a style-transfer / neural-translation step).

### Part 6 — The sim-to-real transfer recipe (`transfer_recipe.md`, ≤ 1 page)

Write out the chapter-05 reference recipe adapted to your setup:

1. The real target set (link to it, size, licence).
2. The synthetic set (your `synth_v0_1_0`).
3. The pretraining step: what model, what hyperparameters, what epochs on sim-only.
4. The fine-tuning step: real:sim batch ratio (default: 1:3), learning-rate schedule.
5. The audit cadence: when you re-run Part 5.
6. The versioning plan: how `synth_v0_1_x` and `mixed_v0_x` get bumped.
7. The **expected sim-to-real slice-gap**: what number would you call "shippable"?

You are **not** required to run the full training in this exercise; the recipe is the deliverable.

## Requirements

1. **`odd.md`**, **`simulator_choice.md`**, **`dr_params.yaml`**, **`transfer_recipe.md`** — the four documents.
2. **`synth_v0_1_0/`** with 200 rendered RGB images + COCO annotations + metadata.
3. **`sim_to_real_audit.md`** with the three audit results and the fix-list.
4. **A reproducible generation script** (`scripts/generate_synth.py` or a `.usd` scene file + Replicator script) — someone should be able to regenerate the 200 frames with a fixed seed.
5. **A `README.md`** linking all artefacts.

## Starter guidance

- Keep the scenario **narrow**. 200 frames of one well-randomised scenario tells you more than 2000 frames of three loose scenarios.
- Isaac Sim's [Replicator writer](https://docs.omniverse.nvidia.com/extensions/latest/ext_replicator/randomizer_examples.html) handles automatic annotation (bounding boxes, semantic segmentation, depth) if you set up the writers correctly. Don't hand-code the labels.
- CARLA's [sensor.other.camera + sensor.camera.semantic_segmentation](https://carla.readthedocs.io/en/latest/ref_sensors/) is the equivalent flow. The [CARLA data-collection sample scripts](https://github.com/carla-simulator/carla/tree/master/PythonAPI/examples) are a good reference.
- BlenderProc fallback: [the `examples/` directory](https://github.com/DLR-RM/BlenderProc/tree/main/examples) has indoor-scene randomisation templates.
- For the UMAP visualisation, [`fiftyone-brain.compute_visualization`](https://docs.voxel51.com/user_guide/brain.html#visualizing-datasets) is the one-liner. If you don't want to install FiftyOne, `umap-learn` + matplotlib works.
- The CLIP-Fréchet-distance number is domain-specific. Pre-compute the baseline distance between two random subsets of the *real* set — that's your noise floor.
- If your audit comes back with totally-separate clusters in UMAP, that is **the point of the exercise**. Don't force the drift down; document it as a known gap and specify the fix in the transfer recipe.

## Acceptance criteria

A reviewer can:

1. Read `odd.md` and know exactly what the scenario does and doesn't cover.
2. See the 200 synthetic images with annotations loadable in FiftyOne (or a provided viewer).
3. Read the audit markdown, see the three numerical and qualitative results, and agree with the proposed fixes.
4. Read the transfer recipe and reconstruct the training plan.
5. Rerun the synthesis script with a different seed and get a different (but ODD-consistent) 200-frame output.

Self-check: in two sentences, explain *why* a sim dataset with low CLIP-Fréchet distance to real can still fail at downstream transfer, and what second audit would catch it. If you cannot, re-read chapter 05's "measuring the gap" section.

## Stretch goals

- **Train the baseline from the recipe.** Run Part 6 steps 3-4 end-to-end on YOLOv8n or Faster R-CNN R50-FPN. Compare real-only vs sim-pretrain-plus-real-finetune on your test slices. Expect the gain to be modest for a small sim set but nonzero if the DR is wide.
- **Scale up.** Generate 2000 frames across 10 ODDs (combinations of weather + lighting + actor-count). Measure how the sim-to-real audit changes with scale.
- **Add a weather-change scenario.** Generate the same 200 frames under cloudy, rainy, and foggy conditions. Audit per-weather slice. Which slice has the biggest sim-to-real gap?
- **Point-cloud / semantic-seg output.** CARLA's `semantic_segmentation` camera + `ray_cast_semantic` lidar produce labelled lidar / seg data. Generate these for a subset.
- **OpenSCENARIO export.** Author the scenario as an [OpenSCENARIO 1.3](https://www.asam.net/standards/detail/openscenario/) XML file; run it through CARLA ScenarioRunner. Industry-standard interoperability.
- **Neural image translation.** Train a small [CycleGAN](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix) or use an SDXL img2img model to translate sim images to look more like real. Re-audit. Expect feature-space-distance improvement; validate it carries over to downstream accuracy.
- **A Datasheet for the synthetic set.** Anticipate exercise-06 by writing a Datasheet-for-Datasets markdown for `synth_v0_1_0`. Motivation / Composition / Collection (which is now "generation") / Uses / Distribution / Maintenance.
