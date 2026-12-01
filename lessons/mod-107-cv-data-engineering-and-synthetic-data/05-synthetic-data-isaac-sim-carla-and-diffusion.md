# Synthetic Data at Programme Scope — Isaac Sim / Omniverse / CARLA / Applied Intuition, Diffusion, and Sim-to-Real

## Why this matters

Some data cannot be collected: the exact pedestrian-stepping-into-an-occluded-crosswalk-on-a-rainy-dusk-with-a-cyclist-swerving event is both low-frequency and safety-critical. Some data can be collected but is prohibitively expensive: labelling 10k instances of a 0.1%-prevalence manufacturing defect requires inspecting 10M parts. Some data is the long tail of a class your detector sees once a month in production.

Synthetic data is the operator you reach for when the real-data acquisition curve bends against you. It comes in two flavours:

1. **Simulator-based synthesis** — a rendering / physics engine produces images with perfect labels, used predominantly for autonomous systems (driving, robotics, aerospace).
2. **Generative-model-based synthesis** — diffusion / GANs produce images from prompts / references, used predominantly for long-tail class augmentation on natural-image recognition tasks.

Both flavours confront the same problem — **the sim-to-real gap** — and the shipping discipline is about explicitly measuring and closing it rather than hoping the gap is small.

## The simulator ecosystem for autonomous systems

### NVIDIA Isaac Sim and Omniverse

[NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) is a GPU-accelerated robotics simulator built on NVIDIA Omniverse. [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) is the modern RL / robotic-manipulation training framework on top of Isaac Sim (it replaces the older Isaac Gym for new projects). Isaac Sim uses **USD** ([Universal Scene Description](https://openusd.org/) — Pixar-originated, now the de facto industry 3D scene format) as its scene graph, which means scenes compose across tools that understand USD.

Pick Isaac Sim when:

- The domain is **robotic manipulation** (pick-and-place, assembly, bin picking) or indoor mobile robotics.
- You need photorealistic rendering via RTX ray-tracing (Omniverse rendering).
- You need accurate contact / physics (PhysX 5) for manipulation tasks.
- You need **domain randomisation** built in — Isaac Sim's [Replicator](https://docs.omniverse.nvidia.com/py/replicator/) framework is specifically designed for synthetic-data generation with randomised lighting, textures, object placements.

### CARLA — the open-source driving simulator

[CARLA](https://carla.org/) is the open-source driving simulator built on Unreal Engine, maintained by the Barcelona Supercomputing Center and partners. [GitHub](https://github.com/carla-simulator/carla). Mature ecosystem: scenario description via OpenSCENARIO / the [CARLA ScenarioRunner](https://github.com/carla-simulator/scenario_runner), map editor, pedestrian / vehicle AI, sensor suite (RGB, depth, semantic seg, instance seg, lidar, radar, IMU, GNSS).

Pick CARLA when:

- The domain is **on-road driving** (ego-vehicle perception, planning, prediction).
- You need **free / open-source** — academic use, open-source stack, no vendor lock-in.
- You are okay with an **engine rebuild cycle** for custom maps / assets (CARLA ships Unreal Engine 4; upgrading to UE5 has been a long multi-release effort).

[CARLA Leaderboard](https://leaderboard.carla.org/) is the public benchmark for end-to-end driving in CARLA; worth knowing exists.

### Applied Intuition and the AV-industry scenario-simulation stack

[Applied Intuition](https://www.appliedintuition.com/) is the industry-standard commercial scenario-simulation platform for autonomous driving. Pairs synthetic-sensor generation with scenario coverage ([foretify](https://www.appliedintuition.com/foretify)) and regression testing. Used by multiple major OEMs. Comparable commercial offerings: [Cognata](https://cognata.com/), [Parallel Domain](https://paralleldomain.com/), [rFpro](https://rfpro.com/), [AVL AVSTAR](https://www.avl.com/), [dSPACE AURELION](https://www.dspace.com/en/pub/home/products/sw/experimentandvisualization/aurelion.cfm), [IPG CarMaker](https://ipg-automotive.com/en/).

Pick Applied Intuition (or a commercial peer) when:

- You are at an AV / ADAS OEM scale (fleet-level deployment, regulatory evidence, large scenario catalogues).
- You need **scenario-coverage tooling** — generative scenario expansion over a parameter space, regression testing across thousands of scenarios.
- The regulatory story matters — [UNECE WP.29](https://unece.org/transport/vehicle-regulations) and NHTSA increasingly reference scenario-based safety assurance.

### Other simulators worth naming

- [AirSim / Microsoft](https://github.com/microsoft/AirSim) — drone / autonomous-vehicle sim; archived in 2022 but widely used in research.
- [LGSVL Simulator](https://github.com/lgsvl/simulator) — autonomous-driving sim from LG; archived 2022; some forks active.
- [Nvidia Drive Sim](https://developer.nvidia.com/drive/simulation) — AV-specific Omniverse-based product.
- [Waymo Open Sim Agents Challenge](https://waymo.com/open/challenges/) — Waymo's agent-simulation research benchmark (using real logs as initial conditions).
- [AI2-THOR](https://ai2thor.allenai.org/) — indoor robotic interaction.
- [Habitat 3.0](https://aihabitat.org/) — Meta's embodied-AI sim.
- [MuJoCo](https://mujoco.org/) — Google DeepMind, now open-source; physics-first; pair with [MuJoCo-MJX](https://mujoco.readthedocs.io/en/stable/mjx.html) for JAX-based batched sim.
- [Gazebo / Ignition](https://gazebosim.org/) — the open-source robotics simulator lineage from Open Robotics / OSRF; strong ROS integration, less photorealism than Isaac Sim.
- [Blender + BlenderProc](https://github.com/DLR-RM/BlenderProc) — scriptable synthetic-data generation on Blender; cheap, flexible, used widely in industrial / warehouse domains.

## The core simulator patterns

Across simulators, three recurring patterns:

### Pattern 1 — Domain randomisation

[Tobin, Fong, Ray, Schneider, Zaremba, Abbeel, "Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World" (IROS 2017, arXiv:1703.06907)](https://arxiv.org/abs/1703.06907) is the foundational paper. The idea: instead of trying to make the simulator photorealistic, **randomise every rendering parameter** (textures, lighting, camera position, object pose) over a very wide range. The hypothesis — borne out empirically — is that a model trained on this distribution learns features invariant to the randomised axes, and the real-world distribution becomes one more sample from the training manifold.

Isaac Sim's Replicator, Blender's BlenderProc, and CARLA's weather / lighting API all implement DR as a first-class flow. The randomisation axes:

- Lighting: sun direction, intensity, ambient colour, HDR environment map.
- Camera: focal length, lens distortion, image noise, motion blur, exposure.
- Materials: BRDFs, albedo noise, specularity, roughness.
- Object pose / count / class ratio.
- Weather (for outdoor): rain, snow, fog, time-of-day.

### Pattern 2 — Structured domain randomisation / scenario-based generation

Pure random DR treats every parameter uniformly. Structured DR constrains the randomisation to **plausible operating-design-domain (ODD) scenarios**. This is the CARLA ScenarioRunner / Applied Intuition approach: define a scenario template ("ego-vehicle approaches a 4-way intersection with a left-turning oncoming vehicle"), parameterise ("oncoming-vehicle speed ∈ [10, 60] mph; turn-radius ∈ [8, 15] m; weather ∈ {clear, light rain, heavy rain}"), and sample scenarios from the parameter space.

Industry references:

- [OpenSCENARIO 1.3 / 2.0 standard (ASAM)](https://www.asam.net/standards/detail/openscenario/) — the scenario-description-format standard adopted across AV sim vendors.
- [OpenDRIVE](https://www.asam.net/standards/detail/opendrive/) — the complementary road-network-description format.
- [NHTSA Pre-Crash Scenario Typology](https://www.nhtsa.gov/) — a published catalogue of US crash scenarios, often used to seed scenario catalogues.

### Pattern 3 — Replay from real logs

Nuclear-grade regression testing uses **real logged trajectories as ground truth**, replays them in the simulator, and injects perturbations (slightly different ego speed, slightly different actor behaviour) to stress-test the perception / planning stack. [Waymax](https://github.com/waymo-research/waymax) ([Gulino et al., "Waymax: An Accelerated, Data-Driven Simulator for Large-Scale Autonomous Driving Research", NeurIPS 2023, arXiv:2310.08710](https://arxiv.org/abs/2310.08710)) is Waymo's open-source reference for this.

## Diffusion-based synthetic data for long-tail classes

Chapter 04's generative-augmentation operator scales to a standalone dataset generation mode:

- For a long-tail class with few labelled examples (`N < ~100`), generate `K · N` diffusion-synthesised images using **DreamBooth / LoRA fine-tune + prompt engineering + ControlNet pose / edge conditioning**.
- Mix the synthetic with the real at a ratio tuned empirically (typically 1:1 to 1:5 synthetic:real; ratios > 5:1 synthetic tend to hurt).

The research:

- [Ruiz et al., "DreamBooth" (CVPR 2023, arXiv:2208.12242)](https://arxiv.org/abs/2208.12242) — per-subject fine-tuning; the technique for teaching a diffusion model a specific visual concept from 3-20 reference images.
- [Hu et al., "LoRA" (ICLR 2022, arXiv:2106.09685)](https://arxiv.org/abs/2106.09685) — the parameter-efficient fine-tuning backbone most adapters use.
- [Zhang, Rao, Agrawala, "ControlNet" (ICCV 2023, arXiv:2302.05543)](https://arxiv.org/abs/2302.05543) — add spatial conditioning (edge, depth, pose) so synthesis respects a known structure.
- [He et al., "Is Synthetic Data from Generative Models Ready for Image Recognition?" (ICLR 2023, arXiv:2210.07574)](https://arxiv.org/abs/2210.07574) — honest "yes, for low-data regimes; no, for replacing full real training sets" assessment.
- [Sariyildiz et al., "Fake it till you make it: Learning transferable representations from synthetic ImageNet clones" (CVPR 2023, arXiv:2212.08420)](https://arxiv.org/abs/2212.08420) — a notable result on diffusion-only ImageNet classifier training.
- [Tian, Fan, Isola, Chang, Krishnan, "StableRep: Synthetic Images from Text-to-Image Models Make Strong Visual Representation Learners" (NeurIPS 2023, arXiv:2306.00984)](https://arxiv.org/abs/2306.00984) — representation learning on purely diffusion-synthesised images.
- [Fan et al., "Scaling Laws of Synthetic Images for Model Training" (CVPR 2024, arXiv:2312.04567)](https://arxiv.org/abs/2312.04567) — scaling-law analysis of real-vs-synthetic data mixing.

Peer-track note: deep DreamBooth / LoRA training recipes hand off to [`fine-tuning-engineer`](../../../) (peer, level 30). This module uses off-the-shelf + light LoRA fine-tune; the deep recipe engineering is the fine-tuning peer's domain.

## The sim-to-real gap — making it explicit and closing it

The sim-to-real gap is the distribution divergence between the simulator's output and real sensor data. Three categories:

1. **Appearance gap** — sim images look different from real images. Textures, lighting, sensor noise, lens characteristics.
2. **Content gap** — sim scenes don't contain the right things. Missing rare actors, wrong class frequencies, wrong co-occurrence statistics.
3. **Behaviour gap** — simulated agents behave differently from real ones. Pedestrians cross streets uniformly rather than with the specific distribution of real pedestrian behaviours.

CV engineering primarily owns the appearance and content gaps; behaviour gap sits more with simulation / planning teams.

### Measuring the gap

You cannot close a gap you don't measure. A shipping sim-to-real programme has three measurements:

1. **Feature-distribution distance** between sim and real, using CLIP / DINOv2 encodings. Metrics: Fréchet-feature distance (FID computed on CLIP features), Maximum Mean Discrepancy (MMD), or KL-divergence on binned feature histograms. Report per-slice (per-weather, per-time-of-day, per-class).
2. **Real-vs-sim slice gap on downstream tasks.** For each slice, report model accuracy when trained on real-only, sim-only, mixed. The sim-to-real transfer goodness = `accuracy(train-on-sim, test-on-real) / accuracy(train-on-real, test-on-real)`. Below 70% is weak; above 90% is strong.
3. **Human review.** Periodically pull 50 sim + 50 real from matched prompts; show them to raters; ask "which is real?" Target failure rate ≥ 40% (humans should struggle to distinguish). This is a cheap shipping sanity check.

### The three recipes for closing the appearance gap

- **Domain randomisation (brute force)** — widen the training distribution until real becomes an in-distribution sample. Works surprisingly well; the Isaac Sim Replicator default workflow.
- **Domain adaptation / neural image translation** — train a GAN or diffusion model to translate sim images to look like real. [CycleGAN](https://arxiv.org/abs/1703.10593), [UNIT / MUNIT](https://arxiv.org/abs/1703.00848), [sim-to-real with diffusion](https://arxiv.org/abs/2305.11260). Legitimate; adds a stage.
- **Photorealistic rendering (RTX / neural rendering)** — close the gap on the rendering side. Isaac Sim's RTX, Omniverse's path-traced renderer, NeRF-rendered background assets. Expensive in iteration time; works well when ODD is narrow.

### The sim-to-real transfer recipe (reference)

A canonical shipping recipe for a detection / segmentation model with simulator-augmented training:

1. **Curate a small, carefully-labelled real-data target** (5-20k images). This is the north star; sim is in service of this.
2. **Generate a large sim dataset** (100k-1M images) with aggressive domain randomisation across appearance axes. Lock scenarios to the ODD.
3. **Pretrain on sim-only**, large enough to converge.
4. **Fine-tune on real** with a lower learning rate (typically 10× lower than sim pretraining), with the real:sim ratio in each batch around 1:3 or 1:1. Mixed-batch training usually beats staged pretrain-then-finetune at matched compute.
5. **Audit the sim-to-real slice gap** after each major sim-recipe change. If it worsens, revert and investigate — usually the DR distribution collapsed toward an artefact.
6. **Keep the recipe versioned.** Sim recipe v1.2 + real set v3.1 + mix ratio 1:3 → model v4.7. Trace it in DVC (chapter 06).

### The sim-to-real research to anchor on

- [Tobin et al., "Domain Randomization" (IROS 2017, arXiv:1703.06907)](https://arxiv.org/abs/1703.06907) — the foundational paper; still cited.
- [Peng, Andrychowicz, Zaremba, Abbeel, "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization" (ICRA 2018, arXiv:1710.06537)](https://arxiv.org/abs/1710.06537) — DR extended to dynamics.
- [Sadeghi, Levine, "CAD2RL: Real Single-Image Flight Without a Single Real Image" (RSS 2017, arXiv:1611.04201)](https://arxiv.org/abs/1611.04201) — early strong sim-to-real result for drone flight.
- [Ros et al., "The SYNTHIA Dataset" (CVPR 2016)](https://synthia-dataset.net/) and [Richter, Vineet, Roth, Koltun, "Playing for Data: Ground Truth from Computer Games / GTA5" (ECCV 2016, arXiv:1608.02192)](https://arxiv.org/abs/1608.02192) — foundational synthetic driving datasets.
- [OpenAI et al., "Solving Rubik's Cube with a Robot Hand" (arXiv:1910.07113)](https://arxiv.org/abs/1910.07113) — extreme domain randomisation at massive scale.
- [Prakash, Debnath, Behl, Jang, Bogomolov, Mahalanobis, "Structured Domain Randomization: Bridging the Reality Gap by Context-Aware Synthetic Data" (ICRA 2019, arXiv:1810.10093)](https://arxiv.org/abs/1810.10093) — SDR formalisation.
- [Tremblay et al., "Training Deep Networks with Synthetic Data: Bridging the Reality Gap by Domain Randomization" (CVPRW 2018, arXiv:1804.06516)](https://arxiv.org/abs/1804.06516) — DR for object detection with strong real-world results.

## Shipping-level programme hygiene

- **Version every synthetic dataset separately** from the real one. "Mixed dataset v4.2" is a tuple of (real v3.1, sim v1.4, mix ratio).
- **Tag synthetic samples**. Every synthetic sample carries `synthetic_source: {sim_v1.4 | sdxl_inpaint_v2.0 | ...}`. FiftyOne fields (chapter 06). This lets you ablate.
- **Monitor synthetic-fraction drift in production**. If retrained models increasingly rely on synthetic data and real accuracy degrades, your sim is drifting.
- **Audit legal / IP of synthesis sources**. Diffusion models have training-corpus concerns; sim models have asset-licence concerns. Catalog by source.
- **Document the ODD / scenario coverage** that the sim data represents. If the ODD changes, the sim data expires.
- **A hard "do not synthesise" list**. Faces of real people, named brands, trademarked vehicles, named children. Depending on jurisdiction and product, these are either prohibited or heavily regulated.

## Recommended reading at engineer depth

| Reference | Read for | Time |
|---|---|---|
| Tobin et al. — [Domain Randomization (IROS 2017, arXiv:1703.06907)](https://arxiv.org/abs/1703.06907) | The foundational sim-to-real idea | 45 min |
| Tremblay et al. — [Training Deep Nets with Synthetic Data via DR (CVPRW 2018, arXiv:1804.06516)](https://arxiv.org/abs/1804.06516) | Strong detection result | 45 min |
| Prakash et al. — [Structured Domain Randomization (ICRA 2019, arXiv:1810.10093)](https://arxiv.org/abs/1810.10093) | The content-structure refinement | 45 min |
| Richter et al. — [Playing for Data / GTA5 (ECCV 2016, arXiv:1608.02192)](https://arxiv.org/abs/1608.02192) | The game-engine synthetic ancestor | 30 min |
| He et al. — [Is Synthetic Data Ready for Image Recognition (ICLR 2023, arXiv:2210.07574)](https://arxiv.org/abs/2210.07574) | Honest assessment of diffusion aug | 60 min |
| Azizi et al. — [Synthetic Data Improves ImageNet (TMLR 2023, arXiv:2304.08466)](https://arxiv.org/abs/2304.08466) | A strong positive case | 60 min |
| Fan et al. — [Scaling Laws of Synthetic Images (CVPR 2024, arXiv:2312.04567)](https://arxiv.org/abs/2312.04567) | Real:synthetic ratio intuition | 60 min |
| [NVIDIA Isaac Sim documentation](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html) | Shipping-level API familiarity | 2 h hands-on |
| [CARLA documentation](https://carla.readthedocs.io/en/latest/) | The open AV simulator | 2 h hands-on |
| [OpenSCENARIO 1.3 standard (ASAM)](https://www.asam.net/standards/detail/openscenario/) | Industry scenario-description standard | 90 min |
| Gulino et al. — [Waymax (NeurIPS 2023, arXiv:2310.08710)](https://arxiv.org/abs/2310.08710) | Log-replay simulator pattern | 45 min |

## Summary

- **Simulator-based synthesis** (Isaac Sim / Omniverse / CARLA / Applied Intuition) is the dominant path for autonomous systems. Open-source default: CARLA for on-road, Isaac Sim for robotics. Commercial default: Applied Intuition (or peers) at OEM scale.
- **Diffusion-based synthesis** is the dominant path for long-tail class augmentation on natural images. Mix 1:1 to 1:5 synthetic:real; deeper fine-tuning recipes (DreamBooth / LoRA) hand off to `fine-tuning-engineer`.
- The **sim-to-real gap** is three gaps — appearance, content, behaviour. Measure feature-distribution distance, real-vs-sim slice-task accuracy, and human-review failure rate.
- Closing the appearance gap: **domain randomisation** (cheap, strong), **domain adaptation / neural translation** (stronger, more stages), **photorealistic rendering** (highest quality, highest cost).
- The **sim-to-real transfer recipe**: real target → large sim pretraining → mixed real:sim fine-tune → slice-gap audit → versioned recipe.
- Programme hygiene: version synthetic separately, tag synthetic samples, audit synthesis sources for legal / IP, document the ODD, maintain a do-not-synthesise list.
- Next chapter: dataset versioning, analysis, and governance — DVC + FiftyOne + Datasheets-for-Datasets.
