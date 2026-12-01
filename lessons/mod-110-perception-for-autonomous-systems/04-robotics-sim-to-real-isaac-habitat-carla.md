# Robotics Perception in Simulation — Isaac Sim / Isaac Lab, Habitat, CARLA, and Sim-to-Real

## Why this matters

Robotics perception has a data problem that AV does not: you almost never have enough real-world data. Collecting 10,000 pick-and-place attempts on a real arm takes months and a technician; collecting 10,000 attempts in [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) takes an hour on one GPU. The industry has converged on **simulation-first training with a disciplined sim-to-real pass** as the only viable training regime for anything beyond benchmark-dataset tasks.

This chapter is the robotics-vertical specialisation of [mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md). It goes deeper on the three simulators the role is expected to be fluent in — **Isaac Sim / Isaac Lab** (manipulation + mobile robotics), **AI Habitat** (embodied navigation), **CARLA** (driving simulation) — and on the specific robotics-perception sim-to-real recipe that bridges to real hardware.

Two shipping contexts to keep in mind:

- **Robotic manipulation** (pick / place / assembly / bin-pick). RGB-D wrist cam + overhead cam + optional tactile. 30–120 Hz control rate; perception at ≥30 Hz. The perception primitives: 6-DoF grasp poses, object class + instance pose, affordance / grasp-score maps.
- **Mobile / humanoid robotics**. Multi-camera + optional LiDAR + IMU + proprio. Perception primitives: semantic segmentation (floor / wall / door / graspable), 3D occupancy, VIO / SLAM, dynamic-obstacle tracking.

Both consume the same sim stack.

## NVIDIA Isaac Sim and Isaac Lab

### Isaac Sim — the simulator

[NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) is the GPU-accelerated robotics simulator on [NVIDIA Omniverse](https://www.nvidia.com/en-us/omniverse/). It uses [Universal Scene Description (USD)](https://openusd.org/release/intro.html) as the scene graph (the industry-wide 3D-scene format), [PhysX 5](https://nvidia-omniverse.github.io/PhysX/physx/5.3.0/) for physics, and the Omniverse RTX renderer for path-traced photorealistic rendering.

Why Isaac Sim is the dominant robotics sim today:

- **Scenes compose across tools that speak USD** — Blender, Maya, Unreal Engine 5, and any Omniverse-connected DCC tool can import / export the same scene.
- **Sensor fidelity** — RTX-rendered RGB, instance / semantic segmentation, depth (with configurable noise models), point-cloud LiDAR, IMU, force / torque. All with configurable noise, latency, jitter.
- **[Omniverse Replicator](https://docs.omniverse.nvidia.com/py/replicator/) is first-class for synthetic-data generation** — Python API for domain randomisation (lighting, materials, poses, backgrounds), writer sinks for COCO / KITTI / custom formats, scenario orchestration.
- **GPU-accelerated physics + rendering on the same device** — one GPU runs physics and rendering for 1,000s of parallel environments simultaneously, which is essential for Isaac Lab-style RL.

### Isaac Lab — the modern RL / manipulation training framework

[Isaac Lab](https://isaac-sim.github.io/IsaacLab/) is the NVIDIA-maintained open-source framework for robot learning on top of Isaac Sim. It replaced the earlier [Isaac Gym](https://developer.nvidia.com/isaac-gym) in 2024 for new projects (Isaac Gym is deprecated).

Isaac Lab provides:

- **Massively parallel environments** — hundreds to thousands of environments stepping in lockstep on one GPU. Essential for sample-efficient RL.
- **Standard RL + imitation-learning hooks** into [RL-Games](https://github.com/Denys88/rl_games), [RSL-RL](https://github.com/leggedrobotics/rsl_rl), [SKRL](https://github.com/Toni-SM/skrl), [SB3](https://stable-baselines3.readthedocs.io/).
- **Reference environments** — [Franka Emika Panda](https://frankaemika.github.io/) manipulation, [ANYmal](https://www.anybotics.com/robotics/anymal/) locomotion, Unitree H1 humanoid, Spot locomotion, in-hand dexterity.
- **A deterministic sensor stack** that wraps Isaac Sim's sensor API.

CV-engineer-facing patterns in Isaac Lab:

- **Ground-truth perception generation**: render RGB + depth + semantic + instance + pose at each simulation step, logged alongside the policy trajectory. Replace the vision policy with a learned vision stack later; the GT data is your supervised-learning target.
- **Perception-in-the-loop RL / imitation**: the vision backbone outputs features that feed a policy network; everything trains together. Known tricks: [DAgger](https://arxiv.org/abs/1011.0686)-style imitation from a privileged-state teacher.
- **Domain randomisation inside the environment vectorisation**: 1,000 parallel envs with 1,000 different light + texture + mass + friction samples; the policy sees the full DR distribution every step.

### When to pick Isaac Sim / Isaac Lab

- **Manipulation tasks** (grasping, assembly, dexterous hand) — PhysX contact + RTX rendering combination is the strongest in the ecosystem.
- **Humanoid / quadruped locomotion** (Spot, ANYmal, G1, H1) — Isaac Lab ships reference envs.
- **Synthetic-data generation for an in-house vision stack** — Replicator's randomisation + writer pipeline is specifically designed for this.
- **Multi-robot / fleet** scenarios in warehouse / industrial — Omniverse scene composition is strong for multi-agent.

Trade-offs:

- **GPU-only** — CPU-only RL / IL is not the design centre. You need an NVIDIA GPU; Isaac Lab works well on a single workstation GPU but is at its best on multi-GPU.
- **USD is the forcing function** — your assets need to be USD or convertible. BlenderProc / FBX / glTF paths exist; some asset-conversion pain is normal.
- **Vendor lock-in** — this is an NVIDIA stack. [NVIDIA GR00T](https://developer.nvidia.com/project-gr00t) and the Isaac ecosystem continue to evolve; the pace of change is high.

## AI Habitat

[AI Habitat](https://aihabitat.org/) is Meta's open-source embodied-AI simulator. The stack is [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) (the renderer + physics) + [Habitat-Lab](https://github.com/facebookresearch/habitat-lab) (the embodied-AI training / evaluation framework). The current release line is **Habitat 3.0** ([Puig et al., ICLR 2024, arXiv:2310.13724](https://arxiv.org/abs/2310.13724)) which added humanoids + human-robot interaction, on top of [Habitat 2.0 (Szot et al., NeurIPS 2021, arXiv:2106.14405)](https://arxiv.org/abs/2106.14405) which added physics + mobile manipulation, on top of [Habitat (Savva et al., ICCV 2019, arXiv:1904.01201)](https://arxiv.org/abs/1904.01201) which established the fast-rendering embodied-nav simulator.

What Habitat is good for:

- **Embodied navigation research** — PointNav, ObjectNav, ImageNav, VLN (vision-language navigation) are Habitat's canonical tasks.
- **Photorealistic indoor scenes** at scale — [HM3D](https://aihabitat.org/datasets/hm3d/), [Matterport3D](https://niessner.github.io/Matterport/), [Gibson](http://gibsonenv.stanford.edu/), [Replica](https://github.com/facebookresearch/Replica-Dataset) — thousands of real-scanned indoor environments.
- **Speed at the expense of physical fidelity** — Habitat-Sim can render at 10,000s FPS per GPU for navigation; the trade is simpler physics than Isaac.
- **Human-in-the-loop (Habitat 3.0)** — humanoid policies + robot policies in the same simulation, for HRI research.

When to pick Habitat:

- **Visual navigation / exploration / home-robot embodied tasks**.
- **VLN + agentic embodied** — this is the boundary to [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (peer, level 40); vision-language policies (e.g., [RT-2](https://robotics-transformer2.github.io/), [OpenVLA](https://openvla.github.io/)) often get evaluated in Habitat / similar.
- You need to train on **real-scanned houses / apartments** at scale.

Trade-offs:

- Less realistic manipulation (compared to Isaac Sim).
- Smaller sensor-fidelity knob — Habitat is navigation-centric, not rendering-fidelity-centric.

Open-X-Embodiment, RT-X, Octo, and the VLA family of models often assemble their training sets from Habitat + Isaac + real teleoperated demonstrations; the CV engineer should understand both halves.

## CARLA

[CARLA](https://carla.org/) is the open-source driving simulator covered at breadth in [mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md). In this chapter we treat CARLA as the **go-to open-source platform for AV perception development and sim-to-real driving research**.

Why CARLA still matters for perception training:

- **Full AV sensor suite** — RGB, depth, semantic seg, instance seg, LiDAR, radar, IMU, GNSS — all with configurable noise.
- **Weather + time-of-day + rendering control** — easy domain randomisation across the axes that matter most for AV.
- **[CARLA Leaderboard 2.0](https://leaderboard.carla.org/)** — open end-to-end driving benchmark with a scenario catalogue; used by CVPR AV Challenge entries.
- **Free + open** — no vendor contract.

In the AV production context, CARLA complements rather than replaces the commercial sim stack ([Applied Intuition](https://www.appliedintuition.com/), [Parallel Domain](https://paralleldomain.com/), [Cognata](https://cognata.com/)). The pattern: research + academic baselines in CARLA; production scenario coverage + regulatory evidence in the commercial platform.

## The sim-to-real gap in robotics specifically

[Mod-107 chapter 05](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md) covered the sim-to-real gap at breadth: appearance, content, behaviour. In robotics the **physics gap** gets added and is often decisive.

### The four robotics-specific gaps

1. **Appearance gap**. Sim RGB looks different from real RGB — lighting, materials, lens / sensor noise, motion blur. Addressed with domain randomisation + photoreal rendering.
2. **Physics gap**. Sim contact / friction / inertia / aerodynamics differ from real. Grippers slip differently, cloth folds differently, drones respond to wind differently. The classical paper is [Peng et al., "Sim-to-Real Transfer of Robotic Control with Dynamics Randomization" (ICRA 2018, arXiv:1710.06537)](https://arxiv.org/abs/1710.06537). Addressed with **dynamics randomisation** (sample friction, mass, link inertia, motor latency within a wide distribution) and **system identification** (fit sim parameters to real measurements).
3. **Depth / 3D gap**. Sim RGB-D depth is clean; real RGB-D depth has holes, specular artefacts, multi-path errors on reflective / dark surfaces. Model the noise in sim — [D435-like noise profiles](https://www.intelrealsense.com/sdk-2/) can be approximated with a per-pixel error model derived from a short real-world calibration pass.
4. **Observation-latency gap**. Real sensors have shutter + transmit + process latency; the policy observes the world 10-100 ms stale. Sim defaults often ignore this. Model the latency; your policy should be trained with the latency it will see at deployment.

### The sim-to-real training recipe (robotics specialisation)

Building on the [mod-107 recipe](../mod-107-cv-data-engineering-and-synthetic-data/05-synthetic-data-isaac-sim-carla-and-diffusion.md#the-sim-to-real-transfer-recipe-reference):

1. **System-ID a real asset.** Measure the real robot's kinematic chain, motor latency, friction profile. Load into sim; sim should match the real robot's `urdf` / `usd` within tolerances.
2. **Randomise aggressively within plausibility bounds.** For the appearance axes, wide DR works. For the physics axes, use **narrow randomisation around the system-ID'd value** (friction ∈ [0.6 × μ_real, 1.4 × μ_real]) — infinite DR on physics does not train a controllable policy.
3. **Pretrain in sim** with the DR + noise + latency injected. For vision policies, use a **vision foundation backbone** (DINOv2 from [mod-102](../mod-102-deep-cv-architectures-and-pretraining/), CLIP, SAM encoder) frozen or lightly fine-tuned, not a ViT trained from scratch. The foundation backbone transfers better.
4. **Do a short real-world fine-tune** — 10-100× fewer samples than sim pretraining. For manipulation, 100-1000 real demos through imitation learning typically suffices; for navigation, few-shot adaptation using VIO / metric SLAM anchors.
5. **Audit the sim-to-real transfer**: for a vision model trained on sim, evaluate on a held-out real dataset of the target workcell / environment. Target `accuracy(train-on-sim, test-on-real) / accuracy(train-on-real, test-on-real) > 0.9`.
6. **Version the recipe.** Sim scene version + DR config + physics config + real-demo set + mix ratio = the training recipe. Pin all of it in DVC per [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).

### When real data is unavoidable

Simulation does not substitute for real data in three regimes:

- **Rare long-tail events the simulator does not model** — unusual lighting, wet floors, specific failure modes of real hardware. Real data is needed; the sim DR distribution should be *expanded* to cover the surprise.
- **Real human behaviour** — pedestrians, co-workers, children. Sim humans are approximations; real behaviour statistics have to come from logs.
- **Regulatory validation** — the ML-engineering evidence slice in chapter 06 expects real-world validation data at the deployment ODD. Sim-only does not pass regulatory review.

## The robotics perception primitives

The outputs of a robotics perception stack, by task:

### Manipulation

- **Object class + 6-DoF pose**. Pose networks: [FoundationPose (Wen et al., CVPR 2024, arXiv:2312.08344)](https://arxiv.org/abs/2312.08344) — the current zero-shot RGB-D pose baseline; [GDRNPP](https://github.com/shanice-l/gdrnpp_bop2022) — the long-running BOP-benchmark winner.
- **Grasp pose maps**. 6-DoF grasp candidate detectors: [GraspNet-1Billion / GraspNet-Baseline (Fang et al., CVPR 2020, arXiv:2007.10470)](https://arxiv.org/abs/2007.10470); [Contact-GraspNet (Sundermeyer et al., ICRA 2021, arXiv:2103.14127)](https://arxiv.org/abs/2103.14127).
- **Instance segmentation + depth**. SAM 2 ([mod-103](../mod-103-detection-segmentation-tracking-production/)) + a depth prior ([mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/)).
- **Affordance maps**. "Where to grasp this specific object" — [AffordanceNet](https://arxiv.org/abs/1709.07326), [ManipulaTHOR (Ehsani et al., CVPR 2021, arXiv:2104.11213)](https://arxiv.org/abs/2104.11213) for the training ecosystem.

### Mobile / humanoid

- **Semantic segmentation** at ≥10 Hz over the forward camera.
- **Dense depth / occupancy grid** in a local metric frame.
- **Visual-inertial SLAM / VIO** from [mod-104](../mod-104-3d-vision-nerf-and-gaussian-splatting/) — [ORB-SLAM3](https://github.com/UZ-SLAMLab/ORB_SLAM3), [OpenVINS](https://github.com/rpng/open_vins), or production equivalents.
- **Tracker for dynamic obstacles** — ByteTrack / OC-SORT from [mod-103](../mod-103-detection-segmentation-tracking-production/) adapted to 3D.

### Open-X-Embodiment / VLA — the boundary to the agentic peer

The current research frontier is **vision-language-action (VLA)** models: perception + language + action in one model trained end-to-end on robot data. [RT-2 (Brohan et al., CoRL 2023, arXiv:2307.15818)](https://arxiv.org/abs/2307.15818), [RT-X / Open-X-Embodiment (Padalkar et al., ICRA 2024, arXiv:2310.08864)](https://arxiv.org/abs/2310.08864), [OpenVLA (Kim et al., CoRL 2024, arXiv:2406.09246)](https://arxiv.org/abs/2406.09246), [Octo (Octo Model Team, RSS 2024, arXiv:2405.12213)](https://arxiv.org/abs/2405.12213), [π₀ (Physical Intelligence, 2024)](https://www.physicalintelligence.company/blog/pi0) belong to this family. [NVIDIA Project GR00T (2024)](https://developer.nvidia.com/project-gr00t) packages the humanoid-foundation-model direction.

CV-engineer boundary on VLA:

- **The CV engineer owns the perception primitives** — features, grounded detections, 3D poses, segmentation masks — that feed into the policy backbone.
- **The agentic peer ([`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/), level 40) owns the VLA training and the agent loop** when the VLA is the policy. VLA fine-tuning + reward modelling + the agentic-loop control sits with them.
- **The fine-tuning peer ([`fine-tuning-engineer`](../../../fine-tuning-engineer-learning/), level 30) owns deep VLA post-training** — RLHF-style fine-tuning on robot data, DPO-style preference alignment.

Cite the boundary in the perception contract (chapter 07); don't re-implement the VLA training in the CV track.

## Shipping-level hygiene

- **Version sim assets separately from real data.** Scene v1.4 + DR config v2.1 + real demos v3.0 = recipe v4.2. Trace in DVC.
- **Keep a "real holdout" per robot / per deployment site.** 50-500 real episodes, never used in training, used for the sim-to-real gap audit. Replace when the environment changes.
- **Monitor the DR-fraction in production retrainings.** If each new model needs *more* sim to hit the same real-eval bar, your real data is drifting away from the sim coverage.
- **Legal / IP hygiene** — Isaac Sim assets, Habitat scene scans (e.g., HM3D license: non-commercial for the academic release), CARLA defaults. Catalog per [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md).
- **ODD per robot.** The simulator's ODD is a design parameter; the deployment robot's ODD is what the eval is measured against. If they diverge, retrain or restrict the deployment.

## Where the role draws the line

- **Policy learning / reinforcement learning depth** — the RL training recipe, reward engineering, PPO hyperparameters for a legged-robot locomotion policy — sits with a robot-learning / RL specialist. The CV engineer owns the perception backbone and the vision-related signals into the policy; the policy itself is the roboticist's.
- **Hardware integration** (ROS 2, DDS, Autoware, real-time guarantees, safety-rated controllers) sits with embedded / robotics-integration engineering.
- **Agentic VLA training** sits with `senior-agentic-ai-engineer`.
- **Full safety case for industrial collaborative robots** (ISO 10218, ISO/TS 15066) sits with the FS engineer / functional-safety peer.

The CV engineer **owns**: the perception stack in sim + real, the sim-asset + DR recipe, the sim-to-real audit, the perception-output contract (chapter 07) for the robot.

## Recommended reading before chapter 05

| Reference | Read for | Time |
|---|---|---|
| Tobin et al. — [Domain Randomization (IROS 2017, arXiv:1703.06907)](https://arxiv.org/abs/1703.06907) | The foundational sim-to-real idea (re-read) | 45 min |
| Peng et al. — [Dynamics Randomization (ICRA 2018, arXiv:1710.06537)](https://arxiv.org/abs/1710.06537) | Dynamics-side of sim-to-real | 45 min |
| OpenAI et al. — [Rubik's Cube with a Robot Hand (arXiv:1910.07113)](https://arxiv.org/abs/1910.07113) | Extreme sim-to-real at scale | 60 min |
| Savva et al. — [Habitat (ICCV 2019, arXiv:1904.01201)](https://arxiv.org/abs/1904.01201) | Habitat framing paper | 45 min |
| Puig et al. — [Habitat 3.0 (ICLR 2024, arXiv:2310.13724)](https://arxiv.org/abs/2310.13724) | Modern Habitat with HRI | 45 min |
| Dosovitskiy et al. — [CARLA (CoRL 2017, arXiv:1711.03938)](https://arxiv.org/abs/1711.03938) | CARLA origin paper | 45 min |
| Brohan et al. — [RT-2 (CoRL 2023, arXiv:2307.15818)](https://arxiv.org/abs/2307.15818) | The VLA family | 60 min |
| Padalkar et al. — [RT-X / Open-X-Embodiment (ICRA 2024, arXiv:2310.08864)](https://arxiv.org/abs/2310.08864) | Open-X-Embodiment reference | 60 min |
| [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/) | Shipping-level API | 2 h hands-on |
| [Habitat-Lab documentation](https://github.com/facebookresearch/habitat-lab) | Shipping-level API | 2 h hands-on |

## Summary

- Robotics perception is **simulation-first**. The three simulators to know: **Isaac Sim + Isaac Lab** (manipulation + locomotion + humanoid), **AI Habitat** (embodied navigation), **CARLA** (driving).
- Sim-to-real in robotics has **four gaps**: appearance (DR + photoreal rendering), **physics** (dynamics randomisation + system ID), depth/3D sensor noise, and observation latency. All four need explicit treatment.
- The shipping recipe: **system-ID + DR + sim pretrain + short real fine-tune + sim-to-real gap audit**. Version the recipe; keep a real holdout.
- Robotics perception primitives: **6-DoF pose + grasp maps + semantic segmentation + depth / occupancy + VIO / SLAM**. Use foundation backbones ([DINOv2](https://arxiv.org/abs/2304.07193), [CLIP](https://arxiv.org/abs/2103.00020), [SAM](https://arxiv.org/abs/2304.02643)) as the vision encoder rather than training ViTs from scratch.
- The **VLA boundary** (RT-X / Octo / OpenVLA / π₀) is the handoff to `senior-agentic-ai-engineer`; the CV engineer supplies the perception primitives, the agentic peer owns the policy training.
- Hygiene: version sim + real separately, keep real holdouts, monitor DR-fraction drift, audit licenses, document ODD.
- Next chapter: AR / XR CV — hand / body / eye tracking on-device, SLAM-on-device at XR latency, foveated rendering, the Snapdragon XR2 / Apple Vision deployment target.
