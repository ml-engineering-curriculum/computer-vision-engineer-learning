# mod-101 — The Computer Vision Engineer Role and the Perception-Stack Architecture at Staff Altitude

**Estimated effort:** 10 hours.

**Scope:** Positions the Computer Vision Engineer at level 40 on the level ladder, diagrams the production perception stack end-to-end, names the hand-off contracts to the teams the stack feeds, refreshes the classical-CV vocabulary the role is expected to stay fluent in, maps the vertical breadth and regulatory shape the role is hired across, and sets the paper-reading cadence that keeps the role current.

**Peer / vertical / depth modules.** This module is the orientation layer. It names boundaries that the rest of the curriculum fills in:

- [`mod-102`](../mod-102-deep-cv-architectures-and-pretraining) — deep-CV backbones + pretraining.
- [`mod-103`](../mod-103-detection-segmentation-tracking-production) — detection / segmentation / tracking heads.
- [`mod-104`](../mod-104-3d-vision-nerf-and-gaussian-splatting) — 3D vision, SfM, SLAM, NeRF, Gaussian Splatting.
- [`mod-105`](../mod-105-vision-language-and-multimodal-models) — VLMs.
- [`mod-106`](../mod-106-generative-vision-and-diffusion) — generative vision + diffusion.
- [`mod-107`](../mod-107-cv-data-engineering-and-synthetic-data) — data engineering + synthetic data.
- [`mod-108`](../mod-108-cv-evaluation-robustness-and-safety) — evaluation + robustness + model cards.
- [`mod-109`](../mod-109-cv-model-compression-and-edge-deployment) — compression + edge deployment.
- [`mod-110`](../mod-110-perception-for-autonomous-systems) — AV, robotics, AR/VR verticals.
- [`mod-111`](../mod-111-cv-verticals-medical-geospatial-industrial) — medical, geospatial, industrial verticals.
- [`mod-112`](../mod-112-staff-scope-cv-program-leadership) — program leadership, build-vs-adopt, mentorship.

## Learning objectives

- Position the Computer Vision Engineer (level 40, ML Engineering family) on the level ladder — what this role owns vs. what `senior-ml-engineer` (level 30) already owns, what `staff-ml-engineer` (peer, level 40) carries in parallel, and what `principal-ml-engineer` (level 50) inherits upward.
- Diagram the production perception stack end-to-end — sensor array (RGB + stereo + RGBD + LiDAR + radar + IMU), calibration + synchronisation, preprocessing + augmentation, backbone + task heads, post-processing + tracking + fusion, deployment (cloud + edge), monitoring + retraining — and name the handoff contracts to downstream autonomy / robotics / product / platform teams.
- Read Szeliski (2nd ed., 2022) chapters 1–4 and Forsyth & Ponce as the shared classical-CV vocabulary this role stays fluent in across industries — image formation, geometric camera models, photometric calibration, filtering, features, segmentation fundamentals.
- Cite the vertical breadth the role is hired across — autonomous vehicles, robotics, AR/VR/XR, defense / geospatial, medical imaging, industrial / retail / security — and the regulatory shape that materially bends the engineering per vertical (depth in `mod-110` and `mod-111`).
- Set the paper-reading cadence — CVPR / ICCV / ECCV / NeurIPS / ICLR currency as a staff-altitude obligation (operationalised in `mod-112`).

## Chapters

1. [`01-cv-engineer-role-on-the-level-ladder.md`](01-cv-engineer-role-on-the-level-ladder.md) — the role vs L30 / L40-peer / L50. What it owns, defers, co-signs, and declares out of scope.
2. [`02-production-perception-stack-overview.md`](02-production-perception-stack-overview.md) — the seven-block diagram from sensor array to monitoring + retraining loop.
3. [`03-sensors-calibration-and-synchronisation.md`](03-sensors-calibration-and-synchronisation.md) — the sensor array, intrinsic + extrinsic calibration, time sync, the ISP, online recalibration.
4. [`04-handoff-contracts-with-downstream-teams.md`](04-handoff-contracts-with-downstream-teams.md) — autonomy, robotics, product, platform contracts. Perception-message schema, release-tagged responses, telemetry + model-card surface.
5. [`05-classical-cv-vocabulary-refresh.md`](05-classical-cv-vocabulary-refresh.md) — Szeliski (2nd ed., 2022) chapters 1–4 and Forsyth & Ponce. Image formation, filtering, features, classical segmentation, colour spaces, transformations.
6. [`06-vertical-breadth-and-regulatory-shape.md`](06-vertical-breadth-and-regulatory-shape.md) — AV, robotics, AR/VR/XR, defense / geospatial, medical, industrial / retail / security. The rulebook per vertical and what it bends in the engineering.
7. [`07-paper-reading-cadence-at-staff-altitude.md`](07-paper-reading-cadence-at-staff-altitude.md) — the daily / weekly / per-conference / quarterly / yearly operating model for staying current.

## Exercises

Prompts in [`exercises/`](exercises/). Solutions are not in this repo — they live in the paired [`computer-vision-engineer-solutions`](https://github.com/ml-engineering-curriculum/computer-vision-engineer-solutions) repo, generated separately.

- [`exercise-01-role-scope-and-deferral-contract.md`](exercises/exercise-01-role-scope-and-deferral-contract.md) — author the role-scope + deferral memo for a concrete organisation.
- [`exercise-02-production-perception-stack-block-diagram.md`](exercises/exercise-02-production-perception-stack-block-diagram.md) — draw the perception stack for a chosen vertical and defend the block-level trade-offs.
- [`exercise-03-szeliski-and-forsyth-ponce-foundations-refresh.md`](exercises/exercise-03-szeliski-and-forsyth-ponce-foundations-refresh.md) — a focused reading plan + verifiable short-answer refresher on classical CV.
- [`exercise-04-vertical-breadth-regulatory-shape-map.md`](exercises/exercise-04-vertical-breadth-regulatory-shape-map.md) — pick one vertical and map rulebook → deployment surface → evidence package.

## Labs and quizzes

- [`labs/`](labs/) — long-form hands-on labs (none yet scoped for mod-101; this module's hands-on work is covered by the exercises).
- [`quizzes/`](quizzes/) — knowledge checks (none yet; follow-up autonomous cycle).

## External references

See [`resources.md`](resources.md) for the curated reading + tooling list.
