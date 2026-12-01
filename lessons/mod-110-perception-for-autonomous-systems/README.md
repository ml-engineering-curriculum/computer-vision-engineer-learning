# mod-110-perception-for-autonomous-systems: Perception for Autonomous Systems — AV, Robotics, AR-VR

**Estimated effort:** 18 hours.

## Learning objectives

- Ship AV perception — multi-camera + LiDAR + radar sensor fusion on [nuScenes](https://www.nuscenes.org/), [Waymo Open](https://waymo.com/open/), [KITTI](https://www.cvlibs.net/datasets/kitti/), [Argoverse 2](https://www.argoverse.org/av2.html) — covering BEV representations ([BEVFormer](https://arxiv.org/abs/2203.17270), [BEVFusion](https://arxiv.org/abs/2205.13542)), occupancy prediction ([Occ3D](https://arxiv.org/abs/2304.14365) / [OpenOccupancy](https://arxiv.org/abs/2303.03991)), and 3D detection / tracking / motion forecasting at a working depth.
- Ship robotics perception in simulation — [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) / [Isaac Lab](https://isaac-sim.github.io/IsaacLab/), [AI Habitat](https://aihabitat.org/), [CARLA](https://carla.org/) — with sim-to-real transfer anchored to [mod-107](../mod-107-cv-data-engineering-and-synthetic-data/)'s synthetic-data program.
- Ship AR / XR CV — hand tracking, eye tracking, body-pose estimation, SLAM-on-device at XR latency budgets, foveated rendering — citing the deployment-stack constraints from [mod-109](../mod-109-cv-model-compression-and-edge-deployment/).
- Author the AV-vertical ML-engineering slice of the [ISO 26262](https://www.iso.org/standard/68383.html) (functional safety) + [ISO 21448](https://www.iso.org/standard/77490.html) (SOTIF) + [UNECE WP.29 R157 ALKS](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) + [SAE J3016](https://www.sae.org/standards/content/j3016_202104/) evidence package — knowing that full functional-safety-practitioner work sits with a dedicated FS-engineer track.
- Coordinate with the downstream autonomy / robotics-controls team on the perception-contract handoff — this role publishes the perception output API; downstream owns planning / controls.
- Cite the boundary to [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (peer, level 40) on embodied / agentic perception workflows.

## Chapters

1. [The perception-for-autonomous-systems mandate](./01-the-perception-for-autonomous-systems-mandate.md) — why the module exists, the three verticals (AV / robotics / XR), the perception-contract handoff, the FuSa / SOTIF slice boundary.
2. [AV sensor fusion — multi-camera, LiDAR, radar on nuScenes / Waymo / KITTI / Argoverse 2](./02-av-sensor-fusion-datasets-and-calibration.md) — the dataset landscape, extrinsic / intrinsic calibration, time synchronisation, early vs late vs mid fusion.
3. [BEV, occupancy, and 3D detection / tracking / forecasting — BEVFormer, BEVFusion, Occ3D](./03-bev-occupancy-3d-detection-tracking-forecasting.md) — the BEV paradigm, occupancy prediction, 3D detection + tracking + motion forecasting at working depth.
4. [Robotics perception in simulation — Isaac Sim / Isaac Lab / Habitat / CARLA + sim-to-real](./04-robotics-sim-to-real-isaac-habitat-carla.md) — the simulator stack, domain randomisation, sim-to-real transfer carried through from mod-107.
5. [AR / XR CV — hand / eye / body tracking, on-device SLAM, foveated rendering](./05-ar-xr-on-device-perception.md) — the XR latency budget, the on-device perception pipelines, the mod-109 deployment constraints.
6. [The ML-engineering slice of ISO 26262 + ISO 21448 SOTIF + UNECE R157 + SAE J3016](./06-iso-26262-sotif-r157-j3016-engineering-slice.md) — what the CV engineer authors, what the FS-engineer peer owns, what the regulator expects.
7. [The perception-contract handoff to autonomy / robotics-controls](./07-perception-contract-handoff-to-autonomy.md) — the output-API contract, the uncertainty + staleness + lifecycle fields, the embodied / agentic boundary.

## Structure

- `01-…md` … `07-…md`: lecture chapters (above).
- `exercises/`: per-exercise prompts.
- `resources.md`: external references and curated reading list.

## Position in the curriculum

- **Upstream**: [mod-102 (deep CV architectures)](../mod-102-deep-cv-architectures-and-pretraining/) supplies the backbones that become BEV encoders and occupancy heads; [mod-103 (detection / segmentation / tracking)](../mod-103-detection-segmentation-tracking-production/) supplies the 2D detection / segmentation / tracking primitives that get promoted to 3D; [mod-104 (3D vision + SLAM)](../mod-104-3d-vision-nerf-and-gaussian-splatting/) supplies the multi-view geometry, point-cloud networks, and visual-inertial SLAM; [mod-107 (data engineering + synthetic data)](../mod-107-cv-data-engineering-and-synthetic-data/) supplies the sim stack, datasheets, and sim-to-real recipe; [mod-108 (evaluation + robustness + safety)](../mod-108-cv-evaluation-robustness-and-safety/) supplies the eval discipline + model-card / risk-register discipline that the FuSa / SOTIF slice sits inside; [mod-109 (compression + edge deploy)](../mod-109-cv-model-compression-and-edge-deployment/) supplies the Jetson / QNN / Snapdragon XR edge-deploy craft.
- **Downstream**: [mod-111 (CV verticals)](../mod-111-cv-verticals-medical-geospatial-industrial/) handles the non-autonomous verticals (medical / geospatial / industrial); [mod-112 (staff-scope)](../mod-112-staff-scope-cv-program-leadership/) consumes the AV / robotics / XR portfolio-level framing; [project-103](../../projects/project-103-end-to-end-vertical-perception-system/) option A is the AV-perception vertical that composes this module end-to-end.
- **Peer handoffs**: planning / controls / behaviour-prediction authoring → downstream autonomy / robotics-controls team (not an aicg track); deep functional-safety practice (full HARA, ASIL decomposition, safety-case authoring, TÜV / notified-body engagement) → dedicated functional-safety-engineer track (out of aicg scope at this writing); embodied / agentic perception + VLM-as-embodied-policy → [`senior-agentic-ai-engineer`](../../../senior-agentic-ai-engineer-learning/) (peer, level 40); deep SLAM / sensor-fusion kernel craft → [`ai-infra-performance`](../../../ai-infra-performance-learning/) (peer, level 30) when a custom CUDA kernel is justified.
