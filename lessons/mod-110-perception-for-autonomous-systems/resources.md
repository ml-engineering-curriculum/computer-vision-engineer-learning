# Resources for mod-110-perception-for-autonomous-systems

Curated references for the chapters and exercises in this module. Grouped by topic; each entry includes what to read it for.

## The mandate + cross-cutting (chapter 01)

- [SAE J3016 (2021) — Levels of Driving Automation](https://www.sae.org/standards/content/j3016_202104/). The vocabulary every AV conversation uses.
- Caesar et al. — [nuScenes (CVPR 2020, arXiv:1903.11027)](https://arxiv.org/abs/1903.11027). The reference AV multimodal dataset.
- Sun et al. — [Waymo Open Dataset (CVPR 2020, arXiv:1912.04838)](https://arxiv.org/abs/1912.04838). The large-scale AV dataset.
- Wilson et al. — [Argoverse 2 (NeurIPS Datasets 2021, arXiv:2301.00493)](https://arxiv.org/abs/2301.00493). Map-rich + motion-forecasting benchmark.
- Geiger, Lenz, Urtasun — [KITTI (CVPR 2012)](http://www.cvlibs.net/publications/Geiger2012CVPR.pdf). Foundational AV dataset.
- [UN Regulation No. 157 (ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks). First UNECE L3 regulation.
- [ISO 21448:2022 (SOTIF)](https://www.iso.org/standard/77490.html). Safety-of-the-intended-functionality standard.
- [ISO 26262:2018 (Functional Safety)](https://www.iso.org/standard/68383.html). Automotive functional-safety standard.
- [ISO/PAS 8800:2024](https://www.iso.org/standard/83303.html). AI/ML specifics inside automotive FS.
- [OpenXR specification](https://registry.khronos.org/OpenXR/specs/1.1/html/xrspec.html). Cross-vendor XR runtime standard.

## AV datasets + calibration + sync (chapter 02)

### Datasets

- [nuScenes](https://www.nuscenes.org/) + [`nuscenes-devkit`](https://github.com/nutonomy/nuscenes-devkit).
- [Waymo Open Dataset](https://waymo.com/open/) + [`waymo-open-dataset`](https://github.com/waymo-research/waymo-open-dataset).
- [KITTI](https://www.cvlibs.net/datasets/kitti/) + [KITTI-360 (TPAMI 2022, arXiv:2109.13410)](https://arxiv.org/abs/2109.13410).
- [Argoverse 2](https://www.argoverse.org/av2.html) + [`av2-api`](https://github.com/argoverse/av2-api).
- [Lyft Level 5 / Woven](https://woven.toyota/en/perception-dataset).
- [ONCE](https://once-for-auto-driving.github.io/).
- [A2D2 (Audi)](https://www.a2d2.audi/).
- [BDD100K](https://bair.berkeley.edu/blog/2018/05/30/bdd/).
- [Cityscapes](https://www.cityscapes-dataset.com/).
- [Mapillary Vistas](https://www.mapillary.com/dataset/vistas).

### Calibration + sync + tooling

- Zhang — [A Flexible New Technique for Camera Calibration (TPAMI 2000)](https://www.microsoft.com/en-us/research/publication/a-flexible-new-technique-for-camera-calibration/). Canonical camera calibration.
- Furgale, Rehder, Siegwart — [Unified Temporal and Spatial Calibration for Multi-Sensor Systems (IROS 2013)](https://ieeexplore.ieee.org/document/6696514). Camera-IMU + multi-camera calibration.
- Yan et al. — [OpenCalib (arXiv:2205.14087)](https://arxiv.org/abs/2205.14087) + [GitHub](https://github.com/PJLab-ADG/SensorsCalibration). Open-source sensor-calibration toolbox.
- [Kalibr](https://github.com/ethz-asl/kalibr). Multi-camera + camera-IMU + IMU-IMU calibration.
- [OpenCV `calibrateCamera`](https://docs.opencv.org/4.x/d9/d0c/group__calib3d.html). Baseline calibration APIs.
- [`autoware_universe`](https://github.com/autowarefoundation/autoware_universe). Open AV stack with calibration tools.

### Fusion architectures

- Vora et al. — [PointPainting (CVPR 2020, arXiv:1911.10150)](https://arxiv.org/abs/1911.10150). Early fusion painting.
- Wang et al. — [PointAugmenting (CVPR 2021, arXiv:2103.00223)](https://arxiv.org/abs/2103.00223). CNN-feature painting.
- Liu, Tang et al. — [BEVFusion (MIT) (ICRA 2023, arXiv:2205.13542)](https://arxiv.org/abs/2205.13542) + [GitHub](https://github.com/mit-han-lab/bevfusion).
- Liang et al. — [BEVFusion (PKU/A*STAR) (NeurIPS 2022, arXiv:2205.13790)](https://arxiv.org/abs/2205.13790).
- Bai et al. — [TransFusion (CVPR 2022, arXiv:2203.11496)](https://arxiv.org/abs/2203.11496). Transformer-based soft-association fusion.
- Yang et al. — [DeepInteraction (NeurIPS 2022, arXiv:2208.11112)](https://arxiv.org/abs/2208.11112).

### Radar

- Schumann et al. — [RadarScenes (FUSION 2021, arXiv:2104.02493)](https://arxiv.org/abs/2104.02493).
- [CRUW / CRUW3D dataset](https://www.cruwdataset.org/home).
- Yang et al. — [RadarNet (ECCV 2020, arXiv:2007.14366)](https://arxiv.org/abs/2007.14366).
- Kim et al. — [CRAFT (CVPR 2023, arXiv:2209.06535)](https://arxiv.org/abs/2209.06535). Camera-radar BEV fusion.

## BEV + occupancy + 3D detection + tracking (chapter 03)

### BEV encoding

- Philion, Fidler — [Lift, Splat, Shoot (ECCV 2020, arXiv:2008.05711)](https://arxiv.org/abs/2008.05711).
- Huang et al. — [BEVDet (arXiv:2112.11790)](https://arxiv.org/abs/2112.11790).
- Li et al. — [BEVDepth (AAAI 2023, arXiv:2206.10092)](https://arxiv.org/abs/2206.10092).
- Li et al. — [BEVStereo (AAAI 2023, arXiv:2209.10248)](https://arxiv.org/abs/2209.10248).
- Li, Chen, Liang et al. — [BEVFormer (ECCV 2022, arXiv:2203.17270)](https://arxiv.org/abs/2203.17270) + [GitHub](https://github.com/fundamentalvision/BEVFormer).
- Yang et al. — [BEVFormer v2 (arXiv:2211.10439)](https://arxiv.org/abs/2211.10439).
- Wang et al. — [StreamPETR (ICCV 2023, arXiv:2303.11926)](https://arxiv.org/abs/2303.11926).
- Park et al. — [SOLOFusion (arXiv:2210.02443)](https://arxiv.org/abs/2210.02443).
- Zong et al. — [HoP (arXiv:2304.00967)](https://arxiv.org/abs/2304.00967).
- Liu et al. — [PETR (ECCV 2022, arXiv:2203.05625)](https://arxiv.org/abs/2203.05625) + [PETRv2 (ICCV 2023, arXiv:2206.01256)](https://arxiv.org/abs/2206.01256).
- Chen et al. — [FUTR3D (CVPR 2023, arXiv:2203.10642)](https://arxiv.org/abs/2203.10642).
- Yan et al. — [CMT (ICCV 2023, arXiv:2301.01283)](https://arxiv.org/abs/2301.01283).

### 3D detection heads + architectures

- Yin, Zhou, Krähenbühl — [CenterPoint (CVPR 2021, arXiv:2006.11275)](https://arxiv.org/abs/2006.11275).
- Wang et al. — [DETR3D (CoRL 2021, arXiv:2110.06922)](https://arxiv.org/abs/2110.06922).
- Hu et al. — [UniAD (CVPR 2023 Best Paper, arXiv:2212.10156)](https://arxiv.org/abs/2212.10156) + [GitHub](https://github.com/OpenDriveLab/UniAD).

### Multi-object tracking (3D)

- Weng, Wang, Held, Kitani — [AB3DMOT (IROS 2020, arXiv:2008.08063)](https://arxiv.org/abs/2008.08063) + [GitHub](https://github.com/xinshuoweng/AB3DMOT).
- Pang, Li, Chen, Yang — [SimpleTrack (ECCV 2022, arXiv:2111.09621)](https://arxiv.org/abs/2111.09621) + [GitHub](https://github.com/tusen-ai/SimpleTrack).
- Zeng et al. — [MOTR (ECCV 2022, arXiv:2105.03247)](https://arxiv.org/abs/2105.03247).
- Zhang et al. — [MUTR3D (CVPRW 2022, arXiv:2205.00613)](https://arxiv.org/abs/2205.00613).
- Luiten et al. — [HOTA (IJCV 2021, arXiv:2009.07736)](https://arxiv.org/abs/2009.07736). Metric.

### Occupancy prediction

- Tian, Jiang, Yuan et al. — [Occ3D (NeurIPS 2023, arXiv:2304.14365)](https://arxiv.org/abs/2304.14365) + [GitHub](https://github.com/Tsinghua-MARS-Lab/Occ3D).
- Wei et al. — [SurroundOcc (ICCV 2023, arXiv:2303.09551)](https://arxiv.org/abs/2303.09551) + [GitHub](https://github.com/weiyithu/SurroundOcc).
- Wang et al. — [OpenOccupancy (ICCV 2023, arXiv:2303.03991)](https://arxiv.org/abs/2303.03991) + [GitHub](https://github.com/JeffWang987/OpenOccupancy).
- Huang et al. — [TPVFormer (CVPR 2023, arXiv:2302.07817)](https://arxiv.org/abs/2302.07817) + [GitHub](https://github.com/wzzheng/TPVFormer).
- Zhang et al. — [OccFormer (ICCV 2023, arXiv:2304.05316)](https://arxiv.org/abs/2304.05316).
- [CVPR 2023 Autonomous Driving Challenge — Occupancy Track](https://opendrivelab.com/challenge2023/).
- Mahjourian et al. — [Occupancy Flow Fields (CVPR 2022, arXiv:2203.03875)](https://arxiv.org/abs/2203.03875).

### Motion forecasting

- [Argoverse 2 Motion Forecasting benchmark](https://www.argoverse.org/av2.html#forecasting-link).
- [Waymo Motion Prediction Challenge](https://waymo.com/open/challenges/motion-prediction/).
- Ngiam et al. — [Scene Transformer (ICLR 2022, arXiv:2106.08417)](https://arxiv.org/abs/2106.08417).
- Varadarajan et al. — [MultiPath++ (ICRA 2022, arXiv:2111.14973)](https://arxiv.org/abs/2111.14973).
- Nayakanti et al. — [Wayformer (ICRA 2023, arXiv:2207.05844)](https://arxiv.org/abs/2207.05844).
- Shi et al. — [MTR (NeurIPS 2022, arXiv:2209.13508)](https://arxiv.org/abs/2209.13508).
- Zhou et al. — [QCNet (CVPR 2023, arXiv:2306.10508)](https://arxiv.org/abs/2306.10508).

### HD maps + mapless

- Gao et al. — [VectorNet (CVPR 2020, arXiv:2005.04259)](https://arxiv.org/abs/2005.04259).
- Liao et al. — [MapTR (ICLR 2023, arXiv:2208.14437)](https://arxiv.org/abs/2208.14437) + [MapTRv2](https://arxiv.org/abs/2308.05736).
- Liu et al. — [VectorMapNet (ICML 2023, arXiv:2206.08920)](https://arxiv.org/abs/2206.08920).
- Li et al. — [MapNeXt (arXiv:2401.07323)](https://arxiv.org/abs/2401.07323).

### Reference implementations

- [`mmdetection3d`](https://github.com/open-mmlab/mmdetection3d). OpenMMLab 3D-detection framework.
- [`OpenPCDet`](https://github.com/open-mmlab/OpenPCDet). Point-cloud-focused detection framework.
- [`openlanemix / lanegap / DriveLM`](https://github.com/OpenDriveLab/) — OpenDriveLab reference stacks.

## Robotics simulation + sim-to-real (chapter 04)

### Isaac Sim + Isaac Lab

- [NVIDIA Isaac Sim](https://developer.nvidia.com/isaac-sim) + [documentation](https://docs.omniverse.nvidia.com/isaacsim/latest/overview.html).
- [Isaac Lab](https://isaac-sim.github.io/IsaacLab/) + [GitHub](https://github.com/isaac-sim/IsaacLab).
- [Omniverse Replicator](https://docs.omniverse.nvidia.com/py/replicator/).
- [NVIDIA GR00T](https://developer.nvidia.com/project-gr00t). Humanoid foundation-model direction.
- [NVIDIA Drive Sim](https://developer.nvidia.com/drive/simulation).
- [NGC Isaac Sim container](https://catalog.ngc.nvidia.com/orgs/nvidia/containers/isaac-sim).

### Habitat

- [AI Habitat](https://aihabitat.org/) + [Habitat-Sim](https://github.com/facebookresearch/habitat-sim) + [Habitat-Lab](https://github.com/facebookresearch/habitat-lab).
- Savva et al. — [Habitat (ICCV 2019, arXiv:1904.01201)](https://arxiv.org/abs/1904.01201).
- Szot et al. — [Habitat 2.0 (NeurIPS 2021, arXiv:2106.14405)](https://arxiv.org/abs/2106.14405).
- Puig et al. — [Habitat 3.0 (ICLR 2024, arXiv:2310.13724)](https://arxiv.org/abs/2310.13724).
- Scene datasets: [HM3D](https://aihabitat.org/datasets/hm3d/), [Matterport3D](https://niessner.github.io/Matterport/), [Gibson](http://gibsonenv.stanford.edu/), [Replica](https://github.com/facebookresearch/Replica-Dataset).

### CARLA

- [CARLA Simulator](https://carla.org/) + [GitHub](https://github.com/carla-simulator/carla) + [documentation](https://carla.readthedocs.io/en/latest/).
- Dosovitskiy et al. — [CARLA (CoRL 2017, arXiv:1711.03938)](https://arxiv.org/abs/1711.03938).
- [CARLA Leaderboard 2.0](https://leaderboard.carla.org/).
- [CARLA ScenarioRunner](https://github.com/carla-simulator/scenario_runner).

### Commercial AV sim

- [Applied Intuition](https://www.appliedintuition.com/) + [foretify](https://www.appliedintuition.com/foretify).
- [Parallel Domain](https://paralleldomain.com/).
- [Cognata](https://cognata.com/).
- [rFpro](https://rfpro.com/).
- [IPG CarMaker](https://ipg-automotive.com/en/).
- [dSPACE AURELION](https://www.dspace.com/en/pub/home/products/sw/experimentandvisualization/aurelion.cfm).
- [Waymax](https://github.com/waymo-research/waymax) + [Gulino et al. (NeurIPS 2023, arXiv:2310.08710)](https://arxiv.org/abs/2310.08710).

### Sim-to-real foundational

- Tobin et al. — [Domain Randomization (IROS 2017, arXiv:1703.06907)](https://arxiv.org/abs/1703.06907).
- Peng et al. — [Dynamics Randomization (ICRA 2018, arXiv:1710.06537)](https://arxiv.org/abs/1710.06537).
- Sadeghi, Levine — [CAD2RL (RSS 2017, arXiv:1611.04201)](https://arxiv.org/abs/1611.04201).
- Tremblay et al. — [DR for Detection (CVPRW 2018, arXiv:1804.06516)](https://arxiv.org/abs/1804.06516).
- Prakash et al. — [Structured Domain Randomization (ICRA 2019, arXiv:1810.10093)](https://arxiv.org/abs/1810.10093).
- OpenAI et al. — [Solving Rubik's Cube with a Robot Hand (arXiv:1910.07113)](https://arxiv.org/abs/1910.07113).

### Robotics perception primitives + VLA

- Wen et al. — [FoundationPose (CVPR 2024, arXiv:2312.08344)](https://arxiv.org/abs/2312.08344).
- Fang et al. — [GraspNet-1Billion (CVPR 2020, arXiv:2007.10470)](https://arxiv.org/abs/2007.10470).
- Sundermeyer et al. — [Contact-GraspNet (ICRA 2021, arXiv:2103.14127)](https://arxiv.org/abs/2103.14127).
- Brohan et al. — [RT-2 (CoRL 2023, arXiv:2307.15818)](https://arxiv.org/abs/2307.15818).
- Padalkar et al. — [RT-X / Open-X-Embodiment (ICRA 2024, arXiv:2310.08864)](https://arxiv.org/abs/2310.08864).
- Kim et al. — [OpenVLA (CoRL 2024, arXiv:2406.09246)](https://arxiv.org/abs/2406.09246).
- Octo Model Team — [Octo (RSS 2024, arXiv:2405.12213)](https://arxiv.org/abs/2405.12213).
- [Physical Intelligence — π₀ model blog (2024)](https://www.physicalintelligence.company/blog/pi0).

### Other simulators + ecosystem

- [AI2-THOR](https://ai2thor.allenai.org/).
- [MuJoCo](https://mujoco.org/) + [MuJoCo-MJX](https://mujoco.readthedocs.io/en/stable/mjx.html).
- [Gazebo / Ignition](https://gazebosim.org/).
- [BlenderProc](https://github.com/DLR-RM/BlenderProc).
- [OpenSCENARIO (ASAM)](https://www.asam.net/standards/detail/openscenario/) + [OpenDRIVE](https://www.asam.net/standards/detail/opendrive/).

## AR / XR CV on-device (chapter 05)

### Runtimes + platform SDKs

- [OpenXR specification](https://registry.khronos.org/OpenXR/specs/1.1/html/xrspec.html) + [Khronos OpenXR homepage](https://www.khronos.org/openxr/).
- [ARKit](https://developer.apple.com/documentation/arkit).
- [ARCore](https://developers.google.com/ar).
- [WebXR W3C specification](https://www.w3.org/TR/webxr/).

### Hand tracking

- Zhang et al. — [MediaPipe Hands (arXiv:2006.10214)](https://arxiv.org/abs/2006.10214) + [MediaPipe Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker).
- Han et al. — [UmeTrack (SIGGRAPH Asia 2022, arXiv:2211.00770)](https://arxiv.org/abs/2211.00770).
- Romero, Tzionas, Black — [MANO (SIGGRAPH Asia 2017, arXiv:1911.09070)](https://arxiv.org/abs/1911.09070).
- Rong et al. — [FrankMocap (arXiv:2008.08324)](https://arxiv.org/abs/2008.08324).
- Hampali et al. — [HO-3D (CVPR 2020, arXiv:1907.01481)](https://arxiv.org/abs/1907.01481).
- Ohkawa et al. — [AssemblyHands (CVPR 2023, arXiv:2304.12301)](https://arxiv.org/abs/2304.12301).
- Fan et al. — [ARCTIC (CVPR 2023, arXiv:2204.13662)](https://arxiv.org/abs/2204.13662).
- [DexYCB](https://dex-ycb.github.io/).

### Body pose on-device

- Bazarevsky et al. — [BlazePose (arXiv:2006.10204)](https://arxiv.org/abs/2006.10204) + [MediaPipe Pose Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).
- Sun et al. — [HRNet (CVPR 2019, arXiv:1902.09212)](https://arxiv.org/abs/1902.09212).
- Cao et al. — [OpenPose (CVPR 2017, arXiv:1611.08050)](https://arxiv.org/abs/1611.08050).
- [MoveNet (TensorFlow Hub)](https://www.tensorflow.org/hub/tutorials/movenet).
- [RTMPose + MMPose](https://github.com/open-mmlab/mmpose).
- Luo et al. — [KinPoly (NeurIPS 2021, arXiv:2106.05969)](https://arxiv.org/abs/2106.05969).
- Fu et al. — [HumanPlus (arXiv:2406.10454)](https://arxiv.org/abs/2406.10454).

### Eye tracking

- Garbin et al. — [OpenEDS (arXiv:1905.03702)](https://arxiv.org/abs/1905.03702).
- Palmero et al. — [OpenEDS2020 (arXiv:2005.03876)](https://arxiv.org/abs/2005.03876).
- Kothari et al. — [EllSeg (TBIOM 2021, arXiv:2007.09600)](https://arxiv.org/abs/2007.09600).

### Egocentric datasets + Project Aria

- Grauman et al. — [Ego4D (CVPR 2022, arXiv:2110.07058)](https://arxiv.org/abs/2110.07058).
- [Project Aria](https://www.projectaria.com/) + [Aria Everyday Activities](https://www.projectaria.com/datasets/).

### On-device SLAM / VIO

- Campos et al. — [ORB-SLAM3 (TRO 2021, arXiv:2007.11898)](https://arxiv.org/abs/2007.11898) + [GitHub](https://github.com/UZ-SLAMLab/ORB_SLAM3).
- Geneva et al. — [OpenVINS (ICRA 2020)](https://github.com/rpng/open_vins).
- Rosinol et al. — [Kimera (ICRA 2020, arXiv:1910.02490)](https://arxiv.org/abs/1910.02490).
- Teed, Deng — [DROID-SLAM (NeurIPS 2021, arXiv:2108.10869)](https://arxiv.org/abs/2108.10869).

### XR latency framing

- Carmack — [Latency Mitigation Strategies (2013, archived)](https://web.archive.org/web/20150219091307/http://www.altdevblogaday.com/2013/02/22/latency-mitigation-strategies/).

### XR hardware references

- [Snapdragon XR2 Gen 2](https://www.qualcomm.com/products/mobile/snapdragon/xr-vr-ar/snapdragon-xr2-gen-2-platform).
- [Apple Vision Pro](https://www.apple.com/apple-vision-pro/).
- [Meta Quest 3](https://www.meta.com/quest/quest-3/).
- [Microsoft HoloLens 2](https://www.microsoft.com/en-us/hololens).

## ISO 26262 + ISO 21448 + UNECE R157 + J3016 (chapter 06)

### Standards (primary)

- [SAE J3016 (2021)](https://www.sae.org/standards/content/j3016_202104/). Levels of driving automation.
- [ISO 26262:2018](https://www.iso.org/standard/68383.html). Functional safety.
- [ISO 21448:2022 (SOTIF)](https://www.iso.org/standard/77490.html). Safety of the intended functionality.
- [ISO/PAS 8800:2024](https://www.iso.org/standard/83303.html). Road vehicles — Safety and AI.
- [UN R157 (ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks).
- [UN R155 (Cybersecurity)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-155-cyber-security-and-cyber-security).
- [UN R156 (Software Update)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-156-software-update-and-software-update).

### Regional regulators

- [UNECE WP.29 homepage](https://unece.org/transport/vehicle-regulations).
- [NHTSA Automated Driving Systems policy](https://www.nhtsa.gov/automated-driving-systems).
- [NHTSA FMVSS](https://www.nhtsa.gov/laws-regulations/fmvss).
- [NHTSA Pre-Crash Scenario Typology](https://www.nhtsa.gov/).
- [EU AI Act final text](https://artificialintelligenceact.eu/).

### Datasheets + Model Cards

- Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010).
- Mitchell et al. — [Model Cards (FAccT 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993).
- Pushkarna, Zaldivar, Kjartansson — [Data Cards (FAccT 2022, arXiv:2204.01075)](https://arxiv.org/abs/2204.01075).

### Safety-case tooling (adopt, don't author)

- [ANSYS medini analyze](https://www.ansys.com/products/safety-analysis/ansys-medini-analyze).
- [Jama Connect](https://www.jamasoftware.com/).
- [IBM DOORS Next](https://www.ibm.com/products/requirements-management-doors-next).
- [Codebeamer](https://codebeamer.com/).

### ML-safety methodology

- Amodei et al. — [Concrete Problems in AI Safety (arXiv:1606.06565)](https://arxiv.org/abs/1606.06565).
- Hendrycks et al. — [Unsolved Problems in ML Safety (arXiv:2109.13916)](https://arxiv.org/abs/2109.13916).
- Varshney — [Trustworthy ML (book, 2022)](https://trustworthymachinelearning.com/).

## Perception-contract handoff (chapter 07)

- [Protocol Buffers v3 language guide](https://protobuf.dev/programming-guides/proto3/) + [Protobuf 3 spec](https://protobuf.dev/reference/protobuf/proto3-spec/).
- [ROS 2 documentation](https://docs.ros.org/en/rolling/) + [ROS 2 QoS settings](https://docs.ros.org/en/rolling/Concepts/Intermediate/About-Quality-of-Service-Settings.html).
- [Cap'n Proto](https://capnproto.org/).
- [Autoware Universe](https://github.com/autowarefoundation/autoware_universe). Reference AV stack on ROS 2.
- [Semantic Versioning 2.0.0](https://semver.org/).
- Guo et al. — [On Calibration of Modern Neural Networks (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599).
- Kendall, Gal — [What Uncertainties Do We Need (NeurIPS 2017, arXiv:1703.04977)](https://arxiv.org/abs/1703.04977).
- Lakshminarayanan et al. — [Deep Ensembles (NeurIPS 2017, arXiv:1612.01474)](https://arxiv.org/abs/1612.01474).
- Gal, Ghahramani — [Dropout as Bayesian Approximation (ICML 2016, arXiv:1506.02142)](https://arxiv.org/abs/1506.02142).

## Peer-track and internal cross-references

- [mod-101 — role and perception-stack architecture](../mod-101-cv-role-and-perception-stack-architecture/).
- [mod-102 — deep CV architectures + pretraining](../mod-102-deep-cv-architectures-and-pretraining/). Supplies the backbones used by the BEV encoders.
- [mod-103 — detection / segmentation / tracking](../mod-103-detection-segmentation-tracking-production/). Supplies 2D primitives promoted to 3D in BEV.
- [mod-104 — 3D vision + SLAM](../mod-104-3d-vision-nerf-and-gaussian-splatting/). Supplies multi-view geometry, point-cloud networks, visual-inertial SLAM.
- [mod-105 — vision-language models](../mod-105-vision-language-and-multimodal-models/). Supplies VLM / grounding primitives for VLA + agentic perception.
- [mod-107 — CV data engineering + synthetic data](../mod-107-cv-data-engineering-and-synthetic-data/). Supplies the sim stack + Datasheets + sim-to-real baseline recipe.
- [mod-108 — CV evaluation + robustness + safety](../mod-108-cv-evaluation-robustness-and-safety/). Supplies eval + CIs + slicing + robustness + model cards + risk-register discipline.
- [mod-109 — CV model compression + edge deploy](../mod-109-cv-model-compression-and-edge-deployment/). Supplies the Jetson / QNN / Snapdragon XR edge-deploy craft.
- [mod-111 — CV verticals (medical / geospatial / industrial)](../mod-111-cv-verticals-medical-geospatial-industrial/). Non-autonomous verticals; adjacent regulatory framing.
- [mod-112 — staff scope + program leadership](../mod-112-staff-scope-cv-program-leadership/). Consumes the AV / robotics / XR portfolio framing.
- Downstream autonomy / robotics-controls team — consumer of chapter 07's perception-output contract. No aicg track yet.
- Dedicated functional-safety engineer / safety-case author — consumer of chapter 06's ML-engineering evidence slice. No aicg track yet.
- `senior-agentic-ai-engineer` (peer, level 40). Owns VLA / embodied agent policies that consume perception primitives.
- `ai-infra-performance` (peer, level 30). Deep CUDA / TensorRT-plugin / Hexagon-kernel authoring when a custom kernel is justified.
- `ai-infra-mlops` (peer, level 25). Fleet-side model-registry + OTA + monitoring.
- `model-evaluation-engineer` (peer, level 30). Benchmark / statistical / calibration methodology depth.
- `fine-tuning-engineer` (peer, level 30). Deep VLA post-training depth.
