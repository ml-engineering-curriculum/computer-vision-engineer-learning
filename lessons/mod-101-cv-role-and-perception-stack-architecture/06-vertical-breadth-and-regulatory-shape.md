# Vertical Breadth and Regulatory Shape

## Why this matters

A staff-altitude Computer Vision Engineer is hired across half a dozen industries, and the title carries the same job description in each one: ship the perception stack from chapters 02–04. What differs is the *regulatory and operational shape* that materially bends the engineering — the latency budget, the evidence package, the acceptable failure mode, the legal exposure. If you move from retail CV to AV perception without updating your mental model of that shape, you will either over-engineer or (far worse) under-engineer the stack.

This chapter is a *map* of the verticals and the regulations that bend each one. It is deliberately a map rather than a textbook: the depth lives in `mod-110` (perception for autonomous systems — AV, robotics, AR/VR) and `mod-111` (medical, geospatial, industrial / retail / security). The point of this chapter is that a CV Engineer entering a new vertical can orient quickly — know what rulebook applies, which peer owns the regulatory depth, and what shape their evidence package should take.

## The six verticals the role is hired across

Posting evidence from autonomy, robotics, AR/VR/XR, defense, medical, and industrial employers converges on six recurring verticals (see [`README.md`](../../README.md) for example employers in each):

| Vertical | Representative employers | Dominant deployment surface |
|---|---|---|
| **Autonomous vehicles** | Tesla, Waymo, Zoox, Aurora, PlusAI, Applied Intuition | Embedded automotive compute, 360° sensor suite, real-time |
| **Robotics** | Figure, 1X, Agility, Skydio, Boston Dynamics | Jetson / x86 on-robot, RGBD + stereo + IMU, real-time |
| **AR / VR / XR** | Meta Reality Labs, Snap AR, Apple Vision Products Group, Niantic, Magic Leap | Mobile SoC + NPU, low power, strict latency (≤ 20 ms motion-to-photon) |
| **Defense / geospatial** | Anduril, Shield AI, Planet, Maxar, Capella, Palantir Mission | Mixed cloud + air-gapped edge, satellite + UAV + ground sensors |
| **Medical imaging** | Intuitive Surgical, Verily, Paige, PathAI, Viz.ai, Tempus | Cloud + hospital-on-prem; DICOM; FDA SaMD regulated |
| **Industrial / retail / security** | Standard AI, Trigo, Verkada, Motorola Solutions Avigilon, Cognex | IP-camera fleet + edge gateway + cloud analytics |

The engineering is 80% shared across these columns (chapters 02–04 of this module apply to all six). The last 20% is where the regulatory and operational shape bends the work.

## Autonomous vehicles

**Shape:** Safety of life. Real-time. Multi-sensor fusion is non-negotiable. Evidence packages are mandatory for public-road deployment.

**Key standards (studied at engineering depth in `mod-110`):**

- **[ISO 26262](https://www.iso.org/standard/68383.html)** — "Road vehicles — Functional safety." Defines ASIL (Automotive Safety Integrity Level) A–D, hazard analysis and risk assessment (HARA), safety case structure.
- **[ISO 21448](https://www.iso.org/standard/77490.html) (SOTIF — Safety Of The Intended Functionality)** — covers functional safety of ML-driven systems where "no fault" still leads to insufficient performance. The standard most directly relevant to CV at the ML level.
- **[UNECE WP.29 R157](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) (ALKS — Automated Lane Keeping Systems)** — type-approval for Level-3 automated lane-keeping; prescriptive scenarios the perception stack must handle.
- **[SAE J3016](https://www.sae.org/standards/content/j3016_202104/)** — the 0–5 driving-automation level taxonomy. Shapes the deployment conversation.

**What bends the perception engineering:**

- **Bounded latency.** Sub-100 ms end-to-end perception budgets are typical, often tighter.
- **Multi-modal fusion.** BEVFormer / BEVFusion / occupancy prediction over camera + LiDAR + radar. Covered in `mod-110`.
- **Benchmark discipline.** [nuScenes](https://www.nuscenes.org/), [Waymo Open Dataset](https://waymo.com/open/), [KITTI](https://www.cvlibs.net/datasets/kitti/), [Argoverse 2](https://www.argoverse.org/av2.html) are the shared reference datasets.
- **Evidence slice.** The CV Engineer authors the ML-engineering evidence for the SOTIF + ISO 26262 safety case — per-slice eval, operational-design-domain (ODD) coverage, known-failure catalogue, residual-risk register. Deep functional-safety-practitioner leadership is handed out of this track.

## Robotics

**Shape:** Perception → controls loop. Sim-to-real transfer. Mixed-modal sensor suites. Less heavily regulated than AV, but industrial-robot-safety standards apply.

**Key standards:**

- **ISO 10218 and ISO/TS 15066** — industrial and collaborative-robot safety. Scopes the human-robot-interaction envelope.
- **ISO 13482** — personal-care robots (home / assistive).
- **FDA SaMD** applies when a robot is a medical device (e.g., surgical robotics — Intuitive Surgical).

**What bends the perception engineering:**

- **Sim-to-real.** Training in [NVIDIA Isaac Sim / Isaac Lab](https://developer.nvidia.com/isaac/sim), [AI Habitat](https://aihabitat.org/), [Mujoco MJX](https://mujoco.readthedocs.io/en/stable/mjx.html), [CARLA](https://carla.readthedocs.io/) for aerial robotics; closing the real-world gap with domain randomisation and real-world fine-tunes. `mod-110` covers this.
- **High-rate ego-motion + VIO.** The robot's state estimator consumes the perception stack as a sensor. Visual-inertial odometry + SLAM depth lives in `mod-104`.
- **Grasping and manipulation handoffs.** Perception produces grasp candidates, affordance maps, or object-pose estimates for the manipulation planner (chapter 04 contract template covers this).
- **Smaller safety envelopes than AV.** A tabletop robot can fail non-fatally; the evidence package is often lighter than ISO 26262.

## AR / VR / XR

**Shape:** Latency-first, power-constrained, on-device. Biometric privacy attracts regulation. Comfort is the product constraint.

**Key standards:**

- **[EU AI Act (Reg. 2024/1689)](https://eur-lex.europa.eu/eli/reg/2024/1689/oj)** — Article 5 prohibits certain biometric categorisation and real-time remote biometric identification for law enforcement; Annex III lists high-risk use cases that may include emotion-recognition and biometric categorisation.
- **GDPR** — biometric data is special-category personal data under Article 9.
- **COPPA, VPPA, state biometric statutes** (Illinois BIPA, Texas CUBI, Washington) — matter for US deployments.

**What bends the perception engineering:**

- **Strict motion-to-photon latency** — rough target of ≤ 20 ms for head-mounted VR to avoid simulator sickness; mobile-AR budgets are similarly tight.
- **On-device inference.** Qualcomm Hexagon, Apple Neural Engine (Core ML + MLX), ARM Mali NPUs, mobile GPUs. See `mod-109` for the compression + export stack.
- **Core tasks.** Hand / eye / body-pose tracking, SLAM-on-device, environment understanding (scene segmentation, surface detection), foveated rendering, passthrough reprojection. Covered in `mod-110`.
- **Biometric privacy.** On-device processing, feature-vector redaction, consent flows, auditable data deletion.

## Defense / geospatial / remote sensing

**Shape:** Mixed sensor families (satellite, UAV, ground); classified / air-gapped deployments; different evidence shape than commercial.

**Key standards and considerations:**

- **ITAR / EAR** — export controls on dual-use technologies, including some CV algorithms applied to military targets.
- **[OSCAL / NIST SP 800-53](https://csrc.nist.gov/projects/risk-management/sp800-53-controls/release-search#!/control?version=5.1) + FedRAMP + IL5/IL6** — US federal authorisation frameworks for cloud deployments.
- **ISO/IEC 27001** — information security baseline for most commercial customers.
- **AUKUS, NATO STANAGs** — interoperability standards for allied systems.

**What bends the perception engineering:**

- **Geospatial-specific pipelines.** Sentinel-2, Landsat, Maxar, Planet, Capella imagery; change detection; super-resolution; segment-anything-on-maps ([SAMGeo](https://samgeo.gishub.org/)). Covered in `mod-111`.
- **Deployment constraints.** Air-gapped, offline, constrained-bandwidth. OTA model updates may be impossible; releases are USB-stick-and-SOP.
- **Classified training data.** Datasets, models, and evaluation reports may themselves be classified. The CV Engineer may author a cleared engineering process they cannot discuss outside the compartment.
- **Dual-use consideration.** The EU AI Act exempts systems developed or used exclusively for military purposes (Art. 2(3)); other jurisdictions are less permissive. This is not a trivial corner — consult legal.

## Medical imaging

**Shape:** Regulated as a medical device. Evidence package is extensive and formal. FDA (US) + EU MDR / IVDR + national regulators depending on market.

**Key standards (studied at engineering depth in `mod-111`):**

- **[FDA GMLP — Good Machine Learning Practice guiding principles](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles)** — joint FDA / Health Canada / MHRA document; shapes ML-engineering evidence for medical SaMD.
- **FDA SaMD framework** — "Software as a Medical Device" classification and oversight.
- **FDA PCCP ([Predetermined Change Control Plan](https://www.fda.gov/medical-devices/software-medical-device-samd/marketing-submission-recommendations-predetermined-change-control-plan-artificial-intelligencemachine))** — the mechanism for approving a plan for post-market model updates without a new submission per retrain.
- **IEC 62304** — medical-device software lifecycle.
- **ISO 14971** — risk management for medical devices.
- **DICOM, HL7 FHIR** — imaging + clinical-data interchange standards.
- **EU MDR (2017/745), IVDR (2017/746)** — EU regulatory frameworks; most imaging AI is MDR.
- **HIPAA (US), GDPR (EU)** — patient-data privacy.

**What bends the perception engineering:**

- **Tooling.** [MONAI](https://docs.monai.io/) + [nnU-Net](https://arxiv.org/abs/1904.08128) are the standards for medical 3D segmentation; [DICOM](https://www.dicomstandard.org/) is the input format.
- **Extensive evidence.** Pre-submission intended-use statement, risk analysis, clinical-performance evaluation, software-development lifecycle evidence, post-market surveillance plan.
- **Shift in evaluation emphasis.** Beyond Dice / HD95 / mAP, medical evaluations require clinical performance, intra-reader / inter-reader concordance, prospective validation, and subgroup equity. `mod-108` covers the methodology; `mod-111` applies it in the medical shape.
- **Hard limit on scope.** The CV Engineer authors the ML-engineering evidence slice. Regulatory-affairs leadership (510(k) / De Novo / PMA submission authoring) is explicitly handed out of this track.

## Industrial / retail / security

**Shape:** Commercial CV with growing regulatory exposure (biometrics, surveillance). Lighter than medical or AV, but materially more than consumer apps.

**Key standards:**

- **EU AI Act** — Article 5 bans for certain real-time remote biometric identification by law enforcement in publicly accessible spaces (with exceptions); Annex III high-risk categories for employment, education, essential services, migration, law enforcement.
- **Illinois BIPA, Texas CUBI, Washington biometric statutes, NYC Local Law 144** — state / city US laws on biometric and automated-decision use.
- **[NIST FRVT](https://www.nist.gov/programs-projects/face-technology-evaluations-fte)** — the de facto evaluation framework for face recognition; demographic reporting required for credibility.
- **UL 3400 series** — physical-security product safety.

**What bends the perception engineering:**

- **Core tasks.** Face recognition (NIST FRVT reporting), person re-identification, pose and intent recognition, retail-shopper tracking, defect detection, intrusion detection, anomaly detection ([PatchCore](https://arxiv.org/abs/2106.08265), [PaDiM](https://arxiv.org/abs/2011.08785)). Covered in `mod-111`.
- **Privacy engineering.** On-camera redaction of faces and plates; edge-only processing where the regulation requires it; auditable data retention + deletion.
- **Demographic audit discipline.** `mod-108` covers the methodology; `mod-111` covers the vertical reporting requirements.

## The vertical move: a mental model

When a staff-altitude CV Engineer moves between verticals the mental checklist is:

1. **Which rulebook applies?** AV → ISO 26262 + SOTIF + UNECE R157. Medical → FDA GMLP + SaMD + PCCP (US) or MDR (EU). AR/XR → biometric-privacy frameworks. Defense → ITAR / FedRAMP / air-gap. Industrial → AI Act + state biometric statutes. Robotics → ISO 10218 or SaMD if applicable.
2. **Which peer owns the regulatory depth?** The CV Engineer authors the *ML-engineering slice* of the evidence. Functional-safety-practitioner / regulatory-affairs / information-security peers own the rest. Name them in the role-scope memo (chapter 01).
3. **What bends the stack?** Latency budget, deployment surface, sensor mix, evidence package, allowable failure mode. Those four axes are enough to spec the per-vertical work.
4. **What is the shared vocabulary?** Chapters 02–04 of this module still apply. The architecture is 80% the same.
5. **What are the vertical datasets and tooling?** nuScenes / Waymo / KITTI for AV; MONAI + nnU-Net for medical; Sentinel-2 / Planet / Maxar for geospatial; NIST FRVT for face. Fluency here is a vertical-move cost.

## Summary

- The CV Engineer is hired across six recurring verticals: AV, robotics, AR/VR/XR, defense / geospatial, medical, industrial / retail / security.
- The engineering is ~80% shared (chapters 02–04). The per-vertical ~20% is bent by latency budget, deployment surface, sensor mix, evidence package, and allowable failure mode.
- Each vertical has a named rulebook — ISO 26262 + SOTIF + UNECE R157 (AV); ISO 10218 / 13482 (robotics); EU AI Act + GDPR (AR/XR biometrics); ITAR + FedRAMP + air-gap (defense); FDA GMLP + SaMD + PCCP + MDR (medical); AI Act + state biometric statutes + NIST FRVT (industrial / retail / security).
- The CV Engineer owns the ML-engineering slice of the evidence package in every vertical. Functional-safety, regulatory-affairs, and information-security leadership are handed to peer or specialist tracks.
- Depth lives in `mod-110` (AV + robotics + AR/VR) and `mod-111` (medical + geospatial + industrial). This chapter is the map; exercise 04 asks you to stake out one row of it in detail.
