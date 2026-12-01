# The ML-Engineering Slice of ISO 26262 + ISO 21448 SOTIF + UNECE R157 + SAE J3016

## Why this matters

An AV perception stack lives inside a regulated safety case. The safety case is the document (and the process behind the document) that answers the question "how do we know this system is safe to deploy?" and persuades a regulator or notified body of the answer. The document is thousands of pages; the process is a cross-discipline multi-year engineering effort; the authorship spans functional-safety engineers, systems engineers, hardware engineers, compliance engineers, legal, and ML engineers.

**The CV engineer owns a specific slice of that document — the ML-engineering evidence slice.** The slice contains the dataset provenance, the model-training / evaluation reports, the robustness testing, the per-slice fairness analysis, the compressed-model accuracy delta, the deployment-platform numbers, the online monitoring plan, and the mapping of each of those to the safety-requirement they discharge. The slice is not the safety case; it is a sub-folder inside the safety case. But the sub-folder is where ML engineering lives in the regulatory frame, and if it is missing, incomplete, or internally inconsistent, the whole case stalls.

This chapter names the standards, names what the CV engineer authors, names what the FS-engineer peer owns, and sketches the per-document evidence template. It is not a functional-safety course. Full ISO 26262 / ISO 21448 / UNECE R157 / NHTSA / regulatory-submission authorship is the **functional-safety engineer's / safety-case author's** workstream — a dedicated role that aicg has not yet bootstrapped as a learning track. The CV engineer's job is to produce evidence that the FS engineer can package into the case.

## The four standards, and what they are each for

### SAE J3016 — the levels-of-automation vocabulary

[SAE J3016 (2021)](https://www.sae.org/standards/content/j3016_202104/) is the industry-standard taxonomy of driving-automation levels (0-5). It is not a safety standard — it is a **vocabulary standard**. Its purpose is to make "L3", "L4", "ODD", "fallback-ready user", "dynamic driving task (DDT)" mean the same thing across OEMs, regulators, press, and lawyers.

For the CV engineer:

- **J3016 defines the perception requirements upstream.** A system that claims L3 must perform the dynamic driving task without driver supervision within its ODD; the perception stack is what makes that possible. The eval bar inherits from the level + ODD.
- **J3016 defines the fallback expectation.** For L2, the driver is always fallback. For L3, the system requests driver takeover with sufficient lead time. For L4, no human fallback; the system brings the vehicle to a minimum-risk condition.

Chapter 01 established this framing; this chapter uses it as the backdrop for the other three standards.

### ISO 26262 — Functional Safety of E/E systems

[ISO 26262 (2018, second edition, current)](https://www.iso.org/standard/68383.html) is the automotive functional-safety standard. It defines:

- A **lifecycle** (management → system design → hardware → software → production → operation).
- **Hazard Analysis and Risk Assessment (HARA)** — a structured method to identify system-level hazards and classify them by severity (S), exposure (E), and controllability (C).
- **Automotive Safety Integrity Levels (ASIL)** — derived from S×E×C, ranging from ASIL-A (lowest) to ASIL-D (highest).
- **Safety requirements** that cascade from the ASIL to each component.
- **Software + hardware + process rigour** scaled to ASIL (ASIL-D requires formal methods, redundancy, tool qualification).

The problem for ML: ISO 26262 was written for deterministic E/E systems. A ReLU-rich detector is not naturally expressible in the standard's requirement / verification frame. ISO 26262 Part 6 (software development) and Part 10 (guideline) do not know what to do with a neural network.

**The industry response**: [ISO/PAS 8800:2024](https://www.iso.org/standard/83303.html) — a publicly-available specification (PAS) specifically addressing "Road vehicles — Safety and artificial intelligence" — is the current standards vehicle for the ML specifics in automotive safety. It sits alongside ISO 26262 + ISO 21448 and specifies what evidence is expected for AI/ML components. The CV engineer's evidence slice is written against ISO/PAS 8800 + ISO 21448, inside the ISO 26262 lifecycle.

### ISO 21448 SOTIF — Safety Of The Intended Functionality

[ISO 21448 (2022)](https://www.iso.org/standard/77490.html) is the sister standard: "Safety of the intended functionality." Scope: hazards that arise **not from component malfunction** (ISO 26262's territory) but from **functional insufficiency in the presence of foreseeable misuse or triggering conditions**.

SOTIF is the right frame for ML perception. The typical SOTIF failure mode is:

- The sensor was fine.
- The compute was fine.
- Every component is operating as designed.
- The system still mis-perceives the world because the deployed model did not generalise to this triggering scenario.

SOTIF defines:

- **Known safe** (zone 1) — scenarios where the system is demonstrated safe.
- **Known unsafe** (zone 2) — scenarios where the system is known to fail; must be mitigated, excluded from ODD, or handled by a fallback.
- **Unknown unsafe** (zone 3) — the open-world long tail.
- **Unknown safe** (zone 4) — residual untested-but-benign space.

The SOTIF engineering programme spends most of its effort **moving scenarios out of zone 3** by discovering, testing, and covering them — expanding the known-safe / known-unsafe envelope. This is the regulatory frame for every "per-slice eval + corruption suite + scenario catalogue" the CV engineer runs.

### UNECE WP.29 Regulation No. 157 — Automated Lane Keeping Systems

[UNECE Regulation No. 157 (R157 ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) is the first international UNECE-level regulation for a Level-3 automated driving function. Applies to vehicle type approval in UNECE member states (Europe + Japan + Korea + many others; not US — NHTSA regulates in the US).

R157 specifies:

- **ODD constraints** — originally for low-speed lane-keeping on motorways; later amended (R157-05 and beyond) to allow higher-speed operation with specific conditions.
- **Driver availability monitoring** — the system must detect driver readiness to resume control.
- **Minimum safe stop** — if the driver does not resume control, the system must bring the vehicle to a stop safely.
- **Data storage system for automated driving (DSSAD)** — the AV equivalent of a flight recorder; must log system-state transitions.
- **Audit + assessment methodology** — the type approval process the manufacturer must satisfy.

The companion [UN R155 (cybersecurity)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-155-cyber-security-and-cyber-security) and [UN R156 (software update)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-156-software-update-and-software-update) sit alongside R157; together they are the "cybersecurity + software update + automated-driving" UNECE L3 compliance triple.

US framing: [NHTSA FMVSS](https://www.nhtsa.gov/laws-regulations/fmvss) + [FMVSS 127 (AEB)](https://www.federalregister.gov/documents/2024/05/06/2024-08391/federal-motor-vehicle-safety-standards-automatic-emergency-braking-systems-for-light-vehicles) and NHTSA's AV test procedures are the US-side equivalents. China uses [GB/T national standards](https://www.ncsrr.org.cn/). A staff-altitude engineer knows which regime applies to the product.

## What the CV engineer authors — the ML-engineering evidence slice

The CV engineer authors the ML-engineering evidence slice inside the safety case. The slice is a document bundle (or git-tracked folder) containing the following, cross-referenced to the safety-case requirements the FS engineer / safety-case author owns.

### 1. Dataset Datasheets (per dataset)

For every training + evaluation dataset used in a production model, a **Datasheet for Datasets** ([Gebru et al., CACM 2021, arXiv:1803.09010](https://arxiv.org/abs/1803.09010)) per [mod-107 chapter 06](../mod-107-cv-data-engineering-and-synthetic-data/06-dataset-versioning-fiftyone-and-datasheets.md). The regulatory version answers:

- Provenance: where each sample came from, when, under what ODD conditions.
- Labelling: who, inter-rater agreement, adjudication process.
- Licensing + consent: especially for any biometric data.
- Distribution over the deployment ODD: per-class, per-weather, per-time-of-day, per-region, per-scenario-type.
- Known gaps: where the dataset under-represents operating conditions.
- Version + hash (e.g., DVC hash).

The safety case will ask "how do we know the training set covers the deployment ODD?" The Datasheet is the ML engineer's answer.

### 2. Model Cards (per deployed model)

A [Model Card ("Model Cards for Model Reporting", Mitchell et al., FAccT 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) per deployed model (detector, BEV encoder, occupancy head, tracker — each named model). Regulatory content: intended use, operational design domain, performance by relevant slice, known failure modes, out-of-distribution behaviour, uncertainty-calibration status, compressed-model delta against the training-reference, version + hash.

[mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md) is the authoring reference.

### 3. Evaluation report with per-slice breakdowns and CIs

Not "mAP = 0.432." Rather:

- Primary metric (NDS on nuScenes, mAPH on Waymo, or an internal-fleet equivalent) with **bootstrap 95% CIs**.
- **Per-class, per-distance, per-weather, per-time-of-day, per-ODD-slice** decomposition.
- **Per-scenario-catalogue** results — "how does the detector perform on the UNECE R157 scenario category X?"
- **Compressed-model delta** — for every model deployed, the post-compression numbers relative to the uncompressed baseline. From [mod-109](../mod-109-cv-model-compression-and-edge-deployment/).
- **Corruption-robustness table** — Rain / Fog / Night / LowLight / ImageNet-C-style corruptions / adversarial perturbations. From [mod-108 chapter 05](../mod-108-cv-evaluation-robustness-and-safety/05-corruption-robustness-and-distribution-shift.md).

The safety case will ask "is performance adequate for ASIL-X on this hazard?" The eval report is where the ML engineer defends the claim; the FS engineer maps "adequate" to the ASIL target.

### 4. Robustness + adversarial testing results

From [mod-108 chapters 05 + 06](../mod-108-cv-evaluation-robustness-and-safety/). The regulatory version includes:

- **Corruption benchmarks** ([ImageNet-C / Robust-ImageNet / nuScenes-C-equivalents](https://arxiv.org/abs/1903.12261)).
- **Adversarial testing** (NIST AI 100-2 attack taxonomy mapped to the detector's threat model).
- **Simulated-sensor failure testing** — camera-blocked, LiDAR-blinded, radar-interferred.
- **Scenario-based stress tests** — rare scenarios from the ODD catalogue.
- **SOTIF zone-2 / zone-3 mapping** — which failures are now in zone 1 or zone 2, which remain in zone 3.

### 5. Demographic / fairness analysis

For any perception component that distinguishes humans (pedestrian detection, driver-monitoring systems inside the cabin, body-pose tracking), a NIST-FRVT-style demographic performance report per [mod-108 chapter 07](../mod-108-cv-evaluation-robustness-and-safety/07-demographic-fairness-and-nist-frvt.md). Per-skin-tone, per-age-group, per-gender-presentation (where defined), per-mobility-aid-use (cane, wheelchair) performance with CIs.

### 6. Compressed-model + deployment-platform numbers

From [mod-109](../mod-109-cv-model-compression-and-edge-deployment/):

- Quantisation recipe (which rung, calibration-set hash, accuracy-delta report).
- ONNX export contract + runtime target.
- Latency + power numbers on the target compute (Jetson AGX Orin, Qualcomm Snapdragon Ride, custom SoC) at the thermal operating point. p50 / p95 / p99.
- MLPerf-anchored cross-vendor numbers if applicable.

### 7. Online monitoring + model-drift plan

How the deployed model is monitored in-fleet:

- Prediction-distribution monitoring (do outputs drift?).
- Input-distribution monitoring (does the sensor distribution drift?).
- Explicit disagreement-with-redundancy monitor (does the primary mid-fusion disagree with the independent late-fusion chain beyond a threshold?).
- Incident-reporting pipeline — when a real-world event is logged (shadow-mode intervention, safety-driver takeover, near-miss), what triggers an ML-engineering investigation?

### 8. Change-control + re-training policy

Deployed ML models are alive. Every re-training is a change. The evidence slice includes:

- The retraining trigger policy (what causes a retrain).
- The pre-release gate (which metrics must hold; on which datasets).
- The regression-test suite (scenarios the retrained model must still pass).
- The rollback plan.
- Version-pinning + the model-registry pointer (W&B, MLflow, internal).

Software update under [UN R156](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-156-software-update-and-software-update) — the regulator expects a change-management process for the AV software, including the models.

## What the FS engineer / safety-case author owns

The CV engineer does **not** author:

- The **HARA** (hazard analysis + risk assessment). The FS engineer leads, interviewing systems + ML + domain experts.
- The **ASIL decomposition** — how an overall L3-feature ASIL cascades to each sub-component.
- The **safety concept** — the top-down narrative of how the system stays safe.
- The **safety case** itself — the document bundle that argues safety to the regulator.
- The **independent confirmation measures** — ISO 26262 requires evidence that independent parties have reviewed the safety claims; the FS engineer orchestrates.
- **Submission narrative + regulator engagement** — type approval in Europe, NHTSA interactions in the US, GB/T in China. The compliance team runs this, with FS engineering support.

Where the two overlap: the FS engineer **specifies the evidence they need from ML engineering** (which per-slice bars, which robustness results, which monitoring plans). The CV engineer **produces the evidence** and keeps it current. The hand-off is iterative — the FS engineer's HARA surfaces new hazards that cascade into new ML-engineering tests, and the ML engineer's eval surfaces new failure modes that cascade into new SOTIF scenarios.

## The traceability requirement — every ML evidence item maps to a safety requirement

A safety case is a **traced** document. Every claim traces to evidence; every evidence item traces to the claim it discharges. For the ML engineer, this means the evidence slice is **indexed by safety requirement**, not by ML convenience. If the safety case says:

> **SR-PRCP-042**: The perception system shall detect pedestrians at ≥50 m with recall ≥ 0.99 under daylight-dry ODD conditions.

the ML engineer's evidence slice must contain a specifically-named item (`SR-PRCP-042-evidence.md` or similar) that shows the recall-at-50m-daylight-dry number, the dataset slice it was measured on, the CI, and the version-pinned pointer to the model that achieved it. "We generally get good recall on pedestrians" is not an answer.

Tooling: safety-case authoring tools ([ANSYS medini analyze](https://www.ansys.com/products/safety-analysis/ansys-medini-analyze), [Jama Connect](https://www.jamasoftware.com/), [IBM DOORS](https://www.ibm.com/products/requirements-management-doors-next), [Codebeamer](https://codebeamer.com/)) are industry-standard requirement-management tools. The CV engineer does not have to drive these, but every piece of ML evidence should carry an identifier (`SR-PRCP-042`, `SR-OCC-017`, etc.) that the FS engineer can import.

## Common failure patterns on the ML/FS boundary

### 1. "Our model is ASIL-B capable"

A CV engineer cannot unilaterally make this claim. ASIL is a system property derived from the HARA + safety case. The CV engineer can claim "the model achieves recall 0.993 CI [0.991, 0.994] at 50m daylight-dry per nuScenes slice X" — a measurable technical claim. Whether that is **sufficient** for ASIL-B on the hazard the perception discharges is the FS engineer's call, inside the whole case.

### 2. "We passed the scenario catalogue once"

Scenarios are a snapshot. Models retrain; scenarios drift; models regress. A one-time pass is evidence at that point in time. The evidence slice needs the **current pass** against the **current model version** with the **current scenario catalogue**. Automate this as a CI gate.

### 3. "Our eval metric is X, which is good"

ISO 21448 asks "good enough for whom and against what threshold?" A bare metric without a threshold tied to a hazard is a number, not evidence. Every metric in the evidence slice needs a **pass bar** tied to a safety requirement.

### 4. Hidden data leakage into SOTIF scenarios

The SOTIF scenario catalogue often draws from real-world logs. If the same logs were in the training set, your "scenario pass" is a training-set replay. Enforce train / SOTIF-test split provenance; show the proof.

### 5. "We can roll back if it goes wrong"

Fleet rollback has latency; some retrains hit a problem only in rare slices that the pre-release gate missed. The evidence slice's **monitoring + rollback plan** needs real numbers: how long does rollback take; which trigger; who makes the call; what is the user-facing state during rollback.

## Non-AV adjacent frameworks the role will encounter

A CV engineer at a company that spans multiple verticals will see other regulatory frames with analogous structure:

- **Robotics**: [ISO 10218-1/-2 (industrial robots)](https://www.iso.org/standard/73933.html) + [ISO/TS 15066 (collaborative-robot safety)](https://www.iso.org/standard/62996.html) — for industrial manipulators and cobots, not AV.
- **Medical imaging**: [FDA SaMD (Software as a Medical Device)](https://www.fda.gov/medical-devices/software-medical-device-samd) + [GMLP (Good Machine Learning Practice)](https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles) + [PCCP (Predetermined Change Control Plans)](https://www.fda.gov/medical-devices/software-medical-device-samd/marketing-submission-recommendations-predetermined-change-control-plan-artificial) — covered in [mod-111](../mod-111-cv-verticals-medical-geospatial-industrial/).
- **EU AI Act**: [EU AI Act (adopted 2024, effective in phases)](https://artificialintelligenceact.eu/). Horizontal AI regulation; biometric + safety-critical AI systems in Annex III; interacts with sectoral rules like R157. Covered at breadth in [mod-108 chapter 08](../mod-108-cv-evaluation-robustness-and-safety/08-model-cards-dataset-cards-and-risk-register-handoff.md).

The pattern is consistent across frames: the ML engineer authors the evidence slice; a dedicated role (FS engineer, QA regulatory affairs, compliance officer) owns the submission.

## Where the role draws the line — a restatement

- **Authoring**: Datasheets, Model Cards, per-slice evaluation + CIs, robustness + adversarial reports, demographic analysis, compressed-model deployment numbers, monitoring + retraining plan, change-control traceability.
- **Not authoring**: the HARA, ASIL decomposition, safety case, independent-confirmation reports, regulatory-submission narrative. That is the FS engineer's / safety-case author's role.
- **Signing**: an ML evidence slice is **signed by the ML engineer** (or lead) — the engineer attests to the technical correctness of the evidence. The safety case is **signed by the FS engineer / safety manager / CTO** — they attest to the safety claim.

Keep the line clean. A CV engineer who signs safety claims they cannot defend creates a liability cliff. An FS engineer who authors ML evidence they cannot technically defend creates the same cliff.

## Recommended reading before chapter 07

| Reference | Read for | Time |
|---|---|---|
| [SAE J3016 (2021)](https://www.sae.org/standards/content/j3016_202104/) | Level vocabulary; re-read | 60 min |
| [ISO 26262 overview (ISO standard page)](https://www.iso.org/standard/68383.html) | High-level functional-safety framing | 45 min |
| [ISO 21448:2022 overview (ISO standard page)](https://www.iso.org/standard/77490.html) | SOTIF framing | 45 min |
| [ISO/PAS 8800:2024 (ISO standard page)](https://www.iso.org/standard/83303.html) | AI/ML specifics inside automotive FS | 30 min |
| [UN R157 (ALKS)](https://unece.org/transport/documents/2021/03/standards/un-regulation-no-157-automated-lane-keeping-systems-alks) | First UNECE L3 regulation | 90 min skim |
| [UN R155 + R156](https://unece.org/transport/vehicle-regulations) | Companion cybersecurity + software update | 45 min |
| Gebru et al. — [Datasheets for Datasets (CACM 2021, arXiv:1803.09010)](https://arxiv.org/abs/1803.09010) | Datasheet methodology | 45 min |
| Mitchell et al. — [Model Cards (FAccT 2019, arXiv:1810.03993)](https://arxiv.org/abs/1810.03993) | Model-card methodology | 45 min |
| [EU AI Act final text (artificialintelligenceact.eu)](https://artificialintelligenceact.eu/) | Horizontal AI regulation | 90 min skim |
| [NHTSA ADS policy page](https://www.nhtsa.gov/automated-driving-systems) | US-side AV framing | 45 min skim |

## Summary

- The AV regulatory stack is **four standards**: **SAE J3016** (level vocabulary), **ISO 26262** (functional safety — malfunctions), **ISO 21448 SOTIF** (safety of the intended functionality — the ML perception failure frame), and **UNECE R157** (first international L3 regulation). **ISO/PAS 8800** sits between 26262 and 21448 for AI/ML specifics.
- The CV engineer authors the **ML-engineering evidence slice**: Datasheets, Model Cards, per-slice evaluation with CIs, robustness + adversarial reports, demographic analysis, compressed-model numbers, monitoring + change-control plan.
- The CV engineer does **not** author the HARA, ASIL decomposition, safety case, regulator submission narrative. That is the FS engineer's / safety-case author's workstream — a dedicated role aicg has not yet tracked.
- **Traceability** is non-negotiable: every ML evidence item carries a safety-requirement identifier that the FS engineer can import into the safety-case tooling.
- Common failure patterns: unilaterally claiming ASIL capability, one-time scenario passes, metrics without pass bars, hidden data leakage into SOTIF scenarios, rollback plans without latency numbers.
- Adjacent regulatory frames (robotics ISO 10218/15066, medical FDA SaMD, EU AI Act) follow the same structure: ML authors evidence; a dedicated role owns submission.
- Next chapter: the perception-contract handoff to downstream autonomy / robotics-controls / XR-runtime — the typed, versioned API that packages every evidence item above into a consumable output.
