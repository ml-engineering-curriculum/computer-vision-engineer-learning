# The Perception-Contract Handoff to Autonomy / Robotics-Controls / XR Runtime

## Why this matters

Everything in this module — the datasets, the BEV fusion, the occupancy head, the sim-to-real recipe, the on-device SLAM, the ISO 21448 evidence — collapses into one deliverable at the handoff boundary: **a typed, versioned, schema-validated perception-output contract**. Chapter 01 established the framing: the CV engineer publishes the API; downstream (planner / controls / behaviour-prediction / XR runtime / embodied agent) consumes it.

The contract is not a `model(image) → boxes` call. It is a documented, version-controlled interface with:

- A typed schema per message (classes, 3D poses, occupancy grid, semantic masks).
- Explicit uncertainty fields — predictive confidence per detection, class-conditional, with calibration status.
- Explicit **staleness / lifecycle** fields — when was this track first seen, when was it last observed, what is the age of the underlying sensor sample.
- Explicit **sensor-of-origin + sensor-health** fields — the planner can downweight a track derived from a degraded sensor.
- A **versioned schema** — breaking changes bump the schema version; downstream pins against a version.
- A **conformance test suite** — the CV team runs the test suite against every retrained model before the model is handed over.

This chapter is the contract-design discipline: what fields, why, how to handle uncertainty + staleness + failure-modes, how to version, and how to cite the boundary to `senior-agentic-ai-engineer` when the downstream consumer is an embodied / agentic policy rather than a classical planner.

## The failure modes a bad contract permits

Six failure patterns the contract exists to prevent:

1. **Silent output-schema drift.** A re-trained model changes the dimensionality of its output tensor; downstream reads garbage.
2. **Confidence re-interpretation.** Model v3 was softmax over 10 classes; model v4 is sigmoid per class; downstream's confidence threshold means something different now.
3. **Sensor-failure blindness.** A camera is occluded by mud; the model still emits a detection (lower-confidence) in the occluded region; the planner acts on it.
4. **Stale-data action.** Perception reports a detection at timestamp T but the sensor sample was T-500ms; the planner, assuming freshness, acts on 500 ms-old data at 30 m/s (= 15 m displacement).
5. **Identity drift.** A track that was "pedestrian_42" in frame N becomes "pedestrian_43" in frame N+1 after a tracker re-association; the planner's history-dependent behaviour (brake-to-merge, yield-to-cross) resets.
6. **Fusion ambiguity.** Downstream cannot tell which modality produced this detection; cannot apply the right confidence model.

The contract is the discipline that makes each of these a type error at the boundary rather than a bug in production.

## The output-contract anatomy

### The message types

A production perception-output contract typically defines several message types, published at different cadences:

- **Tracked objects** — the primary detection + tracking output. Published at the perception frame rate (10–30 Hz for AV, 30–60 Hz for robotics manipulation).
- **Occupancy grid** — dense 3D grid of occupied / free / unknown cells, optionally with per-cell semantic label. Published at the perception frame rate.
- **Semantic segmentation / lane markings / drivable-area mask** — 2D or BEV mask. Published at the perception frame rate.
- **Ego pose + IMU-fused state** — 6-DoF pose with velocity and acceleration. Published at the IMU rate (100-1000 Hz) via VIO + IMU integration.
- **Sensor health + perception diagnostic** — aggregate "is the stack healthy, is each sensor healthy". Published at 1–10 Hz; latched failure states.

Each message is a typed schema. Below we specify the tracked-objects message in detail as the exemplar; the pattern generalises.

### The tracked-objects message schema

A minimum-viable per-track schema. In production, use Protocol Buffers ([Protocol Buffers v3](https://protobuf.dev/) / [Protobuf 3 language guide](https://protobuf.dev/programming-guides/proto3/)) or [ROS 2](https://docs.ros.org/en/rolling/) IDL / [Cap'n Proto](https://capnproto.org/) for the wire format; pseudo-schema here for clarity:

```protobuf
syntax = "proto3";

message TrackedObject {
  // --- Identity & lifecycle ---------------------------------------
  uint64 track_id = 1;          // monotonically increasing per vehicle lifetime
  TrackLifecycle lifecycle = 2; // NEW | TENTATIVE | CONFIRMED | COASTING | LOST
  google.protobuf.Timestamp first_observed_ts = 3;
  google.protobuf.Timestamp last_observed_ts = 4;  // sensor-sample time, not publish time
  google.protobuf.Timestamp publish_ts = 5;        // when this message was emitted

  // --- Classification ----------------------------------------------
  Classification classification = 6;   // (see below)

  // --- Geometry ----------------------------------------------------
  Pose3D center = 7;                   // (x,y,z,yaw) in ego frame, right-handed, m & rad
  Size3D size = 8;                     // (l,w,h) in m
  Velocity3D velocity = 9;             // (vx,vy,vz) in ego frame, m/s
  Acceleration3D acceleration = 10;    // optional; m/s^2
  Covariance6x6 pose_covariance = 11;  // uncertainty on (x,y,z,yaw) and velocity
  oneof shape_detail {
    PolygonFootprint footprint = 12;   // optional, cm-precision footprint
    SegmentationMask mask = 13;        // optional, pixel/voxel mask
  }

  // --- Provenance & health -----------------------------------------
  repeated ModalitySource sources = 14;  // {CAMERA_FRONT, LIDAR_TOP, RADAR_FRONT}
  OriginationPath origination = 15;      // PRIMARY_MID_FUSION | REDUNDANT_LATE_FUSION
  float age_seconds = 16;                // publish_ts - last_observed_ts; derived
  float track_age_seconds = 17;          // publish_ts - first_observed_ts; derived

  // --- Prediction (optional) ---------------------------------------
  TrajectoryPrediction predicted_trajectory = 18;  // if forecasting runs here

  // --- Attributes (domain-specific) --------------------------------
  map<string, string> attributes = 19;   // e.g. pedestrian_state: "walking"
}

message Classification {
  // Class-conditional probabilities over the full ontology.
  // Must sum to <= 1.0; (1 - sum) is the "none-of-the-above" probability.
  map<string, float> class_probabilities = 1;
  CalibrationStatus calibration = 2;  // CALIBRATED | UNCALIBRATED | STALE_CALIB
  float max_class_probability = 3;    // derived; for convenience
}
```

The schema's job is to make every risky piece of information **mandatory and typed**, not optional and documented.

### The semantics of each field, at engineering depth

- **`track_id`** — monotonic per vehicle lifetime. Reuse after wrap-around is an error; use `uint64` and never wrap in practice.
- **`lifecycle`** — the track-state machine:
  - **NEW** — first observation.
  - **TENTATIVE** — seen for too few frames to confirm.
  - **CONFIRMED** — passed the tracker's confirmation test (N-of-M frames).
  - **COASTING** — not observed this frame but predicted forward on dynamics.
  - **LOST** — about to be dropped; last chance for downstream to log.
  The planner's gating behaviour depends on lifecycle; a TENTATIVE track is not the same as a CONFIRMED one.
- **`first_observed_ts` / `last_observed_ts`** — sensor-sample times. Not publish times. A planner that treats publish-time as data-freshness is wrong; use `last_observed_ts` and the derived `age_seconds`.
- **`classification.class_probabilities`** — dense over the ontology. The "sum <= 1.0, residual is unknown-class" convention lets downstream reason about rare-class detections.
- **`classification.calibration`** — the ML engineer attests whether the probabilities are **calibrated** (ECE < threshold on a held-out set) or raw. Downstream uncertainty-gated behaviours depend on this.
- **`pose_covariance`** — not point estimate alone. The planner wants (`σ_x`, `σ_y`, `σ_yaw`, velocity-σ) to plan margins.
- **`sources`** — the set of sensors that contributed to this track. A detection seen only by camera has a different confidence profile from one seen by camera + LiDAR + radar.
- **`origination`** — did this come from the primary mid-fusion stack, or from the redundant late-fusion chain? The planner may use both, with different weights.
- **`age_seconds`** — derived from `last_observed_ts`; explicit for cheap downstream access.
- **`attributes`** — domain-specific. For pedestrians: `walking | standing | sitting`. For vehicles: `moving | stopped | parked`.

### Uncertainty — calibrated or you lie

Confidence is the number downstream most wants and the number it is most dangerous to over-trust. Two disciplines:

1. **Report calibrated class probabilities.** Not raw logits. Use temperature scaling, isotonic regression, or a Platt-scaling layer trained on a held-out set. Report [Expected Calibration Error (ECE)](https://arxiv.org/abs/1706.04599) on the model card; the `CalibrationStatus` enum attests to the state.
2. **Separate aleatoric from epistemic uncertainty where defined.** Aleatoric = inherent noise in the input (a tiny far-away box is intrinsically uncertain in class). Epistemic = the model's ignorance (out-of-distribution scene; model was never trained on this). [Kendall & Gal (NeurIPS 2017, arXiv:1703.04977)](https://arxiv.org/abs/1703.04977) is the canonical reference. For production perception, approximate epistemic uncertainty with [deep ensembles (Lakshminarayanan et al., NeurIPS 2017, arXiv:1612.01474)](https://arxiv.org/abs/1612.01474) or [MC-Dropout](https://arxiv.org/abs/1506.02142); ship both numbers.

The contract should not promise calibrated probabilities the model does not deliver. If the probabilities are raw, say so in `CalibrationStatus=UNCALIBRATED` and let downstream handle it.

### The sensor-health message

Separately from per-track output, a sensor-health message tells downstream what the perception stack **knows about its own sensors**:

```protobuf
message SensorHealth {
  google.protobuf.Timestamp ts = 1;
  map<string, SensorState> per_sensor = 2;  // {camera_front: {state: OK, latency_ms: 12, ...}}
  PerceptionState overall = 3;              // NOMINAL | DEGRADED | FAILOVER_ACTIVE
  repeated string active_failovers = 4;     // ["radar_only_adverse_weather"]
  map<string, float> diagnostics = 5;       // free-form derived numbers
}

enum SensorState { OK; DEGRADED; FAILED; UNKNOWN; }
```

A production AV planner reads this message continuously; `OVERALL=DEGRADED` or `FAILOVER_ACTIVE` triggers conservative planning (reduce speed, increase following distance, request driver takeover).

The CV engineer is the authority on what each state means and what triggers transitions. The planner is the authority on what to do about it.

## Versioning the schema

Breaking the schema breaks downstream. Three rules:

1. **Semantic versioning for the contract repo.** Major version bumps for breaking changes (field removed, field type changed, enum value removed). Minor for additive-compatible. Patch for comments / documentation.
2. **Downstream pins.** The autonomy / controls / XR runtime pins against a specific major version. Bumping to a new major version is a coordinated effort, not a unilateral deployment.
3. **Deprecation windows.** Old fields are deprecated one major version before removal. Downstream consumers get a transition window.

Protocol Buffers' `reserved` keyword, oneof unions, and optional fields give you the mechanics; the policy is organisational.

## The conformance test suite

Every re-trained model, before handoff, runs a **conformance test suite** that validates it respects the schema and the semantic contract. Tests:

1. **Schema validation** — the output tensor shape / fields match the schema.
2. **Timestamp monotonicity** — `publish_ts >= last_observed_ts >= first_observed_ts` always.
3. **Class-probability sum** — ≤ 1.0, non-negative.
4. **Covariance positivity** — covariance matrices are positive-semidefinite.
5. **Lifecycle transitions** — NEW → TENTATIVE → CONFIRMED paths are legal; backwards transitions are not.
6. **Track-ID uniqueness** — no two concurrent tracks share an ID.
7. **Calibration status honesty** — if the model claims CALIBRATED, ECE on a holdout must be below a threshold.
8. **Replay-invariance** — rerunning the model on the same log produces bit-identical output (or documented deterministic noise).
9. **Sensor-failure behaviour** — synthetic sensor-blackout tests check that `sources` / `SensorHealth` reflect the degraded state.

The test suite is a shared asset, maintained jointly by CV + autonomy teams. New planner behaviours that depend on a schema field add a test to the suite that enforces the field's semantics.

## Latency contract

The output message is published at a cadence; the cadence is in the contract. Downstream designs against it.

A reasonable AV contract:

```yaml
TrackedObjectsMessage:
  publish_hz: 10            # Hz
  jitter_p99_ms: <= 5       # inter-publish interval jitter
  age_seconds_p99: <= 0.12  # publish_ts - last_observed_ts
  dropout_tolerance: no more than 2 consecutive misses before DEGRADED

SensorHealthMessage:
  publish_hz: 10
  latched_failures_stay_latched_until_cleared: true
```

A reasonable XR hand-tracking contract:

```yaml
HandTrackingMessage:
  publish_hz: 90
  jitter_p99_ms: <= 2
  age_seconds_p99: <= 0.010
```

The contract spec goes in the perception repo alongside the schema; the CV engineer attests to the numbers; downstream designs their control loop against them.

## Fallback and failover — the planner needs a legal "I can't"

A production perception stack has failure modes the planner must handle:

- **Sensor failure (one modality dead)** — perception continues with reduced inputs; `SensorHealth.overall = DEGRADED`.
- **Calibration drift detected** — the perception self-calibration says "my extrinsics may be off by >X"; `active_failovers = ["calibration_untrusted"]`.
- **Weather outside ODD** — the weather classifier detects heavy fog beyond the trained envelope; `active_failovers = ["adverse_weather"]`.
- **Model uncertainty spike** — ensemble disagreement or OOD-detector score exceeds threshold; `active_failovers = ["high_epistemic_uncertainty"]`.
- **Complete perception failure** — nothing usable; `overall = FAILED`.

The planner's response is the planner's responsibility, but the perception contract **gives the planner a clean way to know**. The failure pattern to avoid is a perception stack that "silently degrades" — accuracy drops but no signal propagates.

## The embodied / agentic boundary — `senior-agentic-ai-engineer`

If the downstream consumer is not a classical planner but a vision-language-action policy (an embodied agent, a VLA like [RT-2](https://arxiv.org/abs/2307.15818) or [OpenVLA](https://openvla.github.io/), or a VLM-driven assistant), the contract shape changes:

- Instead of "detections + tracks + occupancy," the VLA often consumes **grounded features** (image tokens, grounded detection boxes with text labels, object affordances) — the CV engineer is now a feature-provider to a foundation model.
- The CV engineer still owns the perception primitives; the agent loop is the agentic peer's.
- The contract should expose **grounded detections** (a label the VLM understands, a bounding box, a 3D pose, a confidence) alongside or instead of class-closed detections.

[`senior-agentic-ai-engineer` (peer, level 40)](../../../senior-agentic-ai-engineer-learning/) owns:

- The VLA / embodied-agent training loop.
- The agent's action space + reward model.
- The perception-to-action composition.

The CV engineer owns:

- The perception primitives (detections, masks, poses, occupancy).
- The grounded-detection output format that the VLA consumes.
- The calibration + uncertainty + staleness discipline in that output.

Cite the boundary in the contract documentation; do not re-implement the VLA training in the CV stack.

## The ROS 2 world (brief orientation)

In robotics (and increasingly in some AV stacks), the inter-process substrate is [ROS 2](https://docs.ros.org/en/rolling/). The contract lives as ROS 2 `.msg` / `.idl` files; publication is via the ROS 2 DDS middleware; QoS policies control reliability / durability / history / deadline. The perception topics are typically:

- `/perception/tracked_objects`
- `/perception/occupancy_grid`
- `/perception/ego_pose` (or `/tf`-based transforms)
- `/perception/sensor_health`

The contract discipline is identical; the substrate is ROS 2 instead of a private IPC. [REP (ROS Enhancement Proposal) documents](https://ros.org/reps/rep-0000.html) govern cross-package conventions. [Autoware Universe](https://github.com/autowarefoundation/autoware_universe) is the open-source reference AV stack on ROS 2.

## Documentation — what ships with the contract

The contract repo contains:

1. `schema/` — the `.proto` / `.idl` / ROS `.msg` files, versioned.
2. `docs/semantics.md` — the semantic contract: what each field means, allowed transitions, failure semantics.
3. `docs/latency.md` — the latency + cadence commitments.
4. `docs/evidence_index.md` — pointers from each safety-critical field to the ML evidence slice (chapter 06) that discharges the related safety requirement.
5. `tests/conformance/` — the conformance test suite (executable).
6. `examples/` — recorded reference-model outputs and a replayable test log.
7. `CHANGELOG.md` — every schema version bump + rationale.

The docs are the API the downstream team reads; the tests are the gate that keeps the API honest across model retrainings.

## The CV engineer's handoff ceremony

For each major model release, the CV engineer:

1. Publishes the model card + evaluation report + ML evidence slice (chapter 06).
2. Pins the contract version the model respects.
3. Runs the conformance test suite — green.
4. Produces a 10-minute walk-through: what changed, which fields' distributions shifted, which pass bars moved.
5. Attends the autonomy / robotics-controls / XR-runtime review meeting.
6. Delivers the model artefact + the Model Card + the evidence-slice pointer.

That is the handoff. Not an email with a checkpoint link.

## Where the role draws the line

- **Planning / controls / behaviour-prediction logic** — how downstream uses the contract — is the downstream team's.
- **Transport / middleware / DDS QoS tuning** — may be the perception team's or the platform team's, depending on org.
- **VLA / embodied-agent policy** — `senior-agentic-ai-engineer`.
- **Full safety case** — the FS engineer; the CV engineer's contract supports it.

## Recommended reading

| Reference | Read for | Time |
|---|---|---|
| [Protocol Buffers v3 language guide](https://protobuf.dev/programming-guides/proto3/) | Schema design | 45 min |
| [ROS 2 quality-of-service (QoS) policies](https://docs.ros.org/en/rolling/Concepts/Intermediate/About-Quality-of-Service-Settings.html) | Middleware-side of real-time delivery | 30 min |
| [Autoware Universe perception stack](https://github.com/autowarefoundation/autoware_universe) | Open-source reference AV contracts | 60 min |
| Guo et al. — [On Calibration of Modern Neural Networks (ICML 2017, arXiv:1706.04599)](https://arxiv.org/abs/1706.04599) | Calibration (ECE) | 45 min |
| Kendall & Gal — [What Uncertainties Do We Need (NeurIPS 2017, arXiv:1703.04977)](https://arxiv.org/abs/1703.04977) | Aleatoric vs epistemic | 60 min |
| Lakshminarayanan et al. — [Deep Ensembles (NeurIPS 2017, arXiv:1612.01474)](https://arxiv.org/abs/1612.01474) | Practical epistemic uncertainty | 45 min |
| [`openai/spec`-style schema versioning conventions (e.g., semver)](https://semver.org/) | Versioning discipline | 20 min |
| [Open-X-Embodiment / RT-X paper (ICRA 2024, arXiv:2310.08864)](https://arxiv.org/abs/2310.08864) | The embodied-policy boundary | 60 min |

## Summary

- The perception output is a **typed, versioned, schema-validated contract** — not a `model(image)` call.
- The schema carries **identity + lifecycle**, **geometry with covariance**, **calibrated class probabilities**, **provenance + sensor-origin + health**, and (optionally) **predicted trajectories**.
- A separate **SensorHealth** message gives downstream a clean way to detect degraded operation and trigger failover — perception never silently degrades.
- **Uncertainty must be calibrated** (ECE below threshold) or the contract must say so. Aleatoric + epistemic are separable; ship both where feasible.
- The contract is **versioned** (semver), **pinned** downstream, and **tested** by a conformance suite that runs on every retrained model.
- **Latency + cadence** are part of the contract: publish rate, jitter, p99 age, dropout tolerance.
- For **agentic / embodied downstream** consumers, the contract shape shifts toward grounded features + VLM-understandable labels; the boundary to `senior-agentic-ai-engineer` is cited, not blurred.
- **Documentation ships with the contract**: schema, semantics, latency, evidence-index, conformance tests, examples, changelog.
- The CV engineer's handoff ceremony: Model Card + evidence slice + pinned contract version + green conformance tests + walk-through + attended review.
- This closes mod-110. The module's six exercises take each major workstream and turn it into a shipping artefact.
