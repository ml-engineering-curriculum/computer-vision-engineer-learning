# exercise-06: Perception Contract Handoff to the Autonomy Team

**Estimated effort:** 3 hours.

## Objective

Author the **perception-output contract** that the CV team publishes to a downstream autonomy / robotics-controls / XR-runtime team. The deliverable is a typed schema (Protocol Buffers or ROS 2 `.msg`), a semantics document, a latency / cadence spec, a conformance test suite (stubs / scaffolds are acceptable — not full implementations), and a worked example with recorded reference-model output. The exercise exercises chapter 07 and brings together outputs from exercises 01 / 02 / 04.

## Prerequisites

- Chapter 07 of this module.
- Exercise 01 or 02 output (detector / tracker / occupancy artefacts), or substitute an open-source baseline.
- (Optional) Exercise 04 output (an XR hand-tracker) if you want to extend the contract to XR.
- Familiarity with [Protocol Buffers v3](https://protobuf.dev/programming-guides/proto3/) OR [ROS 2 `.msg` / IDL](https://docs.ros.org/en/rolling/Concepts/Advanced/About-Internal-Interfaces.html).

## Problem statement

### Part 1 — pick the downstream domain + message set

Pin one of:

- **AV**: downstream is a trajectory planner + behaviour-prediction stack.
- **Robotics**: downstream is a mobile-manipulation policy + motion planner.
- **XR**: downstream is the OpenXR runtime + application layer.

For the chosen domain, decide the **message set** — the primary set is some subset of `TrackedObjects`, `OccupancyGrid`, `SemanticMask`, `EgoPose`, `HandLandmarks`, `BodyPose`, `SensorHealth`. Pick at least **three** messages.

### Part 2 — the schema

For each message in the set, author the full `.proto` / `.msg` / `.idl` definition. Follow chapter 07's TrackedObject exemplar:

- Identity + lifecycle fields.
- Timestamps — `publish_ts`, `last_observed_ts`, `first_observed_ts` (for lifecycle messages); include an `age_seconds` derived field.
- Geometry — with covariance where position-ambiguous.
- Classification — with **calibrated class probabilities** including a residual "unknown" probability.
- Provenance — `sources` (modality origin), `origination_path` (primary or redundant chain).
- Attributes map for domain-specific semantics.

Also author the `SensorHealth` message — this is non-optional for any safety-critical domain.

### Part 3 — the semantics document

Author `semantics.md` that documents, for each field:

- The meaning (one or two sentences).
- Allowed values / ranges / constraints.
- Lifecycle transitions where applicable (e.g., `TRACK_LIFECYCLE` state machine).
- Failure semantics — what happens when the field cannot be computed.
- Downstream contract — what guarantees downstream can rely on.

Include a diagram of the track-lifecycle state machine.

### Part 4 — the latency / cadence spec

Author `latency_spec.yaml`:

```yaml
TrackedObjectsMessage:
  publish_hz: 10
  publish_hz_tolerance: ±0.5
  jitter_p99_ms: 5
  age_seconds_p99: 0.12
  dropout_tolerance: no more than 2 consecutive misses before DEGRADED

SensorHealthMessage:
  publish_hz: 10
  ...
```

Fill in realistic numbers for your domain; cite chapter 05 (for XR) / chapter 01 (for AV) latency ranges.

### Part 5 — the conformance test suite (scaffolded)

Author `tests/conformance/` with at least **5 test stubs** (names + docstrings + minimal pseudo-code):

1. `test_schema_validation` — output tensor shape + fields match the schema.
2. `test_timestamp_monotonicity` — `publish_ts >= last_observed_ts >= first_observed_ts`.
3. `test_class_probability_sum` — ≤ 1.0, non-negative.
4. `test_covariance_psd` — covariance matrices positive semi-definite.
5. `test_track_lifecycle_transitions` — only legal transitions observed over a replay.

You may implement these as pytest stubs (functions with `# TODO: implement` pass bodies) with the assertion spelled out in the docstring. Full implementation is a stretch goal.

### Part 6 — the worked example

Produce `example_output.json` or `example_output.pb`:

- A single message instance for each type in your set, filled with plausible values.
- Values should be internally consistent (timestamps monotonic, probabilities sum ≤ 1, covariance PSD, lifecycle legal).
- One instance should intentionally demonstrate a degraded sensor — e.g., `TrackedObject.sources = [CAMERA_FRONT]` because LiDAR is absent, with `SensorHealth.active_failovers = ["lidar_fault"]`.

Author `example_walkthrough.md` that steps through the example and narrates how a planner / robot controller / XR runtime would consume each field.

### Part 7 — the versioning + handoff ceremony

Author `VERSIONING.md`:

- Semver policy (what constitutes major / minor / patch).
- The deprecation window (e.g., one major version).
- Downstream pinning expectations.
- The handoff ceremony from chapter 07 — what the CV team delivers on each major model release.

Produce `CHANGELOG.md` with at least one entry:

```
# v1.0.0 (2025-xx-xx) — Initial release
Added: TrackedObject, OccupancyGrid, SensorHealth messages.
Author: <name>
```

### Part 8 — the embodied / agentic boundary

Half-page `agentic_boundary.md`:

- When would the downstream consumer be a VLA / embodied agent instead of a classical planner? Cite the [`senior-agentic-ai-engineer`](../../../../senior-agentic-ai-engineer-learning/) peer track.
- What additional fields would the contract need for VLA consumption (grounded labels, affordances, dense feature maps)?
- Who owns the training of the VLA, who owns the perception primitives, and where is the boundary?

## Requirements

1. **Pinned downstream domain + message set** (≥3 messages including `SensorHealth`).
2. **Full `.proto` / `.msg` / `.idl` definitions** for each message with the chapter 07 field set.
3. **Semantics document** with field-level documentation, lifecycle diagram, failure semantics.
4. **Latency / cadence spec** with realistic numbers.
5. **Conformance test suite scaffold** with ≥5 test stubs.
6. **Worked example** with internally-consistent values + one degraded-sensor case.
7. **Versioning policy + CHANGELOG seed.**
8. **Agentic boundary** half-page citing the peer track.
9. **Reproducibility** — schema compiles (`protoc` or ROS 2 build) without errors.

## Starter guidance

- **Keep the field set tight.** You can always add fields; removing is harder. Start with the chapter 07 exemplar + domain-specific extensions only when needed.
- **Use `uint64` for timestamps** (nanoseconds since epoch) or `google.protobuf.Timestamp`. Avoid int32 — track-IDs or ns-timestamps wrap too fast.
- **Pose covariance as 6×6**: (x, y, z, roll, pitch, yaw). Serialise as 36 floats (full) or 21 floats (triangular). Document which.
- **Class probabilities**: `map<string, float>` with the convention that `sum(values) ≤ 1.0` and `1.0 - sum(values)` is the "unknown / none-of-the-above" probability.
- **Explicit enums for state machines** (lifecycle, sensor state). Do not use strings; strings drift.
- **Put SensorHealth as a separate message**. It has a different publish cadence, different consumers (safety monitor vs planner), and different failure semantics. Overloading it into `TrackedObject` creates coupling you will regret.
- **Build the schema** before writing the semantics; if the schema compiles, you have a shippable artifact even without the docs. Then layer docs on top.
- **For the XR domain**, the schema of `HandLandmarks` can mirror [OpenXR's `XrHandJointLocationEXT`](https://registry.khronos.org/OpenXR/specs/1.1/html/xrspec.html#XrHandJointLocationEXT). Don't re-invent OpenXR's wire format; the contract wraps + annotates it.

## Acceptance criteria

A reviewer can:

1. Compile the schema (`protoc` or ROS 2 `colcon build`) without errors.
2. Open the semantics document and understand the meaning + lifecycle + failure semantics of each field.
3. Open the latency spec and know what the CV team commits to.
4. Run the conformance test scaffolds (`pytest --collect-only` or equivalent) and see ≥5 tests enumerated.
5. Open the worked example and trace the "degraded sensor" case through `SensorHealth` + `TrackedObject.sources`.
6. Read the versioning policy and know what triggers a major bump + what the deprecation window is.
7. Read the agentic-boundary page and understand when the contract shape changes for VLA consumption.

Self-check: hand the schema + semantics doc to a downstream colleague (a planner engineer, a robotics controls engineer, or a role-play of one). Ask "if I handed you this schema and these semantics today, could you design against it?" If the answer is yes, with only clarifying questions, the contract is launch-ready in shape.

## Stretch goals

- **Fully implement** the conformance test suite — not just stubs — and run against a real detector's output from exercise-01 / 02.
- **Add a motion-forecasting message** — predicted trajectory per track, with `K=6` modes and covariance per waypoint. Wire into `TrackedObject.predicted_trajectory`.
- **Add a cross-vehicle / V2X message** — perception output shared across vehicles for cooperative-driving scenarios. Cite [SAE J3161 BSM](https://www.sae.org/standards/content/j3161/) or similar.
- **Author a ROS 2 publisher node** that actually publishes the messages from exercise-01's detector output at the stated cadence. Record a `rosbag` demonstrating the contract live.
- **Red-team the contract**: hand it to a colleague playing a hostile planner engineer. Ask them to exploit ambiguity, read a field in the wrong units, treat an optional field as always-present. Log; fix.
- **Add a model-card-pointer field** — a URI in `TrackedObject.attributes` that points to the Model Card for the model that produced it. Closes the loop with exercise-05's evidence slice.
